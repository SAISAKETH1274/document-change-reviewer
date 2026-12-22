"""Evaluate three fixed alignment strategies on the 2024→2025 CFR holdout."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from reviewer.alignment import RERANK_DELTA
from reviewer.compare import compare_with_report
from reviewer.document import Clause, Evidence, ProvisionPath
from reviewer.reranker import CrossEncoder, LOGIT_TEMPERATURE, MAX_TOKENS
from reviewer.semantics import load_local_model
from reviewer.structural import BEAM_WIDTH, GROUPS_PER_CLAUSE, MAX_GROUP_PARTS, SHORTLIST_SIZE

HOLDOUT = Path(__file__).resolve().parent / "holdout"
RELATION_TYPES = ("one_to_one", "split", "merge", "addition", "removal")
Link = tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class SectionPair:
    code: str
    before: list[Clause]
    after: list[Clause]
    gold: frozenset[Link]
    rewrites: frozenset[Link]
    urls: dict[str, str]


def _ids(value) -> tuple[int, ...]:
    return (value,) if isinstance(value, int) else tuple(value)


def _gold_links(spec: dict) -> frozenset[Link]:
    matches = [(_ids(a), _ids(b)) for a, b in spec["matches"]]
    additions = [((), (i,)) for i in spec["added"]]
    removals = [((i,), ()) for i in spec["removed"]]
    return frozenset(matches + additions + removals)


def _clauses(version: dict) -> list[Clause]:
    # No PDF reconstruction or fabricated page number. Source locations in this
    # benchmark are section URLs and ordinals in the archived XML.
    clauses = []
    paths = {}
    for item in version["clauses"]:
        section = item.get("source_section", "")
        if section not in paths:
            paths[section] = ProvisionPath()
            paths[section].add(section, version["heading"], None, heading=True)
        number, title, body = item["marker"], item["heading"], item["text"]
        parents = paths[section].add(number, title or body, None)
        clauses.append(Clause(item["id"], number, title, None, (Evidence(None, body),), parents))
    return clauses


def load_holdout(directory: Path = HOLDOUT) -> tuple[list[SectionPair], dict]:
    source = (directory / "cfr_text.json").read_bytes()
    labeled = (directory / "cfr_gold.json").read_bytes()
    data = json.loads(source)
    annotations = json.loads(labeled)
    labels = annotations["cases"]
    pairs = []
    for case in data["cases"]:
        code = case["section"]
        before, after = (_clauses(case[key]) for key in ("before", "after"))
        gold = _gold_links(labels[code])
        for axis, expected in enumerate((before, after)):
            ids = sorted(i for link in gold for i in link[axis])
            if ids != [clause.id for clause in expected]:
                raise ValueError(f"Gold labels for § {code} do not cover each passage exactly once.")
        rewrites = frozenset(
            link for link in gold if link[0] and link[0][0] in labels[code]["rewritten"]
            and _relation(link) == "one_to_one"
        )
        if len(rewrites) != len(labels[code]["rewritten"]):
            raise ValueError(f"Rewrite tags for § {code} must reference unique one-to-one old passages.")
        pairs.append(SectionPair(code, before, after, gold, rewrites, {
            side: case[side]["url"] for side in ("before", "after")
        }))
    if {pair.code for pair in pairs} != labels.keys():
        raise ValueError("Dataset sections and annotation sections differ.")
    return pairs, {
        "sources": data["sources"],
        "text_sha256": hashlib.sha256(source).hexdigest(),
        "gold_sha256": hashlib.sha256(labeled).hexdigest(),
        "sections": len(pairs),
        "old_passages": sum(len(pair.before) for pair in pairs),
        "new_passages": sum(len(pair.after) for pair in pairs),
    }


def _relation(link: Link) -> str:
    old, new = link
    if not old:
        return "addition"
    if not new:
        return "removal"
    if len(old) > 1:
        return "merge"
    return "split" if len(new) > 1 else "one_to_one"


def _parts(row: dict) -> Link:
    return (
        tuple(part["id"] for part in row["before_clauses"]),
        tuple(part["id"] for part in row["after_clauses"]),
    )


def _metrics(correct: int, false: int, missed: int) -> dict:
    precision = correct / max(1, correct + false)
    recall = correct / max(1, correct + missed)
    return {
        "correct": correct,
        "false": false,
        "missed": missed,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
    }


def _record(link: Link) -> dict:
    return {"kind": _relation(link), "before": link[0], "after": link[1]}


def evaluate(pairs: list[SectionPair], model=None, reranker=None, *, matcher=compare_with_report) -> dict:
    total = Counter()
    counts = {key: Counter() for key in RELATION_TYPES}
    elapsed = []
    sections = []
    structural_candidates = Counter()
    for pair in pairs:
        start = perf_counter()
        rows, engine = matcher(
            pair.before, pair.after, model, reranker=reranker, include_candidates=True
        )
        elapsed.append((perf_counter() - start) * 1000)
        predictions = {_parts(row) for row in rows if row["kind"] != "review"}
        deferred = {_parts(row) for row in rows if row["kind"] == "review"}
        reviewed = [{identity for link in deferred for identity in link[i]} for i in (0, 1)]
        gold_candidates = {link for link in pair.gold if all(link)}
        possible = set(engine["candidate_links"])
        for link in gold_candidates:
            kind = _relation(link)
            if kind in {"split", "merge"}:
                structural_candidates[f"{kind}_total"] += 1
                structural_candidates[f"{kind}_hits"] += link in possible
        correct, false, missed = predictions & pair.gold, predictions - pair.gold, pair.gold - predictions

        for outcome, links in (("correct", correct), ("false", false), ("missed", missed)):
            total[outcome] += len(links)
            for link in links:
                counts[_relation(link)][outcome] += 1
        total.update(
            candidate_hits=len(gold_candidates & possible),
            candidate_total=len(gold_candidates),
            rewrite_hits=len(pair.rewrites & correct),
            rewrite_total=len(pair.rewrites),
            deferred_passages=sum(map(len, reviewed)),
            passages=len(pair.before) + len(pair.after),
            missed_flagged=sum(bool(set(link[0]) & reviewed[0] or set(link[1]) & reviewed[1]) for link in missed),
            candidates=engine["candidate_count"],
        )
        sections.append({
            "section": pair.code,
            "sources": pair.urls,
            "correct": len(correct),
            "false": [_record(link) for link in sorted(false)],
            "missed": [_record(link) for link in sorted(missed)],
            "deferred": [_record(link) for link in sorted(deferred)],
            "structural_candidates_found": [
                _record(link) for link in sorted(gold_candidates & possible)
                if _relation(link) in {"split", "merge"}
            ],
            "optimizer": engine["optimizer"],
        })
    return {
        **_metrics(total["correct"], total["false"], total["missed"]),
        "by_relation": {key: _metrics(v["correct"], v["false"], v["missed"]) for key, v in counts.items()},
        "candidate_recall": total["candidate_hits"] / max(1, total["candidate_total"]),
        "candidate_hits": total["candidate_hits"],
        "candidate_total": total["candidate_total"],
        "candidate_count": total["candidates"],
        "structural_candidates": dict(structural_candidates),
        "rewrite_hits": total["rewrite_hits"],
        "rewrite_total": total["rewrite_total"],
        "deferred_passages": total["deferred_passages"],
        "passages": total["passages"],
        "missed_flagged": total["missed_flagged"],
        "median_ms_per_section": round(median(elapsed), 2),
        "section_results": sections,
    }


def run(embedding_dir: Path, reranker_dir: Path) -> dict:
    pairs, dataset = load_holdout()
    model = load_local_model(str(embedding_dir))
    reranker = CrossEncoder(reranker_dir)
    # Warm initialization and kernels with unrelated text. The timed runs use the
    # same already-loaded models and report wall-clock per section.
    model.encode(["The sample clause was revised."])
    reranker.score([("Example notice period", "Give the user a notice before access expires.")])
    return {
        "dataset": dataset,
        "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "model2vec", "onnxruntime")},
        "checkpoints": {
            "embedding_sha256": _file_digest(embedding_dir / "model.safetensors"),
            "cross_encoder_sha256": _file_digest(reranker_dir / "onnx" / "model.onnx"),
        },
        "reranker_settings": {
            "max_tokens_per_pair": MAX_TOKENS,
            "logit_temperature": LOGIT_TEMPERATURE,
            "score_adjustment_scale": RERANK_DELTA,
        },
        "structural_search": {
            "max_group_size": MAX_GROUP_PARTS,
            "shortlist_size": SHORTLIST_SIZE,
            "beam_width": BEAM_WIDTH,
            "max_candidates_per_source_clause": GROUPS_PER_CLAUSE,
        },
        "methods": {
            "lexical": evaluate(pairs),
            "lexical_plus_embeddings": evaluate(pairs, model),
            "hybrid_plus_cross_encoder": evaluate(pairs, model, reranker),
        },
    }


def _file_digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def compare_runs(previous: dict, current: dict) -> dict:
    for name in ("text_sha256", "gold_sha256"):
        if previous["dataset"][name] != current["dataset"][name]:
            raise ValueError(f"Baseline has a different dataset fingerprint for {name}.")
    for name in ("checkpoints", "reranker_settings"):
        if previous[name] != current[name]:
            raise ValueError(f"Baseline has different {name}.")
    return {
        method: {
            "f1_before": previous["methods"][method]["f1"],
            "f1_after": new["f1"],
            "median_ms_before": previous["methods"][method]["median_ms_per_section"],
            "median_ms_after": new["median_ms_per_section"],
            "structure": {
                kind: {
                    "correct_before": previous["methods"][method]["by_relation"][kind]["correct"],
                    "false_before": previous["methods"][method]["by_relation"][kind]["false"],
                    "correct_after": new["by_relation"][kind]["correct"],
                    "false_after": new["by_relation"][kind]["false"],
                    "total": new["by_relation"][kind]["correct"] + new["by_relation"][kind]["missed"],
                }
                for kind in ("split", "merge")
            },
        }
        for method, new in current["methods"].items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", type=Path, default=Path(".models/potion-base-8M"))
    parser.add_argument("--reranker-dir", type=Path, default=Path(".models/ms-marco-MiniLM-L6-v2"))
    parser.add_argument("--output", type=Path, help="Write the complete per-section report as JSON")
    parser.add_argument("--compare-to", type=Path, help="Compare with a previous run on identical benchmark inputs")
    args = parser.parse_args()
    report = run(args.embedding_dir, args.reranker_dir)
    if args.compare_to:
        try:
            report["comparison"] = compare_runs(json.loads(args.compare_to.read_text()), report)
        except (ValueError, OSError, KeyError) as error:
            parser.error(str(error))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    dataset = report["dataset"]
    print(f"CFR 2024 → 2025 | {dataset['sections']} sections | "
          f"{dataset['old_passages']} old and {dataset['new_passages']} new passages")
    print("Method                           P      R     F1     Candidates   Rewrites  Deferred  Median")
    for name, row in report["methods"].items():
        print(
            f"{name:<29} {row['precision']:6.1%} {row['recall']:6.1%} {row['f1']:6.1%}  "
            f"{row['candidate_hits']:>5}/{row['candidate_total']:<5} "
            f"{row['rewrite_hits']:>5}/{row['rewrite_total']:<4} "
            f"{row['deferred_passages']:>7} {row['median_ms_per_section']:>7.2f} ms"
        )
        print("  " + " | ".join(
            f"{kind}: {metric['correct']}/{metric['correct'] + metric['missed']}"
            for kind, metric in row["by_relation"].items()
        ))
    if args.compare_to:
        print("\nPrevious → current")
        for name, row in report["comparison"].items():
            structure = " | ".join(
                f"{kind}: {item['correct_before']} → {item['correct_after']} of {item['total']}"
                for kind, item in row["structure"].items()
            )
            print(f"{name:<29} F1 {row['f1_before']:.1%} → {row['f1_after']:.1%} | {structure}")


if __name__ == "__main__":
    main()
