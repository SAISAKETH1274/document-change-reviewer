"""Compare the archived adjacent-pair policy and the expanded policy on fresh revisions."""

import argparse
from functools import partial
from importlib.metadata import version
import json
from pathlib import Path

from benchmarks.adjacent_baseline import original_review, propose_adjacent
from benchmarks.evaluate_cfr import HOLDOUT, _file_digest, _metrics, evaluate, load_holdout
from reviewer.compare import compare_with_report
from reviewer.reranker import CrossEncoder
from reviewer.semantics import load_local_model

FRESH = Path(__file__).resolve().parent / "fresh"
ADJACENT = partial(compare_with_report, group_finder=propose_adjacent, review_policy=original_review)
METHODS = ("lexical", "lexical_plus_embeddings", "hybrid_plus_cross_encoder")


def _size(link):
    return max(map(len, link))


def _nonadjacent(link):
    return any(len(side) > 1 and side[-1] - side[0] + 1 > len(side) for side in link)


def _structural_slices(pairs, evaluation):
    def indexed(links, section):
        return {(section, (tuple(item["before"]), tuple(item["after"]))) for item in links}

    gold = {(case.code, edge) for case in pairs for edge in case.gold if _size(edge) >= 2}
    found, missed, false = set(), set(), set()
    for case in evaluation["section_results"]:
        section = case["section"]
        found |= indexed(case["structural_candidates_found"], section)
        missed |= indexed(case["missed"], section)
        false |= indexed(case["false"], section)
    good = gold - missed
    conditions = {
        "all_structural": lambda link: _size(link) >= 2,
        "larger_than_two": lambda link: _size(link) >= 3,
        "nonadjacent": _nonadjacent,
        "larger_and_nonadjacent": lambda link: _size(link) >= 3 and _nonadjacent(link),
        "splits": lambda link: len(link[0]) == 1 and len(link[1]) >= 2,
        "merges": lambda link: len(link[0]) >= 2 and len(link[1]) == 1,
    }
    result = {}
    for name, condition in conditions.items():
        correct, incorrect, absent, candidates = [
            sum(condition(link) for _, link in subset) for subset in (good, false, missed, found)
        ]
        result[name] = {
            **_metrics(correct, incorrect, absent),
            "gold": correct + absent,
            "candidate_hits": candidates,
        }
    return result


def run(embedding_dir, reranker_dir):
    cases, dataset = load_holdout(FRESH)
    original_cases, original_data = load_holdout(HOLDOUT)
    if {pair.code for pair in cases} & {pair.code for pair in original_cases}:
        raise ValueError("Fresh sections overlap the previous benchmark.")
    archived = json.loads((HOLDOUT / "results-adjacent.json").read_text())
    if original_data["gold_sha256"] != archived["dataset"]["gold_sha256"]:
        raise ValueError("Archived result and original annotations do not match.")

    encoder = load_local_model(str(embedding_dir))
    reranker = CrossEncoder(reranker_dir)
    encoder.encode(["Warm up the local encoder."])
    reranker.score([("Records review", "The records are reviewed each month.")])
    configurations = list(zip(METHODS, (None, encoder, encoder), (None, None, reranker)))
    # Check the reconstructed baseline on the old corpus before using it on the
    # new one. Both inference components, scoring and optimizer are shared.
    checks = ("correct", "false", "missed", "candidate_hits", "candidate_count", "rewrite_hits",
              "deferred_passages", "by_relation")
    for name, model, ranker in configurations:
        reproduced = evaluate(original_cases, model, ranker, matcher=ADJACENT)
        if any(reproduced[key] != archived["methods"][name][key] for key in checks):
            raise RuntimeError(f"Adjacent baseline failed to reproduce the archived {name} results.")

    versions = {}
    for label, matcher in (("adjacent", ADJACENT), ("expanded", compare_with_report)):
        versions[label] = {}
        for name, model, ranker in configurations:
            evaluation = evaluate(cases, model, ranker, matcher=matcher)
            evaluation["structural_slices"] = _structural_slices(cases, evaluation)
            versions[label][name] = evaluation
    return {
        "dataset": dataset,
        "archived_baseline_reproduced": True,
        "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "model2vec", "onnxruntime")},
        "checkpoints": {
            "embedding_sha256": _file_digest(embedding_dir / "model.safetensors"),
            "cross_encoder_sha256": _file_digest(reranker_dir / "onnx" / "model.onnx"),
        },
        "versions": versions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", type=Path, default=Path(".models/potion-base-8M"))
    parser.add_argument("--reranker-dir", type=Path, default=Path(".models/ms-marco-MiniLM-L6-v2"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(args.embedding_dir, args.reranker_dir)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    data = report["dataset"]
    print(f"Fresh real revisions: {data['sections']} sections | {data['old_passages']} old and {data['new_passages']} new passages")
    for version, methods in report["versions"].items():
        for method, row in methods.items():
            slices = row["structural_slices"]
            print(f"{version:<9} {method:<27} P={row['precision']:.1%} R={row['recall']:.1%} F1={row['f1']:.1%} median={row['median_ms_per_section']:.2f} ms")
            print("  " + " | ".join(f"{key}: {value['correct']}/{value['gold']} exact, {value['false']} false, {value['candidate_hits']} proposed"
                                    for key, value in slices.items()))


if __name__ == "__main__":
    main()
