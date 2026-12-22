"""Compare two reviewer versions on frozen large, nonadjacent regulatory merges."""

import argparse
from functools import partial
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmarks.evaluate_cfr import evaluate, load_holdout
from benchmarks.evaluate_fresh import FRESH
from benchmarks.evaluate_semantic_merges import TOP_DESTINATION_DATA
from reviewer.compare import compare_with_report
from reviewer.contextual_encoder import load_contextual_encoder
from reviewer.reranker import load_reranker
from reviewer import semantic_merges
from reviewer.semantics import load_local_model
from reviewer.sentence_groups import propose_with_phrases


BENCHMARKS = Path(__file__).resolve().parent
DATA = BENCHMARKS / "large_nonadjacent"
PROJECT = BENCHMARKS.parent
MODULE = "benchmarks.evaluate_large_nonadjacent"


def _link(record):
    return tuple(record["before"]), tuple(record["after"])


def _large(link):
    before, after = link
    return len(before) >= 3 and len(after) == 1 and before[-1] - before[0] + 1 > len(before)


def _summarize(pairs, scores):
    sections = {}
    for case, section in zip(pairs, scores["section_results"], strict=True):
        assert case.code == section["section"]
        target = {link for link in case.gold if _large(link)}
        proposals = {_link(record) for record in section["structural_candidates_found"]}
        missed = {_link(record) for record in section["missed"]}
        false_merges = [_link(record) for record in section["false"] if record["kind"] == "merge"]
        sections[case.code] = {
            "large_nonadjacent_gold": sorted(target),
            "complete_large_proposals": sorted(proposals & target),
            "exact_large_merges": sorted(target - missed),
            "false_merges": false_merges,
            "false_large_nonadjacent_merges": [link for link in false_merges if _large(link)],
        }
    totals = {key: sum(len(value[key]) for value in sections.values()) for key in next(iter(sections.values()))}
    totals["exact_merges_all_sizes"] = scores["by_relation"]["merge"]["correct"]
    return {"totals": totals, "sections": sections}


def _compare(model_paths):
    encoder = load_local_model(str(model_paths[0]))
    contextual = load_contextual_encoder(str(model_paths[1]))
    reranker = load_reranker(str(model_paths[2]))
    options = {"merge_finder": partial(semantic_merges.propose_review_merges, model=contextual)}
    if hasattr(semantic_merges, "propose_review_splits"):
        options["split_finder"] = partial(semantic_merges.propose_review_splits, model=contextual)
    matcher = partial(compare_with_report, group_finder=propose_with_phrases, **options)
    cases, metadata = load_holdout(DATA)
    older_sections = {case.code for previous in BENCHMARKS.glob("*/cfr_gold.json") if previous.parent != DATA
                      for case in load_holdout(previous.parent)[0]}
    if older_sections.intersection(case.code for case in cases):
        raise ValueError("The holdout overlaps a previously scored fixture.")
    results = evaluate(cases, encoder, reranker, matcher=matcher)
    checks = {}
    for label, directory in (("diagnostic_with_reranker", TOP_DESTINATION_DATA), ("older_regression", FRESH)):
        scores = evaluate(load_holdout(directory)[0], encoder, reranker, matcher=matcher)
        checks[label] = {"by_relation": scores["by_relation"], "sections": scores["section_results"]}
    source = Path(inspect.getfile(compare_with_report)).resolve().parent
    return {
        "dataset": metadata,
        "source_hashes": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(source.glob("*.py"))},
        "runtime": {"semantic_splits": "split_finder" in options},
        "merge_comparison": _summarize(cases, results),
        "full_evaluation": results,
        "regression_replay": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-tree", type=Path, help="Directory containing the previous reviewer package")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    model_paths = [PROJECT / ".models" / path for path in (
        "potion-base-8M", "all-MiniLM-L6-v2/onnx/model_qint8_arm64.onnx", "ms-marco-MiniLM-L6-v2",
    )]
    if args.worker:
        args.output.write_text(json.dumps(_compare(model_paths), indent=2) + "\n")
        return
    if args.previous_tree is None or not (args.previous_tree / "reviewer" / "alignment.py").is_file():
        parser.error("--previous-tree must contain the previous reviewer package.")

    previous = args.previous_tree.resolve()
    previous_result = previous / "comparison-result.json"
    env = {**os.environ, "PYTHONPATH": str(PROJECT)}
    subprocess.run([sys.executable, "-m", MODULE, "--worker", "--output", str(previous_result)],
                   cwd=previous, env=env, check=True)
    baseline = json.loads(previous_result.read_text())
    archived = json.loads((BENCHMARKS / "precision" / "results.json").read_bytes())
    for key, check in baseline.pop("regression_replay").items():
        if check != {"by_relation": archived[key]["by_relation"], "sections": archived[key]["section_results"]}:
            raise ValueError(f"The previous matcher does not reproduce the archived {key} replay.")

    current = _compare(model_paths)
    current.pop("regression_replay")
    if not current["runtime"]["semantic_splits"] or baseline["runtime"]["semantic_splits"]:
        raise ValueError("Expected one previous matcher and one updated matcher.")
    report = {
        "dataset": current.pop("dataset"),
        "previous": baseline,
        "updated": current,
        "checkpoints": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (
            model_paths[0] / "model.safetensors", model_paths[1], model_paths[2] / "onnx/model.onnx",
        )},
        "previous_replay_verified": True,
    }
    baseline.pop("dataset")
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    for name in ("previous", "updated"):
        print(name, report[name]["merge_comparison"]["totals"])


if __name__ == "__main__":
    main()
