"""Replay candidate fixes on the same fixtures and compare accepted false-link identities."""

import argparse
import inspect
import json
from pathlib import Path

from benchmarks.evaluate_cfr import _file_digest, evaluate, load_holdout
from benchmarks.evaluate_generalized_groups import BENCHMARKS, false_links, load_revision_matchers
from reviewer.compare import compare_with_report


FIXTURES = (
    "generalized_confirmation", "generalized_groups", "large_nonadjacent", "ordered_groups",
    "fresh", "top_destination_merges", "phrases", "sentences", "scope_coverage", "precision",
)


def run(fixtures=FIXTURES):
    embeddings, reranker, _, matcher, checkpoints = load_revision_matchers()
    source = Path(inspect.getfile(compare_with_report)).resolve().parent
    suites = {}
    for name in fixtures:
        pairs, dataset = load_holdout(BENCHMARKS / name)
        scores = evaluate(pairs, embeddings, reranker, matcher=matcher)
        suites[name] = {"dataset": dataset, "evaluation": scores}
        print(name, scores["structural_candidates"], f"{scores['false']} accepted false links", flush=True)
    return {
        "checkpoints": checkpoints,
        "reviewer_source_sha256": {path.name: _file_digest(path) for path in sorted(source.glob("*.py"))},
        "suites": suites,
    }


def changes(before, after):
    if before["checkpoints"] != after["checkpoints"]:
        raise ValueError("Both runs must use identical checkpoints.")
    suites = {}
    for name in after["suites"]:
        previous, updated = (run["suites"][name] for run in (before, after))
        if previous["dataset"] != updated["dataset"]:
            raise ValueError(f"The data changed between runs for {name}.")
        old, new = (run["evaluation"] for run in (previous, updated))
        old_false, new_false = map(false_links, (old, new))
        suites[name] = {
            "dataset": previous["dataset"],
            "previous": {key: old[key] for key in ("structural_candidates", "by_relation", "false")},
            "updated": {key: new[key] for key in ("structural_candidates", "by_relation", "false")},
            "introduced_false_links": [
                {"section": section, "kind": new_false[section, left, right], "before": left, "after": right}
                for section, left, right in sorted(new_false.keys() - old_false.keys())
            ],
            "removed_false_links": [
                {"section": section, "kind": old_false[section, left, right], "before": left, "after": right}
                for section, left, right in sorted(old_false.keys() - new_false.keys())
            ],
            "updated_sections": new["section_results"],
        }
    return {
        "checkpoints": after["checkpoints"],
        "previous_source_sha256": before["reviewer_source_sha256"],
        "updated_source_sha256": after["reviewer_source_sha256"],
        "suites": suites,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, help="Raw replay from the previous reviewer package")
    parser.add_argument("--fixture", action="append", help="Benchmark directory name, repeat to select several")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay = run(args.fixture or FIXTURES)
    if args.previous:
        replay = changes(json.loads(args.previous.read_text()), replay)
    args.output.write_text(json.dumps(replay, indent=2) + "\n")
