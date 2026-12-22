"""Compare the same matcher with shared-purpose candidate generation disabled and enabled."""

import argparse
from functools import partial
import json
from pathlib import Path

from benchmarks.evaluate_cfr import _file_digest, evaluate, load_holdout
from benchmarks.evaluate_large_nonadjacent import _link, _summarize
from reviewer.compare import compare_with_report
from reviewer.contextual_encoder import load_contextual_encoder
from reviewer.generalized_groups import propose_generalized_merges
from reviewer.reranker import load_reranker
from reviewer.semantic_merges import propose_review_merges, propose_review_splits
from reviewer.semantics import load_local_model
from reviewer.sentence_groups import propose_with_phrases


BENCHMARKS = Path(__file__).resolve().parent
DATA = BENCHMARKS / "generalized_groups"


def false_links(evaluation):
    return {
        (section["section"], *_link(link)): link["kind"]
        for section in evaluation["section_results"] for link in section["false"]
    }


def load_revision_matchers():
    models = BENCHMARKS.parent / ".models"
    static_path = models / "potion-base-8M"
    contextual_path = models / "all-MiniLM-L6-v2/onnx/model_qint8_arm64.onnx"
    reranker_path = models / "ms-marco-MiniLM-L6-v2"
    embeddings = load_local_model(str(static_path))
    contextual = load_contextual_encoder(str(contextual_path))
    reranker = load_reranker(str(reranker_path))
    previous = partial(
        compare_with_report, group_finder=propose_with_phrases,
        merge_finder=partial(propose_review_merges, model=contextual),
        split_finder=partial(propose_review_splits, model=contextual),
    )
    updated = partial(previous, generalized_finder=partial(
        propose_generalized_merges, model=contextual, reranker=reranker,
    ))
    checkpoints = {str(path.relative_to(models)): _file_digest(path) for path in (
        static_path / "model.safetensors", contextual_path, reranker_path / "onnx/model.onnx",
    )}
    return embeddings, reranker, previous, updated, checkpoints


def run():
    embeddings, reranker, previous, updated, checkpoints = load_revision_matchers()
    suites = {
        "confirmation": BENCHMARKS / "generalized_confirmation",
        "development": DATA,
        "diagnosis": BENCHMARKS / "large_nonadjacent",
        "ordered_regression": BENCHMARKS / "ordered_groups",
        "older_regression": BENCHMARKS / "fresh",
        "semantic_regression": BENCHMARKS / "top_destination_merges",
    }
    for directory in (suites["confirmation"], suites["development"]):
        names = {case.code for case in load_holdout(directory)[0]}
        other_names = {
            section for path in BENCHMARKS.glob("*/cfr_gold.json") if path.parent != directory
            for section in json.loads(path.read_text())["cases"]
        }
        if names & other_names:
            raise ValueError(f"Section labels overlap other fixtures: {names & other_names}")
    results = {}
    archived_replay = False
    for name, directory in suites.items():
        pairs, metadata = load_holdout(directory)
        baseline = evaluate(pairs, embeddings, reranker, matcher=previous)
        current = evaluate(pairs, embeddings, reranker, matcher=updated)
        if name == "diagnosis":
            archived = json.loads((directory / "results.json").read_text())["updated"]["full_evaluation"]
            archived_replay = all(json.loads(json.dumps(baseline[key])) == archived[key]
                                  for key in ("section_results", "by_relation", "structural_candidates"))
        old_false, new_false = false_links(baseline), false_links(current)
        results[name] = {
            "dataset": metadata,
            "previous": baseline,
            "updated": current,
            "large_nonadjacent": {
                "previous": _summarize(pairs, baseline),
                "updated": _summarize(pairs, current),
            },
            "introduced_false_links": [
                {"section": section, "kind": new_false[section, old, new], "before": old, "after": new}
                for section, old, new in sorted(new_false.keys() - old_false.keys())
            ],
            "removed_false_links": [
                {"section": section, "kind": old_false[section, old, new], "before": old, "after": new}
                for section, old, new in sorted(old_false.keys() - new_false.keys())
            ],
        }
        introduced = results[name]["introduced_false_links"]
        for label, scores in (("previous", baseline), ("updated", current)):
            print(name, label, scores["structural_candidates"], scores["by_relation"]["merge"],
                  f"all false={scores['false']}", flush=True)
        print(f"{name}: {len(introduced)} newly introduced accepted false links", flush=True)
    return {
        "checkpoints": checkpoints,
        "reviewer_source_sha256": {
            path.name: _file_digest(path) for path in sorted((BENCHMARKS.parent / "reviewer").glob("*.py"))
        },
        "previous_archived_evaluation_reproduced": archived_replay,
        "suites": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "results.json")
    arguments = parser.parse_args()
    arguments.output.write_text(json.dumps(run(), indent=2) + "\n")
