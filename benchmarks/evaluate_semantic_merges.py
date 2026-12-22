"""Compare contextual merge retrieval on a fresh set of real revisions."""

import argparse
from functools import partial
from importlib.metadata import version
import json
from pathlib import Path

from benchmarks.evaluate_cfr import HOLDOUT, _file_digest, evaluate, load_holdout
from benchmarks.evaluate_fresh import FRESH, METHODS, _structural_slices
from benchmarks.evaluate_sentences import CORPUS, PHRASE_CORPUS
from reviewer.compare import compare_with_report
from reviewer.contextual_encoder import ContextualEncoder
from reviewer.reranker import CrossEncoder
from reviewer.semantic_merges import propose_semantic_merges, propose_shared_span_merges, propose_top_destination_merges
from reviewer.semantics import load_local_model
from reviewer.sentence_groups import propose_with_phrases

DATA = Path(__file__).resolve().parent / "semantic_merges"
TWO_SIDED_DATA = DATA.with_name("two_sided_merges")
SHARED_SPAN_DATA = DATA.with_name("shared_span_merges")
TOP_DESTINATION_DATA = DATA.with_name("top_destination_merges")
CHECKPOINT = Path(".models/all-MiniLM-L6-v2/onnx/model_qint8_arm64.onnx")


def run(embedding_dir: Path, reranker_dir: Path, merge_checkpoint: Path, *, two_sided=False, shared_spans=False,
        top_destinations=False):
    studies = (DATA, TWO_SIDED_DATA, SHARED_SPAN_DATA, TOP_DESTINATION_DATA)
    index = max(i for i, selected in enumerate((True, two_sided, shared_spans, top_destinations)) if selected)
    cases, dataset = load_holdout(studies[index])
    prior = (HOLDOUT, FRESH, CORPUS, PHRASE_CORPUS, *studies[:index])
    previous = {case.code for corpus in prior for case in load_holdout(corpus)[0]}
    if previous.intersection(case.code for case in cases):
        raise ValueError("The benchmark contains a previously evaluated section.")
    encoder = load_local_model(str(embedding_dir))
    contextual = ContextualEncoder(merge_checkpoint)
    reranker = CrossEncoder(reranker_dir)
    encoder.encode(["Records are reviewed."])
    contextual.encode(["Records are reviewed."])
    reranker.score([("Record review", "Records are reviewed annually.")])
    versions = {}
    matchers = {
        "previous": None,
        "semantic_with_span_margin": partial(propose_semantic_merges, model=contextual),
    }
    if two_sided or shared_spans:
        matchers["semantic_two_sided"] = partial(propose_semantic_merges, model=contextual, span_sources=True)
    else:
        matchers["semantic"] = partial(propose_semantic_merges, model=contextual, require_distinct=False)
    if shared_spans:
        matchers["semantic_shared_spans"] = partial(propose_shared_span_merges, model=contextual)
    if top_destinations:
        matchers = {
            "previous": None,
            "semantic_shared_spans": partial(propose_shared_span_merges, model=contextual),
            "semantic_top_destinations": partial(propose_top_destination_merges, model=contextual),
        }
    for label, merge_finder in matchers.items():
        matcher = partial(compare_with_report, group_finder=propose_with_phrases, merge_finder=merge_finder)
        versions[label] = {}
        for method, ranker in zip(METHODS[1:], (None, reranker), strict=True):
            metrics = evaluate(cases, encoder, ranker, matcher=matcher)
            metrics["structural_slices"] = _structural_slices(cases, metrics)
            versions[label][method] = metrics
    return {
        "dataset": dataset,
        "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "model2vec", "onnxruntime", "tokenizers")},
        "checkpoints": {
            "embedding_sha256": _file_digest(embedding_dir / "model.safetensors"),
            "cross_encoder_sha256": _file_digest(reranker_dir / "onnx" / "model.onnx"),
            "contextual_encoder_sha256": _file_digest(merge_checkpoint),
            "contextual_tokenizer_sha256": _file_digest(merge_checkpoint.parent.parent / "tokenizer.json"),
        },
        "versions": versions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", type=Path, default=Path(".models/potion-base-8M"))
    parser.add_argument("--reranker-dir", type=Path, default=Path(".models/ms-marco-MiniLM-L6-v2"))
    parser.add_argument("--merge-checkpoint", type=Path, default=CHECKPOINT)
    corpus = parser.add_mutually_exclusive_group()
    corpus.add_argument("--two-sided", action="store_true", help="Compare full-source and short-span retrieval on fresh revisions")
    corpus.add_argument("--shared-spans", action="store_true", help="Evaluate merge retrieval using distinct evidence within one span")
    corpus.add_argument("--top-destinations", action="store_true", help="Evaluate retaining several destinations per source clause")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(args.embedding_dir, args.reranker_dir, args.merge_checkpoint,
                 two_sided=args.two_sided, shared_spans=args.shared_spans, top_destinations=args.top_destinations)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Version / method | Complete merges proposed | Exact merges accepted | False merges")
    for label, methods in report["versions"].items():
        for method, metrics in methods.items():
            merge = metrics["structural_slices"]["merges"]
            print(f"{label} / {method} | {merge['candidate_hits']}/{merge['gold']} | "
                  f"{merge['correct']}/{merge['gold']} | {merge['false']}")


if __name__ == "__main__":
    main()
