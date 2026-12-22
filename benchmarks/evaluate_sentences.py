"""Compare unchanged clause retrieval with added sentence-level proposals."""

import argparse
from functools import partial
from importlib.metadata import version
import json
from pathlib import Path

from benchmarks.evaluate_cfr import HOLDOUT, _file_digest, evaluate, load_holdout
from benchmarks.evaluate_fresh import FRESH, METHODS, _structural_slices
from reviewer.compare import compare_with_report
from reviewer.reranker import CrossEncoder
from reviewer.semantics import load_local_model
from reviewer.sentence_groups import propose_with_phrases, propose_with_sentences

CORPUS = Path(__file__).resolve().parent / "sentences"
PHRASE_CORPUS = CORPUS.with_name("phrases")


def run(embedding_dir: Path, reranker_dir: Path, *, phrase_benchmark=False):
    corpus = PHRASE_CORPUS if phrase_benchmark else CORPUS
    cases, data = load_holdout(corpus)
    used = set()
    prior_corpora = (HOLDOUT, FRESH, CORPUS) if phrase_benchmark else (HOLDOUT, FRESH)
    for directory in prior_corpora:
        prior, _ = load_holdout(directory)
        used.update(case.code for case in prior)
    if used.intersection(case.code for case in cases):
        raise ValueError("New benchmark sections overlap a previously scored set.")

    encoder = load_local_model(str(embedding_dir))
    reranker = CrossEncoder(reranker_dir)
    encoder.encode(["Warm up the local models."])
    reranker.score([("Record review.", "Records are reviewed every year.")])

    matchers = {
        "clause": compare_with_report,
        "clause_plus_sentence": partial(compare_with_report, group_finder=propose_with_sentences),
    }
    if phrase_benchmark:
        matchers["clause_plus_sentence_and_phrase"] = partial(compare_with_report, group_finder=propose_with_phrases)
    versions = {}
    for label, matcher in matchers.items():
        versions[label] = {}
        for method, model, ranker in zip(METHODS, (None, encoder, encoder), (None, None, reranker), strict=True):
            result = evaluate(cases, model, ranker, matcher=matcher)
            result["structural_slices"] = _structural_slices(cases, result)
            versions[label][method] = result
    return {
        "dataset": data,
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
    parser.add_argument("--phrase-benchmark", action="store_true", help="Run all three matchers on the held-out phrase benchmark")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(args.embedding_dir, args.reranker_dir, phrase_benchmark=args.phrase_benchmark)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Version / method | Complete proposed | Exact accepted | False accepted | Alignment F1")
    for label, methods in report["versions"].items():
        for name, metrics in methods.items():
            score = metrics["structural_slices"]["all_structural"]
            total = score["gold"]
            print(f"{label} / {name} | {score['candidate_hits']}/{total} | {score['correct']}/{total} | "
                  f"{score['false']} | {metrics['f1']:.1%}")


if __name__ == "__main__":
    main()
