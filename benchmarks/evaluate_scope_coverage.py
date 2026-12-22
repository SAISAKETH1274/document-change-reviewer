"""Evaluate the scope and coverage fixes on archived revisions and reflowed PDFs."""

import argparse
from functools import partial
from io import BytesIO
import json
from pathlib import Path
from textwrap import wrap
from unittest.mock import patch

from fastapi.testclient import TestClient
from pypdf import PdfReader
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

from benchmarks.evaluate_cfr import _metrics, _parts, _relation, evaluate, load_holdout
from benchmarks.evaluate_fresh import FRESH
from benchmarks.evaluate_semantic_merges import CHECKPOINT, TOP_DESTINATION_DATA
from reviewer.compare import compare_with_report
from reviewer.contextual_encoder import load_contextual_encoder
from reviewer.document import normalized
from reviewer.main import app
from reviewer.reranker import load_reranker
from reviewer.semantic_merges import propose_review_merges, propose_review_splits
from reviewer.semantics import load_local_model
from reviewer.sentence_groups import propose_with_phrases

DATA = TOP_DESTINATION_DATA.with_name("scope_coverage")


def _wording(clause):
    return " ".join(x for x in (clause.title + "." if clause.title else "", clause.text) if x)


def _render_pdf(section, clauses):
    """Reflow archived wording in a single column with the original paragraph labels."""
    stream = BytesIO()
    pdf = canvas.Canvas(stream, pagesize=LETTER, invariant=True)
    y = 745
    pdf.setFont("Helvetica", 10)
    pdf.drawString(50, y, f"§ {section} Regulatory text")
    y -= 21
    for clause in clauses:
        text = " ".join(filter(None, (clause.number, _wording(clause))))
        for line in wrap(text, width=88, break_long_words=False, break_on_hyphens=False):
            if y < 58:
                pdf.showPage()
                pdf.setFont("Helvetica", 10)
                y = 745
            pdf.drawString(50, y, line)
            y -= 14
        y -= 9
    pdf.save()
    return stream.getvalue()


def _pdf_predictions(rows, axis, registered):
    parsed = {clause["id"]: clause for row in rows for clause in row[axis]}
    available = list(registered)
    ids = {}
    for key, clause in sorted(parsed.items()):
        if not clause["evidence"]:
            continue
        actual = normalized(" ".join(x["quote"] for x in clause["evidence"]))
        match = next((old for old in available if actual in {
            normalized(_wording(old)),
            normalized(" ".join(filter(None, (old.number, _wording(old))))),
        }), None)
        ids[key] = match.id if match else -key
        if match:
            available.remove(match)
    return ids


def _evaluate_uploads(pairs):
    correct, missed, false, excerpts = set(), set(), set(), set()
    passage_hits = total_passages = 0
    with TestClient(app) as client:
        for pair in pairs:
            docs = {side: _render_pdf(pair.code, getattr(pair, side)) for side in ("before", "after")}
            response = client.post("/api/compare", files={
                side: (f"{side}.pdf", contents, "application/pdf") for side, contents in docs.items()
            })
            response.raise_for_status()
            uploaded = response.json()
            flags = ("semantic_embeddings", "contextual_merges", "contextual_splits", "cross_encoder")
            if not all(uploaded["engine"].get(flag) for flag in flags):
                raise RuntimeError(f"The PDF benchmark fell back to a different engine for § {pair.code}.")
            rows = uploaded["changes"]
            ids = [_pdf_predictions(rows, f"{side}_clauses", getattr(pair, side)) for side in docs]
            passage_hits += sum(i > 0 for mapping in ids for i in mapping.values())
            total_passages += len(pair.before) + len(pair.after)
            pages = {side: [normalized(p.extract_text(extraction_mode="layout")) for p in PdfReader(BytesIO(data)).pages]
                     for side, data in docs.items()}
            predictions = set()
            for row in rows:
                for side in docs:
                    for clause in row[f"{side}_clauses"]:
                        for evidence in clause["evidence"]:
                            n, quote = evidence["page"], normalized(evidence["quote"])
                            excerpts.add((pair.code, side, n, quote, quote in pages[side][n - 1]))
                link = tuple(tuple(mapping[i] for i in side if i in mapping)
                             for mapping, side in zip(ids, _parts(row), strict=True))
                if any(link) and row["kind"] != "review":
                    predictions.add(link)
            correct.update((pair.code, link) for link in predictions & pair.gold)
            missed.update((pair.code, link) for link in pair.gold - predictions)
            false.update((pair.code, link) for link in predictions - pair.gold)
    return {
        "extracted_passages": passage_hits,
        "expected_passages": total_passages,
        "page_quotes_verified": sum(verified for *_, verified in excerpts),
        "page_quotes_total": len(excerpts),
        "by_relation": {
            kind: _metrics(*(sum(_relation(link) == kind for _, link in group) for group in (correct, false, missed)))
            for kind in ("one_to_one", "merge", "split", "addition", "removal")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", type=Path, default=Path(".models/potion-base-8M"))
    parser.add_argument("--reranker-dir", type=Path, default=Path(".models/ms-marco-MiniLM-L6-v2"))
    parser.add_argument("--merge-checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--dataset", type=Path, default=DATA, help="Previously unscored CFR fixture directory")
    parser.add_argument("--older-regression", action="store_true", help="Also replay the earlier 13-section fixture")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    configured = {
        "SEMANTIC_MODEL_DIR": str(args.embedding_dir.resolve()),
        "CONTEXTUAL_MODEL_PATH": str(args.merge_checkpoint.resolve()),
        "RERANKER_MODEL_DIR": str(args.reranker_dir.resolve()),
        "SENTENCE_ALIGNMENT": "phrases",
    }
    encoder = load_local_model(configured["SEMANTIC_MODEL_DIR"])
    contextual = load_contextual_encoder(configured["CONTEXTUAL_MODEL_PATH"])
    reranker = load_reranker(configured["RERANKER_MODEL_DIR"])
    matcher = partial(compare_with_report, group_finder=propose_with_phrases,
                      merge_finder=partial(propose_review_merges, model=contextual),
                      split_finder=partial(propose_review_splits, model=contextual))
    dataset = args.dataset.resolve()
    fresh, metadata = load_holdout(dataset)
    diagnostic, _ = load_holdout(TOP_DESTINATION_DATA)
    previously_scored = {case.code for path in DATA.parent.glob("*/cfr_gold.json") if path.parent != dataset
                         for case in load_holdout(path.parent)[0]}
    if previously_scored.intersection(case.code for case in fresh):
        raise ValueError("At least one evaluation section was previously scored.")
    with patch.dict("os.environ", configured):
        result = {
            "data": metadata,
            "diagnostic_without_reranker": evaluate(diagnostic, encoder, matcher=matcher),
            "diagnostic_with_reranker": evaluate(diagnostic, encoder, reranker, matcher=matcher),
            "fresh_prepared": evaluate(fresh, encoder, reranker, matcher=matcher),
            "fresh_reflowed_pdf": _evaluate_uploads(fresh),
        }
        if args.older_regression:
            result["older_regression"] = evaluate(load_holdout(FRESH)[0], encoder, reranker, matcher=matcher)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    for label, metrics in result.items():
        if "by_relation" in metrics:
            print(label, {kind: (value["correct"], value["false"], value["missed"])
                          for kind, value in metrics["by_relation"].items() if kind in ("merge", "split")})
    uploads = result["fresh_reflowed_pdf"]
    print(f"PDF passages recovered {uploads['extracted_passages']}/{uploads['expected_passages']}, "
          f"page quotes verified {uploads['page_quotes_verified']}/{uploads['page_quotes_total']}")


if __name__ == "__main__":
    main()
