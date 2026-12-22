"""Regression tests for the comparison workflow and the optional model boundary."""

from io import BytesIO
from pathlib import Path
from unittest import TestCase, mock
import json

from fastapi.testclient import TestClient
from pypdf import PdfWriter
from reportlab.pdfgen import canvas

from reviewer.compare import compare
from reviewer.document import DocumentError, parse_pages, read_pdf
from reviewer.explain import explain_changes
from reviewer.main import app

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class ComparisonTests(TestCase):
    def test_demo_and_uploaded_documents_agree(self):
        with TestClient(app) as client:
            sample = client.get("/api/example")
            uploaded = client.post("/api/compare", files={
                "before": ("before.pdf", (EXAMPLES / "before.pdf").read_bytes(), "application/pdf"),
                "after": ("after.pdf", (EXAMPLES / "after.pdf").read_bytes(), "application/pdf"),
            })
            self.assertEqual(uploaded.status_code, 200)
            self.assertEqual(sample.json()["changes"], uploaded.json()["changes"])
            self.assertEqual(uploaded.json()["counts"], {
                "added": 1, "modified": 1, "moved": 1, "removed": 1, "review": 0,
                "split": 1, "merged": 1, "unchanged": 4,
            })
            change = next(row for row in uploaded.json()["changes"] if row["kind"] == "modified")
            self.assertIn("30", "".join(piece["text"] for piece in change["before_diff"] if piece["edited"]))
            self.assertIn("10", "".join(piece["text"] for piece in change["after_diff"] if piece["edited"]))
            self.assertEqual(uploaded.json()["engine"]["optimizer"], "mixed-integer optimization")
            split = next(row for row in uploaded.json()["changes"] if row["kind"] == "split")
            self.assertEqual([clause["title"] for clause in split["after_clauses"]], [
                "Backup encryption", "Recovery testing", "Credential review",
            ])
            self.assertTrue(all(clause["evidence"][0]["page"] == 3 for clause in split["after_clauses"]))
            self.assertIn("Nonadjacent passages", split["alignment_signals"])
            merge = next(row for row in uploaded.json()["changes"] if row["kind"] == "merged")
            self.assertEqual([clause["id"] for clause in merge["before_clauses"]], [8, 10])
            self.assertEqual(merge["before_diff"], [])

    def test_invalid_pdf_fails_at_entry_point(self):
        with TestClient(app) as client:
            result = client.post("/api/compare", files={
                "before": ("garbage.pdf", b"%PDF- not a real document", "application/pdf"),
                "after": ("after.pdf", (EXAMPLES / "after.pdf").read_bytes(), "application/pdf"),
            })
        self.assertEqual(result.status_code, 422)
        self.assertIn("Previous version", result.json()["detail"])

    def test_password_protected_and_blank_pdf(self):
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        output = BytesIO()
        writer.write(output)
        with self.assertRaisesRegex(DocumentError, "No selectable text"):
            read_pdf(output.getvalue())
        writer.encrypt("test-password")
        output = BytesIO()
        writer.write(output)
        with self.assertRaisesRegex(DocumentError, "Password-protected"):
            read_pdf(output.getvalue())

    def test_multipage_clause_preserves_exact_text_by_page(self):
        before = parse_pages(["1. Access\nOriginal wording.", "Continuation.", "2. Review\nSend a report."])
        after = parse_pages(["1. Access\nUpdated wording.", "Continuation.", "2. Review\nSend a report."])
        rows = compare(before, after)
        self.assertEqual([row["kind"] for row in rows], ["modified", "unchanged"])
        self.assertEqual(rows[0]["after"]["evidence"], (
            {"page": 1, "quote": "Updated wording."},
            {"page": 2, "quote": "Continuation."},
        ))

    def test_pdf_preserves_subsections_parent_scope_and_page_quotes(self):
        buffer = BytesIO()
        pdf = canvas.Canvas(buffer)
        pdf.drawString(50, 750, "1. Incident reporting")
        pdf.drawString(50, 720, "(a) Regional office duties")
        pdf.drawString(50, 690, "(1) Report failures under section")
        pdf.showPage()
        pdf.drawString(50, 750, "422 of this chapter and retain the notification.")
        pdf.drawString(50, 720, "(b) Supervisors must record corrective action.")
        pdf.save()
        clauses, pages, blank = read_pdf(buffer.getvalue())
        self.assertEqual((pages, blank), (2, []))
        self.assertEqual([c.number for c in clauses], ["1", "(a)", "(1)", "(b)"])
        child = clauses[2]
        self.assertEqual([scope.number for scope in child.parents], ["1", "(a)"])
        self.assertEqual(child.parents[-1].text, "Regional office duties")
        self.assertEqual([(e.page, e.quote) for e in child.evidence], [
            (1, "(1) Report failures under section"),
            (2, "422 of this chapter and retain the notification."),
        ])
        self.assertEqual([scope.number for scope in clauses[-1].parents], ["1"])

    def test_wrapped_cfr_citation_is_not_a_heading(self):
        clauses = parse_pages(["1. Patents\n(c) Follow the applicable regulations under\n"
                               "37 CFR part 401.\n(d) Retain the relevant records."])
        self.assertEqual([clause.number for clause in clauses], ["1", "(c)", "(d)"])
        self.assertEqual(clauses[1].text, "Follow the applicable regulations under 37 CFR part 401.")

    def test_pdf_reflow_does_not_create_a_split(self):
        def pdf(*lines):
            buffer = BytesIO()
            document = canvas.Canvas(buffer)
            for index, line in enumerate(lines):
                document.drawString(50, 750 - 18 * index, line)
            document.save()
            return buffer.getvalue()

        first = "(a) The operator must inspect the seals."
        second = "(b) The operator must log exceptions."
        with TestClient(app) as client:
            response = client.post("/api/compare", files={
                "before": ("before.pdf", pdf("1. Site duties", first + " " + second), "application/pdf"),
                "after": ("after.pdf", pdf("1. Site duties", first, second), "application/pdf"),
            })
        response.raise_for_status()
        self.assertEqual(response.json()["counts"]["unchanged"], 3)
        self.assertEqual(response.json()["counts"]["split"], 0)

    def test_inherited_scope_change_is_visible_on_retained_obligation(self):
        before = parse_pages(["1. Contractors\n(a) Retain records for seven years."])
        after = parse_pages(["1. Employees\n(a) Retain records for seven years."])
        rows = compare(before, after)
        self.assertEqual([(row["id"], row["kind"]) for row in rows], [("1-1", "modified"), ("2-2", "modified")])
        child = rows[-1]
        self.assertEqual(child["kind"], "modified")
        self.assertIn("Parent provision changed", child["alignment_signals"])

    def test_a_failed_reranker_leaves_other_retrieval_enabled(self):
        class RankingFailed:
            def score(self, pairs):
                raise RuntimeError("test model failed")

        with mock.patch.dict("os.environ", {"RERANKER_MODEL_DIR": "/configured/model"}), \
             mock.patch("reviewer.main.load_reranker", return_value=RankingFailed()):
            result = TestClient(app).get("/api/example")
        self.assertEqual(result.status_code, 200)
        report = result.json()
        self.assertFalse(report["engine"]["cross_encoder"])
        self.assertIn("cross-encoder could not score", " ".join(report["notices"]))
        self.assertEqual(report["counts"]["merged"], 1)

    def test_repeated_clause_is_not_paired_confidently(self):
        before = parse_pages(["1. Review One\nReview quarterly.\n2. Review Two\nReview quarterly."])
        after = parse_pages(["3. New Review\nReview quarterly."])
        rows = compare(before, after)
        self.assertEqual([row["kind"] for row in rows], ["review", "review"])
        self.assertTrue(all(row["alternatives"] for row in rows))

    def test_invalid_embedding_configuration_uses_lexical_matching(self):
        with mock.patch.dict("os.environ", {"SEMANTIC_MODEL_DIR": "/missing-test-model-dir"}):
            with TestClient(app) as client:
                response = client.get("/api/example")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["engine"]["semantic_embeddings"])
        self.assertIn("lexical matching", response.json()["notices"][0])

    def test_ollama_only_accepts_notes_for_known_modified_ids(self):
        rows = compare(
            parse_pages(["1. Notice\nNotify the review team within ten working days."]),
            parse_pages(["1. Notice\nNotify the review team within five working days."]),
        )
        reply = {"response": json.dumps({"notes": [
            {"id": "1-1", "summary": "The notice period was shortened."},
            {"id": "unknown", "summary": "This should be dropped."},
        ]})}
        with mock.patch("reviewer.explain.urlopen") as request:
            request.return_value.__enter__.return_value = BytesIO(json.dumps(reply).encode())
            summaries, failed = explain_changes(rows, "local-test-model")
        self.assertFalse(failed)
        self.assertEqual(summaries, {"1-1": "The notice period was shortened."})

    def test_ollama_unavailability_preserves_deterministic_rows(self):
        rows = compare(
            parse_pages(["1. Notice\nNotify the review team within ten working days."]),
            parse_pages(["1. Notice\nNotify the review team within five working days."]),
        )
        with mock.patch("reviewer.explain.urlopen", side_effect=TimeoutError):
            self.assertEqual(explain_changes(rows, "local-test-model"), ({}, True))
        self.assertEqual(rows[0]["kind"], "modified")
