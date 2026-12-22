"""Exercise larger and nonadjacent groups through the PDF upload endpoint."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from benchmarks.evaluate_cfr import load_holdout
from benchmarks.evaluate_fresh import FRESH
from benchmarks.evaluate_scope_coverage import _render_pdf
from examples.make_pdfs import write_pdf
from reviewer.compare import compare_with_report
from reviewer.consolidations import RETAINED_SECTION_TEXT, propose_consolidations
from reviewer.document import Clause, Evidence, read_pdf
from reviewer.main import app
from reviewer.ordered_groups import propose_ordered_groups
from reviewer.revision_groups import propose_revision_groups
from reviewer.sentence_groups import propose_with_phrases, sentence_units


SEPARATE = [
    [
        ("1. Logging", "Technicians archive signed incident logs in the encrypted records vault."),
        ("2. Visitor badges", "Reception prints a temporary badge for visitors on arrival."),
    ],
    [
        ("3. Escalation", "Supervisors notify the regional dispatcher about unresolved alarms before departure."),
        ("4. Parking fees", "Visitors pay the posted garage fee at the kiosk."),
    ],
    [
        ("5. Recovery", "Operators restore backup archives to a sandbox and verify checksums."),
        ("6. Custody", "Investigators record custody transfers on the evidence ledger."),
    ],
]
PARTS = [SEPARATE[0][0], SEPARATE[1][0], *SEPARATE[2]]
COMBINED = [[
    ("1. End-of-shift duties", " ".join(text for _, text in PARTS)),
    SEPARATE[0][1],
    SEPARATE[1][1],
]]


class StructuralGroupTests(TestCase):
    def _upload(self, before, after):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "before.pdf", root / "after.pdf"
            write_pdf(first, before)
            write_pdf(second, after)
            with TestClient(app) as client:
                response = client.post("/api/compare", files={
                    "before": ("before.pdf", first.read_bytes(), "application/pdf"),
                    "after": ("after.pdf", second.read_bytes(), "application/pdf"),
                })
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_split_can_skip_other_clauses_and_preserves_each_page(self):
        result = self._upload(COMBINED, SEPARATE)
        groups = [item for item in result["changes"] if item["kind"] == "split"]
        self.assertEqual(len(groups), 1)
        self.assertEqual([part["id"] for part in groups[0]["after_clauses"]], [1, 3, 5, 6])
        self.assertEqual([part["heading_page"] for part in groups[0]["after_clauses"]], [1, 2, 3, 3])
        self.assertIn("Nonadjacent passages", groups[0]["alignment_signals"])
        self.assertEqual(result["counts"]["unchanged"], 2)

    def test_merge_collects_four_nonadjacent_clauses_once(self):
        result = self._upload(SEPARATE, COMBINED)
        groups = [item for item in result["changes"] if item["kind"] == "merged"]
        self.assertEqual(len(groups), 1)
        self.assertEqual([part["id"] for part in groups[0]["before_clauses"]], [1, 3, 5, 6])
        consumed = [part["id"] for row in result["changes"] for part in row["before_clauses"]]
        self.assertEqual(sorted(consumed), [1, 2, 3, 4, 5, 6])
        self.assertEqual(result["counts"]["unchanged"], 2)

    def test_sentence_alignment_recovers_a_split_with_deleted_material(self):
        first = "Technicians archive signed incident logs in the encrypted records vault and attach the timestamped inspection report."
        second = "Supervisors notify the regional dispatcher about unresolved alarms and request written confirmation before leaving the facility."
        before = [[("1. End-of-shift duties", " ".join((
            first,
            "Warehouse custodians inspect forklift batteries, pallet racks and safety barriers every afternoon.",
            second,
            "Finance administrators submit quarterly budgets and review interdepartmental travel reimbursement requests.",
        )))]]
        after = [[("1. Logging", first), SEPARATE[1][1], ("3. Escalation", second)]]
        with patch.dict("os.environ", {"SENTENCE_ALIGNMENT": "0", "SEMANTIC_MODEL_DIR": ""}):
            baseline = self._upload(before, after)
        with patch.dict("os.environ", {"SENTENCE_ALIGNMENT": "1", "SEMANTIC_MODEL_DIR": ""}):
            assisted = self._upload(before, after)
        with patch.dict("os.environ", {"SENTENCE_ALIGNMENT": "phrases", "SEMANTIC_MODEL_DIR": ""}):
            phrase_assisted = self._upload(before, after)
        self.assertFalse(baseline["engine"]["sentence_alignment"])
        self.assertEqual(baseline["counts"]["split"], 0)
        self.assertTrue(assisted["engine"]["sentence_alignment"])
        self.assertFalse(assisted["engine"]["phrase_alignment"])
        self.assertTrue(phrase_assisted["engine"]["sentence_alignment"])
        self.assertTrue(phrase_assisted["engine"]["phrase_alignment"])
        groups = [row for row in assisted["changes"] if row["kind"] == "split"]
        self.assertEqual(len(groups), 1)
        self.assertEqual([part["id"] for part in groups[0]["after_clauses"]], [1, 3])
        self.assertIn("Complementary sentence alignments", groups[0]["alignment_signals"])
        self.assertEqual(assisted["counts"]["added"], 1)

    def test_sentence_units_preserve_abbreviations(self):
        self.assertEqual(sentence_units("The U.S. office keeps reports, e.g. signed logs. Managers review them."), [
            "The U.S. office keeps reports, e.g. signed logs.", "Managers review them.",
        ])

    def test_list_introduction_does_not_turn_a_retained_clause_into_a_split(self):
        pair = next(pair for pair in load_holdout(FRESH)[0] if pair.code == "2.16")
        rows, report = compare_with_report(
            pair.before, pair.after, group_finder=propose_with_phrases, include_candidates=True,
        )
        self.assertNotIn(((1,), (1, 2)), report["candidate_links"])
        self.assertTrue(any(row["id"] == "1-1" and row["kind"] == "modified" for row in rows))
        self.assertTrue(any(row["id"] == "x-2" and row["kind"] == "added" for row in rows))

    def test_unnumbered_fragments_remain_separate_through_pdf_upload(self):
        fixture = Path(__file__).resolve().parents[1] / "benchmarks" / "precision"
        pair = next(pair for pair in load_holdout(fixture)[0] if pair.code == "1502.3")
        old_pdf = _render_pdf(pair.code, pair.before)
        new_pdf = _render_pdf(pair.code, pair.after)
        self.assertEqual(len(read_pdf(old_pdf)[0]), 7)
        with TestClient(app) as client:
            response = client.post("/api/compare", files={
                "before": ("old.pdf", old_pdf, "application/pdf"),
                "after": ("new.pdf", new_pdf, "application/pdf"),
            })
        response.raise_for_status()
        merged = [row for row in response.json()["changes"] if row["kind"] == "merged"]
        self.assertEqual(len(merged), 1)
        self.assertEqual([clause["id"] for clause in merged[0]["before_clauses"]], list(range(1, 8)))

    def test_ordered_conditions_keep_the_complete_list_introduction(self):
        pair = next(pair for pair in load_holdout(FRESH)[0] if pair.code == "25.110")
        proposals = propose_ordered_groups(pair.before, pair.after)
        self.assertIn((6, 7, 8, 9, 10, 11), [group.ids for group in proposals[8]])

    def test_definition_split_keeps_its_list_introduction(self):
        fixture = Path(__file__).resolve().parents[1] / "benchmarks" / "phrases"
        pair = next(pair for pair in load_holdout(fixture)[0] if pair.code == "431.201")
        proposals = propose_ordered_groups(pair.before, pair.after)
        self.assertIn((2, 3, 4, 5, 6), [group.ids for group in proposals[2]])

    def test_revision_evidence_recovers_full_merge_candidates(self):
        fixture = Path(__file__).resolve().parents[1] / "benchmarks" / "generalized_confirmation"
        scope, waiver = load_holdout(fixture)[0]
        retained_control = [(scope.before[1], scope.after[1])]
        scoped = propose_revision_groups(scope.after, scope.before, eligible={1}, protected={},
                                        retained_pairs=retained_control)
        self.assertEqual(scoped[1][0].ids, (1, 4, 5, 6, 7))
        self.assertLess(scoped[1][0].score, 0.63)
        self.assertEqual(propose_revision_groups(scope.after, scope.before, eligible={1}, protected={},
                                                 retained_pairs=[]), {})
        referenced = propose_revision_groups(waiver.after, waiver.before, eligible={1}, protected={},
                                             retained_pairs=[])
        self.assertEqual(referenced[1][0].ids, (2, 3, 4, 5))
        without_reference = [clause for clause in waiver.before if clause.id != 3]
        self.assertEqual(propose_revision_groups(waiver.after, without_reference, eligible={1}, protected={},
                                                 retained_pairs=[]), {})

    def test_cost_consolidation_requires_one_obligation_per_stage(self):
        fixture = Path(__file__).resolve().parents[1] / "benchmarks" / "large_nonadjacent"
        pair = next(pair for pair in load_holdout(fixture)[0] if pair.code == "14.7")
        sections = {clause.id: clause.parents[0].number for clause in pair.before}
        proposals = propose_consolidations(pair.after, pair.before, eligible={1}, protected={}, sections=sections)
        self.assertEqual(proposals[1][0].ids, (1, 6, 7, 10, 12))
        denied = pair.before[5]
        duplicate = Clause(13, denied.number, denied.title, None, denied.evidence, denied.parents)
        sections[duplicate.id] = denied.parents[0].number
        self.assertEqual(propose_consolidations(pair.after, [*pair.before, duplicate], eligible={1},
                                                protected={}, sections=sections), {})

    def test_retained_section_requires_distinctive_text_from_each_neighbor(self):
        def provision(identity, number, text):
            return Clause(identity, number, "Procedure", None, (Evidence(None, text),))

        before = [
            provision(1, "42.100", "Archive signed certificates with the regional licensing supervisor."),
            provision(2, "42.101", "Publish financial audit findings inside the quarterly governance report."),
            provision(3, "42.102", "Notify eligible applicants about scheduled hearings and administrative deadlines."),
        ]
        sections = {clause.id: clause.number for clause in before}
        target = provision(1, "42.100", " ".join(clause.text for clause in before))
        options = dict(eligible={1}, protected={}, sections=sections)
        groups = propose_consolidations([target], before, **options)
        self.assertEqual(groups[1][0].ids, (1, 2, 3))
        self.assertIn(RETAINED_SECTION_TEXT, groups[1][0].signals)
        incomplete = provision(1, "42.100", " ".join(clause.text for clause in before[:2]))
        self.assertEqual(propose_consolidations([incomplete], before, **options), {})

    def test_revised_fragment_can_have_a_distinct_ordered_anchor(self):
        fixture = Path(__file__).resolve().parents[1] / "benchmarks" / "scope_coverage"
        pair = next(pair for pair in load_holdout(fixture)[0] if pair.code == "200.202")
        self.assertEqual([group.ids for group in propose_ordered_groups(pair.before, pair.after)[1]],
                         [(1, 2, 3, 4, 5)])
