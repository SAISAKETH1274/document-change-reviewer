"""Check semantic retrieval, span competition and global merge selection."""

from functools import partial
from pathlib import Path
from unittest import TestCase

import numpy as np

from benchmarks.evaluate_cfr import load_holdout
from reviewer.alignment import Edge, _optimize, needs_review, rerank
from reviewer.compare import compare_with_report
from reviewer.document import Clause, Evidence, Scope, parse_pages
from reviewer.generalized_groups import SCOPE_CONSOLIDATION, SHARED_PURPOSE, propose_generalized_merges
from reviewer.semantic_merges import (
    _coverage_groups,
    _retain_corroborated_spans,
    propose_semantic_merges,
    propose_shared_span_merges,
    propose_top_destination_merges,
)


BEFORE = [
    "1. Tracking\nAffix an identifier beside each shipping crate.",
    "2. Grounds\nWater gardens every Tuesday while the weather is dry.",
    "3. Delivery\nContact the consignee if the freight arrives behind schedule.",
    "4. Payroll\nFile salary totals with the accounting department.",
    "5. Evidence\nSave a signed acknowledgment showing the cargo was received.",
]
TARGET = [
    "Attach a tracking label to every container before dispatch.",
    "Tell receivers about late deliveries.",
    "Keep a receipt bearing the recipient's signature as proof of delivery.",
]


class SemanticMergeTests(TestCase):
    def test_generalized_merge_requires_each_member_to_prefer_the_broader_rule(self):
        sources = [
            Clause(identity, "", "", None, (Evidence(None, f"Inspect ladder rungs at {site}."),),
                   (Scope(site, site, None),))
            for identity, site in ((1, "depots"), (3, "warehouses"), (5, "workshops"))
        ]
        broad = Clause(1, "", "", None, (Evidence(None, "Inspect ladder equipment at all work sites."),))
        rival = Clause(2, "", "", None, (Evidence(None, "Inspect ladder locks during transport."),))

        class Encoder:
            def encode(self, texts):
                return np.array([(0.7, 0.7) if text == rival.text else (1.0, 0.0) for text in texts])

        class Reranker:
            score_for_rival = 0.3

            def score(self, pairs):
                return [0.85 if target == broad.text else
                        self.score_for_rival if source == sources[-1].text else 0.3
                        for source, target in pairs]

        reranker = Reranker()
        options = dict(eligible={1}, model=Encoder(), reranker=reranker)
        groups = propose_generalized_merges([broad, rival], sources, **options)
        self.assertEqual(groups[1][0].ids, (1, 3, 5))
        self.assertIn(SHARED_PURPOSE, groups[1][0].signals)
        reranker.score_for_rival = 0.83
        self.assertEqual(propose_generalized_merges([broad, rival], sources, **options), {})

    def test_repeated_scope_can_corroborate_a_broader_multi_span_scope(self):
        sources = [
            Clause(identity, "", "", None, (
                Evidence(None, f"The provisions of this section apply to building operations at {site}."),
            ), (Scope(site, site, None),))
            for identity, site in ((1, "depots"), (3, "warehouses"), (5, "workshops"))
        ]
        broad = Clause(1, "", "", None, (Evidence(None,
            "The provisions of this subpart apply to building operations in all locations, "
            "including locations supervised by an outside contractor, and during construction of new facilities.",
        ),))
        rival = Clause(2, "", "", None, (Evidence(None, "Review personnel files once per year."),))

        class Encoder:
            def encode(self, texts):
                return np.array([(0.0, 1.0) if text == rival.text else (1.0, 0.0) for text in texts])

        class Reranker:
            def score(self, pairs):
                return [0.66 if target == broad.text else 0.2 for _, target in pairs]

        groups = propose_generalized_merges([broad, rival], sources, eligible={1}, model=Encoder(), reranker=Reranker())
        self.assertEqual(groups[1][0].ids, (1, 3, 5))
        self.assertIn(SCOPE_CONSOLIDATION, groups[1][0].signals)

    def test_multiple_spans_per_source_count_toward_group_coverage(self):
        scores = np.kron(np.eye(3), np.full((1, 3), 0.85))
        groups = _coverage_groups(scores, [1, 4, 6], np.zeros(3, dtype=bool))
        self.assertEqual(groups[0].ids, (1, 4, 6))

    def test_repeated_condition_does_not_add_a_redundant_merge_member(self):
        eligibility = np.array([True, True, True])
        similarities = np.array([[0, 0, 0.92, 0], [0.97, 0.74, 0.76, 0], [0, 0, 0, 0.82]])
        distinct = similarities.copy()
        distinct[1, 2] = 0
        registration = {"active", "registration", "maintain", "current"}
        source_terms = [registration, registration | {"award", "recipient"}, {"make", "alternate"}]
        target_terms = [{"award"}, {"recipient"}, registration, {"make", "alternate"}]
        scores, corroborated = _retain_corroborated_spans(
            distinct, similarities, similarities.max(axis=1), eligibility, source_terms, target_terms,
        )
        groups = _coverage_groups(scores, [1, 2, 4], corroborated)
        self.assertEqual([group.ids for group in groups], [(2, 4)])

    def test_repeated_duty_can_merge_across_two_scopes(self):
        duty = "(1) Inspect storage access controls weekly."
        before = parse_pages([f"1. Local procedures\n(a) Branch offices\n{duty}\n(b) Headquarters\n{duty}"])
        wider = parse_pages([f"1. Local procedures\n(a) Branch offices and headquarters\n{duty}"])
        unchanged = parse_pages([f"1. Local procedures\n(a) Branch offices\n{duty}"])
        rows, engine = compare_with_report(before, wider, include_candidates=True)
        link = ((3, 5), (3,))
        self.assertIn(link, engine["candidate_links"])
        self.assertTrue(any(row["kind"] == "merged" and row["id"] == "3,5-3" for row in rows))
        _, engine = compare_with_report(before, unchanged, include_candidates=True)
        self.assertNotIn(link, engine["candidate_links"])

    def test_verbatim_match_can_compete_with_a_supported_consolidation(self):
        fixture = Path(__file__).resolve().parents[1] / "benchmarks" / "top_destination_merges"
        pair = next(pair for pair in load_holdout(fixture)[0] if pair.code == "35.643")
        rows, report = compare_with_report(pair.before, pair.after, include_candidates=True)
        self.assertIn(((22,), (16,)), report["candidate_links"])
        self.assertIn(((22, 35), (16,)), report["candidate_links"])
        self.assertTrue(any(row["kind"] == "merged" and row["id"] == "22,35-16" for row in rows))

    def test_nearby_one_to_one_competitor_defers_a_merge(self):
        group = Edge((1, 2), (1,), 0.72, ("group evidence",))
        single = Edge((1,), (1,), 0.81, ("pair evidence",))
        selected, _ = _optimize([group, single])
        self.assertEqual(selected, [group])
        self.assertTrue(needs_review(group, [group, single], selected))

    def test_high_group_relevance_cannot_hide_a_weak_component(self):
        old = parse_pages(["1. Invoices\nKeep invoices.\n2. Watering\nWater the garden."])
        new = parse_pages(["1. Records\nFile the supplier invoices."])
        group = Edge((1, 2), (1,), 0.75, ())

        class FixedReranker:
            def score(self, pairs):
                self.pairs = pairs
                return [0.99, 0.95, 0.20]

        model = FixedReranker()
        [reranked] = rerank([group], {c.id: c for c in old}, {c.id: c for c in new}, model)
        self.assertEqual(len(model.pairs), 3)
        self.assertEqual(reranked.score, group.score)
        semantic = Edge(group.old, group.new, group.score, ("Separate evidence within a shared span",))
        [reranked] = rerank([semantic], {c.id: c for c in old}, {c.id: c for c in new}, model)
        self.assertTrue(needs_review(reranked, [reranked], [reranked]))

    def test_top_destinations_pass_a_second_choice_to_global_assignment(self):
        invoices = "Keep signed supplier invoices for auditing."
        backups = "Verify backup archives by restoring sample files."
        competing = "Verify backup archives before the end of each shift."
        before = parse_pages([f"1. Invoices\n{invoices}\n2. Backup checks\n{backups}"])
        after = parse_pages([
            f"1. Records\nStore signed supplier invoices, and restore sample files from backup archives."
            f"\n2. Backup inventory\n{competing}",
        ])
        embeddings = {
            invoices: [1, 0, 0],
            backups: [0, 1, 0],
            "Store signed supplier invoices": [1, 0, 0],
            "and restore sample files from backup archives.": [0, 0.8, 0.6],
            competing: [0, 1, 0],
        }

        class FixedEncoder:
            def encode(self, texts):
                return np.asarray([embeddings[text] for text in texts], dtype=float)

        model = FixedEncoder()
        self.assertEqual(propose_shared_span_merges(after, before, model=model), {})
        rows, report = compare_with_report(
            before, after, include_candidates=True, group_finder=lambda *_: {},
            merge_finder=partial(propose_top_destination_merges, model=model),
        )
        self.assertIn(((1, 2), (1,)), report["candidate_links"])
        self.assertEqual(report["optimizer"], "mixed-integer optimization")
        merge = next(row for row in rows if row["kind"] == "merged")
        self.assertIn("Competing destination candidates", merge["alignment_signals"])
        used = [clause["id"] for row in rows for clause in row["before_clauses"]]
        self.assertEqual(sorted(used), [1, 2])

    def test_shared_span_requires_separate_evidence_for_each_component(self):
        invoices = "Keep signed supplier invoices for auditing."
        backups = "Verify backup archives by restoring sample files."
        duplicate = "Retain signed supplier invoices for auditing."
        target = "Store signed supplier invoices, and restore sample files from backup archives."
        before = parse_pages([f"1. Invoices\n{invoices}\n2. Backup checks\n{backups}"])
        after = parse_pages([f"1. Records procedure\n{target}"])
        embeddings = {
            invoices: [1, 0],
            backups: [0, 1],
            duplicate: [1, 0],
            "Store signed supplier invoices": [1, 0],
            "and restore sample files from backup archives.": [0, 1],
        }

        class FixedEncoder:
            def encode(self, texts):
                return np.asarray([embeddings[text] for text in texts], dtype=float)

        model = FixedEncoder()
        self.assertEqual(propose_semantic_merges(after, before, model=model, span_sources=True), {})
        rows, report = compare_with_report(
            before, after, include_candidates=True, group_finder=lambda *_: {},
            merge_finder=partial(propose_shared_span_merges, model=model),
        )
        self.assertIn(((1, 2), (1,)), report["candidate_links"])
        merge = next(row for row in rows if row["kind"] == "merged")
        self.assertIn("Separate evidence within a shared span", merge["alignment_signals"])

        repeated = parse_pages([f"1. Invoices\n{invoices}\n2. Invoice copies\n{duplicate}"])
        self.assertEqual(propose_shared_span_merges(after, repeated, model=model), {})

    def test_two_sided_matching_uses_the_relevant_sentence_from_each_old_clause(self):
        source = [line + " Department managers also file uniform reimbursement forms." if i in (0, 2, 4) else line
                  for i, line in enumerate(BEFORE)]
        before = parse_pages(["\n".join(source)])
        after = parse_pages(["1. Procedure\n" + " ".join(TARGET)])
        base_vectors = np.eye(4)
        relevant = {line.split("\n", 1)[1]: base_vectors[i] for i, line in enumerate(BEFORE[::2])}
        relevant.update(zip(TARGET, base_vectors[:3], strict=True))

        class FixedEncoder:
            def encode(self, texts):
                return np.stack([relevant.get(text, base_vectors[3]) for text in texts])

        matcher = partial(propose_semantic_merges, model=FixedEncoder())
        self.assertEqual(matcher(after, before), {})
        rows, engine = compare_with_report(
            before, after, merge_finder=partial(matcher, span_sources=True), include_candidates=True,
        )
        self.assertIn(((1, 3, 5), (1,)), engine["candidate_links"])
        merge = next(row for row in rows if row["kind"] == "merged")
        self.assertIn("Matched local spans on both sides", merge["alignment_signals"])

    def test_three_nonadjacent_paraphrases_can_form_a_merge(self):
        before = parse_pages(["\n".join(BEFORE)])
        after = parse_pages(["1. Procedure\n" + " ".join(TARGET)])
        embeddings = {
            text: np.eye(len(BEFORE))[axis]
            for axis, texts in enumerate(zip(
                [clause.text for clause in before], [TARGET[0], "", TARGET[1], "", TARGET[2]], strict=True,
            ))
            for text in texts if text
        }

        class FixedEncoder:
            def encode(self, texts):
                return np.stack([embeddings[text] for text in texts])

        rows, report = compare_with_report(
            before, after, include_candidates=True,
            merge_finder=partial(propose_semantic_merges, model=FixedEncoder()),
        )
        group = ((1, 3, 5), (1,))
        self.assertIn(group, report["candidate_links"])
        merge = next(row for row in rows if row["kind"] == "merged")
        self.assertIn("Distinct semantic spans", merge["alignment_signals"])
        self.assertEqual([clause["id"] for clause in merge["before_clauses"]], [1, 3, 5])

        # The assigned spans remain highly similar, but source clauses 1 and 3
        # now explain the same spans and give no independent evidence.
        identical = np.array([1, 0, 1, 0, 0])
        embeddings[before[0].text] = embeddings[before[2].text] = identical
        self.assertIn(1, propose_semantic_merges(after, before, model=FixedEncoder(), require_distinct=False))
        self.assertEqual(propose_semantic_merges(after, before, model=FixedEncoder()), {})
