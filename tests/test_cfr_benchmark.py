"""Regression checks for the holdout and the fixed retrieval pool."""

from unittest import TestCase

from benchmarks.evaluate_cfr import load_holdout
from benchmarks.evaluate_fresh import FRESH, _nonadjacent, _size
from benchmarks.evaluate_sentences import CORPUS, PHRASE_CORPUS
from reviewer.compare import compare_with_report
from reviewer.document import parse_pages
from reviewer.sentence_groups import propose_with_phrases, propose_with_sentences


class HoldoutTests(TestCase):
    def test_phrase_holdout_includes_large_nonadjacent_groups_in_both_directions(self):
        cases, _ = load_holdout(PHRASE_CORPUS)
        larger_nonadjacent = {link for case in cases for link in case.gold if _size(link) > 2 and _nonadjacent(link)}
        self.assertTrue(any(len(old) == 1 for old, _ in larger_nonadjacent))
        self.assertTrue(any(len(new) == 1 for _, new in larger_nonadjacent))

    def test_phrase_evidence_recovers_the_rewritten_endorsement_example(self):
        cases, _ = load_holdout(CORPUS)
        endorsement = next(case for case in cases if case.code == "255.1")
        _, baseline = compare_with_report(
            endorsement.before, endorsement.after, group_finder=propose_with_sentences, include_candidates=True,
        )
        rows, revised = compare_with_report(
            endorsement.before, endorsement.after, group_finder=propose_with_phrases, include_candidates=True,
        )
        target = ((8, 9), (18,))
        self.assertNotIn(target, baseline["candidate_links"])
        self.assertTrue(set(baseline["candidate_links"]).issubset(revised["candidate_links"]))
        self.assertIn(target, revised["candidate_links"])
        merge = next(row for row in rows if row["kind"] == "merged")
        self.assertEqual([clause["id"] for clause in merge["before_clauses"]], [8, 9])
        self.assertEqual([clause["id"] for clause in merge["after_clauses"]], [18])
        self.assertIn("Distinct phrase spans", merge["alignment_signals"])

    def test_fresh_set_is_disjoint_and_exercises_large_nonadjacent_groups(self):
        original, _ = load_holdout()
        fresh, metadata = load_holdout(FRESH)
        self.assertEqual(metadata["sections"], 13)
        self.assertFalse({pair.code for pair in original} & {pair.code for pair in fresh})
        links = {link for pair in fresh for link in pair.gold}
        self.assertTrue(any(len(old) == 1 and len(new) > 2 for old, new in links))
        self.assertTrue(any(len(old) > 2 and len(new) == 1 for old, new in links))
        self.assertTrue(any(_size(link) > 2 and _nonadjacent(link) for link in links))

    def test_gold_covers_both_versions_and_includes_multi_paragraph_revisions(self):
        pairs, dataset = load_holdout()
        self.assertEqual(dataset["sections"], 14)
        self.assertEqual((dataset["old_passages"], dataset["new_passages"]), (83, 90))
        audit = next(case for case in pairs if case.code == "200.501")
        self.assertIn(((3,), (3, 4, 5, 6, 7, 8)), audit.gold)
        self.assertTrue(audit.urls["after"].endswith("#seqnum200.501"))

    def test_cross_encoder_cannot_create_new_retrieval_candidates(self):
        class FixedReranker:
            def score(self, pairs):
                return [0.8] * len(pairs)

        old = parse_pages(["1. Notice\nThe vendor must report incidents within 30 days."])
        new = parse_pages(["1. Notice\nThe vendor must report incidents within 10 days."])
        _, lexical = compare_with_report(old, new, include_candidates=True)
        rows, reranked = compare_with_report(old, new, reranker=FixedReranker(), include_candidates=True)
        self.assertEqual(lexical["candidate_links"], reranked["candidate_links"])
        self.assertIn("Cross-encoder relevance", rows[0]["alignment_signals"])
