"""Classify aligned passages and return inspectable source evidence."""

from dataclasses import asdict
from difflib import SequenceMatcher

from .alignment import align, needs_review
from .changes import make_row
from .document import Clause, normalized
from .generalized_groups import SCOPE_CONSOLIDATION, SHARED_PURPOSE
from .structural import propose_groups

EVENTS = ("modified", "added", "removed", "moved", "split", "merged", "review", "unchanged")


def compare(before: list[Clause], after: list[Clause], model=None) -> list[dict]:
    return compare_with_report(before, after, model)[0]


def compare_with_report(
    before: list[Clause], after: list[Clause], model=None, *,
    allow_groups=True, reranker=None, include_candidates=False,
    group_finder=propose_groups, merge_finder=None, split_finder=None, generalized_finder=None,
    review_policy=needs_review,
):
    old = {clause.id: clause for clause in before}
    new = {clause.id: clause for clause in after}
    exact, selected, candidates, optimizer = align(
        before, after, model, allow_groups, reranker, group_finder=group_finder,
        merge_finder=merge_finder, split_finder=split_finder, generalized_finder=generalized_finder,
    )
    uncertain = {edge for edge in selected if review_policy(edge, candidates, selected)}
    stationary = _stationary(exact + [edge for edge in selected if edge not in uncertain])
    left_over, right_over = set(old), set(new)
    rows = []
    for edge in exact + selected:
        first = [old[identity] for identity in edge.old]
        second = [new[identity] for identity in edge.new]
        context_changed = len(first) == len(second) == 1 and _parent_wording(first[0]) != _parent_wording(second[0])
        left_over.difference_update(edge.old)
        right_over.difference_update(edge.new)
        if edge in uncertain:
            kind = "review"
        elif len(first) > 1:
            kind = "merged"
        elif len(second) > 1:
            kind = "split"
        elif _wording(first[0]) != _wording(second[0]) or context_changed:
            kind = "modified"
        else:
            kind = "unchanged" if first[0].id in stationary else "moved"
        alternatives = _alternatives(edge.old, edge.new, candidates, old, new, edge) if kind == "review" else []
        signals = (*edge.signals, "Parent provision changed") if context_changed else edge.signals
        rows.append(_result(kind, first, second, edge.score, signals, alternatives))

    uncertain_old = {identity for edge in uncertain for identity in edge.old}
    uncertain_new = {identity for edge in uncertain for identity in edge.new}
    generalized_old = {identity for edge in selected if {SCOPE_CONSOLIDATION, SHARED_PURPOSE}.intersection(edge.signals)
                       for identity in edge.old}
    displaced = [edge for edge in candidates if edge.structural and edge not in selected
                 and generalized_old.intersection(edge.old)]
    displaced_old = {identity for edge in displaced for identity in edge.old}
    displaced_new = {identity for edge in displaced for identity in edge.new}
    for identity in sorted(left_over):
        plausible = identity in displaced_old or any(
            identity in edge.old and uncertain_new.intersection(edge.new) for edge in candidates
        )
        alternatives = _alternatives((identity,), (), candidates, old, new) if plausible else []
        rows.append(_result("review" if plausible else "removed", [old[identity]], [], alternatives=alternatives))
    for identity in sorted(right_over):
        plausible = identity in displaced_new or any(
            identity in edge.new and uncertain_old.intersection(edge.old) for edge in candidates
        )
        alternatives = _alternatives((), (identity,), candidates, old, new) if plausible else []
        rows.append(_result("review" if plausible else "added", [], [new[identity]], alternatives=alternatives))

    rows.sort(key=lambda row: (
        row["before"]["id"] if row["before"] else len(old) + 1,
        row["after"]["id"] if row["after"] else 0,
    ))
    engine = {
        "optimizer": optimizer,
        "semantic_embeddings": model is not None,
        "candidate_count": len(candidates),
    }
    if include_candidates:
        engine["candidate_links"] = [(edge.old, edge.new) for edge in exact + candidates]
    return rows, engine


def _stationary(edges) -> set[int]:
    pairs = {e.old[0]: e.new[0] for e in edges if not e.structural}
    a = sorted(pairs)
    b = sorted(pairs, key=pairs.get)
    return {identity for block in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
            for identity in a[block.a:block.a + block.size]}


def _wording(clause: Clause) -> tuple[str, str]:
    return normalized(clause.title), normalized(clause.text)


def _parent_wording(clause: Clause) -> tuple[str, ...]:
    return tuple(normalized(scope.text).casefold() for scope in clause.parents if scope.text)


def _alternatives(old_ids, new_ids, candidates, old, new, chosen=None):
    competing = [edge for edge in candidates if edge != chosen and (
        set(old_ids).intersection(edge.old) or set(new_ids).intersection(edge.new)
    )]
    return [{
        "before": [_reference(old[identity]) for identity in edge.old],
        "after": [_reference(new[identity]) for identity in edge.new],
        "score": round(edge.score, 3),
    } for edge in sorted(competing, key=lambda edge: (-edge.score, edge.old, edge.new))[:3]]


def _reference(clause):
    return {
        "id": clause.id,
        "title": clause.title or clause.text[:90],
        "page": clause.heading_page or (clause.evidence[0].page if clause.evidence else None),
    }


def _result(kind, before, after, score=None, signals=(), alternatives=()):
    row = make_row(kind, before[0] if before else None, after[0] if after else None)
    if len(before) > 1 or len(after) > 1:
        row["id"] = ",".join(str(c.id) for c in before) + "-" + ",".join(str(c.id) for c in after)
        row["before_diff"] = []
        row["after_diff"] = []
    row["before_clauses"] = [asdict(clause) for clause in before]
    row["after_clauses"] = [asdict(clause) for clause in after]
    row["alignment_score"] = round(score, 3) if score is not None else None
    row["alignment_signals"] = list(signals)
    row["alternatives"] = list(alternatives)
    return row
