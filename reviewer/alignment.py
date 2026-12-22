"""Hybrid retrieval and global, disjoint clause alignment."""

from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_matrix
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from .baseline import terms
from .consolidations import POSSIBLE_DEFECT_DUTIES, POSSIBLE_RESOURCE_DUTIES
from .document import Clause, normalized
from .ordered_groups import propose_anchored_insertions, propose_conditional_groups, propose_ordered_groups
from .revision_groups import BROADER_SCOPE, propose_revision_groups
from .scoped_groups import propose_scoped_groups
from .semantics import EmbeddingError, RerankingError
from .structural import propose_groups

ACCEPT = 0.63
CANDIDATE = 0.44
MARGIN = 0.075
TOP_EDGES = 6
RERANK_DELTA = 0.28


@dataclass(frozen=True)
class Edge:
    old: tuple[int, ...]
    new: tuple[int, ...]
    score: float
    signals: tuple[str, ...]

    @property
    def weight(self) -> float:
        # A structural match must beat the alternatives, including leaving a clause
        # unmatched. The size factor rewards coverage without counting it twice.
        extra_parts = len(self.old) + len(self.new) - 2
        return (self.score - CANDIDATE) * (1 + min(1.05, 0.35 * extra_parts))

    @property
    def structural(self) -> bool:
        return len(self.old) + len(self.new) > 2


def align(before: list[Clause], after: list[Clause], model=None, allow_groups=True, reranker=None,
          *, group_finder=propose_groups, merge_finder=None, split_finder=None, generalized_finder=None):
    remaining_old = {c.id: c for c in before}
    remaining_new = {c.id: c for c in after}
    exact = []

    def anchor(key):
        old_keys, new_keys = defaultdict(list), defaultdict(list)
        for clause in remaining_old.values():
            old_keys[key(clause)].append(clause.id)
        for clause in remaining_new.values():
            new_keys[key(clause)].append(clause.id)
        for signature, old in old_keys.items():
            new = new_keys.get(signature, ())
            if len(old) == len(new) == 1:
                exact.append(Edge(tuple(old), tuple(new), 1.0, ("Exact wording",)))
                del remaining_old[old[0]]
                del remaining_new[new[0]]

    anchor(lambda c: (normalized(c.title), normalized(c.text)))
    anchor(lambda c: normalized(c.text) or (normalized(c.title),))

    left, right = list(remaining_old.values()), list(remaining_new.values())
    singles = candidate_edges(left, right, model) if left and right else []
    section_pairs = _renamed_sections(left, right, before, after, exact)
    if section_pairs:
        singles = [edge for edge in singles if (edge.old, edge.new) not in section_pairs]
        singles.extend(section_pairs.values())
    structural = {}
    if allow_groups and (left or right):
        proposals = [
            *_group_edges(left, right, split=True, group_finder=group_finder),
            *_group_edges(right, left, split=False, group_finder=group_finder),
            *_group_edges(before, after, split=True, group_finder=propose_scoped_groups),
            *_group_edges(after, before, split=False, group_finder=propose_scoped_groups),
            *_group_edges(before, after, split=True, group_finder=propose_ordered_groups),
            *_group_edges(after, before, split=False, group_finder=propose_ordered_groups),
            *_group_edges(before, after, split=True, group_finder=propose_conditional_groups),
            *_group_edges(after, before, split=False, group_finder=propose_conditional_groups),
            *_group_edges(before, after, split=True, group_finder=propose_anchored_insertions),
            *_group_edges(after, before, split=False, group_finder=propose_anchored_insertions),
        ]
        reserved_old = {edge.old[0]: edge.new[0] for edge in exact}
        reserved_new = {edge.new[0]: edge.old[0] for edge in exact}
        if exact:
            with_anchors = [
                *_group_edges(before, after, split=True, group_finder=group_finder),
                *_group_edges(after, before, split=False, group_finder=group_finder),
            ]
            proposals.extend(edge for edge in with_anchors if any(reserved_old.get(i) in edge.new for i in edge.old))
        if merge_finder is not None:
            proposals.extend(_group_edges(after, before, split=False, group_finder=merge_finder))
        if split_finder is not None:
            # A verbatim surviving provision already accounts for the old body.
            # Require ordered or hierarchical evidence to treat a related new
            # paragraph as part of a split rather than an addition.
            proposals.extend(edge for edge in _group_edges(before, after, split=True, group_finder=split_finder)
                             if edge.old[0] not in reserved_old)
        for edge in proposals:
            # A consolidation may contain a verbatim match. An unrelated
            # group must still leave both ends of a verbatim match together.
            if any(i in reserved_old and reserved_old[i] not in edge.new for i in edge.old):
                continue
            if any(i in reserved_new and reserved_new[i] not in edge.old for i in edge.new):
                continue
            key = edge.old, edge.new
            prior = structural.get(key)
            if prior is not None:
                edge = replace(edge, score=max(edge.score, prior.score),
                               signals=tuple(dict.fromkeys((*prior.signals, *edge.signals))))
            structural[key] = edge
    structural = _prefer_complete_runs(structural)
    contested_old = {i for edge in structural.values() for i in edge.old}
    contested_new = {i for edge in structural.values() for i in edge.new}
    contested = [edge for edge in exact if edge.old[0] in contested_old and edge.new[0] in contested_new]
    exact = [edge for edge in exact if edge not in contested]
    candidates = singles + list(structural.values())
    if candidates and reranker is not None:
        candidates = rerank(candidates, {c.id: c for c in before}, {c.id: c for c in after}, reranker)
        candidates = list(_prefer_complete_runs({(edge.old, edge.new): edge for edge in candidates}).values())
    if allow_groups and generalized_finder is not None and len(left) >= 3:
        explained = {i for edge in candidates if edge.structural and edge.score >= 0.78 for i in edge.new}
        eligible = remaining_new.keys() - explained
        groups = generalized_finder(after, left, eligible=eligible)
        positions = {(edge.old, edge.new): i for i, edge in enumerate(candidates)}
        for identity, proposals in groups.items():
            for group in proposals:
                edge = Edge(group.ids, (identity,), group.score, group.signals)
                position = positions.get((edge.old, edge.new))
                if position is None:
                    candidates.append(edge)
                else:
                    prior = candidates[position]
                    candidates[position] = replace(edge, score=max(edge.score, prior.score),
                                                   signals=tuple(dict.fromkeys(prior.signals + edge.signals)))
    if allow_groups and len(left) >= 3 and right:
        eligible = remaining_new.keys() - {
            identity for edge in candidates if edge.structural and edge.score >= 0.78 for identity in edge.new
        }
        old_by_id, new_by_id = ({clause.id: clause for clause in side} for side in (before, after))
        retained = [edge for edge in (*exact, *candidates) if not edge.structural and edge.score >= ACCEPT]
        protected = {
            identity: {edge.old[0] for edge in retained if edge.new != (identity,)}
            for identity in eligible
        }
        groups = propose_revision_groups(after, left, eligible=eligible, protected=protected,
                                         retained_pairs=[(old_by_id[e.old[0]], new_by_id[e.new[0]]) for e in retained])
        existing = {(edge.old, edge.new) for edge in candidates}
        for identity, proposals in groups.items():
            candidates.extend(Edge(group.ids, (identity,), group.score, group.signals)
                              for group in proposals if (group.ids, (identity,)) not in existing)
    candidates += contested
    selected, optimizer = _optimize(candidates) if candidates else ([], "none")
    return exact, selected, candidates, optimizer


def _renamed_sections(left, right, before, after, anchors):
    old_headings, new_headings = (
        {(clause.number, normalized(clause.title)): clause.id for clause in clauses
         if clause.number and clause.title and not clause.text}
        for clauses in (left, right)
    )
    if not old_headings or not new_headings:
        return {}
    old, new = ({clause.id: clause for clause in clauses} for clauses in (before, after))
    by_old, by_new = defaultdict(set), defaultdict(set)
    for edge in anchors:
        a, b = old[edge.old[0]], new[edge.new[0]]
        if not a.text or not a.parents or not b.parents:
            continue
        first, second = a.parents[0], b.parents[0]
        if first.number != second.number:
            continue
        old_id = old_headings.get((first.number, normalized(first.text)))
        new_id = new_headings.get((second.number, normalized(second.text)))
        if old_id is not None and new_id is not None:
            by_old[old_id].add(new_id)
            by_new[new_id].add(old_id)
    return {((old_id,), (new_id,)): Edge((old_id,), (new_id,), 0.83, ("Same section number and retained obligation",))
            for old_id, targets in by_old.items() for new_id in targets
            if len(targets) == len(by_new[new_id]) == 1}


def _prefer_complete_runs(structural):
    # A shorter group is redundant when an ordered run already accounts for its
    # members and supplies independent evidence for the omissions.
    runs = [edge for edge in structural.values() if any(signal.startswith("Ordered ") for signal in edge.signals)]
    return {key: edge for key, edge in structural.items() if not any(
        run.score >= edge.score and (
            (run.old == edge.old and set(edge.new) < set(run.new))
            or (run.new == edge.new and set(edge.old) < set(run.old))
        ) for run in runs
    )}


def rerank(candidates, before, after, reranker):
    def passage(clauses, identities):
        return "\n".join(" ".join((clauses[i].title, clauses[i].text)).strip() for i in identities)

    pairs = [(passage(before, edge.old), passage(after, edge.new)) for edge in candidates]
    component_ranges = {}
    for index, (edge, (left, right)) in enumerate(zip(candidates, list(pairs), strict=True)):
        if not edge.structural or any(signal.startswith("Ordered ") for signal in edge.signals):
            continue
        start = len(pairs)
        if len(edge.old) > 1:
            pairs.extend((passage(before, (identity,)), right) for identity in edge.old)
        else:
            pairs.extend((left, passage(after, (identity,))) for identity in edge.new)
        component_ranges[index] = slice(start, len(pairs))
    try:
        scores = np.asarray(reranker.score(pairs))
        if scores.shape != (len(pairs),) or not np.isfinite(scores).all():
            raise ValueError("Expected one finite score per passage pair.")
    except (RuntimeError, TypeError, ValueError) as error:
        raise RerankingError("The local cross-encoder could not score the candidate links.") from error
    reranked = []
    for index, edge in enumerate(candidates):
        score = float(scores[index])
        weak_semantic_member = False
        if index in component_ranges:
            # Topic similarity of an entire group must not hide a member
            # receiving little support. The retrieval score still stands.
            weakest = float(scores[component_ranges[index]].min())
            score = min(score, max(0.5, weakest + 0.20))
            weak_semantic_member = weakest < 0.45 and bool(edge.signals) and edge.signals[0] in {
                "Separate evidence within a shared span", "Complementary evidence across multiple spans",
                "Matched local spans on both sides", "Distinct semantic spans",
            }
        adjusted = edge.score + RERANK_DELTA * (score - 0.5)
        ceiling = ACCEPT - 0.01 if weak_semantic_member else 0.995
        reranked.append(replace(edge, score=min(ceiling, max(0.0, adjusted)),
                                signals=(*edge.signals, "Cross-encoder relevance")))
    return reranked


def _cosine(documents: list[str], split: int, *, analyzer: str, ngrams: tuple[int, int]):
    try:
        vectors = TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams, sublinear_tf=True).fit_transform(documents)
    except ValueError:
        return np.zeros((split, len(documents) - split))
    return (vectors[:split] @ vectors[split:].T).toarray()


def candidate_edges(left: list[Clause], right: list[Clause], model=None) -> list[Edge]:
    documents = [c.text or c.title for c in left + right]
    word = _cosine(documents, len(left), analyzer="word", ngrams=(1, 2))
    char = _cosine(documents, len(left), analyzer="char_wb", ngrams=(3, 5))
    semantic = None
    if model is not None:
        try:
            vectors = normalize(model.encode(documents, max_length=512))
        except (RuntimeError, TypeError, ValueError) as error:
            raise EmbeddingError("The local encoder could not compare these PDFs.") from error
        semantic = np.clip(vectors[:len(left)] @ vectors[len(left):].T, 0, 1)
    left_terms = [_content(c.text) for c in left]
    right_terms = [_content(c.text) for c in right]
    edges = []
    by_old, by_new = defaultdict(list), defaultdict(list)

    for i, a in enumerate(left):
        for j, b in enumerate(right):
            title = _overlap(terms(a.title), terms(b.title))
            same_title = bool(a.title) and normalized(a.title).casefold() == normalized(b.title).casefold()
            same_number = bool(a.number) and a.number == b.number
            overlap = _overlap(left_terms[i], right_terms[j])
            lexical = float(0.45 * word[i, j] + 0.55 * char[i, j])
            score = 0.46 * lexical + 0.32 * overlap + 0.18 * title + 0.04 * same_number
            signals = []
            if same_title:
                score = max(score, 0.46 + 0.35 * max(lexical, overlap))
                signals.append("Same heading")
            elif title >= 0.5:
                signals.append("Similar headings")
            if overlap >= 0.45 or lexical >= 0.5:
                signals.append("Shared wording")
            if semantic is not None and semantic[i, j] >= 0.72:
                similarity = float(semantic[i, j])
                semantic_score = 0.42 + 0.70 * (similarity - 0.72) + 0.18 * lexical + 0.05 * title
                if semantic_score > score:
                    score = semantic_score
                signals.append("Semantic similarity")
            if score <= CANDIDATE:
                continue
            edge = Edge((a.id,), (b.id,), score, tuple(signals))
            edges.append(edge)
            by_old[a.id].append(edge)
            by_new[b.id].append(edge)

    retained = set()
    for candidates in (*by_old.values(), *by_new.values()):
        retained.update(sorted(candidates, key=lambda edge: (-edge.score, edge.old, edge.new))[:TOP_EDGES])
    return [edge for edge in edges if edge in retained]


def _content(text: str) -> frozenset[str]:
    return frozenset(word for word in terms(text) if word.isalnum() and word not in ENGLISH_STOP_WORDS)


def _overlap(left: frozenset, right: frozenset) -> float:
    return 2 * len(left & right) / max(1, len(left) + len(right))


def _group_edges(single: list[Clause], divided: list[Clause], *, split: bool, group_finder) -> list[Edge]:
    edges = []
    for identity, groups in group_finder(single, divided).items():
        for group in groups:
            original = (identity,)
            old, new = (original, group.ids) if split else (group.ids, original)
            edges.append(Edge(old, new, group.score, group.signals))
    return edges


def _single_assignment(edges: list[Edge]) -> list[Edge]:
    lookup = {(edge.old[0], edge.new[0]): edge for edge in edges if not edge.structural}
    if not lookup:
        return []
    left = sorted({old for old, _ in lookup})
    right = sorted({new for _, new in lookup})
    old_i = {old: i for i, old in enumerate(left)}
    new_i = {new: j for j, new in enumerate(right)}
    weights = np.zeros((len(left), len(right) + len(left)))
    for (old, new), edge in lookup.items():
        weights[old_i[old], new_i[new]] = edge.weight
    rows, cols = linear_sum_assignment(weights, maximize=True)
    return [lookup[left[i], right[j]] for i, j in zip(rows, cols) if j < len(right) and weights[i, j] > 0]


def _optimize(edges: list[Edge]) -> tuple[list[Edge], str]:
    if not any(edge.structural for edge in edges):
        return _single_assignment(edges), "linear assignment"

    index = {}
    rows, cols = [], []
    for column, edge in enumerate(edges):
        for side, ids in (("old", edge.old), ("new", edge.new)):
            for clause in ids:
                rows.append(index.setdefault((side, clause), len(index)))
                cols.append(column)
    restrictions = coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(len(index), len(edges))
    ).tocsc()
    result = milp(
        c=-np.array([edge.weight for edge in edges]),
        integrality=np.ones(len(edges)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(restrictions, 0, 1),
        options={"time_limit": 3},
    )
    if result.x is None:
        return _single_assignment(edges), "linear assignment fallback"
    chosen = np.flatnonzero(result.x > 0.99)
    if np.any(restrictions[:, chosen].sum(axis=1) > 1):
        return _single_assignment(edges), "linear assignment fallback"
    return [edges[i] for i in chosen], "mixed-integer optimization" if result.success else "bounded mixed-integer optimization"


def _conflicts(first: Edge, second: Edge) -> bool:
    return bool(set(first.old).intersection(second.old) or set(first.new).intersection(second.new))


def needs_review(edge: Edge, alternatives: list[Edge], selected: list[Edge]) -> bool:
    if edge.score < ACCEPT or {BROADER_SCOPE, POSSIBLE_DEFECT_DUTIES, POSSIBLE_RESOURCE_DUTIES}.intersection(edge.signals):
        return True
    for other in alternatives:
        if other == edge:
            continue
        if not _conflicts(edge, other):
            continue
        if edge.structural or other.structural:
            # Score the competing hypothesis against all selected matches it
            # would displace, including matches on either side of the group.
            displaced = sum(match.weight for match in selected if _conflicts(match, other))
            gap = displaced - other.weight
        else:
            gap = edge.score - other.score
        if gap < MARGIN:
            return True
    return False
