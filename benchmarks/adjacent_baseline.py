"""The original adjacent-pair proposal and review policies for comparisons."""

from reviewer.alignment import ACCEPT, MARGIN, Edge, _conflicts, _content, _overlap
from reviewer.document import Clause
from reviewer.structural import Group


def propose_adjacent(single: list[Clause], divided: list[Clause]) -> dict[int, list[Group]]:
    terms_by_id = {clause.id: _content(clause.text) for clause in divided}
    result = {}
    for whole in single:
        whole_terms = _content(whole.text)
        if len(whole_terms) < 6:
            continue
        groups = []
        for a, b in zip(divided, divided[1:]):
            if b.id != a.id + 1:
                continue
            first, second = terms_by_id[a.id], terms_by_id[b.id]
            if min(len(first), len(second)) < 3:
                continue
            if min(len(whole_terms & (first - second)), len(whole_terms & (second - first))) < 2:
                continue
            if min(len(whole_terms & first) / len(first), len(whole_terms & second) / len(second)) < 0.58:
                continue
            combined = _overlap(whole_terms, first | second)
            gain = combined - max(_overlap(whole_terms, first), _overlap(whole_terms, second))
            if combined >= 0.73 and gain >= 0.15:
                groups.append(Group((a.id, b.id), 0.44 + 0.51 * combined,
                                    ("Complementary clause text", "Adjacent sections")))
        result[whole.id] = sorted(groups, key=lambda group: (-group.score, group.ids))[:3]
    return result


def original_review(edge: Edge, alternatives: list[Edge], _selected: list[Edge]) -> bool:
    if edge.score < ACCEPT:
        return True
    competing = [
        other.score for other in alternatives
        if other != edge and other.structural == edge.structural and _conflicts(edge, other)
    ]
    return bool(competing and edge.score - max(competing) < MARGIN)
