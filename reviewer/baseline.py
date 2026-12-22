"""Original greedy matcher, retained as an evaluation baseline."""

from collections import defaultdict
from difflib import SequenceMatcher
import re

from .changes import make_row
from .document import Clause, normalized

WORD = re.compile(r"\w+|[^\w\s]")


def terms(value: str) -> frozenset[str]:
    return frozenset(WORD.findall(value.casefold()))


def greedy_compare(before: list[Clause], after: list[Clause]) -> list[dict]:
    by_old = {clause.id: clause for clause in before}
    by_new = {clause.id: clause for clause in after}
    available_old = set(by_old)
    available_new = set(by_new)
    pairs: dict[int, tuple[int, bool]] = {}

    def pair(old: int, new: int, review: bool = False):
        pairs[old] = new, review
        available_old.remove(old)
        available_new.remove(new)

    def match_unique(key):
        old_groups = defaultdict(list)
        new_groups = defaultdict(list)
        for old in sorted(available_old):
            old_groups[key(by_old[old])].append(old)
        for new in sorted(available_new):
            new_groups[key(by_new[new])].append(new)
        for signature, olds in old_groups.items():
            news = new_groups.get(signature, ())
            if len(olds) == len(news) == 1:
                pair(olds[0], news[0])

    match_unique(lambda c: (normalized(c.title), normalized(c.text)))
    match_unique(lambda c: normalized(c.text) or (normalized(c.title),))

    old_options = defaultdict(list)
    new_options = defaultdict(list)
    candidates = []
    old_tokens = {i: terms(by_old[i].text) for i in available_old}
    new_tokens = {i: terms(by_new[i].text) for i in available_new}
    for old in sorted(available_old):
        a = by_old[old]
        for new in sorted(available_new):
            b = by_new[new]
            overlap = _overlap(old_tokens[old], new_tokens[new])
            same_title = bool(a.title) and normalized(a.title).casefold() == normalized(b.title).casefold()
            same_number = bool(a.number) and a.number == b.number
            if not same_title and overlap < (0.36 if same_number else 0.48):
                continue
            score = 0.57 + 0.31 * overlap if same_title else overlap * 0.91
            if same_number:
                score += 0.06
            candidates.append((score, old, new))
            old_options[old].append(score)
            new_options[new].append(score)

    def confident(score, options):
        ranked = sorted(options, reverse=True)
        return score == ranked[0] and (len(ranked) == 1 or score - ranked[1] >= 0.07)

    ranked_candidates = sorted(candidates, key=lambda v: (-v[0], v[1], v[2]))
    for score, old, new in ranked_candidates:
        if old not in available_old or new not in available_new:
            continue
        if score >= 0.68 and confident(score, old_options[old]) and confident(score, new_options[new]):
            pair(old, new)

    uncertain = [(old, new) for _, old, new in ranked_candidates if old in available_old and new in available_new]
    uncertain_old = {old for old, _ in uncertain}
    uncertain_new = {new for _, new in uncertain}
    for old, new in uncertain:
        if old in available_old and new in available_new:
            pair(old, new, review=True)

    # Only compare the order of confidently paired clauses. A preceding insertion
    # or change in pagination should not turn every following clause into a move.
    stable_old = [old for old in sorted(pairs) if not pairs[old][1]]
    stable_new = sorted(stable_old, key=lambda old: pairs[old][0])
    stationary = set()
    for block in SequenceMatcher(None, stable_old, stable_new, autojunk=False).get_matching_blocks():
        stationary.update(stable_old[block.a:block.a + block.size])

    results = []
    for clause in before:
        old = clause.id
        if old not in pairs:
            results.append(make_row("review" if old in uncertain_old else "removed", clause, None))
            continue
        new, review = pairs[old]
        target = by_new[new]
        changed = (normalized(clause.title), normalized(clause.text)) != (
            normalized(target.title), normalized(target.text)
        )
        if review:
            kind = "review"
        elif changed:
            kind = "modified"
        else:
            kind = "unchanged" if old in stationary else "moved"
        results.append(make_row(kind, clause, target))

    results.extend(
        make_row("review" if new in uncertain_new else "added", None, by_new[new])
        for new in sorted(available_new)
    )
    return results


def _overlap(first: frozenset, second: frozenset) -> float:
    return 2 * len(first & second) / max(1, len(first) + len(second))


