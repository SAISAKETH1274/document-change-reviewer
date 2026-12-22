"""Bounded search for one-to-many alignments across a document."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import log1p
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .baseline import terms
from .document import Clause

MAX_GROUP_PARTS = 8
SHORTLIST_SIZE = 14
BEAM_WIDTH = 32
GROUPS_PER_CLAUSE = 6


@dataclass(frozen=True)
class Group:
    ids: tuple[int, ...]
    score: float
    signals: tuple[str, ...]


@dataclass(frozen=True)
class Partial:
    parts: tuple[int, ...]
    words: frozenset[str]
    strength: float


def _words(clause: Clause) -> frozenset[str]:
    return frozenset(
        word for word in terms(f"{clause.title} {clause.text}")
        if word.isalnum() and word not in ENGLISH_STOP_WORDS
    )


def propose_groups(single: list[Clause], divided: list[Clause]) -> dict[int, list[Group]]:
    if not single or len(divided) < 2:
        return {}
    parts = {clause.id: _words(clause) for clause in divided}
    lists = _list_blocks(divided)
    frequency = Counter(term for words in parts.values() for term in words)
    weights = {word: 1 + log1p(len(parts) / count) for word, count in frequency.items()}
    missing_weight = 1 + log1p(len(parts))

    @lru_cache(maxsize=4096)
    def mass(words: frozenset[str]) -> float:
        return sum(weights.get(word, missing_weight) for word in sorted(words))

    result = {}
    for clause in single:
        whole = _words(clause)
        if len(whole) < 5:
            continue
        target_mass = mass(whole)
        shortlist = _shortlist(whole, parts, target_mass, mass)
        if len(shortlist) < 2:
            continue
        candidates = _beam_search(whole, shortlist, parts, target_mass, mass, lists)
        if candidates:
            result[clause.id] = candidates
    return result


def _shortlist(whole, parts, target_mass, mass):
    ranked = []
    for identity, words in parts.items():
        common = whole & words
        if len(common) < 2:
            continue
        evidence = mass(common)
        precision = evidence / mass(words)
        recall = evidence / target_mass
        if precision >= 0.39 and recall >= 0.045:
            ranked.append((identity, 0.6 * precision + 0.4 * recall))
    # Use global lexical support rather than a window around the source position.
    return sorted(identity for identity, _ in sorted(ranked, key=lambda item: (-item[1], item[0]))[:SHORTLIST_SIZE])


def _list_blocks(clauses: list[Clause]) -> list[frozenset[int]]:
    blocks = []
    for index, parent in enumerate(clauses):
        if not parent.text.rstrip().endswith(":"):
            continue
        numbers = re.fullmatch(r"\([a-z]+\)", parent.number) is not None
        children = []
        for clause in clauses[index + 1:]:
            expected = parent.id + len(children) + 1
            subordinate = (
                clause.number == f"({len(children) + 1})" if numbers
                else bool(parent.number) and clause.number.startswith(parent.number + ".")
            )
            if clause.id != expected or not subordinate:
                break
            children.append(clause.id)
        if len(children) >= 2:
            blocks.append(frozenset([parent.id, *children]))
    return blocks


def _beam_search(whole, shortlist, parts, target_mass, mass, lists):
    hits = {i: whole & parts[i] for i in shortlist}
    single_quality = {
        i: 2 * mass(hits[i]) / (target_mass + mass(parts[i]))
        for i in shortlist
    }
    beam = [Partial((i,), parts[i], single_quality[i]) for i in shortlist]
    candidates = {}

    def consider(identities, wording):
        size = len(identities)
        matched = mass(whole & wording)
        recall = matched / target_mass
        precision = matched / mass(wording)
        similarity = 2 * precision * recall / (precision + recall)
        gain = similarity - max(single_quality[j] for j in identities)
        complete_lists = [block for block in lists if block <= set(identities)]
        supported_list_members = frozenset().union(*complete_lists)
        quality = 0.65 * similarity + 0.35 * recall - 0.014 * (size - 2)
        quality += min(0.09, 0.055 * len(complete_lists))
        if recall < 0.58 or precision < 0.42 or gain < 0.048:
            return quality
        # Shared language is common in list introductions and their children.
        # Accept it only when the complete list is present and each member
        # independently passed the shortlist's lexical support threshold.
        for j in identities:
            if j in supported_list_members:
                continue
            other_hits = frozenset().union(*(hits[k] for k in identities if k != j))
            if mass(hits[j] - other_hits) / target_mass < 0.025:
                return quality
        score = min(0.97, 0.34 + 0.61 * quality + min(gain, 0.16) * 0.14)
        signals = ["Complementary clause text", f"{size} component clauses"]
        if complete_lists:
            signals.append("Complete enumerated list")
        if any(b > a + 1 for a, b in zip(identities, identities[1:])):
            signals.append("Nonadjacent passages")
        candidates[identities] = Group(identities, score, tuple(signals))
        return quality

    # Score contiguous runs independently of beam pruning. A complete list can
    # contain a repeated lead-in that has little gain in a partial beam state.
    for start, first in enumerate(shortlist):
        for end in range(start + 1, min(len(shortlist), start + MAX_GROUP_PARTS)):
            if shortlist[end] != first + end - start:
                break
            ids = tuple(shortlist[start:end + 1])
            consider(ids, frozenset().union(*(parts[i] for i in ids)))
    for size in range(2, min(MAX_GROUP_PARTS, len(shortlist)) + 1):
        expanded = []
        for partial in beam:
            for i in shortlist:
                if i <= partial.parts[-1] or mass(hits[i] - partial.words) / target_mass < 0.025:
                    continue
                identities = (*partial.parts, i)
                wording = partial.words | parts[i]
                quality = consider(identities, wording)
                expanded.append(Partial(identities, wording, quality))
        beam = sorted(expanded, key=lambda partial: (-partial.strength, partial.parts))[:BEAM_WIDTH]
        if not beam:
            break
    return sorted(candidates.values(), key=lambda group: (-group.score, group.ids))[:GROUPS_PER_CLAUSE]
