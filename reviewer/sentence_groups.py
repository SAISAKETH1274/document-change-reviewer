"""Propose structural matches from complementary sentence alignments."""

from dataclasses import dataclass
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .document import Clause, normalized
from .structural import Group, MAX_GROUP_PARTS, propose_groups

MAX_UNITS_PER_CLAUSE = 10
PART_SHORTLIST = 12
SEARCH_WIDTH = 20
EXTRA_GROUPS = 3
MIN_SENTENCE_SIMILARITY = 0.39
PHRASE_LENGTH = 3
CONTENT_WORD = re.compile(r"[^\W\d_]{2,}")
BOUNDARY = re.compile(r'(?<=[.!?;])\s+(?=[“"‘\'(A-Z0-9])')
ABBREVIATION = re.compile(
    r"\b(?:[A-Z](?:\.[A-Z])+|e\.\s*g|i\.\s*e|etc|Dr|Mr|Ms|Mrs|Prof|No|Sec|Fig)\.$",
    re.I,
)
LIST_PROMPT = re.compile(
    r"\b(?:address|comprise|consist of|contain|include|set forth|the following|as follows)\s*(?::|—|--)$",
    re.I,
)


def sentence_units(text: str) -> list[str]:
    """Keep abbreviations intact and retain all text if the unit budget is exceeded."""
    text = normalized(text)
    if not text:
        return []
    offsets = [0, *(match.end() for match in BOUNDARY.finditer(text)
                    if not ABBREVIATION.search(text[max(0, match.start() - 18):match.start()])), len(text)]
    units = [text[a:b].strip() for a, b in zip(offsets, offsets[1:])]
    if len(units) <= MAX_UNITS_PER_CLAUSE:
        return units
    bounds = [i * len(units) // MAX_UNITS_PER_CLAUSE for i in range(MAX_UNITS_PER_CLAUSE + 1)]
    return [" ".join(units[a:b]) for a, b in zip(bounds, bounds[1:])]


def is_list_prompt(unit: str) -> bool:
    return len(unit.split()) <= 14 and LIST_PROMPT.search(unit) is not None


def is_list_context(text: str) -> bool:
    units = sentence_units(text)
    body = " ".join(unit for unit in units if not is_list_prompt(unit))
    words = set(CONTENT_WORD.findall(body.casefold()))
    return any(is_list_prompt(unit) for unit in units) and len(words) <= 12 and not (
        words & {"must", "may", "shall"}
    )


def _index(clauses: list[Clause]):
    documents, spans = [], {}
    for clause in clauses:
        units = sentence_units(clause.text or clause.title)
        # A short prompt pointing into a list cannot establish that a
        # substantive requirement moved into its own provision.
        units = [unit for unit in units if not is_list_prompt(unit)]
        spans[clause.id] = slice(len(documents), len(documents) + len(units))
        documents.extend(units)
    return documents, spans


def _vectors(documents, analyzer, ngrams):
    try:
        return TfidfVectorizer(
            analyzer=analyzer, ngram_range=ngrams, sublinear_tf=True, max_features=30_000,
        ).fit_transform(documents)
    except ValueError:
        return None


@dataclass(frozen=True)
class Member:
    identity: int
    support: np.ndarray
    precision: float
    units: int


def propose_with_sentences(single: list[Clause], divided: list[Clause]) -> dict[int, list[Group]]:
    """Keep clause proposals and add a bounded number of new sentence-backed ones."""
    existing = propose_groups(single, divided)
    if not single or len(divided) < 2:
        return existing
    left, left_spans = _index(single)
    right, right_spans = _index(divided)
    if not left or not right:
        return existing
    documents = left + right
    word = _vectors(documents, "word", (1, 2))
    char = _vectors(documents, "char_wb", (3, 5))
    for identity, span in left_spans.items():
        if span.stop - span.start < 2:
            continue
        # Score only one source clause against the opposite document at a time.
        similarities = np.zeros((span.stop - span.start, len(right)))
        for vectors, weight in ((word, 0.4), (char, 0.6)):
            if vectors is not None:
                similarities += weight * (vectors[span] @ vectors[len(left):].T).toarray()
        weights = np.array([min(24, max(4, len(unit.split()))) for unit in left[span]], dtype=float)
        weights /= weights.sum()
        members = _shortlist(similarities, right_spans, weights)
        accepted = existing.get(identity, [])
        old_ids = {group.ids for group in accepted}
        additional = [group for group in _search(members, weights) if group.ids not in old_ids]
        if additional:
            existing[identity] = accepted + additional[:EXTRA_GROUPS]
    return existing


def _shortlist(similarities, spans, weights):
    ranked = []
    for identity, span in spans.items():
        local = similarities[:, span]
        if not local.size:
            continue
        precision = float(local.max(axis=0).mean())
        support = local.max(axis=1)
        support[support < MIN_SENTENCE_SIMILARITY] = 0.0
        coverage = float(support @ weights)
        if precision >= 0.36 and coverage >= 0.055 and support.max() >= 0.49:
            ranked.append((0.55 * precision + 0.45 * coverage,
                           Member(identity, support, precision, span.stop - span.start)))
    ranked.sort(key=lambda item: (-item[0], item[1].identity))
    return sorted((member for _, member in ranked[:PART_SHORTLIST]), key=lambda member: member.identity)


def _search(members, weights, *, phrase_evidence=False):
    coverage_floor = 0.32 if phrase_evidence else 0.48
    precision_floor = 0.38 if phrase_evidence else 0.4
    intercept = 0.435 if phrase_evidence else 0.40
    signal = "Distinct phrase spans" if phrase_evidence else "Complementary sentence alignments"
    candidates = []
    beam = [(member,) for member in members]
    individual_coverage = {member.identity: float(member.support @ weights) for member in members}
    for size in range(2, min(MAX_GROUP_PARTS, len(members)) + 1):
        expanded = []
        for partial in beam:
            for member in members:
                if member.identity <= partial[-1].identity:
                    continue
                group = (*partial, member)
                support = np.vstack([item.support for item in group])
                coverage = float(support.max(axis=0) @ weights)
                precision = sum(item.precision * item.units for item in group) / sum(item.units for item in group)
                gain = coverage - max(individual_coverage[item.identity] for item in group)
                quality = 0.66 * coverage + 0.34 * precision - 0.01 * (size - 2)
                ids = tuple(item.identity for item in group)
                expanded.append((quality, ids, group))
                if coverage < coverage_floor or precision < precision_floor or gain < 0.105:
                    continue
                # Every component must improve coverage of at least one source
                # sentence. Multiple copies of the same support add no evidence.
                distinctive = [
                    float(np.maximum(row - np.delete(support, i, axis=0).max(axis=0), 0) @ weights)
                    for i, row in enumerate(support)
                ]
                if min(distinctive) < 0.045:
                    continue
                score = min(0.96, intercept + 0.55 * quality + 0.13 * min(0.22, gain))
                signals = [signal, f"{size} component clauses"]
                if any(b > a + 1 for a, b in zip(ids, ids[1:])):
                    signals.append("Nonadjacent passages")
                candidates.append(Group(ids, score, tuple(signals)))
        beam = [group for _, _, group in sorted(expanded, key=lambda item: (-item[0], item[1]))[:SEARCH_WIDTH]]
        if not beam:
            break
    return sorted(candidates, key=lambda group: (-group.score, group.ids))


def _phrases(clause: Clause):
    words = [word for word in CONTENT_WORD.findall(normalized(clause.text or clause.title).casefold())
             if word not in ENGLISH_STOP_WORDS]
    return len(words), [tuple(words[i:i + PHRASE_LENGTH]) for i in range(len(words) - PHRASE_LENGTH + 1)]


def _covered(phrases, common):
    return {position for i, phrase in enumerate(phrases) if phrase in common
            for position in range(i, i + PHRASE_LENGTH)}


def propose_with_phrases(single: list[Clause], divided: list[Clause]) -> dict[int, list[Group]]:
    """Add groups with independent ordered phrase spans, including within a sentence."""
    existing = propose_with_sentences(single, divided)
    if not single or len(divided) < 2:
        return existing
    targets = [(clause.id, *_phrases(clause)) for clause in divided]
    for clause in single:
        length, source = _phrases(clause)
        if length < 10:
            continue
        source_keys = set(source)
        ranked = []
        for identity, count, phrases in targets:
            common = source_keys.intersection(phrases)
            if len(common) < 2:
                continue
            positions = _covered(source, common)
            precision = len(_covered(phrases, common)) / count
            coverage = len(positions) / length
            if precision < 0.27 or coverage < 0.045 or len(positions) < 5:
                continue
            support = np.zeros(length)
            support[list(positions)] = 1
            ranked.append((0.55 * precision + 0.45 * coverage, Member(identity, support, precision, count)))
        ranked.sort(key=lambda item: (-item[0], item[1].identity))
        members = sorted((member for _, member in ranked[:PART_SHORTLIST]), key=lambda member: member.identity)
        weights = np.full(length, 1 / length)
        accepted = existing.get(clause.id, [])
        prior_ids = {group.ids for group in accepted}
        extra = [group for group in _search(members, weights, phrase_evidence=True) if group.ids not in prior_ids]
        if extra:
            existing[clause.id] = accepted + extra[:EXTRA_GROUPS]
    return existing
