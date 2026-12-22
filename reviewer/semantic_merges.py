"""Propose larger nonadjacent merges from distinct embedded spans."""

from collections import Counter
from itertools import combinations
import re

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.preprocessing import normalize

from .semantics import ContextualEmbeddingError
from .sentence_groups import is_list_context, sentence_units
from .structural import Group, MAX_GROUP_PARTS

MIN_PARTS = 3
SHORTLIST = 10
TOP_DESTINATIONS = 3
MAX_SPAN_WORDS = 22
MIN_SIMILARITY = 0.62
MIN_MARGIN = 0.035
MIN_SPAN_MARGIN = 0.025
SUBSPAN_BOUNDARY = re.compile(r"[,;:]\s+|\s+(?=and\b|or\b|unless\b|until\b|while\b|including\b|provided that\b)")


def _evidence_slots(spans):
    """Each slot has one parent span, and slots within a parent do not overlap."""
    slots = []
    for parent, span in enumerate(spans):
        pieces = SUBSPAN_BOUNDARY.split(span)
        start = len(slots)
        pending = []
        for piece in pieces:
            pending.extend(piece.split())
            if len(pending) >= 3:
                slots.append((parent, " ".join(pending)))
                pending = []
        if pending:
            if len(slots) > start:
                index, wording = slots[-1]
                slots[-1] = index, wording + " " + " ".join(pending)
            else:
                slots.append((parent, " ".join(pending)))
    return slots


def _anchor_terms(text):
    words = re.findall(r"[^\W\d_]{4,}", text.casefold())
    return {word[:6] for word in words if word not in ENGLISH_STOP_WORDS}


def _spans(text, *, shorten=False):
    spans = []
    for sentence in sentence_units(text):
        if len(sentence.split()) < 24:
            spans.append(sentence)
            continue
        phrases = re.split(r"[,;:]\s+|\s+and\s+", sentence)
        start = len(spans)
        pending = []
        for phrase in phrases:
            pending.extend(phrase.split())
            if len(pending) >= 6:
                spans.append(" ".join(pending))
                pending = []
        if pending:
            if len(spans) > start:
                spans[-1] += " " + " ".join(pending)
            else:
                spans.append(" ".join(pending))
    if shorten:
        smaller = []
        for span in spans:
            words = span.split()
            count = (len(words) + MAX_SPAN_WORDS - 1) // MAX_SPAN_WORDS
            smaller.extend(" ".join(words[i * len(words) // count:(i + 1) * len(words) // count])
                           for i in range(count))
        if len(smaller) > MAX_GROUP_PARTS * 2:
            last = len(smaller) - 1
            smaller = [smaller[i * last // (MAX_GROUP_PARTS * 2 - 1)] for i in range(MAX_GROUP_PARTS * 2)]
        return smaller
    return spans[:MAX_GROUP_PARTS * 2]


def propose_semantic_merges(targets, sources, *, model, require_distinct=True, span_sources=False,
                            share_target=False, keep_alternatives=False, cover_multiple=False, encodings=None):
    """Give each source passage its own target span and reject vague matches."""
    min_parts = 2 if share_target or cover_multiple else MIN_PARTS
    if not targets or len(sources) < min_parts:
        return {}
    span_sources = span_sources or share_target
    target_spans = [_spans(clause.text or clause.title, shorten=span_sources) for clause in targets]
    layout = [_evidence_slots(spans) if share_target else list(enumerate(spans)) for spans in target_spans]
    if not any(len(slots) >= min_parts for slots in layout):
        return {}
    source_spans = [
        _spans(clause.text or clause.title, shorten=True) if span_sources else [clause.text or clause.title]
        for clause in sources
    ]
    strings = [span for spans in source_spans for span in spans]
    split = len(strings)
    strings.extend(text for slots in layout for _, text in slots)
    try:
        key = tuple(strings)
        if encodings is not None and key in encodings:
            vectors = encodings[key]
        else:
            vectors = normalize(model.encode(strings))
            if encodings is not None:
                encodings[key] = vectors
    except (RuntimeError, TypeError, ValueError) as error:
        raise ContextualEmbeddingError("The local encoder could not compare merge spans.") from error
    offsets = np.cumsum([0, *map(len, layout)])
    source_offsets = np.cumsum([0, *map(len, source_spans)])
    target_vectors = vectors[split:]
    # Reduce by source clause immediately instead of keeping a full span-pair matrix.
    similarities = np.zeros((len(sources), len(target_vectors)))
    anchors = {}
    if share_target or cover_multiple:
        target_terms = [_anchor_terms(wording) for slots in layout for _, wording in slots]
    if cover_multiple:
        clause_terms = [_anchor_terms(clause.text or clause.title) for clause in sources]
    for j, (a, b) in enumerate(zip(source_offsets, source_offsets[1:])):
        local = vectors[a:b] @ target_vectors.T
        similarities[j] = np.clip(local.max(axis=0, initial=0), 0, 1)
        if share_target:
            source_terms = [_anchor_terms(span) for span in source_spans[j]]
            for col in np.flatnonzero(similarities[j] >= MIN_SIMILARITY):
                matched = set().union(*(source_terms[row] for row in np.flatnonzero(local[:, col] >= MIN_SIMILARITY)))
                anchors[j, col] = matched & target_terms[col]
    affinities = np.column_stack([
        similarities[:, a:b].max(axis=1) if b > a else np.zeros(len(sources))
        for a, b in zip(offsets, offsets[1:])
    ])
    eligible_targets = affinities >= MIN_SIMILARITY
    if keep_alternatives:
        ranked = np.argsort(-affinities, axis=1, kind="stable")[:, :TOP_DESTINATIONS]
        retained = np.zeros_like(eligible_targets)
        np.put_along_axis(retained, ranked, True, axis=1)
        eligible_targets &= retained
    result = {}
    for i, target in enumerate(targets):
        span_scores = similarities[:, offsets[i]:offsets[i + 1]]
        if span_scores.shape[1] < min_parts:
            continue
        plausible = eligible_targets[:, i]
        if not keep_alternatives:
            alternate = np.delete(affinities, i, axis=1).max(axis=1, initial=0)
            plausible = plausible & (affinities[:, i] - alternate >= MIN_MARGIN)
        eligible = np.flatnonzero(plausible)
        shortlist = sorted(eligible, key=lambda j: (-affinities[j, i], sources[j].id))[:SHORTLIST]
        if len(shortlist) < min_parts:
            continue
        local = span_scores[shortlist]
        supported = local >= MIN_SIMILARITY
        if share_target:
            for col in range(local.shape[1]):
                evidence = [anchors.get((row, offsets[i] + col), set()) for row in shortlist]
                counts = Counter(term for terms in evidence for term in terms)
                supported[:, col] &= [any(counts[term] == 1 for term in terms) for terms in evidence]
        elif require_distinct:
            best = local.argmax(axis=0)
            first, second = np.sort(local, axis=0)[-2:][::-1]
            rivals = np.where(np.arange(len(shortlist))[:, None] == best, second, first)
            supported &= local - rivals >= (0.01 if cover_multiple else MIN_SPAN_MARGIN)
        assignment = np.where(supported, local, 0)
        if cover_multiple:
            affinity = affinities[shortlist, i]
            viable_destinations = affinity >= affinities[shortlist].max(axis=1) - 0.12
            assignment, corroborated = _retain_corroborated_spans(
                assignment, local, affinity, viable_destinations,
                [clause_terms[row] for row in shortlist], target_terms[offsets[i]:offsets[i + 1]],
            )
            groups = _coverage_groups(assignment, [sources[row].id for row in shortlist], corroborated)
            if groups:
                result[target.id] = groups
            continue
        rows, cols = linear_sum_assignment(assignment + (assignment > 0), maximize=True)
        evidence = sorted(
            ((float(assignment[row, col]), sources[shortlist[row]].id, layout[i][col][0]) for row, col in zip(rows, cols)
             if assignment[row, col] > 0), reverse=True,
        )[:MAX_GROUP_PARTS]
        identities = tuple(sorted(identity for _, identity, _ in evidence))
        if len(identities) < min_parts:
            continue
        nonadjacent = identities[-1] - identities[0] + 1 > len(identities)
        if not share_target and not nonadjacent:
            continue
        # Require coverage of the new wording as well as of the old fragments.
        parents = {parent for _, _, parent in evidence}
        if len(parents) / len(target_spans[i]) < 0.5 or (share_target and len(parents) == len(evidence)):
            continue
        mean = sum(score for score, _, _ in evidence) / len(evidence)
        score = 0.64 + 0.55 * (mean - MIN_SIMILARITY)
        signal = "Matched local spans on both sides" if span_sources else "Distinct semantic spans"
        if share_target:
            signal = "Separate evidence within a shared span"
        signals = [signal, f"{len(identities)} component clauses"]
        if keep_alternatives:
            signals.append("Competing destination candidates")
        if nonadjacent:
            signals.append("Nonadjacent passages")
        result[target.id] = [Group(identities, score, tuple(signals))]
    return result


def _retain_corroborated_spans(assignment, similarities, affinity, viable, source_terms, target_terms):
    """Keep competing sources when both explain the same destination wording."""
    assignment[~viable] = 0
    corroborated = np.zeros(len(source_terms), dtype=bool)
    for col, terms in enumerate(target_terms):
        if not terms:
            continue
        incumbent = int(similarities[:, col].argmax())
        incumbent_overlap = source_terms[incumbent] & terms
        for row in np.flatnonzero(viable & (similarities[:, col] >= MIN_SIMILARITY)):
            shared = source_terms[row] & terms
            if assignment[row, col] >= 0.72:
                continue
            if assignment[row, col] > 0:
                if not shared:
                    assignment[row, col] = 0
                elif len(shared) >= 4 and affinity[row] >= 0.75:
                    corroborated[row] = True
            elif row != incumbent and len(shared & incumbent_overlap) >= max(3, 0.7 * len(terms)):
                assignment[row, col] = similarities[row, col]
    return assignment, corroborated


def _coverage_groups(scores, identities, corroborated):
    """Search over source sets while crediting every supported destination span."""
    # Credit each destination span once and require an independent contribution
    # from every included source, even when several sources can explain a span.
    supported = scores > 0
    viable = np.flatnonzero((scores.max(axis=1) >= 0.72) | (supported.sum(axis=1) >= 2) | corroborated)
    grounded = int(supported[viable].any(axis=0).sum())
    coverage_floor = max(3, (scores.shape[1] + 2) // 3, (2 * grounded + 2) // 3)
    if grounded < coverage_floor:
        return []
    candidates = []
    for size in range(2, min(MAX_GROUP_PARTS, len(viable)) + 1):
        for rows in combinations(viable, size):
            evidence = scores[list(rows)]
            weights = evidence.max(axis=0)
            matched = int(np.count_nonzero(weights))
            strongest = int(supported[list(rows)].sum(axis=1).max())
            if matched < coverage_floor or strongest / matched > (0.8 if size == 2 else 0.7):
                continue
            claims = evidence > 0
            if not (claims[:, claims.sum(axis=0) == 1].any(axis=1)).all():
                continue
            quality = 0.55 * (matched / grounded) + 0.45 * float(weights.sum() / matched)
            ids = tuple(sorted(identities[row] for row in rows))
            score = 0.60 + 0.33 * quality
            candidates.append(Group(ids, score, ("Complementary evidence across multiple spans",)))
    return sorted(candidates, key=lambda group: (-group.score, group.ids))[:3]


def _add_groups(groups, additional):
    for identity, candidates in additional.items():
        existing = groups.setdefault(identity, [])
        existing.extend(candidate for candidate in candidates if all(candidate.ids != group.ids for group in existing))


def propose_shared_span_merges(targets, sources, *, model):
    groups = propose_semantic_merges(targets, sources, model=model, span_sources=True)
    _add_groups(groups, propose_semantic_merges(targets, sources, model=model, share_target=True))
    return groups


def propose_top_destination_merges(targets, sources, *, model):
    """Keep existing groups and offer groups from competing destinations to the solver."""
    groups = propose_shared_span_merges(targets, sources, model=model)
    for share_target in (False, True):
        additional = propose_semantic_merges(targets, sources, model=model, span_sources=True,
                                             share_target=share_target, keep_alternatives=True)
        _add_groups(groups, additional)
    return groups


def propose_review_merges(targets, sources, *, model):
    groups = {}
    encodings = {}
    for keep_alternatives, share_target in ((False, False), (False, True), (True, True)):
        additional = propose_semantic_merges(targets, sources, model=model, span_sources=True,
                                             share_target=share_target, keep_alternatives=keep_alternatives,
                                             encodings=encodings)
        _add_groups(groups, additional)
    _add_groups(groups, propose_semantic_merges(targets, sources, model=model, span_sources=True,
                                              keep_alternatives=True, cover_multiple=True, encodings=encodings))
    return groups


def propose_review_splits(whole, divided, *, model):
    # Use the evidence-checked coverage search in the opposite direction.
    substantive = [clause for clause in divided if not is_list_context(clause.text)]
    return propose_semantic_merges(whole, substantive, model=model, span_sources=True,
                                   keep_alternatives=True, cover_multiple=True)
