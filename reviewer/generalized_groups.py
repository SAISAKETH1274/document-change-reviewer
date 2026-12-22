"""Propose shared-purpose merges when the replacement has few evidence spans."""

import re

import numpy as np
from sklearn.preprocessing import normalize

from .semantic_merges import _anchor_terms, _spans
from .semantics import ContextualEmbeddingError, RerankingError
from .structural import Group, MAX_GROUP_PARTS

MIN_MEMBER_RELEVANCE = 0.68
MIN_DESTINATION_MARGIN = 0.075
MAX_RETRIEVED_PAIRS = 240
SHARED_PURPOSE = "Several scoped duties favor the same broader provision"
SCOPE_CONSOLIDATION = "Repeated local scope statements favor one broader scope"
LOCAL_SCOPE = re.compile(r"\bthis (?:section|paragraph|rule) (?:shall )?appl(?:y|ies)\b", re.I)
BROAD_SCOPE = re.compile(r"\bthis (?:subpart|part|chapter) (?:shall )?appl(?:y|ies)\b", re.I)


def _scope(clause):
    return tuple((parent.number, parent.text) for parent in clause.parents)


def propose_generalized_merges(targets, sources, *, eligible, model, reranker):
    """Allow several old duties to share one destination when each favors it independently."""
    compact = {i for i, target in enumerate(targets) if target.id in eligible
               and 5 <= len(target.text.split()) <= 40
               and (BROAD_SCOPE.search(target.text) or len(_spans(target.text, shorten=True)) <= 2)}
    if len(sources) < 3 or len(targets) < 2 or not compact:
        return {}
    source_spans = [_spans(source.text, shorten=True) for source in sources]
    passages = [span for spans in source_spans for span in spans] + [target.text for target in targets]
    try:
        vocabulary = list(dict.fromkeys(passages))
        vectors = dict(zip(vocabulary, normalize(model.encode(vocabulary)), strict=True))
    except (RuntimeError, TypeError, ValueError) as error:
        raise ContextualEmbeddingError("The local encoder could not retrieve generalized provisions.") from error

    target_vectors = np.stack([vectors[target.text] for target in targets])
    affinities = np.zeros((len(sources), len(targets)))
    for j, spans in enumerate(source_spans):
        if spans:
            affinities[j] = (np.stack([vectors[span] for span in spans]) @ target_vectors.T).max(axis=0)
    ranked = np.argsort(-affinities, axis=1, kind="stable")[:, :5]
    anchors = [_anchor_terms(target.text) for target in targets]
    source_anchors = [_anchor_terms(source.text) for source in sources]
    local_scope = [bool(LOCAL_SCOPE.search(source.text)) for source in sources]
    cohorts = {}
    pairs = {}
    for i in sorted(compact):
        broad_scope = bool(BROAD_SCOPE.search(targets[i].text))
        scope_members = {
            j for j in range(len(sources))
            if broad_scope and local_scope[j] and ranked[j, 0] == i and affinities[j, i] >= 0.35
            and len(anchors[i] & source_anchors[j]) >= 3
        }
        possible = [
            j for j in range(len(sources))
            if i in ranked[j] and affinities[j, i] >= max(0.50, affinities[j, ranked[j, 0]] - 0.13)
            and anchors[i] & source_anchors[j]
        ]
        possible = sorted(set(possible) | scope_members, key=lambda j: (-affinities[j, i], sources[j].id))
        possible = possible[:12]
        if len(possible) < 3 or len({_scope(sources[j]) for j in possible if sources[j].parents}) < 2:
            continue
        # Include the stronger competing destinations, even if another pass
        # already aligned them. Topical similarity alone is insufficient.
        comparisons = {(j, k) for j in possible for k in (*ranked[j], i)}
        if len(pairs.keys() | comparisons) > MAX_RETRIEVED_PAIRS:
            continue
        cohorts[i] = possible, scope_members
        for j, k in sorted(comparisons):
            pairs[j, k] = (sources[j].text, targets[k].text)
    if not pairs:
        return {}
    try:
        values = np.asarray(reranker.score(list(pairs.values())), dtype=float)
        if values.shape != (len(pairs),) or not np.isfinite(values).all():
            raise ValueError("Expected one finite relevance score per passage pair.")
    except (RuntimeError, TypeError, ValueError) as error:
        raise RerankingError("The local cross-encoder could not compare generalized provisions.") from error
    scores = dict(zip(pairs, values, strict=True))
    result = {}
    for i, (members, scope_members) in cohorts.items():
        supported = []
        scope_supported = []
        for j in members:
            score = scores[j, i]
            rival = max(scores[j, k] for k in ranked[j] if k != i)
            if score >= MIN_MEMBER_RELEVANCE and score - rival >= MIN_DESTINATION_MARGIN:
                supported.append(j)
            if j in scope_members and score >= 0.64 and score - rival >= 0.35:
                scope_supported.append(j)
        signal = SHARED_PURPOSE
        if 3 <= len(scope_members) <= MAX_GROUP_PARTS and set(scope_supported) == scope_members:
            # Repeated scope syntax corroborates a lower semantic score. The
            # whole cohort still has to beat the competing destinations.
            supported = scope_supported
            signal = SCOPE_CONSOLIDATION
        ids = tuple(sorted(sources[j].id for j in supported))
        if not 3 <= len(ids) <= MAX_GROUP_PARTS or ids[-1] - ids[0] + 1 == len(ids):
            continue
        if len({_scope(sources[j]) for j in supported if sources[j].parents}) < 2:
            continue
        # The score is already based on each member's cross-encoder result.
        weakest = min(scores[j, i] for j in supported)
        score = float(0.65 + 0.22 * weakest)
        result[targets[i].id] = [Group(ids, score, (signal,))]
    return result
