"""Recognize repeated duties whose original provisions had different scopes."""

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import combinations
from math import log1p
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .document import normalized
from .structural import Group, MAX_GROUP_PARTS

REFERENCES = re.compile(r"\bparagraphs?\s+(?:\([a-z\d]+\))+"
                        r"(?:\s*(?:,|and|or)\s*(?:\([a-z\d]+\))+)*", re.I)
WORDS = re.compile(r"[^\W_]+")


@lru_cache(maxsize=2048)
def _words(text: str) -> tuple[str, ...]:
    text = REFERENCES.sub("paragraph reference", normalized(text).casefold())
    return tuple(WORDS.findall(text))


def _similarity(left, right) -> float:
    if min(len(left), len(right)) < 3 or min(len(left), len(right)) * 1.4 < max(len(left), len(right)):
        return 0.0
    if len(set(left).intersection(right)) < 3:
        return 0.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


def propose_scoped_groups(targets, sources):
    """Require corroboration across independent contexts before sharing a new clause."""
    target_words = [_words(clause.text or clause.title) for clause in targets]
    aligned = defaultdict(list)
    for clause in sources:
        if not clause.parents:
            continue
        words = _words(clause.text)
        ranked = sorted(((_similarity(words, target), i) for i, target in enumerate(target_words)), reverse=True)
        if ranked and ranked[0][0] >= 0.77 and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= 0.07):
            score, i = ranked[0]
            aligned[i].append((clause, words, score))

    parallels = defaultdict(set)
    pairs = defaultdict(list)
    for i, candidates in aligned.items():
        for (first, left, a), (second, right, b) in combinations(candidates, 2):
            if first.parents == second.parents or _similarity(left, right) < 0.78:
                continue
            separation = tuple((x.number, _words(x.text)) for x in first.parents)
            other = tuple((x.number, _words(x.text)) for x in second.parents)
            if separation == other:
                continue
            contexts = {tuple(sorted((separation, other)))}
            # Separate source sections may repeat entire lists under different
            # local headings. Count corroboration across those sections too.
            if separation[0][0] and other[0][0] and separation[0][0] != other[0][0]:
                contexts.add(tuple(sorted((separation[:1], other[:1]))))
            for context in contexts:
                parallels[context].add(i)
            pairs[i].append((first, second, min(a, b), contexts))

    result = {}
    for i, options in pairs.items():
        target = targets[i]
        context_words = set(_words(" ".join(scope.text for scope in target.parents) + " " + target.title))
        short_context = set(_words(target.title))
        for scope in target.parents:
            if len(_words(scope.text)) <= 10:
                short_context.update(_words(scope.text))
        supported = {}
        for first, second, score, contexts in options:
            left = set(_words(" ".join(scope.text for scope in first.parents)))
            right = set(_words(" ".join(scope.text for scope in second.parents)))
            left_match, right_match = (left - right) & context_words, (right - left) & context_words
            left_explicit = bool(left_match) and len(left_match) / max(1, len(left - right)) >= 0.5
            right_explicit = bool(right_match) and len(right_match) / max(1, len(right - left)) >= 0.5
            if left_explicit != right_explicit and ((left_match | right_match) & short_context):
                continue
            if (left_explicit and right_explicit) or any(len(parallels[key]) >= 2 for key in contexts):
                supported[tuple(sorted((first.id, second.id)))] = score
        if not supported:
            continue
        groups = []
        for seed in supported:
            members = list(seed)
            for identity in sorted({member for pair in supported for member in pair} - set(seed)):
                if len(members) >= MAX_GROUP_PARTS:
                    break
                if all(tuple(sorted((member, identity))) in supported for member in members):
                    members.append(identity)
            ids = tuple(sorted(members))
            if any(group.ids == ids for group in groups):
                continue
            score = min(supported[pair] for pair in combinations(ids, 2))
            groups.append(Group(ids, 0.84 + 0.15 * score, ("Equivalent duties under distinct scopes",)))
        result[target.id] = sorted(groups, key=lambda group: (-group.score, -len(group.ids), group.ids))[:3]
    return _extend_parallel_sections(result, targets, sources)


def _section(clause):
    return clause.parents[0].number if clause.parents else ""


def _content(clause):
    return set(_words(clause.text)) - ENGLISH_STOP_WORDS - {"paragraph", "reference", "section", "shall", "must"}


def _extend_parallel_sections(groups, targets, sources):
    """Reuse a confirmed section consolidation when other parallel duties were rewritten."""
    by_source = {clause.id: clause for clause in sources}
    by_target = {clause.id: clause for clause in targets}
    corroborated = defaultdict(set)
    used = set()
    for identity, options in groups.items():
        for group in options:
            used.update(group.ids)
            sections = {_section(by_source[i]) for i in group.ids}
            if len(sections) == 2 and all(section and not section.startswith("(") for section in sections):
                corroborated[(*sorted(sections), _section(by_target[identity]))].add(identity)
    if not any(len(ids) >= 2 for ids in corroborated.values()):
        return groups

    content = {clause.id: _content(clause) for clause in targets if clause.id not in groups}
    counts = Counter(word for words in content.values() for word in words)
    weights = {word: 1 + log1p(len(content) / n) for word, n in counts.items()}

    def mass(words):
        return sum(weights.get(word, 1 + log1p(len(content))) for word in sorted(words))

    for (left, right, target_section), confirming_ids in corroborated.items():
        if len(confirming_ids) < 2:
            continue
        first = [clause for clause in sources if clause.id not in used and _section(clause) == left]
        second = [clause for clause in sources if clause.id not in used and _section(clause) == right]
        destinations = {i: words for i, words in content.items() if _section(by_target[i]) == target_section}
        proposed = defaultdict(list)
        for a in first:
            for b in second:
                if a.text.rstrip().endswith((":", "--", "—")) or b.text.rstrip().endswith((":", "--", "—")):
                    continue
                words_a, words_b = _words(a.text), _words(b.text)
                if words_a != words_b and _similarity(words_a, words_b) < 0.82:
                    continue
                common_duty = _content(a) & _content(b)
                if len(common_duty) < 2:
                    continue
                ranked = []
                for i, wording in destinations.items():
                    hits = common_duty & wording
                    short_repeat = len(common_duty) == len(wording) == 2 and words_a == words_b
                    if len(hits) < (1 if short_repeat else 3):
                        continue
                    overlap = mass(hits)
                    recall, precision = overlap / mass(common_duty), overlap / mass(wording)
                    if recall >= 0.42 and precision >= 0.22:
                        ranked.append((0.75 * recall + 0.25 * precision, i))
                ranked.sort(reverse=True)
                for score, i in ranked[:2]:
                    if score >= ranked[0][0] - 0.08:
                        proposed[i].append(Group(tuple(sorted((a.id, b.id))), 0.84 + 0.15 * score,
                                                 ("Reworded duties in corroborated parallel sections",)))
        for i, options in proposed.items():
            groups.setdefault(i, []).extend(sorted(options, key=lambda group: (-group.score, group.ids))[:3])
    return groups
