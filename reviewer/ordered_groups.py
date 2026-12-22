"""Align successive fragments and conditional provisions as complete groups."""

from collections import Counter
from difflib import SequenceMatcher
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .document import MARKER, normalized
from .sentence_groups import is_list_context, is_list_prompt, sentence_units
from .structural import Group

MAX_ORDERED_PARTS = 16
MAX_WORDS = 600
WORD = re.compile(r"[^\W_]+")
CITATION = re.compile(r"\(\s*§{1,2}\s*[^()]*\)")
LIST_PROMPT = re.compile(
    r"^(?:(?:all|any|one) of )?(?:the )?following (?:conditions|criteria|requirements)\b"
    r"|^[\w -]+ means (?:(?:all|any|one) of )?the following:", re.I,
)
CONDITION = re.compile(r"^(?:if|when|unless|where|provided that)\b", re.I)


def _words(text):
    text = CITATION.sub(" ", normalized(text)).casefold()
    text = re.sub(r"\bsec\.\s*", "section ", text)
    return tuple(WORD.findall(text))


def _body(clause):
    return MARKER.sub("", clause.text or clause.title, count=1)


def _enumeration(clause):
    marker = MARKER.match(clause.number or clause.text)
    return "".join(marker[1].split()) if marker else ""


def _list_children(clauses):
    """Recognize a short introduction only when its complete list is present."""
    children = {}
    for i, clause in enumerate(clauses):
        if not LIST_PROMPT.match(_body(clause)) or not clause.text.rstrip().endswith((":", "—", "--")):
            continue
        for count, child in enumerate(clauses[i + 1:], 1):
            if child.id != clause.id + count or _enumeration(child) != f"({count})":
                break
        else:
            count = len(clauses) - i
        if count >= 3:
            children[clause.id] = clauses[i + count - 1].id
    return children


def _windows(clauses):
    lists = _list_children(clauses)
    texts = [_words(_body(clause)) for clause in clauses]
    for start, first in enumerate(clauses):
        words, sizes, terms = [], [], set()
        last_required = 0
        for i in range(start, min(start + MAX_ORDERED_PARTS, len(clauses))):
            clause = clauses[i]
            if clause.id != first.id + i - start or not texts[i]:
                break
            if clause.parents[:1] != first.parents[:1] and clause.parents and first.parents:
                # Section headings are boundaries, even when their bodies have similar text.
                if not clause.parents[0].number.startswith("(") and not first.parents[0].number.startswith("("):
                    break
            part = texts[i]
            if clause.id in lists:
                last_required = max(last_required, lists[clause.id])
                part = ()
            sizes.append(len(part))
            words.extend(part)
            terms.update(part)
            if len(words) > MAX_WORDS:
                break
            if len(sizes) >= 2 and clause.id >= last_required and sum(size > 0 for size in sizes) >= 2:
                yield (tuple(range(first.id, clause.id + 1)), tuple(words), tuple(sizes), frozenset(terms))


def _coverage(whole, words, sizes, *, list_prompt=False):
    matching = set()
    blocks = _matches(whole, words)
    for block in blocks:
        matching.update(range(block.b, block.b + block.size))
    consumed = 0
    for size in sizes:
        if size:
            count = sum(i in matching for i in range(consumed, consumed + size))
            minimum = size if size <= 3 else max(4, (0.32 if list_prompt else 0.58) * size)
            # A rewritten member may carry additional material around a long
            # verbatim anchor. Check that the anchor belongs to this member.
            strong_anchor = any(_distinct_anchor(words, block, consumed, consumed + size) for block in blocks)
            if count < minimum and not strong_anchor:
                return None
        consumed += size
    return len(matching) / len(whole), len(matching) / len(words)


def _distinct_anchor(words, block, start, end):
    shared = words[max(start, block.b):min(end, block.b + block.size)]
    return len(shared) >= max(6, 0.24 * (end - start)) and len(set(shared) - ENGLISH_STOP_WORDS) >= 4


def propose_ordered_groups(whole_side, fragment_side):
    """Find strongly supported runs before discarding their smallest fragments."""
    windows = list(_windows(fragment_side))
    results = {}
    for clause in whole_side:
        whole = _words(_body(clause))
        if not 10 <= len(whole) <= MAX_WORDS:
            continue
        terms = set(whole)
        candidates = []
        for ids, words, sizes, other in windows:
            if not 0.65 <= len(words) / len(whole) <= 1.45:
                continue
            has_prompt = 0 in sizes
            floor = 0.58 if has_prompt else 0.75
            if len(terms & other) < floor * len(terms):
                continue
            coverage = _coverage(whole, words, sizes, list_prompt=has_prompt)
            if coverage is None or min(coverage) < floor:
                continue
            recall, precision = coverage
            if has_prompt:
                signal = "Ordered conditions with their list introduction"
            else:
                signal = "Ordered fragments with independent evidence"
            score = 0.60 + 0.36 * (0.6 * recall + 0.4 * precision)
            candidates.append(Group(ids, score, (signal,)))
        if candidates:
            results[clause.id] = sorted(candidates, key=lambda group: (-group.score, -len(group.ids), group.ids))[:3]
    return results


def propose_conditional_groups(whole_side, fragment_side):
    """Align a condition and one of its children using their shared local context."""
    contexts = {(clause.number, normalized(clause.text)): clause for clause in fragment_side
                if clause.number and CONDITION.match(clause.text)}
    pairs = []
    for child in fragment_side:
        for scope in reversed(child.parents):
            parent = contexts.get((scope.number, normalized(scope.text)))
            if parent is not None and parent.id < child.id:
                pairs.append((parent, child, _words(parent.text), _words(child.text)))
                break
    result = {}
    for clause in whole_side:
        if not CONDITION.match(clause.text):
            continue
        # Match the conditional sentence separately from other duties removed in the revision.
        old = _words(sentence_units(clause.text)[0])
        options = []
        for parent, child, condition, duty in pairs:
            shared = set(old) & set(duty)
            if len(shared) < 7 or len(shared) < 0.60 * len(set(duty)):
                continue
            boundary = next((i for i, word in enumerate(old) if word in ("may", "must", "shall")), 0)
            if boundary < 6:
                continue
            premise = _words(clause.text.split(",", 1)[0])
            prefix = _words(parent.text.split(",", 1)[0])
            premise_match = SequenceMatcher(None, premise, prefix, autojunk=False).ratio()
            premise_coverage = len(set(premise) & (set(prefix) | set(duty))) / len(set(premise))
            duty_match = SequenceMatcher(None, old[boundary:], duty, autojunk=False).ratio()
            if premise_match < 0.61 or premise_coverage < 0.80 or duty_match < 0.50:
                continue
            score = 0.65 + 0.30 * (0.25 * premise_match + 0.75 * duty_match)
            options.append(Group((parent.id, child.id), score, ("Shared condition and its subordinate duty",)))
        if options:
            result[clause.id] = sorted(options, key=lambda group: (-group.score, group.ids))[:2]
    return result


def _matches(old, new):
    return SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks()[:-1]


def _fourgrams(words):
    return set(zip(words, words[1:], words[2:], words[3:]))


def _insertion_grams(clause):
    if is_list_context(_body(clause)):
        return set()
    units = sentence_units(_body(clause))
    evidence = [_words(unit) for unit in units if not is_list_prompt(unit)]
    return set().union(*(_fourgrams(unit) for unit in evidence))


def propose_anchored_insertions(whole_side, fragment_side):
    """Find an adjacent clause absorbed as a distinct exception, example, or requirement."""
    text = {clause.id: _words(_body(clause)) for clause in fragment_side}
    whole_text = {clause.id: _words(_body(clause)) for clause in whole_side}
    source_grams = {clause.id: _insertion_grams(clause) for clause in fragment_side}
    source_frequency = Counter(gram for grams in source_grams.values() for gram in grams)
    target_grams = {i: _fourgrams(words) for i, words in whole_text.items()}
    target_frequency = Counter(gram for grams in target_grams.values() for gram in grams)
    terms = {i: set(words) - ENGLISH_STOP_WORDS for i, words in text.items()}
    result = {}
    for i, whole in whole_text.items():
        if not 15 <= len(whole) <= MAX_WORDS:
            continue
        vocabulary = set(whole) - ENGLISH_STOP_WORDS
        ranked = []
        for j, words in terms.items():
            overlap = len(vocabulary & words)
            if overlap >= 5 and 8 <= len(text[j]) <= MAX_WORDS:
                ranked.append((2 * overlap / (len(words) + len(vocabulary)), j))
        candidates = {}
        for _, primary in sorted(ranked, reverse=True)[:5]:
            lead = _matches(text[primary], whole)
            matched = sum(block.size for block in lead)
            recall, precision = matched / len(whole), matched / len(text[primary])
            if recall < 0.30 or (precision < 0.40 and recall < 0.55):
                continue
            occupied = {k for block in lead for k in range(block.b, block.b + block.size)}
            for secondary in (primary - 1, primary + 1):
                distinctive = {gram for gram in source_grams.get(secondary, set()) & target_grams[i]
                               if source_frequency[gram] == target_frequency[gram] == 1
                               and sum(word not in ENGLISH_STOP_WORDS for word in gram) >= 2}
                if not distinctive:
                    continue
                if not any(tuple(whole[k:k+4]) in distinctive and not occupied.intersection(range(k, k + 4))
                           for k in range(len(whole) - 3)):
                    continue
                ids = tuple(sorted((primary, secondary)))
                score = 0.77 + 0.16 * (0.65 * recall + 0.35 * precision)
                candidate = Group(ids, score, ("Adjacent provision contributes a distinctive retained phrase",))
                if ids not in candidates or score > candidates[ids].score:
                    candidates[ids] = candidate
        if candidates:
            result[i] = sorted(candidates.values(), key=lambda group: (-group.score, group.ids))[:2]
    return result
