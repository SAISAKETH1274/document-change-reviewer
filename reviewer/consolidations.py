"""Recognize retained duties when a revision names a shared outcome."""

from collections import Counter, defaultdict
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .document import normalized
from .structural import Group, MAX_GROUP_PARTS


COST_EVENTS = {
    "withdrawal": re.compile(r"\bwithdr\w+"),
    "denial": re.compile(r"\b(?:deni\w+|deny)\b"),
    "monitoring": re.compile(r"\bmonitor\w*"),
    "termination": re.compile(r"\bterminat\w*"),
    "processing": re.compile(r"\bprocess\w* (?:\w+ ){0,4}applications?\b"),
}
COST_DUTY = re.compile(r"\b(?:recover\w*|reimburs\w*|responsible for|pay)\b")
PAYMENT_PROCEDURE = re.compile(r"\b(?:estimates?|refund|schedule|periodic payments?)\b")
SHARP_SURFACE = re.compile(r"\b(?:sharp (?:edges?|points?|projections?)|splinters?|burrs?)\b")
SURFACE_DUTY = re.compile(
    r"\b(?:free (?:of|from)|without|covered or removed|cover\w*|remov\w*|protect\w*|hazards?)\b"
)
DAMAGED_ITEM = re.compile(r"\b(?:defects?|faulty|broken|missing|frayed|badly worn)\b")
OUT_OF_SERVICE = re.compile(
    r"\b(?:replac\w+|repair\w*|withdraw\w*|out of service|not be used|do not use)\b"
)
RESOURCE_DUTIES = {
    "material use": re.compile(r"\btake\b[^.;]{0,65}\b(?:earth|stone|timber)\b"),
    "disposal": re.compile(r"\bdispos\w*\b[^.;]{0,65}\b(?:vegetative|material|debris)\b"),
    "conservation": re.compile(r"\b(?:resource|soil|habitat) conservation\b"),
    "restoration": re.compile(r"\b(?:repair|restor\w+)\b[^.;]{0,60}\b(?:roads?|trails?|fences?)\b"),
    "compensation": re.compile(r"\bpay\b[^.;]{0,170}\b(?:stumpage|timber value)\b"),
}
RETAINED_COST_EVENTS = "Distinct cost obligations survive across application and permit stages"
RETAINED_SURFACE_DUTIES = "Specific sharp-surface hazards support the consolidated injury standard"
POSSIBLE_DEFECT_DUTIES = "Specific equipment defects may be covered by the broader removal-from-service rule"
POSSIBLE_RESOURCE_DUTIES = "Separate resource-use, mitigation and compensation duties may share the new rule"
RETAINED_SECTION_TEXT = "The retained section incorporates distinctive phrases from each former neighboring section"
NUMBERED_SECTION = re.compile(r"(?:§\s*)?(\d+\.)(\d+)")
TERM = re.compile(r"[^\W\d_]{4,}")
SURFACE_SUBJECT = re.compile(r"\b([a-z][a-z-]+) surfaces?\b")


def _cost_event(text):
    if not re.search(r"\bcosts?\b", text) or not COST_DUTY.search(text):
        return None
    if PAYMENT_PROCEDURE.search(text.split(".", 1)[0]):
        return None
    return next((event for event, pattern in COST_EVENTS.items() if pattern.search(text)), None)


def _distinct_members(members, detectors, events):
    by_event = defaultdict(list)
    for identity, text in members:
        if event := detectors(text):
            by_event[event].append(identity)
    # Multiple plausible sources for a role leave the complete group's
    # membership unresolved. Leave these cases with the ordinary matcher.
    if any(len(by_event[event]) != 1 for event in events):
        return ()
    return tuple(sorted(by_event[event][0] for event in events))


def _resource_event(text):
    roles = [role for role, pattern in RESOURCE_DUTIES.items() if pattern.search(text)]
    return roles[0] if len(roles) == 1 else None


def _section_number(clause):
    match = NUMBERED_SECTION.fullmatch(clause.number.strip()) if clause.title and clause.text else None
    return (match[1], int(match[2])) if match else None


def _phrases(clause):
    terms = [word[:7] for word in TERM.findall(clause.text.casefold()) if word not in ENGLISH_STOP_WORDS]
    return set(zip(terms, terms[1:], terms[2:]))


def _retained_sections(targets, sources, eligible, protected):
    """Group a retained, rewritten section with absorbed neighboring sections."""
    original = {key: clause for clause in sources if (key := _section_number(clause))}
    revised = {key: clause for clause in targets if (key := _section_number(clause))}
    if len(original) < 3:
        return {}
    results = {}
    for (prefix, number), target in revised.items():
        key = prefix, number
        if target.id not in eligible or key not in original:
            continue
        run = [original[key]]
        for adjacent in range(number + 1, number + MAX_GROUP_PARTS):
            previous = prefix, adjacent
            if previous in revised or previous not in original:
                break
            run.append(original[previous])
        following = prefix, number + MAX_GROUP_PARTS
        if len(run) < 3 or (len(run) == MAX_GROUP_PARTS and following in original and following not in revised):
            continue
        if any(clause.id in protected.get(target.id, ()) for clause in run):
            continue
        target_phrases = _phrases(target)
        rival_phrases = set().union(*(_phrases(clause) for clause in revised.values() if clause.id != target.id))
        parts = [_phrases(clause) for clause in run]
        frequency = Counter(phrase for phrases in parts for phrase in phrases)
        evidence = [
            {phrase for phrase in (phrases & target_phrases) - rival_phrases if frequency[phrase] == 1}
            for phrases in parts
        ]
        independently_supported = sum(
            len(phrases) >= 2 and len({term for phrase in phrases for term in phrase}) >= 5
            for phrases in evidence
        )
        # A completely unsupported member bars the merge. One shorter
        # distinctive phrase can corroborate a member in an otherwise well
        # supported run of sections with the same retained section number.
        if all(evidence) and independently_supported >= max(2, len(run) - 1):
            results[target.id] = [Group(tuple(sorted(clause.id for clause in run)), 0.82, (RETAINED_SECTION_TEXT,))]
    return results


def propose_consolidations(targets, sources, *, eligible, protected, sections):
    """Look for complete groups with evidence of retained duties in each source."""
    if not eligible:
        return {}
    results = _retained_sections(targets, sources, eligible, protected)
    source_text = [(source.id, normalized(source.text).casefold()) for source in sources if sections[source.id]]
    scope_text = {
        source.id: f"{source.title} {source.text} " + " ".join(scope.text for scope in source.parents)
        for source in sources
    }
    for target in targets:
        if target.id not in eligible:
            continue
        text = normalized(target.text).casefold()
        members = [(identity, wording) for identity, wording in source_text
                   if identity not in protected.get(target.id, ())]
        ids, score, signal = (), 0.0, ""
        if re.search(r"\b(?:recover|reimburse)\b[^.;]{0,30}\bcosts\b", text):
            events = {event for event, pattern in COST_EVENTS.items() if pattern.search(text)}
            if len(events) >= 4:
                ids = _distinct_members(members, _cost_event, events)
                score, signal = 0.83, RETAINED_COST_EVENTS
        elif re.search(r"\bpuncture\b", text) and re.search(r"\blaceration\b", text) and (
            subject := SURFACE_SUBJECT.search(text)
        ):
            equipment = re.compile(rf"\b{re.escape(subject[1].removesuffix('s'))}s?\b", re.I)
            ids = tuple(identity for identity, wording in members
                        if equipment.search(scope_text[identity])
                        and SHARP_SURFACE.search(wording) and SURFACE_DUTY.search(wording))
            score, signal = 0.83, RETAINED_SURFACE_DUTIES
        elif DAMAGED_ITEM.search(text) and "service" in text and "repaired" in text and OUT_OF_SERVICE.search(text):
            ids = tuple(identity for identity, wording in members
                        if DAMAGED_ITEM.search(wording) and OUT_OF_SERVICE.search(wording))
            score, signal = 0.62, POSSIBLE_DEFECT_DUTIES
        elif re.search(r"\bdisposition of resources\b", text) and "mitigate" in text and "compensate" in text:
            ids = _distinct_members(members, _resource_event, RESOURCE_DUTIES)
            score, signal = 0.62, POSSIBLE_RESOURCE_DUTIES
        unique_sections = len({sections[i] for i in ids})
        if 3 <= len(ids) <= MAX_GROUP_PARTS and (
            unique_sections == 1 if signal == RETAINED_COST_EVENTS else unique_sections >= 2
        ):
            results[target.id] = [Group(tuple(sorted(ids)), score, (signal,))]
    return results
