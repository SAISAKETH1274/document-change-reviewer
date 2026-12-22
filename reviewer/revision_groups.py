"""Retrieve consolidated rules from their references, quantities, and scope structure."""

import re

from .consolidations import propose_consolidations
from .document import normalized
from .generalized_groups import BROAD_SCOPE, LOCAL_SCOPE
from .semantic_merges import _anchor_terms
from .structural import Group, MAX_GROUP_PARTS


SECTION = re.compile(r"(?:§\s*)?(\d+(?:\.\d+)+[a-z]?)", re.I)
REFERENCE = re.compile(r"(?:\bsection\s+|§\s*)(\d+(?:\.\d+)+[a-z]?)", re.I)
PERCENTAGE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:percent\b|%)", re.I)
SCOPE_OPENING = re.compile(
    r"^(?:[\w ,—()’-]{0,85}\.\s+)?this (?:section|paragraph|rule) "
    r"(?:covers\b|contains specifications\b|is intended to prescribe\b)|"
    r"^(?:[^.!?]{0,85}\b)?(?:application of requirements|scope of coverage)\b", re.I,
)
RETAINED_LIMITS = "Two retained percentages and an explicit reference between the old provisions"
BROADER_SCOPE = "Several section-level scope statements may have moved into one broader scope"


def _section(clause):
    for label in (clause.number, *(parent.number for parent in clause.parents)):
        if match := SECTION.fullmatch(label.strip()):
            return match[1]
    return ""


def _with_reference(target, sources, sections):
    percentages = set(PERCENTAGE.findall(target.text))
    if len(percentages) < 2:
        return None
    words = _anchor_terms(target.text)
    retained = {
        src.id: set(PERCENTAGE.findall(src.text)) & percentages
        for src in sources if len(_anchor_terms(src.text) & words) >= 4
    }
    retained = {identity: values for identity, values in retained.items() if values}
    if len(set().union(*retained.values())) < 2:
        return None
    for bridge in sources:
        if bridge.id in retained or not bridge.parents:
            continue
        references = set(REFERENCE.findall(bridge.text)) - {sections[bridge.id]}
        if len(references) != 1:
            continue
        scope = bridge.parents[-1]
        local = [src for src in sources if src.id in retained and src.id < bridge.id
                 and src.number == scope.number and normalized(src.text) == normalized(scope.text)]
        referred = [src for src in sources if src.id in retained and sections[src.id] in references]
        if len(local) != 1 or len(referred) != 1 or not retained[local[0].id] & retained[referred[0].id]:
            continue
        # Include only additional clauses from the directly connected sections,
        # and require that a distinct retained quantity accounts for them.
        supporting = [src.id for src in sources if src.id in retained and sections[src.id] == sections[bridge.id]
                      and retained[src.id] - retained[local[0].id]]
        if len(supporting) != 1:
            continue
        ids = tuple(sorted({bridge.id, local[0].id, referred[0].id, *supporting}))
        return Group(ids, 0.80, (RETAINED_LIMITS,))
    return None


def propose_revision_groups(targets, sources, *, eligible, protected, retained_pairs):
    """Use document structure to build groups that text similarity alone cannot retrieve."""
    if len(sources) < 3 or not eligible:
        return {}
    scope_sections = {_section(old) for old, new in retained_pairs if _section(old) == _section(new)}
    sections = {clause.id: _section(clause) for clause in sources}
    results = propose_consolidations(targets, sources, eligible=eligible, protected=protected, sections=sections)
    local_scopes = [clause for clause in sources if sections[clause.id]
                    and (LOCAL_SCOPE.search(clause.text) or SCOPE_OPENING.search(clause.text))]
    remaining_scopes = {_section(clause) for clause in targets
                        if LOCAL_SCOPE.search(clause.text) or SCOPE_OPENING.search(clause.text)}
    for target in targets:
        if target.id not in eligible or target.id in results:
            continue
        available = [source for source in sources if source.id not in protected.get(target.id, ())]
        if (group := _with_reference(target, available, sections)) is not None:
            results[target.id] = [group]
            continue
        target_section = _section(target)
        if not target_section or not BROAD_SCOPE.search(target.text):
            continue
        family = target_section.split(".", 1)[0] + "."
        members = [clause for clause in local_scopes if sections[clause.id].startswith(family)
                   and sections[clause.id] not in remaining_scopes and clause.id not in protected.get(target.id, ())]
        member_sections = {sections[clause.id] for clause in members}
        if (3 <= len(members) <= MAX_GROUP_PARTS and len(member_sections) == len(members)
                and member_sections & scope_sections):
            ids = tuple(sorted(clause.id for clause in members))
            # A shared section family and surviving neighbors support review, not acceptance.
            results[target.id] = [Group(ids, 0.62, (BROADER_SCOPE,))]
    return results
