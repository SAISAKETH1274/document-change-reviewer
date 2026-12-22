"""Render word diffs and preserve the underlying source evidence."""

from dataclasses import asdict
from difflib import SequenceMatcher
import re

from .document import Clause

DISPLAY_TOKEN = re.compile(r"\S+\s*|\s+")


def make_row(kind: str, before: Clause | None, after: Clause | None) -> dict:
    left = before.text if before else ""
    right = after.text if after else ""
    a, b = DISPLAY_TOKEN.findall(left), DISPLAY_TOKEN.findall(right)
    # Keep the amount of word-diff work bounded for very long clauses.
    if kind in {"unchanged", "moved"} or len(a) + len(b) > 2400:
        delta_before = [{"text": left, "edited": False}] if left else []
        delta_after = [{"text": right, "edited": False}] if right else []
    else:
        delta_before, delta_after = [], []
        for action, a_start, a_end, b_start, b_end in SequenceMatcher(
            None, a, b, autojunk=False
        ).get_opcodes():
            if a_start != a_end:
                delta_before.append({"text": "".join(a[a_start:a_end]), "edited": action != "equal"})
            if b_start != b_end:
                delta_after.append({"text": "".join(b[b_start:b_end]), "edited": action != "equal"})

    return {
        "id": f"{before.id if before else 'x'}-{after.id if after else 'x'}",
        "kind": kind,
        "before": asdict(before) if before else None,
        "after": asdict(after) if after else None,
        "before_diff": delta_before,
        "after_diff": delta_after,
    }
