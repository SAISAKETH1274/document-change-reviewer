"""Compare baselines, global alignment, structure, and local embeddings."""

import argparse
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from pypdf import PdfReader

from examples.make_pdfs import ADVANCED_AFTER, ADVANCED_BEFORE, AFTER, BEFORE, write_pdf
from reviewer.baseline import greedy_compare
from reviewer.compare import compare_with_report
from reviewer.document import normalized, read_pdf
from reviewer.semantics import load_local_model

Event = tuple[str, tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class Case:
    name: str
    before: list
    after: list
    labels: tuple[tuple, ...]


def case(name, before, after, *events):
    return Case(name, before, after, events)


CASES = [
    case("Mixed edits", BEFORE, AFTER, ("modified", 2, 2), ("removed", 5, None), ("added", None, 6), ("moved", 3, 5)),
    case("Structural changes", ADVANCED_BEFORE, ADVANCED_AFTER,
         ("modified", 2, 2), ("removed", 5, None), ("added", None, 6), ("moved", 3, 5),
         ("split", 7, (7, 8)), ("merged", (8, 9), 9)),
    case(
        "Insertion and renumbering",
        [[("1. Retention", "Records are kept for 18 months."), ("2. Review", "Owners review records every spring.")]],
        [[("1. Backup", "Create encrypted snapshots every weekend."), ("2. Retention", "Records are kept for 18 months."),
          ("3. Review", "Owners review records every spring.")]],
        ("added", None, 1),
    ),
    case(
        "Obligation wording",
        [[("1. Notification", "The sponsor may notify the review team after onboarding.")]],
        [[("1. Notification", "The sponsor must notify the review team after onboarding.")]],
        ("modified", 1, 1),
    ),
    case(
        "Pagination only",
        [[("1. Scope", "This policy governs managed accounts."),
          ("2. Reporting", "The service team publishes reports every month.")]],
        [[("1. Scope", "This policy governs managed accounts.")],
         [("2. Reporting", "The service team publishes reports every month.")]],
    ),
    case(
        "Reordered clause with an edit",
        [[("1. Access Review", "Sponsors shall review all vendor accounts on a quarterly schedule."),
          ("2. Exceptions", "The compliance office logs exceptions."),
          ("3. Support", "The help desk answers technical questions.")]],
        [[("1. Exceptions", "The compliance office logs exceptions."),
          ("2. Support", "The help desk answers technical questions."),
          ("3. Access Review", "Sponsors shall review all vendor accounts on a monthly schedule.")]],
        ("modified", 1, 3),
    ),
    case(
        "Unrelated replacement",
        [[("1. Training", "Employees attend fire drills.")]],
        [[("1. Invoices", "Suppliers itemize shipping costs.")]],
        ("removed", 1, None), ("added", None, 1),
    ),
    case(
        "Ambiguous rewritten clauses",
        [[("1. First Review", "Teams must review shared access monthly."),
          ("2. Second Review", "Teams must review shared access quarterly.")]],
        [[("3. New Review", "Teams must review shared access yearly.")]],
        ("review", (1, 2), 1),
    ),
    case(
        "Paraphrased security notification",
        [[("1. Security incidents", "Vendors shall notify the security team of suspected data breaches within 24 hours.")]],
        [[("4. Cybersecurity events", "Suppliers must report a potential compromise to security within one day.")]],
        ("modified", 1, 1),
    ),
    case(
        "Same heading with changed subject",
        [[("1. Records", "Retain purchase receipts in the accounting folder for four years.")]],
        [[("1. Records", "Store safety inspection logs near the equipment register.")]],
        ("review", 1, 1),
    ),
    case(
        "Similar clauses with distinct owners",
        [[("1. Audit archives", "Compliance teams store signed audit reports in a restricted folder."),
          ("2. Vendor archives", "Procurement teams store signed vendor awards in a restricted folder.")]],
        [[("1. Vendor archives", "Procurement teams store signed supplier awards in a restricted folder."),
          ("2. Audit archives", "Compliance teams store signed audit reports in a restricted repository.")]],
        ("modified", 1, 2), ("modified", 2, 1),
    ),
    case(
        "Structural change across a page break",
        [[("1. Access termination", "Managers disable shared directories on departure. Payroll staff remove dashboard credentials after final processing.")]],
        [[("1. Shared directories", "Managers disable shared directories on departure.")],
         [("2. Dashboard credentials", "Payroll staff remove dashboard credentials after final processing.")]],
        ("split", 1, (1, 2)),
    ),
    case(
        "Formatting without text changes",
        [[("1. Applicability", "Employees  and  contractors must use the approved workspace.")]],
        [[("22. Applicability", "Employees and contractors must use the approved workspace.")]],
    ),
]


def _ids(values):
    if values is None:
        return ()
    return (values,) if isinstance(values, int) else tuple(values)


def _event(kind, old, new) -> set[Event]:
    before, after = _ids(old), _ids(new)
    if kind == "review":
        # A reviewer must inspect the ambiguous clauses. The speculative pairing
        # itself is not gold and should not be scored as if it were settled.
        return {("review", (i,), ()) for i in before} | {("review", (), (j,)) for j in after}
    if kind == "unchanged":
        return set()
    return {(kind, before, after)}


def _row_parts(row, side):
    return row.get(f"{side}_clauses", [row[side]] if row[side] else [])


def _predictions(rows):
    return set().union(*[
        _event(row["kind"], [c["id"] for c in _row_parts(row, "before")],
               [c["id"] for c in _row_parts(row, "after")])
        for row in rows
    ])


def positional_diff(before, after) -> set[Event]:
    """Plain sequence diff with ordinal pairing inside replacement blocks."""
    first = [(normalized(item.title), normalized(item.text)) for item in before]
    second = [(normalized(item.title), normalized(item.text)) for item in after]
    events = set()
    for action, q, r, s, t in SequenceMatcher(None, first, second, autojunk=False).get_opcodes():
        if action == "equal":
            continue
        old_ids = [item.id for item in before[q:r]]
        new_ids = [item.id for item in after[s:t]]
        n = min(len(old_ids), len(new_ids))
        events.update(("modified", (a,), (b,)) for a, b in zip(old_ids[:n], new_ids[:n]))
        events.update(("removed", (a,), ()) for a in old_ids[n:])
        events.update(("added", (), (b,)) for b in new_ids[n:])
    return events


def evaluate(model=None):
    methods = [
        ("Positional diff", lambda a, b: positional_diff(a, b)),
        ("Greedy matcher", lambda a, b: greedy_compare(a, b)),
        ("Global one-to-one", lambda a, b: compare_with_report(a, b, allow_groups=False)[0]),
        ("Global + split/merge", lambda a, b: compare_with_report(a, b)[0]),
    ]
    if model is not None:
        methods.append(("Global + local embeddings", lambda a, b: compare_with_report(a, b, model)[0]))
    totals = {name: Counter() for name, _ in methods}
    times = {name: [] for name, _ in methods}
    misses = []
    citation_hits = citation_total = 0
    with TemporaryDirectory() as folder:
        paths = {side: Path(folder) / f"{side}.pdf" for side in ("before", "after")}
        for sample in CASES:
            write_pdf(paths["before"], sample.before)
            write_pdf(paths["after"], sample.after)
            a, b = (read_pdf(path.read_bytes())[0] for path in paths.values())
            gold = set().union(*[_event(*event) for event in sample.labels])
            source_pages = {
                side: [normalized(page.extract_text()) for page in PdfReader(path).pages]
                for side, path in paths.items()
            }
            for name, method in methods:
                start = perf_counter()
                result = method(a, b)
                times[name].append((perf_counter() - start) * 1000)
                predicted = result if isinstance(result, set) else _predictions(result)
                correct, extra, missed = len(predicted & gold), predicted - gold, gold - predicted
                totals[name].update(correct=correct, extra=len(extra), missed=len(missed))
                if name != methods[-1][0]:
                    continue
                if extra or missed:
                    misses.append({"case": sample.name, "missed": sorted(missed), "extra": sorted(extra)})
                for row in result:
                    if row["kind"] == "unchanged":
                        continue
                    for side in source_pages:
                        for part in _row_parts(row, side):
                            for item in part["evidence"]:
                                citation_hits += normalized(item["quote"]) in source_pages[side][item["page"] - 1]
                                citation_total += 1
    metrics = {}
    for name, counts in totals.items():
        correct, extra, missed = (counts[key] for key in ("correct", "extra", "missed"))
        precision = correct / max(1, correct + extra)
        recall = correct / max(1, correct + missed)
        metrics[name] = {**counts, "precision": precision, "recall": recall,
                         "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0,
                         "median_match_ms": round(median(times[name]), 2)}
    return {"document_pairs": len(CASES), "methods": metrics, "misses": misses,
            "citations": {"verified": citation_hits, "total": citation_total}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", help="Optional local Model2Vec checkpoint directory")
    parser.add_argument("--json", action="store_true", help="Emit the full benchmark report as JSON")
    args = parser.parse_args()
    model = load_local_model(args.model_dir) if args.model_dir else None
    report = evaluate(model)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"Synthetic PDF pairs: {report['document_pairs']}")
    for name, row in report["methods"].items():
        print(f"{name:<25} precision={row['precision']:.1%} recall={row['recall']:.1%} "
              f"F1={row['f1']:.1%} median={row['median_match_ms']:.2f} ms")
    for failure in report["misses"]:
        print(f"{failure['case']}: missed {failure['missed']}; extra {failure['extra']}")
    cites = report["citations"]
    print(f"Exact quoted text found on cited pages: {cites['verified']}/{cites['total']}")


if __name__ == "__main__":
    main()
