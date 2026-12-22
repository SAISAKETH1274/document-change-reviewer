"""Run the aligner on reproducible, larger synthetic policy comparisons."""

import argparse
from random import Random
from statistics import median
from time import perf_counter

from reviewer.compare import compare_with_report
from reviewer.document import parse_pages
from reviewer.semantics import load_local_model


def build_pair(size: int, seed: int):
    rng = Random(seed)
    changed = set(rng.sample(range(size), size // 5))
    before, after = [], []
    nouns = ["audit", "custody", "identity", "network", "budget", "privacy", "supplier", "facility"]
    for i in range(size):
        unit = f"{nouns[i % len(nouns)]}-{i + 100:03}"
        caption = f"Oversight for {unit}"
        baseline = f"The {unit} liaison must send the signed verification register to headquarters within 30 days."
        before.append(f"{i + 1}. {caption}\n{baseline}")
        wording = baseline.replace("30 days", "14 days") if i in changed else baseline
        after.append(f"{i + 1}. {caption}\n{wording}")
    return parse_pages(["\n".join(before)]), parse_pages(["\n".join(after)]), changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", help="Optional local Model2Vec checkpoint directory")
    args = parser.parse_args()
    model = load_local_model(args.model_dir) if args.model_dir else None
    warm_a, warm_b, _ = build_pair(10, seed=83)
    compare_with_report(warm_a, warm_b, model)
    print("Clauses per version | exact correct edits | needs review | candidate edges | median ms")
    for size in (40, 120, 240):
        before, after, changed = build_pair(size, seed=83)
        durations = []
        for _ in range(5):
            start = perf_counter()
            rows, engine = compare_with_report(before, after, model)
            durations.append((perf_counter() - start) * 1000)
        count = sum(
            row["kind"] == "modified" and row["before"]["id"] == row["after"]["id"]
            and row["before"]["id"] - 1 in changed
            for row in rows
        )
        reviews = sum(row["kind"] == "review" for row in rows)
        print(f"{size:>19} | {count:>15}/{len(changed):<3} | {reviews:>12} | {engine['candidate_count']:>15} | {median(durations):>8.2f}")


if __name__ == "__main__":
    main()
