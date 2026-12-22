# Fresh real-revision benchmark

The comparison uses 13 previously unscored section pairs from two rules, with 130 old and 121 new passages. Eight sections cover revisions to patient-record confidentiality in 42 CFR Part 2. Five cover revisions to federal financial assistance in 2 CFR, including one previously unscored Part 200 section. [HHS final rule](https://www.govinfo.gov/content/pkg/FR-2024-02-16/html/2024-02544.htm) · [OMB final rule](https://www.govinfo.gov/content/pkg/FR-2024-04-22/html/2024-07496.htm)

I selected sections with clear structural edits and accompanying ordinary changes, then froze the text-based annotations before running either matcher on them. The slice is targeted, has one annotation pass, and does not estimate accuracy across all regulations or test PDF parsing. No matcher settings were tuned on this set. The archived adjacent-pair matcher was first reproduced on the original corpus under all three model configurations.

## Results

| Configuration | Exact alignment F1, adjacent → expanded |
|---|---:|
| Lexical | 77.0% → 81.6% |
| Lexical + embeddings | 80.7% → 84.0% |
| Hybrid + cross-encoder | 82.8% → 85.7% |

For the cross-encoder configuration, overall precision rose from 79.8% to 84.1% and recall from 86.1% to 87.4%. The structural results were identical across the three model configurations within each version.

| Structural slice | Gold groups | Adjacent exact | Expanded exact | Expanded false positives |
|---|---:|---:|---:|---:|
| All structural changes | 10 | 0 | 3 | 2 |
| Splits | 4 | 0 | 1 | 1 |
| Merges | 6 | 0 | 2 | 1 |
| More than two component passages | 3 | 0 | 2 | 1 |
| Nonadjacent component passages | 5 | 0 | 2 | 1 |
| Both larger and nonadjacent | 1 | 0 | 1 | 0 |

An exact hit requires the complete set of passage IDs on both sides. The last three slices overlap. For example, the three-part, nonadjacent split counts in all three. The expanded search proposed just three of ten gold structures and accepted all three. The remaining seven were absent from the candidate pool. Cross-encoder scoring cannot recover a candidate the search did not generate.

## Examples

- In § 2.32, the old notice paragraph became three nonadjacent passages. The expanded engine found all three while leaving the intervening new material outside the split. [2023 volume](https://www.govinfo.gov/content/pkg/CFR-2023-title42-vol1/html/CFR-2023-title42-vol1.htm) · [2024 § 2.32](https://www.govinfo.gov/content/pkg/CFR-2024-title42-vol1/xhtml/CFR-2024-title42-vol1-part2.html#seqnum2.32)
- In § 25.200, the expanded engine recovered the nonadjacent merge of the registration maintenance and annual update passages. It also incorrectly grouped the now-absent funding-opportunity definition into another match. [2024 § 25.200](https://www.govinfo.gov/content/pkg/CFR-2024-title2-vol1/xhtml/CFR-2024-title2-vol1-part25.html#seqnum25.200) · [2025 § 25.200](https://www.govinfo.gov/content/pkg/CFR-2025-title2-vol1/xhtml/CFR-2025-title2-vol1-part25.html#seqnum25.200)
- In § 200.329, the expanded engine recovered the merge of the significant-developments introduction and its two examples. In § 25.110, it found only five of six passages in an expanded rule and got no exact credit. [2025 § 200.329](https://www.govinfo.gov/content/pkg/CFR-2025-title2-vol1/xhtml/CFR-2025-title2-vol1-part200.html#seqnum200.329) · [2025 § 25.110](https://www.govinfo.gov/content/pkg/CFR-2025-title2-vol1/xhtml/CFR-2025-title2-vol1-part25.html#seqnum25.110)

## Reproduce

Use the pinned checkpoints in the [original benchmark instructions](../holdout/README.md#reproduce). Run from the project root.

```sh
python -m pip install -r requirements-reranker.txt
python -m benchmarks.evaluate_fresh --output benchmarks/fresh/results.json
```

The runner first checks the old policy against the archived metrics, then evaluates both versions with the same checkpoints, candidate scoring configuration, and solver. Results record per-section misses, false positives, deferrals, and the gold candidates each method retrieved. The corpus records the originating XML URLs and hashes.

[Source passages](cfr_text.json) · [Frozen gold annotations](cfr_gold.json) · [Full side-by-side results](results.json)
