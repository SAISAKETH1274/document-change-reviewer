# Large nonadjacent merge holdout

Both matcher versions were evaluated on the same prepared regulatory passages, using the same local checkpoints and acceptance rules. The holdout includes five hand-labeled merges of three to six nonadjacent passages across three previously unscored section bundles. Labels were frozen before inference. Nearby provisions and a two-part merge were included as controls. The published annual editions supply the passage text, and the agencies' final-rule explanations inform the labels. The scope is the listed excerpts from each revision. [Frozen passages and source hashes](cfr_text.json) · [Frozen labels](cfr_gold.json)

| Measure | Previous matcher | Updated matcher |
|---|---:|---:|
| Complete large nonadjacent merge proposals | 0/5 | 0/5 |
| Exact large nonadjacent merges accepted | 0/5 | 0/5 |
| False merges accepted, any size | 2 | 2 |
| False large nonadjacent merges accepted | 0 | 0 |

Both versions accepted the same two incorrect two-passage merges. The updated matcher produced no structural proposal for any of the five target passages. The misses occurred before optimization and the review threshold. In four cases it also produced no one-to-one candidate for that destination. For the cost-recovery provision it selected a single candidate and sent it to review. [Recorded results](results.json)

## Reference groups

| Revised provision | Old passages | Basis |
|---|---:|---|
| OSHA § 1910.23(b)(7) | 6 | A common rule for puncture and laceration hazards replaces requirements scattered across wood, metal, and fixed ladder provisions. |
| OSHA § 1910.23(b)(8) | 3 | A general designed-use requirement replaces restrictions on specific uses in the old portable ladder provisions. |
| OSHA § 1910.23(b)(10) | 4 | A common rule for taking defective ladders out of service consolidates precautions from the old general-industry wood and metal ladder rules. Maritime and construction provisions are outside this excerpt. |
| NPS § 14.9 | 5 | A general resource disposition, mitigation, and compensation provision replaces several right-of-way terms and a construction-material allowance. |
| NPS § 14.7(a) | 5 | A general cost-recovery provision combines the selected old rules for application processing, withdrawal, denial, monitoring, and termination. |

The source provisions often describe narrow examples or duties for particular equipment. The revised text expresses them as broad requirements. The two agencies identify these relationships in their section-by-section explanations. The exact passage groups are manual annotations. [OSHA final rule](https://www.govinfo.gov/content/pkg/FR-2016-11-18/html/2016-24557.htm) · [NPS final rule](https://www.govinfo.gov/content/pkg/FR-2024-12-05/html/2024-28348.htm)

## Reproduce

Use the existing pinned local checkpoints. The previous matcher is restored in a temporary directory using the reverse patch. The harness verifies the restored matcher against archived section-level results before publishing the fresh comparison.

```sh
prior=$(mktemp -d)
cp -R reviewer "$prior/reviewer"
patch -s -p1 -d "$prior" < benchmarks/large_nonadjacent/previous.patch
.venv/bin/python -m benchmarks.evaluate_large_nonadjacent \
  --previous-tree "$prior" --output benchmarks/large_nonadjacent/results.json
```
