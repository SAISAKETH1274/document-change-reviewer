# Ordered and hierarchical group evaluation

The PDF parser now preserves visually separated, unnumbered paragraphs under a heading and recognizes spaced paragraph labels. Candidate generation uses ordered runs, numbered-list context, inherited conditions, distinctive phrases contributed by neighboring passages, and corroborated parallels across source sections. Contextual coverage runs in both directions. For unordered candidates, the reranker checks the weakest member before raising the score for the group. An ordered run with better evidence can supersede a candidate that contains only a subset of its members.

## Replay of the diagnosed cases

The engine retained every one of the 19 exact structural links it previously accepted and added 12. The comparisons use prepared passages, frozen exact-group labels, and the same checkpoints as the earlier runs.

| Fixture | Prior accepted groups | Updated accepted groups | Prior false structural matches | Updated false structural matches |
|---|---:|---:|---:|---:|
| Fifteen-merge diagnostic | 10/15 | 15/15 | 3 | 2 |
| Older thirteen-section regression | 4/10 | 9/10 | 2 | 1 |
| Scope and coverage revisions | 3/4 | 4/4 | 0 | 0 |
| Precision revisions | 2/3 | 3/3 | 1 | 0 |

The CEQ § 1502.3 consolidation now has a complete seven-part proposal and is accepted through PDF upload. The previously deferred five-part split in § 200.202 is now accepted. The remaining missed merge is § 25.110's two overlapping explanations of why generic identifiers should be used rarely. The NRC fixture still has a false split and a false merge involving wording shared across multiple provisions. [Earlier results](../precision/results.json) · [Updated diagnostic and older regression](results.json) · [Updated scope replay](scope_replay.json) · [Updated precision replay](precision_replay.json)

## Previously unscored sections

Five section pairs were labeled before inference. The holdout contains three splits and no labeled merges. In § 438.340 the scope is the closing submission and availability provisions. The former submission clause maps to the new lead-in and two triggers, with the three-year trigger labeled as an addition. Section 200.315 separates the exclusion of preliminary materials from the definition of research data. Section 200.420 separates the general cost principles from the instructions on unlisted costs. Sections 180.860 and 1502.6 are controls for an addition and a one-to-one rewrite.

The prepared-passage and PDF upload runs both accepted all three splits with zero false accepted structural groups. In the upload run, the parser recovered all 85 annotated passages and every one of the 88 returned quotes matched its cited page. A first PDF run exposed a wrapped 37 CFR citation being treated as a heading. The final PDF run repeats the same inputs after fixing that parser issue. These PDFs were reflowed from archived regulatory text. [Archived passages and source hashes](cfr_text.json) · [Frozen labels](cfr_gold.json) · [Results](results.json)

## Reproduce

Use the [pinned checkpoints](../scope_coverage/README.md#reproduce) and run from the project root.

```sh
.venv/bin/python -m benchmarks.evaluate_scope_coverage \
  --dataset benchmarks/ordered_groups --older-regression \
  --output benchmarks/ordered_groups/results.json
```
