# Structural precision regression

## What produced the extra false matches

- In § 2.16, an old provision ended with a short sentence introducing a list. The revision gave that introduction its own paragraph. Sentence retrieval credited the prompt as a moved requirement and proposed a split where the labels call for a retained provision and a new paragraph. The whole-group reranker increased the candidate score from 0.880 to 0.995.
- In § 25.205, the correct merge combines old paragraphs 2 and 4. Paragraph 1 shares registration language with paragraph 2 and was incorrectly added to the merge. Requiring at least three members in the permissive semantic pass made the two-member group unavailable. Giving each destination span its single best local match also hid paragraph 2's support for wording common to both old paragraphs. The whole-group reranker increased the three-member candidate score from 0.796 to 0.907.

Sentence retrieval now excludes short list prompts from independent alignment evidence. Semantic coverage can propose two-member groups and credit multiple sources as alternative explanations for shared wording. Each selected source must still explain at least one destination span that the other group members do not cover. The reranker and global acceptance thresholds remain the same.

## Regression results

The previous stack was replayed in an isolated snapshot with the same checkpoints, frozen labels, and benchmark harness. Its older regression and merge diagnostic totals reproduce the archived reports. Counts below include accepted exact groups and count review separately. [Previous run](baseline.json) · [Updated run](results.json)

| Dataset and measure | Previous | Updated |
|---|---:|---:|
| Older regression, false structural matches | 4 | 2 |
| Older regression, exact structural matches | 3/10 | 4/10 |
| Older regression, overall alignment F1 | 84.4% | 86.4% |
| Merge diagnostic, complete merge proposals | 9/15 | 10/15 |
| Merge diagnostic, exact merges accepted | 9/15 | 10/15 |
| Merge diagnostic, false merges | 2 | 2 |

The updated stack retained all nine previously accepted diagnostic merges by section and passage ID. It added FAA § 91.1003. It retained both previously accepted merges on the older regression set and added § 25.205.

## Fresh real revisions

Five previously unscored section pairs from HHS, OMB, and CEQ were labeled before either version ran. § 435.916 is scoped to the closing ineligibility and accessibility provisions. § 460.71 has a two-part split. § 1502.3 combines seven short, unnumbered paragraphs. §§ 430.3 and 200.434 provide controls for similar wording across provisions. [Archived passages and source hashes](cfr_text.json) · [Frozen passage labels](cfr_gold.json)

Both versions produced the same fresh results. They accepted the § 435.916 merge and the § 460.71 split. On prepared passages, both incorrectly accepted an incomplete three-of-seven group for § 1502.3. The lexical shortlist misses very short fragments, and the contextual matcher scored larger pieces of the destination rather than proposing the full ordered group. In the reflowed PDF, the parser absorbed all seven unnumbered paragraphs into the enclosing heading before matching. Both versions recovered 73 of 80 annotated passages through upload and verified all 76 returned page quotes. The PDF layouts were generated from the real archived text.

## Reproduce

Use the [pinned checkpoints](../scope_coverage/README.md#reproduce) and run from the project root.

```sh
.venv/bin/python -m benchmarks.evaluate_scope_coverage \
  --dataset benchmarks/precision --older-regression \
  --output benchmarks/precision/results.json
```
