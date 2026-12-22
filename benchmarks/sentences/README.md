# Sentence alignment on fresh FTC revisions

Eight sections came from two GovInfo edition pairs, with 77 older and 173 newer passages. The Endorsement Guides cover §§ 255.0–255.5 from 2023 to 2024, and the Safeguards Rule covers §§ 314.3–314.4 from 2021 to 2023. These sections were absent from both earlier benchmarks. The corpus uses archived XML paragraphs, including nested examples, and excludes separately tagged footnotes. [Endorsement Guides revision](https://www.govinfo.gov/content/pkg/FR-2023-07-26/html/2023-14795.htm) · [Safeguards Rule revision](https://www.govinfo.gov/content/pkg/FR-2021-12-09/html/2021-25736.htm)

The labels were frozen before inference in a single source-based annotation pass. Both matchers use the same clauses, checkpoints, global assignment and review rules. The sentence variant adds candidates using word and character TF-IDF similarity on sentence spans. Each component must contribute distinct evidence and can occur anywhere in its section. The app exposes this variant through `SENTENCE_ALIGNMENT=1`.

| Pair scoring | Matcher | Complete groups proposed | Exact groups accepted | False structural matches | Overall alignment F1 |
|---|---|---:|---:|---:|---:|
| Lexical | Clause | 2/4 | 2/4 | 1 | 89.2% |
| Lexical | Clause + sentence | 2/4 | 2/4 | 1 | 89.2% |
| Lexical + embeddings | Clause | 2/4 | 2/4 | 1 | 94.7% |
| Lexical + embeddings | Clause + sentence | 2/4 | 2/4 | 1 | 94.7% |
| Lexical + embeddings + cross-encoder | Clause | 2/4 | 2/4 | 1 | 96.5% |
| Lexical + embeddings + cross-encoder | Clause + sentence | 2/4 | 2/4 | 1 | 96.5% |

A complete proposal contains exactly the gold passage IDs on both sides of a split or merge, before global assignment. An exact acceptance contains those IDs in a result outside the review queue. A false structural match is an accepted split or merge whose IDs differ from the gold labels. Overall F1 also counts one-to-one alignments, additions and removals.

Both matchers proposed and accepted two of the three nonadjacent groups. They recovered the § 255.2 heat-pump example split and the § 314.4 separation of safeguard design from testing. They failed to propose the § 255.1 example merge and the § 314.4 split between risk identification and reassessment. The shared false positive linked old § 255.1 passage 3 to new passages 3 and 4. The benchmark includes four labeled structural groups, each with two components, so it supplies no evidence for gains on larger groups.

The PDF upload regression suite separately verifies that the opt-in matcher recovers a synthetic nonadjacent split after source sentences are removed. That fixture tests the behavior of the implementation. The real-revision experiment found no accuracy gain and leaves the feature opt-in.

The [follow-up diagnosis](../phrases/README.md#what-happened-in-the-ftc-cases) records a source-based correction to the historical § 314.4 label. This report and its results use the original frozen labels.

## Reproduce

Install the same pinned local checkpoints described in the [earlier benchmark](../holdout/README.md#reproduce), then run from the project root.

```sh
.venv/bin/python -m benchmarks.evaluate_sentences --output benchmarks/sentences/results.json
```

[Archived passage data](cfr_text.json), [labels and annotation notes](cfr_gold.json), and [per-section results](results.json) include the source locations, case-level errors and checkpoint hashes.
