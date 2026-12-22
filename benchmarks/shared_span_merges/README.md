# Multiple source clauses supporting one target span

The shared-span pass divides a short target span into nonoverlapping evidence slots at punctuation and conjunctions. Two old clauses can support the same parent span when both score above the semantic similarity floor, each supports a separate slot, and each slot has a matching content term specific to its assigned source among the competing sources for that slot. The assignment uses a slot at most once. Shared-span proposals supplement the previous two-sided proposals, and the existing global assignment and review rules handle selection. The extra pass considers groups from two to eight component clauses, including adjacent and nonadjacent groups. [Contextual encoder model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Fresh revisions

Five previously unscored section pairs contain 56 older passages and 30 newer passages, with four labeled merges. Two have at least three components and span nonadjacent passages. A single annotation pass used the regulatory text and the agencies' explanations before inference. The BLM wilderness operating standards and the EPA other-permit requirements use the consolidated target provisions, including their numbered children, as one passage. The EPA excerpt includes the old guidance between the two source passages as a check against overgrouping. [BLM 2026 planning proposal](https://www.govinfo.gov/content/pkg/FR-2026-11-10/html/2026-22860.htm) · [BLM wilderness proposal](https://www.govinfo.gov/content/pkg/FR-1996-12-19/html/96-31957.htm) · [BLM wilderness final rule](https://www.govinfo.gov/content/pkg/FR-2000-12-14/html/00-31656.htm) · [EPA stormwater final rule](https://www.govinfo.gov/content/pkg/FR-2016-12-09/html/2016-28426.htm)

| Pair scoring | Merge retrieval | Complete merges proposed | Exact merges accepted | False merges accepted |
|---|---|---:|---:|---:|
| Lexical + embeddings | Two-sided | 1/4 | 1/4 | 0 |
| Lexical + embeddings | Two-sided with shared spans | 1/4 | 1/4 | 0 |
| Lexical + embeddings + cross-encoder | Two-sided | 1/4 | 1/4 | 1 |
| Lexical + embeddings + cross-encoder | Two-sided with shared spans | 1/4 | 1/4 | 1 |

A complete proposal has exactly the labeled before and after passage IDs. Exact and false acceptances exclude the review queue. The shared-span pass added zero candidates on this corpus. With either scoring configuration, both versions accepted the EPA consolidation and failed to propose both larger nonadjacent merges. The cross-encoder accepted an incomplete BLM wilderness merge of two of the three labeled passages. One omitted passage scored 0.696 against the consolidation and 0.836 against a different revised passage. It failed the target-specificity margin before the shared-span assignment. The proposal and final-rule preamble explicitly describe overlapping operating requirements, which makes attribution difficult from the consolidated text alone. [BLM wilderness final rule](https://www.govinfo.gov/content/pkg/FR-2000-12-14/html/00-31656.htm)

The controlled regression case exercises two old clauses supporting a single revised sentence about invoices and backup checks. Distinct evidence yields a merge, and duplicate invoice clauses yield no shared-span group in that fixture. The local encoder also retrieves that demonstration pair. The fresh result leaves the feature experimental in the comparison API and benchmark.

## Reproduce

Use the [pinned checkpoints](../semantic_merges/README.md#reproduce) from the project root.

```sh
.venv/bin/python -m benchmarks.evaluate_semantic_merges --shared-spans --output benchmarks/shared_span_merges/results.json
```

[Archived passages and provenance](cfr_text.json) · [Frozen labels](cfr_gold.json) · [Per-section results](results.json)
