# Two-sided span matching for rewritten merges

The experiment embeds short spans inside both versions of a clause. It uses all-MiniLM-L6-v2 and compares each old clause's best matching local span with each span of the new clause. Long spans are divided into windows of at most 22 words, with up to 16 representative spans per clause. The existing similarity floor, margins, requirement for distinct target spans, and global assignment and review policy are shared with the earlier contextual experiment. A regression test with fixed vectors verifies that the matcher can use relevant sentences alongside unrelated old material to recover a three-part nonadjacent merge. [Sentence encoder model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Fresh comparison

Seven section pairs contain 56 older passages and 53 newer passages. None of the case identifiers appeared in the earlier benchmarks. There are four labeled merges, including two larger nonadjacent groups from the BLM's published planning proposal. The other cases include a documented NRC reporting merge, a split, and ordinary revisions. The retained passages and labels were frozen before scoring in one annotation pass using official texts and preambles. The BLM conformity input includes the old conformance definition and monitoring passage alongside the old conformity section because the proposal explicitly imports both. [BLM proposal](https://www.govinfo.gov/content/pkg/FR-2026-11-10/html/2026-22860.htm) · [NRC proposal](https://www.govinfo.gov/content/pkg/FR-1998-08-13/html/98-21459.htm) · [NRC final rule](https://www.govinfo.gov/content/pkg/FR-2002-04-24/html/02-9663.htm) · [FCC revision](https://www.govinfo.gov/content/pkg/FR-2026-11-17/html/2026-23385.htm) · [OMB revision](https://www.govinfo.gov/content/pkg/FR-2024-04-22/html/2024-07496.htm)

| Pair scoring | Semantic merge retrieval | Complete merges proposed | Exact merges accepted | False merges accepted |
|---|---|---:|---:|---:|
| Lexical + embeddings | Phrase baseline or whole old clause → new spans | 0/4 | 0/4 | 1 |
| Lexical + embeddings | Old spans → new spans | 0/4 | 0/4 | 0 |
| Lexical + embeddings + cross-encoder | Phrase baseline or whole old clause → new spans | 0/4 | 0/4 | 1 |
| Lexical + embeddings + cross-encoder | Old spans → new spans | 0/4 | 0/4 | 0 |

A complete proposal contains every labeled passage. Exact and false acceptances exclude the review queue. With the cross-encoder, the new pass increased overall exact alignment F1 from 80.0% to 81.4%, reduced false alignments from 15 to 13 and increased deferred passages from 8 to 12. Both variants accepted the same exact three-part split. The two-sided run added one candidate to the pool of 50 links.

## What changed in the evidence

- **Earlier FCC diagnostic.** Matching the attachment sentence independently raised its best similarity from 0.473 to 0.809. The old final-statement passage also improved from 0.615 to 0.997. The third component still did not qualify, so the full merge was absent. [FCC final rule](https://www.govinfo.gov/content/pkg/FR-2026-11-17/html/2026-23385.htm)
- **BLM conformity (§ 1610.55).** The shorter spans surfaced a third component. The prior matcher had accepted a two-part group, and the new matcher sent a three-part hypothesis to review. The label contains four components. The missing old site-specific provision scored 0.697 against the new conformity passage but scored slightly higher against another passage, failing the target margin. [BLM proposal](https://www.govinfo.gov/content/pkg/FR-2026-11-10/html/2026-22860.htm)
- **BLM transition (§ 1610.80).** Two target spans had to represent three old passages. The distinct-span assignment could not propose the complete merge. [BLM proposal](https://www.govinfo.gov/content/pkg/FR-2026-11-10/html/2026-22860.htm)

The pass remains experimental through the benchmark and comparison API. The fresh result demonstrates more cautious output on this sample, with no gain in exact merge recovery.

## Reproduce

Use the [pinned baseline and contextual models](../semantic_merges/README.md#reproduce), then run from the project root.

```sh
.venv/bin/python -m benchmarks.evaluate_semantic_merges --two-sided --output benchmarks/two_sided_merges/results.json
```

[Archived passages and source hashes](cfr_text.json) · [Frozen labels](cfr_gold.json) · [Per-section results](results.json)
