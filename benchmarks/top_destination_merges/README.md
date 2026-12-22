# Global merge selection from multiple candidate destinations

The prior contextual pass required each old clause to favor one new passage by at least 0.035 cosine similarity. The experimental pass also keeps up to three destinations per old clause above the same 0.62 floor. These alternatives enter both the two-sided span search and the shared-span search. Complete proposals still need independent span evidence and target coverage. Existing proposals keep their scores, and the global optimizer can use a clause only once across all selected matches. The existing review rules also apply. A fixed-vector regression test verifies that a second-choice destination can form a merge that the optimizer selects.

## Fresh revisions

Seven previously unscored section pairs contain 90 older and 67 newer passages. They have 15 labeled merges, including one nonadjacent three-part consolidation. The test uses archived CFR editions and published proposals paired with their final rules. Labels were prepared from the texts and agency explanations in one pass before inference on each pair. The Farm Credit Administration example was added after the initial six-pair run to cover a documented larger nonadjacent merge. The matcher settings and the initial cases stayed fixed for that addition. [FAA proposal](https://www.govinfo.gov/content/pkg/FR-2001-07-18/html/01-17503.htm) · [FAA final rule](https://www.govinfo.gov/content/pkg/FR-2003-09-17/html/03-23021.htm) · [USDA Market Access Program proposal](https://www.govinfo.gov/content/pkg/FR-2009-09-08/html/E9-21552.htm) · [USDA final rule](https://www.govinfo.gov/content/pkg/FR-2012-05-17/pdf/2012-11601.pdf) · [CEQ final rule](https://www.govinfo.gov/content/pkg/FR-2020-07-16/html/2020-15179.htm) · [NRC final rule](https://www.govinfo.gov/content/pkg/FR-2002-04-24/html/02-9663.htm) · [Farm Credit Administration final rule](https://www.govinfo.gov/content/pkg/FR-2013-04-18/pdf/2013-09166.pdf)

| Pair scoring | Merge retrieval | Complete merges proposed | Exact merges accepted | False merges accepted |
|---|---|---:|---:|---:|
| Lexical + embeddings | Shared spans | 2/15 | 2/15 | 2 |
| Lexical + embeddings | Top three destinations | 2/15 | 2/15 | 2 |
| Lexical + embeddings + cross-encoder | Shared spans | 2/15 | 2/15 | 2 |
| Lexical + embeddings + cross-encoder | Top three destinations | 2/15 | 2/15 | 2 |

A complete proposal contains exactly the labeled source passage IDs and destination. Accepted counts exclude the review queue. The phrase-only comparison had the same outcome as the shared-span baseline. Top-three retrieval added zero complete or partial candidates to the pool of 82 links on these cases. The two exact matches were the USDA evaluation-plan merge and the CEQ applicant-work merge. The Farm Credit Administration merge remained absent at retrieval.

## Error analysis

- In NRC § 35.643, repeated old checklist entries describe the same checks for different equipment classes. In the final regulation they often land in a single, short requirement. They supply overlapping wording without independently assignable evidence spans. For the written-procedures merge, the correct destination ranked third for both components, but their respective best similarities to it were 0.468 and 0.456, under the 0.62 floor. [NRC proposal](https://www.govinfo.gov/content/pkg/FR-1998-08-13/html/98-21459.htm) · [NRC final rule](https://www.govinfo.gov/content/pkg/FR-2002-04-24/html/02-9663.htm)
- Replaying three prior cases as diagnostics produced three additional hypotheses and zero new exact matches. With the cross-encoder, the previous FCC § 1.1312 and BLM § 1610.70 cases each gained one false accepted merge. The extra BLM § 1610.55 hypothesis was an incomplete consolidation and did not add a false acceptance. These older cases are separate from the fresh table.

The top-three variant remains experimental through the comparison API and benchmark. This run supplies no evidence of increased exact merge recovery.

## Reproduce

Use the [pinned checkpoints](../semantic_merges/README.md#reproduce) and run from the project root.

```sh
.venv/bin/python -m benchmarks.evaluate_semantic_merges --top-destinations --output benchmarks/top_destination_merges/results.json
```

[Archived passages and source hashes](cfr_text.json) · [Frozen passage labels](cfr_gold.json) · [Per-section results](results.json)
