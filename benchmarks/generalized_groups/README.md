# Broad replacement rules

The previous matcher proposed none of the five labeled nonadjacent merges with at least three old members in the [large-merge benchmark](../large_nonadjacent/README.md). Replaying the previous configuration reproduced its archived predictions and candidate counts.

| Prior miss | Where candidate generation failed |
| --- | --- |
| OSHA ladder puncture and laceration, §1910.23(b)(7), six members | The older clauses described particular surfaces and defects. None survived lexical retrieval for the broad rule, and individual contextual span scores were below the original .62 gate. |
| OSHA intended ladder use, §1910.23(b)(8), three members | All three old clauses had strong contextual matches to the same short passage. The prior semantic pass required multiple destination slots and independent coverage, so it could never emit this group. The updated matcher proposes and accepts the exact three members. |
| OSHA defective ladders, §1910.23(b)(10), four members | Only two old members passed the original local similarity gate. One weak member had particularly low cross-encoder relevance, so allowing shared coverage alone could not complete the group. |
| NPS resource impacts, §14.9, five members | None survived the lexical shortlist. Local semantic similarities ranged from .325 to .615 as the new rule compressed several resource-specific provisions into a generic mitigation rule. |
| NPS cost recovery, §14.7(a), five members | Lexical retrieval kept one member. Other passages scored similarly against neighboring payment language, and the replacement itself is longer than the compact targets handled by the added pass. |

The new pass lets three to eight nonadjacent old provisions across multiple scopes support a compact destination. A contextual encoder retrieves candidates and a cross-encoder compares each old passage against competing destinations. Repeated local scope statements can corroborate a shared rewrite when every member strongly favors the broader scope. The document-wide optimizer can still defer the group. When selection of a broad merge displaces a competing structural link, the uncovered endpoints of that link go to review if they remain unmatched.

## Evaluation

Both runs use the same text, labels, models, optimizer, and ordinary matching passes. The baseline disables the added pass. An exact merge requires every old member and the exact new destination. Candidate counts require a proposal for that whole group. Accepted false links include incorrect matches of any kind, including add/remove decisions. The report compares false links by section and their full clause IDs.

| Corpus | Complete merge proposals | Exact accepted merges | Accepted false merge links | Accepted false links of any kind | Newly accepted false links |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original diagnosis, five large nonadjacent merges | 0 → 1 | 0 → 1 | 2 → 1 | 35 → 31 | 0 |
| Development, four merges | 0 → 1 | 0 → 1 | 1 → 1 | 24 → 15 | 0 |
| Confirmation, two merges | 0 → 0 | 0 → 0 | 0 → 0 | 8 → 8 | 0 |
| Semantic regression, fifteen merges | 15 → 15 | 15 → 15 | 1 → 1 | 4 → 4 | 0 |

The original-diagnosis row counts complete proposals and exact merges among the five target merges. Its false columns count all accepted links of the indicated type. The extra two endpoints deferred on that run came from a displaced incorrect two-member merge. The ordered and older regression suites also produced identical accepted results between versions.

The development set labels were created before model scoring using agency explanations and crosswalks. The first run found zero of four merges. The added repeated-scope rule then recovered all eight clauses in the OSHA shipyard scope consolidation. The FAA ground/water handling and vibration sections and the BOEM survey consolidation still missed. The FAA cases use complete section bodies, the shipyard case uses archived scope sentences and an illumination control, and BOEM uses report name and purpose columns with the examples outside the benchmark. [OSHA shipyard final rule](https://www.govinfo.gov/content/pkg/FR-2011-05-02/html/2011-9567.htm) · [FAA final rule and crosswalk](https://www.govinfo.gov/content/pkg/FR-2016-12-30/html/2016-30246.htm) · [BOEM final rule](https://www.govinfo.gov/content/pkg/FR-2024-05-15/html/2024-08791.htm)

The [confirmation fixtures](../generalized_confirmation/) were annotated independently of model outputs after the change was frozen. They cover the five-source OSHA walking-surface scope consolidation and the Head Start funding/match rewrite. The walking-surface case uses different passages from a rulemaking already represented in diagnosis. The Head Start revision is from a new rulemaking. Both matchers missed both complete groups. This confirms zero new accepted false links in these excerpts, with recall improvement still unverified on the confirmation set. [OSHA walking-working surfaces final rule](https://www.govinfo.gov/content/pkg/FR-2016-11-18/html/2016-24557.htm) · [Head Start final rule and redesignation table](https://www.govinfo.gov/content/pkg/FR-2016-09-06/html/2016-19748.htm)

## Reproduce

Set up the [local checkpoints](../../README.md#optional-local-embeddings), then run from the project root. On later reviewer versions, this compares the current code with and without the shared-purpose pass. Keep the archived result by using a separate output file.

```sh
python -m benchmarks.evaluate_generalized_groups --output /tmp/generalized-replay.json
```

[The result file](results.json) records the data, checkpoint and reviewer source hashes, exact candidate identities, missed and deferred links, and accepted false-link changes. The evaluation uses prepared source-text excerpts. It does not score PDF extraction for these datasets.
