# Phrase alignment on fresh regulatory revisions

## What happened in the FTC cases

- **Endorsement Guides § 255.1.** Old passages 8 and 9 both made the sentence shortlist for new passage 18. Together they covered about 0.26 on the matcher's weighted similarity scale, below its 0.48 cutoff. Changing bloggers and their posts into influencers and videos lowered whole-sentence similarity while leaving distinctive phrases about the lotion review and the advertiser's oversight. The phrase pass proposes and accepts the merge in the lexical diagnostic run. [FTC Endorsement Guides revision](https://www.govinfo.gov/content/pkg/FR-2023-07-26/html/2023-14795.htm)
- **Safeguards Rule § 314.4.** The prior label mapped old passage 3 to new passages 6 and 9. Passage 6 carries forward the general risk assessment and safeguard evaluation. Passage 9 specifies a new criterion for the written assessment in § 314.4(b)(1)(ii). Its strongest sentence similarity to old passage 3 was 0.26, below the 0.49 shortlist gate. The FTC preamble and the text support mapping 3 to 6 and labeling 9 as an addition. The archived label remains in the original fixture. [FTC Safeguards Rule revision](https://www.govinfo.gov/content/pkg/FR-2021-12-09/html/2021-25736.htm)

On the eight FTC sections, the lexical sentence matcher proposed and accepted two of the four originally labeled structural groups. Adding phrases raised both counts to three, with one false structural match for each matcher. Reclassifying the Safeguards case reduces the denominator to three and leaves those counts intact. This is a diagnostic comparison on the cases used to design the change.

## Fresh benchmark

The fresh corpus contains eight previously unscored section pairs, with 121 older passages and 145 newer passages. It includes the Medicaid and CHIP annual CFR revisions, OMB's federal awards revisions, the NRC's published proposal and final medical-use rule, and CEQ's 2020 consolidation of environmental effects requirements. Each case had a single source-based annotation pass before inference. The CEQ case was added after the initial seven-case run to cover a documented three-part nonadjacent merge. The matchers, checkpoints and decision rules were fixed across both runs. This targeted set evaluates paragraph alignment on archived text. [CMS Medicaid and CHIP enrollment rule](https://www.govinfo.gov/content/pkg/FR-2024-04-02/html/2024-06566.htm) · [CMS managed care rule](https://www.govinfo.gov/content/pkg/FR-2024-05-10/html/2024-08085.htm) · [OMB revision](https://www.govinfo.gov/content/pkg/FR-2024-04-22/html/2024-07496.htm) · [NRC proposal](https://www.govinfo.gov/content/pkg/FR-1998-08-13/html/98-21459.htm) · [NRC final rule](https://www.govinfo.gov/content/pkg/FR-2002-04-24/html/02-9663.htm) · [CEQ final rule](https://www.govinfo.gov/content/pkg/FR-2020-07-16/html/2020-15179.htm)

The phrase pass finds ordered three-word sequences after removing stop words. It tracks the source positions covered by each component. Each component must contribute distinct coverage, and the search can combine passages from across the section. The existing global matcher and review rules decide whether to return a proposal as a match.

| Scoring | Matcher | Complete groups proposed | Exact groups accepted | False positives | Overall F1 |
|---|---|---:|---:|---:|---:|
| Lexical | Clause or clause + sentence | 8/12 | 5/12 | 2 | 90.2% |
| Lexical | Clause + sentence + phrase | 8/12 | 5/12 | 3 | 89.1% |
| Lexical + embeddings | Clause or clause + sentence | 8/12 | 5/12 | 2 | 89.9% |
| Lexical + embeddings | Clause + sentence + phrase | 8/12 | 5/12 | 4 | 88.8% |
| Lexical + embeddings + cross-encoder | Clause or clause + sentence | 8/12 | 5/12 | 3 | 90.9% |
| Lexical + embeddings + cross-encoder | Clause + sentence + phrase | 8/12 | 5/12 | 5 | 89.4% |

A complete proposal contains exactly the labeled passage IDs before assignment. An exact acceptance is a complete group returned outside the review queue. A false positive is an accepted structural link absent from the labels. The grouping counts were identical for the clause baseline and clause-plus-sentence across these configurations.

### Structural slices with the cross-encoder

| Slice | Gold | Complete proposed, sentence → phrase | Exact accepted, sentence → phrase | False positives, sentence → phrase |
|---|---:|---:|---:|---:|
| Splits | 8 | 7 → 7 | 5 → 5 | 1 → 3 |
| Merges | 4 | 1 → 1 | 0 → 0 | 2 → 2 |
| At least three component clauses | 8 | 6 → 6 | 3 → 3 | 2 → 3 |
| Nonadjacent | 5 | 3 → 3 | 3 → 3 | 2 → 4 |
| At least three and nonadjacent | 3 | 2 → 2 | 2 → 2 | 1 → 2 |

Both matchers found the three-part split in § 457.340 and the four-part split in § 1502.16 with the cross-encoder. They missed the agency-documented three-part nonadjacent merge in § 1502.16 at retrieval. The consolidation replaced separate, succinct direct- and indirect-effects clauses with a general statement, leaving little distinct wording for either clause. The two-part § 200.340 nonadjacent merge was also absent from both proposal pools. The proposed NRC three-part adjacent merge lost to a competing group. In § 200.512, the phrase pass proposed an incomplete three-passage split for the auditor statement, and the optimizer selected it over the full five-passage group. The new pass remains opt-in via `SENTENCE_ALIGNMENT=phrases`. [CEQ final rule](https://www.govinfo.gov/content/pkg/FR-2020-07-16/html/2020-15179.htm)

## Reproduce

Use the [pinned checkpoints](../holdout/README.md#reproduce) and run from the project root.

```sh
.venv/bin/python -m benchmarks.evaluate_sentences --phrase-benchmark --output benchmarks/phrases/results.json
```

[Passage text and source hashes](cfr_text.json) · [Frozen labels and annotation notes](cfr_gold.json) · [Candidate and error results by section](results.json)
