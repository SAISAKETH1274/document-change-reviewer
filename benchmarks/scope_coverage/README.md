# Scope and coverage evaluation

The seven-section diagnostic set was used to investigate failures. The previous numbers are from its recorded run using the top-destination matcher and cross-encoder. The new run uses the same passage text, labels, and checkpoints. Both runs treat a partial merge as a different prediction and count a reviewed group separately from accepted groups. [Previous run](../top_destination_merges/results.json) · [Current results](results.json)

| Diagnostic result | Previous | Updated |
|---|---:|---:|
| Exact merge proposals | 2/15 | 9/15 |
| Exact merges accepted | 2/15 | 9/15 |
| False merges accepted | 2 | 2 |
| False splits accepted | 1 | 1 |
| Overall exact alignment F1 | 75.7% | 84.0% |

Six of the newly accepted consolidations are from the NRC spot-check provisions, including one that incorporates a verbatim match. The seventh is the Farm Credit Administration liquidity reserve merge that combines three nonadjacent passages. Six reference merges remain unmatched.

On the older 13-section regression set, the current default stack reached 84.4% overall F1 versus the archived 85.7%. Both runs accepted three exact structural matches. The older run had two false structural acceptances and the current stack had four, including an extra sentence-based split and an extra contextual merge. [Older regression benchmark](../fresh/README.md)

## Previously unscored revisions

The five evaluation pairs cover HHS, OMB, and CEQ provisions. Passage labels were assigned manually from the archived texts before the first run. The PDF experiment reflows those texts into single-column PDFs, posts each pair to the normal upload endpoint, and checks the returned excerpts against their cited pages. This covers extraction, alignment, review, and quotes on the same revisions. Publisher PDF layouts and contractor policy documents were outside this evaluation. [Archived texts and source hashes](cfr_text.json) · [Passage labels](cfr_gold.json)

| Input | Exact merges accepted | Exact splits accepted | False accepted splits or merges |
|---|---:|---:|---:|
| Prepared CFR passages | 2/2 | 1/2 | 0 |
| Reflowed PDFs through the upload endpoint | 2/2 | 1/2 | 0 |

- HHS § 438.362 combines the accreditation rule and its external-review qualifier. The separately listed deeming qualifier was removed.
- HHS § 457.1170 separates the continuation rule from its suspension and termination trigger. The timely-eligibility trigger was added.
- OMB § 200.202 redistributes the original program design requirement across the opening and four numbered items. The complete group was proposed but went to review in both runs. The additional engagement and consultation provisions were labeled separately.
- OMB § 200.331 consolidates its original lead-in and the final paragraph about exercising judgment. The intervening criteria remain individually aligned.
- CEQ § 1505.2 provides an added-paragraph control. The remaining paragraphs retain one-to-one correspondences.

The first PDF run exposed wrapped citations being mistaken for numbered headings. After fixing that parser bug, all 74 annotated passages mapped to extracted passages, and all 74 returned page excerpts matched their cited pages. The published results reflect the corrected PDF run on those same documents.

## Reproduce

Install `requirements-dev.txt` and `requirements-reranker.txt`. Use the same local checkpoints as the [previous benchmark](../top_destination_merges/README.md#reproduce) and run from the project root.

```sh
.venv/bin/python -m benchmarks.evaluate_scope_coverage --output benchmarks/scope_coverage/results.json
```
