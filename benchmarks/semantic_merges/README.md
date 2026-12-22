# Contextual retrieval for larger nonadjacent merges

The semantic pass uses the local all-MiniLM-L6-v2 sentence encoder to compare older passages with spans of a revised passage. A bounded assignment gives each component its own span. Candidates must contain at least three components, skip at least one existing source passage, and explain at least half of the target spans. A second variant also requires each assigned component to beat its strongest competing source for that span. The previous phrase-assisted matcher, one-to-one embeddings, optimizer, review rules and optional reranker are shared. [Sentence encoder model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

## Fresh revisions

Five previously unscored section pairs contain 100 older and 80 newer passages. The test includes the FCC's consolidation of draft and final environmental impact statement requirements, the USDA's consolidation of documentation rules for poultry-grower rankings, and three controls with rewritten or reordered sections. A single source-based annotation pass was frozen before inference. The FCC pair groups the old EIS sections that the rule replaced and the new EIS section that superseded them. The benchmark includes five labeled merges. Three have more than two parts, and one of those three is nonadjacent. [FCC final rule](https://www.govinfo.gov/content/pkg/FR-2026-11-17/html/2026-23385.htm) · [USDA proposal](https://www.govinfo.gov/content/pkg/FR-2024-06-10/html/2024-12415.htm) · [USDA final rule](https://www.govinfo.gov/content/pkg/FR-2025-01-16/html/2025-00508.htm)

| Pair scoring | Merge retrieval | Complete gold merges proposed | Exact merges accepted | False merges |
|---|---|---:|---:|---:|
| Lexical + embeddings | Previous | 1/5 | 1/5 | 3 |
| Lexical + embeddings | Contextual | 1/5 | 1/5 | 3 |
| Lexical + embeddings | Contextual with span margin | 1/5 | 1/5 | 3 |
| Lexical + embeddings + cross-encoder | Previous | 1/5 | 1/5 | 2 |
| Lexical + embeddings + cross-encoder | Contextual | 1/5 | 1/5 | 2 |
| Lexical + embeddings + cross-encoder | Contextual with span margin | 1/5 | 1/5 | 2 |

An exact proposal or acceptance must contain every labeled old passage and the labeled new passage. Acceptances exclude the review queue. False merges are accepted groups that differ from the labels. Neither contextual variant added a merge candidate to the previous pool of 110 links. Both proposed and accepted zero of the three larger merges, including the nonadjacent case. The sole exact match combined the FCC's old comments and reply-comments passages.

### Why the FCC merge was missed

The previous matcher returned old §§ 1.1317(a) and (b) as a two-part merge into new § 1.1312(c)(1)(v). The source-based label also includes the analysis requirement from old § 1.1315(a)(2). That requirement reached the contextual similarity floor of 0.62, but its margin over a different target passage was 0.028, below the 0.035 threshold. The other two members also fell below at least one gate. The attachments requirement in old § 1.1317(b) reached only 0.473 against its best span. The embedding represented the entire old passage, including its instructions for publication and distribution, which were dropped in the revision. The complete group therefore never reached assignment. [FCC final rule](https://www.govinfo.gov/content/pkg/FR-2026-11-17/html/2026-23385.htm)

On an earlier development case, the source-span margin blocked a false three-way merge in § 200.340 that the contextual pass without the margin proposed. A deterministic regression test also checks that a nonadjacent three-part match can pass when every component has distinct span support. The fresh set did not establish an accuracy gain, so the pass is available through the benchmark and Python comparison API.

## Reproduce

Use the [pinned baseline checkpoints](../holdout/README.md#reproduce) and the local ARM64 contextual model used in this run. The benchmark records model and tokenizer SHA-256 hashes. Run from the project root.

```sh
hf download sentence-transformers/all-MiniLM-L6-v2 tokenizer.json onnx/model_qint8_arm64.onnx \
  --revision d83dd37 --local-dir .models/all-MiniLM-L6-v2
.venv/bin/python -m benchmarks.evaluate_semantic_merges --output benchmarks/semantic_merges/results.json
```

[Archived passages and provenance](cfr_text.json) · [Frozen labels](cfr_gold.json) · [Per-case results](results.json)
