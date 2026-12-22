# Real-revision benchmark

This benchmark compares the 2024 and 2025 GovInfo annual editions of **2 CFR Part 200**, spanning the 2024 revision to federal financial assistance guidance. It contains 14 section pairs, 83 original passages, and 90 revised passages. [2024 edition](https://www.govinfo.gov/content/pkg/CFR-2024-title2-vol1/xhtml/CFR-2024-title2-vol1-part200.html) · [2025 edition](https://www.govinfo.gov/content/pkg/CFR-2025-title2-vol1/xhtml/CFR-2025-title2-vol1-part200.html) · [Revision notice](https://www.govinfo.gov/content/pkg/FR-2024-04-22/html/2024-07496.htm)

## Structural search comparison

| Matcher | Alignment F1 | Exact splits | Exact merges | Median time per section |
|---|---:|---:|---:|---:|
| Lexical | 53.3% → 64.1% | 1/4 → 3/4 | 0/4 → 3/4 | 2.99 → 3.56 ms |
| Lexical + Model2Vec | 67.1% → 77.2% | 1/4 → 3/4 | 0/4 → 3/4 | 3.11 → 4.00 ms |
| Hybrid + MiniLM cross-encoder | 76.1% → 86.1% | 1/4 → 3/4 | 0/4 → 4/4 | 121.38 → 124.76 ms |

The revised search proposed all eight gold structural matches. The cross-encoder pipeline accepted seven of them, produced one false-positive split and zero false-positive merges, and reduced review volume from 34 to 27 passages. One-to-one matches stayed at 53 of 66. Model checkpoints, source text, and annotations were identical across runs.

- **Recovered a nonadjacent split.** The cross-encoder pipeline matched old passage 4 of § 200.216 to new passages 4, 5, 6, and 10. [2024 § 200.216](https://www.govinfo.gov/content/pkg/CFR-2024-title2-vol1/xhtml/CFR-2024-title2-vol1-part200.html#seqnum200.216) · [2025 § 200.216](https://www.govinfo.gov/content/pkg/CFR-2025-title2-vol1/xhtml/CFR-2025-title2-vol1-part200.html#seqnum200.216)
- **Recovered a nonadjacent merge.** It matched old passages 1 and 4 of § 200.102 to new passage 1. [2024 § 200.102](https://www.govinfo.gov/content/pkg/CFR-2024-title2-vol1/xhtml/CFR-2024-title2-vol1-part200.html#seqnum200.102) · [2025 § 200.102](https://www.govinfo.gov/content/pkg/CFR-2025-title2-vol1/xhtml/CFR-2025-title2-vol1-part200.html#seqnum200.102)
- **Still deferred the six-part split.** The complete gold group for § 200.501 was in the candidate pool. The cross-encoder preferred a partial grouping and left it for review. [2024 § 200.501](https://www.govinfo.gov/content/pkg/CFR-2024-title2-vol1/xhtml/CFR-2024-title2-vol1-part200.html#seqnum200.501) · [2025 § 200.501](https://www.govinfo.gov/content/pkg/CFR-2025-title2-vol1/xhtml/CFR-2025-title2-vol1-part200.html#seqnum200.501)

The previous engine proposed adjacent pairs only. The revised engine searches a bounded shortlist for groups of up to eight passages, tests contiguous runs for complete numbered lists, and prefers groups whose members add distinct evidence. When comparing a structural match with a competing group, it accounts for the other selected matches the alternative would displace.

## Protocol

- The input is the official GovInfo XML. Paragraphs retain their section anchor, source XML ordinal, and visible marker. The importer recovers printed paragraph boundaries when two labels are joined without a space. The experiment isolates alignment from PDF parsing and page citation quality.
- Labels cover every passage once. They record dominant correspondence within a section, splits and merges, additions, and removals. Secondary overlaps between passages are outside the scoring protocol.
- An exact hit requires the correct passage IDs on both sides. Additions and removals have an empty side. An abstention counts as a missed automatic match when a gold outcome exists. Review burden counts individual passages on either side. Candidate coverage and final alignment accuracy are reported separately.
- Within each run, the methods share the exact anchors, structural proposals, optimizer, and acceptance thresholds. Model2Vec adds a retrieval signal to lexical scores. MiniLM scores both orders of each retrieved candidate, averages the logits, and adjusts the hybrid score before optimization. The reranker uses CPU inference with a 384-token pair limit. [Embedding model](https://huggingface.co/minishlab/potion-base-8M) · [Cross-encoder model](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)
- The labels were fixed before the original comparison. The expanded matcher was developed after inspecting failures on these same sections, so this rerun is a regression comparison. The sample is from one domain and has one annotation pass. Pretraining exposure to related text is unknown.

## Reproduce

Run from the project root in a Python virtual environment. Model files stay in the ignored model directory, and inference runs locally after download.

```sh
python -m pip install -r requirements-reranker.txt
hf download minishlab/potion-base-8M model.safetensors tokenizer.json config.json modules.json README.md \
  --revision bf8b056651a2c21b8d2565580b8569da283cab23 \
  --local-dir .models/potion-base-8M
hf download cross-encoder/ms-marco-MiniLM-L6-v2 onnx/model.onnx tokenizer.json config.json README.md \
  --revision 233902d25c440f23af6f7d6e94d2946bac0bee0a \
  --local-dir .models/ms-marco-MiniLM-L6-v2
python -m benchmarks.evaluate_cfr \
  --compare-to benchmarks/holdout/results-adjacent.json \
  --output benchmarks/holdout/results.json
```

[Corpus](cfr_text.json) · [Gold annotations](cfr_gold.json) · [Previous adjacent-pair results](results-adjacent.json) · [Expanded search results and comparison](results.json)

To regenerate the corpus, download the two XML files recorded in `cfr_text.json` and run `python -m benchmarks.build_cfr_fixture before.xml after.xml`. The saved results record source and checkpoint hashes plus package versions. Timings exclude model startup and XML extraction.
