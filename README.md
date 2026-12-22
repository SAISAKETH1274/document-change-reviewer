# Document Change Reviewer

Compare two versions of a text-based policy PDF. The system aligns clauses across the entire document, identifies splits and merges, and highlights the changes with links to the source pages. A reviewer can confirm or dismiss each finding and export those decisions with the evidence.

## Run locally

From this directory, use Python 3.11 or newer.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn reviewer.main:app --host 127.0.0.1 --port 8765
```

Open [the reviewer](http://127.0.0.1:8765). The synthetic example includes a changed deadline, a moved access-review clause, a backup clause split into separate rules, and a merged vendor-transition clause. Upload two PDFs to compare your own versions. Review decisions are kept in the current comparison and included in the JSON export.

The [API docs](http://127.0.0.1:8765/docs) describe the upload and example endpoints. To run the included documents through the upload endpoint:

```sh
curl --fail-with-body \
  -F before=@examples/before.pdf \
  -F after=@examples/after.pdf \
  http://127.0.0.1:8765/api/compare
```

## How it compares documents

1. **Extract provisions.** pypdf extracts page text. Numbered headings, all-caps headings, and parenthesized provisions such as `(a)` and `(1)` form a hierarchy. The comparison retains parent context and the original page quotes.
2. **Retrieve candidates.** Lexical similarity, headings, and optional local embeddings rank individual passages. General structural search considers up to eight passages, and ordered search considers up to sixteen successive fragments. The matcher can align inherited conditions, list introductions, and parallel duties from different scopes. A supported structural proposal can compete with a verbatim match it contains.
3. **Solve the alignment globally.** One-to-one cases use maximum-weight bipartite matching. Cases with structural matches use a mixed-integer optimization with a constraint that each clause can participate in at most one selected match. The optimizer can leave passages unmatched. It has a time limit and a one-to-one fallback. [SciPy assignment](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html) · [SciPy mixed-integer optimization](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html)
4. **Review with evidence.** Weak or closely competing matches go to review with alternative source links, including competition between one-to-one matches and structural changes. Reordering uses relative clause order. The UI shows word-level edits for paired clauses and page-cited passages and parent provisions for structural changes. The match score is a heuristic.

The comparison runs locally without an API key. Uploads are limited to 8 MB and 40 pages each. The best input is a single-column PDF with selectable text and clear headings. Scanned PDFs need OCR before upload. The structural matcher handles one-to-many and many-to-one changes. Complex tables, many-to-many revisions, and major paraphrases can still need manual review.

The app uses sentence and phrase proposals by default. Set `SENTENCE_ALIGNMENT=1` for sentence proposals or `SENTENCE_ALIGNMENT=0` for clause-level lexical proposals. The uploaded and bundled examples use the same configuration.

## Optional local embeddings

Install the semantic dependencies and download the exact Model2Vec checkpoint used in the benchmark.

```sh
python -m pip install -r requirements-semantic.txt
hf download minishlab/potion-base-8M model.safetensors tokenizer.json config.json modules.json README.md \
  --revision bf8b056651a2c21b8d2565580b8569da283cab23 \
  --local-dir .models/potion-base-8M

SEMANTIC_MODEL_DIR=.models/potion-base-8M \
  python -m uvicorn reviewer.main:app --host 127.0.0.1 --port 8765
```

The app detects the same local checkpoints used by the benchmarks. Install `requirements-reranker.txt` and use the pinned ONNX files for [contextual span matching](benchmarks/semantic_merges/README.md#reproduce) and [cross-encoder scoring](benchmarks/holdout/README.md). You can override each location or set its variable to an empty string to disable that component.

| Component | Environment variable | Default location |
|---|---|---|
| One-to-one embeddings | `SEMANTIC_MODEL_DIR` | `.models/potion-base-8M` |
| Contextual span matching | `CONTEXTUAL_MODEL_PATH` | `.models/all-MiniLM-L6-v2/onnx/model_qint8_arm64.onnx` |
| Cross-encoder ranking | `RERANKER_MODEL_DIR` | `.models/ms-marco-MiniLM-L6-v2` |

The comparison falls back independently for each unavailable model and reports what ran in the UI and API.

### Optional local model summaries

If a local Ollama instance is already running on port 11434, set `OLLAMA_MODEL` to an installed **local** model name when starting the server. For example:

```sh
OLLAMA_MODEL=gemma3:4b python -m uvicorn reviewer.main:app --host 127.0.0.1 --port 8765
```

Select **Include local model summaries** before comparing uploaded PDFs. The app sends a bounded set of excerpts from modified clauses to the Ollama server on loopback and labels any resulting summary. Clause matches, highlights, and citations come from the comparison engine. The comparison still works when the model is unreachable. [Ollama Generate API](https://docs.ollama.com/api/generate)

## Evaluation

The [fresh real-revision benchmark](benchmarks/fresh/README.md) compares both matcher versions on 13 sections absent from the earlier corpus. With the cross-encoder, exact alignment F1 rose from 82.8% to 85.7%, and exact structural matches rose from zero to three out of ten. The [earlier regression benchmark](benchmarks/holdout/README.md) records the comparison on the 14 sections used for error analysis.

The [sentence-alignment benchmark](benchmarks/sentences/README.md) uses eight new sections from two FTC revisions. Both matchers proposed and accepted the same two of four labeled splits and merges and produced one false structural match each.

The [phrase-alignment benchmark](benchmarks/phrases/README.md) revisits the FTC misses and compares three matchers on eight fresh section pairs. Phrase alignment recovered the FTC endorsement example merge during diagnosis. On the fresh set, it recovered the same exact groups as sentence alignment and raised the false-positive count.

The [contextual merge benchmark](benchmarks/semantic_merges/README.md) tests a sentence-transformer retrieval pass for larger nonadjacent merges on five fresh section pairs. It found the same exact merges and false positives as the previous phrase-assisted matcher.

The [two-sided span benchmark](benchmarks/two_sided_merges/README.md) scores short spans in both document versions on seven fresh section pairs. It moved one incomplete merge to review and recovered zero of the four labeled merges.

The [shared-span benchmark](benchmarks/shared_span_merges/README.md) allows two old clauses to support one new span through separate evidence. On five fresh section pairs it produced the same exact merges and false positives as two-sided matching.

The [top-destination benchmark](benchmarks/top_destination_merges/README.md) gives the global matcher up to three possible destinations per old clause. On seven fresh section pairs it produced the same exact merges and false positives as the shared-span matcher.

The [scope and coverage benchmark](benchmarks/scope_coverage/README.md) replays those seven sections after the fixes and adds five previously unscored sections. It scores the new sections from both the archived text and uploaded PDFs rendered from that text.

The [structural precision benchmark](benchmarks/precision/README.md) traces the extra false matches on the older regression set, checks every previously accepted diagnostic merge, and evaluates another five previously unscored section pairs.

The [ordered and hierarchical group benchmark](benchmarks/ordered_groups/README.md) checks the seven-paragraph consolidation through PDF upload, replays all previously diagnosed structural groups, and tests three new splits from real revisions.

The [broad replacement benchmark](benchmarks/generalized_groups/README.md) documents the five previous candidate-generation misses and tests a shared-destination search. It recovered one original merge and one development merge. Both versions missed the two confirmation merges, and the updated version produced zero newly accepted false links across the evaluated excerpts.

The [candidate-fix replay](benchmarks/candidate_fixes.json) reruns those confirmations and nine earlier suites. The two confirmation groups are now proposed in full. One is accepted and the other is presented for review. The replay also verifies complete list splits, checks every accepted false link by identity, and preserves the benchmark for the shared-destination experiment above. PDF upload regression tests cover inline numbering and inherited scope changes separately.

The [larger consolidation evaluation](benchmarks/consolidation_holdout/README.md) diagnoses the four remaining original misses and tests document-specific evidence, including distinct stages of cost recovery and short phrases retained when a section absorbs its neighbors.

### Synthetic regression suite

```sh
python -m pip install -r requirements-dev.txt
python -m unittest discover -s tests -v
python -m examples.benchmark
python -m examples.benchmark --model-dir .models/potion-base-8M --json
python -m examples.stress --model-dir .models/potion-base-8M
```

The benchmark generates 13 labeled synthetic PDF pairs. Exact change matches require the correct classification and clause IDs on both sides. Ambiguous cases are scored by which passages go to review. The citation check verifies excerpt text against the indicated PDF page.

| Matcher | Precision | Recall | F1 |
|---|---:|---:|---:|
| Positional text diff | 21.4% | 25.0% | 23.1% |
| Original greedy matcher | 60.0% | 75.0% | 66.7% |
| Global one-to-one | 66.7% | 83.3% | 74.1% |
| Global with split/merge | 92.0% | 95.8% | 93.9% |
| Global with split/merge and local embeddings | 92.0% | 95.8% | 93.9% |

The full configuration verified 39 of 39 source excerpts. It missed a heavily paraphrased notification requirement, reporting the original as removed and the rewrite as added. Embeddings did not improve the score on this synthetic set. The stress script separately measures matching time and edit recovery at up to 240 clauses per document. Neither experiment estimates real-world accuracy without an independent document corpus.

To regenerate the bundled example PDFs, run `python -m examples.make_pdfs`.
