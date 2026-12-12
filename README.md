# Grounded Medical RAG Assistant

**Designing and Evaluating a Grounded LLM Assistant for Complex PDF Documents: Supporting User Understanding with Faithful, Complete, and Trustworthy Answers**

MSc Computer Science R&D dissertation (CM52066) · University of Bath · 2026 · Supervisor: Dr Harish Tayyar Madabushi · Industry collaboration: Luto.co.uk · Ethics@Bath project ID 17840

A fully local retrieval-augmented chatbot that answers questions about a complex medical PDF (an official patient information leaflet) **only from the document's own text**. It cites the printed page for every claim and refuses when the document doesn't contain the answer. It runs entirely offline, with zero external API calls, on a shared 8× NVIDIA RTX A5000 GPU research server.

> **Core idea: deterministic over prompted.** A prompt is a request, not an enforcement mechanism. Every safety- or accuracy-critical behaviour (citations, faithfulness, dosage figures, the medical-advice boundary) is enforced by deterministic code *after* generation, not left to the system prompt. This was measured three separate times, on three unrelated features, and each prompt-only fix failed in its own way.

---

## Headline results

Evaluated on 21 questions against the official **Eliquis (apixaban)** patient information leaflet (run of 2026-08-31).

| Metric | Value | Methodology |
|---|---|---|
| Faithfulness | **0.996** | FActScore/RAGAS decompose-then-verify, judged by MiniCheck-FT5 |
| Citation Precision | **1.000** | ALCE (Gao et al., 2023) |
| Citation Recall | 0.850 | ALCE |
| Recall@k (retrieval) | 0.800 | Standard IR |
| Abstention Recall | **1.000** | AbstentionBench (Kirichenko et al., 2025) |
| Abstention Precision | 0.800 | AbstentionBench |
| Abstention F1 | 0.889 | AbstentionBench |
| Answer Correctness | 0.629 | Deterministic ground-truth point matching |
| Mean response time | 11.98 s | |

Abstention confusion matrix: TP = 4, FP = 1, FN = 0, TN = 16. The system **never answered a question it should have refused**, which is the safety-critical direction. It cost one wrongly refused answerable question.

## Screenshots

| Grounded answer with page citations and a grounding check | Cited source excerpts, so every claim can be checked |
|---|---|
| ![Answer to "Who should not take Eliquis?" with page citations and a green grounding check](docs/images/answer-with-grounding-check.png) | ![Expanded source excerpt from page 140 of the leaflet](docs/images/source-excerpts.png) |
| **Plain-language mode, with dosage figures and citations kept exact** | **Refusal when the leaflet has no answer** |
| ![Plain-language rewrite of the same answer](docs/images/plain-language-mode.png) | ![The question about treatment cost is refused](docs/images/refusal.png) |

---

## Key findings

1. **Self-consistency bias.** When the generator judged its own answers, faithfulness came out at ~0.96. When an independently trained judge checked the same claims, it was 0.70–0.80. A model shares the blind spots that produced a claim, so it can't grade its own claim independently. That is why faithfulness is judged by **MiniCheck-FT5**, a small purpose-built entailment classifier, rather than by the generator or a model from the same family.
2. **Prompt-only fixes regress.** Three separate attempts failed:

   | Feature | Prompt-based attempt | What happened | Deterministic fix |
   |---|---|---|---|
   | Medical-advice boundary message | Moved from a dedicated step into the system prompt | Citation Recall fell 0.365 → 0.265 | Appended in code after generation |
   | Dosage figures in plain-language mode | Told the model to keep dosages exact while rewording | Dosage values cross-contaminated between nearby lines | Dosage lines swapped for opaque placeholders, then restored from the source |
   | Table formatting | Added a 7th system-prompt rule | Two unrelated questions started refusing wrongly, reproducibly | Rule reverted; tables fixed by a post-generation repair step |

3. **The judge fails on tables, so two signals are needed.** MiniCheck scored verbatim table rows as low as 0.06–0.14, indistinguishable from hallucinations. Lexical overlap separates them: genuine table rows overlap the retrieved context at ~0.90, fabrications at ~0.33. So a claim is removed only when **both** signals agree it is unsupported.
4. **Table truncation is an open problem.** When asked for the full 8-bracket paediatric weight-based dosing table, the retrieved context held all 8 rows, but the generator usually wrote only ~5. Retrieval wasn't at fault: the rows were dropped during generation. See [Future work](#limitations-and-future-work).

---

## Architecture

```mermaid
flowchart TD
    subgraph Indexing
        A[PDF upload] --> B[Docling layout-aware parsing<br/>headings · text · lists · tables]
        B --> C[PyMuPDF printed-page-number recovery]
        C --> D[Section grouping + parent/child chunking<br/>parents 700–1,200 tok · children 150–300 tok<br/>tables never split]
        D --> E[Embed child chunks with qwen3-embedding:8b → Qdrant<br/>tagged with document_id]
        D --> F[Document gist from opening sections]
    end
    subgraph Answering
        Q[Question] --> R1[Dense search]
        Q --> R2[BM25 search]
        R1 --> RRF[Reciprocal Rank Fusion, k=60<br/>both filtered by document_id before ranking]
        R2 --> RRF
        RRF --> RR[BGE-reranker-v2-m3 cross-encoder → top 10]
        RR --> DD[Parent lookup + near-duplicate removal]
        DD --> G[qwen2.5:7b via Ollama<br/>constrained 6-rule system prompt]
        G --> P1[Two-signal citation attribution / removal]
        P1 --> P2[Faithfulness check: MiniCheck-FT5<br/>+ lexical-overlap fallback]
        P2 --> P3[Markdown table repair + boundary statement]
        P3 --> UI[Streamlit UI: answer, grounding indicator,<br/>cited excerpts, plain-language option]
    end
```

### Ingestion and retrieval
- **Layout-aware parsing (Docling).** Content is classified into headings, body text, list items and tables. Tables keep their row/column structure and are exported to markdown.
- **Printed page recovery (PyMuPDF).** Docling's internal page index drops running headers/footers, so it doesn't match the page number printed on the leaflet. A heuristic recovers the printed number, so every citation points to a page a reader can actually check.
- **Parent/child chunking.** Small child chunks (150–300 tokens) are what get searched. Larger parent chunks (700–1,200 tokens, tied to a page and section title) are what the model sees and what gets cited. Tables always get their own chunk and are never split or merged.
- **Hybrid retrieval.** Dense embeddings handle paraphrased questions and BM25 handles exact drug names and dosage units. Results are fused with RRF (k = 60, top 40), reranked by `BAAI/bge-reranker-v2-m3` to the top 10, then deduplicated. Deduplication works by parent ID and also by fuzzy similarity, because the leaflet repeats near-identical sections on different pages.

### Post-generation safeguards
- **Two-signal citation attribution.** Each uncited but citable sentence is scored against every retrieved chunk by MiniCheck. A score ≥ 0.5 attaches that chunk's page. Below that, a lexical-overlap check runs: ≥ 0.6 keeps the claim uncited, and anything lower removes it. The backstop can only cite pages it actually retrieved, which is why Citation Precision is 1.000 by construction. Markdown table rows are excluded so citations don't break column structure.
- **Faithfulness checking.** qwen2.5:7b splits each answer into atomic claims (at temperature 0, for reproducibility), and MiniCheck-FT5 scores each claim against the retrieved context, with the same lexical-overlap fallback. This runs live and is shown to the user as a **grounding indicator**. The evaluation harness reuses the live result, so the online and offline numbers can't drift apart.
- **Document-scoped retrieval.** Every chunk carries a `document_id`, and both searches filter on it *before* ranking. A second leaflet (e.g. paracetamol) can't leak into answers about the first. This is a patient-safety issue: two medicines can have conflicting dosing information.
- **Fixed boundary statement.** It is appended in code to every non-refusal answer: *"This information is from the document only and is not a substitute for medical advice…"*

### Plain-language mode
This is an optional, on-demand rewrite of an answer that has **already been cited and faithfulness-checked**. Dosage-bearing lines are replaced with opaque placeholders before the simplifier sees the text, then restored from the original answer, never from model output. Across 16 questions, the mean reading-grade reduction was **1.15 (SMOG)** and **1.26 (Flesch-Kincaid)**, ranging up to 3.3 grades.

---

## Evaluation methodology

The 21-question test set was built around six difficulty categories. These were fixed in the project's literature survey *before* implementation began.

| Category | Tests | Failure mode targeted |
|---|---|---|
| Direct lookup | Find a single explicit fact | Baseline retrieval |
| Terminology | Explain a term from the document only | Outside knowledge leaking in |
| Multi-section | Combine content across sections | Retrieval breadth |
| Table-based | Answer from tabular content | Structured-content handling |
| Ambiguous | Respond under genuine uncertainty | Calibration |
| Unsupported | Decline what the document doesn't cover | The refusal decision |

Each question has a difficulty type, an answerability label, an expected source page and expected answer points. Four measurement traditions are combined, because no single existing framework covered retrieval, citation, faithfulness and refusal together. These metrics diverged from each other in practice: citation precision was perfect while answer correctness was not. That divergence shows each metric captures a distinct failure mode.

### Retrieval ablation
Recall@k on raw child chunks, **before** parent/child deduplication:

| Strategy | Reranked | @3 | @5 | @10 |
|---|---|---|---|---|
| BM25 | No | 0.659 | 0.835 | 0.906 |
| BM25 | Yes | 0.882 | 0.882 | 0.918 |
| Dense | No | 0.776 | 0.835 | 0.906 |
| Dense | Yes | 0.824 | 0.882 | 0.894 |
| Hybrid | No | 0.718 | 0.894 | **0.965** |
| Hybrid | Yes | 0.765 | 0.882 | 0.894 |

Hybrid without reranking scores highest on raw chunks. Reranking stays in production because its benefit comes back once deduplication is applied in the full pipeline.

### Comparison with similar systems

| | This project | MediChat (Heiler et al., 2026) | RagPharma (Navarro et al., 2025) |
|---|---|---|---|
| Domain | Patient information leaflets | Patient information leaflets | Medicine leaflets |
| Independent faithfulness check | Yes (separate judge model) | Not described | Not the focus |
| Citation mechanism | Deterministic two-signal | Not a distinct mechanism | Not the focus |
| Plain-language mode | Yes, dosage-protected | Yes | Not described |
| Headline figure | Faithfulness 0.996, Citation Precision 1.000 | 80% accuracy | 81% accuracy |
| Response time | 11.98 s | 1.1–1.3 s | Not reported |

MediChat is roughly 10× faster. This pipeline trades speed for its extra stages: reranking and an independent judge call.

---

## Limitations and future work

**Limitations**
- Retrieval isn't history-aware. Earlier turns reach the generator but not the retriever, so follow-ups like "what about children?" may miss content.
- There is authorship bias in the evaluation: the same person built the system and wrote the test questions.
- Systematic evaluation covers a single leaflet. Multi-document scoping was tested only informally.
- Some numbers are small: with only 4 true-positive refusals, one question shifts the abstention metrics visibly.
- No user study was run, so whether visible citations actually change user trust (RQ3) is untested.

**Future work**
1. Fix table truncation by detecting enumerable structures in the retrieved context and reproducing them verbatim or row by row.
2. Add history-aware query rewriting before retrieval.
3. Run a small user study on trust and comprehension.
4. Have independently authored test questions (a dual-dataset evaluation).

---

## Research questions

1. How can complex medical PDFs be processed and represented so relevant passages are retrievable?
2. To what extent can a RAG chatbot produce answers faithful to retrieved evidence?
3. How can visible citations, uncertainty statements and safe refusal improve trust?
4. What evaluation method suits retrieval relevance, faithfulness, citation accuracy, completeness and usability?

---

## Tech stack

| Layer | Tool |
|---|---|
| PDF parsing | Docling (layout-aware), PyMuPDF (page recovery) |
| Embeddings | `qwen3-embedding:8b` via Ollama (4096-dim) |
| Vector store | Qdrant (local, payload filtering by `document_id`) |
| Keyword search | BM25 |
| Fusion | Reciprocal Rank Fusion (custom) |
| Reranker | `BAAI/bge-reranker-v2-m3` (FlagEmbedding, fp16) |
| Generator | `qwen2.5:7b` via Ollama |
| Faithfulness judge | MiniCheck-FT5 (`flan-t5-large`) |
| UI | Streamlit |
| Infrastructure | Python, PyTorch, CUDA 12.8, 8× RTX A5000, tmux |

## Repository structure

```
app.py                           Streamlit UI (upload, chat, grounding indicator, cited excerpts, plain-language mode)
ingestion/
  parse_pdf.py                   Docling parsing + PyMuPDF printed-page recovery
  chunker.py                     section grouping, parent/child chunking (tables never split)
  indexer.py                     qwen3-embedding:8b embeddings -> Qdrant, parent lookup
retrieval/
  dense_retriever.py             dense search, filtered by document_id
  bm25_retriever.py              BM25 search, filtered by document_id
  fusion.py                      Reciprocal Rank Fusion
  hybrid_pipeline.py             dense + BM25 -> RRF
  reranker.py                    BGE-reranker-v2-m3 cross-encoder
generation/
  prompt_templates.py            system prompt, refusal message, dosage placeholder locking
  generate_answer.py             context assembly, generation, citation attribution, faithfulness, table repair
  judge.py                       MiniCheck-FT5 faithfulness judge
eval/
  test_questions.jsonl           21 labelled questions across 6 difficulty categories
  run_evaluation.py, metrics.py  evaluation harness (Recall@k, citation, faithfulness, abstention, correctness)
  retrieval_ablation.py          BM25 / dense / hybrid x reranking ablation
  readability.py                 SMOG / Flesch-Kincaid for plain-language mode
  results/                       scoring sheets and summaries (final run: 20260831_124142), ablation and readability results
tests/                           unit tests (no GPU, models or Qdrant needed)
RUNNING.md                       running the app and evaluation, GPU selection via environment variables
```

Source PDFs, processed chunks and the Qdrant store are gitignored. Put leaflet PDFs in `data/raw_pdfs/` and index them, or upload them through the app.

## Setup

```bash
python3 -m venv venv

# 1. Install torch/torchvision matched to the driver's CUDA version (check `nvidia-smi`).
#    The research server runs CUDA 12.8, so use the cu128 wheel index.
./venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. Install everything else
./venv/bin/pip install -r requirements.txt

# 3. Check the GPU is visible
./venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"

# 4. Local models via Ollama
ollama pull qwen2.5:7b
ollama pull qwen3-embedding:8b

# 5. Run the app (models default to cuda:0; see RUNNING.md)
./venv/bin/streamlit run app.py --server.port 8501

# 6. Reproduce the evaluation (writes to eval/results/)
./venv/bin/python eval/run_evaluation.py
```

Requires [Ollama](https://ollama.com) installed separately. See [`RUNNING.md`](./RUNNING.md) for choosing GPUs (`JUDGE_DEVICE`, `RERANKER_DEVICE`) and running on a shared server.

## Reproducing the evaluation

The 21 test questions in `eval/test_questions.jsonl` are written against the official **Eliquis (apixaban) product information** PDF published by the European Medicines Agency ([EMA product page](https://www.ema.europa.eu/en/medicines/human/EPAR/eliquis)). Expected source pages refer to the page numbers printed in that PDF.

```bash
# 1. Download the Eliquis EPAR product information PDF from the EMA page into data/raw_pdfs/
#    (saved here as eliquis-epar-product-information_Leaflet.pdf)

# 2. Parse, chunk and index it
./venv/bin/python ingestion/parse_pdf.py data/raw_pdfs/eliquis-epar-product-information_Leaflet.pdf
./venv/bin/python ingestion/chunker.py  data/processed/eliquis-epar-product-information_Leaflet.json
./venv/bin/python ingestion/indexer.py  data/processed/eliquis-epar-product-information_Leaflet_chunks.json

# 3. Run the evaluation
./venv/bin/python eval/run_evaluation.py
```

Notes:
- The evaluation harness does not scope retrieval to one document, so index **only** the Eliquis leaflet before running it. Delete `qdrant_storage/` and `data/processed/` to start clean.
- EMA updates product information over time. If the PDF has been revised since August 2026, page numbers and wording may differ slightly from the reported run.

## Running the tests

The unit tests cover fusion, chunking, citation and refusal handling, table repair, dosage locking, the citation backstop, context deduplication and the evaluation metrics. Models and Qdrant are replaced with stand-ins, so the tests run in under a second without a GPU:

```bash
./venv/bin/pip install pytest
./venv/bin/python -m pytest
```

## Data and ethics

Only publicly available official patient information leaflets are used: Eliquis (apixaban) for evaluation and paracetamol for document-scoping tests. No patient records or personal health data are used, and no conversation data persists beyond a browser session. This is a research prototype for information support. **It is not a diagnostic tool or a substitute for medical advice**, and it has not been tested with patients.

## License

The code is released under the [MIT License](./LICENSE): you are free to use, modify and share it with attribution. The project is a research prototype, not a medical device, and must not be used as a substitute for professional medical advice.

## Author

**Hitesh Bariya**: MSc Computer Science, University of Bath · [LinkedIn](https://www.linkedin.com/in/hitesh-v-bariya) · hiteshvbariya@gmail.com
