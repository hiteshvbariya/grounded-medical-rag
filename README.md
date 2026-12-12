# Grounded Medical RAG Assistant

**MSc Computer Science dissertation, University of Bath** (supervisor: Dr Harish Tayyar Madabushi)
*Designing and Evaluating a Grounded LLM Assistant for Complex PDF Documents: Supporting User Understanding with Faithful, Complete, and Trustworthy Answers*

An offline, page-cited RAG system for answering questions about complex medical PDFs (drug leaflets, patient information sheets). It refuses to answer when the source documents don't contain enough evidence. Everything runs locally, with zero external API calls, on an 8×A5000 GPU research cluster.

## Architecture

```
PDF ─▶ Docling layout-aware parsing (+ PyMuPDF page recovery)
    ─▶ parent/child chunking (parents 700–1,200 tokens, children 150–300 tokens)
    ─▶ index: Qdrant (dense) + BM25 (keyword)

Question ─▶ hybrid retrieval (dense + BM25), document-scoped
         ─▶ Reciprocal Rank Fusion
         ─▶ BGE-reranker-v2-m3 cross-encoder
         ─▶ qwen2.5:7b via Ollama: grounded answer with page citations, or abstain
         ─▶ deterministic post-generation checks:
              • two-signal citation attribution / removal
              • independent faithfulness judge (MiniCheck-FT5) with lexical-overlap fallback
```

## Results

On a 21-question, 6-category evaluation set:

| Metric | Score |
|---|---|
| Faithfulness | 0.996 |
| Citation Precision | 1.000 |
| Citation Recall | 0.850 |
| Recall@k | 0.800 |
| Abstention Recall | 1.000 (F1 0.889) |
| Answer Correctness | 0.629 |

## Key findings

- **Self-consistency bias.** The generator judging its own answers scored ~0.96 faithfulness, versus 0.70–0.80 under an independent judge, so evaluation uses a separate judge model.
- **Prompt-only fixes regress.** Moving a citation rule into the system prompt dropped Citation Recall from 0.365 to 0.265; it was replaced with deterministic code.
- **Retrieval ablation** (BM25 / dense / hybrid, with and without reranking): hybrid reached Recall@10 of 0.965 on raw chunks, and reranking lifted BM25 Recall@3 from 0.659 to 0.882.
- **Plain-language mode.** With dosage figures locked as placeholders, answers dropped by a mean of 1.15 (SMOG) and 1.26 (Flesch-Kincaid) reading grades across 16 questions, up to 3.3 grades.
- **No cross-document contamination.** Retrieval is scoped to the selected document.

## Tech stack

Python · PyTorch · Docling · PyMuPDF · Qdrant · BM25 · BGE-reranker-v2-m3 · Ollama (qwen2.5:7b) · MiniCheck-FT5 · Streamlit · CUDA

See `Project Plan.md` for the original design notes and `CLAUDE.md` for operating constraints.

## Setup

```bash
python3 -m venv venv

# 1. Install torch/torchvision matched to the server's driver CUDA version
# (check with `nvidia-smi`, top-right header). This server runs CUDA 12.8,
# so we pull the cu128 wheel index; PyPI's default `pip install torch`
# grabs a newer cu13x build the driver can't use.
./venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. Install everything else (sentence-transformers etc. will see torch is
# already satisfied and won't touch it)
./venv/bin/pip install -r requirements.txt
```

Verify the GPU is usable before moving on:

```bash
./venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

This should print `True 8`. If it prints `False`, the driver and wheel CUDA versions are mismatched.

Requires [Ollama](https://ollama.com) installed separately for local LLM serving (`ollama pull qwen2.5:7b`).

## Structure

```
ingestion/    parse PDFs, chunk, index
retrieval/    dense + BM25 hybrid retrieval, fusion, reranking
generation/   prompt templates, grounded answer generation
app.py        Streamlit demo UI
eval/         evaluation questions
```

## Author

**Hitesh Bariya**: [LinkedIn](https://www.linkedin.com/in/hitesh-v-bariya) · hiteshvbariya@gmail.com
