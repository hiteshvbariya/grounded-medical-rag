# Medical PDF RAG

Offline, page-cited RAG system for answering questions about medical PDFs
(drug leaflets, patient information sheets). Refuses to answer when the
source documents don't contain sufficient evidence.

See [`Project Plan.md`](./Project%20Plan.md) for architecture, tech stack,
and rationale. See [`CLAUDE.md`](./CLAUDE.md) for operating constraints.

## Setup

```bash
python3 -m venv venv

# 1. Install torch/torchvision matched to this server's driver CUDA version
#    (check with `nvidia-smi` — top-right header). This server runs CUDA 12.8,
#    so we pull the cu128 wheel index; PyPI's default `pip install torch`
#    grabs a newer cu13x build the driver can't use.
./venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. Install everything else (sentence-transformers etc. will see torch is
#    already satisfied and won't touch it)
./venv/bin/pip install -r requirements.txt
```

Verify GPU is actually usable before moving on:
```bash
./venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```
Should print `True 8`. If it prints `False`, the driver/wheel CUDA versions are mismatched again.

Requires Ollama installed separately for local LLM serving.

## Structure

```
ingestion/    parse PDFs, chunk, index
retrieval/    dense + BM25 hybrid retrieval, fusion, reranking
generation/   prompt templates, grounded answer generation
app.py        Streamlit demo UI
eval/         manual test questions
```
