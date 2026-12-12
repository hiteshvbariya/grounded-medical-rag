# Running the App

Assumes the setup in [`README.md`](./README.md) is done: virtual environment created, `requirements.txt` installed, and Ollama installed.

## 1. Pick a GPU

The faithfulness judge (MiniCheck) and the reranker (BGE) each load onto a GPU, `cuda:0` by default. On a shared multi-GPU machine, check which GPUs are idle first:

```bash
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
```

Then point the models at an idle GPU with environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `JUDGE_DEVICE` | `cuda:0` | GPU for the MiniCheck faithfulness judge |
| `RERANKER_DEVICE` | `cuda:0` | GPU for the BGE cross-encoder reranker |
| `JUDGE_CACHE_DIR` | Hugging Face default | Where MiniCheck weights are cached (useful if your home directory has a quota) |
| `JUDGE_NLTK_DATA` | NLTK default | Custom NLTK data directory |

The generation and embedding models (`qwen2.5:7b`, `qwen3-embedding:8b`) run through Ollama, which picks its own GPU.

## 2. Start Ollama

```bash
ollama serve            # in its own terminal or tmux session
ollama pull qwen2.5:7b
ollama pull qwen3-embedding:8b
```

## 3. Start the Streamlit app

```bash
JUDGE_DEVICE=cuda:0 RERANKER_DEVICE=cuda:0 ./venv/bin/streamlit run app.py --server.port 8501
```

Open `http://localhost:8501`. On a remote server, forward the port: VS Code Remote-SSH does this from its *Ports* tab, or run `ssh -L 8501:localhost:8501 <server>`.

Use the **Upload a PDF** control in the sidebar to index a leaflet. The uploaded document becomes the active one, and retrieval is scoped to it, so documents never mix.

For long sessions on a remote machine, run the app inside `tmux` so it survives disconnects.

## Running the evaluation

The evaluation runs all 21 test questions in `eval/test_questions.jsonl` and writes a timestamped JSON log, a scoring CSV and a Markdown summary to `eval/results/`:

```bash
./venv/bin/python eval/run_evaluation.py
```

Other scripts:

```bash
./venv/bin/python eval/retrieval_ablation.py   # BM25 / dense / hybrid x reranking Recall@k
./venv/bin/python eval/readability.py          # SMOG / Flesch-Kincaid for plain-language mode
```

If the evaluation and the live app run at the same time, give them different GPUs. Each process loads its own copy of the judge and reranker, so sharing one GPU can fill it:

```bash
JUDGE_DEVICE=cuda:1 RERANKER_DEVICE=cuda:1 ./venv/bin/python eval/run_evaluation.py
```
