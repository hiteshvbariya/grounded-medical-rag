# Running the App Manually

Assumes setup from [`README.md`](./README.md) is already done (venv created,
`requirements.txt` installed, Ollama installed).

## 1. Check GPU availability first

This is a shared 8-GPU server. Always check before starting anything:

```bash
nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv
```

Look for a GPU with low `memory.used` and low `utilization.gpu` — that's an
idle one. The app currently pins two small models to specific GPUs:

- `generation/judge.py` — `JUDGE_DEVICE` (defaults to `cuda:7`, override
  with the `JUDGE_DEVICE` env var)
- `retrieval/reranker.py` — `RERANKER_DEVICE` (hardcoded to `cuda:7`)

If GPU 7 is no longer idle when you check, edit those two files to point at
whichever GPU actually is idle before starting the app — this has happened
several times already (other users' jobs come and go).

The generation and embedding models (`qwen2.5:7b`, `qwen3-embedding:8b`) run
through Ollama, which picks its own GPU — not controlled by the above.

## 2. Make sure Ollama is running

```bash
ps aux | grep "ollama serve" | grep -v grep
```

If nothing shows up, start it (in its own tmux session so it survives
disconnects):

```bash
tmux new -s ollama-server
ollama serve
# Ctrl+B then D to detach
```

Confirm both models are pulled:

```bash
ollama list
```

Should show `qwen2.5:7b` and `qwen3-embedding:8b`. If either is missing:

```bash
ollama pull qwen2.5:7b
ollama pull qwen3-embedding:8b
```

## 3. Start the Streamlit app

Use tmux so it keeps running after you disconnect:

```bash
tmux new -s streamlit-app
cd /homes/hvb40/RAG
./venv/bin/streamlit run app.py --server.port 8501
# Ctrl+B then D to detach
```

If a session named `streamlit-app` already exists (e.g. from a previous
run), reattach and restart it instead of creating a duplicate:

```bash
tmux attach -t streamlit-app
# Ctrl+C to stop the old process, then:
./venv/bin/streamlit run app.py --server.port 8501
# Ctrl+B then D to detach again
```

## 4. Open the app

- **From VS Code Remote-SSH**: open the *Ports* tab, find port `8501`, click
  the globe icon next to it (or the `localhost:8501` link) — this tunnels
  through your existing SSH connection, no extra setup needed.
- **From a browser on the university network/VPN**: `http://138.38.108.97:8501`
  directly (only reachable if you're on the campus network or VPN).

A demo document (the Eliquis leaflet) is already indexed. To add another
document, use the "Upload a PDF" control in the sidebar — this replaces
which document is active, it doesn't mix the two.

## 5. Stop the app

Reattach to the tmux session and press `Ctrl+C`:

```bash
tmux attach -t streamlit-app
# Ctrl+C
```

## Running the evaluation harness

Separate from the live app — runs all 21 test questions and writes results
to `eval/results/`:

```bash
cd /homes/hvb40/RAG
source venv/bin/activate
python3 eval/run_evaluation.py
```

Takes a few minutes. Prints a summary table at the end and saves a full
JSON log, a scoring CSV (for the manual Task Completion/Quantity/Relevance
columns), and a markdown summary — all timestamped in `eval/results/`.

**If both the eval harness and the live app need to run at the same time**,
point them at different GPUs — they're separate processes and each loads
its own full copy of the judge/reranker models, so sharing one GPU between
them can fill it up (this happened once already). The judge's device can
be overridden per-run with an env var; the reranker's is hardcoded and
needs a code edit:

```bash
# judge: override without editing code
JUDGE_DEVICE=cuda:5 python3 eval/run_evaluation.py

# reranker: no env var, edit RERANKER_DEVICE directly in
# retrieval/reranker.py (only if the live app and eval run are landing on
# the same GPU and actually causing a problem — check nvidia-smi first,
# this is usually unnecessary)
```

(swap `cuda:5` for whatever's actually idle at the time — check `nvidia-smi`
first)
