# CLAUDE.md

Full design doc: `Project Plan.md` (read it for architecture, chunking strategy,
retrieval defaults, and the reasoning behind tech choices). This file is the
condensed operational summary Claude Code should always apply.

## Hard constraints
- **Fully offline/local only.** No external API calls (no OpenAI/Anthropic/etc.)
  for retrieval or generation, and no document content leaves this machine.
  `pip install` from PyPI at setup time is fine — the constraint is about
  runtime inference and data, not installing open-source libraries.
- **Shared GPU server** (8x A5000, 24GB each). Run `nvidia-smi` before any GPU
  job, prefer idle GPUs, always pin with `CUDA_VISIBLE_DEVICES` (never assume
  GPU 0). Don't interfere with other users' running jobs.
- Work only inside this project directory. Use the `venv/` here for all
  installs. Use `tmux` for long-running jobs (downloads, indexing) so they
  survive SSH disconnects. Ask before installing anything system-wide/`sudo`.

## Priorities (36-hour MVP deadline)
1. Thin vertical slice first: one PDF, one question, one correctly cited
   answer — before broadening scope.
2. Flag whether a suggested addition is required for MVP or "nice to have."
3. Favor simple, working code over sophisticated approaches that risk not
   finishing. Deferred-scope items are listed in `Project Plan.md`.

## Generation model
Check the "Generation Model — Decisions & Open Questions" section in
`Project Plan.md` before assuming a specific model — it's under active
revision and may differ from the tech stack table.

## Known gotcha: home directory disk quota
`$HOME` (`/homes/hvb40`) has a hard **25GB quota**, enforced separately from
the filesystem's reported free space — `df -h` shows 14TB free on the
volume, but that's shared across all users, not your allowance. Large
downloads (model weights, pip/HF caches) can silently exceed it mid-download
(`OSError: Disk quota exceeded`, or Ollama's `disk quota exceeded`), and if
usage is already at the cap, even small file edits fail with `EDQUOT`.

Large/regenerable things live on the scratch mount instead:
**`/mnt/faster1/hvb40`** (328GB free, dedicated NVMe, no quota). Currently:
- `venv/` in this project is a **symlink** to `/mnt/faster1/hvb40/RAG_venv`
  — looks like a normal folder to every command, don't be surprised by `ls -la`
- Ollama models/binary live at `/mnt/faster1/hvb40/ollama_models` and
  `/mnt/faster1/hvb40/ollama_bin`
- `~/.bashrc` exports `OLLAMA_MODELS`, `HF_HOME`, and `PIP_CACHE_DIR` pointing
  at scratch subdirs, so future downloads/installs don't refill home quota

If a download fails with a quota error, first check the relevant env var is
actually set in the *current* shell/tmux session (`echo $OLLAMA_MODELS` etc.)
— a tmux session started before `~/.bashrc` was updated won't have picked it
up, and `ollama serve` needs to be restarted to notice a changed
`OLLAMA_MODELS`. Check `quota -s` before starting any large download.

## Known gotcha: torch CUDA build
This server's driver supports CUDA 12.8 (`nvidia-smi` header). A plain
`pip install torch` pulls a newer cu13x build from PyPI that the driver
can't use — `torch.cuda.is_available()` silently returns `False`, no error.
Always install torch/torchvision from `https://download.pytorch.org/whl/cu128`
first, before the rest of `requirements.txt` (see README Setup). Re-check
with `torch.cuda.is_available()` after any fresh venv or torch upgrade.

## Session start
Check the "Current Status" checklist in `Project Plan.md` and continue from
the first unchecked item unless told otherwise.
