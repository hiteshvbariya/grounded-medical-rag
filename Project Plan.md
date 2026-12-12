# Medical PDF RAG System — Project Brief for Claude Code

## Project Goal
Build a medical PDF RAG (Retrieval-Augmented Generation) system that answers
questions about medical documents (drug leaflets, patient information sheets)
with accurate, page-cited, evidence-grounded answers. The system must refuse
to answer when the source PDFs don't contain sufficient evidence, rather than
hallucinating.

This is a university project being built under a 36-hour deadline. Priority is
a working, testable MVP first — hardening/extra layers only if time remains.

## Privacy Constraint
This must run **fully offline / locally** — no external API calls for
retrieval or generation. All models run on local/university GPU hardware.
No document content should be sent to any third-party cloud service.

---

## Architecture (target design)

Hybrid multi-stage retrieval pipeline:

```
User Question
    -> Query Understanding (spell correction, medical synonym expansion,
       abbreviation expansion, entity extraction)
    -> Parallel retrieval:
         - Dense retrieval (semantic similarity)
         - BM25 keyword retrieval (exact terms, dosages, drug names)
         - Metadata filtering (document/section/medicine scoping)
    -> Candidate union + deduplication
    -> Reciprocal Rank Fusion (RRF) to combine rankings
    -> Cross-encoder reranking on top candidates
    -> Exact-evidence boosting (dosages, named entities, section matches)
    -> Hierarchical context expansion (child chunk -> parent section,
       neighboring chunks, table captions)
    -> Evidence coverage check (is there enough evidence for every part
       of a multi-part question?)
    -> If insufficient -> retry with rewritten/expanded query
    -> If sufficient -> build compact, diverse evidence context
    -> Grounded LLM generation (answer only from evidence, cite page
       numbers, refuse if evidence is missing)
```

### MVP scope (build this first, in this order)
1. Ingestion: parse PDFs -> chunk (parent/child) -> index
2. Hybrid retrieval: dense + BM25 + RRF fusion
3. Reranking: cross-encoder on fused candidates
4. Generation: answer with page citations + basic "not found" refusal
5. Manual testing against ~15-20 self-written questions

### Deferred (only add if time remains after MVP works)
- Unit/value normalization (mg/mcg/mL canonicalization)
- Cross-document drug interaction checking
- Document versioning/freshness tracking
- Post-generation grounding verifier (separate LLM call to check the
  answer's claims actually match cited chunks)
- Safety/refusal policy layer for high-risk query intents
- Full RAGAS evaluation loop / golden question set
- Observability/logging of retrieval traces

---

## Tech Stack (all open-source / free / self-hostable)

| Layer | Tool |
|---|---|
| PDF parsing | Docling (primary), PyMuPDF (fallback) |
| OCR (if needed for scanned PDFs) | Tesseract / OCRmyPDF |
| Dense embeddings | Qwen3-Embedding-8B (Q4 quantized) |
| Embedding serving | sentence-transformers or Text Embeddings Inference (TEI) |
| Keyword retrieval | rank_bm25 (lightweight, local) |
| Vector database | Qdrant (self-hosted) |
| Fusion | Reciprocal Rank Fusion (custom, ~10 lines, no library needed) |
| Reranker | BGE-Reranker-v2-m3 |
| Generation LLM | Qwen 2.5 7B, served via Ollama (`ollama pull qwen2.5:7b`)
  — NOTE: generation model choice is still being finalized; this section
  will be updated as decisions firm up. Do not treat as locked. |
| Medical NER (if used) | scispaCy or med7 |
| UI / prototyping | Streamlit |
| Caching (optional) | Redis |
| Evaluation (deferred) | RAGAS |

### Why these choices
- **Embedding model: Qwen3-Embedding-8B (Q4 quantized)** — chosen for
  highest open-source retrieval accuracy. It currently tops the open-source
  MTEB leaderboard (~70.58 composite score) and, at Q4 quantization, needs
  only ~5GB memory, which fits comfortably alongside the reranker and LLM
  on a single A5000 (24GB VRAM). It also supports instruction-aware
  embeddings, meaning queries/documents can be prefixed with task-specific
  instructions to improve retrieval for medical-domain content specifically.
  Trade-off vs. BGE-M3: less field-tested in tutorials/community RAG
  stacks, so expect to do more manual wiring/testing rather than following
  a well-worn path. Chosen deliberately for accuracy over convenience.
- Qwen 2.5 7B chosen over Llama 3.1 8B because it respects "answer only
  from the provided context" instructions more reliably — important for
  a grounded, refuse-when-unsure medical system. **This is not final —
  generation model choice is being revisited and refined over time; check
  the "Generation" sections of this file for the latest before assuming
  Qwen 2.5 7B is locked in.**
- BGE-Reranker-v2-m3 retained for reranking even though the embedding
  model changed — it's a separate, model-agnostic stage and remains the
  standard self-hosted reranking choice regardless of which embedder
  feeds it candidates.
- Qdrant chosen for its metadata payload support (needed for section/
  document/medicine-name filtering alongside vector search).
- Streamlit chosen for the UI/prototyping layer instead of a separate
  FastAPI backend + frontend — for a 36-hour MVP, Streamlit can call the
  retrieval/generation pipeline functions directly in-process, no need to
  stand up and maintain a separate API server. Faster to build, sufficient
  for a demo/prototype.

## UI Requirements (Streamlit app)
Minimum viable UI for `app.py`:
- File upload widget for PDF(s) (or point at a pre-ingested demo corpus)
- Text input box for the user's question
- Display area for the generated answer
- Display retrieved/cited chunks alongside the answer (page number,
  section title, source excerpt) so it's clear the answer is grounded
- Clear "insufficient evidence" state shown distinctly from a normal answer
  (e.g. a warning box, not just plain text) so evaluators can see the
  refusal behavior working
- Do NOT over-engineer the UI — this is a functional prototype, not a
  polished product. Plain Streamlit widgets are fine; no custom theming
  needed unless time permits after the MVP works end-to-end.

---

## Generation Model — Decisions & Open Questions
**This section is intentionally kept separate so it's easy to update as
generation-side decisions evolve. Claude Code should always check this
section first for the current generation model choice, rather than
assuming the tech stack table above is final for this specific item.**

- Current default: Qwen 2.5 7B via Ollama (`ollama pull qwen2.5:7b`)
- Status: under review — user is evaluating alternatives and may swap
  this model, adjust quantization, or change serving method
- When this changes, update BOTH: the tech stack table above AND this
  section, so they don't drift out of sync
- Open questions / things to revisit later:
  - Final model + size (7B vs. up to but under 10B — see prior discussion:
    Qwen 2.5 7B, Qwen3-8B, and Mistral 7B v0.3 were all considered)
  - Quantization level for the generation model on the shared A5000s
  - Whether a grounding verifier pass (separate LLM call checking the
    draft answer's claims against cited chunks) will be added — deferred
    from MVP scope but worth reconsidering if time permits
  - Exact system prompt wording for strict "answer only from context"
    behavior — will likely need iteration once real test questions are
    run against real leaflets

---

## Chunking Strategy
- Child chunks: 150-300 tokens (used for dense/BM25 search)
- Parent sections: 700-1200 tokens (retrieved for context after a child
  chunk matches, to give the LLM enough surrounding context)
- Preserve dosage units, bullet structure, table structure during chunking
  — do not flatten tables into unstructured plain text

## Metadata to store per chunk
```json
{
  "document_id": "...",
  "document_title": "...",
  "page_number": 0,
  "section_title": "...",
  "subsection_title": "...",
  "chunk_id": "...",
  "parent_chunk_id": "...",
  "content_type": "warning | dosage | general | table",
  "medicine_name": "...",
  "entities": [],
  "source_text": "...",
  "bbox": [0,0,0,0]
}
```

## Retrieval defaults (starting config)
```yaml
retrieval:
  dense_top_k: 25
  bm25_top_k: 25
  fused_top_k: 40
  reranked_top_k: 8-10
fusion:
  method: reciprocal_rank_fusion
  rrf_k: 60
context:
  maximum_chunks: 8
  include_parent_context: true
  remove_duplicates: true
validation:
  refuse_when_evidence_missing: true
```

## Generation rules (prompt-level, important for a 7B model)
- Answer ONLY using the provided retrieved excerpts.
- Quote exact numbers/dosages exactly as written in the source, never
  paraphrase a numeric value.
- Always attach page number / section citations to claims.
- If the retrieved context does not contain the answer, explicitly say
  "The uploaded document does not provide enough evidence for this" rather
  than guessing or using general medical knowledge.
- Because this is a 7B model, be explicit and repetitive about these rules
  in the system prompt — smaller models follow strict grounding
  instructions less reliably than larger ones without firm scaffolding.

---

## Hardware / Environment Constraints

Running on a **shared university GPU server** (8x NVIDIA RTX A5000, 24GB
VRAM each) via VS Code Remote-SSH. Other users' jobs are running on some
GPUs concurrently — **do not interfere with them.**

- Check `nvidia-smi` before starting any GPU job to see current usage.
- Prefer GPUs that show idle/near-idle in `nvidia-smi` (0MB or minimal
  memory used) over ones near capacity.
- Always explicitly set `CUDA_VISIBLE_DEVICES` to pin work to a specific
  idle GPU — never assume default GPU 0.
- Work only inside `~/medical-rag` (this project's home directory).
  Do not modify files outside this directory.
- Use a dedicated Python virtual environment (`venv`) for this project so
  package installs don't affect other environments on the shared machine.
- Use `tmux` for any long-running job (model downloads, embedding
  generation, indexing) so it survives SSH disconnects.
- Ask before installing anything system-wide or requiring `sudo`.
- Home directory has a **25GB quota** (separate from the filesystem's
  reported free space). Model weights and caches go on the scratch mount
  `/mnt/faster1/hvb40` (328GB, no quota) instead — see the disk quota
  gotcha in `CLAUDE.md` for what's already relocated there.

## Timeline Context
This is being built in a compressed ~36-hour window. When suggesting next
steps, prioritize:
1. Getting a thin vertical slice working end-to-end first (one PDF,
   one question, one correct cited answer) before broadening scope.
2. Flag clearly if a suggested addition is "nice to have" vs. "required
   for MVP to function."
3. Avoid gold-plating — favor simple, working code over more sophisticated
   approaches that risk not finishing in time.

---

## Project Structure (target)
```
medical-rag/
├── CLAUDE.md
├── venv/
├── data/
│   ├── raw_pdfs/
│   └── processed/
├── ingestion/
│   ├── parse_pdf.py
│   ├── chunker.py
│   └── indexer.py
├── retrieval/
│   ├── dense_retriever.py
│   ├── bm25_retriever.py
│   ├── fusion.py
│   ├── reranker.py
│   └── hybrid_pipeline.py
├── generation/
│   ├── prompt_templates.py
│   └── generate_answer.py
├── app.py                  # Streamlit UI — entry point for the demo
├── eval/
│   └── test_questions.jsonl
└── README.md
```

## Current Status
- [x] Environment: SSH/VS Code Remote-SSH connected to university GPU server
- [x] Git repo initialized and pushed to GitHub for code backup
      (PDFs, model weights, and venv are gitignored — code only)
- [x] Project structure scaffolded (ingestion/, retrieval/, generation/,
      eval/, data/, app.py stub, CLAUDE.md)
- [x] Python venv created, dependencies installing (see requirements.txt)
- [x] Ollama installed, generation model pulled (qwen2.5:7b for generation,
      qwen3-embedding:8b for embeddings)
- [x] Qwen3-Embedding-8B downloaded and loading correctly
- [x] Ingestion pipeline (Docling parse + PyMuPDF page recovery, parent/child
      chunking)
- [x] Retrieval pipeline (dense + BM25 + RRF fusion + cross-encoder rerank)
- [x] Generation + citation (grounded answers, refusal, boundary disclaimer,
      dosage-exactness — both known bugs fixed and verified)
- [x] Streamlit UI (chat interface, streaming, source excerpts, on-demand
      plain-language pass)
- [x] Automated evaluation harness (retrieval/citation/faithfulness/abstention
      metrics against 21-question test set) — final clean run 2026-08-03
- [ ] Manual Completeness/Clarity scoring pass on eval/results/*_scoring.csv
- [ ] Git push to remote (local commit 8215e90 not yet pushed)
- [ ] Dissertation write-up (Results, Discussion, Limitations, Conclusion)

When starting a new session, check this status list and continue from the
first unchecked item unless told otherwise.
