# Grounded Medical RAG Assistant

A fully local RAG chatbot that answers questions about complex medical PDFs **only from the document's own text**. It cites the printed page for every claim, verifies each claim with an independent model, and refuses when the document doesn't contain the answer. No external APIs: everything runs on local GPUs.

Built for my MSc Computer Science dissertation at the University of Bath (2026), supervised by Dr Harish Tayyar Madabushi.

![Answer to "Who should not take Eliquis?" with page citations and a green grounding check](docs/images/answer-with-grounding-check.png)

| Cited source excerpts | Plain-language mode | Refusal when there's no answer |
|---|---|---|
| ![Expanded source excerpt from page 140](docs/images/source-excerpts.png) | ![Plain-language rewrite with dosages and citations kept exact](docs/images/plain-language-mode.png) | ![A question about treatment cost is refused](docs/images/refusal.png) |

## Results

Evaluated on 21 questions against the official Eliquis (apixaban) patient information leaflet.

| Metric | Score |
|---|---|
| Faithfulness (claims supported by the source) | **0.996** |
| Citation precision | **1.000** |
| Citation recall | 0.850 |
| Retrieval Recall@k | 0.800 |
| Abstention recall (refused every question it should have) | **1.000** |
| Abstention F1 | 0.889 |
| Answer correctness | 0.629 |
| Mean response time | 12 s |

## Key engineering decisions

- **Deterministic checks over prompt rules.** Safety-critical behaviour is enforced in code after generation, not left to the prompt. I measured this three times: moving a rule into the system prompt dropped citation recall from 0.365 to 0.265, prompting for exact dosages let figures leak between lines, and a table-format rule caused wrong refusals. All three were replaced with code.
- **An independent judge.** When the generator checked its own answers, faithfulness scored ~0.96; an independent judge scored the same claims 0.70–0.80. So claims are verified by MiniCheck-FT5, a separate entailment model.
- **Two-signal citation backstop.** The judge scores real table rows as low as hallucinations (0.06–0.14), so a claim is only removed when both the judge and word overlap with the source find no support. The backstop can only cite pages that were actually retrieved, so citation precision is 1.000 by design.
- **Dosage-safe simplification.** Plain-language mode locks dosage lines as placeholders before rewriting and restores them from the source. It lowers the reading grade by ~1.2 on average (SMOG and Flesch-Kincaid).
- **Document-scoped retrieval.** Every chunk is tagged with its document, and search filters on it before ranking, so dosing from one medicine can never leak into answers about another.

## How it works

```mermaid
flowchart TD
    subgraph Indexing
        A[PDF] --> B[Docling layout-aware parsing<br/>+ PyMuPDF printed-page recovery]
        B --> C[Parent/child chunking<br/>tables never split]
        C --> D[qwen3-embedding:8b → Qdrant<br/>tagged with document_id]
    end
    subgraph Answering
        Q[Question] --> R1[Dense search]
        Q --> R2[BM25 search]
        R1 --> F[Reciprocal Rank Fusion]
        R2 --> F
        F --> RR[BGE cross-encoder reranking<br/>+ near-duplicate removal]
        RR --> G[qwen2.5:7b via Ollama]
        G --> P1[Citation backstop:<br/>MiniCheck + word overlap]
        P1 --> P2[Claim-level faithfulness check]
        P2 --> UI[Streamlit UI: answer, grounding indicator,<br/>cited excerpts, plain-language mode]
    end
```

- **Retrieval:** small child chunks (150–300 tokens) are searched; larger parent chunks (700–1,200 tokens) are what the model sees and cites. Hybrid dense + BM25 search reached Recall@10 of 0.965 on raw chunks in an ablation, beating either method alone.
- **Generation:** a strict six-rule prompt (answer only from excerpts, cite every claim, quote numbers exactly, refuse if unsupported), followed by the code checks above.
- **Evaluation:** a harness covering six question types, with ALCE-style citation metrics, decompose-then-verify faithfulness, abstention precision/recall and ground-truth answer matching.

## Tech stack

Python · PyTorch · Docling · PyMuPDF · Qdrant · BM25 · BGE-reranker-v2-m3 · Ollama (qwen2.5:7b, qwen3-embedding:8b) · MiniCheck-FT5 · Streamlit · pytest

## Getting started

Needs an NVIDIA GPU and [Ollama](https://ollama.com).

```bash
python3 -m venv venv
./venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # match your CUDA version
./venv/bin/pip install -r requirements.txt
ollama pull qwen2.5:7b
ollama pull qwen3-embedding:8b

./venv/bin/streamlit run app.py
```

Upload a PDF from the sidebar to start asking questions. [`RUNNING.md`](./RUNNING.md) covers choosing GPUs and running on a shared server.

**Tests** run in under a second, with no GPU or models needed:

```bash
./venv/bin/pip install pytest
./venv/bin/python -m pytest
```

**Reproducing the evaluation:** download the Eliquis product information PDF from the [EMA](https://www.ema.europa.eu/en/medicines/human/EPAR/eliquis) into `data/raw_pdfs/`, then:

```bash
./venv/bin/python ingestion/parse_pdf.py data/raw_pdfs/eliquis-epar-product-information_Leaflet.pdf
./venv/bin/python ingestion/chunker.py  data/processed/eliquis-epar-product-information_Leaflet.json
./venv/bin/python ingestion/indexer.py  data/processed/eliquis-epar-product-information_Leaflet_chunks.json
./venv/bin/python eval/run_evaluation.py
```

Index only this leaflet before running it, since the evaluation searches every indexed document. Results from the reported run are in `eval/results/`.

## Limitations

- Follow-up questions don't change what is retrieved; only the latest question is searched.
- Long tables can come back incomplete: the full paediatric dosing table is retrieved, but the model usually writes ~5 of its 8 rows.
- Evaluated on one leaflet with 21 questions written by me, so the numbers are indicative, not general.

## License

[MIT](./LICENSE). This is a research prototype, not a medical device, and must not be used as a substitute for professional medical advice.

## Author

**Hitesh Bariya** · MSc Computer Science, University of Bath · [LinkedIn](https://www.linkedin.com/in/hitesh-v-bariya) · hiteshvbariya@gmail.com
