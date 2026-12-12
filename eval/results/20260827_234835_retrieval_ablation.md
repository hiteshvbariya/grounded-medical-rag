# Retrieval Ablation

Recall@k measured against raw retrieved child chunks (not the deduped parent chunks handed to the LLM) - isolates retrieval-strategy quality from the parent/child context-assembly step.

| Strategy | Reranked | Top-k | Recall@k | Mean time (s) | Questions |
|---|---|---|---|---|---|
| bm25 | no | 3 | 0.659 | 0.044 | 17 |
| bm25 | no | 5 | 0.835 | 0.044 | 17 |
| bm25 | no | 10 | 0.906 | 0.044 | 17 |
| bm25 | yes | 3 | 0.882 | 0.478 | 17 |
| bm25 | yes | 5 | 0.882 | 0.478 | 17 |
| bm25 | yes | 10 | 0.918 | 0.478 | 17 |
| dense | no | 3 | 0.776 | 0.487 | 17 |
| dense | no | 5 | 0.835 | 0.487 | 17 |
| dense | no | 10 | 0.906 | 0.487 | 17 |
| dense | yes | 3 | 0.824 | 0.742 | 17 |
| dense | yes | 5 | 0.882 | 0.742 | 17 |
| dense | yes | 10 | 0.894 | 0.742 | 17 |
| hybrid | no | 3 | 0.718 | 0.355 | 17 |
| hybrid | no | 5 | 0.894 | 0.355 | 17 |
| hybrid | no | 10 | 0.965 | 0.355 | 17 |
| hybrid | yes | 3 | 0.765 | 0.699 | 17 |
| hybrid | yes | 5 | 0.882 | 0.699 | 17 |
| hybrid | yes | 10 | 0.894 | 0.699 | 17 |
