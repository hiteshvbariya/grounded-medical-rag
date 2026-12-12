"""Shared test setup.

The project's modules import each other by bare name (each folder adds itself to
sys.path), so the tests do the same. Modules that load GPU models or need a running
Qdrant/Ollama are replaced with lightweight stand-ins, so the suite runs on any machine
without a GPU.
"""

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in ("ingestion", "retrieval", "generation", "eval"):
    sys.path.insert(0, str(ROOT / folder))


def _stub(name: str, **attrs) -> None:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module


def _unavailable(*_args, **_kwargs):
    raise RuntimeError("Not available in unit tests - patch this function instead.")


# Model- and service-backed modules: tests patch the functions they need.
_stub("ollama", chat=_unavailable, embed=_unavailable)
_stub("judge", score_claims=_unavailable)
_stub("reranker", rerank_chunks=_unavailable)
_stub("hybrid_pipeline", hybrid_search=_unavailable)
_stub("bm25_retriever", bm25_search=_unavailable, BM25_TOP_K=25)
_stub("dense_retriever", dense_search=_unavailable, DENSE_TOP_K=25, QDRANT_PATH="qdrant_storage")
