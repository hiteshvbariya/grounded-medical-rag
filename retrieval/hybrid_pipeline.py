import sys
from pathlib import Path

from qdrant_client import QdrantClient

sys.path.insert(0, str(Path(__file__).parent))
from bm25_retriever import BM25_TOP_K, bm25_search
from dense_retriever import DENSE_TOP_K, QDRANT_PATH, dense_search
from fusion import FUSED_TOP_K, reciprocal_rank_fusion


def hybrid_search(query: str, document_id: str | None = None) -> list[dict]:
    # One shared Qdrant client for both retrievers - local-mode Qdrant allows only one open handle.
    client = QdrantClient(path=QDRANT_PATH)
    try:
        dense_results = dense_search(query, top_k=DENSE_TOP_K, client=client, document_id=document_id)
        bm25_results = bm25_search(query, top_k=BM25_TOP_K, client=client, document_id=document_id)
    finally:
        client.close()

    return reciprocal_rank_fusion([dense_results, bm25_results], top_k=FUSED_TOP_K)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print('Usage: python hybrid_pipeline.py "<query text>"')
        sys.exit(1)

    for rank, result in enumerate(hybrid_search(sys.argv[1]), start=1):
        p = result["payload"]
        print(f"{rank}. rrf_score={result['rrf_score']:.4f} page={p['page_number']} "
              f"section={p['section_title']!r}")
        print(f"   {p['source_text'][:150]!r}")
