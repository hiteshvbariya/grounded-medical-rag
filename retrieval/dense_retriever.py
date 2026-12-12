import sys

import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

EMBEDDING_MODEL = "qwen3-embedding:8b"
QDRANT_PATH = "qdrant_storage"
CHILD_COLLECTION = "child_chunks"
DENSE_TOP_K = 25


def dense_search(
    query: str,
    top_k: int = DENSE_TOP_K,
    client: QdrantClient | None = None,
    document_id: str | None = None,
) -> list[dict]:
    query_vector = ollama.embed(model=EMBEDDING_MODEL, input=[query]).embeddings[0]

    # Local-mode Qdrant allows only one open handle at a time, so an optional shared client lets
    # hybrid_pipeline.py reuse a single connection across both retrievers.
    owns_client = client is None
    if owns_client:
        client = QdrantClient(path=QDRANT_PATH)

    # All documents share one collection - without this filter, a second upload would blend
    # into the first. document_id=None means search everything.
    query_filter = (
        Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))])
        if document_id is not None
        else None
    )

    try:
        results = client.query_points(
            collection_name=CHILD_COLLECTION,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
        )
    finally:
        if owns_client:
            client.close()

    return [
        {
            "chunk_id": point.payload["chunk_id"],
            "score": point.score,
            "payload": point.payload,
        }
        for point in results.points
    ]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print('Usage: python dense_retriever.py "<query text>"')
        sys.exit(1)

    for rank, result in enumerate(dense_search(sys.argv[1]), start=1):
        p = result["payload"]
        print(f"{rank}. score={result['score']:.3f} page={p['page_number']} "
              f"section={p['section_title']!r}")
        print(f"   {p['source_text'][:150]!r}")
