import re
import sys

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from rank_bm25 import BM25Okapi

QDRANT_PATH = "qdrant_storage"
CHILD_COLLECTION = "child_chunks"
BM25_TOP_K = 25
SCROLL_LIMIT = 10_000  # fetches the whole corpus in one call; fine for an MVP-sized corpus


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def load_corpus(client: QdrantClient, document_id: str | None = None) -> list[dict]:
    # Same document scoping as dense_retriever.py's query_filter - without it, the BM25 index
    # gets rebuilt over every indexed document's chunks on every query, not just the active one.
    scroll_filter = (
        Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))])
        if document_id is not None
        else None
    )
    points, _next_offset = client.scroll(
        collection_name=CHILD_COLLECTION,
        scroll_filter=scroll_filter,
        limit=SCROLL_LIMIT,
        with_payload=True,
        with_vectors=False,
    )
    return [point.payload for point in points]


def bm25_search(
    query: str,
    top_k: int = BM25_TOP_K,
    client: QdrantClient | None = None,
    document_id: str | None = None,
) -> list[dict]:
    owns_client = client is None
    if owns_client:
        client = QdrantClient(path=QDRANT_PATH)

    try:
        payloads = load_corpus(client, document_id=document_id)
    finally:
        if owns_client:
            client.close()

    if not payloads:
        return []

    tokenized_corpus = [tokenize(p["source_text"]) for p in payloads]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(tokenize(query))

    ranked = sorted(zip(payloads, scores), key=lambda pair: pair[1], reverse=True)

    return [
        {"chunk_id": payload["chunk_id"], "score": float(score), "payload": payload}
        for payload, score in ranked[:top_k]
    ]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print('Usage: python bm25_retriever.py "<query text>"')
        sys.exit(1)

    for rank, result in enumerate(bm25_search(sys.argv[1]), start=1):
        p = result["payload"]
        print(f"{rank}. score={result['score']:.3f} page={p['page_number']} "
              f"section={p['section_title']!r}")
        print(f"   {p['source_text'][:150]!r}")
