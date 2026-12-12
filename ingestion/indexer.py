import json
import sys
import uuid
from pathlib import Path

import ollama
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

EMBEDDING_MODEL = "qwen3-embedding:8b"
EMBEDDING_DIM = 4096  # confirmed via `ollama show` embedding_length

QDRANT_PATH = "qdrant_storage"  # embedded local Qdrant, no server/Docker needed
CHILD_COLLECTION = "child_chunks"
PARENT_LOOKUP_PATH = Path("data/processed/parent_lookup.json")


def chunk_id_to_point_id(chunk_id: str) -> str:
    # Deterministic UUID from chunk_id makes re-indexing idempotent (upsert overwrites, no duplicates).
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def embed_texts(texts: list[str]) -> list[list[float]]:
    response = ollama.embed(model=EMBEDDING_MODEL, input=texts)
    return response.embeddings


def ensure_collection(client: QdrantClient, name: str, vector_size: int) -> None:
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )


def index_chunks(chunks_path: Path, batch_size: int = 16) -> None:
    data = json.loads(chunks_path.read_text(encoding="utf-8"))
    parent_chunks = data["parent_chunks"]
    child_chunks = data["child_chunks"]

    # Parents: merged into a shared JSON lookup, not embedded (only looked up by id, never searched).
    if PARENT_LOOKUP_PATH.exists():
        parent_lookup = json.loads(PARENT_LOOKUP_PATH.read_text(encoding="utf-8"))
    else:
        parent_lookup = {}
    for parent in parent_chunks:
        parent_lookup[parent["chunk_id"]] = parent
    PARENT_LOOKUP_PATH.parent.mkdir(parents=True, exist_ok=True)
    PARENT_LOOKUP_PATH.write_text(
        json.dumps(parent_lookup, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Parent lookup updated: {len(parent_chunks)} parents from this document "
          f"({len(parent_lookup)} total across all indexed documents)")

    client = QdrantClient(path=QDRANT_PATH)
    ensure_collection(client, CHILD_COLLECTION, EMBEDDING_DIM)

    total = len(child_chunks)
    for batch_start in range(0, total, batch_size):
        batch = child_chunks[batch_start:batch_start + batch_size]
        vectors = embed_texts([c["source_text"] for c in batch])

        points = [
            PointStruct(
                id=chunk_id_to_point_id(chunk["chunk_id"]),
                vector=vector,
                payload=chunk,
            )
            for chunk, vector in zip(batch, vectors)
        ]
        client.upsert(collection_name=CHILD_COLLECTION, points=points)

        done = min(batch_start + batch_size, total)
        print(f"Embedded and indexed {done}/{total} child chunks")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python indexer.py <path-to-chunks-json>")
        sys.exit(1)

    index_chunks(Path(sys.argv[1]))
    print("Done.")
