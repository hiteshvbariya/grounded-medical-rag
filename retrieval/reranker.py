import sys
from pathlib import Path

from FlagEmbedding import FlagReranker

sys.path.insert(0, str(Path(__file__).parent))
from hybrid_pipeline import hybrid_search

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
RERANKED_TOP_K = 10
RERANKER_DEVICE = "cuda:5"  # pinned to an idle GPU (checked via nvidia-smi)
# Moved a few times as other users' jobs claimed earlier GPUs, and once because the eval
# harness and the live app both loaded their own copy of this model onto the same GPU at once.

_reranker: FlagReranker | None = None  # lazy-loaded once, reused across calls


def get_reranker() -> FlagReranker:
    global _reranker
    if _reranker is None:
        _reranker = FlagReranker(
            RERANKER_MODEL,
            use_fp16=True,
            devices=RERANKER_DEVICE,
        )
    return _reranker


def rerank_chunks(query: str, candidates: list[dict], top_k: int = RERANKED_TOP_K) -> list[dict]:
    if not candidates:
        return []

    reranker = get_reranker()
    pairs = [(query, c["payload"]["source_text"]) for c in candidates]
    scores = reranker.compute_score(pairs)  # always returns a list, even for one pair

    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)

    reranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
    return reranked[:top_k]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print('Usage: python reranker.py "<query text>"')
        sys.exit(1)

    query = sys.argv[1]
    fused = hybrid_search(query)
    fused_rank_by_id = {r["chunk_id"]: i + 1 for i, r in enumerate(fused)}

    reranked = rerank_chunks(query, fused)

    for rank, result in enumerate(reranked, start=1):
        p = result["payload"]
        was_rank = fused_rank_by_id[result["chunk_id"]]
        print(f"{rank}. (was #{was_rank} in fused order) rerank_score={result['rerank_score']:.3f} "
              f"page={p['page_number']} section={p['section_title']!r}")
        print(f"   {p['source_text'][:150]!r}")
