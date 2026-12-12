import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bm25_retriever import bm25_search
from dense_retriever import dense_search

RRF_K = 60
FUSED_TOP_K = 40


def reciprocal_rank_fusion(
    result_lists: list[list[dict]], rrf_k: int = RRF_K, top_k: int = FUSED_TOP_K
) -> list[dict]:
    # Rank-based fusion (not raw score) since dense and BM25 scores live on incomparable scales.
    fused_scores: dict[str, float] = {}
    payload_by_id: dict[str, dict] = {}

    for result_list in result_lists:
        for rank, result in enumerate(result_list, start=1):
            chunk_id = result["chunk_id"]
            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            payload_by_id.setdefault(chunk_id, result["payload"])

    ranked_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)

    return [
        {"chunk_id": cid, "rrf_score": fused_scores[cid], "payload": payload_by_id[cid]}
        for cid in ranked_ids[:top_k]
    ]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print('Usage: python fusion.py "<query text>"')
        sys.exit(1)

    query = sys.argv[1]
    dense_results = dense_search(query)
    bm25_results = bm25_search(query)
    fused = reciprocal_rank_fusion([dense_results, bm25_results])

    for rank, result in enumerate(fused, start=1):
        p = result["payload"]
        print(f"{rank}. rrf_score={result['rrf_score']:.4f} page={p['page_number']} "
              f"section={p['section_title']!r}")
        print(f"   {p['source_text'][:150]!r}")
