import pytest

from fusion import reciprocal_rank_fusion


def _results(*chunk_ids):
    return [{"chunk_id": cid, "payload": {"id": cid}} for cid in chunk_ids]


def test_chunk_found_by_both_retrievers_ranks_first():
    dense = _results("a", "b", "c")
    bm25 = _results("d", "b", "e")

    fused = reciprocal_rank_fusion([dense, bm25])

    assert fused[0]["chunk_id"] == "b"


def test_scores_follow_rrf_formula():
    fused = reciprocal_rank_fusion([_results("a", "b"), _results("b")], rrf_k=60)
    scores = {r["chunk_id"]: r["rrf_score"] for r in fused}

    assert scores["a"] == pytest.approx(1 / 61)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_top_k_limits_output():
    fused = reciprocal_rank_fusion([_results(*"abcdef")], top_k=3)

    assert [r["chunk_id"] for r in fused] == ["a", "b", "c"]


def test_payload_is_kept():
    fused = reciprocal_rank_fusion([_results("a")])

    assert fused[0]["payload"] == {"id": "a"}


def test_empty_input():
    assert reciprocal_rank_fusion([[], []]) == []
