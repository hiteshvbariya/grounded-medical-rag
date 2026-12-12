import json

import pytest

import generate_answer
from generate_answer import assemble_context, attribute_missing_citations
from prompt_templates import extract_cited_pages

CONTEXT = [
    {"page_number": 140, "source_text": "Do not take Eliquis if you are bleeding excessively."},
    {"page_number": 154, "source_text": "The recommended dose is one tablet of Eliquis 2.5 mg twice a day."},
]


def _fake_judge(supported_page_text, score=0.9):
    """Score a claim highly only against the chunk containing supported_page_text."""

    def score_claims(claims, context_text):
        return [score if supported_page_text in context_text else 0.05 for _ in claims]

    return score_claims


def test_confident_claim_gets_page_of_best_matching_chunk(monkeypatch):
    monkeypatch.setattr(generate_answer, "score_claims", _fake_judge("recommended dose"))

    result = attribute_missing_citations("The usual dose is one tablet twice a day.", CONTEXT)

    assert result == "The usual dose is one tablet twice a day. (Page 154)"


def test_low_judge_score_but_high_word_overlap_is_kept_uncited(monkeypatch):
    monkeypatch.setattr(generate_answer, "score_claims", lambda claims, ctx: [0.1] * len(claims))

    claim = "Do not take Eliquis if you are bleeding excessively."
    result = attribute_missing_citations(claim, CONTEXT)

    assert result == claim


def test_claim_with_no_support_from_either_signal_is_removed(monkeypatch):
    monkeypatch.setattr(generate_answer, "score_claims", lambda claims, ctx: [0.1] * len(claims))

    answer = "Do not take Eliquis if you are bleeding excessively.\nIt also cures headaches overnight."
    result = attribute_missing_citations(answer, CONTEXT)

    assert result == "Do not take Eliquis if you are bleeding excessively."


def test_already_cited_claims_and_table_rows_are_not_rescored(monkeypatch):
    def fail(*_args):
        raise AssertionError("judge should not be called")

    monkeypatch.setattr(generate_answer, "score_claims", fail)
    answer = "Take one tablet twice a day (Page 154).\n| 9-12 kg | 3 mg |"

    assert attribute_missing_citations(answer, CONTEXT) == answer


def test_only_retrieved_pages_can_be_cited(monkeypatch):
    monkeypatch.setattr(generate_answer, "score_claims", lambda claims, ctx: [0.99] * len(claims))

    result = attribute_missing_citations("Eliquis prevents blood clots from forming.", CONTEXT)

    assert set(extract_cited_pages(result)) <= {c["page_number"] for c in CONTEXT}


def test_no_context_returns_answer_unchanged():
    assert attribute_missing_citations("Anything at all here.", []) == "Anything at all here."


@pytest.fixture
def parent_lookup(tmp_path, monkeypatch):
    parents = {
        "p1": {"chunk_id": "p1", "page_number": 140, "source_text": "Do not take Eliquis if bleeding."},
        "p2": {"chunk_id": "p2", "page_number": 160, "source_text": "Do not take  Eliquis if bleeding!"},
        "p3": {"chunk_id": "p3", "page_number": 154, "source_text": "Recommended dose is 2.5 mg."},
        "p4": {"chunk_id": "p4", "page_number": 156, "source_text": "Side effects include bruising."},
    }
    path = tmp_path / "parent_lookup.json"
    path.write_text(json.dumps(parents), encoding="utf-8")
    monkeypatch.setattr(generate_answer, "PARENT_LOOKUP_PATH", path)
    return parents


def _reranked(*parent_ids):
    return [{"payload": {"parent_chunk_id": pid}} for pid in parent_ids]


def test_assemble_context_removes_repeats_and_near_duplicates(parent_lookup):
    context = assemble_context(_reranked("p1", "p1", "p2", "p3"))

    assert [c["chunk_id"] for c in context] == ["p1", "p3"]


def test_assemble_context_respects_max_chunks(parent_lookup):
    context = assemble_context(_reranked("p1", "p3", "p4"), max_chunks=2)

    assert len(context) == 2


def test_assemble_context_without_index_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.setattr(generate_answer, "PARENT_LOOKUP_PATH", tmp_path / "missing.json")

    with pytest.raises(FileNotFoundError, match="run indexer.py"):
        assemble_context(_reranked("p1"))
