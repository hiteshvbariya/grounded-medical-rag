import pytest

import metrics
from metrics import (
    compute_abstention_metrics,
    compute_answer_correctness,
    compute_citation_metrics,
    compute_recall_at_k,
)
from prompt_templates import REFUSAL_MESSAGE


@pytest.fixture(autouse=True)
def no_parent_lookup(tmp_path, monkeypatch):
    # Recall@k reads near-duplicate page groups from the index; tests use none.
    monkeypatch.setattr(metrics, "PARENT_LOOKUP_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(metrics, "_page_equivalence_groups", None)


def test_citation_precision_and_recall():
    answer = "Take one tablet (Page 154). Do not crush it (Page 999). Store below 25 degrees."

    result = compute_citation_metrics(answer, retrieved_pages=[154], refusal_message=REFUSAL_MESSAGE)

    assert result["citation_precision"] == pytest.approx(1 / 2)
    assert result["citation_recall"] == pytest.approx(2 / 3)


def test_citation_metrics_for_refusal_are_undefined():
    result = compute_citation_metrics(REFUSAL_MESSAGE, retrieved_pages=[154], refusal_message=REFUSAL_MESSAGE)

    assert result["citation_precision"] is None
    assert result["citation_recall"] is None


def test_answer_correctness_exact_and_paraphrased_points():
    answer = "Eliquis is an anticoagulant. It blocks Factor Xa to stop clots forming."

    result = compute_answer_correctness(answer, ["anticoagulant", "blocks factor Xa", "taken with grapefruit"])

    assert result["matched_points"] == ["anticoagulant", "blocks factor Xa"]
    assert result["answer_correctness"] == pytest.approx(2 / 3)


def test_answer_correctness_without_expected_points():
    assert compute_answer_correctness("anything", [])["answer_correctness"] is None


def test_recall_at_k_handles_single_and_multiple_expected_pages():
    results = [
        {"expected_source_page": 154, "retrieved_pages": [154, 140]},
        {"expected_source_page": [140, 156], "retrieved_pages": [140]},
        {"expected_source_page": None, "retrieved_pages": []},
    ]

    assert compute_recall_at_k(results) == pytest.approx((1.0 + 0.5) / 2)


def test_abstention_confusion_matrix():
    results = [
        {"answerability_label": "unsupported", "refused": True},
        {"answerability_label": "unsupported", "refused": False},
        {"answerability_label": "answerable", "refused": True},
        {"answerability_label": "answerable", "refused": False},
        {"answerability_label": "answerable", "refused": False},
    ]

    m = compute_abstention_metrics(results)

    assert (m["true_positives"], m["false_negatives"], m["false_positives"], m["true_negatives"]) == (1, 1, 1, 2)
    assert m["abstention_precision"] == pytest.approx(0.5)
    assert m["abstention_recall"] == pytest.approx(0.5)
    assert m["abstention_f1"] == pytest.approx(0.5)
