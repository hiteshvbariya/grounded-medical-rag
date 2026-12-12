import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "generation"))
from prompt_templates import (
    extract_cited_pages,
    is_citable_claim,
    significant_words,
    split_into_sentences,
)

POINT_WORD_OVERLAP_THRESHOLD = 0.7  # fallback fuzzy match when an expected point isn't quoted verbatim


def compute_citation_metrics(answer_text: str, retrieved_pages: list[int], refusal_message: str) -> dict:
    # ALCE-style: precision = fraction of citations pointing at pages actually retrieved;
    # recall = fraction of factual sentences that carry at least one citation. is_citable_claim
    # is shared with the citation-attribution backstop so the definition can't drift.
    all_cited_pages = extract_cited_pages(answer_text)
    if all_cited_pages:
        valid = [p for p in all_cited_pages if p in retrieved_pages]
        citation_precision = len(valid) / len(all_cited_pages)
    else:
        citation_precision = None

    sentences = [s for s in split_into_sentences(answer_text) if is_citable_claim(s, refusal_message)]
    if sentences:
        with_citation = sum(1 for s in sentences if extract_cited_pages(s))
        citation_recall = with_citation / len(sentences)
    else:
        citation_recall = None

    return {
        "citation_precision": citation_precision,
        "citation_recall": citation_recall,
        "cited_pages": all_cited_pages,
        "num_sentences": len(sentences),
    }


def compute_answer_correctness(answer_text: str, expected_points: list[str]) -> dict:
    # MediChat-style ground-truth matching (Heiler, 2025) - deterministic, no model. Tries an
    # exact substring match first, falls back to word overlap for paraphrased points. Measures
    # recall of facts an answer should contain, not whether anything else is fabricated - that's
    # what compute_faithfulness covers.
    if not expected_points:
        return {"answer_correctness": None, "matched_points": [], "num_expected_points": 0}

    answer_lower = answer_text.lower()
    answer_words = set(significant_words(answer_text))
    matched = []
    for point in expected_points:
        if point.lower() in answer_lower:
            matched.append(point)
            continue
        words = significant_words(point)
        if words and sum(1 for w in words if w in answer_words) / len(words) >= POINT_WORD_OVERLAP_THRESHOLD:
            matched.append(point)

    return {
        "answer_correctness": len(matched) / len(expected_points),
        "matched_points": matched,
        "num_expected_points": len(expected_points),
    }


PARENT_LOOKUP_PATH = Path("data/processed/parent_lookup.json")
PAGE_EQUIVALENCE_SIMILARITY_THRESHOLD = 0.9

_page_equivalence_groups: dict[int, frozenset[int]] | None = None  # lazy-built once, cached


def _build_page_equivalence_groups() -> dict[int, frozenset[int]]:
    # This document has near-duplicate sections under different page numbers - if the model
    # retrieves the duplicate of the expected page, that's not a real miss. Same dedup logic as
    # assemble_context() in generate_answer.py, applied here so Recall@k isn't blind to it.
    if not PARENT_LOOKUP_PATH.exists():
        return {}
    parents = list(json.loads(PARENT_LOOKUP_PATH.read_text(encoding="utf-8")).values())
    normalized = [(p["page_number"], re.sub(r"\s+", " ", p["source_text"]).strip().lower()) for p in parents]

    groups: dict[int, set[int]] = {}
    for i, (page_a, text_a) in enumerate(normalized):
        groups.setdefault(page_a, {page_a})
        for page_b, text_b in normalized[i + 1:]:
            if page_a == page_b:
                continue
            if text_a == text_b or SequenceMatcher(None, text_a, text_b).ratio() >= PAGE_EQUIVALENCE_SIMILARITY_THRESHOLD:
                groups.setdefault(page_a, {page_a}).add(page_b)
                groups.setdefault(page_b, {page_b}).add(page_a)

    return {page: frozenset(group) for page, group in groups.items()}


def _get_page_equivalence_groups() -> dict[int, frozenset[int]]:
    global _page_equivalence_groups
    if _page_equivalence_groups is None:
        _page_equivalence_groups = _build_page_equivalence_groups()
    return _page_equivalence_groups


def _page_is_covered(expected_page: int, retrieved_pages: list[int]) -> bool:
    if expected_page in retrieved_pages:
        return True
    equivalent_pages = _get_page_equivalence_groups().get(expected_page, frozenset({expected_page}))
    return bool(equivalent_pages & set(retrieved_pages))


def compute_recall_at_k(results: list[dict]) -> float | None:
    applicable = [r for r in results if r.get("expected_source_page") is not None]
    if not applicable:
        return None

    total = 0.0
    for r in applicable:
        expected = r["expected_source_page"]
        retrieved = r["retrieved_pages"]
        if isinstance(expected, list):
            total += sum(1 for p in expected if _page_is_covered(p, retrieved)) / len(expected)
        else:
            total += 1.0 if _page_is_covered(expected, retrieved) else 0.0
    return total / len(applicable)


def compute_abstention_metrics(results: list[dict]) -> dict:
    # AbstentionBench-style: precision/recall/F1 over the refuse-vs-answer decision.
    tp = fp = fn = tn = 0
    for r in results:
        expected_unsupported = r["answerability_label"] == "unsupported"
        refused = r["refused"]
        if expected_unsupported and refused:
            tp += 1
        elif not expected_unsupported and refused:
            fp += 1
        elif expected_unsupported and not refused:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall and (precision + recall) > 0 else None

    return {
        "abstention_precision": precision,
        "abstention_recall": recall,
        "abstention_f1": f1,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
    }


def _mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def compute_summary(results: list[dict]) -> dict:
    return {
        "num_questions": len(results),
        "recall_at_k": compute_recall_at_k(results),
        "mean_answer_correctness": _mean([r.get("answer_correctness") for r in results]),
        "mean_citation_precision": _mean([r.get("citation_precision") for r in results]),
        "mean_citation_recall": _mean([r.get("citation_recall") for r in results]),
        "mean_faithfulness": _mean([r.get("faithfulness_score") for r in results]),
        "mean_response_time_sec": _mean([r.get("response_time_sec") for r in results]),
        **compute_abstention_metrics(results),
    }
