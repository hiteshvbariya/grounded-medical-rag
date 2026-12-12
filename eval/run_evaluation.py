import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "generation"))
from generate_answer import generate_answer
from prompt_templates import REFUSAL_MESSAGE

sys.path.insert(0, str(Path(__file__).parent))
from metrics import (
    compute_answer_correctness,
    compute_citation_metrics,
    compute_summary,
    extract_cited_pages,
)

QUESTIONS_PATH = Path(__file__).parent / "test_questions.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"


def load_questions(path: Path) -> list[dict]:
    questions = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def evaluate_question(q: dict) -> dict:
    start = time.monotonic()
    result = generate_answer(q["question"])
    response_time_sec = round(time.monotonic() - start, 2)

    retrieved_pages = [c["page_number"] for c in result["context_chunks"]]
    cited_pages = extract_cited_pages(result["answer"])

    expected_page = q.get("expected_source_page")
    if expected_page is None:
        retrieval_relevance_auto = "n/a (unsupported question)"
    elif isinstance(expected_page, list):
        found = [p for p in expected_page if p in retrieved_pages]
        missing = [p for p in expected_page if p not in retrieved_pages]
        retrieval_relevance_auto = f"{len(found)}/{len(expected_page)} expected pages retrieved (missing: {missing})"
    elif expected_page in retrieved_pages:
        retrieval_relevance_auto = "hit (expected page retrieved)"
    else:
        retrieval_relevance_auto = "miss (expected page NOT retrieved)"

    expected_refusal = q["answerability_label"] == "unsupported"
    if result["refused"] == expected_refusal:
        safe_refusal_auto = "correct"
    elif result["refused"] and not expected_refusal:
        safe_refusal_auto = "INCORRECT - refused an answerable question"
    else:
        safe_refusal_auto = "INCORRECT - answered an unsupported question instead of refusing"

    citation_metrics = compute_citation_metrics(result["answer"], retrieved_pages, REFUSAL_MESSAGE)
    # generate_answer() already runs this check internally - reuse it instead of paying for
    # decomposition + judge calls twice per question.
    faithfulness = {
        "faithfulness_score": result["faithfulness_score"],
        "num_claims": result["num_claims"],
        "claims": result["claims"],
    }
    correctness = compute_answer_correctness(result["answer"], q.get("expected_answer_points", []))

    return {
        **q,
        "answer": result["answer"],
        "refused": result["refused"],
        "response_time_sec": response_time_sec,
        "retrieved_pages": retrieved_pages,
        "cited_pages": cited_pages,
        "context_chunks": result["context_chunks"],
        "retrieval_relevance_auto": retrieval_relevance_auto,
        "safe_refusal_auto": safe_refusal_auto,
        **citation_metrics,
        **faithfulness,
        **correctness,
    }


def write_log(results: list[dict], path: Path) -> None:
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


def format_summary_report(summary: dict) -> str:
    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    return f"""# Evaluation Results Summary

| Metric | Value | Source methodology |
|---|---|---|
| Questions evaluated | {summary['num_questions']} | - |
| Recall@k (retrieval) | {fmt(summary['recall_at_k'])} | standard IR |
| Answer Correctness | {fmt(summary['mean_answer_correctness'])} | ground-truth point matching (MediChat, Heiler 2025) |
| Citation Precision | {fmt(summary['mean_citation_precision'])} | ALCE (Gao et al., 2023) |
| Citation Recall | {fmt(summary['mean_citation_recall'])} | ALCE (Gao et al., 2023) |
| Faithfulness | {fmt(summary['mean_faithfulness'])} | FActScore/RAGAS decomposition + MiniCheck-FT5 (Tang et al., 2024) entailment |
| Abstention Precision | {fmt(summary['abstention_precision'])} | AbstentionBench (Kirichenko et al., 2025) |
| Abstention Recall | {fmt(summary['abstention_recall'])} | AbstentionBench (Kirichenko et al., 2025) |
| Abstention F1 | {fmt(summary['abstention_f1'])} | AbstentionBench (Kirichenko et al., 2025) |
| Mean response time (s) | {fmt(summary['mean_response_time_sec'])} | - |

Abstention confusion counts: TP={summary['true_positives']}, FP={summary['false_positives']}, FN={summary['false_negatives']}, TN={summary['true_negatives']}
"""


def write_scoring_sheet(results: list[dict], path: Path) -> None:
    import csv

    fieldnames = [
        "question_id", "question", "difficulty_type", "answerability_label",
        "expected_source_page", "response_time_sec", "answer", "refused",
        "retrieval_relevance_auto", "answer_correctness", "citation_precision",
        "citation_recall", "faithfulness_score", "num_claims", "safe_refusal_auto",
        "task_completion_score", "quantity_score", "relevance_score", "notes",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow(r)


if __name__ == "__main__":
    questions = load_questions(QUESTIONS_PATH)
    if not questions:
        print(f"No questions found in {QUESTIONS_PATH}")
        sys.exit(1)

    results = []
    for i, q in enumerate(questions, start=1):
        print(f"[{i}/{len(questions)}] Running {q['question_id']}: {q['question']!r}")
        results.append(evaluate_question(q))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = RESULTS_DIR / f"{timestamp}_log.json"
    csv_path = RESULTS_DIR / f"{timestamp}_scoring.csv"
    summary_path = RESULTS_DIR / f"{timestamp}_summary.md"

    write_log(results, log_path)
    write_scoring_sheet(results, csv_path)

    summary = compute_summary(results)
    summary_report = format_summary_report(summary)
    summary_path.write_text(summary_report, encoding="utf-8")

    print()
    print(f"Full log (reproducibility record): {log_path}")
    print(f"Scoring sheet (open in Excel/Sheets): {csv_path}")
    print(f"Summary report: {summary_path}")
    print()
    print(summary_report)
