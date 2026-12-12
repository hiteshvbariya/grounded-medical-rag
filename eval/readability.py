import json
import sys
import time
from datetime import datetime
from pathlib import Path

import textstat

sys.path.insert(0, str(Path(__file__).parent.parent / "generation"))
from generate_answer import generate_answer, generate_plain_language
from prompt_templates import strip_boundary_message

sys.path.insert(0, str(Path(__file__).parent))
from run_evaluation import QUESTIONS_PATH, load_questions

RESULTS_DIR = Path(__file__).parent / "results"


def readability_scores(text: str) -> dict:
    # SMOG and Flesch-Kincaid grade level - both estimate the years of education needed to
    # understand a text, so a lower score means easier to read. Same pair used in the JMIR
    # clinical-guidelines pipeline paper (Jones, Torgbi & Tayyar Madabushi, 2026) for exactly
    # this "did the simplification pass actually simplify" question.
    return {
        "smog": textstat.smog_index(text),
        "flesch_kincaid": textstat.flesch_kincaid_grade(text),
    }


def evaluate_readability(q: dict) -> dict | None:
    result = generate_answer(q["question"])
    if result["refused"]:
        return None  # nothing to simplify for a refusal

    pass1_text = strip_boundary_message(result["answer"])
    pass2_text = strip_boundary_message(generate_plain_language(result["answer"]))

    pass1_scores = readability_scores(pass1_text)
    pass2_scores = readability_scores(pass2_text)

    return {
        "question_id": q["question_id"],
        "question": q["question"],
        "pass1_smog": pass1_scores["smog"],
        "pass2_smog": pass2_scores["smog"],
        "smog_delta": pass2_scores["smog"] - pass1_scores["smog"],
        "pass1_flesch_kincaid": pass1_scores["flesch_kincaid"],
        "pass2_flesch_kincaid": pass2_scores["flesch_kincaid"],
        "flesch_kincaid_delta": pass2_scores["flesch_kincaid"] - pass1_scores["flesch_kincaid"],
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def format_summary(rows: list[dict]) -> str:
    lines = [
        "# Plain-Language Readability Comparison",
        "",
        "SMOG and Flesch-Kincaid grade level - lower means easier to read. Negative delta "
        "means the plain-language pass (Pass 2) reduced the reading grade versus the "
        "primary answer (Pass 1), i.e. it actually simplified the text.",
        "",
        "| Question | Pass-1 SMOG | Pass-2 SMOG | Δ SMOG | Pass-1 F-K | Pass-2 F-K | Δ F-K |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['question_id']} | {r['pass1_smog']:.1f} | {r['pass2_smog']:.1f} | "
            f"{r['smog_delta']:+.1f} | {r['pass1_flesch_kincaid']:.1f} | "
            f"{r['pass2_flesch_kincaid']:.1f} | {r['flesch_kincaid_delta']:+.1f} |"
        )

    mean_smog_delta = _mean([r["smog_delta"] for r in rows])
    mean_fk_delta = _mean([r["flesch_kincaid_delta"] for r in rows])
    lines += [
        "",
        f"Mean SMOG delta: {mean_smog_delta:+.2f}",
        f"Mean Flesch-Kincaid delta: {mean_fk_delta:+.2f}",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    questions = load_questions(QUESTIONS_PATH)
    if not questions:
        print(f"No questions found in {QUESTIONS_PATH}")
        sys.exit(1)

    rows = []
    for i, q in enumerate(questions, start=1):
        print(f"[{i}/{len(questions)}] Running {q['question_id']}: {q['question']!r}")
        row = evaluate_readability(q)
        if row is None:
            print("  (refused - skipped)")
            continue
        rows.append(row)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = RESULTS_DIR / f"{timestamp}_readability.json"
    md_path = RESULTS_DIR / f"{timestamp}_readability.md"

    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = format_summary(rows)
    md_path.write_text(summary, encoding="utf-8")

    print()
    print(f"Full log: {json_path}")
    print(f"Summary: {md_path}")
    print()
    print(summary)
