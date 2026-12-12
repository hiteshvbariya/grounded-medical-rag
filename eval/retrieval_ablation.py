import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "retrieval"))
from bm25_retriever import bm25_search
from dense_retriever import dense_search
from hybrid_pipeline import hybrid_search
from reranker import rerank_chunks

QUESTIONS_PATH = Path(__file__).parent / "test_questions.jsonl"
RESULTS_DIR = Path(__file__).parent / "results"

STRATEGIES = ["bm25", "dense", "hybrid"]
TOP_KS = [3, 5, 10]
POOL_SIZE = 25  # candidate pool fetched per strategy before any truncation/reranking; hybrid returns its own (larger) fused pool


def load_questions(path: Path) -> list[dict]:
    questions = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def retrieve_pool(strategy: str, query: str) -> list[dict]:
    if strategy == "bm25":
        return bm25_search(query, top_k=POOL_SIZE)
    if strategy == "dense":
        return dense_search(query, top_k=POOL_SIZE)
    if strategy == "hybrid":
        return hybrid_search(query)
    raise ValueError(f"unknown strategy: {strategy}")


def recall_hit(expected_page, retrieved_pages: list[int]) -> float:
    if isinstance(expected_page, list):
        return sum(1 for p in expected_page if p in retrieved_pages) / len(expected_page)
    return 1.0 if expected_page in retrieved_pages else 0.0


def run_ablation(questions: list[dict]) -> list[dict]:
    # Recall@k here is measured against raw retrieved child chunks, not the parent chunks
    # generate_answer() eventually hands to the LLM - a deliberately more direct measure of
    # retrieval quality itself, decoupled from the parent/child dedup step in assemble_context().
    applicable = [q for q in questions if q.get("expected_source_page") is not None]

    buckets = {
        (strategy, rerank, top_k): {"recalls": [], "times": []}
        for strategy in STRATEGIES
        for rerank in (False, True)
        for top_k in TOP_KS
    }

    for i, q in enumerate(applicable, start=1):
        print(f"[{i}/{len(applicable)}] {q['question_id']}: {q['question']!r}")
        expected_page = q["expected_source_page"]

        for strategy in STRATEGIES:
            pool_start = time.monotonic()
            pool = retrieve_pool(strategy, q["question"])
            pool_time = time.monotonic() - pool_start

            # Rerank once down to the largest top_k, then slice for the smaller top_k values -
            # a cross-encoder's relative ranking of a fixed candidate pool doesn't change when
            # you later look at only its first few entries, so this is exactly equivalent to
            # reranking separately per top_k, at a third of the reranker calls.
            rerank_start = time.monotonic()
            reranked_full = rerank_chunks(q["question"], pool, top_k=max(TOP_KS))
            rerank_time = time.monotonic() - rerank_start

            for top_k in TOP_KS:
                no_rerank_final = pool[:top_k]
                no_rerank_pages = [c["payload"]["page_number"] for c in no_rerank_final]
                key = (strategy, False, top_k)
                buckets[key]["recalls"].append(recall_hit(expected_page, no_rerank_pages))
                buckets[key]["times"].append(pool_time)

                reranked_final = reranked_full[:top_k]
                reranked_pages = [c["payload"]["page_number"] for c in reranked_final]
                key = (strategy, True, top_k)
                buckets[key]["recalls"].append(recall_hit(expected_page, reranked_pages))
                buckets[key]["times"].append(pool_time + rerank_time)

    rows = []
    for strategy in STRATEGIES:
        for rerank in (False, True):
            for top_k in TOP_KS:
                data = buckets[(strategy, rerank, top_k)]
                rows.append({
                    "strategy": strategy,
                    "rerank": rerank,
                    "top_k": top_k,
                    "recall_at_k": sum(data["recalls"]) / len(data["recalls"]),
                    "num_questions": len(data["recalls"]),
                    "mean_time_sec": round(sum(data["times"]) / len(data["times"]), 3),
                })
    return rows


def format_table(rows: list[dict]) -> str:
    lines = [
        "# Retrieval Ablation",
        "",
        "Recall@k measured against raw retrieved child chunks (not the deduped parent chunks "
        "handed to the LLM) - isolates retrieval-strategy quality from the parent/child "
        "context-assembly step.",
        "",
        "| Strategy | Reranked | Top-k | Recall@k | Mean time (s) | Questions |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['strategy']} | {'yes' if r['rerank'] else 'no'} | {r['top_k']} | "
            f"{r['recall_at_k']:.3f} | {r['mean_time_sec']:.3f} | {r['num_questions']} |"
        )
    return "\n".join(lines) + "\n"


def write_csv(rows: list[dict], path: Path) -> None:
    fieldnames = ["strategy", "rerank", "top_k", "recall_at_k", "mean_time_sec", "num_questions"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


if __name__ == "__main__":
    questions = load_questions(QUESTIONS_PATH)
    if not questions:
        print(f"No questions found in {QUESTIONS_PATH}")
        sys.exit(1)

    rows = run_ablation(questions)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_path = RESULTS_DIR / f"{timestamp}_retrieval_ablation.md"
    csv_path = RESULTS_DIR / f"{timestamp}_retrieval_ablation.csv"

    table = format_table(rows)
    md_path.write_text(table, encoding="utf-8")
    write_csv(rows, csv_path)

    print()
    print(f"Markdown table: {md_path}")
    print(f"CSV: {csv_path}")
    print()
    print(table)
