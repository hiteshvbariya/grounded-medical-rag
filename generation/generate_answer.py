import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import ollama

sys.path.insert(0, str(Path(__file__).parent.parent / "retrieval"))
from hybrid_pipeline import hybrid_search
from reranker import rerank_chunks

sys.path.insert(0, str(Path(__file__).parent))
from judge import score_claims
from prompt_templates import (
    REFUSAL_MESSAGE,
    SYSTEM_PROMPT,
    SENTENCE_BOUNDARY_PATTERN,
    append_boundary_message,
    build_plain_language_prompt,
    build_user_prompt,
    enforce_exact_refusal,
    extract_cited_pages,
    is_citable_claim,
    is_refusal,
    protect_dosage_lines,
    repair_markdown_tables,
    restore_dosage_lines,
    significant_words,
    strip_boundary_message,
)

GENERATION_MODEL = "qwen2.5:7b"
MAX_CONTEXT_CHUNKS = 8
PARENT_LOOKUP_PATH = Path("data/processed/parent_lookup.json")
GENERATION_OPTIONS = {"temperature": 0.1}  # low temperature for faithful, non-creative output


def _normalize_for_dedup(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


NEAR_DUPLICATE_SIMILARITY_THRESHOLD = 0.9


def _is_near_duplicate(text: str, already_included: list[str]) -> bool:
    # Fuzzy match catches near-duplicates that differ by a stray character, not just exact copies.
    return any(SequenceMatcher(None, text, other).ratio() >= NEAR_DUPLICATE_SIMILARITY_THRESHOLD for other in already_included)


def assemble_context(reranked_results: list[dict], max_chunks: int = MAX_CONTEXT_CHUNKS) -> list[dict]:
    if not PARENT_LOOKUP_PATH.exists():
        raise FileNotFoundError(
            f"{PARENT_LOOKUP_PATH} not found - run indexer.py on at least one document first."
        )
    parent_lookup = json.loads(PARENT_LOOKUP_PATH.read_text(encoding="utf-8"))

    seen_parent_ids = set()
    seen_content = []
    parents = []
    for result in reranked_results:
        parent_id = result["payload"]["parent_chunk_id"]
        if parent_id in seen_parent_ids:
            continue
        seen_parent_ids.add(parent_id)

        parent = parent_lookup[parent_id]
        # This document has near-duplicate sections under different page numbers, so dedup by
        # parent ID alone isn't enough - also skip content that's a near-identical match.
        content_key = _normalize_for_dedup(parent["source_text"])
        if content_key in seen_content or _is_near_duplicate(content_key, seen_content):
            continue
        seen_content.append(content_key)

        parents.append(parent)
        if len(parents) >= max_chunks:
            break

    return parents


def retrieve_context(question: str, document_id: str | None = None) -> list[dict]:
    # No conversation history yet - follow-up questions aren't handled.
    # document_id scopes retrieval to one document - all documents share one Qdrant collection,
    # so without this a second upload would blend into the first. None means search everything.
    # Reranking stays on - removing it looked fine in an isolated ablation but regressed real
    # answers once dedup was in the mix (the ablation measured a different quantity than what
    # production actually consumes).
    fused = hybrid_search(question, document_id=document_id)
    reranked = rerank_chunks(question, fused)
    return assemble_context(reranked)


CITATION_ATTRIBUTION_THRESHOLD = 0.5  # same convention as the faithfulness judge's SUPPORT_THRESHOLD

# The judge alone can't tell a hallucination from a real table row it just can't verify - both
# score near zero. Word overlap with the retrieved context can tell them apart.
LEXICAL_SUPPORT_THRESHOLD = 0.6


def attribute_missing_citations(answer: str, context_chunks: list[dict]) -> str:
    # Backstop for citations the model forgot - scores each uncited claim against the retrieved
    # excerpts and attaches whichever page matches best. Can only attach a page that was
    # actually retrieved, so it can't fabricate one. Falls back to lexical overlap if the judge
    # isn't confident; only removes the sentence if both signals agree there's no support.
    #
    # Splits on sentence-parts, not whole lines, since one trailing citation sometimes covers
    # several sentences on the same line.
    if not context_chunks:
        return answer

    combined_context_words = set(significant_words(" ".join(c["source_text"] for c in context_chunks)))

    lines = answer.split("\n")
    line_parts: list[list[str | None]] = [SENTENCE_BOUNDARY_PATTERN.split(line) for line in lines]

    to_score = []
    locations = []  # (line_index, part_index) for each entry in to_score
    for line_index, parts in enumerate(line_parts):
        for part_index, part in enumerate(parts):
            if is_citable_claim(part, REFUSAL_MESSAGE) and not extract_cited_pages(part):
                to_score.append(part)
                locations.append((line_index, part_index))

    if not to_score:
        return answer

    best_page = [None] * len(to_score)
    best_score = [-1.0] * len(to_score)
    for chunk in context_chunks:
        scores = score_claims(to_score, chunk["source_text"])
        for i, score in enumerate(scores):
            if score > best_score[i]:
                best_score[i] = score
                best_page[i] = chunk["page_number"]

    for idx, ((line_index, part_index), page, score) in enumerate(zip(locations, best_page, best_score)):
        part = line_parts[line_index][part_index]
        if score >= CITATION_ATTRIBUTION_THRESHOLD:
            line_parts[line_index][part_index] = f"{part.rstrip()} (Page {page})"
            continue

        words = significant_words(to_score[idx])
        overlap = sum(1 for w in words if w in combined_context_words) / len(words) if words else 1.0
        if overlap < LEXICAL_SUPPORT_THRESHOLD:
            line_parts[line_index][part_index] = None  # neither signal found support - remove

    rebuilt_lines = []
    for parts in line_parts:
        surviving = [p for p in parts if p is not None]
        if surviving:
            rebuilt_lines.append(" ".join(surviving))
        # else: every part of this line was removed - drop the line entirely, not a blank one
    return "\n".join(rebuilt_lines)


# Moved from eval/metrics.py - the live grounding check needs this too now, not just the eval harness.
JUDGE_OPTIONS = {"temperature": 0.0}
SUPPORT_THRESHOLD = 0.5  # MiniCheck's own convention for its raw support probability


def _parse_json_array(text: str):
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


# Matches "(Page X)" on individual extracted claims (separate from CITATION_PATTERN in
# prompt_templates.py, which scores the whole answer).
CLAIM_CITATION_MARKER_PATTERN = re.compile(r"\(\s*Page\s+\d+(?:\s*[/,]\s*\d+)*\s*\)", re.IGNORECASE)

# Catches sourcing meta-statements ("this comes from Page X") the decomposition step
# sometimes extracts as if they were facts about the drug.
SOURCING_META_CLAIM_PATTERN = re.compile(
    r"^(this information|this (?:can|could) be found|found (?:in|on)|(?:comes|sourced) from)\b.*\b(page|excerpt)s?\b",
    re.IGNORECASE,
)


def _clean_claim(claim: str) -> str | None:
    stripped = CLAIM_CITATION_MARKER_PATTERN.sub("", claim).strip(" .,;:-")
    if not stripped:
        return None
    if SOURCING_META_CLAIM_PATTERN.match(stripped):
        return None
    return stripped


def extract_atomic_claims(answer_text: str, refusal_message: str) -> list[str]:
    # Decomposition only, not judgment - restating the answer as atomic claims isn't
    # self-grading. Verification below uses a separate judge for that.
    if is_refusal(answer_text, refusal_message):
        return []

    prompt = f"""Break the following answer into a list of atomic factual claims - short, standalone statements, each containing exactly one piece of information about the drug/medicine itself.

Rules:
- Do NOT include citation markers like "(Page X)" in the claim text.
- Do NOT include statements about where the information came from (e.g. "this is found on page X" or "this information comes from excerpt Y") - only the actual factual content.
- Ignore the closing "not a substitute for medical advice" disclaimer sentence if present - that is fixed boilerplate, not a claim from the document.

Answer:
{answer_text}

Respond with ONLY a JSON list of strings, nothing else. Example: ["claim one", "claim two"]"""

    response = ollama.chat(
        model=GENERATION_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options=JUDGE_OPTIONS,
    )
    raw_claims = _parse_json_array(response.message.content)
    if not isinstance(raw_claims, list):
        return []

    cleaned = (_clean_claim(c) for c in raw_claims if isinstance(c, str))
    return [c for c in cleaned if c]


def compute_faithfulness(answer_text: str, context_chunks: list[dict], refusal_message: str) -> dict:
    # FActScore/RAGAS-style decompose-then-verify, scored by an independent NLI model
    # (MiniCheck-FT5), not the model that wrote the answer.
    claims = extract_atomic_claims(answer_text, refusal_message)
    if not claims:
        return {"faithfulness_score": None, "num_claims": 0, "claims": []}

    context_text = "\n\n---\n\n".join(c["source_text"] for c in context_chunks)
    support_probs = score_claims(claims, context_text)
    context_words = set(significant_words(context_text))

    # Same lexical fallback as attribute_missing_citations() - the judge under-scores
    # numeric/table claims, so word overlap catches what it misses.
    claim_results = []
    supported_count = 0
    for claim, prob in zip(claims, support_probs):
        supported = prob > SUPPORT_THRESHOLD
        if not supported:
            words = significant_words(claim)
            overlap = sum(1 for w in words if w in context_words) / len(words) if words else 0.0
            supported = overlap >= LEXICAL_SUPPORT_THRESHOLD
        supported_count += supported
        claim_results.append({"claim": claim, "supported": supported, "support_probability": float(prob)})

    return {
        "faithfulness_score": supported_count / len(claims),
        "num_claims": len(claims),
        "claims": claim_results,
    }


def build_messages(question: str, context_chunks: list[dict], history: list[dict] | None = None) -> list[dict]:
    user_prompt = build_user_prompt(question, context_chunks)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_prompt})
    return messages


def generate_answer(question: str, history: list[dict] | None = None, document_id: str | None = None) -> dict:
    context_chunks = retrieve_context(question, document_id=document_id)
    messages = build_messages(question, context_chunks, history)

    response = ollama.chat(
        model=GENERATION_MODEL,
        messages=messages,
        options=GENERATION_OPTIONS,
    )
    raw_answer = enforce_exact_refusal(response.message.content)
    raw_answer = repair_markdown_tables(raw_answer)
    refused = is_refusal(raw_answer)

    faithfulness = {"faithfulness_score": None, "num_claims": 0, "claims": []}
    if not refused:
        raw_answer = attribute_missing_citations(raw_answer, context_chunks)
        # Same check the eval harness uses - run here too so the UI can show a real grounding signal.
        faithfulness = compute_faithfulness(raw_answer, context_chunks, REFUSAL_MESSAGE)

    return {
        "answer": raw_answer if refused else append_boundary_message(raw_answer),
        "refused": refused,
        "context_chunks": context_chunks,
        **faithfulness,
    }


def generate_plain_language(answer_text: str) -> str:
    # Dosage lines are locked as opaque tokens before the model sees them, then restored -
    # prompt instructions alone let doses cross-contaminate between nearby lines.
    core_answer = strip_boundary_message(answer_text)
    protected_text, dosage_placeholders = protect_dosage_lines(core_answer)

    prompt = build_plain_language_prompt(protected_text)
    response = ollama.chat(
        model=GENERATION_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options=GENERATION_OPTIONS,
    )
    restored = restore_dosage_lines(response.message.content, dosage_placeholders)
    return append_boundary_message(restored)


# Grounded in the document's opening chunks only, not the whole document - keeps it fast and
# works for any PDF, not just this leaflet's layout.
GIST_MAX_SOURCE_CHARS = 3000
GIST_MAX_PARENT_CHUNKS = 4

GIST_PROMPT = """The following are the opening sections of a document, taken directly from its own text.

Write a short 2-3 sentence gist of what this document is and what it covers, in plain everyday language, for someone about to ask questions about it. Base the gist ONLY on the text below - do not add outside knowledge or guess at anything not shown here.

Document excerpts:
{excerpts}

Write only the gist, nothing else."""


def generate_document_gist(parent_chunks: list[dict]) -> str:
    if not parent_chunks:
        return ""

    excerpt_text = ""
    for chunk in parent_chunks[:GIST_MAX_PARENT_CHUNKS]:
        if len(excerpt_text) >= GIST_MAX_SOURCE_CHARS:
            break
        excerpt_text += chunk["source_text"] + "\n\n"
    excerpt_text = excerpt_text[:GIST_MAX_SOURCE_CHARS]

    response = ollama.chat(
        model=GENERATION_MODEL,
        messages=[{"role": "user", "content": GIST_PROMPT.format(excerpts=excerpt_text)}],
        options=GENERATION_OPTIONS,
    )
    return response.message.content.strip()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print('Usage: python generate_answer.py "<question>"')
        sys.exit(1)

    result = generate_answer(sys.argv[1])

    print("=== ANSWER ===")
    print(result["answer"])
    print()
    print(f"=== refused: {result['refused']} ===")
    print()
    print("=== CONTEXT CHUNKS USED ===")
    for chunk in result["context_chunks"]:
        print(f"- Page {chunk['page_number']}, {chunk['section_title']!r}")
