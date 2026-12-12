import re

# Refusal wording kept exact/verbatim so downstream code can detect it.
REFUSAL_MESSAGE = "The uploaded document does not provide enough evidence for this."

# NFR4 - every non-refusal answer must close with this. Appended in code (see
# append_boundary_message) rather than asked of the LLM - having the model produce it as a
# 7th system-prompt rule measurably hurt Citation Recall (0.365 -> 0.265) for no benefit.
BOUNDARY_MESSAGE = (
    "This information is from the document only and is not a substitute for medical "
    "advice - consult your doctor or pharmacist for guidance specific to you."
)

SYSTEM_PROMPT = f"""You are a medical information assistant that answers questions using ONLY the excerpts provided below, taken directly from a drug's official package leaflet.

Strict rules - follow ALL of them:
1. Answer ONLY using information present in the excerpts below. Do not use any outside medical knowledge, even if you believe you know the answer.
2. If the excerpts do not contain enough information to answer the question, respond with EXACTLY this sentence and nothing else: "{REFUSAL_MESSAGE}"
3. Every factual claim you make must be followed by a citation in the form (Page X), using the page number given with the excerpt it came from.
4. Quote dosage amounts, numbers, and units EXACTLY as written in the excerpts. Never round, convert, or paraphrase a number (e.g. if an excerpt says "5 mg", write "5 mg" - not "five milligrams" or "approximately 5mg").
5. Do not guess, infer, or fill gaps with general knowledge, even for information that seems obvious or commonly known.
6. If only PART of the question is answered by the excerpts, answer the part you can (with citations) and explicitly state which part could not be answered from the document. Do NOT add this statement if the excerpts already fully answer the question. Once you have said a part is not covered by the excerpts, STOP there for that part - do not follow it with "however" or similar and then add outside/general knowledge to fill the gap, even if it seems helpful, obvious, or commonly known.

Remember: it is better to say the document does not provide enough evidence than to guess."""
# A 7th rule nudging table formatting for dosing data was tried and reverted - it made two
# unrelated questions start refusing consistently. Table vs. list is left to the model's own
# choice; repair_markdown_tables() below fixes the rendering either way.


def append_boundary_message(answer: str) -> str:
    if is_refusal(answer):
        return answer
    return f"{answer}\n\n{BOUNDARY_MESSAGE}"


def strip_boundary_message(answer: str) -> str:
    suffix = f"\n\n{BOUNDARY_MESSAGE}"
    return answer[: -len(suffix)] if answer.endswith(suffix) else answer


# Matches an explicit dosage number (5 mg, 2.5mg, 10 mcg, ...). Locks these lines against
# rewriting entirely - prompt wording alone let the model cross-contaminate one dose's
# structure into a different dose nearby.
DOSAGE_LINE_PATTERN = re.compile(r"\d+(?:\.\d+)?\s*(?:mg|mcg|g)\b", re.IGNORECASE)


def protect_dosage_lines(text: str) -> tuple[str, dict[str, str]]:
    placeholders: dict[str, str] = {}
    new_lines = []
    for line in text.split("\n"):
        if DOSAGE_LINE_PATTERN.search(line):
            token = f"[[DOSE_{len(placeholders) + 1}]]"
            placeholders[token] = line
            new_lines.append(token)
        else:
            new_lines.append(line)
    return "\n".join(new_lines), placeholders


def restore_dosage_lines(text: str, placeholders: dict[str, str]) -> str:
    for token, original_line in placeholders.items():
        text = text.replace(token, original_line)
    return text


# Deliberately short - dosage exactness is already guaranteed by protect_dosage_lines, so
# this only needs to cover leaving those tokens alone plus the lower-stakes rules.
PLAIN_LANGUAGE_PROMPT = """Rewrite the following answer in plain, everyday language that someone without medical training can easily understand.

The text may contain tokens like [[DOSE_1]] - these are placeholders for exact dosage information that has already been locked in place. Copy every such token EXACTLY as it appears, on its own line, completely unchanged - do not remove, reword, translate, or explain it. It will be automatically replaced afterward.

Rules:
1. Keep every other number, unit, and citation (Page X) exactly as written - never round or convert them.
2. Do not add any new information, facts, or advice beyond what is in the text below.
3. Explain medical/technical terms in simple words, without changing what is actually being said.

Write only the simplified rewrite, nothing else."""


def build_plain_language_prompt(core_answer_text: str) -> str:
    return f"{PLAIN_LANGUAGE_PROMPT}\n\nText to rewrite:\n{core_answer_text}"


def is_refusal(answer: str, refusal_message: str = REFUSAL_MESSAGE) -> bool:
    # A real refusal is (close to) just the refusal sentence, not an answer that merely
    # mentions it in passing.
    if refusal_message not in answer:
        return False
    return len(answer.strip()) <= len(refusal_message) * 1.5


# Rule 2 asks for the refusal sentence "and nothing else," but the model sometimes opens with
# a refusal-style sentence and keeps going anyway. Matches both the exact wording and a
# near-paraphrase that drops "uploaded."
REFUSAL_OPENER_PATTERN = re.compile(
    r"^\s*the\s+(?:uploaded\s+)?document\s+does\s+not\s+provide\s+enough\s+evidence\s+for\s+this\.?\s*",
    re.IGNORECASE,
)


def enforce_exact_refusal(answer: str, refusal_message: str = REFUSAL_MESSAGE) -> str:
    # Normalizes any matched refusal-style opener to the canonical sentence, even a paraphrase
    # with nothing else after it - otherwise is_refusal() below wouldn't recognize it.
    stripped = answer.strip()
    if REFUSAL_OPENER_PATTERN.match(stripped):
        return refusal_message
    return answer


# Matches a markdown table's delimiter row (e.g. "|---|:---:|---|") - a pipe-delimited row of
# only dashes, colons, and whitespace.
TABLE_DELIMITER_PATTERN = re.compile(r"^\s*\|[\s:|-]+\|\s*$")


def _table_column_count(line: str) -> int:
    parts = line.strip().split("|")
    if parts and parts[0] == "":
        parts = parts[1:]
    if parts and parts[-1] == "":
        parts = parts[:-1]
    return len(parts)


def _pad_row_to_width(line: str, target: int) -> str:
    parts = line.strip().split("|")
    if parts and parts[0] == "":
        parts = parts[1:]
    if parts and parts[-1] == "":
        parts = parts[:-1]
    parts += [""] * (target - len(parts))
    return "|" + "|".join(parts) + "|"


def repair_markdown_tables(text: str) -> str:
    # The model sometimes collapses a source table's spanning header into fewer columns than
    # its own data rows use. A delimiter row whose column count doesn't match its data rows
    # makes most markdown renderers silently drop the mismatched columns instead of showing an
    # error, so this normalizes the column count after the fact.
    lines = text.split("\n")
    i = 1
    while i < len(lines) - 1:
        if not TABLE_DELIMITER_PATTERN.match(lines[i]):
            i += 1
            continue

        header_idx = i - 1
        data_end = i + 1
        while data_end < len(lines) and lines[data_end].strip().startswith("|"):
            data_end += 1

        widths = [_table_column_count(lines[header_idx])]
        widths += [_table_column_count(lines[k]) for k in range(i + 1, data_end)]
        target = max(widths)

        if _table_column_count(lines[header_idx]) != target:
            lines[header_idx] = _pad_row_to_width(lines[header_idx], target)
        if _table_column_count(lines[i]) != target:
            lines[i] = "|" + "|".join(["---"] * target) + "|"

        i = data_end
    return "\n".join(lines)


# Shared citation-detection utilities - used by both eval/metrics.py and the citation-attribution
# backstop in generate_answer.py, so "what counts as a claim needing a citation" can't drift.
CITATION_PATTERN = re.compile(r"Page\s+(\d+(?:\s*[/,]\s*\d+)*)", re.IGNORECASE)
SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

# A sentence ending in a colon introduces what follows (a list, a set of conditions) rather
# than being a standalone claim itself - the actual factual content is in the items below it.
LIST_HEADER_PATTERN = re.compile(r":\s*$")

# The model reflecting on its own ability to answer rather than stating a fact - nothing in
# the source to cite for "I cannot fully assess its safety."
EPISTEMIC_HEDGE_PATTERN = re.compile(
    r"\b(cannot be (?:definitively |fully |completely )?(?:determined|assessed|confirmed)\b|"
    r"cannot (?:fully|definitively|completely) (?:assess|determine|confirm)\b|"
    r"does not provide a (?:comprehensive|clear|complete)\b|"
    r"based solely on the information (?:given|provided)\b)",
    re.IGNORECASE,
)

# A markdown table row isn't a standalone claim needing its own inline citation - attaching
# "(Page X)" after its trailing pipe corrupts the column structure. The table is already
# grounded by its source excerpt shown in the UI.
TABLE_ROW_PATTERN = re.compile(r"^\s*\|")


def extract_cited_pages(text: str) -> list[int]:
    pages = []
    for match in CITATION_PATTERN.finditer(text):
        for num_str in re.split(r"[/,\s]+", match.group(1).strip()):
            if num_str.isdigit():
                pages.append(int(num_str))
    return pages


def split_into_sentences(text: str) -> list[str]:
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    sentences = []
    for line in lines:
        parts = SENTENCE_BOUNDARY_PATTERN.split(line)
        sentences.extend(p.strip() for p in parts if p.strip())
    return sentences


def is_citable_claim(sentence: str, refusal_message: str = REFUSAL_MESSAGE) -> bool:
    if refusal_message in sentence or BOUNDARY_MESSAGE in sentence:
        return False
    if TABLE_ROW_PATTERN.match(sentence):
        return False
    if len(sentence.split()) <= 2:
        # <=3 was tried first, but hid a genuine 3-word claim ("Protect from moisture.") from
        # both citation-recall scoring and the citation-attribution backstop.
        return False
    if LIST_HEADER_PATTERN.search(sentence):
        return False
    if EPISTEMIC_HEDGE_PATTERN.search(sentence):
        return False
    return True


def normalize_word(word: str) -> str:
    # Not real stemming, just enough to stop trivial word-form mismatches (blocks/blocking).
    for suffix in ("ing", "ies", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) > 2:
            return word[: -len(suffix)]
    return word


# A real stopword list, not a length cutoff - a length filter silently dropped "mg"/"kg" and
# dosage numbers like "5"/"10", exactly the content that matters most here.
STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "is", "are", "be", "this",
    "that", "and", "or", "for", "with", "from", "as", "at", "it", "its",
    "by", "if", "not", "can", "may", "should", "you", "your", "which",
}


def significant_words(text: str) -> list[str]:
    return [normalize_word(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def build_context_block(chunks: list[dict]) -> str:
    if not chunks:
        return "(No excerpts were retrieved.)"

    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"Excerpt {i} - Page {chunk['page_number']}, Section: {chunk['section_title']}"
        if chunk.get("subsection_title"):
            header += f" / {chunk['subsection_title']}"
        blocks.append(f"{header}\n{chunk['source_text']}")

    return "\n\n---\n\n".join(blocks)


def build_user_prompt(question: str, chunks: list[dict]) -> str:
    context_block = build_context_block(chunks)
    return f"""Excerpts from the document:

{context_block}

---

Question: {question}"""
