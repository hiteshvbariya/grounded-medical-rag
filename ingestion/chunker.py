import json
import re
import sys
from pathlib import Path

CHILD_MIN_TOKENS = 150
CHILD_MAX_TOKENS = 300
PARENT_MIN_TOKENS = 700
PARENT_MAX_TOKENS = 1200

# Major sections in this leaflet start with an enumerator + period (e.g. "1. What Eliquis is..."); minor headings don't.
MAJOR_SECTION_PATTERN = re.compile(r"^([0-9]+|[A-Z])\.\s")


def estimate_tokens(text: str) -> int:
    # Approximation (~1.3 tokens/word) is fine here - only used for chunk-size bucketing, not billing.
    return int(len(text.split()) * 1.3)


def group_into_sections(blocks: list[dict]) -> list[dict]:
    sections = []
    current_section = {"section_title": None, "blocks": []}
    current_subsection_title = None

    for block in blocks:
        if block["block_type"] == "heading":
            if MAJOR_SECTION_PATTERN.match(block["text"]):
                if current_section["blocks"]:
                    sections.append(current_section)
                current_section = {"section_title": block["text"], "blocks": []}
                current_subsection_title = None
                continue
            else:
                current_subsection_title = block["text"]

        current_section["blocks"].append({
            **block,
            "subsection_title": current_subsection_title,
        })

    if current_section["blocks"]:
        sections.append(current_section)

    return sections


def _pack_blocks_into_chunks(blocks: list[dict], max_tokens: int) -> list[list[dict]]:
    chunks: list[list[dict]] = []
    current_chunk: list[dict] = []
    current_tokens = 0

    for block in blocks:
        block_tokens = estimate_tokens(block["text"])

        if block["block_type"] == "table":
            # Tables always get their own chunk - never split or merged, even if that exceeds max_tokens.
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = []
                current_tokens = 0
            chunks.append([block])
            continue

        if current_chunk and current_tokens + block_tokens > max_tokens:
            chunks.append(current_chunk)
            current_chunk = []
            current_tokens = 0

        current_chunk.append(block)
        current_tokens += block_tokens

    if current_chunk:
        chunks.append(current_chunk)

    return chunks


def chunk_document(blocks: list[dict], document_id: str, document_title: str) -> dict:
    sections = group_into_sections(blocks)

    parent_chunks = []
    child_chunks = []

    for section in sections:
        parent_groups = _pack_blocks_into_chunks(section["blocks"], PARENT_MAX_TOKENS)

        for parent_blocks in parent_groups:
            parent_id = f"{document_id}_parent_{len(parent_chunks)}"
            parent_page = parent_blocks[0]["printed_page_number"]
            parent_text = "\n\n".join(b["text"] for b in parent_blocks)

            parent_chunks.append({
                "chunk_id": parent_id,
                "document_id": document_id,
                "document_title": document_title,
                "section_title": section["section_title"],
                "subsection_title": parent_blocks[0].get("subsection_title"),
                "page_number": parent_page,
                "content_type": "table" if len(parent_blocks) == 1 and parent_blocks[0]["block_type"] == "table" else "text",
                "source_text": parent_text,
            })

            child_groups = _pack_blocks_into_chunks(parent_blocks, CHILD_MAX_TOKENS)

            for child_blocks in child_groups:
                child_id = f"{document_id}_child_{len(child_chunks)}"
                child_page = child_blocks[0]["printed_page_number"]
                child_text = "\n\n".join(b["text"] for b in child_blocks)

                child_chunks.append({
                    "chunk_id": child_id,
                    "parent_chunk_id": parent_id,
                    "document_id": document_id,
                    "document_title": document_title,
                    "section_title": section["section_title"],
                    "subsection_title": child_blocks[0].get("subsection_title"),
                    "page_number": child_page,
                    "content_type": "table" if len(child_blocks) == 1 and child_blocks[0]["block_type"] == "table" else "text",
                    "source_text": child_text,
                })

    return {"parent_chunks": parent_chunks, "child_chunks": child_chunks}


def infer_document_title(pdf_filename_stem: str) -> str:
    # Derived from the filename, not document headings - more robust than guessing which heading is the title.
    words = pdf_filename_stem.replace("-", " ").replace("_", " ").split()
    return " ".join(word.capitalize() for word in words)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python chunker.py <path-to-parsed-json>")
        sys.exit(1)

    parsed_path = Path(sys.argv[1])
    blocks = json.loads(parsed_path.read_text(encoding="utf-8"))

    document_id = parsed_path.stem
    document_title = infer_document_title(parsed_path.stem)

    result = chunk_document(blocks, document_id, document_title)

    out_path = parsed_path.parent / f"{parsed_path.stem}_chunks.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"Document: {document_title!r}")
    print(f"Parent chunks: {len(result['parent_chunks'])}")
    print(f"Child chunks: {len(result['child_chunks'])}")
    print(f"Saved to {out_path}")
