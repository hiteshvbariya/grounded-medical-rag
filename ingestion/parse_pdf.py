import json
import sys
from pathlib import Path

import fitz  # PyMuPDF, used only for the printed-page-number heuristic
from docling.document_converter import DocumentConverter
from docling_core.types.doc import DocItemLabel, TableItem

# Collapses Docling's ~20 fine-grained labels down to the 4 we track.
LABEL_MAP = {
    DocItemLabel.SECTION_HEADER: "heading",
    DocItemLabel.TITLE: "heading",
    DocItemLabel.TEXT: "text",
    DocItemLabel.PARAGRAPH: "text",
    DocItemLabel.LIST_ITEM: "list_item",
}


def extract_printed_page_numbers(pdf_path: Path) -> dict[int, int]:
    # Docling drops running headers/footers, so the printed page number
    # (which can differ from the PDF's own page index) has to be recovered
    # separately via PyMuPDF's raw text extraction.
    printed_numbers = {}
    with fitz.open(str(pdf_path)) as doc:
        for pdf_page_index, page in enumerate(doc, start=1):
            lines = [line.strip() for line in page.get_text().split("\n") if line.strip()]
            if lines and lines[0].isdigit():
                printed_numbers[pdf_page_index] = int(lines[0])
    return printed_numbers


def parse_pdf(pdf_path: Path) -> list[dict]:
    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    doc = result.document

    printed_page_numbers = extract_printed_page_numbers(pdf_path)

    blocks = []
    for item, _level in doc.iterate_items():
        page_number = item.prov[0].page_no if item.prov else None
        if page_number is None:
            continue

        if isinstance(item, TableItem):
            text = item.export_to_markdown(doc)  # preserves row/column structure
            block_type = "table"
        else:
            block_type = LABEL_MAP.get(item.label)
            if block_type is None:
                continue
            text = item.text.strip()

        if not text:
            continue

        printed_page_number = printed_page_numbers.get(page_number, page_number)

        blocks.append({
            "text": text,
            "page_number": page_number,
            "printed_page_number": printed_page_number,
            "block_type": block_type,
        })

    return blocks


def save_blocks(blocks: list[dict], pdf_path: Path, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{pdf_path.stem}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(blocks, f, indent=2, ensure_ascii=False)
    return out_path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python parse_pdf.py <path-to-pdf>")
        sys.exit(1)

    pdf_path = Path(sys.argv[1])
    blocks = parse_pdf(pdf_path)
    out_path = save_blocks(blocks, pdf_path, Path("data/processed"))

    print(f"Parsed {len(blocks)} blocks from {pdf_path.name}")
    print(f"Saved to {out_path}")
