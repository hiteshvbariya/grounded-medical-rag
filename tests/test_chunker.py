from chunker import (
    CHILD_MAX_TOKENS,
    chunk_document,
    estimate_tokens,
    group_into_sections,
    infer_document_title,
)


def _block(text, block_type="text", page=1):
    return {"text": text, "block_type": block_type, "printed_page_number": page}


def _words(n):
    return " ".join(["word"] * n)


def test_major_headings_start_new_sections_and_minor_ones_become_subsections():
    blocks = [
        _block("1. What Eliquis is", "heading"),
        _block("Intro text."),
        _block("Children", "heading"),
        _block("Child dosing text."),
        _block("2. Before you take Eliquis", "heading"),
        _block("Warnings."),
    ]

    sections = group_into_sections(blocks)

    assert [s["section_title"] for s in sections] == ["1. What Eliquis is", "2. Before you take Eliquis"]
    assert sections[0]["blocks"][0]["subsection_title"] is None
    assert sections[0]["blocks"][-1]["subsection_title"] == "Children"


def test_table_gets_its_own_chunk_even_when_too_large():
    big_table = _block("| a | b |\n" + _words(2000), "table", page=7)
    blocks = [_block("1. Dosing", "heading"), _block("Before."), big_table, _block("After.")]

    result = chunk_document(blocks, "doc", "Doc")
    table_children = [c for c in result["child_chunks"] if c["content_type"] == "table"]

    assert len(table_children) == 1
    assert table_children[0]["source_text"] == big_table["text"]
    assert table_children[0]["page_number"] == 7


def test_children_respect_size_limit_and_link_to_parent():
    blocks = [_block("1. Section", "heading")] + [_block(_words(100), page=p) for p in range(1, 8)]

    result = chunk_document(blocks, "doc", "Doc")
    parent_ids = {p["chunk_id"] for p in result["parent_chunks"]}

    assert len(result["child_chunks"]) > 1
    for child in result["child_chunks"]:
        assert child["parent_chunk_id"] in parent_ids
        assert child["document_id"] == "doc"
        assert estimate_tokens(child["source_text"]) <= CHILD_MAX_TOKENS


def test_chunk_page_is_first_block_page():
    blocks = [_block("1. Section", "heading"), _block("First.", page=139), _block("Second.", page=140)]

    result = chunk_document(blocks, "doc", "Doc")

    assert result["parent_chunks"][0]["page_number"] == 139


def test_infer_document_title():
    assert infer_document_title("eliquis-epar_product") == "Eliquis Epar Product"
