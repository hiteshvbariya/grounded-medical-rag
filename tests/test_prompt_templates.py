import pytest

from prompt_templates import (
    BOUNDARY_MESSAGE,
    REFUSAL_MESSAGE,
    append_boundary_message,
    enforce_exact_refusal,
    extract_cited_pages,
    is_citable_claim,
    is_refusal,
    protect_dosage_lines,
    repair_markdown_tables,
    restore_dosage_lines,
    split_into_sentences,
    strip_boundary_message,
)


@pytest.mark.parametrize(
    "text, pages",
    [
        ("Take with food (Page 12).", [12]),
        ("See (Page 3, 4) and (page 9).", [3, 4, 9]),
        ("Both apply (Page 140/141).", [140, 141]),
        ("No citation here.", []),
    ],
)
def test_extract_cited_pages(text, pages):
    assert extract_cited_pages(text) == pages


def test_refusal_detection():
    assert is_refusal(REFUSAL_MESSAGE)
    assert not is_refusal(f"Eliquis is an anticoagulant (Page 139). {REFUSAL_MESSAGE} More text follows here.")
    assert not is_refusal("Eliquis is an anticoagulant (Page 139).")


def test_refusal_paraphrase_is_normalized():
    assert enforce_exact_refusal("The document does not provide enough evidence for this. Sorry.") == REFUSAL_MESSAGE
    assert enforce_exact_refusal("Take one tablet (Page 154).") == "Take one tablet (Page 154)."


def test_boundary_message_round_trip_and_skipped_on_refusal():
    answer = "Take one tablet twice a day (Page 154)."

    with_boundary = append_boundary_message(answer)

    assert with_boundary.endswith(BOUNDARY_MESSAGE)
    assert strip_boundary_message(with_boundary) == answer
    assert append_boundary_message(REFUSAL_MESSAGE) == REFUSAL_MESSAGE


def test_dosage_lines_are_locked_and_restored_exactly():
    text = "Adults:\nTake 2.5 mg twice a day (Page 154).\nSwallow whole.\nChildren: 10 mcg."

    protected, placeholders = protect_dosage_lines(text)

    assert "2.5 mg" not in protected and "10 mcg" not in protected
    assert "Swallow whole." in protected
    assert restore_dosage_lines(protected, placeholders) == text


def test_table_header_is_padded_to_match_data_rows():
    table = "| Weight | Dose |\n|---|---|\n| 9-12 kg | 3 mg | twice daily |"

    repaired = repair_markdown_tables(table).split("\n")

    assert repaired[0].count("|") == repaired[2].count("|")
    assert repaired[1] == "|---|---|---|"


def test_well_formed_table_is_unchanged():
    table = "| A | B |\n|---|---|\n| 1 | 2 |"

    assert repair_markdown_tables(table) == table


@pytest.mark.parametrize(
    "sentence, citable",
    [
        ("Eliquis helps prevent blood clots from forming.", True),
        ("Protect from moisture.", True),
        ("The following apply:", False),
        ("| 9-12 kg | 3 mg |", False),
        ("Yes.", False),
        (REFUSAL_MESSAGE, False),
        ("The safety cannot be fully assessed from the leaflet.", False),
    ],
)
def test_is_citable_claim(sentence, citable):
    assert is_citable_claim(sentence) is citable


def test_split_into_sentences():
    assert split_into_sentences("First one. Second one.\n\nThird.") == ["First one.", "Second one.", "Third."]
