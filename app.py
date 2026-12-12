import json
import sys
import traceback
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "ingestion"))
sys.path.insert(0, str(Path(__file__).parent / "generation"))

from chunker import chunk_document, infer_document_title
from generate_answer import PARENT_LOOKUP_PATH, generate_answer, generate_document_gist, generate_plain_language
from indexer import index_chunks
from parse_pdf import parse_pdf, save_blocks
from prompt_templates import extract_cited_pages

st.set_page_config(page_title="Complex Medical Document Assistant", page_icon="\U0001F48A")
st.title("Complex Medical Document Assistant")
st.caption(
    "Chat about a complex medical document - ask one question at a time. "
    "Answers are grounded ONLY in the document's own text, with page "
    "citations; the assistant will say so explicitly if the document doesn't "
    "contain the answer, rather than guessing."
)

# Persists across Streamlit reruns for this browser session (a plain variable would reset every rerun).
if "messages" not in st.session_state:
    st.session_state.messages = []

if "active_document_id" not in st.session_state:
    # Scopes retrieval to one document - defaults to the pre-indexed demo doc until a user
    # uploads their own, otherwise a second upload would blend into every future answer.
    st.session_state.active_document_id = None
    if PARENT_LOOKUP_PATH.exists():
        lookup = json.loads(PARENT_LOOKUP_PATH.read_text(encoding="utf-8"))
        if lookup:
            st.session_state.active_document_id = next(iter(lookup.values()))["document_id"]


def _render_excerpt_group(chunks: list[dict]) -> None:
    for i, chunk in enumerate(chunks, start=1):
        st.markdown(f"**Page {chunk['page_number']} - {chunk['section_title']}**")
        st.text(chunk["source_text"])
        if i < len(chunks):
            st.divider()


def render_source_excerpts(answer_text: str, context_chunks: list[dict]) -> None:
    # Split by whether the page is actually cited, so it's clear which excerpts the answer
    # draws from versus background context that wasn't used.
    if not context_chunks:
        return
    cited_pages = set(extract_cited_pages(answer_text))
    cited = [c for c in context_chunks if c["page_number"] in cited_pages]
    uncited = [c for c in context_chunks if c["page_number"] not in cited_pages]

    if cited:
        with st.expander(f"Source excerpts cited in this answer ({len(cited)})"):
            _render_excerpt_group(cited)
    if uncited:
        with st.expander(f"Retrieved but not directly cited ({len(uncited)})"):
            _render_excerpt_group(uncited)


GROUNDING_WELL_SUPPORTED_THRESHOLD = 0.8
GROUNDING_PARTIALLY_SUPPORTED_THRESHOLD = 0.5


def render_grounding_check(message: dict) -> None:
    # Surfaces generate_answer()'s faithfulness check, previously eval-only. Phrased as a claim
    # count rather than a bare percentage, so it's clear what was actually checked.
    num_claims = message.get("num_claims") or 0
    score = message.get("faithfulness_score")
    if not num_claims or score is None:
        return

    supported = sum(1 for c in message["claims"] if c["supported"])
    text = (
        f"Grounding check: {supported}/{num_claims} factual claims in this answer were "
        f"independently verified against the retrieved document text."
    )
    if score >= GROUNDING_WELL_SUPPORTED_THRESHOLD:
        st.success(text, icon="✅")
    elif score >= GROUNDING_PARTIALLY_SUPPORTED_THRESHOLD:
        st.info(text, icon="ℹ️")
    else:
        st.warning(f"{text} Please double-check this answer against the source excerpts below.", icon="⚠️")


def render_plain_language_section(message: dict, key_suffix: str) -> None:
    if message.get("refused"):
        return  # nothing to simplify for a refusal

    with st.expander("Explain in plain language"):
        # The expander body runs on every rerun regardless of expanded state, so the cache
        # check below is what keeps this on-demand rather than firing on every interaction.
        if message.get("plain_language"):
            st.write(message["plain_language"])
        elif st.button("Generate plain-language explanation", key=f"plain_lang_btn_{key_suffix}"):
            with st.spinner("Simplifying..."):
                message["plain_language"] = generate_plain_language(message["content"])
            st.rerun()


def render_assistant_reply(message: dict, key_suffix: str) -> None:
    if message["refused"]:
        st.warning(message["content"])  # visually distinct box for the refusal state
    else:
        st.write(message["content"])

    render_grounding_check(message)
    render_source_excerpts(message["content"], message["context_chunks"])
    render_plain_language_section(message, key_suffix)


with st.sidebar:
    st.subheader("Upload a document")
    st.caption(
        "A demo document is already indexed and ready to chat about below - "
        "upload a new PDF here only if you want to switch to another document."
    )
    if st.session_state.active_document_id:
        st.caption(f"Currently chatting with: **{infer_document_title(st.session_state.active_document_id)}**")

    uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
    if uploaded_file is not None and st.button("Process this document"):
        with st.spinner("Parsing PDF (runs Docling's layout model - can take a minute)..."):
            raw_pdfs_dir = Path("data/raw_pdfs")
            raw_pdfs_dir.mkdir(parents=True, exist_ok=True)
            pdf_path = raw_pdfs_dir / uploaded_file.name
            pdf_path.write_bytes(uploaded_file.getvalue())

            blocks = parse_pdf(pdf_path)
            save_blocks(blocks, pdf_path, Path("data/processed"))

        with st.spinner("Chunking into parent/child sections..."):
            document_id = pdf_path.stem
            document_title = infer_document_title(document_id)
            chunks = chunk_document(blocks, document_id, document_title)

            chunks_path = Path("data/processed") / f"{document_id}_chunks.json"
            chunks_path.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")

        with st.spinner("Summarizing the document..."):
            gist = generate_document_gist(chunks["parent_chunks"])

        with st.spinner("Embedding and indexing chunks (calls the GPU embedding model)..."):
            index_chunks(chunks_path)

        st.session_state.active_document_id = document_id

        st.success(
            f"Indexed {document_title!r} - {len(chunks['child_chunks'])} "
            f"searchable chunks added. Now chatting with this document only."
        )
        if gist:
            st.info(f"**About this document:** {gist}")
            st.caption("Automatically generated from the document's opening sections.")

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()

if not st.session_state.messages:
    # First-time guidance, shown only until the first question is asked.
    st.info(
        "**Try asking things like:**\n"
        "- Who should not take this medicine?\n"
        "- What is the recommended dose?\n"
        "- What should I do if I miss a dose or take too much?\n\n"
        "Ask one question per message - each one gets its own answer grounded in the document."
    )

for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message["role"] == "assistant":
            render_assistant_reply(message, key_suffix=str(i))
        else:
            st.write(message["content"])

if prompt := st.chat_input("Ask one question about the document..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]

        # Not streamed - streaming let a user watch a sentence appear then get silently removed
        # once citation attribution ran. Running the full pipeline first means what's shown is final.
        with st.spinner("Generating and verifying answer..."):
            try:
                result = generate_answer(prompt, history, document_id=st.session_state.active_document_id)
            except FileNotFoundError:
                st.error("No documents have been indexed yet. Upload a PDF in the sidebar first.")
                result = None
            except Exception:
                # Anything else would otherwise surface as a raw traceback in the browser.
                # Real traceback still goes to the server console for debugging.
                traceback.print_exc()
                st.error(
                    "Something went wrong while generating the answer. Please try asking "
                    "again - if this keeps happening, the model server may be unavailable."
                )
                result = None

        if result is not None:
            full_answer = result["answer"]
            refused = result["refused"]
            context_chunks = result["context_chunks"]

            if refused:
                st.warning(full_answer)
            else:
                st.write(full_answer)

            new_message = {
                "role": "assistant",
                "content": full_answer,
                "refused": refused,
                "context_chunks": context_chunks,
                "faithfulness_score": result["faithfulness_score"],
                "num_claims": result["num_claims"],
                "claims": result["claims"],
                "plain_language": None,
            }
            render_grounding_check(new_message)
            render_source_excerpts(full_answer, context_chunks)
            st.session_state.messages.append(new_message)
            render_plain_language_section(new_message, key_suffix=str(len(st.session_state.messages) - 1))
