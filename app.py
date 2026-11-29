"""Refined Streamlit UI for the Basic RAG Tutor Chatbot."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from rag import TutorVectorStore
from tutor import (
    SESSION_STAGES,
    STUDY_GOAL_TEMPLATES,
    SUBJECT_PROFILES,
    TutorConfig,
    generate_tutor_reply,
)

DEFAULT_GUIDE = Path(__file__).parent / "knowledge_base" / "tutor_chatbot_guide.txt"

st.set_page_config(
    page_title="TutorChat — Refined RAG Tutor",
    page_icon="🎓",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; max-width: 980px; }
    .stage-pill {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        background: #1e293b;
        color: #e2e8f0;
        margin-right: 0.35rem;
    }
    .stage-pill.active {
        background: #2563eb;
        color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_vector_store() -> TutorVectorStore:
    store = TutorVectorStore(persist_dir=".chroma_db")
    if store.count() == 0 and DEFAULT_GUIDE.exists():
        store.ingest_file(DEFAULT_GUIDE)
    return store


store = get_vector_store()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Welcome! I am your **RAG-powered Socratic Tutor**.\n\n"
                "I'm indexed on the *Tutor Chatbot: Overview & Quick Guide* (and any PDFs you upload). "
                "Share a topic, paste a problem with your attempted steps, or pick a study goal below. "
                "**What would you like to learn today?**"
            ),
            "sources": [],
        }
    ]

if "draft_prompt" not in st.session_state:
    st.session_state.draft_prompt = ""

with st.sidebar:
    st.header("Tutor Settings")
    subject = st.selectbox("Subject Mode", list(SUBJECT_PROFILES.keys()))
    stage = st.selectbox("Session Stage", SESSION_STAGES)

    st.divider()
    st.subheader("RAG Parameters")
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=8, value=4)
    st.caption(f"Indexed chunks: **{store.count()}**")
    st.caption("Sources: " + (", ".join(store.list_sources()) or "None"))

    uploaded = st.file_uploader(
        "Add PDF / TXT / MD to Knowledge Base",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded and st.button("Index Uploaded Files", use_container_width=True):
        added = 0
        for file in uploaded:
            suffix = Path(file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(file.getvalue())
                tmp_path = Path(tmp.name)
            try:
                added += store.ingest_file(tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)
        st.success(f"Indexed {added} sentence chunks.")
        st.rerun()

    if st.button("Reset KB to Default Guide", use_container_width=True):
        store.clear()
        if DEFAULT_GUIDE.exists():
            store.ingest_file(DEFAULT_GUIDE)
        st.success("Reset knowledge base.")
        st.rerun()

    st.divider()
    st.subheader("LLM Provider (Optional)")
    provider = st.selectbox("Provider", ["auto", "gemini", "openai", "offline"])
    api_key = st.text_input("API Key (optional)", type="password", help="Leave blank for offline RAG Socratic mode.")
    model = st.text_input("Model override (optional)", placeholder="gemini-2.5-flash or gpt-4o-mini")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = st.session_state.messages[:1]
        st.rerun()

st.title("🎓 TutorChat")
st.caption("Basic RAG · Sentence Chunking · MiniLM Embeddings · ChromaDB · Socratic Tutoring")

# Session stage bar
pills_html = "".join(
    f'<span class="stage-pill {"active" if s == stage else ""}">{s}</span>'
    for s in SESSION_STAGES
)
st.markdown(pills_html, unsafe_allow_html=True)

# Quick study goal buttons from Page 6 of the PDF
with st.expander("Study Goal Prompt Templates (from Guide Page 6)", expanded=False):
    cols = st.columns(3)
    goal_items = [(k, v) for k, v in STUDY_GOAL_TEMPLATES.items() if v]
    for idx, (label, template) in enumerate(goal_items):
        if cols[idx % 3].button(label, use_container_width=True):
            st.session_state.draft_prompt = template

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        sources = msg.get("sources") or []
        if sources:
            with st.expander(f"Retrieved Context ({len(sources)} chunks)"):
                for i, hit in enumerate(sources, start=1):
                    page_label = f"Page {hit['page']}" if hit.get("page") else "N/A"
                    st.markdown(
                        f"**{i}. {hit['source']}** ({page_label}) · "
                        f"Similarity: `{hit['similarity']:.3f}`"
                    )
                    st.caption(hit["text"])

user_input = st.chat_input("Ask a question, share your attempted step, or request a hint...")
if st.session_state.draft_prompt and not user_input:
    st.info(f"Template ready — copy or edit: `{st.session_state.draft_prompt}`")

if user_input:
    st.session_state.draft_prompt = ""
    st.session_state.messages.append({"role": "user", "content": user_input, "sources": []})
    with st.chat_message("user"):
        st.markdown(user_input)

    config = TutorConfig(
        subject=subject,
        stage=stage,
        provider=provider,
        api_key=api_key,
        model=model,
    )
    with st.chat_message("assistant"):
        with st.spinner("Retrieving & thinking..."):
            reply, hits = generate_tutor_reply(
                user_message=user_input,
                history=st.session_state.messages[:-1],
                config=config,
                vector_store=store,
                top_k=top_k,
            )
        st.markdown(reply)
        if hits:
            with st.expander(f"Retrieved Context ({len(hits)} chunks)"):
                for i, hit in enumerate(hits, start=1):
                    page_label = f"Page {hit['page']}" if hit.get("page") else "N/A"
                    st.markdown(
                        f"**{i}. {hit['source']}** ({page_label}) · "
                        f"Similarity: `{hit['similarity']:.3f}`"
                    )
                    st.caption(hit["text"])

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": hits}
    )
