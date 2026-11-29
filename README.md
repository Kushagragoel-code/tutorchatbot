# TutorChat

Refined Socratic Tutor Chatbot using basic RAG:
- **Sentence Chunking**: Abbreviation-safe sentence splitting + overlapping sentence windows (`rag.py`).
- **Embeddings**: `all-MiniLM-L6-v2` via `sentence-transformers`.
- **Vector DB**: Persistent `chromadb` collection with cosine similarity.
- **Pedagogical Layer**: Socratic guidance, session stages, subject-specific tutoring moves, and hint escalation from *Tutor Chatbot: Overview & Quick Guide* (`tutor.py`).
- **UI**: Streamlit chat interface with source inspector and PDF/TXT upload (`app.py`).

## Run

```bash
streamlit run app.py
```

Optional LLM keys (`GEMINI_API_KEY` or `OPENAI_API_KEY`) can be set in your environment or entered in the sidebar. Without an API key, the chatbot runs in offline RAG Socratic mode.

## Verify

```bash
python3 test_rag.py
```
