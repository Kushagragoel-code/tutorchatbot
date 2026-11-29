"""Verification checks for sentence chunking, ChromaDB retrieval, and tutor reply."""

from pathlib import Path
import tempfile

from rag import TutorVectorStore, chunk_sentences, split_sentences
from tutor import TutorConfig, generate_tutor_reply


def run_checks() -> None:
    # 1. Sentence splitting & overlapping chunking
    sample = (
        "Socratic guidance breaks complex problems into steps. "
        "For example, e.g. asking a hint first helps retention. "
        "Scaffolding reduces support as confidence grows. "
        "Spaced recap ends sessions with two recall questions."
    )
    sents = split_sentences(sample)
    assert len(sents) == 4, f"Expected 4 sentences, got {len(sents)}: {sents}"
    chunks = chunk_sentences(sents, sentences_per_chunk=2, overlap=1, max_chars=500)
    assert len(chunks) == 3, f"Expected 3 overlapping chunks, got {len(chunks)}"

    # 2. Vector DB ingestion & semantic retrieval on the PDF guide
    guide_path = Path(__file__).parent / "knowledge_base" / "tutor_chatbot_guide.txt"
    assert guide_path.exists(), "Missing knowledge_base/tutor_chatbot_guide.txt"

    with tempfile.TemporaryDirectory() as tmpdir:
        store = TutorVectorStore(persist_dir=tmpdir, collection_name="test_kb")
        n_chunks = store.ingest_file(guide_path)
        assert n_chunks > 10, f"Expected >10 chunks, got {n_chunks}"

        hits = store.query("What is hint escalation?", top_k=3)
        assert hits, "Expected retrieval hits"
        assert any("Hint Escalation" in h["text"] for h in hits), (
            f"Expected 'Hint Escalation' in top hits: {hits}"
        )
        assert hits[0]["page"] == 2, f"Expected Page 2 for Hint Escalation, got {hits[0]['page']}"

        math_hits = store.query("How should a tutor help with mathematics?", top_k=3)
        assert any(h["page"] in (3, 4) for h in math_hits), f"Unexpected math hits: {math_hits}"

        # 3. End-to-end offline Socratic reply
        cfg = TutorConfig(subject="Mathematics", stage="3. Guided Practice", provider="offline")
        reply, used_hits = generate_tutor_reply(
            "How do I use hint escalation when a student is stuck?",
            history=[],
            config=cfg,
            vector_store=store,
            top_k=3,
        )
        assert used_hits and "Guiding Question" in reply
        print(f"OK: {n_chunks} chunks indexed, retrieval + tutor reply verified.")


if __name__ == "__main__":
    run_checks()
