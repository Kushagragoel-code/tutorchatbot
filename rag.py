"""Basic RAG pipeline: sentence chunking, SentenceTransformer embeddings, and ChromaDB vector store."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import chromadb
from pypdf import PdfReader

from sentence_transformers import SentenceTransformer

DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
DEFAULT_COLLECTION = "tutor_knowledge_base"

# Common abbreviations that should not trigger a sentence split.
_ABBREV_PATTERN = re.compile(
    r"\b(?:e\.g|i\.e|vs|etc|Dr|Mr|Mrs|Ms|Prof|Fig|No|Step|pp)\.",
    re.IGNORECASE,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_PAGE_MARKER = re.compile(r"^\[Page\s+(\d+)\]\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class Chunk:
    """A sentence-grouped text chunk with source metadata."""

    chunk_id: str
    text: str
    source: str
    page: int | None
    chunk_index: int


def split_sentences(text: str) -> list[str]:
    """Split text into clean sentences while preserving abbreviations and headings."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    sentences: list[str] = []

    for line in lines:
        # Protect common abbreviations before splitting on punctuation.
        protected = _ABBREV_PATTERN.sub(lambda m: m.group(0).replace(".", "<DOT>"), line)
        parts = _SENTENCE_SPLIT.split(protected)
        for part in parts:
            restored = part.replace("<DOT>", ".").strip()
            if restored:
                sentences.append(restored)

    return sentences


def chunk_sentences(
    sentences: list[str],
    sentences_per_chunk: int = 4,
    overlap: int = 1,
    max_chars: int = 650,
) -> list[str]:
    """Group sentences into overlapping chunks bounded by sentence count and character budget."""
    if not sentences:
        return []
    if sentences_per_chunk < 1:
        raise ValueError("sentences_per_chunk must be >= 1")
    if overlap >= sentences_per_chunk:
        overlap = max(0, sentences_per_chunk - 1)

    chunks: list[str] = []
    start = 0
    n = len(sentences)

    while start < n:
        end = start
        current: list[str] = []
        char_len = 0

        while end < n and len(current) < sentences_per_chunk:
            sent = sentences[end]
            added_len = len(sent) + (1 if current else 0)
            if current and char_len + added_len > max_chars:
                break
            current.append(sent)
            char_len += added_len
            end += 1

        chunks.append(" ".join(current))
        if end >= n:
            break

        step = max(1, len(current) - overlap)
        start += step

    return chunks


def load_document(file_path: str | Path) -> list[tuple[int | None, str]]:
    """Load a PDF, TXT, or MD file into (page_number, text) sections."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages: list[tuple[int | None, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            extracted = (page.extract_text() or "").strip()
            if extracted:
                pages.append((idx, extracted))
        return pages

    raw = path.read_text(encoding="utf-8")
    sections: list[tuple[int | None, str]] = []
    current_page: int | None = None
    buffer: list[str] = []

    for line in raw.splitlines():
        match = _PAGE_MARKER.match(line.strip())
        if match:
            if buffer:
                sections.append((current_page, "\n".join(buffer).strip()))
                buffer = []
            current_page = int(match.group(1))
        else:
            buffer.append(line)

    if buffer:
        sections.append((current_page, "\n".join(buffer).strip()))

    return [(p, t) for p, t in sections if t]


def build_chunks_from_sections(
    sections: Iterable[tuple[int | None, str]],
    source_name: str,
    sentences_per_chunk: int = 4,
    overlap: int = 1,
    max_chars: int = 650,
) -> list[Chunk]:
    """Convert (page, text) sections into sentence-chunked Chunk objects."""
    all_chunks: list[Chunk] = []
    chunk_idx = 0

    for page, text in sections:
        sentences = split_sentences(text)
        grouped = chunk_sentences(
            sentences,
            sentences_per_chunk=sentences_per_chunk,
            overlap=overlap,
            max_chars=max_chars,
        )
        for chunk_text in grouped:
            digest = hashlib.sha1(f"{source_name}:{page}:{chunk_idx}:{chunk_text}".encode()).hexdigest()[:12]
            all_chunks.append(
                Chunk(
                    chunk_id=f"{source_name}-{digest}",
                    text=chunk_text,
                    source=source_name,
                    page=page,
                    chunk_index=chunk_idx,
                )
            )
            chunk_idx += 1

    return all_chunks


class TutorVectorStore:
    """Persistent ChromaDB vector store backed by SentenceTransformer embeddings."""

    def __init__(
        self,
        persist_dir: str | Path = ".chroma_db",
        collection_name: str = DEFAULT_COLLECTION,
        embed_model_name: str = DEFAULT_EMBED_MODEL,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embed_model_name = embed_model_name
        self._embedder: SentenceTransformer | None = None
        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.embed_model_name)
        return self._embedder

    def count(self) -> int:
        return self._collection.count()

    def clear(self) -> None:
        name = self._collection.name
        self._client.delete_collection(name)
        self._collection = self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def list_sources(self) -> list[str]:
        if self.count() == 0:
            return []
        data = self._collection.get(include=["metadatas"])
        sources = {m.get("source", "unknown") for m in (data.get("metadatas") or []) if m}
        return sorted(sources)

    def ingest_chunks(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True).tolist()
        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {
                "source": c.source,
                "page": c.page if c.page is not None else -1,
                "chunk_index": c.chunk_index,
            }
            for c in chunks
        ]
        self._collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(chunks)

    def ingest_file(
        self,
        file_path: str | Path,
        sentences_per_chunk: int = 4,
        overlap: int = 1,
        max_chars: int = 650,
    ) -> int:
        path = Path(file_path)
        sections = load_document(path)
        chunks = build_chunks_from_sections(
            sections,
            source_name=path.name,
            sentences_per_chunk=sentences_per_chunk,
            overlap=overlap,
            max_chars=max_chars,
        )
        return self.ingest_chunks(chunks)

    def query(self, query_text: str, top_k: int = 4) -> list[dict]:
        if self.count() == 0 or not query_text.strip():
            return []
        n_results = min(top_k, self.count())
        query_emb = self.embedder.encode([query_text], normalize_embeddings=True).tolist()
        results = self._collection.query(
            query_embeddings=query_emb,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        hits: list[dict] = []
        for doc, meta, dist in zip(docs, metas, dists):
            similarity = max(0.0, 1.0 - float(dist))
            page = meta.get("page", -1)
            hits.append(
                {
                    "text": doc,
                    "source": meta.get("source", "unknown"),
                    "page": page if page != -1 else None,
                    "chunk_index": meta.get("chunk_index", 0),
                    "similarity": round(similarity, 4),
                }
            )
        return hits
