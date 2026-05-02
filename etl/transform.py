# etl/transform.py
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List

from pydantic import BaseModel, Field


# ── Pydantic Schema ──────────────────────────────────────────────
class DocumentChunk(BaseModel):
    """
    Represents a single validated, processed chunk ready for embedding.

    This is the contract between the Transform and Load stages.
    Any chunk that doesn't match this schema raises a ValidationError.
    """

    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    content: str = Field(..., min_length=20)
    source: str
    source_type: str
    chunk_index: int
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    title: str = Field(default="")
    date: str = Field(default="")


# ── Helpers ──────────────────────────────────────────────────────
def clean_text(text: str) -> str:
    """
    Normalize and clean raw text.

    - Collapses multiple whitespace/newlines
    - Strips leading/trailing whitespace
    - Lowercases the content

    Args:
        text: Raw text string.

    Returns:
        Cleaned, normalized text string.
    """
    text = text.lower()
    text = re.sub(r"\s+", " ", text)  # collapse whitespace
    text = re.sub(r"\n+", " ", text)  # remove newlines
    text = text.strip()
    return text


def chunk_by_sentences(text: str, chunk_size: int = 3, overlap: int = 1) -> List[str]:
    """
    Split text into overlapping sentence-aware chunks.

    Args:
        text:       Cleaned text to chunk.
        chunk_size: Number of sentences per chunk.
        overlap:    Number of sentences shared between adjacent chunks.

    Returns:
        List of text chunks.
    """
    # Split on sentence-ending punctuation
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]

    chunks = []
    step = chunk_size - overlap  # how far to advance each iteration

    for i in range(0, len(sentences), step):
        chunk = " ".join(sentences[i : i + chunk_size])
        if len(chunk) > 20:  # skip near-empty chunks
            chunks.append(chunk)

    return chunks


# ── Main Transform Function ───────────────────────────────────────
def transform(raw_docs: List[Dict[str, Any]]) -> List[DocumentChunk]:
    """
    Clean, chunk, and validate all raw documents into DocumentChunk objects.

    Args:
        raw_docs: List of raw documents from the Extract stage.

    Returns:
        List of validated DocumentChunk objects ready for embedding.
    """
    all_chunks: List[DocumentChunk] = []

    for doc in raw_docs:
        cleaned = clean_text(doc["content"])
        chunks = chunk_by_sentences(cleaned, chunk_size=3, overlap=1)

        for idx, chunk_text in enumerate(chunks):
            try:
                chunk = DocumentChunk(
                    content=chunk_text,
                    source=doc["source"],
                    source_type=doc["source_type"],
                    chunk_index=idx,
                    title=doc.get("title", ""),
                    date=doc.get("date", ""),
                )
                all_chunks.append(chunk)
            except Exception as e:
                print(f"[TRANSFORM] Skipped invalid chunk: {e}")

    print(f"[TRANSFORM] Produced {len(all_chunks)} valid chunks.")
    return all_chunks


if __name__ == "__main__":
    from etl.extract import extract_all

    raw = extract_all()
    chunks = transform(raw)
    for c in chunks[:3]:
        print(f"\n  chunk_id: {c.chunk_id[:8]}...")
        print(f"  source:   {c.source}")
        print(f"  content:  {c.content[:80]}...")
