# rag/retriever.py
from dataclasses import dataclass
from typing import List, Optional

from etl.load import get_chroma_collection
from rag.embedder import embed_single


@dataclass
class RetrievedChunk:
    """
    Represents a single chunk returned from a similarity search.

    Wraps the raw ChromaDB result into a clean, typed structure
    so the rest of the pipeline never touches raw dict outputs.
    """

    chunk_id: str
    content: str
    source: str
    source_type: str
    chunk_index: int
    title: str
    date: str
    distance: float  # lower = more similar (cosine distance)

    @property
    def similarity_score(self) -> float:
        """Convert cosine distance to a 0–1 similarity score."""
        return round(1 - self.distance, 4)


def retrieve(
    query: str, top_k: int = 3, source_filter: Optional[str] = None
) -> List[RetrievedChunk]:
    """
    Embed a query and retrieve the top-K most semantically similar chunks.

    This function:
      1. Embeds the query using the SAME model used during ETL load.
         (Using a different model breaks similarity search entirely.)
      2. Queries ChromaDB for the closest vectors.
      3. Optionally filters by source metadata before searching.
      4. Returns typed RetrievedChunk objects sorted by similarity.

    Args:
        query:         Natural language question from the user.
        top_k:         Number of chunks to return.
        source_filter: If set, only return chunks from this source name.
                       Example: "tech_blog" or "sample_docs.txt"

    Returns:
        List of RetrievedChunk objects, most relevant first.
    """
    collection = get_chroma_collection()
    query_vector = embed_single(query)

    # Build optional metadata filter for ChromaDB
    where_clause = None
    if source_filter:
        where_clause = {"source": {"$eq": source_filter}}

    # Query ChromaDB
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        where=where_clause,
        include=["documents", "metadatas", "distances"],
    )

    # Unpack and type the results
    chunks: List[RetrievedChunk] = []

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for chunk_id, content, meta, dist in zip(ids, documents, metadatas, distances):
        chunks.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                content=content,
                source=meta.get("source", ""),
                source_type=meta.get("source_type", ""),
                chunk_index=meta.get("chunk_index", 0),
                title=meta.get("title", ""),
                date=meta.get("date", ""),
                distance=dist,
            )
        )

    return chunks


if __name__ == "__main__":
    # ── Test 1: Basic retrieval ──────────────────────────────────
    print("=" * 60)
    print("TEST 1 — General Query")
    print("=" * 60)
    query = "how do machines learn from data?"
    results = retrieve(query, top_k=3)

    print(f"\nQuery: '{query}'\n")
    for i, chunk in enumerate(results, 1):
        print(f"  [{i}] Score: {chunk.similarity_score:.4f} | Source: {chunk.source}")
        print(f"       {chunk.content[:100]}...")
        print()

    # ── Test 2: Source-filtered retrieval ────────────────────────
    print("=" * 60)
    print("TEST 2 — Filtered by source: tech_blog only")
    print("=" * 60)
    query2 = "what is retrieval augmented generation?"
    results2 = retrieve(query2, top_k=3, source_filter="tech_blog")

    print(f"\nQuery: '{query2}'\n")
    for i, chunk in enumerate(results2, 1):
        print(
            f"  [{i}] Score: {chunk.similarity_score:.4f} | "
            f"Source: {chunk.source} | Title: {chunk.title}"
        )
        print(f"       {chunk.content[:100]}...")
        print()

    # ── Test 3: Edge case — no match ─────────────────────────────
    print("=" * 60)
    print("TEST 3 — Edge Case: Unrelated Query")
    print("=" * 60)
    query3 = "what is the best recipe for biryani?"
    results3 = retrieve(query3, top_k=3)

    print(f"\nQuery: '{query3}'\n")
    for i, chunk in enumerate(results3, 1):
        print(f"  [{i}] Score: {chunk.similarity_score:.4f} | Source: {chunk.source}")
        print(f"       {chunk.content[:100]}...")
    print()
    print("⚠️  Notice: even unrelated queries return something.")
    print("   This is why we add a similarity threshold in production.")
