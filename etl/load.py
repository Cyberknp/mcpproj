# etl/load.py
from typing import List

import chromadb
from chromadb.config import Settings
from config import CHROMA_DB_PATH, COLLECTION_NAME
from etl.transform import DocumentChunk
from rag.embedder import embed_texts


def get_chroma_collection():
    """
    Initialize ChromaDB persistent client and return the collection.

    Creates the collection if it doesn't exist, reuses it if it does.
    This is safe to call multiple times — it's idempotent.

    Returns:
        A ChromaDB collection object ready for upsert/query.
    """
    client = chromadb.PersistentClient(
        path=CHROMA_DB_PATH, settings=Settings(anonymized_telemetry=False)
    )
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # use cosine similarity
    )
    return collection


def load(chunks: List[DocumentChunk]) -> None:
    """
    Embed all chunks and upsert them into ChromaDB.

    Uses batch embedding for performance — embedding all texts at once
    is significantly faster than embedding one at a time.

    Args:
        chunks: List of validated DocumentChunk objects from Transform stage.
    """
    collection = get_chroma_collection()

    # Batch prepare all fields for ChromaDB
    ids = [chunk.chunk_id for chunk in chunks]
    texts = [chunk.content for chunk in chunks]
    metadatas = [
        {
            "source": chunk.source,
            "source_type": chunk.source_type,
            "chunk_index": chunk.chunk_index,
            "timestamp": chunk.timestamp,
            "title": chunk.title,
            "date": chunk.date,
        }
        for chunk in chunks
    ]

    print(f"[LOAD] Generating embeddings for {len(texts)} chunks...")
    embeddings = embed_texts(texts)  # single batch call — fast ✅

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"[LOAD] ✅ Upserted {len(chunks)} chunks into '{COLLECTION_NAME}'.")
    print(f"[LOAD] Total documents in collection: {collection.count()}")


if __name__ == "__main__":
    from etl.extract import extract_all
    from etl.transform import transform

    raw = extract_all()
    chunks = transform(raw)
    load(chunks)
