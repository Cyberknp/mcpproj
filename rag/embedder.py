# rag/embedder.py
from typing import List

from sentence_transformers import SentenceTransformer

# Load once at module level — avoids reloading the model on every call
_model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Convert a list of text strings into embedding vectors.

    Uses the all-MiniLM-L6-v2 model which produces 384-dimensional vectors.
    The SAME model must be used for both documents and queries —
    if they live in different vector spaces, similarity search breaks.

    Args:
        texts: List of text strings to embed.

    Returns:
        List of embedding vectors (each a list of 384 floats).
    """
    embeddings = _model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()


def embed_single(text: str) -> List[float]:
    """
    Embed a single string. Convenience wrapper around embed_texts.

    Args:
        text: A single text string.

    Returns:
        A single embedding vector as a list of floats.
    """
    return embed_texts([text])[0]
