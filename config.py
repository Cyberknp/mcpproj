# config.py — add this block at the bottom
import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL_NAME: str = os.getenv("MODEL_NAME", "mistral")
CHROMA_DB_PATH: str = os.getenv("CHROMA_DB_PATH", "./chroma_db")
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "local_rag_docs")
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

SIMILARITY_THRESHOLD: float = 0.45  # chunks below this score are discarded


def setup_logging() -> logging.Logger:
    """
    Configure and return the root application logger.

    Uses a consistent format across all modules:
      [timestamp] [LEVEL] [module_name] message

    Why logging over print?
    - print() has no levels (can't filter DEBUG vs ERROR)
    - print() has no timestamps
    - print() can't be redirected to files or monitoring systems
    - In production, print() is invisible to log aggregators

    Returns:
        Configured Logger instance.
    """
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),  # console output
        ],
    )
    # Suppress noisy third-party loggers
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    return logging.getLogger("local-ai")
