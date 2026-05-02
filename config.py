# config.py
import os

from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MODEL_NAME: str = os.getenv("MODEL_NAME", "gemma:2b")
CHROMA_DB_PATH: str = os.getenv("CHROMA_DB_PATH", "./chroma_db")
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "local_rag_docs")
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
