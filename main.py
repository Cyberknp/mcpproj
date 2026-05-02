# main.py
import logging
import sys
from typing import List

from config import SIMILARITY_THRESHOLD, setup_logging
from etl.extract import extract_all
from etl.load import get_chroma_collection, load
from etl.transform import transform
from llm.client import ask_llm
from mcp.context_builder import (
    ConversationTurn,
    assemble_context,
    build_prompt,
)
from rag.retriever import RetrievedChunk, retrieve

logger = setup_logging()


# ── ETL Bootstrap ─────────────────────────────────────────────────


def run_etl_if_needed() -> None:
    """
    Run the ETL pipeline only if ChromaDB collection is empty.

    This prevents re-embedding your entire document set every time
    you start the app — a common expensive mistake in early RAG builds.
    """
    logger.info("Checking vector store...")
    collection = get_chroma_collection()
    count = collection.count()

    if count == 0:
        logger.info("Vector store is empty — running ETL pipeline...")
        raw = extract_all()
        chunks = transform(raw)
        load(chunks)
        logger.info("ETL complete. %d chunks in store.", collection.count())
    else:
        logger.info("Vector store ready — %d chunks loaded.", count)


# ── Retrieval With Safety Guard ────────────────────────────────────


def retrieve_with_guard(
    query: str,
    top_k: int = 3,
) -> List[RetrievedChunk]:
    """
    Retrieve chunks and filter out low-confidence results.

    This is the production safety guard from Phase 3.
    Without this, the LLM receives irrelevant chunks and hallucinates
    connections that don't exist — a silent failure mode. [web:91]

    Args:
        query: The user's natural language question.
        top_k: Maximum chunks to retrieve.

    Returns:
        Filtered list of RetrievedChunks above the similarity threshold.
        Returns empty list if nothing confident enough is found.
    """
    logger.debug("Retrieving chunks for query: '%s'", query)
    chunks = retrieve(query, top_k=top_k)

    before = len(chunks)
    chunks = [c for c in chunks if c.similarity_score >= SIMILARITY_THRESHOLD]
    after = len(chunks)

    if before != after:
        logger.debug(
            "Similarity filter removed %d low-confidence chunks (threshold=%.2f)",
            before - after,
            SIMILARITY_THRESHOLD,
        )

    if not chunks:
        logger.warning("No chunks above similarity threshold for query: '%s'", query)

    return chunks


# ── Single Query Handler ───────────────────────────────────────────


def handle_query(
    query: str,
    history: List[ConversationTurn],
) -> str:
    """
    Full pipeline for a single user query.

    Flow:
      user query
        → retrieve relevant chunks (with guard)
        → assemble MCP ContextPacket
        → render Jinja2 prompt
        → send to LLM
        → return response

    Args:
        query:   The user's question.
        history: Prior conversation turns for multi-turn context.

    Returns:
        The LLM's grounded answer as a string.
    """
    logger.info("=" * 50)
    logger.info("Query received: '%s'", query)

    # Step 1 — Retrieve
    chunks = retrieve_with_guard(query)

    if not chunks:
        logger.warning("Responding without context — no relevant data found.")
        return (
            "I couldn't find anything relevant in my knowledge base "
            "for that question. Try rephrasing or asking something "
            "related to AI, machine learning, or RAG systems."
        )

    logger.info(
        "Using %d context chunks | sources: %s", len(chunks), {c.source for c in chunks}
    )

    # Step 2 — Assemble MCP Context Packet
    packet = assemble_context(query, chunks, history=history)

    # Step 3 — Render Prompt
    prompt = build_prompt(packet)
    logger.debug("Rendered prompt (%d chars):\n%s", len(prompt), prompt)

    # Step 4 — LLM Call
    answer = ask_llm(prompt)

    return answer


# ── CLI Chat Loop ─────────────────────────────────────────────────


def chat_loop() -> None:
    """
    Interactive CLI loop for chatting with your local RAG system.

    Maintains conversation history across turns so the LLM has
    context from prior exchanges. History is capped at 6 turns
    to prevent context window overflow.
    """
    history: List[ConversationTurn] = []
    MAX_HISTORY_TURNS = 6

    print("\n" + "=" * 60)
    print("  🤖  Local AI System — Powered by Ollama + RAG + MCP")
    print("  Type your question. Type 'exit' or 'quit' to stop.")
    print("  Type 'clear' to reset conversation history.")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nSession ended. Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("\nGoodbye! 👋")
            break

        if user_input.lower() == "clear":
            history.clear()
            print("\n[History cleared.]\n")
            continue

        # Run the full pipeline
        answer = handle_query(user_input, history)

        # Print the response
        print(f"\nAI: {answer}\n")

        # Update history (keep last N turns to avoid overflow)
        history.append(ConversationTurn(role="user", content=user_input))
        history.append(ConversationTurn(role="assistant", content=answer))

        if len(history) > MAX_HISTORY_TURNS * 2:
            history = history[-(MAX_HISTORY_TURNS * 2) :]
            logger.debug("History trimmed to last %d turns.", MAX_HISTORY_TURNS)


# ── Entry Point ────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("Starting Local AI System...")

    try:
        run_etl_if_needed()
        chat_loop()
    except Exception as e:
        logger.exception("Fatal startup error: %s", e)
        sys.exit(1)
