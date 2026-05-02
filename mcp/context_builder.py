# mcp/context_builder.py
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

from jinja2 import Template
from rag.retriever import RetrievedChunk

# ── Data Structures ──────────────────────────────────────────────


@dataclass
class ConversationTurn:
    """
    Represents one exchange in conversation history.

    Keeping history typed (not raw strings) means we can serialize,
    truncate, or filter it programmatically later.
    """

    role: str  # "user" or "assistant"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class ToolMetadata:
    """
    Optional metadata about what tools/sources were used for retrieval.
    In full MCP, this becomes part of the structured tool call response.
    """

    tool_name: str
    sources_used: List[str]
    retrieval_time_ms: Optional[float] = None


@dataclass
class ContextPacket:
    """
    The complete, structured context object passed to the LLM.

    This is the heart of our MCP implementation. Every field has
    a distinct role — they are NEVER pre-merged into a string.
    That separation is what makes debugging and testing possible.

    Fields:
        query:                 The user's current question.
        retrieved_chunks:      Top-K chunks from ChromaDB retrieval.
        system_instructions:   Behavioral rules for the LLM.
        conversation_history:  Prior turns for multi-turn chat.
        tool_metadata:         What retrieval tools were used (optional).
    """

    query: str
    retrieved_chunks: List[RetrievedChunk]
    system_instructions: str = (
        "You are a knowledgeable assistant. Answer the user's question "
        "using ONLY the provided context. If the context doesn't contain "
        "enough information, say so honestly — do not make things up."
    )
    conversation_history: List[ConversationTurn] = field(default_factory=list)
    tool_metadata: Optional[ToolMetadata] = None


# ── Jinja2 Prompt Template ───────────────────────────────────────

# Why Jinja2 over f-strings?
# f-strings are fine for 2-line prompts.
# The moment you have conditionals (show history only if it exists),
# loops (render each chunk), and filters (truncate long chunks),
# f-strings become unreadable. Jinja2 handles all of that cleanly. [web:75]

RAG_PROMPT_TEMPLATE = """
{{ system_instructions }}

{% if conversation_history %}
## Conversation History
{% for turn in conversation_history %}
{{ turn.role | upper }}: {{ turn.content }}
{% endfor %}
{% endif %}

## Retrieved Context
{% if retrieved_chunks %}
{% for chunk in retrieved_chunks %}
[{{ loop.index }}] (Source: {{ chunk.source }} | Score: {{ chunk.similarity_score }})
{{ chunk.content }}

{% endfor %}
{% else %}
No relevant context was found in the knowledge base.
{% endif %}

{% if tool_metadata %}
## Retrieval Info
Tool: {{ tool_metadata.tool_name }} | Sources: {{ tool_metadata.sources_used | join(', ') }}
{% endif %}

## User Question
{{ query }}

## Answer
""".strip()


# ── Builder Functions ────────────────────────────────────────────


def build_prompt(packet: ContextPacket) -> str:
    """
    Render a ContextPacket into a final prompt string using Jinja2.

    This is the ONLY place where the structured packet becomes a string.
    Everything upstream works with typed objects. Everything downstream
    (the LLM call) receives the rendered string.

    Args:
        packet: A fully assembled ContextPacket.

    Returns:
        Rendered prompt string ready to send to the LLM.
    """
    template = Template(RAG_PROMPT_TEMPLATE, trim_blocks=True, lstrip_blocks=True)

    return template.render(
        system_instructions=packet.system_instructions,
        conversation_history=packet.conversation_history,
        retrieved_chunks=packet.retrieved_chunks,
        tool_metadata=packet.tool_metadata,
        query=packet.query,
    )


def assemble_context(
    query: str,
    chunks: List[RetrievedChunk],
    history: Optional[List[ConversationTurn]] = None,
) -> ContextPacket:
    """
    Convenience function to assemble a ContextPacket from retrieval results.

    Args:
        query:   The user's question.
        chunks:  Retrieved chunks from the RAG retriever.
        history: Optional prior conversation turns.

    Returns:
        A fully assembled ContextPacket.
    """
    return ContextPacket(
        query=query,
        retrieved_chunks=chunks,
        conversation_history=history or [],
        tool_metadata=ToolMetadata(
            tool_name="ChromaDB/all-MiniLM-L6-v2",
            sources_used=list({c.source for c in chunks}),
        ),
    )


# ── Checkpoint Test ──────────────────────────────────────────────

if __name__ == "__main__":
    from rag.retriever import retrieve

    query = "how does machine learning work?"

    # Step 1: Retrieve relevant chunks
    print("=" * 60)
    print("STEP 1 — Retrieving chunks...")
    print("=" * 60)
    chunks = retrieve(query, top_k=3)
    print(f"Retrieved {len(chunks)} chunks.\n")

    # Step 2: Assemble ContextPacket (no history first)
    print("=" * 60)
    print("STEP 2 — Assembling ContextPacket (no history)")
    print("=" * 60)
    packet = assemble_context(query, chunks)

    print(f"  query:                '{packet.query}'")
    print(f"  retrieved_chunks:     {len(packet.retrieved_chunks)} chunks")
    print(f"  conversation_history: {len(packet.conversation_history)} turns")
    print(f"  tool_metadata:        {packet.tool_metadata.tool_name}")
    print(f"  system_instructions:  '{packet.system_instructions[:60]}...'\n")

    # Step 3: Render to final prompt
    print("=" * 60)
    print("STEP 3 — Rendered Prompt (what the LLM will see)")
    print("=" * 60)
    prompt = build_prompt(packet)
    print(prompt)

    # Step 4: Demonstrate with conversation history
    print("\n" + "=" * 60)
    print("STEP 4 — With Conversation History")
    print("=" * 60)
    history = [
        ConversationTurn(role="user", content="What is AI?"),
        ConversationTurn(
            role="assistant",
            content="AI is the simulation of human intelligence by machines.",
        ),
    ]
    packet_with_history = assemble_context(query, chunks, history=history)
    prompt_with_history = build_prompt(packet_with_history)
    print(prompt_with_history)
