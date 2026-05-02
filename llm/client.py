# llm/client.py
import logging
import time

from config import MODEL_NAME, OLLAMA_BASE_URL
from litellm import completion
from litellm.exceptions import APIConnectionError, Timeout

logger = logging.getLogger(__name__)


def ask_llm(
    prompt: str,
    system: str = "You are a helpful assistant.",
    timeout: int = 60,
) -> str:
    """
    Send a prompt to the local Ollama model via LiteLLM.

    Handles three real failure modes:
      1. Ollama not running (APIConnectionError)
      2. Model taking too long (Timeout)
      3. Any other unexpected error (Exception)

    Args:
        prompt:  The fully rendered prompt string from MCP context builder.
        system:  System instruction (overridden by ContextPacket in practice).
        timeout: Max seconds to wait for a response before giving up.

    Returns:
        The model's response as a plain string, or a safe fallback message.
    """
    logger.info(
        "Sending prompt to LLM | model=%s | prompt_chars=%d", MODEL_NAME, len(prompt)
    )

    start = time.time()

    try:
        response = completion(
            model=f"ollama/{MODEL_NAME}",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            api_base=OLLAMA_BASE_URL,
            timeout=timeout,
        )
        elapsed = round(time.time() - start, 2)
        answer = response.choices[0].message.content

        logger.info(
            "LLM responded | elapsed=%.2fs | response_chars=%d", elapsed, len(answer)
        )
        return answer

    except APIConnectionError:
        logger.error(
            "Cannot reach Ollama at %s — is it running? Try: ollama serve",
            OLLAMA_BASE_URL,
        )
        return (
            "⚠️  I can't reach the local LLM right now. "
            "Please run `ollama serve` in a separate terminal and try again."
        )

    except Timeout:
        logger.error("LLM timed out after %ds — model may be overloaded", timeout)
        return (
            "⚠️  The model took too long to respond. "
            "Try a shorter question or restart Ollama."
        )

    except Exception as e:
        logger.exception("Unexpected LLM error: %s", e)
        return f"⚠️  An unexpected error occurred: {e}"
