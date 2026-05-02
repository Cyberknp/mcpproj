# llm/client.py
from config import MODEL_NAME, OLLAMA_BASE_URL
from litellm import completion


def ask_llm(prompt: str, system: str = "You are a helpful assistant.") -> str:
    """
    Send a prompt to the local Ollama model via LiteLLM.

    Args:
        prompt: The user's question or instruction.
        system: System-level instruction that sets model behavior.

    Returns:
        The model's response as a plain string.
    """
    response = completion(
        model=f"ollama/{MODEL_NAME}",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        api_base=OLLAMA_BASE_URL,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    # Quick test — run with: python llm/client.py
    reply = ask_llm("What is the capital of Karnataka?")
    print(f"LLM says: {reply}")
