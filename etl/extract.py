# etl/extract.py
import json
from pathlib import Path
from typing import Any, Dict, List


def extract_from_txt(filepath: str) -> List[Dict[str, Any]]:
    """
    Extract raw text content from a .txt file.

    Args:
        filepath: Path to the .txt file.

    Returns:
        List of raw document dicts with content and source metadata.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    content = path.read_text(encoding="utf-8").strip()

    return [{"content": content, "source": path.name, "source_type": "txt_file"}]


def extract_from_api_json(filepath: str) -> List[Dict[str, Any]]:
    """
    Extract content from a mock API JSON response.

    Args:
        filepath: Path to the JSON file.

    Returns:
        List of raw document dicts extracted from JSON articles.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = []
    for article in data.get("articles", []):
        documents.append(
            {
                "content": article["content"],
                "source": article["source"],
                "source_type": "api_json",
                "title": article.get("title", ""),
                "date": article.get("date", ""),
            }
        )

    return documents


def extract_all() -> List[Dict[str, Any]]:
    """
    Run all extractors and combine results into a single list.

    Returns:
        Combined list of raw documents from all sources.
    """
    txt_docs = extract_from_txt("data/sample_docs.txt")
    api_docs = extract_from_api_json("data/mock_api.json")

    all_docs = txt_docs + api_docs
    print(f"[EXTRACT] Loaded {len(all_docs)} raw documents from all sources.")
    return all_docs


if __name__ == "__main__":
    docs = extract_all()
    for doc in docs:
        print(
            f"  → [{doc['source_type']}] {doc['source']} | {len(doc['content'])} chars"
        )
