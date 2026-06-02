"""
Patent search tool.

Queries the PatentsView API to find patents related to a given
disease indication, gene target, or chemical compound.
"""

from __future__ import annotations

import time
from typing import Any

import requests

from config import config
from utils.ollama_client import generate_embeddings
from utils.context_manager import count_tokens

logger = __import__("loguru").logger


def search_patents(query: str, max_results: int = 30) -> list[dict[str, Any]]:
    """
    Search the PatentsView API for relevant patents.

    Parameters
    ----------
    query : str
        Search term (disease, gene, compound class).
    max_results : int
        Maximum number of patents to retrieve.

    Returns
    -------
    list[dict]
        Patent metadata with title, abstract, inventors, assignee, date.
    """
    if not config.features.ENABLE_PATENT_SEARCH:
        logger.info("Patent search is disabled via config")
        return []

    # PatentsView search endpoint
    url = "https://api.patentsview.org/patents/query"
    payload = {
        "q": {"_text_any": {"patent_title": query, "patent_abstract": query}},
        "f": ["patent_number", "patent_title", "patent_abstract", "patent_date",
              "assignee_organization", "inventor_last_name"],
        "o": {"matched_subentities_only": "true", "sort": [{"patent_date": "desc"}]},
        "s": {"size": max_results, "page": 1},
    }

    patents = []
    try:
        resp = requests.post(
            url,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()

        for p in data.get("patents", []):
            patents.append({
                "patent_number": p.get("patent_number", ""),
                "title": p.get("patent_title", ""),
                "abstract": p.get("patent_abstract", ""),
                "date": p.get("patent_date", ""),
                "assignee": p.get("assignee_organization", ""),
                "inventor": p.get("inventor_last_name", ""),
            })
    except (requests.RequestException, Exception) as exc:
        logger.warning("PatentsView search failed for '{}': {}", query, exc)

    logger.info("Retrieved {} patents for '{}'", len(patents), query)
    return patents


def embed_patents(patents: list[dict[str, Any]], collection) -> int:
    """
    Embed patent abstracts into the ChromaDB vector store.

    Returns the number of patents successfully embedded.
    """
    if not patents or collection is None:
        return 0

    stored = 0
    batch_size = config.chroma.BATCH_SIZE

    for i in range(0, len(patents), batch_size):
        batch = patents[i : i + batch_size]
        texts = [p.get("abstract", p.get("title", "")) for p in batch]

        valid = [(t, p) for t, p in zip(texts, batch) if t and len(t) > 10]
        if not valid:
            continue

        valid_texts, valid_patents = zip(*valid)

        try:
            embeddings = generate_embeddings(list(valid_texts))
            ids = [f"pat_{i + j}" for j in range(len(valid_texts))]
            metadatas = [
                {
                    "patent_number": p.get("patent_number", ""),
                    "assignee": p.get("assignee", ""),
                    "date": p.get("date", ""),
                }
                for p in valid_patents
            ]

            collection.add(
                documents=list(valid_texts),
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids,
            )
            stored += len(valid_texts)
        except Exception as exc:
            logger.warning("Failed to embed patent batch {}: {}", i // batch_size, exc)

    return stored
