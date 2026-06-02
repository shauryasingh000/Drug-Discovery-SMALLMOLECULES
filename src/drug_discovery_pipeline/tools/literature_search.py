"""
Literature search tool.

Queries PubMed, semantic search APIs, and scrapes abstracts for
relevant scientific literature on a given disease indication or target.
Uses feedparser for PubMed Atom feeds and BeautifulSoup for abstract parsing.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any
from urllib.error import HTTPError

import feedparser
import requests
from bs4 import BeautifulSoup

from config import config
from utils.ollama_client import generate_embeddings
from utils.context_manager import sliding_window_chunks, count_tokens

logger = __import__("loguru").logger


def search_pubmed(query: str, max_results: int = 50) -> list[dict[str, str]]:
    """
    Search PubMed via the NCBI E-utilities API and return article metadata.

    Parameters
    ----------
    query : str
        Search term (disease, gene name, etc.)
    max_results : int
        Maximum number of results to retrieve.

    Returns
    -------
    list[dict]
        Each dict has keys: ``pmid``, ``title``, ``abstract``, ``source``.
    """
    search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
    }

    try:
        resp = requests.get(search_url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        pmids = data["esearchresult"]["idlist"]
    except (requests.RequestException, KeyError) as exc:
        logger.warning("PubMed search failed for '{}': {}", query, exc)
        return []

    if not pmids:
        logger.info("No PubMed results for '{}'", query)
        return []

    # Fetch full records
    articles = []
    batch_size = 20
    for i in range(0, len(pmids), batch_size):
        batch = pmids[i : i + batch_size]
        fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        fetch_params = {
            "db": "pubmed",
            "id": ",".join(batch),
            "retmode": "xml",
        }
        try:
            fetch_resp = requests.get(fetch_url, params=fetch_params, timeout=30)
            fetch_resp.raise_for_status()
            soup = BeautifulSoup(fetch_resp.text, "xml")
            for article in soup.find_all("PubmedArticle"):
                pmid_elem = article.find("PMID")
                title_elem = article.find("ArticleTitle")
                abstract_elem = article.find("AbstractText")
                journal_elem = article.find("Title")

                articles.append({
                    "pmid": pmid_elem.text if pmid_elem else "",
                    "title": title_elem.text if title_elem else "",
                    "abstract": abstract_elem.text if abstract_elem else "",
                    "source": journal_elem.text if journal_elem else "Unknown",
                })
        except Exception as exc:
            logger.warning("Failed to fetch PubMed batch: {}", exc)

        time.sleep(0.35)  # Be polite to NCBI servers

    logger.info("Retrieved {} PubMed articles for '{}'", len(articles), query)
    return articles


def search_semantic_scholar(query: str, max_results: int = 30) -> list[dict[str, str]]:
    """
    Search Semantic Scholar API for relevant papers.

    Returns list of dicts with ``title``, ``abstract``, ``url``, ``year``.
    """
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query,
        "limit": max_results,
        "fields": "title,abstract,url,year,authors,citationCount",
    }

    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, json.JSONDecodeError) as exc:
        logger.warning("Semantic Scholar search failed: {}", exc)
        return []

    results = []
    for paper in data.get("data", []):
        if paper.get("abstract"):
            results.append({
                "title": paper.get("title", ""),
                "abstract": paper.get("abstract", ""),
                "url": paper.get("url", ""),
                "year": str(paper.get("year", "")),
            })

    logger.info("Retrieved {} Semantic Scholar papers for '{}'", len(results), query)
    return results


def embed_and_store(articles: list[dict[str, str]], collection, batch_size: int | None = None) -> int:
    """
    Embed article abstracts and store in ChromaDB collection.

    Parameters
    ----------
    articles : list[dict]
        List of article dicts with 'abstract' key.
    collection : chromadb.Collection
        Active ChromaDB collection for storing embeddings.
    batch_size : int
        Number of articles per embedding batch.

    Returns
    -------
    int
        Number of articles successfully stored.
    """
    batch_size = batch_size or config.chroma.BATCH_SIZE
    stored = 0

    for i in range(0, len(articles), batch_size):
        batch = articles[i : i + batch_size]
        texts = [a.get("abstract", a.get("title", "")) for a in batch]

        # Filter out empty texts
        valid = [(t, a) for t, a in zip(texts, batch) if t.strip()]
        if not valid:
            continue

        valid_texts, valid_articles = zip(*valid)

        try:
            embeddings = generate_embeddings(list(valid_texts))
            ids = [f"art_{i + j}" for j in range(len(valid_texts))]
            metadatas = [
                {"title": a.get("title", ""), "source": a.get("source", a.get("url", ""))}
                for a in valid_articles
            ]

            collection.add(
                documents=list(valid_texts),
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids,
            )
            stored += len(valid_texts)
            logger.info("Stored {} article embeddings in batch", len(valid_texts))
        except Exception as exc:
            logger.warning("Failed to embed batch {}: {}", i // batch_size, exc)

    return stored


def query_vectorstore(collection, query_text: str, top_k: int | None = None) -> list[dict[str, Any]]:
    """
    Query the ChromaDB vector store and return ranked results.

    Parameters
    ----------
    collection : chromadb.Collection
        Active ChromaDB collection.
    query_text : str
        The search query to embed and match against.
    top_k : int
        Number of results to return.

    Returns
    -------
    list[dict]
        Ranked results with document text, metadata, and distance score.
    """
    top_k = top_k or config.chroma.TOP_K

    try:
        query_embedding = generate_embeddings([query_text])
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        ranked = []
        for doc, meta, dist in zip(
            results.get("documents", [[]])[0],
            results.get("metadatas", [[]])[0],
            results.get("distances", [[]])[0],
        ):
            ranked.append({
                "document": doc,
                "metadata": meta,
                "distance": dist,
            })

        # Sort by distance (lower = more similar)
        ranked.sort(key=lambda x: x["distance"])
        logger.info("Retrieved {} results from vector store for '{}'", len(ranked), query_text[:50])
        return ranked

    except Exception as exc:
        logger.error("Vector store query failed: {}", exc)
        return []


def chunk_large_article(article_text: str, max_tokens: int | None = None) -> list[str]:
    """
    Split a long article into chunks that fit within the token budget.

    Uses the sliding window strategy from context_manager.
    """
    max_tokens = max_tokens or config.model.MAX_CONTEXT_TOKENS
    # Split by paragraphs first, then use sliding window
    paragraphs = [p.strip() for p in article_text.split("\n\n") if p.strip()]
    chunks = sliding_window_chunks(paragraphs, max_tokens=max_tokens)
    logger.info("Chunked article into {} segments (max {} tokens each)", len(chunks), max_tokens)
    return chunks
