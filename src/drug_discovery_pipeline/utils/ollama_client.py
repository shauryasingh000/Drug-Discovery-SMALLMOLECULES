"""
Smart Ollama client with remote-first, local-fallback architecture.

Features:
- Health-check both endpoints before each critical operation.
- Exponential backoff retry on network errors.
- Automatic failover from remote to local.
- JSON-enforced generation with retry logic.
- Token counting before each call to respect context budget.
"""

from __future__ import annotations

import time
from typing import Any

import requests
from openai import OpenAI
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

from config import config
from utils.json_validator import JSONValidator
from utils.context_manager import count_tokens

logger = __import__("loguru").logger


# ──────────────────────────────────────────────
# Health check
# ──────────────────────────────────────────────

def check_health(base_url: str, timeout: int | None = None) -> bool:
    """
    Ping the Ollama ``/api/tags`` endpoint to verify the server is alive.

    Returns ``True`` if the server responds within *timeout* seconds.
    """
    timeout = timeout or config.ollama.HEALTH_CHECK_TIMEOUT
    # Strip /v1 suffix for the tags endpoint
    api_base = base_url.rstrip("/v1").rstrip("/")
    url = f"{api_base}/api/tags"
    try:
        resp = requests.get(url, timeout=timeout)
        return resp.status_code == 200
    except requests.RequestException:
        logger.warning("Health check failed for {}", url)
        return False


# ──────────────────────────────────────────────
# Client factory
# ──────────────────────────────────────────────

def create_client(base_url: str) -> OpenAI:
    """
    Create an OpenAI-compatible client pointing at an Ollama server.
    """
    return OpenAI(base_url=base_url, api_key="ollama")


def get_active_client() -> tuple[OpenAI, str]:
    """
    Attempt to connect to the remote Ollama server first, then fall back
    to the local server if the remote is unavailable.

    Returns:
        Tuple of ``(client, endpoint_url)``.

    Raises:
        RuntimeError: If both endpoints are unreachable.
    """
    endpoints = [
        ("remote", config.ollama.REMOTE_URL),
        ("local", config.ollama.LOCAL_URL),
    ]

    for name, url in endpoints:
        logger.info("Checking {} Ollama endpoint: {}", name, url)
        if check_health(url):
            logger.info("{} endpoint is healthy — using it.", name)
            return create_client(url), url
        logger.warning("{} endpoint unhealthy — trying next.", name)

    raise RuntimeError(
        "All Ollama endpoints are unreachable. "
        f"Attempted: {', '.join(u for _, u in endpoints)}"
    )


# ──────────────────────────────────────────────
# Generation with retry
# ──────────────────────────────────────────────

@retry(
    retry=retry_if_exception_type((requests.ConnectionError, requests.Timeout, Exception)),
    stop=stop_after_attempt(config.ollama.MAX_RETRIES),
    wait=wait_exponential(multiplier=config.ollama.BACKOFF_BASE, min=1, max=30),
    reraise=True,
    before_sleep=before_sleep_log(logger, "WARNING"),
)
def generate_with_retry(
    prompt: str,
    system_prompt: str = "",
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int = 4096,
) -> str:
    """
    Send a chat-completion request to the active Ollama endpoint with
    exponential backoff retry on transient errors.

    Parameters
    ----------
    prompt : str
        User message (the main task prompt).
    system_prompt : str
        System-role instruction prepended to the conversation.
    model : str, optional
        LLM model name; defaults to ``config.model.LLM_MODEL``.
    temperature : float, optional
        Sampling temperature; defaults to ``config.model.TEMPERATURE``.
    max_tokens : int
        Maximum tokens in the response.

    Returns
    -------
    str
        The raw text response from the LLM (may still need JSON cleaning).
    """
    model = model or config.model.LLM_MODEL
    temperature = temperature if temperature is not None else config.model.TEMPERATURE

    # Context budget check
    prompt_tokens = count_tokens(prompt)
    system_tokens = count_tokens(system_prompt)
    total_input = prompt_tokens + system_tokens
    budget = config.model.MAX_CONTEXT_TOKENS

    if total_input > budget:
        logger.warning(
            "Input tokens ({}) exceed budget ({}). Response may be truncated.",
            total_input, budget,
        )

    client, endpoint = get_active_client()
    logger.info("Generating with model={} via {}", model, endpoint)

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"} if config.features.STRICT_JSON_MODE else None,
    )

    content = response.choices[0].message.content or ""
    logger.debug("LLM response received ({} chars)", len(content))
    return content


def generate_json(
    prompt: str,
    system_prompt: str,
    schema,
    model: str | None = None,
) -> dict[str, Any]:
    """
    High-level helper: generate, clean, validate, and retry automatically.

    Returns the validated dict (Pydantic-compatible).
    """
    from utils.prompts import JSON_ENFORCEMENT_SUFFIX

    full_prompt = prompt + JSON_ENFORCEMENT_SUFFIX

    # Define a closure that the validator can call for retries
    def _retry_call(strict_prompt: str) -> str:
        return generate_with_retry(
            prompt=strict_prompt,
            system_prompt=system_prompt,
            model=model,
            max_tokens=4096,
        )

    # First attempt
    raw_response = _retry_call(full_prompt)

    # Validate with automatic retries
    return JSONValidator.validate_and_parse(
        response=raw_response,
        schema=schema,
        client_call=_retry_call,
    )


# ──────────────────────────────────────────────
# Embedding helper
# ──────────────────────────────────────────────

def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings via the Ollama ``/api/embeddings`` endpoint.

    Automatically uses remote-first, local-fallback logic.
    """
    client, endpoint = get_active_client()
    api_base = endpoint.rstrip("/v1").rstrip("/")
    model = config.model.EMBEDDING_MODEL
    embeddings: list[list[float]] = []

    for text in texts:
        url = f"{api_base}/api/embeddings"
        payload = {"model": model, "prompt": text}
        try:
            resp = requests.post(url, json=payload, timeout=30)
            resp.raise_for_status()
            data = resp.json()
            embeddings.append(data["embedding"])
        except requests.RequestException as exc:
            logger.error("Embedding generation failed for text '{}': {}", text[:80], exc)
            embeddings.append([0.0] * config.chroma.EMBEDDING_DIM)  # fallback zero vector

    return embeddings
