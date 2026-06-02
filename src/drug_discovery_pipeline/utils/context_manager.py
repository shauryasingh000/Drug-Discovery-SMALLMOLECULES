"""
Token counting and context-window management utilities.

Key responsibilities:
- Count tokens using tiktoken (cl100k_base encoding).
- Automatically chunk large text inputs to stay within the per-call budget.
- Summarise or truncate inputs that exceed MAX_CONTEXT_TOKENS.
"""

from __future__ import annotations

import textwrap
from typing import Any

import tiktoken

from config import config


# ──────────────────────────────────────────────
# Token counting
# ──────────────────────────────────────────────

class TokenCounter:
    """
    Wraps tiktoken to count tokens for any string.

    Uses the cl100k_base encoding which matches the tokeniser
    used by qwen2.5 and gemma2 families.
    """

    def __init__(self, encoding_name: str = "cl100k_base") -> None:
        self.encoding = tiktoken.get_encoding(encoding_name)

    def count(self, text: str) -> int:
        """Return the number of tokens in *text*."""
        return len(self.encoding.encode(text))

    def count_dict(self, data: dict[str, Any]) -> int:
        """Tokenise a JSON-serialised dict (approximate)."""
        import json
        return self.count(json.dumps(data, ensure_ascii=False))


_counter = TokenCounter()  # module-level singleton


def count_tokens(text: str) -> int:
    """Convenience wrapper for the module-level counter."""
    return _counter.count(text)


def count_dict_tokens(data: dict[str, Any]) -> int:
    """Tokenise a dict by JSON-serialising it first."""
    return _counter.count_dict(data)


# ──────────────────────────────────────────────
# Context management
# ──────────────────────────────────────────────

def prepare_llm_input(
    data: dict[str, Any],
    system_prompt: str,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """
    Prepare an LLM call input that respects the context-window budget.

    Algorithm:
    1.  Count tokens in the combined system prompt + serialised data.
    2.  If total exceeds *max_tokens* (default 8 000), iteratively
        truncate the least-critical keys until under budget.
    3.  Return a compact dict with an ``_input_truncated`` flag if any
        truncation occurred.

    Truncation priority (lowest → highest):
        - literature_batches  (raw text)
        - alternative_targets (verbose descriptions)
        - evidence_summary
        - rationale
    """
    max_tokens = max_tokens or config.model.MAX_CONTEXT_TOKENS
    system_tokens = count_tokens(system_prompt)
    budget = max_tokens - system_tokens - 500  # reserve for JSON overhead

    # Fast path: already fits
    data_tokens = count_dict_tokens(data)
    if data_tokens <= budget:
        data["_input_truncated"] = False
        return data

    # --- Truncation logic ---
    data["_input_truncated"] = True

    # 1. Drop raw literature batches first
    if "literature_batches" in data:
        batches = data.pop("literature_batches")
        data["literature_summary"] = _summarise_batches(batches)

    # 2. Compress alternative_targets
    if "alternative_targets" in data and data["alternative_targets"]:
        alts = data["alternative_targets"]
        if len(alts) > 3:
            data["alternative_targets"] = alts[:3]

    # 3. Truncate long string fields
    for key in list(data.keys()):
        if isinstance(data.get(key), str) and len(data[key]) > 2000:
            data[key] = data[key][:2000] + "… [truncated]"

    # 4. Still over? Remove fields in reverse priority
    data_tokens = count_dict_tokens(data)
    if data_tokens > budget:
        low_priority = [
            "retrieval_timestamp", "total_papers_reviewed",
            "total_patents_reviewed", "estimated_duration_minutes",
        ]
        for key in low_priority:
            if key in data:
                data.pop(key)
                data_tokens = count_dict_tokens(data)
                if data_tokens <= budget:
                    break

    return data


def _summarise_batches(batches: list[dict[str, Any]]) -> str:
    """
    Compress a list of literature batch dicts into a short summary string.
    Keeps only gene names, PMIDs, and a one-line takeaway per batch.
    """
    lines: list[str] = []
    for batch in batches:
        citations = batch.get("literature_citations", [])
        summary = (batch.get("evidence_summary", "") or "")[:200]
        line = f"Citations: {', '.join(citations[:5])}. {summary}"
        lines.append(line)
    return " | ".join(lines)


def sliding_window_chunks(
    texts: list[str],
    max_tokens: int | None = None,
    overlap_ratio: float = 0.15,
) -> list[str]:
    """
    Split a list of texts into chunks that each fit within *max_tokens*.

    Uses a sliding window with configurable token overlap between adjacent
    chunks to preserve cross-boundary context.

    Returns:
        List of chunk strings.
    """
    max_tokens = max_tokens or config.model.MAX_CONTEXT_TOKENS
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    overlap: list[str] = []
    overlap_tokens = 0

    for text in texts:
        t = count_tokens(text)

        # If a single text exceeds the budget, split it by sentences
        if t > max_tokens:
            sentences = text.split(". ")
            sub_chunk: list[str] = []
            sub_tokens = 0
            for sent in sentences:
                st = count_tokens(sent) + 1
                if sub_tokens + st > max_tokens:
                    chunk_text = ". ".join(sub_chunk) + "."
                    chunks.append(chunk_text)
                    # Keep overlap
                    overlap = sub_chunk[-max(1, int(len(sub_chunk) * overlap_ratio)):]
                    overlap_tokens = sum(count_tokens(s) for s in overlap)
                    sub_chunk = list(overlap)
                    sub_tokens = overlap_tokens
                sub_chunk.append(sent)
                sub_tokens += st
            if sub_chunk:
                chunks.append(". ".join(sub_chunk) + ".")
            continue

        if current_tokens + t > max_tokens:
            # Flush current chunk
            if current:
                chunks.append("\n".join(current))
                # Build overlap for next chunk
                n_overlap = max(1, int(len(current) * overlap_ratio))
                overlap = current[-n_overlap:]
                overlap_tokens = sum(count_tokens(s) for s in overlap)
            current = list(overlap)
            current_tokens = overlap_tokens

        current.append(text)
        current_tokens += t

    # Flush remainder
    if current:
        chunks.append("\n".join(current))

    return chunks
