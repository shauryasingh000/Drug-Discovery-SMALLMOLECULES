"""
JSON validation and retry logic for LLM outputs.

Every agent response passes through ``validate_and_parse`` which:
1. Strips markdown code-block wrappers.
2. Parses the raw string as JSON.
3. Validates against the provided Pydantic model.
4. Retries up to N times with increasingly strict hints on failure.
"""

from __future__ import annotations

import json
import re
from typing import Any, Type

from pydantic import BaseModel, ValidationError

from config import config
from utils.prompts import JSON_RETRY_PROMPT, JSON_ENFORCEMENT_SUFFIX

logger = __import__("loguru").logger


# ──────────────────────────────────────────────
# Validator
# ──────────────────────────────────────────────

class JSONValidator:
    """Validate and auto-retry LLM JSON responses against Pydantic schemas."""

    MARKDOWN_BLOCK_RE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL)
    MAX_RETRIES: int = config.model.JSON_RETRY_ATTEMPTS

    @classmethod
    def clean_response(cls, raw: str) -> str:
        """Strip markdown code-block fences and leading/trailing whitespace."""
        raw = raw.strip()
        match = cls.MARKDOWN_BLOCK_RE.match(raw)
        if match:
            return match.group(1).strip()
        # Also handle cases where model writes ```json without closing
        raw = re.sub(r"^```json\s*", "", raw)
        raw = re.sub(r"^```\s*", "", raw)
        raw = re.sub(r"```\s*$", "", raw)
        return raw.strip()

    @classmethod
    def validate_and_parse(
        cls,
        response: str,
        schema: Type[BaseModel],
        client_call=None,
        prompt_history: list[dict] | None = None,
    ) -> dict[str, Any]:
        """
        Parse *response* as JSON and validate against *schema*.

        If parsing or validation fails, retry up to ``MAX_RETRIES`` times
        by re-invoking *client_call* with a stricter prompt.

        Parameters
        ----------
        response : str
            Raw string returned by the LLM.
        schema : Type[BaseModel]
            Pydantic model to validate against.
        client_call : callable, optional
            Async/sync function that re-sends the prompt to the LLM.
            If ``None``, retries are not possible.
        prompt_history : list, optional
            Conversation history for context during retries.

        Returns
        -------
        dict
            Validated dictionary matching *schema*.

        Raises
        ------
        ValueError
            If all retry attempts are exhausted.
        """
        cleaned = cls.clean_response(response)
        attempt = 0
        last_error: str = ""

        while attempt <= cls.MAX_RETRIES:
            try:
                data = json.loads(cleaned)
                # Validate with Pydantic
                schema.model_validate(data)
                logger.debug("JSON validated successfully on attempt {}", attempt + 1)
                return data
            except json.JSONDecodeError as exc:
                last_error = f"JSON decode error: {exc}"
                logger.warning("JSON parse failed (attempt {}): {}", attempt + 1, last_error)
            except ValidationError as exc:
                last_error = f"Pydantic validation error: {exc}"
                logger.warning("Schema validation failed (attempt {}): {}", attempt + 1, last_error)

            attempt += 1

            # Build retry prompt with the specific error as a hint
            retry_prompt = JSON_RETRY_PROMPT + (
                f"\n\nSpecific error from last attempt: {last_error}"
            )

            if client_call is None or attempt > cls.MAX_RETRIES:
                break

            # Re-call the LLM with the retry prompt appended
            logger.info("Retrying LLM call with stricter prompt (attempt {}/{})", attempt, cls.MAX_RETRIES)
            try:
                fresh_response = client_call(retry_prompt)
                cleaned = cls.clean_response(fresh_response)
            except Exception as exc:
                last_error = f"LLM retry call failed: {exc}"
                logger.error(last_error)
                break

        # All attempts exhausted
        raise ValueError(
            f"Failed to produce valid JSON after {cls.MAX_RETRIES + 1} attempts. "
            f"Last error: {last_error}"
        )

    @classmethod
    def validate_response_string(cls, response: str) -> dict[str, Any]:
        """
        Quick validation without retries — returns parsed dict or raises.
        Useful when the caller handles retries externally.
        """
        cleaned = cls.clean_response(response)
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON response: {exc}") from exc
