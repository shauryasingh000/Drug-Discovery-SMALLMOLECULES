"""
Helper utilities shared across the pipeline.

Provides logging setup, directory creation, and general-purpose helpers.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

from loguru import logger


# ──────────────────────────────────────────────
# Logging setup
# ──────────────────────────────────────────────

def setup_logging(log_dir: str = "outputs", level: str = "INFO") -> None:
    """
    Configure loguru to write both to console and a JSONL file.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # Remove default handler to avoid duplication
    logger.remove()

    # Console handler with colourised output
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
               "<level>{message}</level>",
    )

    # JSONL file handler for structured log replay
    log_file = os.path.join(log_dir, "pipeline_log.jsonl")
    logger.add(
        log_file,
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {name} | {message}",
        rotation="50 MB",
        retention="30 days",
    )

    # Separate error log
    err_file = os.path.join(log_dir, "error_log.jsonl")
    logger.add(
        err_file,
        level="ERROR",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {message}",
        rotation="10 MB",
        retention="90 days",
    )

    logger.info("Logging initialised — console + JSONL files in '{}'", log_dir)


def log_json(event: str, data: dict, log_dir: str = "outputs") -> None:
    """Append a single JSONL line to the pipeline log."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "event": event,
        "data": data,
    }
    with open(os.path.join(log_dir, "pipeline_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def log_error(exception: Exception, context: str = "", log_dir: str = "outputs") -> None:
    """Log an exception to the structured error log."""
    record = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "context": context,
        "error_type": type(exception).__name__,
        "message": str(exception),
    }
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(log_dir, "error_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    logger.error("Error in {}: {} — {}", context, type(exception).__name__, exception)


def ensure_output_dirs(output_dir: str = "outputs") -> dict[str, str]:
    """
    Create all required output sub-directories and return their paths.

    Returns:
        Dict mapping logical names to absolute paths.
    """
    dirs = {
        "root": output_dir,
        "poses": os.path.join(output_dir, "poses"),
        "reports": os.path.join(output_dir, "reports"),
        "logs": output_dir,
    }
    for d in dirs.values():
        Path(d).mkdir(parents=True, exist_ok=True)
    return dirs
