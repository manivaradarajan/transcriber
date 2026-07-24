"""JSON-backed state file for resumable transcription runs."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOG = logging.getLogger(__name__)

_STATE_VERSION = 1

# Possible per-chunk status values.
STATUS_PENDING = "pending"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"


# ---  Public API ---


def load_state(state_path: Path) -> dict[str, Any]:
    """Loads the state file, or returns a fresh empty state.

    Args:
        state_path: Path to the JSON state file.

    Returns:
        State dictionary.  Always has a ``"chunks"`` key.
    """
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            _LOG.info(
                "Resumed state from %s (%d chunks recorded).",
                state_path, len(state.get("chunks", {})),
            )
            return state
        except json.JSONDecodeError as exc:
            _LOG.warning("State file corrupt (%s); starting fresh.", exc)
    return {"version": _STATE_VERSION, "chunks": {}}


def save_state(state: dict[str, Any], state_path: Path) -> None:
    """Atomically writes the state dictionary to disk.

    Args:
        state: State dictionary to persist.
        state_path: Destination path.
    """
    state_path.write_text(
        json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def chunk_key(first: int, last: int) -> str:
    """Returns the canonical dict key for a page range.

    Args:
        first: First page number (1-indexed).
        last: Last page number (1-indexed).

    Returns:
        String key, e.g. ``"1-5"``.
    """
    return f"{first}-{last}"


def is_completed(state: dict[str, Any], first: int, last: int) -> bool:
    """Returns True if this chunk has already been successfully transcribed.

    Args:
        state: Current state dictionary.
        first: First page of chunk.
        last: Last page of chunk.

    Returns:
        True when the chunk status is ``"completed"``.
    """
    key = chunk_key(first, last)
    return state["chunks"].get(key, {}).get("status") == STATUS_COMPLETED


def mark_completed(
    state: dict[str, Any],
    first: int,
    last: int,
    output_file: str,
    state_path: Path,
) -> None:
    """Records a successful chunk transcription and persists state.

    Args:
        state: Mutable state dictionary to update in place.
        first: First page of chunk.
        last: Last page of chunk.
        output_file: Relative path to the saved XML output file.
        state_path: Path to persist the updated state.
    """
    key = chunk_key(first, last)
    state["chunks"][key] = {
        "status": STATUS_COMPLETED,
        "output_file": output_file,
        "completed_at": _utcnow(),
    }
    save_state(state, state_path)
    _LOG.debug("State: marked %s as completed.", key)


def mark_failed(
    state: dict[str, Any],
    first: int,
    last: int,
    error: str,
    state_path: Path,
) -> None:
    """Records a failed chunk and persists state.

    Args:
        state: Mutable state dictionary.
        first: First page of chunk.
        last: Last page of chunk.
        error: Short error description.
        state_path: Path to persist state.
    """
    key = chunk_key(first, last)
    state["chunks"][key] = {
        "status": STATUS_FAILED,
        "error": error,
        "failed_at": _utcnow(),
    }
    save_state(state, state_path)
    _LOG.debug("State: marked %s as failed: %s", key, error)


# ---  Private helpers ---


def _utcnow() -> str:
    """Returns the current UTC time as an ISO-8601 string.

    Returns:
        e.g. ``"2026-07-23T12:00:00Z"``.
    """
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
