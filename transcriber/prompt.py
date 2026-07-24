"""Loads the transcription and auditor system prompts from external text files."""

from __future__ import annotations

from pathlib import Path

# Location of the editable prompt file, relative to the project root.
# Edit prompts/transcription_system_prompt.txt to tune transcription behaviour
# without touching any Python code.
_PROMPT_FILE = (
    Path(__file__).parent.parent / "prompts" / "transcription_system_prompt.txt"
)

_AUDIT_PROMPT_FILE = (
    Path(__file__).parent.parent / "prompts" / "audit_system_prompt.txt"
)

# The user-facing input sent alongside the system instruction for each page.
# The system instruction (loaded below) carries all the detailed rules.
PAGE_INPUT_TEXT = "Transcribe this page."

# Short user-turn appended after the <draft> XML block in auditor calls.
AUDIT_USER_TEXT = "Audit the draft transcription against the page image."


def load_system_prompt(path: Path | None = None) -> str:
    """Reads and returns the system prompt text.

    Args:
        path: Override the default prompt file path.  Useful in tests.

    Returns:
        The full system instruction string.

    Raises:
        FileNotFoundError: If the prompt file does not exist.
    """
    target = path or _PROMPT_FILE
    if not target.exists():
        raise FileNotFoundError(
            f"System prompt file not found: {target}\n"
            "Expected at: prompts/transcription_system_prompt.txt"
        )
    return target.read_text(encoding="utf-8").strip()


def load_audit_prompt(path: Path | None = None) -> str:
    """Reads and returns the auditor system prompt text.

    Args:
        path: Override the default audit prompt file path.  Useful in tests.

    Returns:
        The full auditor system instruction string.

    Raises:
        FileNotFoundError: If the audit prompt file does not exist.
    """
    target = path or _AUDIT_PROMPT_FILE
    if not target.exists():
        raise FileNotFoundError(
            f"Audit prompt file not found: {target}\n"
            "Expected at: prompts/audit_system_prompt.txt"
        )
    return target.read_text(encoding="utf-8").strip()
