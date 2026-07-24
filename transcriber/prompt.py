"""Loads the transcription system prompt from an external text file."""

from __future__ import annotations

from pathlib import Path

# Location of the editable prompt file, relative to the project root.
# Edit prompts/transcription_system_prompt.txt to tune transcription behaviour
# without touching any Python code.
_PROMPT_FILE = (
    Path(__file__).parent.parent / "prompts" / "transcription_system_prompt.txt"
)

# The user-facing input sent alongside the system instruction for each page.
# The system instruction (loaded below) carries all the detailed rules.
PAGE_INPUT_TEXT = "Transcribe this page."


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
