"""Gemini API wrapper: file upload and transcription via Interactions API."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai

_LOG = logging.getLogger(__name__)

# Exponential-backoff parameters for rate-limit (HTTP 429) retries.
_BASE_RATE_LIMIT_DELAY_S: int = 60
_MAX_RATE_LIMIT_DELAY_S: int = 300

# Flat retry delay for transient server errors (5xx).
_SERVER_ERROR_SLEEP_S: int = 30

_MAX_RETRIES: int = 20


# ---  Client construction ---


def build_client() -> genai.Client:
    """Builds an authenticated Gemini client from the environment.

    Loads ``GEMINI_API_KEY`` from a ``.env`` file if present.

    Returns:
        Configured :class:`google.genai.Client`.

    Raises:
        ValueError: If ``GEMINI_API_KEY`` is not set.
    """
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found.  Set it in .env or the environment."
        )
    return genai.Client(api_key=api_key)


# ---  File upload ---


def upload_pdf(client: genai.Client, pdf_path: Path) -> str:
    """Uploads a PDF to the Gemini Files API and returns its URI.

    Uploaded files are stored for 48 hours.

    Args:
        client: Authenticated Gemini client.
        pdf_path: Local path to the PDF (single page or small chunk).

    Returns:
        The ``uri`` string of the uploaded file.
    """
    _LOG.info("Uploading %s …", pdf_path.name)
    uploaded = client.files.upload(file=str(pdf_path))
    _LOG.info("Uploaded → %s", uploaded.uri)
    return uploaded.uri


# ---  Transcription ---


def transcribe_chunk(
    client: genai.Client,
    model: str,
    file_uri: str,
    system_prompt: str,
    user_input: str,
    page_label: str,
) -> str:
    """Sends one PDF chunk to Gemini and returns the transcription text.

    Uses the system_instruction field for the detailed OCR rules, keeping
    the user turn minimal.  Retries with exponential back-off on rate
    limits (HTTP 429) and flat delay on transient server errors (5xx).

    Args:
        client: Authenticated Gemini client.
        model: Model identifier (e.g. ``"gemini-3.6-flash"``).
        file_uri: Gemini Files API URI returned by :func:`upload_pdf`.
        system_prompt: Full system instruction string (loaded from file).
        user_input: Short user-turn text, e.g. ``"Transcribe this page."``.
        page_label: Human-readable label for logging, e.g. ``"47"``.

    Returns:
        Raw transcription text from the model.

    Raises:
        RuntimeError: If all retries are exhausted.
    """
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            interaction = client.interactions.create(
                model=model,
                system_instruction=system_prompt,
                input=[
                    {
                        "type": "document",
                        "uri": file_uri,
                        "mime_type": "application/pdf",
                    },
                    {"type": "text", "text": user_input},
                ],
            )
            text = interaction.output_text or ""
            if not text.strip():
                _LOG.warning(
                    "Page %s: model returned empty response "
                    "(attempt %d/%d).",
                    page_label, attempt, _MAX_RETRIES,
                )
            return text

        except Exception as exc:  # noqa: BLE001
            exc_str = str(exc)
            if _is_rate_limit(exc_str):
                delay = min(
                    _BASE_RATE_LIMIT_DELAY_S * (2 ** (attempt - 1)),
                    _MAX_RATE_LIMIT_DELAY_S,
                )
                _LOG.warning(
                    "Rate limit on page %s (attempt %d/%d). "
                    "Waiting %ds before retry …",
                    page_label, attempt, _MAX_RETRIES, delay,
                )
                time.sleep(delay)
            elif _is_server_error(exc_str):
                _LOG.warning(
                    "Server error on page %s (attempt %d/%d): %s. "
                    "Waiting %ds …",
                    page_label, attempt, _MAX_RETRIES,
                    exc, _SERVER_ERROR_SLEEP_S,
                )
                time.sleep(_SERVER_ERROR_SLEEP_S)
            else:
                raise

    raise RuntimeError(
        f"Transcription of page {page_label} failed after "
        f"{_MAX_RETRIES} retries."
    )


# ---  Private helpers ---


def _is_rate_limit(exc_str: str) -> bool:
    """Returns True if the exception string indicates a rate-limit error.

    Args:
        exc_str: String representation of the caught exception.

    Returns:
        True when the error appears to be HTTP 429 / quota exhaustion.
    """
    markers = ("429", "quota", "rate limit", "resource exhausted")
    return any(m in exc_str.lower() for m in markers)


def _is_server_error(exc_str: str) -> bool:
    """Returns True if the exception string indicates a transient server error.

    Args:
        exc_str: String representation of the caught exception.

    Returns:
        True when the error appears to be a 5xx / service-unavailable error.
    """
    markers = ("500", "502", "503", "504", "service unavailable", "internal")
    return any(m in exc_str.lower() for m in markers)
