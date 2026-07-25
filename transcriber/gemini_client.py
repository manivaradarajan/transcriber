"""Gemini API wrapper: file upload and transcription via Interactions API."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from .config import MODEL_PRO

_LOG = logging.getLogger(__name__)

# Tenacity retry parameters.
_MAX_ATTEMPTS: int = 10
_WAIT_MIN_S: int = 60
_WAIT_MAX_S: int = 300


# --- Custom exceptions ---


class DailyQuotaExhaustedError(RuntimeError):
    """Raised when the Gemini API daily request quota is exhausted.

    Unlike per-minute rate limits, a daily quota cannot recover within a
    single run.  This exception is intentionally not caught by
    ``_process_page`` so it propagates to the top-level run loop and aborts
    the entire pipeline rather than marking every remaining page as failed.
    """


# --- Client construction ---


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


# --- File upload ---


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


# --- Transcription ---


def _is_daily_quota_exhausted(exc: Exception) -> bool:
    """Returns True if the exception is a non-retryable daily quota error.

    Google's API returns 429 for both per-minute rate limits (retryable after
    back-off) and daily quota exhaustion (not retryable until midnight UTC
    reset).  Daily exhaustion messages contain "daily" or "per day"; retrying
    them just burns more of the already-exhausted quota.

    Args:
        exc: The exception to inspect.

    Returns:
        True when the quota is exhausted for the day.
    """
    msg = str(exc).lower()
    return any(m in msg for m in ("daily", "per day", "per_day"))


def _is_retryable(exc: Exception) -> bool:
    """Returns True if the exception is a retryable API error.

    Covers per-minute rate-limits (HTTP 429) and transient server errors
    (5xx).  Daily quota exhaustion is explicitly excluded — retrying a daily
    quota error wastes calls and generates more 429s in the dashboard.

    Args:
        exc: The exception to inspect.

    Returns:
        True when the error is safe to retry with back-off.
    """
    if _is_daily_quota_exhausted(exc):
        return False
    markers = (
        "429", "quota", "rate limit", "resource exhausted",
        "500", "502", "503", "504", "service unavailable", "internal",
    )
    return any(m in str(exc).lower() for m in markers)


def _build_input(
    file_uri: str,
    user_input: str,
    few_shot: tuple[str, str] | None,
) -> list[dict[str, str]]:
    """Builds the input list for an Interactions API call.

    When ``few_shot`` is provided, the golden page PDF and its correct XML
    transcription are prepended so the model sees one concrete image→XML
    mapping before being asked to transcribe the target page.

    Args:
        file_uri: Gemini Files API URI for the page to transcribe.
        user_input: Short user-turn instruction text.
        few_shot: Optional ``(golden_uri, golden_xml)`` tuple.  The golden
            URI must already be uploaded to the Files API.

    Returns:
        List of input dicts ready to pass to ``interactions.create``.
    """
    items: list[dict[str, str]] = []
    if few_shot is not None:
        golden_uri, golden_xml = few_shot
        items.append(
            {"type": "document", "uri": golden_uri, "mime_type": "application/pdf"}
        )
        items.append(
            {
                "type": "text",
                "text": (
                    "EXAMPLE — correct transcription of the page above "
                    "(use this as the model for character accuracy, XML "
                    "structure, and fidelity):\n\n"
                    + golden_xml
                    + "\n\nNow transcribe the following page in exactly the same way:"
                ),
            }
        )
    items.append(
        {"type": "document", "uri": file_uri, "mime_type": "application/pdf"}
    )
    items.append({"type": "text", "text": user_input})
    return items


@retry(
    retry=retry_if_exception(_is_retryable),
    wait=wait_exponential(multiplier=1, min=_WAIT_MIN_S, max=_WAIT_MAX_S),
    stop=stop_after_attempt(_MAX_ATTEMPTS),
    before_sleep=before_sleep_log(_LOG, logging.WARNING),
    reraise=True,
)
def _call_api(
    client: genai.Client,
    model: str,
    file_uri: str,
    system_prompt: str,
    user_input: str,
    temperature: float = 0.0,
    few_shot: tuple[str, str] | None = None,
) -> str:
    """Makes a single Gemini Interactions API call with tenacity retry.

    Retries automatically on rate-limit (429) and transient server errors
    (5xx) using exponential back-off capped at ``_WAIT_MAX_S`` seconds.
    Non-retryable errors propagate immediately.

    Args:
        client: Authenticated Gemini client.
        model: Model identifier (e.g. ``"gemini-3.6-flash"``).
        file_uri: Gemini Files API URI returned by :func:`upload_pdf`.
        system_prompt: Full system instruction string.
        user_input: Short user-turn text.
        temperature: Sampling temperature passed to the model via
            ``generation_config``.  0.0 (default) enables greedy decoding.
        few_shot: Optional ``(golden_uri, golden_xml)`` pair prepended to the
            input so the model sees a correct transcription example first.

    Returns:
        Raw transcription text from the model (may be empty string).

    Raises:
        Exception: After ``_MAX_ATTEMPTS`` retries are exhausted, or
            immediately for non-retryable errors.
    """
    interaction = client.interactions.create(
        model=model,
        system_instruction=system_prompt,
        generation_config={"temperature": temperature},
        input=_build_input(file_uri, user_input, few_shot),
    )
    return interaction.output_text or ""


def transcribe_chunk(
    client: genai.Client,
    model: str,
    file_uri: str,
    system_prompt: str,
    user_input: str,
    page_label: str,
    temperature: float = 0.0,
    few_shot: tuple[str, str] | None = None,
) -> str:
    """Transcribes one PDF chunk, falling back to Pro if the primary fails.

    Tries ``model`` first (typically Flash).  If it fails after all tenacity
    retries, automatically retries the same page on :data:`.MODEL_PRO`.  If
    ``model`` is already ``MODEL_PRO``, no further fallback is attempted.

    Args:
        client: Authenticated Gemini client.
        model: Primary model identifier (e.g. ``"gemini-3.6-flash"``).
        file_uri: Gemini Files API URI returned by :func:`upload_pdf`.
        system_prompt: Full system instruction string (loaded from file).
        user_input: Short user-turn text, e.g. ``"Transcribe this page."``.
        page_label: Human-readable label for logging, e.g. ``"47"``.
        temperature: Sampling temperature forwarded to :func:`_call_api`.
        few_shot: Optional ``(golden_uri, golden_xml)`` pair forwarded to
            :func:`_call_api` to prepend a multimodal one-shot example.

    Returns:
        Raw transcription text from the model.

    Raises:
        RuntimeError: If both primary and fallback models are exhausted.
    """
    try:
        text = _call_api(
            client, model, file_uri, system_prompt, user_input,
            temperature, few_shot,
        )
        if not text.strip():
            _LOG.warning(
                "Page %s: empty response from %s.", page_label, model
            )
        return text
    except Exception as primary_exc:
        if _is_daily_quota_exhausted(primary_exc):
            raise DailyQuotaExhaustedError(
                f"Daily quota exhausted on {model} — "
                "quota resets at midnight UTC. Aborting run; resume tomorrow."
            ) from primary_exc
        if model == MODEL_PRO:
            raise RuntimeError(
                f"Page {page_label} failed on {model}: {primary_exc}"
            ) from primary_exc
        _LOG.warning(
            "Page %s: %s failed (%s) — falling back to %s.",
            page_label, model, primary_exc, MODEL_PRO,
        )

    try:
        text = _call_api(
            client, MODEL_PRO, file_uri, system_prompt, user_input,
            temperature, few_shot,
        )
        if not text.strip():
            _LOG.warning(
                "Page %s: empty response from fallback %s.",
                page_label, MODEL_PRO,
            )
        return text
    except Exception as fallback_exc:
        if _is_daily_quota_exhausted(fallback_exc):
            raise DailyQuotaExhaustedError(
                f"Daily quota exhausted on {MODEL_PRO} — "
                "quota resets at midnight UTC. Aborting run; resume tomorrow."
            ) from fallback_exc
        raise RuntimeError(
            f"Page {page_label} failed on both {model} and {MODEL_PRO}: "
            f"{fallback_exc}"
        ) from fallback_exc


def audit_transcription(
    client: genai.Client,
    model: str,
    file_uri: str,
    draft_xml: str,
    audit_prompt: str,
    page_label: str,
) -> str:
    """Runs a second auditor pass comparing draft XML against the page image.

    Constructs a user message that embeds the draft XML in ``<draft>`` tags,
    then calls the model with the auditor system prompt.  On any failure the
    draft is returned unchanged so no page is ever lost.

    The auditor always uses temperature=0.0 regardless of the primary
    transcription temperature, since the audit task is purely verificatory.

    Args:
        client: Authenticated Gemini client.
        model: Model identifier to use for the audit call.
        file_uri: Gemini Files API URI of the already-uploaded page PDF.
        draft_xml: Raw XML string produced by the primary transcription pass.
        audit_prompt: Full auditor system instruction string.
        page_label: Human-readable label for logging, e.g. ``"47"``.

    Returns:
        Audited XML string, or ``draft_xml`` unchanged if the call fails.
    """
    from .prompt import AUDIT_USER_TEXT  # local import to avoid circularity

    user_input = f"<draft>\n{draft_xml}\n</draft>\n\n{AUDIT_USER_TEXT}"
    try:
        result = _call_api(
            client,
            model,
            file_uri,
            audit_prompt,
            user_input,
            temperature=0.0,
        )
        if not result.strip():
            _LOG.warning(
                "Page %s: auditor returned empty response; keeping draft.",
                page_label,
            )
            return draft_xml
        return result
    except Exception as exc:  # noqa: BLE001
        _LOG.warning(
            "Page %s: auditor call failed (%s); keeping draft.", page_label, exc
        )
        return draft_xml
