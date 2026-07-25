"""Runtime configuration for the transcription pipeline."""

from __future__ import annotations

from dataclasses import dataclass

# ---  Model identifiers ---

#: Fast model with high free-tier daily quota; recommended primary choice.
#: Flash models are heavily trained on vision tasks and perform on par with
#: Pro for document OCR while offering ~15 RPM vs Pro's 2–5 RPM.
MODEL_FLASH = "gemini-3.6-flash"

#: Most capable model; use only when Flash measurably under-performs on a
#: specific page type (e.g., extremely degraded scans).
MODEL_PRO = "gemini-3.1-pro-preview"

# ---  Pipeline defaults ---

#: Pages per API call.
#:
#: **1 is strongly recommended** for this book:
#:   - Dense Telugu commentary with full XML tagging generates heavy output
#:     tokens; 5+ pages risks hitting the output-token limit mid-page.
#:   - Single-page focus prevents context drift and hallucinated line skips.
#:   - Isolated failures: only the affected page is retried.
#:   - 300 calls at 5-second spacing ≈ 25 minutes – well within Flash's
#:     daily free-tier quota of ~500 RPD / 15 RPM.
DEFAULT_CHUNK_SIZE = 1

#: Seconds to sleep between every successful API call to stay under
#: the 15 RPM free-tier limit (4 s ≈ 15 RPM; 5 s gives a safety margin).
DEFAULT_INTER_REQUEST_DELAY_S: float = 5.0


# ---  Config dataclass ---


@dataclass
class Config:
    """All tuneable parameters for one transcription run.

    Attributes:
        pdf_path: Path to the source PDF file.
        model: Gemini model identifier to use.
        chunk_size: Number of pages per API call (default 1).
        inter_request_delay_s: Seconds to sleep between API calls.
        output_dir: Directory where per-page XML files are saved.
        chunks_dir: Directory for temporary split PDFs.
        state_file: JSON file tracking progress for resume support.
        force: If True, re-transcribe pages that are already done.
        start_page: First page to process (1-indexed, inclusive).
            None means start from page 1.
        end_page: Last page to process (1-indexed, inclusive).
            None means process to the last page.
        suffix: Optional string appended to output filenames before the
            extension (e.g. "_v4" → page_006_v4.xml).  Empty string means
            no suffix (standard page_006.xml).
        workers: Maximum concurrent Gemini API calls.  1 = sequential
            (safe default).  5 is recommended for paid-tier use.
        temperature: Sampling temperature for the model. 0.0 (default) forces
            greedy decoding and eliminates output randomness, which reduces
            hallucinations.
        audit: If True, run a second "auditor" API call per page that compares
            the draft transcription against the image and removes hallucinated
            words. Doubles API cost and latency.
        golden_page: Page number (1-indexed) to use as a multimodal few-shot
            example.  The page is extracted from the PDF, uploaded once, and
            prepended to every transcription call so the model sees a correct
            image→XML mapping before transcribing each new page.  None = no
            few-shot example.
        golden_xml_path: Path to the golden XML file that pairs with
            ``golden_page``.  Required when ``golden_page`` is set.
    """

    pdf_path: str = "chanmed1.pdf"
    model: str = MODEL_FLASH
    chunk_size: int = DEFAULT_CHUNK_SIZE
    inter_request_delay_s: float = DEFAULT_INTER_REQUEST_DELAY_S
    output_dir: str = "output"
    chunks_dir: str = "chunks"
    state_file: str = "state.json"
    force: bool = False
    start_page: int | None = None
    end_page: int | None = None
    suffix: str = ""
    workers: int = 1
    temperature: float = 0.0
    audit: bool = False
    golden_page: int | None = None
    golden_xml_path: str | None = None
