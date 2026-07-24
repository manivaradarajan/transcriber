"""Utilities for splitting a PDF into fixed-size page chunks."""

from __future__ import annotations

import logging
from pathlib import Path

from pypdf import PdfReader, PdfWriter

_LOG = logging.getLogger(__name__)


# ---  Public helpers ---


def count_pages(pdf_path: Path) -> int:
    """Returns the total number of pages in a PDF.

    Args:
        pdf_path: Path to the source PDF file.

    Returns:
        Page count (1-indexed).

    Raises:
        FileNotFoundError: If the PDF does not exist.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    return len(PdfReader(str(pdf_path)).pages)


def build_chunk_ranges(
    total_pages: int,
    chunk_size: int,
    start_page: int = 1,
    end_page: int | None = None,
) -> list[tuple[int, int]]:
    """Returns a list of (first, last) page-number pairs for each chunk.

    Page numbers are 1-indexed and inclusive on both ends.

    Args:
        total_pages: Total pages in the document.
        chunk_size: Maximum pages per chunk.
        start_page: First page to include (default 1).
        end_page: Last page to include (default: total_pages).

    Returns:
        Ordered list of (start, end) tuples, e.g. [(1,5), (6,10), ...].

    Raises:
        ValueError: If start_page or end_page are out of range.
    """
    if end_page is None:
        end_page = total_pages
    if start_page < 1 or start_page > total_pages:
        raise ValueError(
            f"start_page {start_page} out of range 1–{total_pages}"
        )
    if end_page < start_page or end_page > total_pages:
        raise ValueError(
            f"end_page {end_page} out of range {start_page}–{total_pages}"
        )

    ranges: list[tuple[int, int]] = []
    first = start_page
    while first <= end_page:
        last = min(first + chunk_size - 1, end_page)
        ranges.append((first, last))
        first = last + 1
    return ranges


def extract_chunk(
    source_pdf: Path,
    first_page: int,
    last_page: int,
    output_dir: Path,
) -> Path:
    """Extracts a page range from *source_pdf* and writes it to *output_dir*.

    If the output file already exists it is returned immediately without
    re-extracting (idempotent).

    Args:
        source_pdf: Path to the source PDF.
        first_page: First page to extract (1-indexed, inclusive).
        last_page: Last page to extract (1-indexed, inclusive).
        output_dir: Directory to write the chunk PDF.

    Returns:
        Path to the extracted chunk PDF.

    Raises:
        IndexError: If a page number exceeds the document length.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    # Include the source PDF stem in the chunk name so chunks from different
    # source PDFs never collide (guards against stale chunks on re-use).
    pdf_stem = source_pdf.stem.replace(" ", "_")
    chunk_name = f"chunk-{pdf_stem}-{first_page:04d}-{last_page:04d}.pdf"
    chunk_path = output_dir / chunk_name

    if chunk_path.exists():
        _LOG.debug("Chunk already on disk: %s", chunk_path.name)
        return chunk_path

    reader = PdfReader(str(source_pdf))
    writer = PdfWriter()
    total = len(reader.pages)

    for page_num in range(first_page, last_page + 1):
        idx = page_num - 1
        if idx >= total:
            raise IndexError(
                f"Page {page_num} exceeds document length {total}"
            )
        writer.add_page(reader.pages[idx])

    with chunk_path.open("wb") as fh:
        writer.write(fh)

    _LOG.info(
        "Extracted pages %d–%d → %s", first_page, last_page, chunk_path.name
    )
    return chunk_path
