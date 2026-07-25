"""CLI entry point for the Telugu Manipravala PDF transcription pipeline."""

from __future__ import annotations

import argparse
import logging
import sys

from transcriber.config import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_INTER_REQUEST_DELAY_S,
    MODEL_FLASH,
    MODEL_PRO,
    Config,
)
from transcriber.transcriber import run, run_experiment


def _build_parser() -> argparse.ArgumentParser:
    """Constructs the argument parser for the CLI.

    Returns:
        Configured :class:`argparse.ArgumentParser`.
    """
    parser = argparse.ArgumentParser(
        prog="transcribe",
        description=(
            "Transcribe a Telugu Manipravala scanned PDF page-by-page "
            "using the Gemini API."
        ),
    )

    parser.add_argument(
        "pdf",
        nargs="?",
        default="chanmed1.pdf",
        metavar="PDF",
        help="Path to the source PDF (default: chanmed1.pdf).",
    )
    parser.add_argument(
        "--model",
        default=MODEL_FLASH,
        choices=[MODEL_FLASH, MODEL_PRO],
        help=(
            f"Gemini model to use.  "
            f"'{MODEL_FLASH}' (default) is recommended: higher free-tier "
            f"daily quota (~500 RPD / 15 RPM) and strong OCR vision "
            f"performance.  '{MODEL_PRO}' offers deeper reasoning but has "
            f"very limited free-tier quota (2–5 RPM) making a 300-page run "
            f"impractical without a paid tier."
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        metavar="N",
        help=(
            f"Pages per API call (default: {DEFAULT_CHUNK_SIZE}).  "
            "1 is strongly recommended: dense commentary XML output can "
            "exceed token limits with multiple pages, and single-page focus "
            "prevents hallucinated line skips."
        ),
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_INTER_REQUEST_DELAY_S,
        metavar="SECS",
        help=(
            f"Seconds to sleep between API calls "
            f"(default: {DEFAULT_INTER_REQUEST_DELAY_S}).  "
            "5 s keeps you safely under the 15 RPM free-tier limit."
        ),
    )
    parser.add_argument(
        "--start-page",
        type=int,
        default=None,
        metavar="N",
        help="First page to process (1-indexed).  Defaults to page 1.",
    )
    parser.add_argument(
        "--end-page",
        type=int,
        default=None,
        metavar="N",
        help="Last page to process (1-indexed).  Defaults to last page.",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        metavar="DIR",
        help=(
            "Directory for per-page XML files (default: output/).  "
            "Files are named page_XXX.xml."
        ),
    )
    parser.add_argument(
        "--chunks-dir",
        default="chunks",
        metavar="DIR",
        help=(
            "Directory for temporary split PDFs (default: chunks/).  "
            "Reused across runs — no re-splitting on resume."
        ),
    )
    parser.add_argument(
        "--state-file",
        default="state.json",
        metavar="FILE",
        help=(
            "JSON file tracking completed pages (default: state.json).  "
            "Delete this file to start over from scratch."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-transcribe pages already marked completed in state.json.",
    )
    parser.add_argument(
        "--experiment",
        action="store_true",
        help=(
            "Compare Flash vs Pro on a small page range and exit.  "
            "Use --start-page / --end-page to set the range "
            "(default: pages 1–5).  Inspect the output files to decide "
            "which model to use for the full run."
        ),
    )
    parser.add_argument(
        "--suffix",
        default="",
        metavar="SUFFIX",
        help=(
            "String appended to output filenames before the extension "
            "(e.g. '_v4' → page_006_v4.xml).  Useful for prompt-iteration "
            "eval runs alongside existing outputs."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Maximum concurrent Gemini API calls (default: 1 = sequential).  "
            "5 is recommended for paid-tier use.  Free-tier users should "
            "keep this at 1 to avoid exhausting the low RPM quota.  "
            "Workers are staggered by --delay seconds at startup to avoid "
            "a burst; tenacity handles any subsequent 429s."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        metavar="T",
        help=(
            "Sampling temperature (default: 0.0 = greedy, no randomness). "
            "Raise only for experimentation."
        ),
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help=(
            "Run a second auditor API call per page that cross-checks the "
            "draft transcription against the image and removes hallucinations. "
            "Doubles API cost."
        ),
    )
    parser.add_argument(
        "--golden-page",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Page number (1-indexed) to use as a multimodal few-shot example. "
            "The page is extracted from the PDF, uploaded once, and prepended "
            "to every transcription call.  Requires --golden-xml."
        ),
    )
    parser.add_argument(
        "--golden-xml",
        default=None,
        metavar="FILE",
        help=(
            "Path to the golden XML file paired with --golden-page "
            "(e.g. page6.golden.xml).  Required when --golden-page is set."
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )

    return parser


def _configure_logging(verbose: bool) -> None:
    """Sets up logging for the CLI.

    Args:
        verbose: If True, enable DEBUG level; otherwise INFO.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


def main() -> None:
    """Parses CLI arguments and runs the transcription pipeline.

    Exits with code 1 on unhandled errors, 0 on KeyboardInterrupt
    (safe to resume).
    """
    parser = _build_parser()
    args = parser.parse_args()
    _configure_logging(args.verbose)

    if not 0.0 <= args.temperature <= 2.0:
        parser.error("--temperature must be between 0.0 and 2.0")

    if (args.golden_page is None) != (args.golden_xml is None):
        parser.error("--golden-page and --golden-xml must be used together")

    config = Config(
        pdf_path=args.pdf,
        model=args.model,
        chunk_size=args.chunk_size,
        inter_request_delay_s=args.delay,
        output_dir=args.output_dir,
        chunks_dir=args.chunks_dir,
        state_file=args.state_file,
        force=args.force,
        start_page=args.start_page,
        end_page=args.end_page,
        suffix=args.suffix,
        workers=args.workers,
        temperature=args.temperature,
        audit=args.audit,
        golden_page=args.golden_page,
        golden_xml_path=args.golden_xml,
    )

    try:
        if args.experiment:
            first = args.start_page or 1
            last = args.end_page or min(
                first + config.chunk_size * 4, 5
            )
            run_experiment(config, exp_first=first, exp_last=last)
        else:
            run(config)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print(
            "\nInterrupted.  Run again to resume — completed pages are "
            "skipped automatically."
        )
        sys.exit(0)


if __name__ == "__main__":
    main()
