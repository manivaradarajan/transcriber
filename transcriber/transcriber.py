"""Core orchestration: iterate pages, call Gemini, save results."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)

from . import gemini_client as gclient
from . import state_manager as sm
from .config import Config, MODEL_FLASH, MODEL_PRO
from .gemini_client import DailyQuotaExhaustedError
from .pdf_splitter import build_chunk_ranges, count_pages, extract_chunk
from .prompt import PAGE_INPUT_TEXT, load_audit_prompt, load_system_prompt

_LOG = logging.getLogger(__name__)
_CONSOLE = Console()


# --- Public entry points ---


def run(config: Config) -> None:
    """Runs the full transcription pipeline for the configured page range.

    Each page is extracted from the PDF, uploaded to the Gemini Files API,
    and transcribed individually.  A ``state.json`` file records completed
    pages so the run can be safely interrupted and resumed.

    When ``config.workers > 1`` a :class:`ThreadPoolExecutor` is used to
    process multiple pages concurrently.  Workers are staggered at startup
    by ``config.inter_request_delay_s`` seconds to avoid a burst; tenacity
    in :mod:`gemini_client` handles any subsequent 429 back-off.

    Args:
        config: Runtime configuration.

    Raises:
        FileNotFoundError: If the source PDF, prompt file, or golden XML
            path is missing.
        ValueError: If ``config.golden_page`` is outside the PDF page range.
    """
    pdf_path = Path(config.pdf_path)
    output_dir = Path(config.output_dir)
    chunks_dir = Path(config.chunks_dir)
    state_path = Path(config.state_file)

    output_dir.mkdir(parents=True, exist_ok=True)

    system_prompt = load_system_prompt()
    audit_prompt = load_audit_prompt() if config.audit else None
    total_pages = count_pages(pdf_path)

    _CONSOLE.print(
        f"[bold]Source PDF:[/] {pdf_path.name}  "
        f"([cyan]{total_pages}[/] pages)"
    )

    start = config.start_page or 1
    end = config.end_page or total_pages
    ranges = build_chunk_ranges(total_pages, config.chunk_size, start, end)

    _CONSOLE.print(
        f"[bold]Model:[/] {config.model}  |  "
        f"[bold]Pages/call:[/] {config.chunk_size}  |  "
        f"[bold]API calls:[/] {len(ranges)}  |  "
        f"[bold]Workers:[/] {config.workers}  |  "
        f"[bold]Delay:[/] {config.inter_request_delay_s}s"
    )

    client = gclient.build_client()
    few_shot = _setup_few_shot(
        config=config,
        pdf_path=pdf_path,
        chunks_dir=chunks_dir,
        client=client,
        total_pages=total_pages,
    )

    state = sm.load_state(state_path)

    already_done = sum(
        1 for first, last in ranges if sm.is_completed(state, first, last)
    )

    pending = [
        (first, last)
        for first, last in ranges
        if not sm.is_completed(state, first, last) or config.force
    ]

    calls_per_page = 2 if config.audit else 1
    expected_calls = len(pending) * calls_per_page
    _CONSOLE.print(
        f"[green]{already_done}[/] already done, "
        f"[yellow]{len(ranges) - already_done}[/] remaining.  "
        f"[bold]Expected API calls:[/] {expected_calls}"
        f"{' (2× — audit enabled)' if config.audit else ''}.\n"
    )

    state_lock = threading.Lock()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=_CONSOLE,
        transient=False,
    ) as progress:
        task = progress.add_task("Transcribing …", total=len(ranges))
        progress.advance(task, already_done)

        try:
            if config.workers == 1:
                _run_sequential(
                    pending=pending,
                    config=config,
                    client=client,
                    system_prompt=system_prompt,
                    audit_prompt=audit_prompt,
                    few_shot=few_shot,
                    pdf_path=pdf_path,
                    output_dir=output_dir,
                    chunks_dir=chunks_dir,
                    state=state,
                    state_path=state_path,
                    state_lock=state_lock,
                    progress=progress,
                    task=task,
                )
            else:
                _run_parallel(
                    pending=pending,
                    config=config,
                    client=client,
                    system_prompt=system_prompt,
                    audit_prompt=audit_prompt,
                    few_shot=few_shot,
                    pdf_path=pdf_path,
                    output_dir=output_dir,
                    chunks_dir=chunks_dir,
                    state=state,
                    state_path=state_path,
                    state_lock=state_lock,
                    progress=progress,
                    task=task,
                )
        except DailyQuotaExhaustedError as exc:
            _CONSOLE.print(
                f"\n[bold red]Daily quota exhausted.[/]  {exc}\n"
                "All completed pages are saved.  "
                "Resume tomorrow with the same command — "
                "completed pages will be skipped automatically."
            )
            _print_summary(state, ranges, output_dir)
            return

    _print_summary(state, ranges, output_dir)


def run_experiment(
    config: Config,
    exp_first: int = 1,
    exp_last: int = 5,
) -> None:
    """Runs the same pages through both Flash and Pro for side-by-side comparison.

    Outputs go to ``output/experiment-flash-page-*.xml`` and
    ``output/experiment-pro-page-*.xml`` so you can compare them manually
    and choose the model for the full run.

    When ``config.golden_page`` and ``config.golden_xml_path`` are both set,
    a multimodal few-shot example is uploaded and passed to every transcription
    call, exactly as in the normal :func:`run` path.

    Args:
        config: Base configuration (model field is overridden internally).
        exp_first: First page of the experiment range (default 1).
        exp_last: Last page of the experiment range (default 5).

    Raises:
        FileNotFoundError: If ``config.golden_xml_path`` does not exist on disk.
        ValueError: If ``config.golden_page`` is outside the PDF page range.
    """
    pdf_path = Path(config.pdf_path)
    output_dir = Path(config.output_dir)
    chunks_dir = Path(config.chunks_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    system_prompt = load_system_prompt()
    total_pages = count_pages(pdf_path)
    ranges = build_chunk_ranges(
        total_pages, config.chunk_size, exp_first, exp_last
    )

    _CONSOLE.print(
        f"[bold yellow]Experiment mode:[/] comparing Flash vs Pro "
        f"on pages {exp_first}–{exp_last}  ({len(ranges)} call(s) each)"
    )

    client = gclient.build_client()
    few_shot = _setup_few_shot(
        config=config,
        pdf_path=pdf_path,
        chunks_dir=chunks_dir,
        client=client,
        total_pages=total_pages,
    )

    for model_id, tag in [(MODEL_FLASH, "flash"), (MODEL_PRO, "pro")]:
        _CONSOLE.print(f"\n[bold]--- {model_id} ---[/]")
        for first, last in ranges:
            label = sm.chunk_key(first, last)
            chunk_pdf = extract_chunk(pdf_path, first, last, chunks_dir)
            file_uri = gclient.upload_pdf(client, chunk_pdf)
            text = gclient.transcribe_chunk(
                client=client,
                model=model_id,
                file_uri=file_uri,
                system_prompt=system_prompt,
                user_input=PAGE_INPUT_TEXT,
                page_label=label,
                temperature=config.temperature,
                few_shot=few_shot,
            )
            out_path = output_dir / f"experiment-{tag}-page-{first:03d}.xml"
            out_path.write_text(text, encoding="utf-8")
            _CONSOLE.print(f"  [cyan]{out_path.name}[/]")
            time.sleep(config.inter_request_delay_s)

    _CONSOLE.print(
        "\n[bold green]Experiment complete.[/]  "
        f"Compare flash vs pro files in [cyan]{output_dir}/[/] "
        "to choose your model for the full run."
    )


# --- Private: setup helpers ---


def _setup_few_shot(
    *,
    config: Config,
    pdf_path: Path,
    chunks_dir: Path,
    client: gclient.genai.Client,
    total_pages: int,
) -> tuple[str, str] | None:
    """Validates golden-page config, uploads the example, and returns few-shot data.

    Called by both :func:`run` and :func:`run_experiment` so validation and
    upload logic live in exactly one place.

    Args:
        config: Runtime configuration.
        pdf_path: Path to the source PDF.
        chunks_dir: Directory for temporary chunk PDFs.
        client: Authenticated Gemini client.
        total_pages: Total page count of the PDF, used for bounds checking.

    Returns:
        A ``(golden_uri, golden_xml)`` pair ready for use as a few-shot
        example, or ``None`` when neither or only one of
        ``config.golden_page`` / ``config.golden_xml_path`` is set.

    Raises:
        FileNotFoundError: If ``config.golden_xml_path`` does not exist on
            disk.
        ValueError: If ``config.golden_page`` is outside the PDF page range.
    """
    both_set = (
        config.golden_page is not None and config.golden_xml_path is not None
    )
    either_set = (
        config.golden_page is not None or config.golden_xml_path is not None
    )
    if not both_set:
        if either_set:
            _LOG.warning(
                "Few-shot skipped: both --golden-page and --golden-xml must "
                "be supplied together (got only one)."
            )
        return None

    golden_xml_file = Path(config.golden_xml_path)  # type: ignore[arg-type]
    if not golden_xml_file.exists():
        raise FileNotFoundError(
            f"Golden XML file not found: {config.golden_xml_path}"
        )

    if not 1 <= config.golden_page <= total_pages:  # type: ignore[operator]
        raise ValueError(
            f"--golden-page {config.golden_page} is out of range "
            f"(PDF has {total_pages} pages)."
        )

    golden_xml = golden_xml_file.read_text(encoding="utf-8").strip()
    golden_chunk = extract_chunk(
        pdf_path, config.golden_page, config.golden_page, chunks_dir
    )
    _CONSOLE.print(
        f"[bold]Few-shot:[/] uploading page {config.golden_page} "
        f"as golden example …"
    )
    golden_uri = gclient.upload_pdf(client, golden_chunk)
    _LOG.debug("Golden URI: %s", golden_uri)
    _CONSOLE.print("  [green]Done.[/]")
    return (golden_uri, golden_xml)


# --- Private: sequential and parallel execution paths ---


def _run_sequential(
    *,
    pending: list[tuple[int, int]],
    config: Config,
    client: gclient.genai.Client,
    system_prompt: str,
    audit_prompt: str | None,
    few_shot: tuple[str, str] | None,
    pdf_path: Path,
    output_dir: Path,
    chunks_dir: Path,
    state: dict[str, Any],
    state_path: Path,
    state_lock: threading.Lock,
    progress: Progress,
    task: Any,
) -> None:
    """Processes pending pages one at a time with an inter-request delay.

    Args:
        pending: Ordered list of ``(first, last)`` page ranges to process.
        config: Runtime configuration.
        client: Authenticated Gemini client.
        system_prompt: Loaded system prompt string.
        audit_prompt: Loaded auditor system prompt string, or None if auditing
            is disabled.
        few_shot: Optional ``(golden_uri, golden_xml)`` pair for multimodal
            one-shot prompting, or None to skip.
        pdf_path: Path to the source PDF.
        output_dir: Directory for XML output files.
        chunks_dir: Directory for temporary chunk PDFs.
        state: Mutable state dictionary shared with the caller.
        state_path: Path to the state JSON file.
        state_lock: Lock serialising state writes (unused in sequential
            mode but kept for interface consistency).
        progress: Rich Progress instance.
        task: Rich task ID for progress updates.
    """
    first_call = True
    for first, last in pending:
        label = sm.chunk_key(first, last)
        progress.update(task, description=f"Page {label} — extracting …")

        if not first_call:
            time.sleep(config.inter_request_delay_s)
        first_call = False

        try:
            _process_page(
                first=first,
                last=last,
                startup_delay=0.0,
                pdf_path=pdf_path,
                output_dir=output_dir,
                chunks_dir=chunks_dir,
                model=config.model,
                suffix=config.suffix,
                client=client,
                system_prompt=system_prompt,
                temperature=config.temperature,
                audit_prompt=audit_prompt,
                few_shot=few_shot,
                state=state,
                state_path=state_path,
                state_lock=state_lock,
            )
        except DailyQuotaExhaustedError:
            raise  # let run() handle the user-facing message and exit
        progress.advance(task)
        progress.update(task, description=f"Page {label} — done.")


def _run_parallel(
    *,
    pending: list[tuple[int, int]],
    config: Config,
    client: gclient.genai.Client,
    system_prompt: str,
    audit_prompt: str | None,
    few_shot: tuple[str, str] | None,
    pdf_path: Path,
    output_dir: Path,
    chunks_dir: Path,
    state: dict[str, Any],
    state_path: Path,
    state_lock: threading.Lock,
    progress: Progress,
    task: Any,
) -> None:
    """Processes pending pages with a ThreadPoolExecutor.

    Workers are staggered at startup: worker slot ``i`` sleeps
    ``(i % workers) * delay`` seconds before its first API call, spreading
    the initial burst across the delay window.  Tenacity handles any
    subsequent 429s via exponential back-off.

    Args:
        pending: List of ``(first, last)`` page ranges to process.
        config: Runtime configuration (``workers`` and
            ``inter_request_delay_s`` are read here).
        client: Authenticated Gemini client.
        system_prompt: Loaded system prompt string.
        audit_prompt: Loaded auditor system prompt string, or None if auditing
            is disabled.
        few_shot: Optional ``(golden_uri, golden_xml)`` pair for multimodal
            one-shot prompting, or None to skip.
        pdf_path: Path to the source PDF.
        output_dir: Directory for XML output files.
        chunks_dir: Directory for temporary chunk PDFs.
        state: Mutable state dictionary.
        state_path: Path to the state JSON file.
        state_lock: Lock serialising state writes across threads.
        progress: Rich Progress instance (thread-safe).
        task: Rich task ID for progress updates.
    """
    shared: dict[str, Any] = dict(
        pdf_path=pdf_path,
        output_dir=output_dir,
        chunks_dir=chunks_dir,
        model=config.model,
        suffix=config.suffix,
        client=client,
        system_prompt=system_prompt,
        temperature=config.temperature,
        audit_prompt=audit_prompt,
        few_shot=few_shot,
        state=state,
        state_path=state_path,
        state_lock=state_lock,
    )

    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        futures = {
            pool.submit(
                _process_page,
                first=first,
                last=last,
                startup_delay=(
                    (i % config.workers) * config.inter_request_delay_s
                ),
                **shared,
            ): (first, last)
            for i, (first, last) in enumerate(pending)
        }
        quota_error: DailyQuotaExhaustedError | None = None
        for fut in as_completed(futures):
            first, last = futures[fut]
            try:
                fut.result()
            except DailyQuotaExhaustedError as exc:
                quota_error = exc
                for pending_fut in futures:
                    pending_fut.cancel()
            except Exception as exc:  # noqa: BLE001
                _LOG.error(
                    "Unhandled exception on page %s: %s",
                    sm.chunk_key(first, last), exc,
                )
            progress.advance(task)

    if quota_error:
        raise quota_error


# --- Private: per-page worker ---


def _process_page(
    *,
    first: int,
    last: int,
    startup_delay: float,
    pdf_path: Path,
    output_dir: Path,
    chunks_dir: Path,
    model: str,
    suffix: str,
    client: gclient.genai.Client,
    system_prompt: str,
    temperature: float,
    audit_prompt: str | None,
    few_shot: tuple[str, str] | None,
    state: dict[str, Any],
    state_path: Path,
    state_lock: threading.Lock,
) -> None:
    """Extracts, uploads, and transcribes one page, then persists the result.

    This function is the unit of work for both sequential and parallel
    execution paths.  All filesystem writes except the state file are
    inherently per-page and require no locking.  State mutations are
    serialised with ``state_lock``.

    When ``audit_prompt`` is provided, a second API call re-examines the
    draft transcription against the uploaded image and removes hallucinated
    words before the result is written to disk.

    Args:
        first: First page number (1-indexed, inclusive).
        last: Last page number (1-indexed, inclusive).
        startup_delay: Seconds to sleep before making the first API call.
            Used to stagger parallel workers at startup.
        pdf_path: Path to the source PDF.
        output_dir: Directory for XML output files.
        chunks_dir: Directory for temporary chunk PDFs.
        model: Primary Gemini model identifier.
        suffix: Filename suffix, e.g. ``"_v4"``.
        client: Authenticated Gemini client.
        system_prompt: Loaded system prompt string.
        temperature: Sampling temperature forwarded to the transcription call.
        audit_prompt: Loaded auditor system prompt string, or None to skip the
            audit pass.
        few_shot: Optional ``(golden_uri, golden_xml)`` pair forwarded to
            :func:`transcribe_chunk` for multimodal one-shot prompting.
        state: Shared mutable state dictionary.
        state_path: Path to the state JSON file.
        state_lock: Lock protecting ``state`` mutations and file writes.
    """
    if startup_delay > 0:
        _LOG.debug(
            "Page %s: stagger delay %.1fs.", sm.chunk_key(first, last),
            startup_delay,
        )
        time.sleep(startup_delay)

    label = sm.chunk_key(first, last)
    chunk_pdf = extract_chunk(pdf_path, first, last, chunks_dir)
    file_uri = gclient.upload_pdf(client, chunk_pdf)

    try:
        draft_xml = gclient.transcribe_chunk(
            client=client,
            model=model,
            file_uri=file_uri,
            system_prompt=system_prompt,
            user_input=PAGE_INPUT_TEXT,
            page_label=label,
            temperature=temperature,
            few_shot=few_shot,
        )
    except DailyQuotaExhaustedError:
        raise  # propagate to abort the entire run — do not mark as failed
    except RuntimeError as exc:
        _LOG.error("Page %s failed: %s", label, exc)
        with state_lock:
            sm.mark_failed(state, first, last, str(exc), state_path)
        return

    if audit_prompt:
        text = gclient.audit_transcription(
            client=client,
            model=model,
            file_uri=file_uri,
            draft_xml=draft_xml,
            audit_prompt=audit_prompt,
            page_label=label,
        )
    else:
        text = draft_xml

    out_name = f"page_{first:03d}{suffix}.xml"
    (output_dir / out_name).write_text(text, encoding="utf-8")
    _LOG.info("Saved → %s", out_name)

    with state_lock:
        sm.mark_completed(state, first, last, out_name, state_path)


# --- Private helpers ---


def _print_summary(
    state: dict[str, Any],
    ranges: list[tuple[int, int]],
    output_dir: Path,
) -> None:
    """Prints a final run summary to the console.

    Args:
        state: Current state dictionary.
        ranges: All page ranges that were attempted.
        output_dir: Directory containing output files.
    """
    done = [r for r in ranges if sm.is_completed(state, r[0], r[1])]
    failed = [
        r for r in ranges
        if state["chunks"].get(
            sm.chunk_key(r[0], r[1]), {}
        ).get("status") == sm.STATUS_FAILED
    ]

    _CONSOLE.print(
        f"\n[bold]Done.[/]  "
        f"[green]{len(done)}[/] completed, "
        f"[red]{len(failed)}[/] failed."
    )
    if failed:
        keys = [sm.chunk_key(first, last) for first, last in failed]
        _CONSOLE.print(
            f"[red]Failed pages:[/] {', '.join(keys)}\n"
            "Re-run without --force to skip completed pages and retry "
            "only the failed ones."
        )
    if done:
        _CONSOLE.print(f"Output files in [cyan]{output_dir}/[/]")
