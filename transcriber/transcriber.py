"""Core orchestration: iterate pages, call Gemini, save results."""

from __future__ import annotations

import logging
import time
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
from .pdf_splitter import build_chunk_ranges, count_pages, extract_chunk
from .prompt import PAGE_INPUT_TEXT, load_system_prompt

_LOG = logging.getLogger(__name__)
_CONSOLE = Console()


# ---  Public entry points ---


def run(config: Config) -> None:
    """Runs the full transcription pipeline for the configured page range.

    Each page is extracted from the PDF, uploaded to the Gemini Files API,
    and transcribed individually.  A ``state.json`` file records completed
    pages so the run can be safely interrupted and resumed.

    Args:
        config: Runtime configuration.

    Raises:
        FileNotFoundError: If the source PDF or prompt file is missing.
        RuntimeError: If a page fails after all retries.
    """
    pdf_path = Path(config.pdf_path)
    output_dir = Path(config.output_dir)
    chunks_dir = Path(config.chunks_dir)
    state_path = Path(config.state_file)

    output_dir.mkdir(parents=True, exist_ok=True)

    system_prompt = load_system_prompt()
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
        f"[bold]Delay:[/] {config.inter_request_delay_s}s"
    )

    state = sm.load_state(state_path)
    client = gclient.build_client()

    already_done = sum(
        1 for first, last in ranges if sm.is_completed(state, first, last)
    )
    _CONSOLE.print(
        f"[green]{already_done}[/] already done, "
        f"[yellow]{len(ranges) - already_done}[/] remaining.\n"
    )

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

        first_call = True
        for first, last in ranges:
            label = sm.chunk_key(first, last)

            if sm.is_completed(state, first, last) and not config.force:
                progress.update(
                    task,
                    description=f"[dim]Skip page {label}[/dim]",
                )
                continue

            progress.update(
                task, description=f"Page {label} — extracting …"
            )
            chunk_pdf = extract_chunk(pdf_path, first, last, chunks_dir)

            progress.update(
                task, description=f"Page {label} — uploading …"
            )
            file_uri = gclient.upload_pdf(client, chunk_pdf)

            # Polite inter-request delay (skip before the very first call).
            if not first_call:
                _LOG.debug(
                    "Sleeping %.1fs before next API call …",
                    config.inter_request_delay_s,
                )
                time.sleep(config.inter_request_delay_s)
            first_call = False

            progress.update(
                task, description=f"Page {label} — transcribing …"
            )
            try:
                text = gclient.transcribe_chunk(
                    client=client,
                    model=config.model,
                    file_uri=file_uri,
                    system_prompt=system_prompt,
                    user_input=PAGE_INPUT_TEXT,
                    page_label=label,
                )
            except RuntimeError as exc:
                _LOG.error("Page %s failed: %s", label, exc)
                sm.mark_failed(state, first, last, str(exc), state_path)
                progress.advance(task, 1)
                continue

            # Save as page_XXX[suffix].xml (zero-padded to 3 digits).
            out_name = f"page_{first:03d}{config.suffix}.xml"
            out_path = output_dir / out_name
            out_path.write_text(text, encoding="utf-8")
            _LOG.info("Saved → %s", out_path)

            sm.mark_completed(state, first, last, out_name, state_path)
            progress.advance(task, 1)
            progress.update(task, description=f"Page {label} — done.")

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

    Args:
        config: Base configuration (model field is overridden internally).
        exp_first: First page of the experiment range (default 1).
        exp_last: Last page of the experiment range (default 5).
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


# ---  Private helpers ---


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
