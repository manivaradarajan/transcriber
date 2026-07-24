# Transcriber

A resumable, production-grade pipeline for transcribing scanned PDF manuscripts using the Google Gemini Vision API. Built for Telugu Manipravala texts (Tamil + Sanskrit in Telugu script), but adaptable to any OCR task requiring structured XML output.

## Features

- **Resumable** — progress is persisted in a JSON state file; safe to interrupt and restart
- **Rate-limit aware** — configurable inter-request delay (default 5 s) to stay under Gemini API quotas
- **Automatic retries** — exponential backoff on `429` responses, flat delay on `5xx` errors (up to 20 retries)
- **Model choice** — Flash (higher quota, ~15 RPM) or Pro (more capable, 2–5 RPM)
- **A/B experiment mode** — run the same pages through both models side-by-side for quality comparison
- **Collision-safe chunking** — chunk filenames embed the source PDF stem to prevent cross-file conflicts
- **Customisable prompts** — system instructions live in a plain text file; no code changes needed
- **Rich progress display** — live progress bar and per-chunk status via the `rich` library

---

## Requirements

- Python 3.10+
- A [Google AI Studio](https://aistudio.google.com/app/apikey) API key with Gemini access

---

## Setup

```bash
# 1. Clone the repository
git clone https://github.com/your-org/transcriber.git
cd transcriber

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure your API key
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your key>
```

---

## Usage

### Basic transcription

```bash
python main.py "path/to/your.pdf"
```

Transcribes every page one at a time (default chunk size = 1) using the Flash model. Output XML files are written to `output/` and progress is saved to `state.json`.

### Common options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `flash` | Model to use: `flash` (gemini-3.6-flash) or `pro` (gemini-3.1-pro-preview) |
| `--chunk-size` | `1` | Pages per API call (1 recommended for dense manuscripts) |
| `--delay` | `5.0` | Seconds between requests |
| `--start-page` | `1` | First page to process (1-indexed) |
| `--end-page` | — | Last page to process (inclusive) |
| `--output-dir` | `output` | Directory for XML output files |
| `--chunks-dir` | `chunks` | Directory for temporary PDF chunk files |
| `--state-file` | `state.json` | Path to the progress state file |
| `--suffix` | — | Appended to output filenames, e.g. `_v2` → `page_001_v2.xml` |
| `--force` | off | Re-transcribe pages already marked completed |
| `--experiment` | off | Run Flash and Pro side-by-side on pages 1–5 |
| `--verbose` | off | Enable DEBUG-level logging |

### Examples

```bash
# Transcribe pages 10–50 using the Pro model with a 30-second delay
python main.py manuscript.pdf --model pro --start-page 10 --end-page 50 --delay 30

# Resume an interrupted run (completed pages are automatically skipped)
python main.py manuscript.pdf

# Re-run pages 1–5 with a new prompt iteration, writing to separate files
python main.py manuscript.pdf --start-page 1 --end-page 5 --suffix _v2 --force

# Compare Flash vs Pro output on the first 5 pages
python main.py manuscript.pdf --experiment
```

---

## Output format

Each page produces an XML file (`output/page_NNN.xml`) structured according to the system prompt in `prompts/transcription_system_prompt.txt`. For Manipravala manuscripts the schema is:

```xml
<page number="N">
  <metadata>...</metadata>               <!-- page header, series title, pub info -->
  <verse number="X.Y.Z">...</verse>      <!-- Pasuram verse with hierarchical numbering -->
  <commentary type="TYPE" marker="M">    <!-- prose commentary -->
    ...
    <unclear status="ambiguous-type"
             alternate="ప" context="...">వ</unclear>  <!-- flagged uncertain readings -->
  </commentary>
  <fragment>...</fragment>               <!-- text truncated at page boundaries -->
</page>
```

Adapt `prompts/transcription_system_prompt.txt` to change the XML schema for a different domain.

---

## Project structure

```
transcriber/
├── transcriber/
│   ├── __init__.py          # Public API: Config, run, run_experiment
│   ├── config.py            # Runtime configuration dataclass & model constants
│   ├── gemini_client.py     # Gemini API wrapper (upload, transcribe, retry logic)
│   ├── pdf_splitter.py      # PDF page-range extraction utilities
│   ├── prompt.py            # System prompt loader
│   ├── state_manager.py     # JSON-backed resumable state tracking
│   └── transcriber.py       # Core orchestration (run loop, progress bar, summary)
├── prompts/
│   └── transcription_system_prompt.txt   # Editable OCR instructions
├── main.py                  # CLI entry point (argparse)
├── requirements.txt
└── .env.example
```

---

## Module reference

### `transcriber.config`

`Config` dataclass holding all runtime parameters. Key constants:

| Constant | Value | Notes |
|----------|-------|-------|
| `MODEL_FLASH` | `gemini-3.6-flash` | ~15 RPM quota |
| `MODEL_PRO` | `gemini-3.1-pro-preview` | 2–5 RPM quota |
| `DEFAULT_CHUNK_SIZE` | `1` | Single page per call (recommended) |
| `DEFAULT_INTER_REQUEST_DELAY_S` | `5.0` | Stay safely under 15 RPM |

### `transcriber.gemini_client`

| Function | Description |
|----------|-------------|
| `build_client()` | Creates an authenticated `genai.Client` from `GEMINI_API_KEY` |
| `upload_pdf(client, pdf_path)` | Uploads a PDF chunk to the Gemini Files API (48-hour retention) |
| `transcribe_chunk(client, model, file_uri, ...)` | Sends the transcription request; retries on rate limits and server errors |

Retry behaviour:

- `429 Too Many Requests` — exponential backoff starting at 60 s, capped at 300 s
- `5xx Server Error` — flat 30-second delay
- Maximum 20 retries before raising `RuntimeError`

### `transcriber.pdf_splitter`

| Function | Description |
|----------|-------------|
| `count_pages(pdf_path)` | Returns total page count via `pypdf` |
| `build_chunk_ranges(total, chunk_size, start, end)` | Returns list of `(first, last)` page-range tuples |
| `extract_chunk(source_pdf, first, last, output_dir)` | Extracts a page range to a separate PDF (idempotent) |

### `transcriber.state_manager`

Persists progress as JSON. Each chunk is keyed by `"first-last"` (e.g. `"6-6"`) and carries status (`pending` / `completed` / `failed`), output filename, and ISO-8601 timestamp.

### `transcriber.transcriber`

| Function | Description |
|----------|-------------|
| `run(config)` | Main pipeline: split → upload → transcribe → save → update state |
| `run_experiment(config, exp_first, exp_last)` | Runs Flash and Pro on the same pages and writes separate output files |

---

## Rate limits and quotas

Gemini API quotas vary by tier and model. Recommended settings:

| Model | `--delay` | Notes |
|-------|-----------|-------|
| Flash (free tier) | `5` | ~15 RPM limit |
| Flash (paid) | `2` | Higher quota |
| Pro (free tier) | `30` | 2 RPM limit |
| Pro (paid) | `15` | ~4 RPM typical |

If you hit persistent `429` errors, increase `--delay` or switch to `--model flash`.

---

## Customising the system prompt

Edit `prompts/transcription_system_prompt.txt` to change transcription rules, XML schema, or domain vocabulary. The file is loaded at runtime; no code changes are required. Use `--suffix` when iterating prompt versions so prior outputs are preserved.

---

## License

MIT
