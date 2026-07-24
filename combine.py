"""Combines per-page XML transcriptions into a single HTML file.

Usage:
    python combine.py output/full/ --out transcription.html [--strip-unclear]
"""

from __future__ import annotations

import argparse
import html
import re
import xml.etree.ElementTree as ET
from pathlib import Path


# --- Constants ---

_HTML_SKELETON = """\
<!DOCTYPE html>
<html lang="te">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width">
  <title>Nācciyār Tirumoḻi — Transcription</title>
</head>
<body style="font-family:'Noto Sans Telugu',serif;font-size:11pt;\
line-height:1.6;max-width:900px;margin:0 auto;padding:24pt">
{body}
</body>
</html>
"""

_PAGE_SEP = '<hr style="margin:16pt 0;border:none;border-top:1px solid #ddd">'

_PADAVURAI_TABLE_OPEN = (
    '<table style="width:100%;border-collapse:collapse;'
    'margin:4pt 0 4pt 20pt;font-size:10pt">'
)
_TD_LEFT = (
    '<td style="width:42%;vertical-align:top;padding:1pt 8pt 1pt 0">'
)
_TD_RIGHT = '<td style="vertical-align:top;padding:1pt 0">'

_COMMENTARY_STYLES: dict[str, str] = {
    "vyakhyanam": "margin:4pt 0;text-indent:1.5em",
    "avatarikai": "font-style:italic;margin:4pt 0;text-indent:1.5em",
    "manipravala": "margin:4pt 0;text-indent:1.5em",
    "prose": "margin:4pt 0;text-indent:1.5em",
    "intro": "margin:4pt 0;text-indent:1.5em",
}


# --- Text helpers ---


def _nl_to_br(text: str) -> str:
    """Converts newline characters to HTML ``<br>`` tags.

    Args:
        text: An HTML string that may contain literal newlines.

    Returns:
        The string with every ``\\n`` replaced by ``<br>\\n``.
    """
    return text.replace("\n", "<br>\n")


# --- XML parsing ---


def _strip_markdown_fences(text: str) -> str:
    """Removes markdown code fences wrapping XML content, if present.

    Args:
        text: Raw file content that may start with ```xml or ```.

    Returns:
        Content with the fence lines removed.
    """
    text = text.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if lines and lines[-1].strip() == "```":
        lines = lines[1:-1]
    return "\n".join(lines)


def _parse_xml_file(path: Path) -> ET.Element | None:
    """Parses a page XML file into an Element tree.

    Handles markdown code fences and files without a single root element by
    wrapping content in a synthetic ``<root>`` element.

    Args:
        path: Path to a page_NNN.xml file.

    Returns:
        The synthetic root Element, or None if parsing fails.
    """
    raw = _strip_markdown_fences(path.read_text(encoding="utf-8"))
    try:
        return ET.fromstring(f"<root>{raw}</root>")
    except ET.ParseError as exc:
        print(f"Warning: parse error in {path.name}: {exc}")
        return None


# --- Unclear element rendering ---


def _parse_unclear(elem: ET.Element, strip: bool) -> str:
    """Renders an ``<unclear>`` element as an HTML string.

    Args:
        elem: The ``<unclear>`` XML element.
        strip: If True, emits bare text without any highlighting.

    Returns:
        An HTML string representing the unclear word.
    """
    inner = html.escape(elem.text or "")
    if strip:
        return inner
    alternate = html.escape(elem.get("alternate", ""))
    context = html.escape(elem.get("context", ""))
    tooltip = f"alt: {alternate} — {context}"
    return (
        f'<span style="background:#fff3cd;border-bottom:1px dashed #bbb"'
        f' title="{tooltip}">{inner}</span>'
    )


# --- Padavurai table rendering ---


def _split_padavurai_line(line: str) -> tuple[str, str] | None:
    """Splits one padavurai line into a (word, gloss) pair.

    Applies separator patterns in priority order:
    ``} {`` → ``{`` → ``}`` → `` - `` (only when left side ≤ 40 chars).

    Args:
        line: A single non-blank padavurai line.

    Returns:
        A ``(left, right)`` tuple, or None if no separator is found.
    """
    if "} {" in line:
        left, right = line.split("} {", 1)
        return left.rstrip(" }"), right.lstrip(" {")
    if "{" in line:
        left, right = line.split("{", 1)
        return left.rstrip(), right.lstrip()
    if "}" in line:
        left, right = line.split("}", 1)
        return left.rstrip(), right.lstrip()
    if " - " in line:
        idx = line.index(" - ")
        if idx <= 40:
            return line[:idx], line[idx + 3:]
    return None


def _build_padavurai_row(line: str) -> str:
    """Converts one padavurai line into an HTML ``<tr>`` string.

    Args:
        line: A stripped padavurai line (non-empty).

    Returns:
        An HTML table row string.
    """
    pair = _split_padavurai_line(line)
    if pair is None:
        escaped = html.escape(line)
        return (
            f'<tr><td colspan="2" style="padding:1pt 0">{escaped}</td></tr>'
        )
    left = html.escape(pair[0].strip())
    right = html.escape(pair[1].strip())
    return f"<tr>{_TD_LEFT}{left}</td>{_TD_RIGHT}{right}</td></tr>"


def _padavurai_to_table(text: str) -> str:
    """Converts padavurai commentary text into an HTML two-column table.

    Args:
        text: Raw text of the padavurai commentary element.

    Returns:
        An HTML ``<table>`` string with word-gloss rows.
    """
    rows: list[str] = []
    for line in text.splitlines():
        if not line.strip():
            rows.append('<tr><td colspan="2">&nbsp;</td></tr>')
        else:
            rows.append(_build_padavurai_row(line.strip()))
    inner = "\n  ".join(rows)
    return f"{_PADAVURAI_TABLE_OPEN}\n  {inner}\n</table>"


# --- Element rendering ---


def _render_mixed_content(elem: ET.Element, strip_unclear: bool) -> str:
    """Renders the mixed text/element content of an XML element.

    Handles interleaved text nodes and ``<unclear>`` child elements.

    Args:
        elem: The parent XML element whose content to render.
        strip_unclear: Passed through to ``_parse_unclear``.

    Returns:
        An HTML string with text escaped and unclear elements styled.
    """
    parts: list[str] = [html.escape(elem.text or "")]
    for child in elem:
        if child.tag == "unclear":
            parts.append(_parse_unclear(child, strip_unclear))
        else:
            parts.append(html.escape(child.text or ""))
        parts.append(html.escape(child.tail or ""))
    return _nl_to_br("".join(parts))


def _verse_to_html(elem: ET.Element, strip_unclear: bool) -> str:
    """Renders a ``<verse>`` element as a styled div.

    Args:
        elem: The ``<verse>`` XML element.
        strip_unclear: Passed through to mixed-content rendering.

    Returns:
        An HTML div string with verse number as a leading superscript.
    """
    number = html.escape(elem.get("number", ""))
    text = _render_mixed_content(elem, strip_unclear)
    return (
        '<div style="font-style:italic;font-weight:bold;'
        "margin:10pt 0 10pt 20pt;"
        'border-left:3px solid #aaa;padding-left:10pt">'
        f"<sup>{number}</sup> {text}</div>"
    )


def _commentary_to_html(elem: ET.Element, strip_unclear: bool) -> str:
    """Renders a ``<commentary>`` element as HTML.

    Padavurai commentaries become two-column tables; all others become
    styled paragraphs.

    Args:
        elem: The ``<commentary>`` XML element.
        strip_unclear: Passed through to mixed-content rendering.

    Returns:
        An HTML string for the commentary block.
    """
    ctype = elem.get("type", "prose")
    if ctype == "padavurai":
        return _padavurai_to_table(elem.text or "")
    style = _COMMENTARY_STYLES.get(ctype, "margin:4pt 0")
    text = _render_mixed_content(elem, strip_unclear)
    return f'<p style="{style}">{text}</p>'


def _metadata_to_html(elem: ET.Element) -> str:
    """Renders a ``<metadata>`` element as a centred caption paragraph.

    Args:
        elem: The ``<metadata>`` XML element.

    Returns:
        An HTML paragraph string.
    """
    text = _nl_to_br(html.escape((elem.text or "").strip()))
    return (
        '<p style="font-size:9pt;color:#555;text-align:center;'
        f'border-bottom:1px solid #eee;padding-bottom:4pt">{text}</p>'
    )


def _fragment_to_html(elem: ET.Element, strip_unclear: bool) -> str:
    """Renders a ``<fragment>`` element as a continuation paragraph.

    Args:
        elem: The ``<fragment>`` XML element.
        strip_unclear: Passed through to mixed-content rendering.

    Returns:
        An HTML paragraph string prefixed with a pilcrow symbol.
    """
    text = _render_mixed_content(elem, strip_unclear)
    return f'<p style="color:#999;font-style:italic">↵ {text}</p>'


# --- Page rendering ---


def _page_to_html(
    content_elem: ET.Element, page_num: str, strip_unclear: bool
) -> str:
    """Renders all children of a page element into an HTML div.

    Args:
        content_elem: Element whose children are the page content nodes
            (``<metadata>``, ``<verse>``, ``<commentary>``, etc.).
        page_num: Page identifier used for the anchor ``id`` attribute.
        strip_unclear: Passed through to child renderers.

    Returns:
        An HTML string for the full page block.
    """
    parts: list[str] = [f'<div id="page-{html.escape(page_num)}">']
    _RENDERERS = {
        "metadata": lambda e: _metadata_to_html(e),
        "fragment": lambda e: _fragment_to_html(e, strip_unclear),
        "verse": lambda e: _verse_to_html(e, strip_unclear),
        "commentary": lambda e: _commentary_to_html(e, strip_unclear),
    }
    for child in content_elem:
        renderer = _RENDERERS.get(child.tag)
        if renderer:
            parts.append(renderer(child))
    parts.append("</div>")
    return "\n".join(parts)


# --- File selection ---


def _select_page_files(input_dir: Path) -> list[Path]:
    """Selects one XML file per page number from *input_dir*.

    When multiple versioned files exist (e.g. ``page_006_v1.xml``,
    ``page_006_v4.xml``), the lexicographically latest is chosen.

    Args:
        input_dir: Directory containing ``page_*.xml`` files.

    Returns:
        Sorted list of one Path per unique page number.
    """
    page_map: dict[str, Path] = {}
    for path in sorted(input_dir.glob("page_*.xml")):
        match = re.match(r"page_(\d+)", path.stem)
        if match:
            page_map[match.group(1)] = path  # later sort = later version
    return [page_map[k] for k in sorted(page_map)]


def _html_for_file(path: Path, strip_unclear: bool) -> str | None:
    """Parses one XML file and returns its HTML representation.

    Args:
        path: Path to the page XML file.
        strip_unclear: Passed through to rendering functions.

    Returns:
        HTML string, or None if the file cannot be parsed.
    """
    root = _parse_xml_file(path)
    if root is None:
        return None

    page_elem = root.find("page")
    if page_elem is not None:
        page_num = page_elem.get("number", "?")
        return _page_to_html(page_elem, page_num, strip_unclear)

    # No <page> wrapper — derive page number from filename
    match = re.match(r"page_(\d+)", path.stem)
    page_num = match.group(1) if match else "?"
    return _page_to_html(root, page_num, strip_unclear)


# --- CLI ---


def main() -> None:
    """CLI entry point: combines per-page XML files into one HTML file."""
    parser = argparse.ArgumentParser(
        description=(
            "Combine per-page XML transcriptions into a single HTML file."
        )
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing page_NNN.xml files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("transcription.html"),
        help="Output HTML file path (default: transcription.html).",
    )
    parser.add_argument(
        "--strip-unclear",
        action="store_true",
        help="Render <unclear> as bare text instead of highlighted spans.",
    )
    args = parser.parse_args()

    page_files = _select_page_files(args.input_dir)
    if not page_files:
        print(f"No page_*.xml files found in {args.input_dir}")
        return

    body_parts: list[str] = []
    for i, path in enumerate(page_files):
        page_html = _html_for_file(path, args.strip_unclear)
        if page_html is None:
            print(f"Skipping {path.name} (parse error).")
            continue
        body_parts.append(page_html)
        if i < len(page_files) - 1:
            body_parts.append(_PAGE_SEP)

    output = _HTML_SKELETON.format(body="\n".join(body_parts))
    args.out.write_text(output, encoding="utf-8")
    print(f"Written {len(page_files)} pages → {args.out}")


if __name__ == "__main__":
    main()
