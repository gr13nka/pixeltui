"""Render a PNG into terminal-friendly escape sequences.

Only the Unicode half-block renderer is used inside the Textual app:
Kitty graphics (APC ``G``) and iTerm2 inline images (OSC 1337) cannot be
embedded inside a Textual widget — the framework owns the terminal area
and filters those sequences. They remain here as helpers for any future
out-of-Textual use.
"""
from __future__ import annotations

import base64
import io
import math
import os

from PIL import Image
from rich.style import Style
from rich.text import Text


def render_png(png_bytes: bytes, max_cols: int = 80, max_rows: int = 24) -> str:
    """Return ANSI escapes drawing ``png_bytes`` inside ``max_cols`` × ``max_rows``.

    Uses half-block (``▀``) with true-color fg/bg — works in every terminal
    with 24-bit color support, and (critically) renders correctly inside a
    Textual ``Static`` widget via ``rich.text.Text.from_ansi``.
    """
    return _render_halfblock(png_bytes, max_cols, max_rows)


# ---- Kitty ----------------------------------------------------------------

def _render_kitty(png_bytes: bytes, max_cols: int, max_rows: int) -> str:
    """Emit a single-transmit-and-display Kitty APC ``G`` sequence."""
    b64 = base64.standard_b64encode(png_bytes).decode("ascii")
    chunks: list[str] = []
    # 4096-byte payload chunks per the kitty protocol
    step = 4096
    pieces = [b64[i:i + step] for i in range(0, len(b64), step)]
    for idx, piece in enumerate(pieces):
        header = "a=T,f=100"
        if idx == 0:
            # Size hint in cells, stop re-flowing
            header += f",c={max_cols},r={max_rows}"
        header += ",m=1" if idx < len(pieces) - 1 else ",m=0"
        chunks.append(f"\x1b_G{header};{piece}\x1b\\")
    return "".join(chunks)


# ---- iTerm2 ---------------------------------------------------------------

def _render_iterm(png_bytes: bytes, max_cols: int, max_rows: int) -> str:
    b64 = base64.standard_b64encode(png_bytes).decode("ascii")
    args = (
        f"inline=1;width={max_cols};height={max_rows};preserveAspectRatio=1"
    )
    return f"\x1b]1337;File={args}:{b64}\x07"


# ---- Palette color strip --------------------------------------------------

def render_palette_strip(path: str | os.PathLike, max_cells: int = 80, cell_chars: int = 3) -> str:
    """Render a Lospec-style 1-pixel-tall palette PNG as a row of colored blocks.

    Each palette color is drawn as ``cell_chars`` spaces with the color as
    background — or fewer cells per color if the palette is wide enough that
    ``max_cells`` would be exceeded.
    """
    img = Image.open(path).convert("RGB")
    n = img.width
    if n == 0:
        return ""
    blocks = max(1, min(cell_chars, max_cells // n))
    pixels = img.load()
    parts: list[str] = []
    for x in range(n):
        r, g, b = pixels[x, 0]
        parts.append(f"\x1b[48;2;{r};{g};{b}m" + " " * blocks)
    parts.append("\x1b[0m")
    return "".join(parts)


# ---- Rich-Text palette swatch (for Select dropdown options) ---------------

def palette_swatch_text(
    path: str | os.PathLike,
    name: str,
    max_swatch_cells: int = 24,
    name_width: int = 18,
) -> tuple[int, Text]:
    """Build a one-line Rich ``Text`` for a palette dropdown row.

    Returns ``(color_count, text)`` where ``text`` looks like::

        pico-8            ( 16)  ▮▮▮▮▮▮▮▮▮▮▮▮▮▮▮▮

    The swatch uses real truecolor backgrounds (one space per cell) and is
    downsampled to at most ``max_swatch_cells`` cells so wide palettes still
    fit on one dropdown row.
    """
    img = Image.open(path).convert("RGB")
    n = img.width
    pixels = img.load()
    colors: list[tuple[int, int, int]] = [pixels[x, 0] for x in range(n)]
    # Downsample: take every k-th color when we have more than max_swatch_cells.
    if n > max_swatch_cells:
        step = math.ceil(n / max_swatch_cells)
        colors = colors[::step][:max_swatch_cells]

    txt = Text()
    txt.append(f"{name:<{name_width}}", style="bold")
    txt.append(f" ({n:>3})  ")
    for r, g, b in colors:
        txt.append(" ", style=Style(bgcolor=f"rgb({r},{g},{b})"))
    return n, txt


# ---- Half-block fallback --------------------------------------------------

def _render_halfblock(png_bytes: bytes, max_cols: int, max_rows: int) -> str:
    """Render a PIL image as two-row-per-line colored half-blocks.

    Each terminal cell renders two stacked pixels: the top half is drawn as
    the foreground of ``▀`` (UPPER HALF BLOCK) and the bottom half is drawn
    as its background. So the effective pixel grid is
    ``max_cols × (max_rows * 2)``, constrained to the image's aspect ratio.
    """
    if max_cols < 1 or max_rows < 1:
        return ""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    src_w, src_h = img.size
    if src_w == 0 or src_h == 0:
        return ""
    # Scale to fit inside (max_cols, max_rows*2) pixels, preserving aspect.
    max_pix_w = max_cols
    max_pix_h = max_rows * 2
    scale = min(max_pix_w / src_w, max_pix_h / src_h)
    target_w = max(1, int(src_w * scale))
    target_h = max(2, int(src_h * scale))
    if target_h % 2:  # must be even so we can pair rows
        target_h -= 1
    img = img.resize((target_w, target_h), Image.NEAREST)
    px = img.load()
    lines: list[str] = []
    for y in range(0, target_h, 2):
        parts: list[str] = []
        for x in range(target_w):
            r1, g1, b1 = px[x, y]
            r2, g2, b2 = px[x, y + 1]
            # Single combined SGR keeps byte count down and avoids
            # intermediate resets that some ANSI parsers mishandle.
            parts.append(
                f"\x1b[38;2;{r1};{g1};{b1};48;2;{r2};{g2};{b2}m▀"
            )
        parts.append("\x1b[0m")
        lines.append("".join(parts))
    return "\n".join(lines)
