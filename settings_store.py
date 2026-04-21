"""Persistent defaults for the pixeltui app.

Every user-tweakable control in the UI is snapshotted into this JSON so the
app boots with whatever the user last had selected. Unknown keys in the file
are ignored, and missing keys fall back to the dataclass defaults — this
way the schema can grow without breaking existing saves.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from pixeltui.config import DEFAULT_NEGATIVE_PROMPT

SETTINGS_FILE = Path(__file__).resolve().parent / "settings.json"


@dataclass
class Settings:
    # Prompt text
    prompt: str = ""
    negative: str = DEFAULT_NEGATIVE_PROMPT
    # Generate-tab params
    palette: str = "pico-8-1x.png"
    colors: int = 16
    seed: str = ""  # blank = random each run
    steps: int = 28
    # Sampler params (new)
    cfg: float = 6.0
    sampler: str = "euler_ancestral"
    scheduler: str = "simple"
    clip_skip: int = 1
    # Models tab
    checkpoint: str = "Illustrious-XL-v1.0.safetensors"
    lora: str = "skormino_pixel_art_style_v8.safetensors"
    vae: str = "sdxl_vae.safetensors"
    # Tools tab
    dither: str = "none"
    cleanup_colors: bool = True
    pixelize: str = "Grid.pixelate"
    apply_pixeldetector: bool = False
    grid_pixelate_size: int = 8


def load() -> Settings:
    if not SETTINGS_FILE.exists():
        return Settings()
    try:
        data = json.loads(SETTINGS_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return Settings()
    if not isinstance(data, dict):
        return Settings()
    valid_keys = {f.name for f in fields(Settings)}
    clean = {k: v for k, v in data.items() if k in valid_keys}
    try:
        return Settings(**clean)
    except TypeError:
        return Settings()


def save(s: Settings) -> None:
    tmp = SETTINGS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(asdict(s), indent=2))
    tmp.replace(SETTINGS_FILE)
