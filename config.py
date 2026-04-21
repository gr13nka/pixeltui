"""Locations and constants used across the pixeltui app."""
from __future__ import annotations

from pathlib import Path

COMFY_ROOT = Path(__file__).resolve().parent.parent
COMFY_PYTHON = COMFY_ROOT / "venv" / "bin" / "python"
COMFY_MAIN = COMFY_ROOT / "main.py"

PALETTES_DIR = (
    COMFY_ROOT / "custom_nodes" / "ComfyUI-PixelArt-Detector" / "palettes" / "1x"
)
CHECKPOINTS_DIR = COMFY_ROOT / "models" / "checkpoints"
LORAS_DIR = COMFY_ROOT / "models" / "loras"
VAE_DIR = COMFY_ROOT / "models" / "vae"
OUTPUT_DIR = COMFY_ROOT / "output"
WORKFLOW_TEMPLATE = Path(__file__).resolve().parent / "workflow_template.json"

COMFY_HOST = "127.0.0.1"
COMFY_PORT = 8188
COMFY_BASE = f"http://{COMFY_HOST}:{COMFY_PORT}"
COMFY_WS = f"ws://{COMFY_HOST}:{COMFY_PORT}/ws"

CHECKPOINT_NODE_ID = "1"
LORA_NODE_ID = "2"
VAE_NODE_ID = "7"
SAVE_NODE_ID = "11"
POSITIVE_NODE_ID = "3"
NEGATIVE_NODE_ID = "4"
SAMPLER_NODE_ID = "6"
PALETTE_NODE_ID = "9"
CONVERTER_NODE_ID = "10"
CLIP_SKIP_NODE_ID = "12"

# KSampler `sampler_name` enum. Trimmed to the subset that's actually useful
# for SDXL-anime checkpoints (Illustrious family). The ComfyUI node accepts
# a much longer list; these are the ones worth surfacing.
SAMPLER_OPTIONS = [
    "euler",
    "euler_ancestral",
    "heun",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_sde",
    "dpmpp_3m_sde",
    "uni_pc",
    "uni_pc_bh2",
    "ddim",
]
SCHEDULER_OPTIONS = [
    "normal",
    "karras",
    "exponential",
    "simple",
    "sgm_uniform",
    "beta",
]
CFG_PRESETS = [3.5, 4.5, 6.0, 7.5]
# clipSkip values the UI offers. clipSkip=2 matches most SDXL-anime training.
CLIP_SKIP_OPTIONS = [1, 2]

# Dither options the Converter accepts (from PixelArtDetector.py enum).
DITHER_OPTIONS = ["none", "bayer", "floyd-steinberg", "atkinson"]

# `pixelize` on PixelArtDetectorConverter — controls how the sampler output is
# downsampled to pixel-art resolution before the palette swap.
PIXELIZE_OPTIONS = ["Image.quantize", "Grid.pixelate", "NP.quantize"]

# Grid size for `pixelize=grid_pixelate`. With a 1024×1024 sampler output,
# size=8 yields a 128×128 effective pixel grid. Larger = chunkier pixels,
# smaller = finer pixels (and closer to "photo with palette remap" artifacts).
GRID_PIXELATE_OPTIONS = [4, 6, 8, 12, 16]

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, anti-aliased, smooth, gradient, noise, jpeg artifacts, "
    "photorealistic, 3d render, soft shading, depth of field, bokeh, "
    "glow, bloom, text, watermark, cropped"
)
