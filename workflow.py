"""Load and parameterize the ComfyUI API-format workflow template."""
from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path

from pixeltui.config import (
    CHECKPOINT_NODE_ID,
    CLIP_SKIP_NODE_ID,
    CONVERTER_NODE_ID,
    LORA_NODE_ID,
    NEGATIVE_NODE_ID,
    PALETTE_NODE_ID,
    POSITIVE_NODE_ID,
    SAMPLER_NODE_ID,
    VAE_NODE_ID,
    WORKFLOW_TEMPLATE,
)


@dataclass
class Job:
    prompt: str
    palette_filename: str
    negative_prompt: str = ""
    max_colors: int = 16
    seed: int | None = None
    steps: int = 28
    # Model/tool overrides. None = keep whatever the template has.
    checkpoint: str | None = None
    lora: str | None = None
    vae: str | None = None
    dither: str | None = None
    cleanup_colors: bool | None = None
    pixelize: str | None = None
    apply_pixeldetector_max_colors: bool | None = None
    grid_pixelate_size: int | None = None
    cfg: float | None = None
    sampler_name: str | None = None
    scheduler: str | None = None
    clip_skip: int | None = None  # 1 = no skip, 2 = skip last layer

    def __post_init__(self) -> None:
        if self.seed is None:
            self.seed = random.randint(0, 2**31 - 1)


_TEMPLATE_CACHE: dict | None = None


def _load_template() -> dict:
    global _TEMPLATE_CACHE
    if _TEMPLATE_CACHE is None:
        _TEMPLATE_CACHE = json.loads(Path(WORKFLOW_TEMPLATE).read_text())
    return _TEMPLATE_CACHE


def build_prompt(job: Job) -> dict:
    """Return a fresh API-format workflow dict for this job."""
    wf = copy.deepcopy(_load_template())
    wf[POSITIVE_NODE_ID]["inputs"]["text"] = job.prompt
    wf[NEGATIVE_NODE_ID]["inputs"]["text"] = job.negative_prompt
    wf[SAMPLER_NODE_ID]["inputs"]["seed"] = job.seed
    wf[SAMPLER_NODE_ID]["inputs"]["steps"] = job.steps
    wf[PALETTE_NODE_ID]["inputs"]["image"] = job.palette_filename
    wf[CONVERTER_NODE_ID]["inputs"]["reduce_colors_max_colors"] = job.max_colors
    if job.checkpoint:
        wf[CHECKPOINT_NODE_ID]["inputs"]["ckpt_name"] = job.checkpoint
    if job.lora:
        wf[LORA_NODE_ID]["inputs"]["lora_name"] = job.lora
    if job.vae:
        wf[VAE_NODE_ID]["inputs"]["vae_name"] = job.vae
    if job.dither is not None:
        wf[CONVERTER_NODE_ID]["inputs"]["dither"] = job.dither
    if job.cleanup_colors is not None:
        wf[CONVERTER_NODE_ID]["inputs"]["cleanup_colors"] = job.cleanup_colors
    if job.pixelize is not None:
        wf[CONVERTER_NODE_ID]["inputs"]["pixelize"] = job.pixelize
    if job.apply_pixeldetector_max_colors is not None:
        wf[CONVERTER_NODE_ID]["inputs"]["apply_pixeldetector_max_colors"] = job.apply_pixeldetector_max_colors
    if job.grid_pixelate_size is not None:
        wf[CONVERTER_NODE_ID]["inputs"]["grid_pixelate_grid_scan_size"] = job.grid_pixelate_size
    if job.cfg is not None:
        wf[SAMPLER_NODE_ID]["inputs"]["cfg"] = float(job.cfg)
    if job.sampler_name is not None:
        wf[SAMPLER_NODE_ID]["inputs"]["sampler_name"] = job.sampler_name
    if job.scheduler is not None:
        wf[SAMPLER_NODE_ID]["inputs"]["scheduler"] = job.scheduler
    if job.clip_skip is not None:
        # CLIPSetLastLayer uses negative indices: -1 = last layer (no skip),
        # -2 = skip last layer (clipSkip=2), etc.
        wf[CLIP_SKIP_NODE_ID]["inputs"]["stop_at_clip_layer"] = -int(job.clip_skip)
    return wf
