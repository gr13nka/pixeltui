"""Parse A1111 / CivitAI-format generation metadata.

The format is the plain-text block that stable-diffusion-webui (and CivitAI,
which mirrors it) writes into the PNG `parameters` chunk and surfaces as a
copy-paste blob:

    <positive prompt, possibly multi-line>
    Negative prompt: <negative, possibly multi-line>
    Steps: 28, CFG scale: 3.5, Sampler: UniPC, Seed: 52382,
    Size: 1024x1536, Model: ILL\\plantMilkModelSuite_walnut.safetensors,
    Model hash: 1704e50726, Clip skip: 2

The parameters section is always the LAST line of the block and always
contains "Steps:". Everything before that is the prompt (or prompt +
"Negative prompt:" + negative). This is the same anchor the ComfyUI
frontend's bundled `importA1111` uses.

We only extract fields the pixeltui UI can act on — the rest are reported
in `unknown` so the caller can flag them to the user.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


# Map A1111 sampler names to (ComfyUI sampler_name, optional scheduler override).
# A1111 often encodes the scheduler as a suffix on the sampler ("DPM++ 2M Karras"),
# so the mapping sometimes fills in a scheduler too. None = leave scheduler alone.
_SAMPLER_MAP: dict[str, tuple[str, Optional[str]]] = {
    # Plain
    "euler": ("euler", None),
    "euler a": ("euler_ancestral", None),
    "heun": ("heun", None),
    "lms": ("lms", None),
    "dpm2": ("dpm_2", None),
    "dpm2 a": ("dpm_2_ancestral", None),
    "dpm fast": ("dpm_fast", None),
    "dpm adaptive": ("dpm_adaptive", None),
    "dpm++ 2s a": ("dpmpp_2s_ancestral", None),
    "dpm++ 2m": ("dpmpp_2m", None),
    "dpm++ sde": ("dpmpp_sde", None),
    "dpm++ 2m sde": ("dpmpp_2m_sde", None),
    "dpm++ 3m sde": ("dpmpp_3m_sde", None),
    "ddim": ("ddim", None),
    "plms": ("ddim", None),  # PLMS was replaced by DDIM everywhere in ComfyUI
    "unipc": ("uni_pc", None),
    "uni pc": ("uni_pc", None),
    "unipc bh2": ("uni_pc_bh2", None),
    "lcm": ("lcm", None),
    # Karras variants — ComfyUI splits these out into a separate scheduler.
    "euler karras": ("euler", "karras"),
    "lms karras": ("lms", "karras"),
    "dpm2 karras": ("dpm_2", "karras"),
    "dpm2 a karras": ("dpm_2_ancestral", "karras"),
    "dpm++ 2s a karras": ("dpmpp_2s_ancestral", "karras"),
    "dpm++ 2m karras": ("dpmpp_2m", "karras"),
    "dpm++ sde karras": ("dpmpp_sde", "karras"),
    "dpm++ 2m sde karras": ("dpmpp_2m_sde", "karras"),
    "dpm++ 3m sde karras": ("dpmpp_3m_sde", "karras"),
    # Exponential variants (less common on CivitAI but valid)
    "dpm++ 2m exponential": ("dpmpp_2m", "exponential"),
    "dpm++ sde exponential": ("dpmpp_sde", "exponential"),
}

# A1111's "Schedule type" field (newer metadata writes it separately).
_SCHEDULER_MAP: dict[str, str] = {
    "automatic": "normal",
    "uniform": "normal",
    "karras": "karras",
    "exponential": "exponential",
    "polyexponential": "exponential",
    "sgm uniform": "sgm_uniform",
    "simple": "simple",
    "normal": "normal",
    "beta": "beta",
    "ddim": "normal",
}

# Params line: comma-separated "Key: Value" pairs, values may be quoted.
# Mirrors A1111's own re_param_code in sd-webui's `generation_parameters_copypaste.py`.
_PARAM_RE = re.compile(
    r'\s*(?P<key>[\w \-/]+?):\s*(?P<val>"(?:\\"|[^"])*"|[^,]*)(?:,|$)'
)


@dataclass
class ParsedParams:
    positive: Optional[str] = None
    negative: Optional[str] = None
    steps: Optional[int] = None
    cfg: Optional[float] = None
    sampler: Optional[str] = None  # already mapped to ComfyUI enum
    scheduler: Optional[str] = None  # already mapped to ComfyUI enum
    seed: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    model: Optional[str] = None  # raw, as written in the metadata
    clip_skip: Optional[int] = None
    # Raw keys we saw but didn't act on (e.g. "model hash", "denoising strength")
    unknown: dict[str, str] = field(default_factory=dict)


def resolve_sampler(raw: str) -> tuple[Optional[str], Optional[str]]:
    """Map an A1111 sampler string to (comfy_sampler, comfy_scheduler_or_None).

    Returns (None, None) if we can't place it — caller decides what to do.
    """
    key = raw.strip().lower()
    if key in _SAMPLER_MAP:
        return _SAMPLER_MAP[key]
    # Heuristic fallback that matches the ComfyUI frontend's approach:
    # lowercase, "++" -> "pp", spaces -> "_"; detect trailing "karras".
    cooked = key.replace("++", "pp").replace(" ", "_")
    scheduler: Optional[str] = None
    if cooked.endswith("_karras"):
        cooked = cooked[: -len("_karras")]
        scheduler = "karras"
    elif cooked.endswith("_exponential"):
        cooked = cooked[: -len("_exponential")]
        scheduler = "exponential"
    return cooked, scheduler


def resolve_scheduler(raw: str) -> Optional[str]:
    return _SCHEDULER_MAP.get(raw.strip().lower())


def parse_a1111(text: str) -> Optional[ParsedParams]:
    """Parse an A1111/CivitAI metadata block. Return None if not recognized."""
    if not isinstance(text, str):
        return None
    # Anchor on the last line that starts with "Steps:" — the params line.
    # Use a search anchored at start-of-line so a stray "Steps:" inside the
    # prompt body doesn't mis-trigger.
    lines = text.splitlines()
    steps_idx: Optional[int] = None
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].lstrip().lower().startswith("steps:"):
            steps_idx = i
            break
    if steps_idx is None:
        return None

    # The params line may soft-wrap across several lines in a pasted blob
    # (CivitAI usually keeps it on one line, but some browsers insert
    # newlines at viewport width). Join everything from steps_idx onward
    # with spaces before regexing.
    params_blob = " ".join(line.strip() for line in lines[steps_idx:])

    params: dict[str, str] = {}
    for m in _PARAM_RE.finditer(params_blob):
        key = m.group("key").strip().lower()
        val = m.group("val").strip()
        if val.startswith('"') and val.endswith('"') and len(val) >= 2:
            val = val[1:-1].replace('\\"', '"')
        if key:
            params[key] = val

    # Split off prompts from the prefix (everything before the params line).
    prefix = "\n".join(lines[:steps_idx]).rstrip()
    positive: Optional[str] = None
    negative: Optional[str] = None
    if prefix:
        # Find "Negative prompt:" at start-of-line to split positive / negative.
        neg_match = re.search(r"(?m)^\s*Negative prompt:\s*", prefix)
        if neg_match:
            positive = prefix[: neg_match.start()].rstrip()
            negative = prefix[neg_match.end():].strip()
        else:
            positive = prefix.strip()
        if positive == "":
            positive = None

    result = ParsedParams(positive=positive, negative=negative)
    unknown: dict[str, str] = {}

    for key, val in params.items():
        if key == "steps":
            try:
                result.steps = int(val)
            except ValueError:
                unknown[key] = val
        elif key == "cfg scale":
            try:
                result.cfg = float(val)
            except ValueError:
                unknown[key] = val
        elif key == "sampler":
            sampler, sched_override = resolve_sampler(val)
            result.sampler = sampler
            if sched_override and result.scheduler is None:
                result.scheduler = sched_override
            # Keep the raw name around so UX can report it if mapping failed later
            if sampler is None:
                unknown[key] = val
        elif key in ("schedule type", "scheduler"):
            mapped = resolve_scheduler(val)
            if mapped:
                result.scheduler = mapped
            else:
                unknown[key] = val
        elif key == "seed":
            try:
                result.seed = int(val)
            except ValueError:
                unknown[key] = val
        elif key == "size":
            m = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*", val)
            if m:
                result.width = int(m.group(1))
                result.height = int(m.group(2))
            else:
                unknown[key] = val
        elif key == "model":
            result.model = val
        elif key == "clip skip":
            try:
                result.clip_skip = int(val)
            except ValueError:
                unknown[key] = val
        else:
            # Fields we knowingly don't act on — model hash, denoising strength,
            # version, ensd, hires upscaler, etc. Pass them up so the UI can
            # mention "ignored: ..." if it wants to.
            unknown[key] = val

    result.unknown = unknown
    return result
