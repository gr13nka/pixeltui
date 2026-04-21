"""pixeltui Textual application."""
from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import ClassVar

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.reactive import reactive
from textual.widgets import (
    Button,
    Checkbox,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    ProgressBar,
    RichLog,
    Select,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
)

from pixeltui.comfy_client import (
    ComfyClient,
    ExecutedEvent,
    ProgressEvent,
    StatusEvent,
)
from pixeltui.comfy_server import ComfyServer
from pixeltui.config import (
    CFG_PRESETS,
    CHECKPOINTS_DIR,
    CLIP_SKIP_OPTIONS,
    DEFAULT_NEGATIVE_PROMPT,
    DITHER_OPTIONS,
    GRID_PIXELATE_OPTIONS,
    LORAS_DIR,
    OUTPUT_DIR,
    PALETTES_DIR,
    PIXELIZE_OPTIONS,
    SAMPLER_OPTIONS,
    SCHEDULER_OPTIONS,
    VAE_DIR,
)
from pixeltui.a1111_paste import ParsedParams, parse_a1111
from pixeltui.image_render import palette_swatch_text, render_palette_strip, render_png
from pixeltui.paste_screen import PasteCivitaiScreen
from pixeltui import prompt_store, settings_store

COLOR_PRESETS = [8, 16, 24, 32, 64]
STEP_PRESETS = [20, 28, 40, 60]
from pixeltui.workflow import Job, build_prompt


def _detect_graphics_protocol() -> str | None:
    """Return 'kitty', 'iterm', or None based on the terminal env.

    Kitty, WezTerm, and Ghostty all speak the Kitty graphics protocol, so
    they share one branch. iTerm2 uses OSC 1337.
    """
    if os.environ.get("TERM") == "xterm-kitty":
        return "kitty"
    if os.environ.get("KITTY_WINDOW_ID"):
        return "kitty"
    if os.environ.get("WEZTERM_EXECUTABLE") or os.environ.get("TERM_PROGRAM") == "WezTerm":
        return "kitty"
    if os.environ.get("GHOSTTY_RESOURCES_DIR"):
        return "kitty"
    if os.environ.get("TERM_PROGRAM") == "iTerm.app" or os.environ.get("LC_TERMINAL") == "iTerm2":
        return "iterm"
    return None


@dataclass
class QueueEntry:
    idx: int
    prompt: str
    negative_prompt: str
    palette_filename: str
    max_colors: int
    seed: int
    steps: int
    checkpoint: str = ""
    lora: str = ""
    vae: str = ""
    dither: str = "none"
    cleanup_colors: bool = False
    pixelize: str = "Grid.pixelate"
    apply_pixeldetector: bool = False
    grid_pixelate_size: int = 8
    cfg: float = 6.0
    sampler: str = "euler_ancestral"
    scheduler: str = "simple"
    clip_skip: int = 1
    status: str = "queued"  # queued | running | done | error
    prompt_id: str | None = None
    output_path: Path | None = None
    image_bytes: bytes | None = None
    progress: tuple[int, int] = (0, 28)


class ServerReady(Message):
    pass


class ServerFailed(Message):
    def __init__(self, reason: str) -> None:
        super().__init__()
        self.reason = reason


class ProgressUpdated(Message):
    def __init__(self, ev: ProgressEvent) -> None:
        super().__init__()
        self.ev = ev


class JobExecuted(Message):
    def __init__(self, ev: ExecutedEvent, png: bytes, path: Path) -> None:
        super().__init__()
        self.ev = ev
        self.png = png
        self.path = path


class StatusChanged(Message):
    def __init__(self, queue_remaining: int) -> None:
        super().__init__()
        self.queue_remaining = queue_remaining


class PixelTUI(App):
    """Main TUI."""

    CSS = """
    Screen {
        background: $surface;
    }
    /* Generate tab = Saved | Params | Info (full height).
       Preview tab = Preview | Queue (full height). */
    #bottom-row {
        height: 1fr;
        layout: horizontal;
    }
    #preview-root {
        height: 1fr;
        layout: horizontal;
    }

    /* Every bordered panel shares this look (btop-style) */
    .panel {
        border: round $accent;
        border-title-align: left;
        border-title-color: $accent;
        border-title-style: bold;
        padding: 0 1;
        margin: 0 1 0 0;
    }

    /* Top row: Preview | Queue (50/50) */
    #preview-panel {
        width: 50%;
        border: round $primary;
        border-title-color: $primary;
    }
    #queue-panel {
        width: 50%;
        border: round $success;
        border-title-color: $success;
        margin: 0 1 0 0;
    }

    /* Bottom row: Saved | Params | Info */
    #saved-panel {
        width: 28;
        border: round $warning;
        border-title-color: $warning;
    }
    #params-panel {
        width: 1fr;
    }
    #info-panel {
        width: 40;
        border: round $secondary;
        border-title-color: $secondary;
        margin: 0 1 0 0;
    }

    /* Sub-panels inside Parameters: Prompt / Negative */
    .sub-panel {
        border: round $accent-lighten-2;
        border-title-align: left;
        border-title-color: $accent-lighten-2;
        padding: 0 1;
        margin: 0 0 0 0;
    }
    #prompt-sub {
        height: 8;
    }
    #negative-sub {
        height: 6;
    }

    .palette-strip {
        height: 1;
        padding: 0 1;
        margin: 0 0 1 22;
    }
    .preset {
        min-width: 5;
        margin: 0 1 0 0;
    }
    /* Kill the focus ring on preset buttons so the last-clicked one
       doesn't visually diverge from its siblings. Belt-and-suspenders:
       we also set can_focus=False in compose(). */
    .preset:focus {
        text-style: none;
        background-tint: transparent 0%;
    }
    .prompt-actions {
        height: 1;
        align: left middle;
    }
    .field Input.compact {
        width: 8;
    }

    #info {
        height: 1fr;
        padding: 0 1;
        border: none;
        background: $surface;
    }
    #info .text-area--cursor-line {
        background: $surface;
    }

    /* Saved-prompts panel internals */
    #saved-panel Select {
        width: 1fr;
    }
    #saved-panel Input {
        width: 1fr;
        border: none;
        background: $panel;
    }
    #saved-panel Button {
        width: 1fr;
    }

    /* Models / Tools tab panels */
    #models-panel, #tools-panel {
        height: auto;
        margin: 1 1 0 1;
    }
    #models-note, #tools-note {
        color: $text-muted;
        padding: 1 2;
    }
    #log-panel {
        display: none;
        height: 12;
        border: round $error;
        border-title-color: $error;
        margin: 0 1 0 1;
    }
    #log-panel.visible {
        display: block;
    }
    /* Widgets inside panels — keep them borderless so the panel's
       rounded border is the only frame. */
    #prompt, #negative {
        border: none;
        height: 1fr;
        background: $surface;
    }
    /* Fields: 22-cell label column, input takes the rest */
    .field {
        height: 3;
        layout: horizontal;
    }
    .field-label {
        width: 22;
        content-align: left middle;
        height: 3;
        padding: 0 1;
        color: $text-muted;
    }
    .field Input {
        width: 1fr;
        border: none;
        background: $panel;
    }
    .field Select {
        width: 1fr;
    }
    .buttons {
        height: auto;
        align: left middle;
    }
    Button {
        margin: 0 1 0 0;
    }
    #queue {
        height: 1fr;
        border: none;
        background: $surface;
    }
    #preview {
        height: 1fr;
        padding: 0;
        /* left-align + top prevents Rich from re-wrapping the ANSI rows,
           which would shred the half-block grid. */
        content-align: left top;
    }
    #log {
        height: 1fr;
        border: none;
    }
    #statusbar {
        height: 1;
        padding: 0 1;
        background: $boost;
    }
    ProgressBar {
        margin: 0 1;
    }
    """

    BINDINGS: ClassVar[list[Binding]] = [
        # Esc blurs focus so single-letter bindings fire instead of
        # going into the focused text widget.
        Binding("escape", "blur", "Unfocus", show=True),
        Binding("t", "focus_prompt", "Prompt"),
        Binding("n", "focus_negative", "Negative"),
        Binding("p", "focus_palette", "Palette"),
        Binding("c", "focus_colors", "Colors"),
        Binding("s", "focus_seed", "Seed"),
        Binding("m", "focus_steps", "Steps"),
        Binding("e", "enqueue", "Enqueue"),
        Binding("x", "clear_prompt", "Clear prompt"),
        Binding("X", "clear_negative", "Clear neg"),
        Binding("i", "interrupt", "Interrupt"),
        Binding("k", "clear_done", "Clear done"),
        Binding("o", "open_external", "Open"),
        Binding("f", "full_preview", "Full preview"),
        Binding("l", "toggle_log", "Log"),
        Binding("v", "paste_civitai", "Paste CivitAI"),
        Binding("q", "quit", "Quit"),
    ]

    server_state: reactive[str] = reactive("starting")

    def __init__(self) -> None:
        super().__init__()
        self.server = ComfyServer()
        self.client: ComfyClient | None = None
        self.queue: list[QueueEntry] = []
        self._next_idx = 1
        self._running_entry: QueueEntry | None = None
        self._ws_task: asyncio.Task | None = None
        self._poll_task: asyncio.Task | None = None
        self._last_status: str = "booting…"
        self._queue_remaining: int = 0
        # palette_filename -> (color_count, rich-Text swatch) — built lazily
        # by `_palette_options()` once per palette.
        self._palette_meta: dict[str, tuple[int, object]] = {}
        # Persisted defaults for every UI control. Changed values are
        # snapshotted back into this object and written on change.
        self._settings: settings_store.Settings = settings_store.load()
        s = self._settings
        self._checkpoint: str = s.checkpoint
        self._lora: str = s.lora
        self._vae: str = s.vae
        self._dither: str = s.dither
        self._cleanup_colors: bool = s.cleanup_colors
        self._pixelize: str = s.pixelize
        self._apply_pixeldetector: bool = s.apply_pixeldetector
        self._grid_pixelate_size: int = s.grid_pixelate_size
        self._cfg: float = s.cfg
        self._sampler: str = s.sampler
        self._scheduler: str = s.scheduler
        self._clip_skip: int = s.clip_skip
        # Saved (prompt, negative) pairs — persisted to saved_prompts.json.
        self._saved_prompts: list[prompt_store.SavedPrompt] = prompt_store.load()

    # -- Layout -------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with TabbedContent(initial="tab-generate", id="tabs"):
            with TabPane("Generate", id="tab-generate"):
                yield from self._compose_generate_tab()
            with TabPane("Preview", id="tab-preview"):
                yield from self._compose_preview_tab()
            with TabPane("Models", id="tab-models"):
                yield from self._compose_models_tab()
            with TabPane("Tools", id="tab-tools"):
                yield from self._compose_tools_tab()
        # Log panel lives at the app root so it overlays regardless of the
        # active tab. Hidden by default; toggled with `l`.
        with Vertical(id="log-panel", classes="panel") as l_panel:
            l_panel.border_title = "ComfyUI log  (l)"
            yield RichLog(id="log", highlight=True, markup=False, auto_scroll=True)
        yield ProgressBar(total=28, show_eta=False, id="progress")
        yield Static("booting…", id="statusbar")
        yield Footer()

    def _compose_preview_tab(self) -> ComposeResult:
        with Horizontal(id="preview-root"):
            with Vertical(id="preview-panel", classes="panel") as pv_panel:
                pv_panel.border_title = "Preview"
                yield Static("(no job completed yet)", id="preview")
            with Vertical(id="queue-panel", classes="panel") as q_panel:
                q_panel.border_title = "Queue  (q)"
                yield ListView(id="queue")
                with Horizontal(classes="buttons"):
                    yield Button("Clear done  [k]", id="btn-clear")
                    yield Button("Interrupt  [i]", id="btn-interrupt", variant="warning")

    def _compose_generate_tab(self) -> ComposeResult:
        with Horizontal(id="bottom-row"):
            # Saved prompts (left)
            with Vertical(id="saved-panel", classes="panel") as sv_panel:
                sv_panel.border_title = "Saved prompts"
                yield Select(
                    self._saved_options() or [("(none)", "")],
                    id="sel-saved",
                    allow_blank=True,
                    prompt="(pick)",
                )
                yield Input(placeholder="name…", id="save-name")
                yield Button("Save", id="btn-save-prompt", variant="primary")
                yield Button("Load", id="btn-load-prompt")
                yield Button("Delete", id="btn-delete-prompt", variant="warning")

            # Parameters (flex, middle)
            with Vertical(id="params-panel", classes="panel") as params:
                params.border_title = "Parameters"
                with Vertical(id="prompt-sub", classes="sub-panel") as ps:
                    ps.border_title = "Prompt  (t)"
                    yield TextArea(self._settings.prompt, id="prompt")
                    with Horizontal(classes="prompt-actions"):
                        yield Button("Clear  [x]", id="btn-clear-prompt", classes="preset")
                with Vertical(id="negative-sub", classes="sub-panel") as ns:
                    ns.border_title = "Negative  (n)"
                    yield TextArea(self._settings.negative, id="negative")
                    with Horizontal(classes="prompt-actions"):
                        yield Button("Clear  [X]", id="btn-clear-negative", classes="preset")
                        yield Button("Reset default", id="btn-reset-negative", classes="preset")
                with Horizontal(classes="field"):
                    yield Label("[P]alette:", classes="field-label", markup=False)
                    yield Select(
                        self._palette_options(),
                        id="palette",
                        allow_blank=False,
                        value=self._initial_palette(),
                        tooltip="Lospec palette used to reduce the image's colors.",
                    )
                yield Static("", id="palette-strip", classes="palette-strip")
                with Horizontal(classes="field"):
                    yield Label("[C]olors (2-256):", classes="field-label", markup=False)
                    yield Input(
                        value=str(self._settings.colors),
                        id="colors",
                        max_length=3,
                        classes="compact",
                        tooltip=(
                            "Max palette colors in the output. Lower = chunkier "
                            "pixel-art look (e.g. 8–16). Higher = smoother shading."
                        ),
                    )
                    for n in COLOR_PRESETS:
                        btn = Button(str(n), id=f"preset-colors-{n}", classes="preset")
                        btn.can_focus = False
                        yield btn
                with Horizontal(classes="field"):
                    yield Label("[S]eed:", classes="field-label", markup=False)
                    yield Input(
                        value=self._settings.seed,
                        id="seed",
                        placeholder="blank = random each run",
                        tooltip="RNG seed. Same seed + same prompt = reproducible image.",
                    )
                with Horizontal(classes="field"):
                    yield Label("Sa[m]pler steps:", classes="field-label", markup=False)
                    yield Input(
                        value=str(self._settings.steps),
                        id="steps",
                        max_length=3,
                        classes="compact",
                        tooltip=(
                            "Diffusion steps. More steps = slower but usually better "
                            "detail. 20–30 is the sweet spot."
                        ),
                    )
                    for n in STEP_PRESETS:
                        btn = Button(str(n), id=f"preset-steps-{n}", classes="preset")
                        btn.can_focus = False
                        yield btn
                with Horizontal(classes="buttons"):
                    yield Button("Enqueue  [e]", id="btn-enqueue", variant="primary")

            # Generation info (right)
            with Vertical(id="info-panel", classes="panel") as i_panel:
                i_panel.border_title = "Generation info"
                yield TextArea("", id="info", read_only=True, show_line_numbers=False)

    def _compose_models_tab(self) -> ComposeResult:
        with Vertical(id="models-wrap"):
            with Vertical(id="models-panel", classes="panel") as m_panel:
                m_panel.border_title = "Models"
                with Horizontal(classes="field"):
                    yield Label("Checkpoint:", classes="field-label", markup=False)
                    yield Select(
                        [(n, n) for n in self._files_in(CHECKPOINTS_DIR)] or [(self._checkpoint, self._checkpoint)],
                        id="sel-checkpoint",
                        value=self._checkpoint,
                        allow_blank=False,
                        tooltip="Base SDXL checkpoint. Pick one from models/checkpoints/.",
                    )
                with Horizontal(classes="field"):
                    yield Label("LoRA:", classes="field-label", markup=False)
                    yield Select(
                        [(n, n) for n in self._files_in(LORAS_DIR)] or [(self._lora, self._lora)],
                        id="sel-lora",
                        value=self._lora,
                        allow_blank=False,
                        tooltip="LoRA adapter applied on top of the checkpoint.",
                    )
                with Horizontal(classes="field"):
                    yield Label("VAE:", classes="field-label", markup=False)
                    yield Select(
                        [(n, n) for n in self._files_in(VAE_DIR)] or [(self._vae, self._vae)],
                        id="sel-vae",
                        value=self._vae,
                        allow_blank=False,
                        tooltip="VAE used to decode latents back to pixels.",
                    )
            yield Static(
                "Changes apply to the next enqueued job. Currently running "
                "jobs keep the models they were submitted with.",
                id="models-note",
            )

    def _compose_tools_tab(self) -> ComposeResult:
        with Vertical(id="tools-wrap"):
            with Vertical(id="sampler-panel", classes="panel") as sm_panel:
                sm_panel.border_title = "Sampler"
                with Horizontal(classes="field"):
                    yield Label("CFG scale:", classes="field-label", markup=False)
                    yield Input(
                        value=str(self._cfg),
                        id="cfg",
                        max_length=5,
                        classes="compact",
                        tooltip=(
                            "CFG (Classifier-Free Guidance) scale — how hard the "
                            "sampler pushes the image toward the prompt.\n"
                            "• 1–3: very loose, prompt-ignoring, creative\n"
                            "• 3.5–5: soft, clean, good for pixel art\n"
                            "• 6–8: strong adherence (Illustrious default)\n"
                            "• 9+: oversaturated, burned highlights, 'fried' look\n"
                            "Too high is worse than too low for palette-swap work."
                        ),
                    )
                    for n in CFG_PRESETS:
                        label = str(n) if n != int(n) else str(int(n))
                        # ids can't contain '.', so replace with '_' for the id
                        # (label stays human-readable).
                        id_safe = label.replace(".", "_")
                        btn = Button(label, id=f"preset-cfg-{id_safe}", classes="preset")
                        btn.can_focus = False
                        yield btn
                with Horizontal(classes="field"):
                    yield Label("Sampler:", classes="field-label", markup=False)
                    yield Select(
                        [(n, n) for n in SAMPLER_OPTIONS],
                        id="sel-sampler",
                        value=self._sampler if self._sampler in SAMPLER_OPTIONS else SAMPLER_OPTIONS[0],
                        allow_blank=False,
                        tooltip=(
                            "Denoising algorithm.\n"
                            "• euler: fast, deterministic, flat areas\n"
                            "• euler_ancestral: +random noise each step → more "
                            "variety, noisier regions (hurts palette swap)\n"
                            "• heun: 2nd-order Euler, cleaner but 2× slower\n"
                            "• dpmpp_2m: fast, detailed, converges well ~20 steps\n"
                            "• dpmpp_2m_sde: stochastic variant, richer detail\n"
                            "• dpmpp_sde: single-step SDE, very detailed, slow\n"
                            "• dpmpp_3m_sde: 3rd-order, highest quality, slowest\n"
                            "• uni_pc / uni_pc_bh2: unified predictor-corrector — "
                            "converges cleanest in few steps (recommended for "
                            "pixel art, pairs with karras)\n"
                            "• ddim: old baseline, deterministic, fewer options"
                        ),
                    )
                with Horizontal(classes="field"):
                    yield Label("Scheduler:", classes="field-label", markup=False)
                    yield Select(
                        [(n, n) for n in SCHEDULER_OPTIONS],
                        id="sel-scheduler",
                        value=self._scheduler if self._scheduler in SCHEDULER_OPTIONS else SCHEDULER_OPTIONS[0],
                        allow_blank=False,
                        tooltip=(
                            "How noise levels are distributed across the N steps "
                            "(the sampler follows this curve).\n"
                            "• normal: linear σ decay, balanced default\n"
                            "• karras: denser sampling at low noise → crisper "
                            "output, pairs best with uni_pc / dpmpp_2m\n"
                            "• exponential: geometric decay, smooth transitions\n"
                            "• simple: ComfyUI's minimalist default (template)\n"
                            "• sgm_uniform: uniform in signal-to-noise, SDXL-tuned\n"
                            "• beta: biased toward cleanup at the end, fine detail"
                        ),
                    )
                with Horizontal(classes="field"):
                    yield Label("Clip skip:", classes="field-label", markup=False)
                    yield Select(
                        [(str(n), n) for n in CLIP_SKIP_OPTIONS],
                        id="sel-clip-skip",
                        value=self._clip_skip if self._clip_skip in CLIP_SKIP_OPTIONS else 1,
                        allow_blank=False,
                        tooltip=(
                            "How many final CLIP text-encoder layers to drop.\n"
                            "• 1 = use all layers (default for standard SDXL)\n"
                            "• 2 = skip the last layer (NAI-style; recommended "
                            "for Illustrious and most SDXL-anime checkpoints — "
                            "they were trained this way and 'expect' it)\n"
                            "Match whatever the model card on Civitai says. "
                            "Illustrious-XL ships with clipSkip=2."
                        ),
                    )
            with Vertical(id="tools-panel", classes="panel") as t_panel:
                t_panel.border_title = "PixelArt converter"
                with Horizontal(classes="field"):
                    yield Label("Dither:", classes="field-label", markup=False)
                    yield Select(
                        [(d, d) for d in DITHER_OPTIONS],
                        id="sel-dither",
                        value=self._dither,
                        allow_blank=False,
                        tooltip=(
                            "How to approximate out-of-palette colors by "
                            "scattering nearby palette colors.\n"
                            "• none: hard-snap to nearest palette color — "
                            "cleanest, most 'pixel-art' look (recommended)\n"
                            "• bayer: ordered 8×8 matrix, retro CRT/GameBoy feel\n"
                            "• floyd-steinberg: error-diffusion, smooth gradients "
                            "but adds noise that reads as grit at 1×\n"
                            "• atkinson: lighter error-diffusion, classic Mac look"
                        ),
                    )
                with Horizontal(classes="field"):
                    yield Label("Cleanup colors:", classes="field-label", markup=False)
                    yield Checkbox(
                        "Remove isolated pixels after palette swap",
                        value=self._cleanup_colors,
                        id="chk-cleanup",
                        tooltip=(
                            "Post-process: find single-pixel specks (< ~2% of "
                            "the image) and repaint them with the dominant "
                            "neighboring color.\n"
                            "ON = fewer noise pixels, cleaner solid regions "
                            "(recommended for pixel art).\n"
                            "OFF = preserves every pixel exactly as quantized, "
                            "including JPEG-like grit."
                        ),
                    )
                with Horizontal(classes="field"):
                    yield Label("Pixelize:", classes="field-label", markup=False)
                    yield Select(
                        [(p, p) for p in PIXELIZE_OPTIONS],
                        id="sel-pixelize",
                        value=self._pixelize,
                        allow_blank=False,
                        tooltip=(
                            "How the 1024×1024 diffusion output is reduced to a "
                            "pixel-art grid before the palette swap.\n"
                            "• Grid.pixelate: block-median sampling at grid-size "
                            "(e.g. 8 → 128×128 effective pixels). Produces clean "
                            "chunky pixels. Recommended.\n"
                            "• Image.quantize: per-pixel palette remap at full "
                            "1024 res — NO downsample, so every sub-pixel detail "
                            "becomes a 1px speckle. Looks like a palette-filtered "
                            "photo, not pixel art.\n"
                            "• NP.quantize: numpy k-means variant, mostly same "
                            "issue as Image.quantize."
                        ),
                    )
                with Horizontal(classes="field"):
                    yield Label("Grid size:", classes="field-label", markup=False)
                    yield Select(
                        [(str(n), n) for n in GRID_PIXELATE_OPTIONS],
                        id="sel-grid-size",
                        value=self._grid_pixelate_size,
                        allow_blank=False,
                        tooltip=(
                            "Block size used by Grid.pixelate. On a 1024×1024 "
                            "canvas:\n"
                            "• 4 → 256×256 effective pixels (very fine, close "
                            "to Image.quantize artifacts)\n"
                            "• 6 → 170×170\n"
                            "• 8 → 128×128 (sweet spot for pixel art, default)\n"
                            "• 12 → 85×85 (chunky sprite look)\n"
                            "• 16 → 64×64 (very blocky, retro 8-bit feel)"
                        ),
                    )
                with Horizontal(classes="field"):
                    yield Label("Extra reduce:", classes="field-label", markup=False)
                    yield Checkbox(
                        "apply_pixeldetector_max_colors (adds a 3rd quantize pass — usually leave off)",
                        value=self._apply_pixeldetector,
                        id="chk-apply-pd",
                        tooltip=(
                            "Runs an additional pixeldetector auto-quantize "
                            "pass AFTER the palette swap. Tries to further "
                            "reduce the color count by detecting 'natural' "
                            "pixel-art color boundaries.\n"
                            "OFF = 2 passes (quantize → palette swap), clean.\n"
                            "ON = 3 passes, can shift hues or wash detail; "
                            "useful only if the palette swap left too many "
                            "near-duplicate colors. Usually leave off."
                        ),
                    )
            yield Static(
                "Changes apply to the next enqueued job and persist to "
                "settings.json so they're restored on restart.",
                id="tools-note",
            )

    # -- Saved prompts ------------------------------------------------------

    def _saved_options(self) -> list[tuple[str, str]]:
        return [(p.name, p.name) for p in self._saved_prompts]

    def _refresh_saved_select(self) -> None:
        sel = self.query_one("#sel-saved", Select)
        opts = self._saved_options() or [("(none)", "")]
        sel.set_options(opts)

    # -- Persistent settings ------------------------------------------------

    def _snapshot_settings(self) -> settings_store.Settings:
        """Read every persisted UI control's live value into a Settings.

        Silently tolerates missing widgets — this runs at app shutdown too,
        and during run_test some controls may be mid-teardown.
        """
        s = self._settings
        def _q_text(selector: str, default: str) -> str:
            try:
                return self.query_one(selector, TextArea).text
            except Exception:  # pylint: disable=broad-except
                return default
        def _q_val(selector: str, default: str) -> str:
            try:
                return self.query_one(selector, Input).value
            except Exception:  # pylint: disable=broad-except
                return default
        def _q_int(selector: str, default: int) -> int:
            try:
                return int(self.query_one(selector, Input).value or default)
            except (ValueError, TypeError, Exception):  # pylint: disable=broad-except
                return default
        def _q_float(selector: str, default: float) -> float:
            try:
                return float(self.query_one(selector, Input).value or default)
            except (ValueError, TypeError, Exception):  # pylint: disable=broad-except
                return default
        def _q_sel(selector: str, default):
            try:
                v = self.query_one(selector, Select).value
                return default if v is Select.BLANK else v
            except Exception:  # pylint: disable=broad-except
                return default
        return settings_store.Settings(
            prompt=_q_text("#prompt", s.prompt),
            negative=_q_text("#negative", s.negative),
            palette=str(_q_sel("#palette", s.palette)),
            colors=_q_int("#colors", s.colors),
            seed=_q_val("#seed", s.seed),
            steps=_q_int("#steps", s.steps),
            cfg=_q_float("#cfg", s.cfg),
            sampler=str(_q_sel("#sel-sampler", s.sampler)),
            scheduler=str(_q_sel("#sel-scheduler", s.scheduler)),
            clip_skip=int(_q_sel("#sel-clip-skip", s.clip_skip)),
            checkpoint=self._checkpoint,
            lora=self._lora,
            vae=self._vae,
            dither=self._dither,
            cleanup_colors=self._cleanup_colors,
            pixelize=self._pixelize,
            apply_pixeldetector=self._apply_pixeldetector,
            grid_pixelate_size=self._grid_pixelate_size,
        )

    def _save_settings(self) -> None:
        try:
            self._settings = self._snapshot_settings()
            settings_store.save(self._settings)
        except Exception as e:  # pylint: disable=broad-except
            self._set_status(f"settings save failed: {e}")

    # -- Model discovery helper ---------------------------------------------

    @staticmethod
    def _files_in(directory: Path) -> list[str]:
        if not directory.exists():
            return []
        return sorted(
            p.name
            for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in (".safetensors", ".ckpt", ".pt")
            and not p.name.startswith("put_")
        )

    # -- Palette discovery --------------------------------------------------

    def _palette_names(self) -> list[str]:
        names: list[str] = []
        if PALETTES_DIR.exists():
            names = sorted(p.name for p in PALETTES_DIR.iterdir() if p.suffix.lower() == ".png")
        if not names:
            names = ["pico-8-1x.png"]
        priority = ["pico-8-1x.png", "aap-64-1x.png", "endesga-32-1x.png"]
        head = [n for n in priority if n in names]
        tail = [n for n in names if n not in head]
        return head + tail

    def _palette_options(self) -> list[tuple[object, str]]:
        """Return ``(rich-Text label, filename)`` tuples for the Select.

        Labels include the palette name, its exact color count, and a truecolor
        swatch so the dropdown shows the actual palette while you scroll.
        """
        opts: list[tuple[object, str]] = []
        for name in self._palette_names():
            display = name.replace("-1x.png", "")
            cached = self._palette_meta.get(name)
            if cached is None:
                try:
                    count, text = palette_swatch_text(PALETTES_DIR / name, display)
                    self._palette_meta[name] = (count, text)
                    cached = (count, text)
                except Exception:  # pylint: disable=broad-except
                    # Fall back to a plain-string label if PIL can't read it.
                    opts.append((display, name))
                    continue
            opts.append((cached[1], name))
        return opts

    def _default_palette(self) -> str:
        for name in self._palette_names():
            if name == "pico-8-1x.png":
                return name
        return self._palette_names()[0]

    def _initial_palette(self) -> str:
        """Palette to pre-select at startup. Prefer last-saved choice, fall
        back to ``pico-8-1x.png``, finally to whatever palette exists."""
        wanted = self._settings.palette
        names = self._palette_names()
        if wanted and wanted in names:
            return wanted
        return self._default_palette()

    # -- Lifecycle ----------------------------------------------------------

    async def on_mount(self) -> None:
        self.theme = "gruvbox"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        self._set_status("Starting ComfyUI…")
        self._update_palette_strip(self._default_palette())
        self._render_info(None)
        self.run_worker(self._boot_server(), exclusive=True, name="boot")

    async def _boot_server(self) -> None:
        try:
            await self.server.start()
            await self.server.wait_ready(timeout=300)
        except Exception as e:  # pylint: disable=broad-except
            self.post_message(ServerFailed(repr(e)))
            return
        self.post_message(ServerReady())

    async def on_server_ready(self, _msg: ServerReady) -> None:
        self.server_state = "ready"
        self.client = ComfyClient()
        await self.client.__aenter__()
        self._ws_task = asyncio.create_task(self._ws_listener(), name="ws")
        self._set_status(f"Ready (PID {self.server.pid}). Type a prompt, then Ctrl+E.")
        self._dispatch_next()

    async def on_server_failed(self, msg: ServerFailed) -> None:
        self.server_state = "failed"
        self._set_status(f"ComfyUI failed to start: {msg.reason}")
        self._append_log(msg.reason)
        self._toggle_log(force_on=True)
        for line in list(self.server.log)[-30:]:
            self._append_log(line)

    async def on_unmount(self) -> None:
        if self._ws_task:
            self._ws_task.cancel()
        if self.client:
            await self.client.__aexit__(None, None, None)
        await self.server.stop()

    # -- Event plumbing -----------------------------------------------------

    async def _ws_listener(self) -> None:
        assert self.client
        try:
            async for ev in self.client.events():
                if isinstance(ev, ProgressEvent):
                    self.post_message(ProgressUpdated(ev))
                elif isinstance(ev, ExecutedEvent):
                    png, path = await self._fetch_and_save(ev)
                    self.post_message(JobExecuted(ev, png, path))
                elif isinstance(ev, StatusEvent):
                    self.post_message(StatusChanged(ev.queue_remaining))
        except asyncio.CancelledError:
            raise
        except Exception as e:  # pylint: disable=broad-except
            self._set_status(f"websocket: {e}")

    async def _fetch_and_save(self, ev: ExecutedEvent) -> tuple[bytes, Path]:
        assert self.client
        image = ev.images[0]
        png = await self.client.fetch_image(
            image["filename"], image.get("subfolder", ""), image.get("type", "output")
        )
        out = OUTPUT_DIR / image["filename"]
        if not out.exists():
            out.write_bytes(png)
        return png, out

    # -- Queue / dispatch ---------------------------------------------------

    def _make_entry(self) -> QueueEntry | None:
        prompt = self.query_one("#prompt", TextArea).text.strip()
        palette = str(self.query_one("#palette", Select).value)
        try:
            colors = int(self.query_one("#colors", Input).value or "16")
        except ValueError:
            colors = 16
        seed_str = self.query_one("#seed", Input).value.strip()
        try:
            seed = int(seed_str) if seed_str else None
        except ValueError:
            seed = None
        try:
            steps = int(self.query_one("#steps", Input).value or "28")
        except ValueError:
            steps = 28
        try:
            cfg = float(self.query_one("#cfg", Input).value or self._cfg)
        except ValueError:
            cfg = self._cfg
        negative = self.query_one("#negative", TextArea).text
        job = Job(
            prompt=prompt,
            negative_prompt=negative,
            palette_filename=palette,
            max_colors=colors,
            seed=seed,
            steps=steps,
        )
        assert job.seed is not None
        entry = QueueEntry(
            idx=self._next_idx,
            prompt=prompt,
            negative_prompt=negative,
            palette_filename=palette,
            max_colors=colors,
            seed=job.seed,
            steps=steps,
            checkpoint=self._checkpoint,
            lora=self._lora,
            vae=self._vae,
            dither=self._dither,
            cleanup_colors=self._cleanup_colors,
            pixelize=self._pixelize,
            apply_pixeldetector=self._apply_pixeldetector,
            grid_pixelate_size=self._grid_pixelate_size,
            cfg=cfg,
            sampler=self._sampler,
            scheduler=self._scheduler,
            clip_skip=self._clip_skip,
        )
        entry.progress = (0, steps)
        self._next_idx += 1
        return entry

    def action_enqueue(self) -> None:
        entry = self._make_entry()
        if entry is None:
            return
        self.queue.append(entry)
        self._refresh_queue()
        self._dispatch_next()

    # -- Focus shortcuts (Alt+letter) --------------------------------------

    def action_focus_prompt(self) -> None:
        self.query_one("#prompt", TextArea).focus()

    def action_focus_palette(self) -> None:
        sel = self.query_one("#palette", Select)
        sel.focus()
        # Open the dropdown immediately so Alt+P == "show palette menu".
        try:
            sel.action_show_overlay()
        except Exception:  # pylint: disable=broad-except
            try:
                sel.expanded = True  # older Textual fallback
            except Exception:  # pylint: disable=broad-except
                pass

    def action_focus_colors(self) -> None:
        inp = self.query_one("#colors", Input)
        inp.focus()
        inp.action_end()

    def action_focus_seed(self) -> None:
        inp = self.query_one("#seed", Input)
        inp.focus()
        inp.action_end()

    def action_focus_steps(self) -> None:
        inp = self.query_one("#steps", Input)
        inp.focus()
        inp.action_end()

    def action_focus_negative(self) -> None:
        self.query_one("#negative", TextArea).focus()

    def action_clear_prompt(self) -> None:
        # `load_text` is what the `.text` setter calls internally — call it
        # directly so the intent is explicit and we don't leave focus on the
        # cleared widget (which on some terminals hides the cursor reset).
        self.query_one("#prompt", TextArea).load_text("")

    def action_clear_negative(self) -> None:
        self.query_one("#negative", TextArea).load_text("")

    def _update_palette_strip(self, palette_filename: str) -> None:
        strip = self.query_one("#palette-strip", Static)
        path = PALETTES_DIR / palette_filename
        if not path.exists():
            strip.update("(palette file missing)")
            return
        try:
            from rich.text import Text
            max_cells = max(16, (strip.size.width or 60))
            ansi = render_palette_strip(path, max_cells=max_cells)
            strip.update(Text.from_ansi(ansi))
        except Exception as e:  # pylint: disable=broad-except
            strip.update(f"(palette error: {e})")

    def on_select_changed(self, event: Select.Changed) -> None:
        sel_id = event.select.id
        if event.value is Select.BLANK:
            return
        value = str(event.value)
        if sel_id == "palette":
            self._update_palette_strip(value)
        elif sel_id == "sel-checkpoint":
            self._checkpoint = value
            self._set_status(f"checkpoint → {value}")
        elif sel_id == "sel-lora":
            self._lora = value
            self._set_status(f"lora → {value}")
        elif sel_id == "sel-vae":
            self._vae = value
            self._set_status(f"vae → {value}")
        elif sel_id == "sel-dither":
            self._dither = value
            self._set_status(f"dither → {value}")
        elif sel_id == "sel-pixelize":
            self._pixelize = value
            self._set_status(f"pixelize → {value}")
        elif sel_id == "sel-grid-size":
            try:
                self._grid_pixelate_size = int(event.value)
            except (TypeError, ValueError):
                pass
            self._set_status(f"grid size → {self._grid_pixelate_size}")
        elif sel_id == "sel-sampler":
            self._sampler = value
            self._set_status(f"sampler → {value}")
        elif sel_id == "sel-scheduler":
            self._scheduler = value
            self._set_status(f"scheduler → {value}")
        elif sel_id == "sel-clip-skip":
            try:
                self._clip_skip = int(event.value)
            except (TypeError, ValueError):
                pass
            self._set_status(f"clip_skip → {self._clip_skip}")
        # Any setting change updates the "pending" generation-info panel,
        # unless the user currently has a queue row selected.
        self._refresh_pending_info()
        self._save_settings()

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        cid = event.checkbox.id
        if cid == "chk-cleanup":
            self._cleanup_colors = bool(event.value)
            self._set_status(f"cleanup_colors → {self._cleanup_colors}")
            self._refresh_pending_info()
        elif cid == "chk-apply-pd":
            self._apply_pixeldetector = bool(event.value)
            self._set_status(f"apply_pixeldetector → {self._apply_pixeldetector}")
            self._refresh_pending_info()
        self._save_settings()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id in ("colors", "steps", "seed", "cfg"):
            if event.input.id == "cfg":
                try:
                    self._cfg = float(event.value or self._cfg)
                except (TypeError, ValueError):
                    pass
            self._refresh_pending_info()
            self._save_settings()

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id in ("prompt", "negative"):
            self._save_settings()

    def _refresh_pending_info(self) -> None:
        """Refresh info panel with pending settings unless a done job is selected."""
        sel = self._selected_entry()
        if sel is not None and sel.status == "done":
            self._render_info(sel)
        else:
            self._render_info(None)

    def action_clear_done(self) -> None:
        self.queue = [e for e in self.queue if e.status not in ("done", "error")]
        self._renumber()
        self._refresh_queue()

    def _renumber(self) -> None:
        for i, e in enumerate(self.queue, start=1):
            e.idx = i
        self._next_idx = len(self.queue) + 1

    def action_open_external(self) -> None:
        entry = self._selected_entry() or self._last_completed()
        if entry and entry.output_path and entry.output_path.exists():
            opener = shutil.which("xdg-open") or shutil.which("open")
            if opener:
                subprocess.Popen(
                    [opener, str(entry.output_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self._set_status(f"opened {entry.output_path.name}")
            else:
                self._set_status("no xdg-open/open found")
        else:
            self._set_status("no output to open yet")

    def action_full_preview(self) -> None:
        entry = self._selected_entry() or self._last_completed()
        if not entry or not entry.image_bytes:
            self._set_status("no output to preview yet")
            return
        mode = _detect_graphics_protocol()
        if mode is None:
            self._set_status("no inline graphics; press o to open externally")
            return
        self._show_fullscreen(entry.image_bytes, mode)

    def _show_fullscreen(self, png: bytes, mode: str) -> None:
        import sys
        from pixeltui.image_render import _render_iterm, _render_kitty
        cols, rows = shutil.get_terminal_size((80, 24))
        budget_cols = max(10, cols - 2)
        budget_rows = max(4, rows - 2)
        seq = (_render_kitty if mode == "kitty" else _render_iterm)(
            png, budget_cols, budget_rows,
        )
        with self.suspend():
            sys.stdout.write("\x1b[2J\x1b[H")
            sys.stdout.write(seq)
            sys.stdout.write("\n")
            sys.stdout.flush()
            try:
                input("press Enter to return to TUI ")
            except (EOFError, KeyboardInterrupt):
                pass

    def action_toggle_log(self) -> None:
        self._toggle_log()

    def action_blur(self) -> None:
        """Clear focus from any text widget so single-letter bindings fire."""
        self.set_focus(None)

    def action_interrupt(self) -> None:
        self.run_worker(self._interrupt(), exclusive=False)

    def action_paste_civitai(self) -> None:
        """Open a modal for pasting A1111/CivitAI generation parameters."""
        self.push_screen(PasteCivitaiScreen(), self._on_civitai_pasted)

    def _on_civitai_pasted(self, text: str | None) -> None:
        if not text:
            return
        parsed = parse_a1111(text)
        if parsed is None:
            self._set_status(
                "paste: no 'Steps:' line found — not A1111 format"
            )
            return
        applied, skipped = self._apply_civitai_params(parsed)
        parts: list[str] = []
        if applied:
            parts.append(f"applied: {', '.join(applied)}")
        if skipped:
            parts.append(f"skipped: {', '.join(skipped)}")
        self._set_status("paste: " + ("; ".join(parts) if parts else "nothing to apply"))
        self._save_settings()
        self._refresh_pending_info()

    def _match_checkpoint(self, raw: str) -> str | None:
        """Best-effort map of an A1111 'Model: ...' string to an installed file.

        CivitAI writes backslash-separated Windows paths like
        ``ILL\\plantMilkModelSuite_walnut.safetensors``; installed files are
        flat filenames under ``models/checkpoints/``. Normalize slashes, then
        try exact → basename → startswith against the on-disk list.
        """
        if not raw:
            return None
        available = self._files_in(CHECKPOINTS_DIR)
        if not available:
            return None
        candidate = raw.replace("\\", "/").strip()
        base = candidate.rsplit("/", 1)[-1]
        for name in available:
            if name == candidate:
                return name
        for name in available:
            if name == base:
                return name
        for name in available:
            if name.startswith(candidate) or name.startswith(base):
                return name
        return None

    def _apply_civitai_params(self, p: ParsedParams) -> tuple[list[str], list[str]]:
        """Push parsed params into the matching widgets. Returns (applied, skipped).

        Rules: only touch fields the block actually contains. Skip any enum
        value that isn't in the running Select's options (applying an
        out-of-enum value would produce HTTP 400 at queue time — we'd rather
        the user see "skipped: sampler(LMS)" and pick one manually).
        """
        applied: list[str] = []
        skipped: list[str] = []

        if p.positive is not None:
            self.query_one("#prompt", TextArea).load_text(p.positive)
            applied.append("prompt")
        if p.negative is not None:
            self.query_one("#negative", TextArea).load_text(p.negative)
            applied.append("negative")
        if p.seed is not None:
            self.query_one("#seed", Input).value = str(p.seed)
            applied.append(f"seed={p.seed}")
        if p.steps is not None:
            self.query_one("#steps", Input).value = str(p.steps)
            applied.append(f"steps={p.steps}")
        if p.cfg is not None:
            self.query_one("#cfg", Input).value = str(p.cfg)
            self._cfg = p.cfg
            applied.append(f"cfg={p.cfg}")
        if p.sampler is not None:
            if p.sampler in SAMPLER_OPTIONS:
                self.query_one("#sel-sampler", Select).value = p.sampler
                self._sampler = p.sampler
                applied.append(f"sampler={p.sampler}")
            else:
                skipped.append(f"sampler({p.sampler})")
        if p.scheduler is not None:
            if p.scheduler in SCHEDULER_OPTIONS:
                self.query_one("#sel-scheduler", Select).value = p.scheduler
                self._scheduler = p.scheduler
                applied.append(f"scheduler={p.scheduler}")
            else:
                skipped.append(f"scheduler({p.scheduler})")
        if p.clip_skip is not None:
            if p.clip_skip in CLIP_SKIP_OPTIONS:
                self.query_one("#sel-clip-skip", Select).value = p.clip_skip
                self._clip_skip = p.clip_skip
                applied.append(f"clip_skip={p.clip_skip}")
            else:
                skipped.append(f"clip_skip({p.clip_skip})")
        if p.model is not None:
            match = self._match_checkpoint(p.model)
            if match is not None:
                self.query_one("#sel-checkpoint", Select).value = match
                self._checkpoint = match
                applied.append(f"checkpoint={match}")
            else:
                skipped.append(f"model({p.model})")
        # Size is informational only — the workflow is pinned to the
        # EmptyLatentImage in workflow_template.json. Report it so the user
        # isn't surprised that 1024x1536 didn't take effect.
        if p.width is not None and p.height is not None:
            skipped.append(f"size({p.width}x{p.height}, template is 1024x1024)")
        # Anything the parser didn't know what to do with.
        if p.unknown:
            skipped.append("fields=" + ",".join(sorted(p.unknown.keys())))
        return applied, skipped

    def _toggle_log(self, force_on: bool = False) -> None:
        panel = self.query_one("#log-panel")
        if force_on:
            panel.add_class("visible")
        else:
            panel.toggle_class("visible")

    def _dispatch_next(self) -> None:
        if self.server_state != "ready":
            return
        if self._running_entry is not None:
            return
        nxt = next((e for e in self.queue if e.status == "queued"), None)
        if nxt is None:
            return
        self._running_entry = nxt
        nxt.status = "running"
        self._refresh_queue()
        self.run_worker(self._submit(nxt), exclusive=False, name=f"submit-{nxt.idx}")

    async def _submit(self, entry: QueueEntry) -> None:
        assert self.client
        workflow = build_prompt(
            Job(
                prompt=entry.prompt,
                negative_prompt=entry.negative_prompt,
                palette_filename=entry.palette_filename,
                max_colors=entry.max_colors,
                seed=entry.seed,
                steps=entry.steps,
                checkpoint=entry.checkpoint or None,
                lora=entry.lora or None,
                vae=entry.vae or None,
                dither=entry.dither,
                cleanup_colors=entry.cleanup_colors,
                pixelize=entry.pixelize,
                apply_pixeldetector_max_colors=entry.apply_pixeldetector,
                grid_pixelate_size=entry.grid_pixelate_size,
                cfg=entry.cfg,
                sampler_name=entry.sampler,
                scheduler=entry.scheduler,
                clip_skip=entry.clip_skip,
            )
        )
        try:
            entry.prompt_id = await self.client.queue_prompt(workflow)
            self._set_status(f"submitted #{entry.idx} ({entry.prompt_id[:8]}…)")
        except Exception as e:  # pylint: disable=broad-except
            entry.status = "error"
            self._running_entry = None
            self._set_status(f"submit failed: {e}")
            self._refresh_queue()
            self._dispatch_next()

    # -- Message handlers ---------------------------------------------------

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-enqueue":
            self.action_enqueue()
        elif bid == "btn-clear-prompt":
            self.action_clear_prompt()
        elif bid == "btn-clear-negative":
            self.action_clear_negative()
        elif bid == "btn-reset-negative":
            self.query_one("#negative", TextArea).text = DEFAULT_NEGATIVE_PROMPT
        elif bid == "btn-clear":
            self.action_clear_done()
        elif bid == "btn-interrupt":
            self.run_worker(self._interrupt(), exclusive=False)
        elif bid.startswith("preset-colors-"):
            self.query_one("#colors", Input).value = bid[len("preset-colors-"):]
        elif bid.startswith("preset-steps-"):
            self.query_one("#steps", Input).value = bid[len("preset-steps-"):]
        elif bid.startswith("preset-cfg-"):
            self.query_one("#cfg", Input).value = bid[len("preset-cfg-"):].replace("_", ".")
        elif bid == "btn-save-prompt":
            self._action_save_prompt()
        elif bid == "btn-load-prompt":
            self._action_load_prompt()
        elif bid == "btn-delete-prompt":
            self._action_delete_prompt()

    # -- Saved-prompt actions -----------------------------------------------

    def _action_save_prompt(self) -> None:
        name = self.query_one("#save-name", Input).value.strip()
        if not name:
            self._set_status("save failed: name required")
            return
        prompt_t = self.query_one("#prompt", TextArea).text
        neg_t = self.query_one("#negative", TextArea).text
        self._saved_prompts = prompt_store.upsert(self._saved_prompts, name, prompt_t, neg_t)
        self._refresh_saved_select()
        self.query_one("#save-name", Input).value = ""
        # Re-select the just-saved name so Load acts on it by default.
        try:
            self.query_one("#sel-saved", Select).value = name
        except Exception:  # pylint: disable=broad-except
            pass
        self._set_status(f"saved '{name}'")

    def _resolve_saved_name(self) -> str | None:
        """Return the currently selected saved-prompt name, or None.

        Accepts any non-empty value that matches a stored prompt's name;
        rejects Textual's blank sentinel and the ``(none)`` placeholder we
        inject when there are no saved prompts.
        """
        sel = self.query_one("#sel-saved", Select)
        val = sel.value
        if val is None or not isinstance(val, str) or not val:
            return None
        known = {p.name for p in self._saved_prompts}
        return val if val in known else None

    def _action_load_prompt(self) -> None:
        name = self._resolve_saved_name()
        if name is None:
            self._set_status("load failed: no saved prompt selected")
            return
        match = next(p for p in self._saved_prompts if p.name == name)
        self.query_one("#prompt", TextArea).load_text(match.prompt)
        self.query_one("#negative", TextArea).load_text(match.negative)
        self._set_status(f"loaded '{name}'")

    def _action_delete_prompt(self) -> None:
        name = self._resolve_saved_name()
        if name is None:
            self._set_status("delete failed: no saved prompt selected")
            return
        self._saved_prompts = prompt_store.delete(self._saved_prompts, name)
        self._refresh_saved_select()
        self._set_status(f"deleted '{name}'")

    async def _interrupt(self) -> None:
        if self.client:
            try:
                await self.client.interrupt()
                self._set_status("interrupt sent")
            except Exception as e:  # pylint: disable=broad-except
                self._set_status(f"interrupt failed: {e}")

    def on_progress_updated(self, msg: ProgressUpdated) -> None:
        ev = msg.ev
        entry = self._entry_for(ev.prompt_id)
        if entry:
            entry.progress = (ev.value, ev.max)
            self._refresh_queue()
        bar = self.query_one("#progress", ProgressBar)
        bar.total = ev.max
        bar.progress = ev.value

    def on_job_executed(self, msg: JobExecuted) -> None:
        entry = self._entry_for(msg.ev.prompt_id)
        if entry:
            entry.status = "done"
            entry.output_path = msg.path
            entry.image_bytes = msg.png
            if entry is self._running_entry:
                self._running_entry = None
            self._refresh_queue()
            self._render_preview(entry)
            self._set_status(f"done #{entry.idx} → {msg.path.name}")
        self._dispatch_next()

    def on_status_changed(self, msg: StatusChanged) -> None:
        self._queue_remaining = msg.queue_remaining
        self._render_statusbar()

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        entry = self._selected_entry()
        if entry is None:
            self._render_info(None)
            return
        # Always show the selected entry's settings in the info panel, even
        # for queued/running ones — not just completed. Preview only updates
        # when the PNG is available.
        self._render_info(entry)
        if entry.status == "done":
            self._render_preview(entry)

    # -- Rendering helpers --------------------------------------------------

    def _entry_for(self, prompt_id: str) -> QueueEntry | None:
        if not prompt_id:
            return self._running_entry
        return next((e for e in self.queue if e.prompt_id == prompt_id), None)

    def _selected_entry(self) -> QueueEntry | None:
        lv = self.query_one("#queue", ListView)
        idx = lv.index
        if idx is None or idx < 0 or idx >= len(self.queue):
            return None
        return self.queue[idx]

    def _last_completed(self) -> QueueEntry | None:
        for e in reversed(self.queue):
            if e.status == "done":
                return e
        return None

    def _refresh_queue(self) -> None:
        lv = self.query_one("#queue", ListView)
        preserved = lv.index
        lv.clear()
        for e in self.queue:
            glyph = {"queued": "·", "running": "▶", "done": "✓", "error": "✗"}.get(e.status, "·")
            pal = e.palette_filename.replace("-1x.png", "")
            prog = f"{e.progress[0]}/{e.progress[1]}" if e.status == "running" else ""
            summary = e.prompt if len(e.prompt) <= 40 else e.prompt[:37] + "…"
            line = f"{glyph} #{e.idx}  {summary}  [{pal}]"
            if prog:
                line += f"  {prog}"
            lv.append(ListItem(Label(line)))
        if preserved is not None and preserved < len(self.queue):
            lv.index = preserved

    def on_resize(self, event) -> None:
        # Re-render at the new pane size so the user sees the extra detail.
        entry = self._selected_entry() or self._last_completed()
        if entry and entry.status == "done" and entry.image_bytes:
            self._render_preview(entry)

    def _render_preview(self, entry: QueueEntry) -> None:
        preview = self.query_one("#preview", Static)
        if not entry.image_bytes:
            preview.update("(no job completed yet)")
            self._render_info(None)
            return
        pw = preview.size.width or 60
        ph = preview.size.height or 20
        cols = max(16, pw - 1)
        rows = max(6, ph - 1)
        try:
            ansi = render_png(entry.image_bytes, max_cols=cols, max_rows=rows)
        except Exception as e:  # pylint: disable=broad-except
            preview.update(f"preview error: {e}")
            return
        from rich.text import Text
        preview.update(Text.from_ansi(ansi))
        self._render_info(entry)

    def _render_info(self, entry: QueueEntry | None) -> None:
        """Populate the Generation-info panel.

        ``entry`` = a queue row (e.g. a completed/running job) shows the
        settings that job was submitted with.
        ``entry=None`` shows the *pending* settings — what the next Enqueue
        will capture — pulled live from the form + model-tab state.
        """
        try:
            info = self.query_one("#info", TextArea)
        except Exception:  # pylint: disable=broad-except
            return  # panel not mounted yet (e.g. very early on_mount)

        if entry is None:
            heading = "Pending (next enqueue)"
            try:
                palette = str(self.query_one("#palette", Select).value)
            except Exception:  # pylint: disable=broad-except
                palette = ""
            try:
                colors = self.query_one("#colors", Input).value or "16"
            except Exception:  # pylint: disable=broad-except
                colors = "16"
            try:
                steps = self.query_one("#steps", Input).value or "28"
            except Exception:  # pylint: disable=broad-except
                steps = "28"
            try:
                seed = self.query_one("#seed", Input).value.strip() or "random"
            except Exception:  # pylint: disable=broad-except
                seed = "random"
            ckpt = self._checkpoint
            lora = self._lora
            vae = self._vae
            dither = self._dither
            cleanup = self._cleanup_colors
            pixelize = self._pixelize
            apply_pd = self._apply_pixeldetector
            grid_size = self._grid_pixelate_size
            try:
                cfg_val = self.query_one("#cfg", Input).value or str(self._cfg)
            except Exception:  # pylint: disable=broad-except
                cfg_val = str(self._cfg)
            sampler = self._sampler
            scheduler = self._scheduler
            clip_skip = self._clip_skip
            output_line = None
        else:
            heading = f"Job #{entry.idx} — {entry.status}"
            palette = entry.palette_filename
            colors = str(entry.max_colors)
            steps = str(entry.steps)
            seed = str(entry.seed)
            ckpt = entry.checkpoint
            lora = entry.lora
            vae = entry.vae
            dither = entry.dither
            cleanup = entry.cleanup_colors
            pixelize = entry.pixelize
            apply_pd = entry.apply_pixeldetector
            grid_size = entry.grid_pixelate_size
            cfg_val = str(entry.cfg)
            sampler = entry.sampler
            scheduler = entry.scheduler
            clip_skip = entry.clip_skip
            output_line = entry.output_path.name if entry.output_path else None

        pal = palette.replace("-1x.png", "") if palette else "(none)"
        ckpt_s = ckpt.replace(".safetensors", "") if ckpt else "(template)"
        lora_s = lora.replace(".safetensors", "") if lora else "(template)"
        vae_s = vae.replace(".safetensors", "") if vae else "(template)"
        lines = [
            heading,
            "",
            f"Checkpoint:  {ckpt_s}",
            f"LoRA:        {lora_s}",
            f"VAE:         {vae_s}",
            f"Palette:     {pal}  (max {colors} colors)",
            f"Pixelize:    {pixelize}   grid={grid_size}",
            f"Dither:      {dither}    Cleanup: {cleanup}    ApplyPD: {apply_pd}",
            f"Sampler:     {sampler} / {scheduler}",
            f"CFG:         {cfg_val}    Clip skip: {clip_skip}",
            f"Steps:       {steps}    Seed: {seed}",
        ]
        if output_line:
            lines.append(f"Output:      {output_line}")
        info.load_text("\n".join(lines))

    def _append_log(self, line: str) -> None:
        log = self.query_one("#log", RichLog)
        log.write(line)

    def _set_status(self, text: str) -> None:
        self._last_status = text
        self._render_statusbar()

    def _render_statusbar(self) -> None:
        bar = self.query_one("#statusbar", Static)
        stamp = datetime.now().strftime("%H:%M:%S")
        state = self.server_state
        suffix = f"  (remote queue: {self._queue_remaining})" if self._queue_remaining else ""
        bar.update(f"[{stamp}] [{state}] {self._last_status}{suffix}")
