# pixeltui — Claude Code project notes

Terminal UI (Textual) for queueing pixel-art image-generation jobs against a
locally-managed ComfyUI server. This file captures conventions, gotchas, and
"don't re-learn this" facts accumulated over previous sessions.

## What this project is

- A single-user Textual app that boots its own ComfyUI subprocess, talks to
  it over HTTP + WebSocket, and enqueues SDXL-diffusion jobs that produce
  palette-reduced pixel-art PNGs.
- Built for **Illustrious-XL** + a **pixel-art LoRA** + the
  **ComfyUI-PixelArt-Detector** custom node (for Lospec palette swap and
  grid pixelation).
- Not multi-user, not networked. Everything is local to one ComfyUI install.

## Running & testing

```bash
# Run the TUI
venv/bin/python -m pixeltui

# Compile-check all modules
venv/bin/python -m py_compile pixeltui/*.py

# Headless pilot (Textual's app.run_test) — the fastest correctness check
venv/bin/python - <<'PY'
import asyncio
from pixeltui.app import PixelTUI
async def run():
    app = PixelTUI()
    async with app.run_test() as pilot:
        await pilot.pause()
        # query widgets, poke values, assert
asyncio.run(run())
PY

# Validate a built workflow against the LIVE ComfyUI (catches enum errors)
venv/bin/python -c "
import json
from pixeltui.workflow import Job, build_prompt
print(json.dumps({'prompt': build_prompt(Job(prompt='x', palette_filename='pico-8-1x.png')), 'client_id': 't'}))
" > /tmp/wf.json
curl -sS -X POST http://127.0.0.1:8188/prompt -H 'Content-Type: application/json' --data @/tmp/wf.json -w '\nHTTP %{http_code}\n'
# Then: curl -sS -X POST http://127.0.0.1:8188/interrupt  # cancel it
```

## File map

| File | Role |
|------|------|
| `app.py` | The Textual `App` — compose(), CSS, bindings, every event handler. Big file. |
| `comfy_server.py` | Manages the ComfyUI subprocess (start/stop/ready-check/log capture). |
| `comfy_client.py` | aiohttp HTTP + WS client. `queue_prompt`, `interrupt`, `events()` async iterator. |
| `workflow.py` | `Job` dataclass + `build_prompt(job)` that clones the JSON template and applies overrides. |
| `workflow_template.json` | API-format ComfyUI workflow. **Source of truth** for node structure + defaults. |
| `config.py` | All constants: paths, node IDs, enum option lists, default strings. |
| `settings_store.py` | Persists every UI control to `settings.json` (atomic JSON). Auto-loaded on startup. |
| `prompt_store.py` | Persists named `(prompt, negative)` pairs to `saved_prompts.json`. |
| `image_render.py` | PNG → ANSI-escape rendering for the Preview panel; palette swatches for Select labels. |
| `settings.json` | Generated; gitignore. |
| `saved_prompts.json` | Generated; gitignore. |

## ComfyUI workflow template — the core contract

`workflow_template.json` is the single source of truth for the node graph.
Current nodes:

| ID | Class | Purpose |
|----|-------|---------|
| 1 | CheckpointLoaderSimple | Base SDXL checkpoint (Illustrious-XL) |
| 2 | LoraLoader | Pixel-art LoRA applied over checkpoint |
| 3 | CLIPTextEncode | Positive prompt (consumes node 12's CLIP) |
| 4 | CLIPTextEncode | Negative prompt (consumes node 12's CLIP) |
| 5 | EmptyLatentImage | 1024×1024 canvas |
| 6 | KSampler | Sampler + scheduler + CFG + seed + steps |
| 7 | VAELoader | SDXL VAE |
| 8 | VAEDecode | Latent → pixels |
| 9 | PixelArtLoadPalettes | Loads a Lospec PNG palette |
| 10 | PixelArtDetectorConverter | Pixelate + palette swap + cleanup |
| 11 | SaveImage | Writes output PNG |
| 12 | CLIPSetLastLayer | Clip skip (stop_at_clip_layer = -N) |

**If you add or rename a node, update `config.py` *_NODE_ID constants in
the same commit.** `workflow.py:build_prompt` looks nodes up by these IDs.

## ComfyUI enum pitfalls (these have bitten us)

- `pixelize` on `PixelArtDetectorConverter` accepts **exactly**:
  `"Image.quantize"`, `"Grid.pixelate"`, `"NP.quantize"` — NOT snake_case.
  The node code falls through to pixelate() for anything non-`Image.quantize`
  and non-`NP.quantize`, but ComfyUI's **`/prompt` validator rejects values
  not in the declared INPUT_TYPES enum BEFORE execution**. You'll get
  `HTTP 400` with `"<field>: 'foo' not in [<enums>]"` in the body.
- `CLIPSetLastLayer.stop_at_clip_layer` uses negative indices: `-1` =
  "use all layers" (no skip), `-2` = "skip last layer" (clipSkip=2).
  In our code we flip the sign: `stop_at_clip_layer = -clip_skip`.
- `comfy_client.queue_prompt` **must surface the response body** on 4xx/5xx
  — the default `raise_for_status()` swallows ComfyUI's validation error
  messages. Current impl captures `.text()` and raises `RuntimeError`.

## Textual 8.2.4 quirks we've hit

- `Select.BLANK` does NOT reliably `is`-compare in headless pilot tests.
  The sentinel prints as `Select.NULL` and `sel.value is Select.BLANK`
  can return False. For robust "is anything selected?" checks, test
  membership against a known-good set (see
  `app.py:_resolve_saved_name`).
- Widget IDs cannot contain `.` or start with a digit. For CFG preset
  buttons we replace `.` with `_` in the id and flip it back when
  handling the click.
- `pilot.click("#button-id")` doesn't always fire the handler reliably in
  `run_test`. For tests, call the action method directly:
  `app._action_save_prompt()`.
- Tooltips support multi-line strings and render as popups on hover.
  In some terminals (tmux with mouse capture off), focus the widget via
  Tab instead of hovering.

## Persistence model

Two independent JSON stores, both atomic-write (tmp + `.replace`):

- **`settings.json`** (via `settings_store.Settings`): every UI control —
  prompt, negative, palette, colors, seed, steps, cfg, sampler, scheduler,
  clip_skip, checkpoint, lora, vae, dither, cleanup_colors, pixelize,
  apply_pixeldetector, grid_pixelate_size. Saved on **every change**
  (Select.Changed, Input.Changed, Checkbox.Changed, TextArea.Changed).
  Loaded on startup and used as widget defaults in `compose()`. Unknown
  keys in the file are silently ignored so the schema can grow.
- **`saved_prompts.json`** (via `prompt_store`): list of named
  `(prompt, negative)` pairs the user explicitly saved via the Saved
  prompts panel. Separate from settings because these are curated, not
  auto-captured.

When adding a new UI control:
1. Add field to `settings_store.Settings` with a sensible default.
2. Read from `self._settings.<field>` in `compose()` to set initial value.
3. Mirror the value into `self._<field>` in `__init__` if handlers need it.
4. Extend `_snapshot_settings()` to capture it.
5. Call `self._save_settings()` from the widget's Changed handler.

## Tab layout

- **Generate**: 3 panels — Saved prompts | Parameters | Generation info.
  Parameters holds prompt, negative, palette, colors, seed, steps,
  enqueue button.
- **Preview**: 2 panels — Preview (PNG as ANSI) | Queue (ListView +
  Clear done + Interrupt).
- **Models**: Select dropdowns for checkpoint, lora, vae (scanned from
  `models/` subdirs).
- **Tools**: two panels — Sampler (cfg, sampler, scheduler, clip_skip)
  and PixelArt converter (dither, cleanup, pixelize, grid size, apply_pd).

The Log panel is an **app-root overlay** (outside TabbedContent) toggled
by `l`, so it works regardless of active tab.

## Coding conventions

- No emojis in source or docs.
- No speculative abstractions. The project is single-user; we don't need
  factories, plugin systems, or config-file layering.
- Tooltips on controls should be **educational** — explain what the
  parameter does and what each choice means. Users are not expected to
  already know stable-diffusion or pixel-art jargon.
- Widget IDs are **stable contracts**. Event handlers and tests query by
  id. Renaming an id means finding every reference.
- Atomic writes for any JSON we persist (tmp file + `.replace()`). Never
  truncate-in-place.
- Terse updates, no status-line spam. One `_set_status()` per user action.

## What NOT to touch without thinking

- **Node IDs in `workflow_template.json`** — keyed everywhere via
  `config.py` constants. If you must rename, rename both.
- **`comfy_client.queue_prompt` error-surfacing** — without it, `HTTP 400`
  from enum mismatches becomes an opaque "submit failed".
- **Widget IDs** `#prompt`, `#negative`, `#palette`, `#colors`, `#seed`,
  `#steps`, `#cfg`, `#sel-sampler`, `#sel-scheduler`, `#sel-clip-skip`,
  `#sel-checkpoint`, `#sel-lora`, `#sel-vae`, `#sel-dither`,
  `#sel-pixelize`, `#sel-grid-size`, `#chk-cleanup`, `#chk-apply-pd`,
  `#preview`, `#queue`, `#sel-saved`, `#info`, `#log`, `#palette-strip`,
  `#statusbar`, `#log-panel`, `#save-name` — all referenced by event
  handlers, `_render_info`, `_snapshot_settings`.
- **`Grid.pixelate` + `cleanup_colors=true` + `grid_pixelate_grid_scan_size=8`**
  is the combination that produces clean pixel art on a 1024 canvas.
  Changing any one of these will regress the output quality we fixed
  earlier — the diagnosis was in pixelUtils.py:269-289 (pixelate() does
  block-median sampling only under the Grid.pixelate branch).

## Future work — things explicitly not done

- Batch size > 1 (would need output-selector UI).
- Image-to-image or inpainting (would need new template + nodes).
- Non-SDXL checkpoints (CLIP skip semantics differ for SD1.5).
- Multi-GPU dispatch.
- Networked / remote ComfyUI servers (all URLs hardcoded to localhost in
  `config.py`).
