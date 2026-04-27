# pixeltui

A Textual TUI for queueing pixel-art generation jobs against ComfyUI.

## What it does

- Auto-starts ComfyUI as a subprocess (and shuts it down on exit)
- Lets you write a prompt, pick a Lospec palette, set seed/steps/color count
- Queues jobs serially, streams progress over the ComfyUI WebSocket
- Saves each result PNG and renders a preview in the right pane using
  - Kitty graphics protocol (Kitty, WezTerm, Ghostty)
  - iTerm2 inline images
  - Unicode half-block true-color fallback (any terminal)

## Setup

`pixeltui` runs *inside* an existing ComfyUI install — it boots ComfyUI as
a subprocess from its parent directory.

```bash
# 1. Clone into your ComfyUI tree
cd /path/to/ComfyUI
git clone https://github.com/<user>/pixeltui.git

# 2. Bootstrap deps, custom nodes, and the SDXL VAE
venv/bin/python pixeltui/scripts/bootstrap.py

# 3. Fetch the gated CivitAI models the script prints "ACTION REQUIRED" for:
#      - Illustrious-XL-v1.0.safetensors        -> models/checkpoints/
#      - skormino_pixel_art_style_v8.safetensors -> models/loras/
#    Set CIVITAI_TOKEN and fill in `civitai_version_id` in
#    pixeltui/scripts/bootstrap.py to skip the manual step on future runs.

# 4. Run
venv/bin/python -m pixeltui
```

The bootstrap script is idempotent — re-run any time to top up missing
pieces. It accepts `--no-pip`, `--no-custom-nodes`, `--no-models`,
`--force`, and `--comfy-root PATH` to override auto-detection.

## Run

```bash
cd /path/to/ComfyUI
venv/bin/python -m pixeltui
```

First launch takes ~30–60 s while ComfyUI loads the Illustrious checkpoint.

## Keys

Single-letter bindings — press **Esc** first to blur the prompt/input you're
typing in, then the letter below fires the action. The footer at the bottom
always lists the current bindings.

| Key   | Action                                                      |
|-------|-------------------------------------------------------------|
| Esc   | Unfocus the current text field (so letters fire as keys)    |
| T     | Focus the promp**t** editor                                 |
| P     | Open the **p**alette dropdown                               |
| C     | Focus the **c**olors input                                  |
| S     | Focus the **s**eed input                                    |
| M     | Focus the sa**m**pler-steps input                           |
| E     | **E**nqueue the current prompt                              |
| I     | **I**nterrupt the running job                               |
| K     | Clear done / errored jobs from the queue                    |
| O     | **O**pen the selected (or last) output in an image viewer   |
| L     | Toggle the ComfyUI server-**l**og pane                      |
| Q     | **Q**uit (stops ComfyUI cleanly)                            |

Typical flow: type your prompt → `Esc` → `P` (pick palette) → `E` (enqueue).

Highlighting a completed job in the queue re-renders its preview.

## Layout

```
┌─ Prompt ─────────────────────┐┌─ Preview ──────────────┐
│ <TextArea>                   ││                        │
│ Palette: [▼]  Colors: 16     ││   (rendered image)     │
│ Seed: ___     Steps: 28      ││                        │
│ [Enqueue] [Clear] [Interrupt]││                        │
│                              ││                        │
│ Queue:                       ││                        │
│   ✓ #1  a fantasy sword      ││                        │
│   ▶ #2  a robot cat   12/28  ││                        │
│   · #3  a haunted castle     ││                        │
└──────────────────────────────┘└────────────────────────┘
 [▮▮▮▮▮▮░░░░]  [status line]
```

## Assumptions

- ComfyUI lives one directory above this one, with its venv at `venv/`
  (override at runtime by editing `config.py:COMFY_ROOT`).
- Workflow template file is `workflow_template.json` next to this README.
- Palettes come from `custom_nodes/ComfyUI-PixelArt-Detector/palettes/1x/`
  (cloned by `scripts/bootstrap.py`).
- The workflow references `Illustrious-XL-v1.0.safetensors`,
  `skormino_pixel_art_style_v8.safetensors`, and `sdxl_vae.safetensors`
  in `models/checkpoints/`, `models/loras/`, and `models/vae/` respectively.
  `scripts/bootstrap.py` auto-fetches the VAE; the other two are gated on
  CivitAI and need manual placement (or a `CIVITAI_TOKEN`).
- ComfyUI binds `127.0.0.1:8188` (default); change in `config.py` if you
  need a different host/port.
