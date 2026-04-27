#!/usr/bin/env python3
"""Bootstrap pixeltui's runtime dependencies into a ComfyUI install.

Installs the pip deps from pixeltui/requirements.txt into ComfyUI's venv,
clones the required custom_nodes, and fetches the model files referenced
by workflow_template.json. Re-running is safe: anything already in place
is skipped.

Usage (from anywhere):
    python pixeltui/scripts/bootstrap.py [flags]

Flags:
    --comfy-root PATH    Override the auto-detected ComfyUI parent.
    --no-pip             Skip pip install.
    --no-custom-nodes    Skip git-cloning custom_nodes.
    --no-models          Skip fetching model files.
    --force              Re-download model files even if present.

Env vars:
    CIVITAI_TOKEN        If set, gated CivitAI models with a known
                         version_id will be auto-downloaded with this
                         bearer token. Without it, the script prints
                         manual-download instructions.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path


# Each entry becomes  COMFY_ROOT/custom_nodes/<name>  via `git clone <url>`.
CUSTOM_NODES = [
    {
        "name": "ComfyUI-PixelArt-Detector",
        "url":  "https://github.com/dimtoneff/ComfyUI-PixelArt-Detector",
    },
]

# Each entry becomes  COMFY_ROOT/models/<subdir>/<filename>.
# - "url" present  : direct stream-download (used for free/redistributable files).
# - "civitai_version_id" present + CIVITAI_TOKEN env set : auto-download via API.
# - Otherwise: print manual instructions, skip.
MODELS = [
    {
        "filename": "sdxl_vae.safetensors",
        "subdir":   "vae",
        "url":      "https://huggingface.co/stabilityai/sdxl-vae/resolve/main/sdxl_vae.safetensors",
        "note":     "SDXL VAE from stabilityai/sdxl-vae on HuggingFace.",
    },
    {
        "filename": "Illustrious-XL-v1.0.safetensors",
        "subdir":   "checkpoints",
        # civitai_version_id: leave unset until you have the right ID,
        # then auto-download will work whenever CIVITAI_TOKEN is set.
        "search_url": "https://civitai.com/search/models?query=Illustrious-XL",
        "note":       "Gated on CivitAI. Search for 'Illustrious-XL v1.0' and download the .safetensors.",
    },
    {
        "filename": "skormino_pixel_art_style_v8.safetensors",
        "subdir":   "loras",
        "search_url": "https://civitai.com/search/models?query=skormino+pixel+art",
        "note":       "Gated on CivitAI. Search for the 'skormino pixel art style' LoRA, v8.",
    },
]


# ---------- helpers ---------------------------------------------------------

def info(msg: str) -> None:
    print(f"  {msg}")


def section(msg: str) -> None:
    print(f"\n== {msg} ==")


def err(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)


def detect_comfy_root() -> Path:
    """pixeltui/scripts/bootstrap.py -> ComfyUI/"""
    return Path(__file__).resolve().parent.parent.parent


def sanity_check(comfy_root: Path) -> Path:
    """Verify ComfyUI layout. Returns the venv python path."""
    main_py = comfy_root / "main.py"
    venv_py = comfy_root / "venv" / "bin" / "python"
    if not main_py.is_file():
        err(f"ComfyUI not found: {main_py} is missing.")
        err("Pass --comfy-root /path/to/ComfyUI if it lives elsewhere,")
        err("or install ComfyUI first: https://github.com/comfyanonymous/ComfyUI")
        sys.exit(1)
    if not venv_py.is_file():
        err(f"ComfyUI venv python not found at {venv_py}.")
        err("Create it with:  python -m venv venv  (inside ComfyUI/)")
        err("Then install ComfyUI's own requirements before running bootstrap.")
        sys.exit(1)
    return venv_py


def install_pip(venv_py: Path, pixeltui_dir: Path) -> None:
    section("Installing pip dependencies")
    req = pixeltui_dir / "requirements.txt"
    if not req.is_file():
        info(f"No requirements.txt at {req}; skipping.")
        return
    info(f"Running: {venv_py} -m pip install -r {req}")
    subprocess.run([str(venv_py), "-m", "pip", "install", "-r", str(req)], check=True)


def clone_custom_nodes(comfy_root: Path) -> tuple[int, int]:
    section("Cloning custom_nodes")
    cn_dir = comfy_root / "custom_nodes"
    cn_dir.mkdir(parents=True, exist_ok=True)
    cloned = skipped = 0
    for entry in CUSTOM_NODES:
        target = cn_dir / entry["name"]
        if target.exists():
            info(f"[skip]  {entry['name']} already present at {target}")
            skipped += 1
            continue
        info(f"[clone] {entry['url']} -> {target}")
        subprocess.run(["git", "clone", entry["url"], str(target)], check=True)
        cloned += 1
    return cloned, skipped


def _format_size(n: int) -> str:
    units = ["B", "KB", "MB", "GB"]
    i = 0
    f = float(n)
    while f >= 1024 and i < len(units) - 1:
        f /= 1024
        i += 1
    return f"{f:.1f} {units[i]}"


def download(url: str, dest: Path, headers: dict[str, str] | None = None) -> None:
    """Stream-download with progress and atomic rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req) as resp:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        chunk = 1024 * 1024  # 1 MB
        done = 0
        last_print = -1
        with open(part, "wb") as out:
            while True:
                buf = resp.read(chunk)
                if not buf:
                    break
                out.write(buf)
                done += len(buf)
                # Print every ~5 MB or every 10% if total known.
                if total:
                    pct = int(done * 100 / total)
                    if pct >= last_print + 5:
                        last_print = pct
                        print(f"      {pct:3d}%  ({_format_size(done)} / {_format_size(total)})")
                else:
                    if done // (5 * 1024 * 1024) > last_print:
                        last_print = done // (5 * 1024 * 1024)
                        print(f"      {_format_size(done)} downloaded")
    part.replace(dest)


def fetch_models(comfy_root: Path, force: bool) -> tuple[int, int, int]:
    section("Fetching models")
    fetched = skipped = manual = 0
    civitai_token = os.environ.get("CIVITAI_TOKEN")

    for entry in MODELS:
        subdir = comfy_root / "models" / entry["subdir"]
        target = subdir / entry["filename"]

        if target.exists() and not force:
            info(f"[skip]  {entry['filename']} already at {target}")
            skipped += 1
            continue

        if "url" in entry:
            info(f"[fetch] {entry['filename']} from {entry['url']}")
            try:
                download(entry["url"], target)
                fetched += 1
            except urllib.error.URLError as e:
                err(f"download failed for {entry['filename']}: {e}")
                manual += 1
            continue

        if "civitai_version_id" in entry and civitai_token:
            url = f"https://civitai.com/api/download/models/{entry['civitai_version_id']}"
            info(f"[fetch] {entry['filename']} via CivitAI API (token set)")
            try:
                download(url, target, headers={"Authorization": f"Bearer {civitai_token}"})
                fetched += 1
                continue
            except urllib.error.URLError as e:
                err(f"CivitAI download failed for {entry['filename']}: {e}")
                # fall through to manual block

        # Manual fallback.
        manual += 1
        print()
        print(f"  ACTION REQUIRED: {entry['filename']}")
        print(f"    target dir : {subdir}")
        if "note" in entry:
            print(f"    note       : {entry['note']}")
        if "search_url" in entry:
            print(f"    search     : {entry['search_url']}")
        if "civitai_version_id" in entry and not civitai_token:
            print(f"    automation : set CIVITAI_TOKEN env var to auto-download next time")
        print(f"    place file : {target}")
        print()

    return fetched, skipped, manual


# ---------- main ------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--comfy-root", type=Path, default=None,
                   help="Override auto-detected ComfyUI parent directory.")
    p.add_argument("--no-pip", action="store_true", help="Skip pip install.")
    p.add_argument("--no-custom-nodes", action="store_true", help="Skip cloning custom_nodes.")
    p.add_argument("--no-models", action="store_true", help="Skip model fetching.")
    p.add_argument("--force", action="store_true", help="Re-download models even if present.")
    args = p.parse_args()

    comfy_root = (args.comfy_root or detect_comfy_root()).resolve()
    pixeltui_dir = Path(__file__).resolve().parent.parent

    print(f"ComfyUI root : {comfy_root}")
    print(f"pixeltui dir : {pixeltui_dir}")

    venv_py = sanity_check(comfy_root)

    if not shutil.which("git"):
        err("git not found on PATH — required to clone custom_nodes.")
        return 1

    if not args.no_pip:
        install_pip(venv_py, pixeltui_dir)

    cn_cloned = cn_skipped = 0
    if not args.no_custom_nodes:
        cn_cloned, cn_skipped = clone_custom_nodes(comfy_root)

    m_fetched = m_skipped = m_manual = 0
    if not args.no_models:
        m_fetched, m_skipped, m_manual = fetch_models(comfy_root, args.force)

    section("Summary")
    print(f"  custom_nodes : {cn_cloned} cloned, {cn_skipped} already present")
    print(f"  models       : {m_fetched} downloaded, {m_skipped} already present, {m_manual} need manual action")
    print()
    print(f"  Run pixeltui with:")
    print(f"    {venv_py} -m pixeltui")
    print()
    return 0 if m_manual == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
