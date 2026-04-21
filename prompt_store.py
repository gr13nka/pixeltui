"""Persistent storage for saved (prompt, negative_prompt) pairs."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

SAVED_PROMPTS_FILE = Path(__file__).resolve().parent / "saved_prompts.json"


@dataclass
class SavedPrompt:
    name: str
    prompt: str
    negative: str


def load() -> list[SavedPrompt]:
    if not SAVED_PROMPTS_FILE.exists():
        return []
    try:
        data = json.loads(SAVED_PROMPTS_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return []
    out: list[SavedPrompt] = []
    for d in data:
        if isinstance(d, dict) and "name" in d:
            out.append(SavedPrompt(
                name=str(d["name"]),
                prompt=str(d.get("prompt", "")),
                negative=str(d.get("negative", "")),
            ))
    return out


def save(prompts: list[SavedPrompt]) -> None:
    tmp = SAVED_PROMPTS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps([asdict(p) for p in prompts], indent=2))
    tmp.replace(SAVED_PROMPTS_FILE)


def upsert(prompts: list[SavedPrompt], name: str, prompt: str, negative: str) -> list[SavedPrompt]:
    for p in prompts:
        if p.name == name:
            p.prompt = prompt
            p.negative = negative
            break
    else:
        prompts.append(SavedPrompt(name, prompt, negative))
    save(prompts)
    return prompts


def delete(prompts: list[SavedPrompt], name: str) -> list[SavedPrompt]:
    prompts[:] = [p for p in prompts if p.name != name]
    save(prompts)
    return prompts
