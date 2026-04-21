"""Talk to the ComfyUI HTTP + WebSocket API."""
from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass
from typing import AsyncIterator

import aiohttp

from pixeltui.config import COMFY_BASE, COMFY_WS, SAVE_NODE_ID


@dataclass
class ProgressEvent:
    prompt_id: str
    value: int
    max: int


@dataclass
class ExecutedEvent:
    prompt_id: str
    node: str
    images: list[dict]  # each has filename/subfolder/type


@dataclass
class StatusEvent:
    queue_remaining: int


class ComfyClient:
    def __init__(self) -> None:
        self.client_id = uuid.uuid4().hex
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> "ComfyClient":
        self._session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *exc) -> None:
        if self._session:
            await self._session.close()

    async def queue_prompt(self, workflow: dict) -> str:
        assert self._session
        payload = {"prompt": workflow, "client_id": self.client_id}
        async with self._session.post(f"{COMFY_BASE}/prompt", json=payload) as r:
            if r.status >= 400:
                body = await r.text()
                # ComfyUI returns JSON {"error":..., "node_errors":{...}} on 400.
                # Surface the body so the user sees which node/field failed.
                snippet = body[:600] if body else "(empty body)"
                raise RuntimeError(f"/prompt {r.status}: {snippet}")
            data = await r.json()
            return data["prompt_id"]

    async def interrupt(self) -> None:
        assert self._session
        async with self._session.post(f"{COMFY_BASE}/interrupt") as r:
            r.raise_for_status()

    async def fetch_image(self, filename: str, subfolder: str, kind: str) -> bytes:
        assert self._session
        params = {"filename": filename, "subfolder": subfolder, "type": kind}
        async with self._session.get(f"{COMFY_BASE}/view", params=params) as r:
            r.raise_for_status()
            return await r.read()

    async def events(self) -> AsyncIterator[object]:
        """Yield ProgressEvent / ExecutedEvent / StatusEvent from the websocket.

        Runs until the websocket closes or an exception is raised.
        """
        url = f"{COMFY_WS}?clientId={self.client_id}"
        async with aiohttp.ClientSession() as ws_session:
            async with ws_session.ws_connect(url, heartbeat=30) as ws:
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    try:
                        payload = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    kind = payload.get("type")
                    data = payload.get("data", {})
                    if kind == "progress":
                        yield ProgressEvent(
                            prompt_id=data.get("prompt_id", ""),
                            value=int(data.get("value", 0)),
                            max=int(data.get("max", 1)),
                        )
                    elif kind == "executed":
                        if data.get("node") == SAVE_NODE_ID:
                            output = data.get("output") or {}
                            images = output.get("images", []) or []
                            if images:
                                yield ExecutedEvent(
                                    prompt_id=data.get("prompt_id", ""),
                                    node=data.get("node", ""),
                                    images=images,
                                )
                    elif kind == "status":
                        q = data.get("status", {}).get("exec_info", {}).get("queue_remaining", 0)
                        yield StatusEvent(queue_remaining=int(q))
