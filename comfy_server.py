"""Manage a ComfyUI backend subprocess tied to the TUI lifetime."""
from __future__ import annotations

import asyncio
import collections
import signal
from typing import Deque

import aiohttp

from pixeltui.config import COMFY_BASE, COMFY_MAIN, COMFY_PYTHON, COMFY_ROOT


class ComfyServer:
    def __init__(self, log_capacity: int = 400) -> None:
        self.proc: asyncio.subprocess.Process | None = None
        self.log: Deque[str] = collections.deque(maxlen=log_capacity)
        self._reader_task: asyncio.Task | None = None

    async def start(self) -> None:
        if self.proc is not None:
            return
        self.proc = await asyncio.create_subprocess_exec(
            str(COMFY_PYTHON),
            str(COMFY_MAIN),
            cwd=str(COMFY_ROOT),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        self._reader_task = asyncio.create_task(self._drain_logs())

    async def _drain_logs(self) -> None:
        assert self.proc and self.proc.stdout
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                break
            self.log.append(line.decode(errors="replace").rstrip())

    async def wait_ready(self, timeout: float = 300.0) -> None:
        """Poll /system_stats until it returns 200 or we time out."""
        deadline = asyncio.get_event_loop().time() + timeout
        async with aiohttp.ClientSession() as session:
            while asyncio.get_event_loop().time() < deadline:
                if self.proc and self.proc.returncode is not None:
                    raise RuntimeError(
                        f"ComfyUI exited early with code {self.proc.returncode}. "
                        f"Last log: {list(self.log)[-5:]}"
                    )
                try:
                    async with session.get(
                        f"{COMFY_BASE}/system_stats", timeout=aiohttp.ClientTimeout(total=2)
                    ) as r:
                        if r.status == 200:
                            return
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
                await asyncio.sleep(0.5)
        raise TimeoutError("ComfyUI did not become ready in time")

    async def stop(self) -> None:
        if not self.proc or self.proc.returncode is not None:
            return
        try:
            self.proc.send_signal(signal.SIGINT)
            await asyncio.wait_for(self.proc.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            self.proc.kill()
            await self.proc.wait()
        if self._reader_task:
            self._reader_task.cancel()

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc else None

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.returncode is None
