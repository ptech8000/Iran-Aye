"""Async Server-Sent Events (SSE) pub/sub broadcaster for live scan stage updates."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from collections.abc import AsyncGenerator
from typing import Any


class ScanEventBroker:
    def __init__(self) -> None:
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = defaultdict(list)

    async def publish(self, scan_id: str, payload: dict[str, Any]) -> None:
        for queue in list(self._subscribers.get(scan_id, [])):
            await queue.put(payload)

    async def subscribe(self, scan_id: str) -> AsyncGenerator[str, None]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers[scan_id].append(queue)
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=20.0)
                    yield f"data: {json.dumps(event)}\n\n"
                    if event.get("status") in {"ready", "failed"}:
                        break
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
        finally:
            if queue in self._subscribers.get(scan_id, []):
                self._subscribers[scan_id].remove(queue)


event_broker = ScanEventBroker()
