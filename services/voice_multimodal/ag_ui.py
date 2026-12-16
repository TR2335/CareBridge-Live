"""2026 AG-UI (Agent-User Interaction) Protocol SSE Event Stream Bridge.

Standardizes live agent lifecycle events, streamed messages, Temporal workflow snapshots,
live Playwright browser Set-of-Mark frames, latency waterfalls, and Clinician HITL approval
gates for the Next.js TypeScript frontend.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any


class AGUIEventBus:
    """In-memory pub/sub emitter adhering to AG-UI typed event envelopes."""

    def __init__(self) -> None:
        self._queues: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self._history: dict[str, list[dict[str, Any]]] = {}

    async def publish(
        self,
        thread_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        event = {
            "type": event_type,
            "threadId": thread_id,
            "timestamp": datetime.now(UTC).isoformat(),
            **payload,
        }
        self._history.setdefault(thread_id, []).append(event)
        for q in self._queues.get(thread_id, []):
            await q.put(event)
        return event

    async def subscribe(self, thread_id: str, *, replay_history: bool = True) -> AsyncIterator[str]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._queues.setdefault(thread_id, []).append(q)
        try:
            if replay_history:
                for past in self._history.get(thread_id, []):
                    yield f"data: {json.dumps(past)}\n\n"
            while True:
                evt = await q.get()
                yield f"data: {json.dumps(evt)}\n\n"
        finally:
            self._queues[thread_id].remove(q)

    def get_history(self, thread_id: str) -> list[dict[str, Any]]:
        return list(self._history.get(thread_id, []))
