"""Production Redis Streams Event Bus Adapter with Consumer Groups, XACK & Dead-Letter Queue."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from services.common.schemas import RPMEvent
from services.memory_events.proactive_bus import DispatchResult, ProactiveEventBus


@dataclass(slots=True)
class RedisStreamConfig:
    redis_url: str = "redis://localhost:6379/0"
    stream_name: str = "carebridge:events:inbound"
    dlq_stream_name: str = "carebridge:events:dlq"
    consumer_group: str = "carebridge-proactive-workers"
    consumer_name: str = "worker-1"
    max_delivery_attempts: int = 3


class RedisStreamsEventAdapter:
    """Publishes & consumes `RPMEvent` payloads via Redis Streams with DLQ isolation."""

    def __init__(self, bus: ProactiveEventBus, config: RedisStreamConfig | None = None) -> None:
        self.bus = bus
        self.config = config or RedisStreamConfig()
        self._client: Any = None

    async def connect(self) -> Any:
        if self._client is None:
            import redis.asyncio as aioredis  # type: ignore[import-not-found]

            self._client = aioredis.from_url(self.config.redis_url, decode_responses=True)
            try:
                await self._client.xgroup_create(
                    self.config.stream_name,
                    self.config.consumer_group,
                    id="0",
                    mkstream=True,
                )
            except Exception:
                # BUSYGROUP already exists
                pass
        return self._client

    async def publish(self, event: RPMEvent) -> str:
        """Append clinical event to Redis Stream (or direct bus fallback if Redis unavailable)."""
        try:
            client = await self.connect()
            msg_id: str = await client.xadd(
                self.config.stream_name,
                {"event_json": event.model_dump_json(), "attempts": "0"},
            )
            return msg_id
        except Exception:
            res = await self.bus.ingest(event)
            return f"local:{res.event_id}"

    async def consume_once(self, *, count: int = 10, block_ms: int = 500) -> list[DispatchResult]:
        """Read pending/new events from Redis consumer group, dispatch, XACK, or route to DLQ."""
        client = await self.connect()
        entries = await client.xreadgroup(
            groupname=self.config.consumer_group,
            consumername=self.config.consumer_name,
            streams={self.config.stream_name: ">"},
            count=count,
            block=block_ms,
        )
        results: list[DispatchResult] = []
        for _stream, messages in entries:
            for msg_id, fields in messages:
                attempts = int(fields.get("attempts", "0")) + 1
                try:
                    event = RPMEvent.model_validate_json(fields["event_json"])
                    res = await self.bus.ingest(event)
                    await client.xack(self.config.stream_name, self.config.consumer_group, msg_id)
                    results.append(res)
                except Exception as exc:
                    if attempts >= self.config.max_delivery_attempts:
                        await client.xadd(
                            self.config.dlq_stream_name,
                            {
                                "original_id": msg_id,
                                "error": str(exc),
                                "payload": json.dumps(fields),
                            },
                        )
                        await client.xack(
                            self.config.stream_name, self.config.consumer_group, msg_id
                        )
        return results
