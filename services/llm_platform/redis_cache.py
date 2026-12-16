"""Redis-Backed Protocol-Versioned Semantic Cache with Local Vector Fallback."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from services.llm_platform.router import ProtocolVersionedSemanticCache
from services.memory_events.bitemporal_kg import embed_clinical_text


class RedisProtocolSemanticCache(ProtocolVersionedSemanticCache):
    """Stores protocol-versioned cache entries in Redis hashes, falling back cleanly if offline."""

    def __init__(
        self,
        redis_url: str = "redis://localhost:6379/0",
        *,
        similarity_threshold: float = 0.94,
        protocol_version: str = "v2026.1",
        ttl_seconds: int = 3600,
    ) -> None:
        super().__init__(
            similarity_threshold=similarity_threshold, protocol_version=protocol_version
        )
        self.redis_url = redis_url
        self.ttl_seconds = ttl_seconds
        self._redis: Any = None

    def _get_redis(self) -> Any | None:
        if self._redis is None:
            try:
                import redis  # type: ignore[import-not-found]

                client = redis.from_url(self.redis_url, decode_responses=True, socket_timeout=0.5)
                client.ping()
                self._redis = client
            except Exception:
                return None
        return self._redis

    def _bucket_key(self, task_type: str) -> str:
        return f"carebridge:semcache:{self.protocol_version}:{task_type}"

    def lookup(self, task_type: str, query_text: str) -> str | None:
        r = self._get_redis()
        if r is not None:
            try:
                raw_items = r.lrange(self._bucket_key(task_type), 0, 250)
                if raw_items:
                    q_vec = embed_clinical_text(query_text)
                    parsed = [json.loads(x) for x in raw_items]
                    mat = np.asarray([p["vec"] for p in parsed], dtype=np.float32)
                    sims = mat @ q_vec
                    idx = int(np.argmax(sims))
                    if float(sims[idx]) >= self.similarity_threshold:
                        return str(parsed[idx]["val"])
                return None
            except Exception:
                pass
        return super().lookup(task_type, query_text)

    def put(self, task_type: str, query_text: str, response_text: str) -> None:
        super().put(task_type, query_text, response_text)
        r = self._get_redis()
        if r is not None:
            try:
                vec = embed_clinical_text(query_text).tolist()
                key = self._bucket_key(task_type)
                r.lpush(key, json.dumps({"vec": vec, "val": response_text}))
                r.ltrim(key, 0, 250)
                r.expire(key, self.ttl_seconds)
            except Exception:
                pass
