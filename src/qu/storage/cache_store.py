"""Result cache: Redis (hot, L1) -> DynamoDB query_cache (full, L2).

- Writer: generation/teacher_generate.py (8B teacher batch results)
- Reader: inference/service.py (production checks the cache first)
"""

from __future__ import annotations

import logging
import time

import orjson
import redis

from qu.config import Settings
from qu.schemas import QUResult, Task1Output, Task2Output
from qu.storage.clients import dynamodb_resource, redis_client

log = logging.getLogger(__name__)


class CacheStore:
    TABLE = "query_cache"

    def __init__(self, s: Settings, ttl_days: int | None = None):
        self.s = s
        self.table = dynamodb_resource(s).Table(s.storage.table(self.TABLE))
        self.redis = redis_client(s)
        self.ttl_days = ttl_days

    def _rkey(self, query_norm: str) -> str:
        return f"qu:{self.s.serving.cache_model_version}:{query_norm}"

    def get(self, query_norm: str) -> QUResult | None:
        # L1 redis
        try:
            raw = self.redis.get(self._rkey(query_norm))
            if raw:
                r = QUResult.model_validate_json(raw)
                r.source = "redis"
                return r
        except redis.RedisError as e:  # fall back to dynamodb when redis is unavailable
            log.warning("redis get failed, falling back to dynamodb: %s", e)
        # L2 dynamodb
        item = self.table.get_item(Key={"query_norm": query_norm}).get("Item")
        if not item or item.get("model_version") != self.s.serving.cache_model_version:
            return None
        r = QUResult(
            query=item.get("query", query_norm),
            query_norm=query_norm,
            task1=Task1Output.model_validate_json(item["task1"]),
            task2=Task2Output.model_validate_json(item["task2"]),
            model_version=item["model_version"],
            source="dynamodb",
        )
        self._set_redis(r)
        return r

    def put(self, r: QUResult, context_hash: str | None = None) -> None:
        self.table.put_item(Item=self._item(r, context_hash))
        self._set_redis(r)

    def bulk_put(self, results: list[QUResult]) -> None:
        with self.table.batch_writer(overwrite_by_pkeys=["query_norm"]) as bw:
            for r in results:
                bw.put_item(Item=self._item(r, None))

    def _item(self, r: QUResult, context_hash: str | None) -> dict:
        now = int(time.time())
        item = {
            "query_norm": r.query_norm,
            "query": r.query,
            "model_version": r.model_version,
            # Stored as JSON strings: avoids DynamoDB Decimal/nested-map hassles; validated directly by pydantic on read
            "task1": r.task1.model_dump_json(),
            "task2": r.task2.model_dump_json(),
            "created_at": now,
        }
        if context_hash:
            item["context_hash"] = context_hash
        if self.ttl_days:
            item["expire_at"] = now + self.ttl_days * 86400
        return item

    def _set_redis(self, r: QUResult) -> None:
        try:
            self.redis.set(self._rkey(r.query_norm), orjson.dumps(r.model_dump(mode="json")),
                           ex=self.s.storage.redis_ttl_seconds)
        except redis.RedisError as e:
            log.warning("redis set failed: %s", e)
