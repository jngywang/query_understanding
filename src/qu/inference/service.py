"""Production inference: return directly on a cache (Redis -> DynamoDB) hit; on a miss use taxonomy-only context + the distilled small model."""

from __future__ import annotations

import logging
import time

from qu.common.normalize import normalize_query
from qu.config import Settings
from qu.context import ContextRetriever
from qu.embedding import Encoder
from qu.inference.model_runner import build_runner
from qu.inference.pipeline import run_contexts
from qu.prompts import PromptBuilder
from qu.schemas import QUResult
from qu.storage import CacheStore

log = logging.getLogger(__name__)


class QUService:
    def __init__(self, s: Settings, load_model: bool = True):
        self.s = s
        self.cache = CacheStore(s)
        # production: the student skips CVR by default (config student.use_cvr_context=false)
        self.retriever = ContextRetriever(s, Encoder(s.embedding), use_cvr=s.student.use_cvr_context)
        self.builder = PromptBuilder(s)
        self.runner = (build_runner(s.student.backend, s.student.model_path, s.serving.max_new_tokens)
                       if load_model else None)

    def understand(self, query: str) -> QUResult:
        t0 = time.perf_counter()
        qn = normalize_query(query)
        hit = self.cache.get(qn)
        if hit:
            log.debug("cache hit %s (%s) %.1fms", qn, hit.source, (time.perf_counter() - t0) * 1e3)
            return hit
        if self.runner is None:
            raise RuntimeError("cache miss and no model loaded")
        ctx = self.retriever.get(query)
        [res], _ = run_contexts(self.runner, self.builder, [ctx], self.s.student.model_version)
        # TODO(business): write student results back to the cache? (suggest Redis only with short TTL, plus async queueing for teacher recompute into DynamoDB)
        log.debug("model %s %.1fms", qn, (time.perf_counter() - t0) * 1e3)
        return res
