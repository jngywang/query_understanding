"""Fetch context once per incoming query (top CVR + nearest taxonomy titles), shared by both task prompts.

Three usage scenarios, switched by parameter:
  - teacher SFT data building / teacher batch generation: use_cvr=True
  - production cache miss (student): use_cvr=False, OpenSearch only
"""

from __future__ import annotations

import hashlib

from qu.common.normalize import normalize_query
from qu.config import Settings
from qu.embedding import Encoder
from qu.schemas import QueryContext
from qu.storage import CvrStore, TaxonomyStore


class ContextRetriever:
    def __init__(self, s: Settings, encoder: Encoder | None = None, use_cvr: bool = True):
        self.s = s
        self.use_cvr = use_cvr
        self.cvr = CvrStore(s) if use_cvr else None
        self.taxonomy = TaxonomyStore(s, encoder or Encoder(s.embedding))

    def get(self, query: str) -> QueryContext:
        qn = normalize_query(query)
        cvr = self.cvr.get(qn) if self.cvr else []
        tax = self.taxonomy.search(qn)
        return QueryContext(query=query, query_norm=qn, cvr_titles=cvr, taxonomy_titles=self._dedup(cvr, tax))

    def get_batch(self, queries: list[str]) -> list[QueryContext]:
        qns = [normalize_query(q) for q in queries]
        cvr_map = self.cvr.batch_get(qns) if self.cvr else {}
        taxes = self.taxonomy.msearch(qns)
        return [
            QueryContext(query=q, query_norm=qn, cvr_titles=cvr_map.get(qn, []),
                         taxonomy_titles=self._dedup(cvr_map.get(qn, []), tax))
            for q, qn, tax in zip(queries, qns, taxes)
        ]

    @staticmethod
    def _dedup(cvr, tax):
        # ★ Business logic: drop taxonomy candidates already in the CVR list to avoid duplicates in the prompt
        seen = {t.title.lower() for t in cvr}
        return [t for t in tax if t.title.lower() not in seen]

    @staticmethod
    def context_hash(ctx: QueryContext) -> str:
        """Context fingerprint recorded in the cache at generation time; used to decide whether to recompute after CVR/taxonomy updates."""
        key = "|".join([t.title for t in ctx.cvr_titles] + ["#"] + [t.title_id for t in ctx.taxonomy_titles])
        return hashlib.sha1(key.encode()).hexdigest()[:16]
