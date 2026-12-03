"""Fetch context once per incoming query (top CVR + nearest taxonomy titles), shared by both task prompts.

CVR is never looked up here: it travels with the input row and is passed in.
  - teacher data building / teacher batch generation: each input parquet row (query joined with the top-CVR
    aggregate upstream) carries them
  - production cache miss (student): no CVR, OpenSearch only
"""

from __future__ import annotations

import hashlib

from qu.common.normalize import normalize_query
from qu.config import RetrievalCfg, Settings
from qu.embedding import Encoder
from qu.schemas import CvrTitle, QueryContext
from qu.storage import TaxonomyStore


def select_cvr(raw: list[dict] | None, cfg: RetrievalCfg) -> list[CvrTitle]:
    """Input-row cvr_titles -> what goes into the prompt: drop below min_cvr, highest CVR first, keep top_cvr_k."""
    titles = [CvrTitle.model_validate(t) for t in raw or []]
    titles = [t for t in titles if t.cvr >= cfg.min_cvr]
    return sorted(titles, key=lambda t: t.cvr, reverse=True)[: cfg.top_cvr_k]


class ContextRetriever:
    def __init__(self, s: Settings, encoder: Encoder | None = None):
        self.s = s
        self.taxonomy = TaxonomyStore(s, encoder or Encoder(s.embedding))

    def get(self, query: str, cvr_titles: list[dict] | None = None) -> QueryContext:
        qn = normalize_query(query)
        cvr = select_cvr(cvr_titles, self.s.retrieval)
        tax = self.taxonomy.search(qn)
        return QueryContext(query=query, query_norm=qn, cvr_titles=cvr, taxonomy_titles=self._dedup(cvr, tax))

    def get_batch(self, queries: list[str], cvr_titles: list[list[dict] | None] | None = None) -> list[QueryContext]:
        """cvr_titles, if given, is aligned with queries: one raw list per query (None / [] = no CVR)."""
        qns = [normalize_query(q) for q in queries]
        cvrs = [select_cvr(c, self.s.retrieval) for c in (cvr_titles or [None] * len(queries))]
        taxes = self.taxonomy.msearch(qns)
        return [
            QueryContext(query=q, query_norm=qn, cvr_titles=cvr, taxonomy_titles=self._dedup(cvr, tax))
            for q, qn, cvr, tax in zip(queries, qns, cvrs, taxes)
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
