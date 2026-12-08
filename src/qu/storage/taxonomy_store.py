"""Task 2 path b: internal taxonomy, OpenSearch hybrid search (BM25 + embedding kNN, fused with RRF).

The fusion happens in the index's default search pipeline (`storage.taxonomy_search_pipeline`, created by `qu infra up`),
so the request only carries the `hybrid` query. Each sub-query returns `retrieval.hybrid_candidates` titles; RRF needs
that depth to be meaningful even when only the top `taxonomy_k` are kept.
"""

from __future__ import annotations

from opensearchpy import helpers

from qu.config import Settings
from qu.embedding import Encoder
from qu.schemas import TaxonomyTitle
from qu.storage.clients import opensearch_client


class TaxonomyStore:
    def __init__(self, s: Settings, encoder: Encoder):
        self.s = s
        self.os = opensearch_client(s)
        self.encoder = encoder
        self.index = s.storage.taxonomy_index

    @staticmethod
    def _hybrid_body(query: str, vec: list[float], n: int) -> dict:
        """n = candidates per sub-query and size of the fused list."""
        return {
            "size": n,
            "_source": ["title_id", "title"],
            "query": {"hybrid": {"queries": [
                {"multi_match": {"query": query, "fields": ["title^2", "aliases"]}},
                {"knn": {"embedding": {"vector": vec, "k": n}}},
            ]}},
        }

    @staticmethod
    def _parse(resp: dict, k: int) -> list[TaxonomyTitle]:
        out = []
        for h in resp["hits"]["hits"][:k]:
            src = h["_source"]
            out.append(TaxonomyTitle(title_id=src["title_id"], title=src["title"], score=float(h["_score"] or 0)))
        return out

    def _n(self, k: int) -> int:
        return max(k, self.s.retrieval.hybrid_candidates)

    def search(self, query: str, k: int | None = None) -> list[TaxonomyTitle]:
        k = k or self.s.retrieval.taxonomy_k
        vec = self.encoder.encode_queries([query])[0]
        resp = self.os.search(index=self.index, body=self._hybrid_body(query, vec, self._n(k)))
        return self._parse(resp, k)

    def msearch(self, queries: list[str], k: int | None = None) -> list[list[TaxonomyTitle]]:
        """For batch generation: one encode + one msearch."""
        k = k or self.s.retrieval.taxonomy_k
        vecs = self.encoder.encode_queries(queries)
        body: list[dict] = []
        for q, v in zip(queries, vecs):
            body += [{"index": self.index}, self._hybrid_body(q, v, self._n(k))]
        resp = self.os.msearch(body=body)
        return [self._parse(r, k) if "hits" in r else [] for r in resp["responses"]]

    def bulk_index(self, docs: list[dict]) -> int:
        """docs: {title_id, title, aliases?}; embeddings are computed here."""
        texts = [d["title"] for d in docs]
        vecs = self.encoder.encode_docs(texts)
        actions = [
            {"_index": self.index, "_id": d["title_id"], "_source": {**d, "embedding": v}}
            for d, v in zip(docs, vecs)
        ]
        ok, _ = helpers.bulk(self.os, actions, refresh=True)
        return ok
