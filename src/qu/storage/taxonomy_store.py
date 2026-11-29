"""Task 2 path b: internal taxonomy, OpenSearch embedding kNN."""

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
    def _knn_body(vec: list[float], k: int) -> dict:
        return {
            "size": k,
            "_source": ["title_id", "title", "category"],
            "query": {"knn": {"embedding": {"vector": vec, "k": k}}},
        }

    @staticmethod
    def _parse(resp: dict) -> list[TaxonomyTitle]:
        out = []
        for h in resp["hits"]["hits"]:
            src = h["_source"]
            out.append(TaxonomyTitle(title_id=src["title_id"], title=src["title"],
                                     category=src.get("category"), score=float(h["_score"] or 0)))
        return out

    def search(self, query: str, k: int | None = None) -> list[TaxonomyTitle]:
        k = k or self.s.retrieval.taxonomy_k
        vec = self.encoder.encode_queries([query])[0]
        resp = self.os.search(index=self.index, body=self._knn_body(vec, k))
        return self._parse(resp)

    def msearch(self, queries: list[str], k: int | None = None) -> list[list[TaxonomyTitle]]:
        """For batch generation: one encode + one msearch."""
        k = k or self.s.retrieval.taxonomy_k
        vecs = self.encoder.encode_queries(queries)
        body: list[dict] = []
        for v in vecs:
            body += [{"index": self.index}, self._knn_body(v, k)]
        resp = self.os.msearch(body=body)
        return [self._parse(r) if "hits" in r else [] for r in resp["responses"]]

    def bulk_index(self, docs: list[dict]) -> int:
        """docs: {title_id, title, aliases?, parent_id?, level?, category?}; embeddings are computed here."""
        texts = [d["title"] for d in docs]
        vecs = self.encoder.encode_docs(texts)
        actions = [
            {"_index": self.index, "_id": d["title_id"], "_source": {**d, "embedding": v}}
            for d, v in zip(docs, vecs)
        ]
        ok, _ = helpers.bulk(self.os, actions, refresh=True)
        return ok
