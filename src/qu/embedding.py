"""Embedding encoder (shared by taxonomy indexing & query retrieval; must be the same model)."""

from __future__ import annotations

from functools import cached_property

from qu.config import EmbeddingCfg


class Encoder:
    def __init__(self, cfg: EmbeddingCfg):
        self.cfg = cfg

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer  # lazy: commands that don't need embeddings don't load torch

        return SentenceTransformer(self.cfg.model_name, device=self.cfg.device)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(texts, batch_size=self.cfg.batch_size, normalize_embeddings=True,
                                 show_progress_bar=len(texts) > 1000)
        return vecs.tolist()

    def encode_queries(self, queries: list[str]) -> list[list[float]]:
        return self._encode([self.cfg.query_instruction + q for q in queries])

    def encode_docs(self, docs: list[str]) -> list[list[float]]:
        return self._encode([self.cfg.doc_instruction + d for d in docs])
