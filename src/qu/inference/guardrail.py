"""Guardrail: drop title_expansion entries that drifted too far from the query's occupation.

Each query has one taxonomy O*NET title (top-1 of the BM25 + kNN retrieval on the whole query, the "own occupation"
slot of the prompt). Every expansion of that query is embedded with the shared encoder and kept only if its cosine
similarity to that O*NET title is >= guardrail.threshold. The reference is the O*NET title, not the model's title():
the title may be an abbreviation (RN, SDR) that embeds poorly, while retrieval already resolved it via the aliases,
and expansions are full titles. Runs after parsing and before results are cached / returned.
"""

from __future__ import annotations

from qu.config import GuardrailCfg
from qu.embedding import Encoder
from qu.schemas import QUOutput


class Guardrail:
    def __init__(self, cfg: GuardrailCfg, encoder: Encoder):
        self.cfg = cfg
        self.encoder = encoder

    def apply(self, outputs: list[QUOutput], taxonomy_titles: list[str]) -> list[QUOutput]:
        """taxonomy_titles[i] is the O*NET title retrieved for the query of outputs[i]."""
        if not self.cfg.enabled:
            return outputs
        texts = sorted({x for o, ref in zip(outputs, taxonomy_titles) for t in o.titles if t.expansions
                        for x in (ref, *t.expansions)})
        if not texts:
            return outputs
        vec = dict(zip(texts, self.encoder.encode_docs(texts)))   # normalized -> dot product = cosine
        res = []
        for o, ref in zip(outputs, taxonomy_titles):
            o = o.model_copy(deep=True)
            for t in o.titles:
                if t.expansions:
                    t.expansions = [e for e in t.expansions if _dot(vec[ref], vec[e]) >= self.cfg.threshold]
            res.append(o)
        return res


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
