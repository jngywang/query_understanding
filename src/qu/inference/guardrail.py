"""Guardrail: drop title_expansion entries that drifted too far from their title.

For each title, embed the title and each of its expansions with the shared encoder and keep only expansions whose
cosine similarity to the title is >= guardrail.threshold. Runs after parsing and before results are cached / returned.
"""

from __future__ import annotations

from qu.config import GuardrailCfg
from qu.embedding import Encoder
from qu.schemas import QUOutput


class Guardrail:
    def __init__(self, cfg: GuardrailCfg, encoder: Encoder):
        self.cfg = cfg
        self.encoder = encoder

    def apply(self, outputs: list[QUOutput]) -> list[QUOutput]:
        if not self.cfg.enabled:
            return outputs
        texts = sorted({x for o in outputs for t in o.titles if t.expansions for x in (t.title, *t.expansions)})
        if not texts:
            return outputs
        vec = dict(zip(texts, self.encoder.encode_docs(texts)))   # normalized -> dot product = cosine
        res = []
        for o in outputs:
            o = o.model_copy(deep=True)
            for t in o.titles:
                tv = vec.get(t.title)
                t.expansions = [e for e in t.expansions
                                if tv is not None and _dot(tv, vec[e]) >= self.cfg.threshold]
            res.append(o)
        return res


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
