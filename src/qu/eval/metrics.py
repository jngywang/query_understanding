"""Evaluation metrics against reference answers (the teacher eval split). ★ Business logic: which model ships (1.5B vs 0.6B) is decided by these numbers + latency."""

from __future__ import annotations

from qu.schemas import QUOutput


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def _titles(o: QUOutput) -> set[str]:
    return {_norm(t.title) for t in o.titles}


def _expansions(o: QUOutput) -> set[str]:
    return {_norm(e) for t in o.titles for e in t.expansions}


def _locations(o: QUOutput) -> set[str]:
    return {_norm(x) for x in o.location}


def _others(o: QUOutput) -> set[str]:
    return {_norm(x) for x in o.other}


def _salaries(o: QUOutput) -> set[tuple]:
    return {tuple(sorted((k, _norm(v) if isinstance(v, str) else v)
                         for k, v in s.model_dump(exclude_none=True).items())) for s in o.salary}


def _prf(preds: list[set], refs: list[set]) -> dict:
    tp = sum(len(p & g) for p, g in zip(preds, refs))
    fp = sum(len(p - g) for p, g in zip(preds, refs))
    fn = sum(len(g - p) for p, g in zip(preds, refs))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"p": p, "r": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def qu_metrics(preds: list[QUOutput], refs: list[QUOutput]) -> dict:
    n = max(len(refs), 1)
    out = {}
    for name, f in (("title", _titles), ("title_expansion", _expansions), ("location", _locations),
                    ("salary", _salaries), ("other", _others)):
        out[name] = _prf([f(p) for p in preds], [f(g) for g in refs])
    # other() deletes words, so its precision matters most: fp = informative words the model would delete
    # whole query right: same titles (with their expansions as sets), salary, location and other
    def key(o: QUOutput):
        return ({(_norm(t.title), frozenset(map(_norm, t.expansions))) for t in o.titles}, _salaries(o), _locations(o),
                _others(o))
    out["exact_match"] = sum(key(p) == key(g) for p, g in zip(preds, refs)) / n
    out["empty_pred_rate"] = sum(p == QUOutput() and g != QUOutput() for p, g in zip(preds, refs)) / n
    return out
