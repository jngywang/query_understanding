"""Evaluation metrics. ★ Business logic: which model ships (1.5B vs 0.6B) is decided by these numbers + latency."""

from __future__ import annotations

from qu.schemas import Task1Output, Task2Output


def _spans(t: Task1Output) -> set[tuple[str, str]]:
    return {(s.text.lower().strip(), s.label.value) for s in t.segments}


def task1_metrics(preds: list[Task1Output], golds: list[Task1Output]) -> dict:
    tp = fp = fn = 0
    spell_em = seg_em = 0
    for p, g in zip(preds, golds):
        spell_em += p.corrected_query.lower().strip() == g.corrected_query.lower().strip()
        ps, gs = _spans(p), _spans(g)
        seg_em += ps == gs
        tp += len(ps & gs)
        fp += len(ps - gs)
        fn += len(gs - ps)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    n = max(len(golds), 1)
    return {"spell_em": spell_em / n, "segment_em": seg_em / n, "span_label_p": prec, "span_label_r": rec,
            "span_label_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def task2_metrics(preds: list[Task2Output], golds: list[Task2Output], k: int = 5) -> dict:
    p_sum = r_sum = 0.0
    for p, g in zip(preds, golds):
        pk = [t.title.lower() for t in p.expanded_titles[:k]]
        gs = {t.title.lower() for t in g.expanded_titles}
        hit = len(set(pk) & gs)
        p_sum += hit / len(pk) if pk else 0.0
        r_sum += hit / len(gs) if gs else 1.0
    n = max(len(golds), 1)
    return {f"p@{k}": p_sum / n, f"r@{k}": r_sum / n}
