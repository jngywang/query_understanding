"""Evaluate a model against the reference answers of the teacher eval split (LLM-labeled, judge-passed). Offline
experiment after training; same script for both steps:
  teacher: qu eval teacher data/teacher/eval.jsonl          (eval split, full context)
  student: qu eval student data/teacher/eval_no_cvr.jsonl   (same eval split, CVR removed = production cache-miss input)
The model comes from config (models.teacher / models.student); --model-path overrides its path for one run.
Reports two sets of metrics:
  raw      parse only            = model quality
  guarded  parse + guardrail     = what is cached / served   (skip with --no-guardrail to avoid loading the encoder)
"""

from __future__ import annotations

import time

from qu.common.io import batched, read_jsonl
from qu.config import get_settings
from qu.eval.metrics import qu_metrics
from qu.inference.model_runner import build_runner, resolve_model
from qu.inference.parser import parse_output
from qu.schemas import SFTExample


def run(role: str, eval_file: str, model_path: str | None = None, batch_size: int = 256,
        guardrail: bool = True) -> dict:
    s = get_settings()
    cfg = getattr(s.models, role)
    cfg = cfg.model_copy(update={"model": model_path or resolve_model(cfg)})
    runner = build_runner(cfg)
    exs = [SFTExample.model_validate(r) for r in read_jsonl(eval_file)]
    preds, refs = [], []
    t0 = time.perf_counter()
    for chunk in batched(exs, batch_size):
        raws = runner.generate([e.prompt for e in chunk])
        preds.extend(parse_output(r) for r in raws)
        refs.extend(parse_output(e.completion[-1].content) for e in chunk)
    elapsed = time.perf_counter() - t0
    out: dict = {"model": cfg.model, "n": len(exs), "examples_per_sec": len(exs) / elapsed if elapsed else 0.0,
                 "raw": qu_metrics(preds, refs)}
    if guardrail:
        from qu.embedding import Encoder
        from qu.inference.guardrail import Guardrail

        tax = [e.meta["taxonomy_title"] for e in exs]   # the O*NET title retrieved when the example was built
        out["guarded"] = qu_metrics(Guardrail(s.guardrail, Encoder(s.embedding)).apply(preds, tax), refs)
    return out
