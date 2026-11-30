"""Evaluate a model against gold. Same script for both steps:
  teacher: qu eval <teacher> data/sft/eval.jsonl          (gold eval split, full context)
  student: qu eval <student> data/sft/eval_no_cvr.jsonl   (same gold, CVR removed = production cache-miss input)
Reports two sets of metrics:
  raw      parse only            = model quality
  guarded  parse + guardrail     = what is cached / served   (skip with --no-guardrail to avoid loading the encoder)
"""

from __future__ import annotations

import time

from qu.common.io import batched, read_jsonl
from qu.eval.metrics import qu_metrics
from qu.inference.model_runner import build_runner
from qu.output.parser import parse_output
from qu.schemas import SFTExample


def run(model_path: str, eval_file: str, backend: str = "vllm", batch_size: int = 256,
        guardrail: bool = True) -> dict:
    runner = build_runner(backend, model_path)
    exs = [SFTExample.model_validate(r) for r in read_jsonl(eval_file)]
    preds, golds = [], []
    t0 = time.perf_counter()
    for chunk in batched(exs, batch_size):
        raws = runner.generate([e.prompt for e in chunk])
        preds.extend(parse_output(r) for r in raws)
        golds.extend(parse_output(e.completion[-1].content) for e in chunk)
    elapsed = time.perf_counter() - t0
    out: dict = {"n": len(exs), "examples_per_sec": len(exs) / elapsed if elapsed else 0.0,
                 "raw": qu_metrics(preds, golds)}
    if guardrail:
        from qu.config import get_settings
        from qu.embedding import Encoder
        from qu.output.guardrail import Guardrail

        s = get_settings()
        out["guarded"] = qu_metrics(Guardrail(s.guardrail, Encoder(s.embedding)).apply(preds), golds)
    return out
