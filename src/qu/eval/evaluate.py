"""Evaluate any model (teacher or student candidate) on an SFT/distillation eval jsonl; outputs metrics + throughput."""

from __future__ import annotations

import re
import time

from pydantic import ValidationError

from qu.common.io import batched, read_jsonl
from qu.eval.metrics import task1_metrics, task2_metrics
from qu.inference.model_runner import build_runner
from qu.inference.parser import ParseError, _extract_json, parse_task1
from qu.schemas import ChatMessage, QueryContext, SFTExample, Task1Output, Task2Output, TaskName

_QUERY_RE = re.compile(r"### Query\n(.*?)\n", re.DOTALL)


def _ctx_from_prompt(ex: SFTExample) -> QueryContext:
    # Eval only needs the query for fallback; task2 candidate constraints are not re-applied during eval
    m = _QUERY_RE.search(ex.messages[1].content)
    q = m.group(1).strip() if m else ""
    return QueryContext(query=q, query_norm=q)


def run(model_path: str, eval_file: str, backend: str = "vllm", batch_size: int = 256) -> dict:
    runner = build_runner(backend, model_path)
    exs = [SFTExample.model_validate(r) for r in read_jsonl(eval_file)]
    out: dict = {}
    t0 = time.perf_counter()
    for task in (TaskName.TASK1, TaskName.TASK2):
        sub = [e for e in exs if e.task == task]
        preds, golds = [], []
        for chunk in batched(sub, batch_size):
            raw = runner.generate([[ChatMessage(**m.model_dump()) for m in e.messages[:-1]] for e in chunk])
            for e, r in zip(chunk, raw):
                ctx = _ctx_from_prompt(e)
                if task == TaskName.TASK1:
                    preds.append(parse_task1(r, ctx))
                    golds.append(Task1Output.model_validate_json(e.messages[-1].content))
                else:
                    # No candidate filtering: look at the raw model output directly
                    try:
                        preds.append(Task2Output.model_validate(_extract_json(r)))
                    except (ParseError, ValidationError):
                        preds.append(Task2Output(expanded_titles=[]))
                    golds.append(Task2Output.model_validate_json(e.messages[-1].content))
        out[task.value] = task1_metrics(preds, golds) if task == TaskName.TASK1 else task2_metrics(preds, golds)
    out["examples_per_sec"] = len(exs) / (time.perf_counter() - t0)
    return out
