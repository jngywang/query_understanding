"""context -> prompts for both tasks -> model -> parse. Shared by teacher batch generation and student online inference.

Note: at inference the two task prompts go in the same generation batch (shared context, concurrent);
"separate batches per task" applies only to SFT training (see training/sampler.py).
"""

from __future__ import annotations

from qu.inference.model_runner import ModelRunner
from qu.inference.parser import parse_task1, parse_task2
from qu.prompts import PromptBuilder
from qu.schemas import QueryContext, QUResult, TaskName


def run_contexts(runner: ModelRunner, builder: PromptBuilder, ctxs: list[QueryContext],
                 model_version: str) -> tuple[list[QUResult], list[tuple[str, str]]]:
    """Returns (structured results, raw outputs [(task1_raw, task2_raw)])."""
    batch = []
    for c in ctxs:
        batch.append(builder.messages(TaskName.TASK1, c))
        batch.append(builder.messages(TaskName.TASK2, c))
    raw = runner.generate(batch)
    results, raws = [], []
    for i, c in enumerate(ctxs):
        r1, r2 = raw[2 * i], raw[2 * i + 1]
        results.append(QUResult(query=c.query, query_norm=c.query_norm, task1=parse_task1(r1, c),
                                task2=parse_task2(r2, c), model_version=model_version, source="model"))
        raws.append((r1, r2))
    return results, raws
