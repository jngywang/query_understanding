"""Teacher outputs -> student training data (prompt / completion jsonl).

Input: the jsonl written by generation/teacher_generate.py, one row per line:
  {"ctx": QueryContext, "result": QUResult, "result_no_cvr": QUResult | null, "raw": str}
The label is the teacher's post-guardrail output re-serialized to TypeScript-style calls, so the student
learns the filtered expansions.

Key point (production alignment): on a production cache miss the student only gets taxonomy context.
So "no-CVR" inputs are built with probability cvr_drop_prob, labeled with the teacher's output under a no-CVR input
(result_no_cvr). If that wasn't generated (`qu generate --no-also-no-cvr`), the example keeps its CVR context.

Every candidate (the context it ends up paired with + the teacher's answer) goes through LLM-as-judge (models.judge)
before it is written; failures go to rejected.jsonl with the verdict (`judge=False` / `--no-judge` turns this off).

Queries in the teacher eval split (exclude_path, default data/teacher/eval.jsonl) are skipped, so `qu eval student` on
data/teacher/eval_no_cvr.jsonl stays unseen. The eval split written here (teacher labels) is only for the student's
eval loss during training.
"""

from __future__ import annotations

import random
from pathlib import Path

from qu.common.io import batched, read_jsonl, write_jsonl
from qu.config import Settings
from qu.data.build_teacher import _split, make_example
from qu.judge import LLMJudge
from qu.output.parser import to_ts
from qu.prompts import PromptBuilder
from qu.schemas import QueryContext, QUResult


def _candidates(teacher_path: str, exclude: set[str], cvr_drop_prob: float, rnd: random.Random, skipped: list[int]):
    """Yield (student context, teacher output, meta) per teacher row; counts excluded rows in skipped[0]."""
    for row in read_jsonl(teacher_path):
        ctx = QueryContext.model_validate(row["ctx"])
        if ctx.query_norm in exclude:
            skipped[0] += 1
            continue
        res = QUResult.model_validate(row["result"])
        drop = not ctx.cvr_titles or (row.get("result_no_cvr") is not None and rnd.random() < cvr_drop_prob)
        if drop and ctx.cvr_titles:
            sctx, out = ctx.without_cvr(), QUResult.model_validate(row["result_no_cvr"]).output
        else:
            sctx, out = ctx, res.output
        if not out.titles and not out.location and not out.salary:
            continue  # TODO(business): more quality filtering (e.g. drop outputs that failed to parse)?
        yield sctx, out, {"cvr_dropped": bool(ctx.cvr_titles) and drop}


def run(s: Settings, teacher_path: str, out_dir: str, cvr_drop_prob: float = 0.7, eval_ratio: float = 0.02,
        exclude_path: str | None = "data/teacher/eval.jsonl", seed: int = 42, judge: bool | LLMJudge = True,
        batch_size: int = 256) -> dict[str, int]:
    rnd = random.Random(seed)
    builder = PromptBuilder(s)
    if judge is True:
        judge = LLMJudge(s, builder=builder)
    exclude = ({r["meta"]["query_norm"] for r in read_jsonl(exclude_path)}
               if exclude_path and Path(exclude_path).exists() else set())
    splits: dict[str, list[dict]] = {"train": [], "eval": [], "rejected": []}
    skipped = [0]
    for chunk in batched(_candidates(teacher_path, exclude, cvr_drop_prob, rnd, skipped), batch_size):
        answers = [to_ts(out) for _, out, _ in chunk]
        verdicts = judge.judge([c for c, _, _ in chunk], answers) if judge else [None] * len(chunk)
        for (sctx, _, meta), answer, v in zip(chunk, answers, verdicts):
            if v is not None and not v.passed:
                splits["rejected"].append({"query": sctx.query, "query_norm": sctx.query_norm, **meta,
                                           "answer": answer, "verdict": v.model_dump()})
                continue
            ex = make_example(builder, sctx, answer, meta=meta)
            splits[_split(sctx.query_norm, eval_ratio)].append(ex.model_dump(mode="json"))

    counts = {"skipped_teacher_eval": skipped[0]}
    for name, rows in splits.items():
        rnd.shuffle(rows)
        counts[name] = write_jsonl(f"{out_dir}/{name}.jsonl", rows)
    return counts
