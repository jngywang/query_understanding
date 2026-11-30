"""Teacher outputs -> student distillation data (prompt / completion jsonl).

Input: the jsonl written by generation/teacher_generate.py, one row per line:
  {"ctx": QueryContext, "result": QUResult, "result_no_cvr": QUResult | null, "raw": str}
The label is the teacher's post-guardrail output re-serialized to TypeScript-style calls, so the student
learns the filtered expansions.

Key point (production alignment): on a production cache miss the student only gets taxonomy context.
So "no-CVR" inputs are built with probability cvr_drop_prob, labeled with the teacher's output under a no-CVR input
(result_no_cvr). If that wasn't generated (`qu generate --no-also-no-cvr`), the example keeps its CVR context.

Queries in the gold eval set (exclude_path, default data/sft/eval.jsonl) are skipped, so the student's gold eval stays unseen.
The eval split written here (teacher labels) is only for monitoring training loss; pick the student with
`qu eval` on the gold eval set.
"""

from __future__ import annotations

import random
from pathlib import Path

from qu.common.io import read_jsonl, write_jsonl
from qu.config import Settings
from qu.data.build_sft import _split, make_example
from qu.output.parser import to_ts
from qu.prompts import PromptBuilder
from qu.schemas import QueryContext, QUResult


def run(s: Settings, teacher_path: str, out_dir: str, cvr_drop_prob: float = 0.7, eval_ratio: float = 0.02,
        exclude_path: str | None = "data/sft/eval.jsonl", seed: int = 42) -> dict[str, int]:
    rnd = random.Random(seed)
    builder = PromptBuilder(s)
    exclude = ({r["meta"]["query_norm"] for r in read_jsonl(exclude_path)}
               if exclude_path and Path(exclude_path).exists() else set())
    splits: dict[str, list[dict]] = {"train": [], "eval": []}
    skipped = 0
    for row in read_jsonl(teacher_path):
        ctx = QueryContext.model_validate(row["ctx"])
        if ctx.query_norm in exclude:
            skipped += 1
            continue
        res = QUResult.model_validate(row["result"])
        drop = not ctx.cvr_titles or (row.get("result_no_cvr") is not None and rnd.random() < cvr_drop_prob)
        if drop and ctx.cvr_titles:
            sctx, out = ctx.without_cvr(), QUResult.model_validate(row["result_no_cvr"]).output
        else:
            sctx, out = ctx, res.output
        if not out.titles and not out.location and not out.salary:
            continue  # TODO(business): more quality filtering (e.g. drop outputs that failed to parse)?
        ex = make_example(builder, sctx, to_ts(out), meta={"cvr_dropped": bool(ctx.cvr_titles) and drop})
        splits[_split(ctx.query_norm, eval_ratio)].append(ex.model_dump(mode="json"))

    counts = {"skipped_gold_eval": skipped}
    for name, rows in splits.items():
        rnd.shuffle(rows)
        counts[name] = write_jsonl(f"{out_dir}/{name}.jsonl", rows)
    return counts
