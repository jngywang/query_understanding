"""Teacher outputs -> student distillation data.

Input: the jsonl written by generation/teacher_generate.py, one row per line:
  {"ctx": QueryContext, "result": QUResult, "result_no_cvr": QUResult | null}

Key point (production alignment): on a production cache miss the student only gets taxonomy context.
So "no-CVR" inputs are built with probability cvr_drop_prob, and their label must be the teacher output under a no-CVR input
(result_no_cvr); if that wasn't generated, fall back to filtering out source=cvr titles not present in the taxonomy.
"""

from __future__ import annotations

import random

from qu.common.io import read_jsonl, write_jsonl
from qu.config import Settings
from qu.data.build_sft import _split, make_examples
from qu.prompts import PromptBuilder
from qu.schemas import QueryContext, QUResult, Task2Output


def _filter_to_taxonomy(t2: Task2Output, ctx: QueryContext) -> Task2Output:
    tax = {t.title.lower() for t in ctx.taxonomy_titles}
    return Task2Output(expanded_titles=[
        t.model_copy(update={"source": "taxonomy"}) for t in t2.expanded_titles if t.title.lower() in tax
    ])


def run(s: Settings, teacher_path: str, out_dir: str, cvr_drop_prob: float = 0.7,
        eval_ratio: float = 0.02, seed: int = 42) -> dict[str, int]:
    rnd = random.Random(seed)
    builder = PromptBuilder(s)
    splits: dict[str, list[dict]] = {"train": [], "eval": []}
    for row in read_jsonl(teacher_path):
        ctx = QueryContext.model_validate(row["ctx"])
        res = QUResult.model_validate(row["result"])
        drop = rnd.random() < cvr_drop_prob or not ctx.cvr_titles
        if drop:
            sctx = ctx.without_cvr()
            if row.get("result_no_cvr"):
                nr = QUResult.model_validate(row["result_no_cvr"])
                t1, t2 = nr.task1, nr.task2
            else:
                t1, t2 = res.task1, _filter_to_taxonomy(res.task2, ctx)
        else:
            sctx, t1, t2 = ctx, res.task1, res.task2
        # TODO(business): quality filtering (drop parse-failure fallback examples, empty expansions, etc.?)
        exs = make_examples(builder, sctx, t1, t2, meta={"cvr_dropped": drop})
        splits[_split(ctx.query_norm, eval_ratio)].extend(e.model_dump(mode="json") for e in exs)

    counts = {}
    for name, rows in splits.items():
        rnd.shuffle(rows)
        counts[name] = write_jsonl(f"{out_dir}/{name}.jsonl", rows)
    return counts
