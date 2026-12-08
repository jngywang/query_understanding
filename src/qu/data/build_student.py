"""Teacher outputs -> student training data (prompt / completion jsonl).

Input: the jsonl written by inference/batch_teacher.py, one row per line:
  {"freq": int, "onet_code": str, "ctx": QueryContext, "result": QUResult, "raw": str}
The label is the teacher's post-guardrail output re-serialized to TypeScript-style calls, so the student
learns the filtered expansions.

Key point: the teacher wrote its answer seeing the CVR (= applies), which makes the label good; the student's input never
has CVR, exactly like a production cache miss. So only queries with CVR are used, except that low-frequency queries
without CVR fill the gap when there are too few low-frequency ones with CVR.

At most `limit` queries are used, balanced over SOC major groups and high / low frequency like the teacher's
(build_teacher.sample_balanced).

Every answer goes through LLM-as-judge (models.judge), which sees the CVR context the teacher saw, before it is written;
failures go to rejected.jsonl with the verdict (`judge=False` / `--no-judge` turns this off).

Queries in the teacher eval split (exclude_path, default data/teacher/eval.jsonl) are skipped, so `qu eval student` on
data/teacher/eval_no_cvr.jsonl stays unseen. The eval split written here (teacher labels) is only for the student's
eval loss during training.
"""

from __future__ import annotations

import random
from pathlib import Path

from qu.common.io import batched, read_jsonl, write_jsonl
from qu.config import Settings
from qu.data.build_teacher import _split, cvr_status, make_example, sample_balanced, soc, train_counts
from qu.data.judge import LLMJudge
from qu.inference.parser import to_ts
from qu.prompt import PromptBuilder
from qu.schemas import QueryContext, QUResult


def _candidates(s: Settings, teacher_path: str, exclude: set[str], keep: set[str], skipped: list[int]):
    """Yield (context the teacher saw, teacher output, meta) per teacher row; counts excluded rows in skipped[0]."""
    for row in read_jsonl(teacher_path):
        ctx = QueryContext.model_validate(row["ctx"])
        if ctx.query_norm in exclude:
            skipped[0] += 1
            continue
        if ctx.query_norm not in keep:
            continue
        out = QUResult.model_validate(row["result"]).output
        if not out.titles and not out.location and not out.salary:
            continue  # TODO(business): more quality filtering (e.g. drop outputs that failed to parse)?
        yield ctx, out, {"cvr": cvr_status(ctx, True), "head": s.frequency.is_head(row["freq"]), "soc": soc(row)}


def run(s: Settings, teacher_path: str, out_dir: str, eval_ratio: float = 0.02,
        exclude_path: str | None = "data/teacher/eval.jsonl", seed: int = 42, judge: bool | LLMJudge = True,
        batch_size: int = 256, limit: int = 50_000) -> dict:
    rnd = random.Random(seed)
    builder = PromptBuilder(s)
    if judge is True:
        judge = LLMJudge(s, builder=builder)
    exclude = ({r["meta"]["query_norm"] for r in read_jsonl(exclude_path)}
               if exclude_path and Path(exclude_path).exists() else set())
    pool = ({"query": r["ctx"]["query_norm"], "freq": r["freq"], "onet_code": r["onet_code"],
             "cvr_titles": r["ctx"]["cvr_titles"]}
            for r in read_jsonl(teacher_path) if r["ctx"]["query_norm"] not in exclude)
    keep = {r["query"] for r in sample_balanced(pool, limit, s.frequency, seed, cvr_only=True)}
    splits: dict[str, list[dict]] = {"train": [], "eval": [], "rejected": []}
    skipped = [0]
    for chunk in batched(_candidates(s, teacher_path, exclude, keep, skipped), batch_size):
        answers = [to_ts(out) for _, out, _ in chunk]
        verdicts = judge.judge([c for c, _, _ in chunk], answers) if judge else [None] * len(chunk)
        for (ctx, _, meta), answer, v in zip(chunk, answers, verdicts):
            if v is not None and not v.passed:
                splits["rejected"].append({"query": ctx.query, "query_norm": ctx.query_norm, **meta,
                                           "answer": answer, "verdict": v.model_dump()})
                continue
            ex = make_example(builder, ctx.without_cvr(), answer, meta=meta)
            splits[_split(ctx.query_norm, eval_ratio)].append(ex.model_dump(mode="json"))

    counts = {"skipped_teacher_eval": skipped[0], **train_counts(splits["train"])}
    for name, rows in splits.items():
        rnd.shuffle(rows)
        counts[name] = write_jsonl(f"{out_dir}/{name}.jsonl", rows)
    return counts
