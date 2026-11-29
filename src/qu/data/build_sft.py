"""Human/seed labels -> teacher SFT data (chat jsonl, with a task field for per-task batch sampling).

Input (gold labels; source is up to you: human labeling / strong-LLM pre-labeling + human review):
  task1: {"query": "senoir java developr nyc 150k",
          "corrected_query": "senior java developer nyc 150k",
          "segments": [{"text": "senior java developer", "label": "title"},
                       {"text": "nyc", "label": "location"},
                       {"text": "150k", "label": "salary"}]}
  task2: {"query": "senoir java developr", "expanded_titles": [{"title": "Java Engineer", "source": "taxonomy"}]}

Flow: fetch context once per query (CVR + taxonomy) -> render one example per task.
Both examples of the same query always land in the same split, preventing eval leakage.
"""

from __future__ import annotations

import hashlib
import random

import orjson

from qu.common.io import batched, read_jsonl, write_jsonl
from qu.common.normalize import normalize_query
from qu.config import Settings
from qu.context import ContextRetriever
from qu.prompts import PromptBuilder
from qu.schemas import QueryContext, SFTExample, Task1Output, Task2Output, TaskName


def _split(qn: str, eval_ratio: float) -> str:
    h = int(hashlib.md5(qn.encode()).hexdigest(), 16) % 10_000
    return "eval" if h < eval_ratio * 10_000 else "train"


def _answer(obj) -> str:
    return orjson.dumps(obj.model_dump(mode="json")).decode()


def make_examples(builder: PromptBuilder, ctx: QueryContext, t1: Task1Output | None, t2: Task2Output | None,
                  meta: dict | None = None) -> list[SFTExample]:
    out = []
    if t1 is not None:
        out.append(SFTExample(id=f"{ctx.query_norm}#task1", task=TaskName.TASK1,
                              messages=builder.messages(TaskName.TASK1, ctx, _answer(t1)), meta=meta or {}))
    if t2 is not None:
        out.append(SFTExample(id=f"{ctx.query_norm}#task2", task=TaskName.TASK2,
                              messages=builder.messages(TaskName.TASK2, ctx, _answer(t2)), meta=meta or {}))
    return out


def run(s: Settings, task1_path: str | None, task2_path: str | None, out_dir: str,
        eval_ratio: float = 0.05, seed: int = 42) -> dict[str, int]:
    gold: dict[str, dict] = {}
    for task, path, cls in (("task1", task1_path, Task1Output), ("task2", task2_path, Task2Output)):
        if not path:
            continue
        for row in read_jsonl(path):
            qn = normalize_query(row["query"])
            g = gold.setdefault(qn, {"query": row["query"]})
            g[task] = cls.model_validate({k: v for k, v in row.items() if k != "query"})

    retriever = ContextRetriever(s, use_cvr=True)
    builder = PromptBuilder(s)
    splits: dict[str, list[dict]] = {"train": [], "eval": []}
    for chunk in batched(list(gold.items()), 256):
        ctxs = retriever.get_batch([g["query"] for _, g in chunk])
        for (qn, g), ctx in zip(chunk, ctxs):
            exs = make_examples(builder, ctx, g.get("task1"), g.get("task2"),
                                meta={"has_cvr": bool(ctx.cvr_titles)})
            splits[_split(qn, eval_ratio)].extend(e.model_dump(mode="json") for e in exs)

    rnd = random.Random(seed)
    counts = {}
    for name, rows in splits.items():
        rnd.shuffle(rows)
        counts[name] = write_jsonl(f"{out_dir}/{name}.jsonl", rows)
    return counts
