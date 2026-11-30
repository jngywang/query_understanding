"""Gold labels -> teacher SFT data (prompt / completion jsonl).

Input, one gold example per line (source is up to you: human labeling / strong-LLM pre-labeling + human review):
  {"prompt": [{"role": "user", "content": "nurse job $50/h; Atlanta, GA"}],
   "completion": [{"role": "assistant", "content": "title(\\"nurse\\");\\ntitle_expansion([...]);\\n..."}]}
The user content is the raw query. The location may come after a ";" or be written inside the query
(e.g. "data scientist seattle"); include both kinds in the gold set so the model doesn't rely on the ";".

Flow: fetch context once per query (CVR + taxonomy) -> render system + user prompt (context + query) -> keep the gold completion.
Outputs:
  train.jsonl          teacher SFT train split
  eval.jsonl           gold eval split with full context (teacher eval)
  eval_no_cvr.jsonl    same gold eval split, CVR removed = production cache-miss input (student eval)
Split by query_norm hash, so the same query never lands in both train and eval.
"""

from __future__ import annotations

import hashlib
import logging
import random

from qu.common.io import batched, read_jsonl, write_jsonl
from qu.common.normalize import normalize_query
from qu.config import Settings
from qu.context import ContextRetriever
from qu.output.parser import parse_output
from qu.prompts import PromptBuilder
from qu.schemas import ChatMessage, QueryContext, QUOutput, SFTExample

log = logging.getLogger(__name__)


def _split(qn: str, eval_ratio: float) -> str:
    h = int(hashlib.md5(qn.encode()).hexdigest(), 16) % 10_000
    return "eval" if h < eval_ratio * 10_000 else "train"


def make_example(builder: PromptBuilder, ctx: QueryContext, completion: str, meta: dict | None = None) -> SFTExample:
    return SFTExample(id=ctx.query_norm, prompt=builder.prompt(ctx),
                      completion=[ChatMessage(role="assistant", content=completion)],
                      meta={"query_norm": ctx.query_norm, **(meta or {})})


def _read_gold(path: str) -> list[tuple[str, str]]:
    gold, seen = [], set()
    for row in read_jsonl(path):
        query = next(m["content"] for m in row["prompt"] if m["role"] == "user").strip()
        completion = row["completion"][-1]["content"].strip()
        if completion and parse_output(completion) == QUOutput():
            log.warning("gold completion does not parse, skipped: %r", query)
            continue
        qn = normalize_query(query)
        if qn in seen:
            continue
        seen.add(qn)
        gold.append((query, completion))
    return gold


def run(s: Settings, gold_path: str, out_dir: str, eval_ratio: float = 0.05, seed: int = 42) -> dict[str, int]:
    gold = _read_gold(gold_path)
    retriever = ContextRetriever(s, use_cvr=True)
    builder = PromptBuilder(s)
    splits: dict[str, list[dict]] = {"train": [], "eval": [], "eval_no_cvr": []}
    for chunk in batched(gold, 256):
        ctxs = retriever.get_batch([q for q, _ in chunk])
        for (_, completion), ctx in zip(chunk, ctxs):
            split = _split(ctx.query_norm, eval_ratio)
            ex = make_example(builder, ctx, completion, meta={"has_cvr": bool(ctx.cvr_titles)})
            splits[split].append(ex.model_dump(mode="json"))
            if split == "eval":
                ex = make_example(builder, ctx.without_cvr(), completion, meta={"has_cvr": False})
                splits["eval_no_cvr"].append(ex.model_dump(mode="json"))

    rnd = random.Random(seed)
    counts = {}
    for name, rows in splits.items():
        rnd.shuffle(rows)
        counts[name] = write_jsonl(f"{out_dir}/{name}.jsonl", rows)
    return counts
