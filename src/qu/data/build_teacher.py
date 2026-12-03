"""Queries with CVR -> LLM-labeled, judge-filtered teacher training data (prompt / completion jsonl).

Input: the same parquet as `qu generate` (query, cvr_titles; upstream it is the Iceberg/Spark export of aggregated
queries with their top-CVR titles). `limit` rows are drawn at random (reservoir sampling, fixed seed, streamed).
TODO(business): replace random sampling with the real selection rule.

Flow, `batch_size` queries at a time:
  CVR from the row + taxonomy (OpenSearch msearch) -> QU prompt -> labeler LLM (models.labeler) writes the
  TypeScript-style calls -> parse -> LLM-as-judge (models.judge) -> keep only what passes.
Outputs (out_dir):
  train.jsonl          teacher train split
  eval.jsonl           eval split with full context: teacher eval loss during training + `qu eval teacher`
  eval_no_cvr.jsonl    same eval split, CVR removed = production cache-miss input; only for `qu eval student`
  rejected.jsonl       labels the judge failed (or empty / unparseable), with the verdict, for spot checks
Split by query_norm hash, so the same query never lands in both train and eval.
"""

from __future__ import annotations

import hashlib
import logging
import random
from collections.abc import Iterable

from tqdm import tqdm

from qu.common.io import batched, iter_parquet, write_jsonl
from qu.common.normalize import normalize_query
from qu.config import Settings
from qu.context import ContextRetriever
from qu.inference.model_runner import ModelRunner, build_runner
from qu.inference.pipeline import run_contexts
from qu.judge import LLMJudge
from qu.output.parser import to_ts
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


def sample_rows(rows: Iterable[dict], k: int, seed: int = 42) -> list[dict]:
    """Uniform random sample of k rows from a stream (reservoir sampling): one pass, only k rows in memory.
    Rows with a query_norm already sampled are skipped."""
    rnd = random.Random(seed)
    out: list[dict] = []
    seen: set[str] = set()
    n = 0
    for r in rows:
        qn = normalize_query(r["query"])
        if qn in seen:
            continue
        n += 1
        if len(out) < k:
            out.append(r)
            seen.add(qn)
        else:
            j = rnd.randrange(n)
            if j < k:
                seen.discard(normalize_query(out[j]["query"]))
                out[j] = r
                seen.add(qn)
    return out


def run(s: Settings, input_path: str, out_dir: str, limit: int = 1000, eval_ratio: float = 0.05, seed: int = 42,
        batch_size: int = 256, retriever: ContextRetriever | None = None, labeler: ModelRunner | None = None,
        judge: LLMJudge | None = None) -> dict[str, int]:
    retriever = retriever or ContextRetriever(s)
    builder = PromptBuilder(s)
    labeler = labeler or build_runner(s.models.labeler)
    judge = judge or LLMJudge(s, builder=builder)
    version = s.models.labeler.version or s.models.labeler.model

    rows = sample_rows(iter_parquet(input_path), limit, seed)
    splits: dict[str, list[dict]] = {"train": [], "eval": [], "eval_no_cvr": [], "rejected": []}
    for chunk in tqdm(list(batched(rows, batch_size))):
        ctxs = retriever.get_batch([r["query"] for r in chunk], [r.get("cvr_titles") for r in chunk])
        results, raws = run_contexts(labeler, builder, ctxs, version)
        answers = [to_ts(r.output) for r in results]

        todo = [i for i, r in enumerate(results) if r.output != QUOutput()]
        verdicts = dict(zip(todo, judge.judge([ctxs[i] for i in todo], [answers[i] for i in todo]))) if todo else {}
        for i, (ctx, raw, answer) in enumerate(zip(ctxs, raws, answers)):
            v = verdicts.get(i)
            if v is None or not v.passed:
                splits["rejected"].append({
                    "query": ctx.query, "query_norm": ctx.query_norm,
                    "cvr_titles": [t.model_dump() for t in ctx.cvr_titles], "raw": raw, "answer": answer,
                    "verdict": v.model_dump() if v else {"passed": False, "reason": "empty or unparseable label"},
                })
                continue
            split = _split(ctx.query_norm, eval_ratio)
            meta = {"has_cvr": bool(ctx.cvr_titles), "labeler": version}
            splits[split].append(make_example(builder, ctx, answer, meta=meta).model_dump(mode="json"))
            if split == "eval":
                ex = make_example(builder, ctx.without_cvr(), answer, meta={**meta, "has_cvr": False})
                splits["eval_no_cvr"].append(ex.model_dump(mode="json"))

    rnd = random.Random(seed)
    counts = {"sampled": len(rows)}
    for name, out_rows in splits.items():
        rnd.shuffle(out_rows)
        counts[name] = write_jsonl(f"{out_dir}/{name}.jsonl", out_rows)
    return counts
