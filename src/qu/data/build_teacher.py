"""Queries with CVR -> LLM-labeled, judge-filtered teacher training data (prompt / completion jsonl).

Input: the same parquet as `qu generate` (query, freq, onet_code, cvr_titles; upstream it is the Iceberg/Spark export of
aggregated queries with their top-CVR titles). Up to `limit` rows are drawn at random, the same number
per SOC major group and, within each group, half high-frequency and half low-frequency queries (see sample_balanced).

CVR (= applies) in the training input:
  high-frequency queries   left out on purpose for `cvr_drop_prob` of them. The label is still the one written with CVR,
                           so the model learns to get there from its own knowledge.
  low-frequency queries    as is: given if the query has any, otherwise empty.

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
from collections import Counter, defaultdict
from collections.abc import Iterable

from tqdm import tqdm

from qu.common.io import batched, iter_parquet, write_jsonl
from qu.common.normalize import normalize_query
from qu.config import FrequencyCfg, Settings
from qu.context import ContextRetriever
from qu.data.judge import LLMJudge
from qu.data.onet_taxonomy import SOC_MAJOR_GROUPS
from qu.inference.model_runner import ModelRunner, build_runner
from qu.inference.parser import to_ts
from qu.inference.pipeline import run_contexts
from qu.prompt import PromptBuilder
from qu.schemas import ChatMessage, QueryContext, QUOutput, SFTExample

log = logging.getLogger(__name__)


def _split(qn: str, eval_ratio: float) -> str:
    h = int(hashlib.md5(qn.encode()).hexdigest(), 16) % 10_000
    return "eval" if h < eval_ratio * 10_000 else "train"


def make_example(builder: PromptBuilder, ctx: QueryContext, completion: str, meta: dict | None = None) -> SFTExample:
    return SFTExample(id=ctx.query_norm, prompt=builder.prompt(ctx),
                      completion=[ChatMessage(role="assistant", content=completion)],
                      meta={"query_norm": ctx.query_norm, "taxonomy_title": ctx.taxonomy_titles[0].title,
                            **(meta or {})})


def soc(row: dict) -> str:
    """SOC major group = first two digits of the O*NET-SOC code."""
    return row["onet_code"][:2]


def sample_balanced(rows: Iterable[dict], limit: int, freq: FrequencyCfg, seed: int = 42,
                    cvr_only: bool = False) -> list[dict]:
    """Random sample of at most `limit` rows, balanced over SOC major groups and, within each group, half high- and half
    low-frequency. Every group has the same quota; a group with too few queries gets fewer and is not topped up by others.

    cvr_only: use only queries with CVR. If a group has too few low-frequency ones to match its high-frequency ones, the
    gap is filled with low-frequency queries without CVR.

    One pass over the stream with one fixed-size reservoir per cell, so memory does not grow with the input.
    Rows with a query already sampled are skipped."""
    quota = max(1, limit // (2 * len(SOC_MAJOR_GROUPS)))
    rnd = random.Random(seed)
    cells: dict[tuple[str, bool, bool], list[dict]] = defaultdict(list)
    n: Counter = Counter()
    seen: set[str] = set()
    for r in rows:
        qn = normalize_query(r["query"])
        if qn in seen:
            continue
        key = (soc(r), freq.is_head(r["freq"]), not cvr_only or bool(r["cvr_titles"]))
        cell = cells[key]
        n[key] += 1
        if len(cell) < quota:
            cell.append(r)
            seen.add(qn)
        elif (j := rnd.randrange(n[key])) < quota:
            seen.discard(normalize_query(cell[j]["query"]))
            cell[j] = r
            seen.add(qn)

    out: list[dict] = []
    for group in SOC_MAJOR_GROUPS:
        head, tail, filler = cells[group, True, True], cells[group, False, True], cells[group, False, False]
        if len(tail) < len(head):
            tail = tail + rnd.sample(filler, min(len(filler), len(head) - len(tail)))
        k = min(len(head), len(tail))
        out += rnd.sample(head, k) + rnd.sample(tail, k)
    if not out:
        raise ValueError("no SOC group has both high- and low-frequency queries (threshold: frequency.head_min_freq)")
    return out


def cvr_status(ctx: QueryContext, dropped: bool) -> str:
    """CVR in the training input: given / dropped on purpose / none (the query has no CVR)."""
    return "none" if not ctx.cvr_titles else "dropped" if dropped else "given"


def train_counts(train: list[dict]) -> dict:
    """Make-up of the train split, to check the balance (the judge may reject more of one side)."""
    return {"train_head": sum(r["meta"]["head"] for r in train),
            "train_cvr": dict(Counter(r["meta"]["cvr"] for r in train)),
            "train_soc": dict(sorted(Counter(r["meta"]["soc"] for r in train).items()))}


def run(s: Settings, input_path: str, out_dir: str, limit: int = 1000, eval_ratio: float = 0.05, seed: int = 42,
        cvr_drop_prob: float = 0.3, batch_size: int = 256, retriever: ContextRetriever | None = None,
        labeler: ModelRunner | None = None, judge: LLMJudge | None = None) -> dict:
    retriever = retriever or ContextRetriever(s)
    builder = PromptBuilder(s)
    labeler = labeler or build_runner(s.models.labeler)
    judge = judge or LLMJudge(s, builder=builder)
    version = s.models.labeler.version or s.models.labeler.model

    rows = sample_balanced(iter_parquet(input_path), limit, s.frequency, seed)
    rnd = random.Random(seed)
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
            head = s.frequency.is_head(chunk[i]["freq"])
            drop = split == "train" and head and rnd.random() < cvr_drop_prob
            meta = {"cvr": cvr_status(ctx, drop), "head": head, "soc": soc(chunk[i]), "labeler": version}
            ex = make_example(builder, ctx.without_cvr() if drop else ctx, answer, meta=meta)
            splits[split].append(ex.model_dump(mode="json"))
            if split == "eval":
                ex = make_example(builder, ctx.without_cvr(), answer, meta={**meta, "cvr": cvr_status(ctx, True)})
                splits["eval_no_cvr"].append(ex.model_dump(mode="json"))

    counts = {"sampled": len(rows), **train_counts(splits["train"])}
    for name, out_rows in splits.items():
        rnd.shuffle(out_rows)
        counts[name] = write_jsonl(f"{out_dir}/{name}.jsonl", out_rows)
    return counts
