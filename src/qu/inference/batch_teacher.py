"""Offline batch inference: run the SFT'd 8B teacher over a large set of queries (the online path is service.py):
  1) fetch CVR + taxonomy context for each query
  2) generate with vLLM (one prompt per query), parse, apply the guardrail
  3) write high-frequency queries to DynamoDB query_cache -- the production cache; having CVR or not does not matter
  4) write all queries to jsonl (with context) for build_student to produce student training data

Input: parquet (file or directory of part files) with columns
  query        raw query (e.g. deduplicated queries from the last N days of search logs, sorted by frequency)
  freq         how often the query was searched; decides high- vs low-frequency (`frequency` in the config)
  onet_code    O*NET-SOC code of the query's own occupation; used to balance the student data
  cvr_titles   list<struct{title, applies}>, the query's top-CVR occupations joined in upstream (empty = none)
Locally `qu data engagement-csv-to-parquet` writes it; upstream it is the Spark export. Rows are streamed and processed batch_size at a time.
"""

from __future__ import annotations

import logging

import orjson
from tqdm import tqdm

from qu.common.io import batched, iter_parquet
from qu.config import Settings
from qu.context import ContextRetriever
from qu.embedding import Encoder
from qu.inference.guardrail import Guardrail
from qu.inference.model_runner import build_runner
from qu.inference.pipeline import run_contexts
from qu.prompt import PromptBuilder
from qu.storage import CacheStore

log = logging.getLogger(__name__)


def run(s: Settings, input_path: str, out_path: str, batch_size: int = 256, write_cache: bool = True,
        cache_ttl_days: int | None = None) -> int:
    encoder = Encoder(s.embedding)
    retriever = ContextRetriever(s, encoder)
    guardrail = Guardrail(s.guardrail, encoder)
    builder = PromptBuilder(s)
    runner = build_runner(s.models.teacher)
    cache = CacheStore(s, ttl_days=cache_ttl_days)
    version = s.models.teacher.version

    # TODO(business): resumable runs (skip queries already in the cache whose context_hash is unchanged)
    n = 0
    with open(out_path, "ab") as f:
        for chunk in tqdm(batched(iter_parquet(input_path), batch_size)):
            ctxs = retriever.get_batch([r["query"] for r in chunk], [r.get("cvr_titles") for r in chunk])
            results, raws = run_contexts(runner, builder, ctxs, version, guardrail)

            if write_cache:
                cache.bulk_put([r for row, r in zip(chunk, results) if s.frequency.is_head(row["freq"])])
            # result is post-guardrail; raw is the unfiltered model text
            f.writelines(orjson.dumps({
                    "freq": row["freq"],
                    "onet_code": row["onet_code"],
                    "ctx": c.model_dump(mode="json"),
                    "result": r.model_dump(mode="json"),
                    "raw": raw,
                    "context_hash": ContextRetriever.context_hash(c),
                }) + b"\n" for row, c, r, raw in zip(chunk, ctxs, results, raws))
            n += len(chunk)
    return n
