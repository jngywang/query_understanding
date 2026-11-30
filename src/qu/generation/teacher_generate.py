"""Run the SFT'd 8B teacher over a large set of queries:
  1) fetch CVR + taxonomy context for each query
  2) generate with vLLM (one prompt per query), parse, apply the guardrail
  3) write results to DynamoDB query_cache (+ optional Redis warm-up) -- the production cache
  4) also write jsonl (with context) for build_distill to produce student training data
  5) optional: run the teacher again with CVR-free context (result_no_cvr) so the student's CVR-free inputs have aligned labels

Input queries file: one {"query": "..."} per line (e.g. deduplicated queries from the last N days of search logs, sorted by frequency)
"""

from __future__ import annotations

import logging

import orjson
from tqdm import tqdm

from qu.common.io import batched, read_jsonl
from qu.config import Settings
from qu.context import ContextRetriever
from qu.embedding import Encoder
from qu.inference.model_runner import build_runner
from qu.inference.pipeline import run_contexts
from qu.output.guardrail import Guardrail
from qu.prompts import PromptBuilder
from qu.storage import CacheStore

log = logging.getLogger(__name__)


def run(s: Settings, queries_path: str, out_path: str, batch_size: int = 512, also_no_cvr: bool = True,
        write_cache: bool = True, backend: str = "vllm", cache_ttl_days: int | None = None) -> int:
    encoder = Encoder(s.embedding)
    retriever = ContextRetriever(s, encoder, use_cvr=True)
    guardrail = Guardrail(s.guardrail, encoder)
    builder = PromptBuilder(s)
    runner = build_runner(backend, s.teacher.model_path, s.serving.max_new_tokens)
    cache = CacheStore(s, ttl_days=cache_ttl_days)
    version = s.teacher.model_version

    # TODO(business): resumable runs (skip queries already in the cache whose context_hash is unchanged)
    n = 0
    with open(out_path, "ab") as f:
        for chunk in tqdm(batched((r["query"] for r in read_jsonl(queries_path)), batch_size)):
            ctxs = retriever.get_batch(chunk)
            results, raws = run_contexts(runner, builder, ctxs, version, guardrail)

            no_cvr = [None] * len(ctxs)
            if also_no_cvr:
                idx = [i for i, c in enumerate(ctxs) if c.cvr_titles]
                if idx:
                    nr, _ = run_contexts(runner, builder, [ctxs[i].without_cvr() for i in idx], version, guardrail)
                    for i, r in zip(idx, nr):
                        no_cvr[i] = r

            if write_cache:
                cache.bulk_put(results)
            # result / result_no_cvr are post-guardrail; raw is the unfiltered model text
            for c, r, raw, rn in zip(ctxs, results, raws, no_cvr):
                f.write(orjson.dumps({
                    "ctx": c.model_dump(mode="json"),
                    "result": r.model_dump(mode="json"),
                    "result_no_cvr": rn.model_dump(mode="json") if rn else None,
                    "raw": raw,
                    "context_hash": ContextRetriever.context_hash(c),
                }) + b"\n")
            n += len(chunk)
    return n
