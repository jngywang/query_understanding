"""Local stand-in for the upstream Spark job: search logs -> top CVR titles per query, left-joined onto a query list,
written as the parquet that `qu generate` reads.

Inputs:
  queries jsonl   one {"query": "..."} per line
  CVR logs jsonl  each line a pre-aggregated row or a raw event:
                  {"query": "java developr", "title": "Java Developer", "impressions": 120, "clicks": 30, "applies": 6}
Output parquet columns: query, query_norm, cvr_titles (list<struct{title, cvr, clicks, applies}>, [] = no CVR).

★ Business logic: CVR definition, smoothing, minimum support, top-k -- all in this file.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from qu.common.io import read_jsonl
from qu.common.normalize import normalize_query

# TODO(business): tune on real data
MIN_CLICKS = 5           # minimum support
PRIOR_CVR = 0.05         # Bayesian smoothing prior
PRIOR_WEIGHT = 20        # prior strength (equivalent number of clicks)
TOP_K_STORE = 20         # export 20; truncated to retrieval.top_cvr_k when the prompt is built


def smoothed_cvr(applies: int, clicks: int) -> float:
    # TODO(business): CVR = applies / clicks? or applies / impressions?
    return (applies + PRIOR_CVR * PRIOR_WEIGHT) / (clicks + PRIOR_WEIGHT)


def aggregate(path: str) -> dict[str, list[dict]]:
    agg: dict[tuple[str, str], dict] = defaultdict(lambda: {"impressions": 0, "clicks": 0, "applies": 0})
    for row in read_jsonl(path):
        key = (normalize_query(row["query"]), row["title"].strip())
        for f in ("impressions", "clicks", "applies"):
            agg[key][f] += int(row.get(f, 0))

    by_query: dict[str, list[dict]] = defaultdict(list)
    for (qn, title), c in agg.items():
        if c["clicks"] < MIN_CLICKS:
            continue
        by_query[qn].append({"title": title, "cvr": round(smoothed_cvr(c["applies"], c["clicks"]), 6),
                             "clicks": c["clicks"], "applies": c["applies"]})
    return {qn: sorted(ts, key=lambda t: t["cvr"], reverse=True)[:TOP_K_STORE] for qn, ts in by_query.items()}


CVR_TITLE = pa.struct([("title", pa.string()), ("cvr", pa.float64()), ("clicks", pa.int64()), ("applies", pa.int64())])
SCHEMA = pa.schema([("query", pa.string()), ("query_norm", pa.string()), ("cvr_titles", pa.list_(CVR_TITLE))])


def run(queries_path: str, cvr_logs_path: str, out_path: str) -> dict[str, int]:
    cvr = aggregate(cvr_logs_path)
    rows = []
    for r in read_jsonl(queries_path):
        qn = normalize_query(r["query"])
        rows.append({"query": r["query"], "query_norm": qn, "cvr_titles": cvr.get(qn, [])})
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out_path)
    return {"queries": len(rows), "with_cvr": sum(bool(r["cvr_titles"]) for r in rows)}
