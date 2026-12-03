"""CVR data, csv -> the parquet that `qu data teacher` and `qu generate` read.

Upstream this parquet is the Iceberg/Spark export of queries with their top-CVR titles; locally the CSV is generated
(see scripts/sample_data_prompt.md). CVR is already computed in the input; this step only checks and reshapes.

Input CSV, long format, one row per (query, title):
  query,title,clicks,applies,cvr
Output parquet columns: query, query_norm, cvr_titles (list<struct{title, cvr, clicks, applies}>, sorted by cvr desc).
Queries are grouped by normalized query; a repeated (query, title) is merged (counts summed, click-weighted cvr).
Queries with no applies at all are dropped: a query without conversions is not training data.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from qu.common.normalize import normalize_query

TOP_K_STORE = 20         # keep 20; truncated to retrieval.top_cvr_k when the prompt is built
COLUMNS = ("query", "title", "clicks", "applies", "cvr")

CVR_TITLE = pa.struct([("title", pa.string()), ("cvr", pa.float64()), ("clicks", pa.int64()), ("applies", pa.int64())])
SCHEMA = pa.schema([("query", pa.string()), ("query_norm", pa.string()), ("cvr_titles", pa.list_(CVR_TITLE))])


def _parse(row: dict, line: int) -> dict:
    query, title = (row.get("query") or "").strip(), (row.get("title") or "").strip()
    try:
        clicks, applies, cvr = int(row["clicks"]), int(row["applies"]), float(row["cvr"])
    except (TypeError, ValueError) as e:
        raise ValueError(f"line {line}: bad number in {row}") from e
    if not query or not title:
        raise ValueError(f"line {line}: empty query or title")
    if not clicks >= applies >= 0 or not 0.0 <= cvr <= 1.0:
        raise ValueError(f"line {line}: needs clicks >= applies >= 0 and 0 <= cvr <= 1, got {row}")
    return {"query": query, "title": title, "clicks": clicks, "applies": applies, "cvr": cvr}


def run(csv_path: str, out_path: str) -> dict[str, int]:
    by_query: dict[str, dict] = {}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path}: missing columns {sorted(missing)}")
        for line, raw in enumerate(reader, start=2):
            r = _parse(raw, line)
            qn = normalize_query(r["query"])
            q = by_query.setdefault(qn, {"query": r["query"], "titles": {}})
            t = q["titles"].get(r["title"])
            if t is None:
                q["titles"][r["title"]] = {k: r[k] for k in ("title", "cvr", "clicks", "applies")}
            else:  # same query (after normalization) + title twice: sum counts, click-weighted cvr
                clicks = t["clicks"] + r["clicks"]
                t["cvr"] = (t["cvr"] * t["clicks"] + r["cvr"] * r["clicks"]) / clicks if clicks else max(t["cvr"], r["cvr"])
                t["clicks"], t["applies"] = clicks, t["applies"] + r["applies"]

    rows = []
    for qn, q in by_query.items():
        titles = list(q["titles"].values())
        if sum(t["applies"] for t in titles) == 0:
            continue
        titles.sort(key=lambda t: t["cvr"], reverse=True)
        rows.append({"query": q["query"], "query_norm": qn, "cvr_titles": titles[:TOP_K_STORE]})

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out_path)
    return {"queries": len(by_query), "with_conversion": len(rows)}
