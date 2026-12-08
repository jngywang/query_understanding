"""Engagement data, csv -> the parquet that `qu data teacher` and `qu generate` read.

Upstream this parquet is the Iceberg/Spark export of queries with their top-CVR occupations; locally the CSV is generated
(see scripts/sample_data_prompt.md).

Input CSV, one row per query:
  query,freq,onet_code,onet,cvr1,applies1,cvr2,applies2,cvr3,applies3
  freq             how often the query was searched
  onet_code, onet  the query's own O*NET occupation (code, title)
  cvrN, appliesN   the O*NET occupations people applied to most after the query, and how many times; empty = none
Output parquet columns: query, query_norm, freq, onet_code, cvr_titles (list<struct{title, applies}>, most applies first).
Rows with the same normalized query are merged (freq and applies summed).
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from qu.common.normalize import normalize_query
from qu.data.onet_taxonomy import soc_major_group

N_CVR = 3
COLUMNS = ("query", "freq", "onet_code", "onet", *(f"{c}{i}" for i in range(1, N_CVR + 1) for c in ("cvr", "applies")))

CVR_TITLE = pa.struct([("title", pa.string()), ("applies", pa.int64())])
SCHEMA = pa.schema([("query", pa.string()), ("query_norm", pa.string()), ("freq", pa.int64()),
                    ("onet_code", pa.string()), ("cvr_titles", pa.list_(CVR_TITLE))])


def _parse(row: dict, line: int) -> dict:
    row = {k: (row[k] or "").strip() for k in COLUMNS}
    try:
        soc_major_group(row["onet_code"])  # raises on an unknown SOC major group
        freq = int(row["freq"])
        applies = {row[f"cvr{i}"]: int(row[f"applies{i}"]) for i in range(1, N_CVR + 1) if row[f"cvr{i}"]}
    except ValueError as e:
        raise ValueError(f"line {line}: {e}") from e
    if not row["query"] or any(n < 1 for n in applies.values()):
        raise ValueError(f"line {line}: needs a query, and applies >= 1 for every cvr occupation, got {row}")
    return {"query": row["query"], "freq": freq, "onet_code": row["onet_code"], "applies": applies}


def run(csv_path: str, out_path: str) -> dict[str, int]:
    by_query: dict[str, dict] = {}
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path}: missing columns {sorted(missing)}")
        for line, raw in enumerate(reader, start=2):
            r = _parse(raw, line)
            q = by_query.setdefault(normalize_query(r["query"]), {**r, "freq": 0, "applies": Counter()})
            q["freq"] += r["freq"]
            q["applies"].update(r["applies"])

    rows = [{"query": q["query"], "query_norm": qn, "freq": q["freq"], "onet_code": q["onet_code"],
             "cvr_titles": [{"title": t, "applies": n} for t, n in q["applies"].most_common(N_CVR)]}
            for qn, q in by_query.items()]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out_path)
    return {"queries": len(rows), "with_cvr": sum(bool(r["cvr_titles"]) for r in rows)}
