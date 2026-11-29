"""Search logs -> top CVR titles per query -> DynamoDB top_cvr.

Input jsonl (each line may be a pre-aggregated row or a raw event):
  {"query": "java developr", "title": "Java Developer", "impressions": 120, "clicks": 30, "applies": 6}

★ Business logic: CVR definition, smoothing, minimum support, top-k -- all in this file.
"""

from __future__ import annotations

from collections import defaultdict

from qu.common.io import read_jsonl
from qu.common.normalize import normalize_query
from qu.config import Settings
from qu.storage import CvrStore

# TODO(business): tune on real data
MIN_CLICKS = 5           # minimum support
PRIOR_CVR = 0.05         # Bayesian smoothing prior
PRIOR_WEIGHT = 20        # prior strength (equivalent number of clicks)
TOP_K_STORE = 20         # store 20; truncated to retrieval.top_cvr_k on read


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


def run(s: Settings, path: str) -> int:
    data = aggregate(path)
    CvrStore(s).bulk_put(list(data.items()))
    return len(data)
