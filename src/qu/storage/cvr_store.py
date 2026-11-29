"""Task 2 path a: historical top CVR titles for the same query, DynamoDB exact match on query_norm."""

from __future__ import annotations

import json
import time
from decimal import Decimal

from qu.config import Settings
from qu.schemas import CvrTitle
from qu.storage.clients import dynamodb_resource


def _to_ddb(x):
    return json.loads(json.dumps(x), parse_float=Decimal)


class CvrStore:
    TABLE = "top_cvr"

    def __init__(self, s: Settings):
        self.s = s
        self.table = dynamodb_resource(s).Table(s.storage.table(self.TABLE))

    def get(self, query_norm: str, k: int | None = None) -> list[CvrTitle]:
        k = k or self.s.retrieval.top_cvr_k
        item = self.table.get_item(Key={"query_norm": query_norm}).get("Item")
        if not item:
            return []
        titles = [
            CvrTitle(title=t["title"], cvr=float(t["cvr"]), clicks=int(t.get("clicks", 0)),
                     applies=int(t.get("applies", 0)))
            for t in item.get("titles", [])
        ]
        titles = [t for t in titles if t.cvr >= self.s.retrieval.min_cvr]
        return sorted(titles, key=lambda t: t.cvr, reverse=True)[:k]

    def batch_get(self, query_norms: list[str]) -> dict[str, list[CvrTitle]]:
        """For batch training-data generation; DynamoDB BatchGet allows at most 100 keys per call."""
        res = dynamodb_resource(self.s)
        out: dict[str, list[CvrTitle]] = {}
        name = self.table.name
        for i in range(0, len(query_norms), 100):
            keys = [{"query_norm": q} for q in dict.fromkeys(query_norms[i:i + 100])]
            req = {name: {"Keys": keys}}
            while req:
                resp = res.batch_get_item(RequestItems=req)
                for item in resp["Responses"].get(name, []):
                    ts = [CvrTitle(title=t["title"], cvr=float(t["cvr"])) for t in item.get("titles", [])]
                    ts = [t for t in ts if t.cvr >= self.s.retrieval.min_cvr]
                    out[item["query_norm"]] = sorted(ts, key=lambda t: t.cvr, reverse=True)[
                        : self.s.retrieval.top_cvr_k]
                req = resp.get("UnprocessedKeys") or None
        return out

    def put(self, query_norm: str, titles: list[dict]) -> None:
        self.table.put_item(Item=_to_ddb({"query_norm": query_norm, "titles": titles, "updated_at": int(time.time())}))

    def bulk_put(self, rows: list[tuple[str, list[dict]]]) -> None:
        with self.table.batch_writer(overwrite_by_pkeys=["query_norm"]) as bw:
            for qn, titles in rows:
                bw.put_item(Item=_to_ddb({"query_norm": qn, "titles": titles, "updated_at": int(time.time())}))
