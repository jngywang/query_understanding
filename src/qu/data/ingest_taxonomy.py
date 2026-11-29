"""Internal taxonomy -> OpenSearch (embedding kNN).

Input jsonl:
  {"title_id": "T001", "title": "Software Engineer", "aliases": ["SWE", "Software Developer"],
   "parent_id": "T000", "level": 2, "category": "Engineering"}
"""

from __future__ import annotations

from qu.common.io import batched, read_jsonl
from qu.config import Settings
from qu.embedding import Encoder
from qu.storage import TaxonomyStore


def run(s: Settings, path: str, batch_size: int = 1000) -> int:
    store = TaxonomyStore(s, Encoder(s.embedding))
    n = 0
    for docs in batched(read_jsonl(path), batch_size):
        # TODO(business): index only leaf nodes / certain levels? concatenate aliases into the embedding text?
        for d in docs:
            if isinstance(d.get("aliases"), list):
                d["aliases"] = " | ".join(d["aliases"])
        n += store.bulk_index(docs)
    return n
