"""Taxonomy jsonl -> OpenSearch (BM25 + embedding kNN). Flat: one doc per title, `_id` = title_id (re-ingest overwrites).

Input jsonl (`qu data onet-taxonomy` writes it from O*NET):
  {"title_id": "29-1141.00", "title": "Registered Nurses", "aliases": ["Staff Nurse", "RN"]}
Only `title` is embedded; aliases are stored as one " | "-joined text field, searched by BM25 together with `title`.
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
        # TODO(business): concatenate aliases into the embedding text?
        for d in docs:
            if isinstance(d.get("aliases"), list):
                d["aliases"] = " | ".join(d["aliases"])
        n += store.bulk_index(docs)
    return n
