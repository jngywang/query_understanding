"""Query normalization -- this is the primary key of the top_cvr and query_cache tables, so the whole system must use only this function.
"""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s\$\+\#\.\-/&]")   # keep search-meaningful symbols like c++ / c# / .net / $ / 9-5


def normalize_query(q: str) -> str:
    q = unicodedata.normalize("NFKC", q).lower().strip()
    q = _PUNCT.sub(" ", q)
    q = _WS.sub(" ", q).strip()
    return q
