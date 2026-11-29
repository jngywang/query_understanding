"""Production API。  uvicorn qu.api.app:app --port 8080"""

from __future__ import annotations

import os

from fastapi import FastAPI, Query

from qu.config import get_settings
from qu.inference.service import QUService
from qu.inference.solr import to_solr_params

app = FastAPI(title="query-understanding")
_svc: QUService | None = None


@app.on_event("startup")
def _startup() -> None:
    global _svc
    # With QU_LOAD_MODEL=0 only the cache is used (handy for debugging the cache path locally)
    _svc = QUService(get_settings(), load_model=os.getenv("QU_LOAD_MODEL", "1") == "1")


@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True}


@app.get("/understand")
def understand(q: str = Query(..., min_length=1), solr: bool = False) -> dict:
    r = _svc.understand(q)
    out = r.model_dump(mode="json")
    if solr:
        out["solr"] = to_solr_params(r)
    return out
