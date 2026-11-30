"""Config loading: configs/base.yaml <- configs/{QU_ENV}.yaml <- env vars QU__A__B=..."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"


class StorageCfg(BaseModel):
    table_prefix: str
    dynamodb_endpoint: str | None = None
    aws_region: str = "us-east-1"
    redis_url: str
    redis_ttl_seconds: int = 86400
    opensearch_url: str
    opensearch_aws_auth: bool = False  # true = managed Amazon OpenSearch Service, requests are SigV4-signed
    taxonomy_index: str

    def table(self, name: str) -> str:
        return f"{self.table_prefix}{name}"


class EmbeddingCfg(BaseModel):
    model_name: str
    dim: int
    query_instruction: str = ""
    device: str = "cpu"
    batch_size: int = 64


class RetrievalCfg(BaseModel):
    top_cvr_k: int = 5
    taxonomy_k: int = 8
    min_cvr: float = 0.0


class PromptCfg(BaseModel):
    dir: str
    template: str
    system_template: str


class GuardrailCfg(BaseModel):
    enabled: bool = True
    threshold: float = 0.75


class ModelCfg(BaseModel):
    model_path: str
    model_version: str
    base_model: str | None = None
    backend: str = "hf"
    use_cvr_context: bool = True


class ServingCfg(BaseModel):
    cache_model_version: str
    max_new_tokens: int = 256
    temperature: float = 0.0


class Settings(BaseModel):
    env: str
    storage: StorageCfg
    embedding: EmbeddingCfg
    retrieval: RetrievalCfg
    prompts: PromptCfg
    guardrail: GuardrailCfg = GuardrailCfg()
    teacher: ModelCfg
    student: ModelCfg
    serving: ServingCfg


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _env_overrides(prefix: str = "QU__") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in os.environ.items():
        if not key.startswith(prefix):
            continue
        path = key[len(prefix):].lower().split("__")
        cur = out
        for p in path[:-1]:
            cur = cur.setdefault(p, {})
        cur[path[-1]] = yaml.safe_load(val)
    return out


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    env = os.getenv("QU_ENV", "local")
    data = load_yaml(CONFIG_DIR / "base.yaml")
    env_file = CONFIG_DIR / f"{env}.yaml"
    if env_file.exists():
        data = _deep_merge(data, load_yaml(env_file))
    data = _deep_merge(data, _env_overrides())
    return Settings(**data)
