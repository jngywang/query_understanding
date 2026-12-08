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
    backend: str                       # module name under qu/storage/backends/ (connection details live there)
    table_prefix: str
    dynamodb_endpoint: str | None = None
    aws_region: str = "us-east-1"      # boto3 requires a region even for dynamodb-local
    redis_url: str
    redis_ttl_seconds: int = 86400
    opensearch_url: str
    taxonomy_index: str
    taxonomy_search_pipeline: str      # RRF search pipeline, the taxonomy index's default

    def table(self, name: str) -> str:
        return f"{self.table_prefix}{name}"


class EmbeddingCfg(BaseModel):
    model_name: str
    dim: int
    query_instruction: str = ""        # prefix for queries
    doc_instruction: str = ""          # prefix for taxonomy titles and guardrail texts
    device: str = "cpu"
    batch_size: int = 64


class RetrievalCfg(BaseModel):
    top_cvr_k: int = 3
    taxonomy_k: int = 1
    hybrid_candidates: int = 20       # titles each of BM25 / kNN contributes to RRF; the top taxonomy_k are kept
    rrf_rank_constant: int = 60       # RRF score = sum of 1 / (rank_constant + rank)


class FrequencyCfg(BaseModel):
    head_min_freq: int = 200      # searched at least this often = high-frequency (head), else low-frequency (tail)

    def is_head(self, freq: int) -> bool:
        return freq >= self.head_min_freq


class PromptCfg(BaseModel):
    dir: str
    template: str
    system_template: str
    judge_template: str = "judge.j2"
    judge_system_template: str = "judge_system.j2"


class GuardrailCfg(BaseModel):
    enabled: bool = True
    threshold: float = 0.75


class ModelCfg(BaseModel):
    """One model role (labeler / judge / teacher / student). `backend` is the inference engine, i.e. the module that
    loads or calls the model: qu/inference/runners/<backend>.py."""
    backend: str
    model: str | None = None           # API model name, or a local path / HF id; None = derived from train_config
    train_config: str | None = None    # teacher / student: training yaml (the one place for base model + output_dir)
    version: str | None = None         # recorded in results and cache items (teacher / student)
    base_url: str | None = None        # API backends: None = provider default endpoint
    api_key_env: str = "OPENAI_API_KEY"  # API backends: env var holding the key
    max_workers: int = 16              # API backends: concurrent requests per batch
    reasoning_effort: str | None = None  # API backends, reasoning models: sent as-is; None = not sent
    max_new_tokens: int = 256          # reasoning models: includes reasoning tokens
    temperature: float | None = 0.0    # None = not sent (reasoning models only accept the default)


class ModelsCfg(BaseModel):
    labeler: ModelCfg                  # writes teacher training labels
    judge: ModelCfg                    # LLM-as-judge over teacher + student data
    teacher: ModelCfg
    student: ModelCfg


class ServingCfg(BaseModel):
    cache_model_version: str


class Settings(BaseModel):
    env: str
    storage: StorageCfg
    embedding: EmbeddingCfg
    retrieval: RetrievalCfg
    frequency: FrequencyCfg = FrequencyCfg()
    prompts: PromptCfg
    guardrail: GuardrailCfg = GuardrailCfg()
    models: ModelsCfg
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
    if not env_file.exists():
        raise FileNotFoundError(f"QU_ENV={env!r} but {env_file} does not exist")
    data = _deep_merge(data, load_yaml(env_file))
    data = _deep_merge(data, _env_overrides())
    return Settings(**data)
