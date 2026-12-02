"""Inference entry point for every model role (labeler / judge / teacher / student).

`build_runner(cfg)` takes a `models.<role>` config and returns a ModelRunner:
  - backend = inference engine -> implementation in qu/inference/runners/<backend>.py (hf | vllm | openai), whose
    `build(cfg)` loads the model (hf / vllm: weights from disk) or creates the API client (openai)
  - model   = cfg.model if set; for trained roles (teacher / student) otherwise derived from the training yaml
              (cfg.train_config) via training.trainer.read_train_config
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod

from qu.config import ModelCfg
from qu.schemas import ChatMessage


def to_dicts(msgs: list[ChatMessage]) -> list[dict]:
    return [m.model_dump() for m in msgs]


class ModelRunner(ABC):
    @abstractmethod
    def generate(self, batch: list[list[ChatMessage]]) -> list[str]:
        """One chat (system + user messages) per item -> generated text, same order as the input."""


def resolve_model(cfg: ModelCfg) -> str:
    """The model to load / call: cfg.model, else the inference path of the training yaml's output."""
    if cfg.model:
        return cfg.model
    if cfg.train_config:
        from qu.training.trainer import read_train_config  # top-level imports only stdlib + config

        return read_train_config(cfg.train_config).inference_path
    raise ValueError(f"model role with backend {cfg.backend!r} needs `model` or `train_config`")


def build_runner(cfg: ModelCfg) -> ModelRunner:
    name = cfg.backend
    try:
        mod = importlib.import_module(f"qu.inference.runners.{name}")
    except ModuleNotFoundError as e:
        if e.name != f"qu.inference.runners.{name}":
            raise  # the backend exists but one of its own imports failed (e.g. vllm not installed)
        raise ValueError(f"unknown model backend {name!r}: no module qu/inference/runners/{name}.py") from e
    return mod.build(cfg.model_copy(update={"model": resolve_model(cfg)}))
