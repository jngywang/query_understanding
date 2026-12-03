"""OpenAI chat-completions runner (labeler / judge). Works with api.openai.com or any OpenAI-compatible endpoint
(`base_url`, e.g. Gemini's). API key from the env var named by `api_key_env`. A batch is sent as concurrent single
requests (max_workers)."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor

from qu.config import ModelCfg
from qu.inference.model_runner import ModelRunner, to_dicts
from qu.schemas import ChatMessage

log = logging.getLogger(__name__)


class OpenAIRunner(ModelRunner):
    def __init__(self, model: str, max_new_tokens: int = 256, temperature: float | None = 0.0, max_workers: int = 16,
                 base_url: str | None = None, api_key: str | None = None, reasoning_effort: str | None = None,
                 client=None):
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key=api_key)  # retries 429 / 5xx with backoff by default
        self.client = client
        self.model = model
        self.max_workers = max_workers
        # max_completion_tokens (not the deprecated max_tokens): reasoning models reject max_tokens
        self.params: dict = {"max_completion_tokens": max_new_tokens}
        if temperature is not None:
            self.params["temperature"] = temperature
        if reasoning_effort is not None:
            self.params["reasoning_effort"] = reasoning_effort

    def _one(self, msgs: list[ChatMessage]) -> str:
        try:
            resp = self.client.chat.completions.create(model=self.model, messages=to_dicts(msgs), **self.params)
            return resp.choices[0].message.content or ""
        except Exception as e:  # noqa: BLE001 -- one failed request (after the client's own retries) must not kill the batch
            log.warning("openai request failed (%s): %s", self.model, e)
            return ""

    def generate(self, batch: list[list[ChatMessage]]) -> list[str]:
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(self._one, batch))  # map keeps input order


def build(cfg: ModelCfg) -> OpenAIRunner:
    api_key = os.environ.get(cfg.api_key_env)
    if not api_key:
        raise ValueError(f"model {cfg.model!r}: set env {cfg.api_key_env}")
    return OpenAIRunner(cfg.model, max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature,
                        max_workers=cfg.max_workers, base_url=cfg.base_url, api_key=api_key,
                        reasoning_effort=cfg.reasoning_effort)
