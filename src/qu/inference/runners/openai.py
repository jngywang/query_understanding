"""OpenAI chat-completions runner (labeler / judge). Works with api.openai.com or any OpenAI-compatible endpoint
(`base_url`). API key from env OPENAI_API_KEY. A batch is sent as concurrent single requests (max_workers)."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from qu.config import ModelCfg
from qu.inference.model_runner import ModelRunner, to_dicts
from qu.schemas import ChatMessage

log = logging.getLogger(__name__)


class OpenAIRunner(ModelRunner):
    def __init__(self, model: str, max_new_tokens: int = 256, temperature: float = 0.0, max_workers: int = 16,
                 base_url: str | None = None, client=None):
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url)  # retries 429 / 5xx with backoff by default
        self.client = client
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.max_workers = max_workers

    def _one(self, msgs: list[ChatMessage]) -> str:
        try:
            resp = self.client.chat.completions.create(model=self.model, messages=to_dicts(msgs),
                                                       max_tokens=self.max_new_tokens, temperature=self.temperature)
            return resp.choices[0].message.content or ""
        except Exception as e:  # noqa: BLE001 -- one failed request (after the client's own retries) must not kill the batch
            log.warning("openai request failed (%s): %s", self.model, e)
            return ""

    def generate(self, batch: list[list[ChatMessage]]) -> list[str]:
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(self._one, batch))  # map keeps input order


def build(cfg: ModelCfg) -> OpenAIRunner:
    return OpenAIRunner(cfg.model, max_new_tokens=cfg.max_new_tokens, temperature=cfg.temperature,
                        max_workers=cfg.max_workers, base_url=cfg.base_url)
