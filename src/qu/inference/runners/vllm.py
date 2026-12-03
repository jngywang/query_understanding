"""vLLM runner: batch training-data generation / high-throughput serving (CUDA GPU)."""

from __future__ import annotations

from qu.config import ModelCfg
from qu.inference.model_runner import ModelRunner, to_dicts
from qu.schemas import ChatMessage


class VLLMRunner(ModelRunner):
    def __init__(self, model_path: str, max_new_tokens: int = 256, temperature: float = 0.0,
                 gpu_memory_utilization: float = 0.85, max_model_len: int = 2048):
        from vllm import LLM, SamplingParams

        self.llm = LLM(model=model_path, dtype="bfloat16", gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len, enable_prefix_caching=True)
        self.params = SamplingParams(temperature=temperature, max_tokens=max_new_tokens)
        # TODO: enable vLLM guided decoding (JSON schema) to further reduce parse failures

    def generate(self, batch: list[list[ChatMessage]]) -> list[str]:
        outs = self.llm.chat([to_dicts(m) for m in batch], self.params, use_tqdm=False)
        return [o.outputs[0].text for o in outs]


def build(cfg: ModelCfg) -> VLLMRunner:
    return VLLMRunner(cfg.model, max_new_tokens=cfg.max_new_tokens,
                      temperature=0.0 if cfg.temperature is None else cfg.temperature)
