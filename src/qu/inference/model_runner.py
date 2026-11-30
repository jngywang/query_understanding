"""Unified generation interface: teacher batch generation (vLLM, CUDA GPU) and student online inference (HF or vLLM) both go through here."""

from __future__ import annotations

from abc import ABC, abstractmethod

from qu.schemas import ChatMessage


def _to_dicts(msgs: list[ChatMessage]) -> list[dict]:
    return [m.model_dump() for m in msgs]


class ModelRunner(ABC):
    @abstractmethod
    def generate(self, batch: list[list[ChatMessage]]) -> list[str]: ...


class HFRunner(ModelRunner):
    """For local / CPU / single-GPU debugging."""

    def __init__(self, model_path: str, max_new_tokens: int = 256, device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype).to(device).eval()
        self.device = device
        self.max_new_tokens = max_new_tokens

    def generate(self, batch: list[list[ChatMessage]]) -> list[str]:
        prompts = [self.tok.apply_chat_template(_to_dicts(m), tokenize=False, add_generation_prompt=True)
                   for m in batch]
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        return self.tok.batch_decode(gen, skip_special_tokens=True)


class VLLMRunner(ModelRunner):
    """Batch training-data generation / high-throughput serving (CUDA GPU)."""

    def __init__(self, model_path: str, max_new_tokens: int = 256, temperature: float = 0.0,
                 gpu_memory_utilization: float = 0.85, max_model_len: int = 2048, guided_json: bool = False):
        from vllm import LLM, SamplingParams

        self.llm = LLM(model=model_path, dtype="bfloat16", gpu_memory_utilization=gpu_memory_utilization,
                       max_model_len=max_model_len, enable_prefix_caching=True)
        self.params = SamplingParams(temperature=temperature, max_tokens=max_new_tokens)
        # TODO: enable vLLM guided decoding (JSON schema) to further reduce parse failures

    def generate(self, batch: list[list[ChatMessage]]) -> list[str]:
        outs = self.llm.chat([_to_dicts(m) for m in batch], self.params, use_tqdm=False)
        return [o.outputs[0].text for o in outs]


def build_runner(backend: str, model_path: str, max_new_tokens: int = 256, **kw) -> ModelRunner:
    if backend == "vllm":
        return VLLMRunner(model_path, max_new_tokens=max_new_tokens, **kw)
    if backend == "hf":
        return HFRunner(model_path, max_new_tokens=max_new_tokens)
    raise ValueError(f"unknown backend {backend}")
