"""HF transformers runner: local / CPU / single-GPU debugging and the default student backend."""

from __future__ import annotations

from qu.config import ModelCfg
from qu.inference.model_runner import ModelRunner, to_dicts
from qu.schemas import ChatMessage


class HFRunner(ModelRunner):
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
        prompts = [self.tok.apply_chat_template(to_dicts(m), tokenize=False, add_generation_prompt=True)
                   for m in batch]
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        return self.tok.batch_decode(gen, skip_special_tokens=True)


def build(cfg: ModelCfg) -> HFRunner:
    return HFRunner(cfg.model, max_new_tokens=cfg.max_new_tokens)
