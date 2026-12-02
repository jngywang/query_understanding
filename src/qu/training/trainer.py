"""Shared training entry point for teacher SFT (configs/sft_teacher_8b.yaml) and student sequence-level distillation (configs/distill_student.yaml).

TRL SFTTrainer does the SFT; PEFT LoRA is switched on by the yaml's `lora.enabled`:
  teacher  lora on + quantization.load_in_4bit = QLoRA  -> outputs/.../final is an adapter, run `qu train merge`
  student  lora off = full fine-tune                     -> outputs/.../final is the full model

On a CUDA GPU machine:
  accelerate launch -m qu.cli train sft --config configs/sft_teacher_8b.yaml
  accelerate launch -m qu.cli train distill --config configs/distill_student.yaml
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from qu.config import PROJECT_ROOT, load_yaml

log = logging.getLogger(__name__)

# the field each training yaml uses for the model training starts from
MODEL_KEYS = ("teacher_model", "student_model")


@dataclass(frozen=True)
class TrainedModel:
    """What a training yaml says about its model, and where training / merging writes it."""
    base_model: str      # what training starts from (HF id or path)
    final_dir: str       # train() output: LoRA adapter if LoRA, else the full model
    merged_dir: str      # merge_lora() output: adapter merged into base_model
    lora: bool

    @property
    def inference_path(self) -> str:
        """The directory inference loads: merged weights for LoRA, the trainer output for a full fine-tune."""
        return self.merged_dir if self.lora else self.final_dir


def read_train_config(path: str | Path) -> TrainedModel:
    cfg = load_yaml(PROJECT_ROOT / path)
    base = next((cfg[k] for k in MODEL_KEYS if k in cfg), None)
    if base is None:
        raise ValueError(f"{path}: needs one of {MODEL_KEYS}")
    out = cfg["output_dir"]
    return TrainedModel(base_model=base, final_dir=f"{out}/final", merged_dir=f"{out}/merged",
                        lora=bool(cfg.get("lora", {}).get("enabled")))


def _load_model(cfg: dict, model_name: str):
    """Load the base model; with quantization.load_in_4bit it is loaded in 4bit (QLoRA when LoRA is on)."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    kw = {"torch_dtype": torch.bfloat16, "attn_implementation": "sdpa"}
    if cfg.get("quantization", {}).get("load_in_4bit"):
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
    return AutoModelForCausalLM.from_pretrained(model_name, **kw)


def _peft_config(cfg: dict):
    """LoRA adapter config from the yaml's `lora:` block; None = full fine-tune."""
    lora = cfg.get("lora", {})
    if not lora.get("enabled"):
        return None
    from peft import LoraConfig

    return LoraConfig(r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
                      target_modules=lora["target_modules"], task_type="CAUSAL_LM")


def train(config_path: str, model_key: str) -> str:
    """model_key: the yaml field holding the starting model (teacher_model / student_model).

    Data is conversational prompt / completion (SFTExample); SFTTrainer applies the chat template and, with
    completion_only_loss, computes the loss only on the assistant completion."""
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    cfg = load_yaml(config_path)
    tcfg = cfg["train"]
    model_name = cfg[model_key]

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ds = load_dataset("json", data_files={"train": cfg["train_file"], "eval": cfg["eval_file"]})
    ds = ds.select_columns(["prompt", "completion"])

    args = SFTConfig(
        output_dir=cfg["output_dir"],
        max_length=tcfg["max_length"],
        completion_only_loss=tcfg["completion_only_loss"],
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        per_device_eval_batch_size=tcfg["per_device_train_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=tcfg["learning_rate"],
        num_train_epochs=tcfg["num_train_epochs"],
        warmup_ratio=tcfg["warmup_ratio"],
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        bf16=tcfg["bf16"],
        gradient_checkpointing=tcfg["gradient_checkpointing"],
        logging_steps=tcfg["logging_steps"],
        eval_strategy="steps",
        eval_steps=tcfg["eval_steps"],
        save_steps=tcfg["save_steps"],
        save_total_limit=3,
        seed=tcfg["seed"],
        report_to=["tensorboard"],
    )
    # peft_config set -> SFTTrainer wraps the model with LoRA (and prepares a 4bit model for k-bit training)
    trainer = SFTTrainer(
        model=_load_model(cfg, model_name),
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["eval"],
        processing_class=tok,
        peft_config=_peft_config(cfg),
    )
    trainer.train()
    final_dir = read_train_config(config_path).final_dir
    trainer.save_model(final_dir)
    tok.save_pretrained(final_dir)
    return final_dir


def merge_lora(base_model: str, adapter_dir: str, out_dir: str) -> str:
    """Merge the LoRA adapter back into the base model so vLLM can load it directly."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(adapter_dir).save_pretrained(out_dir)
    return out_dir
