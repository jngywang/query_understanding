"""Shared training entry point for teacher SFT (configs/sft_teacher_8b.yaml) and student sequence-level distillation (configs/distill_student.yaml).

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
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quant = cfg.get("quantization", {})
    kw = {"torch_dtype": torch.bfloat16, "attn_implementation": "sdpa"}
    if quant.get("load_in_4bit"):
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kw)

    lora = cfg.get("lora", {})
    if lora.get("enabled"):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if quant.get("load_in_4bit"):
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model = get_peft_model(model, LoraConfig(
            r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"], task_type="CAUSAL_LM"))
        model.print_trainable_parameters()
    return model


def train(config_path: str, model_key: str) -> str:
    """model_key: the yaml field holding the starting model (teacher_model / student_model)."""
    from datasets import load_dataset
    from transformers import AutoTokenizer, Trainer, TrainingArguments

    from qu.training.dataset import PadCollator, tokenize_example

    cfg = load_yaml(config_path)
    tcfg = cfg["train"]
    model_name = cfg[model_key]

    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    raw = load_dataset("json", data_files={"train": cfg["train_file"], "eval": cfg["eval_file"]})
    ds = raw.map(lambda ex: tokenize_example(ex, tok, tcfg["max_seq_length"]),
                 remove_columns=raw["train"].column_names, num_proc=4)

    args = TrainingArguments(
        output_dir=cfg["output_dir"],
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
        remove_unused_columns=False,
        report_to=["tensorboard"],
    )
    trainer = Trainer(
        model=_load_model(cfg, model_name),
        args=args,
        train_dataset=ds["train"],
        eval_dataset=ds["eval"],
        data_collator=PadCollator(tok.pad_token_id),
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
