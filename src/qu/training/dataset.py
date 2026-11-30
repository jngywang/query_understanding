"""prompt / completion jsonl -> token ids; loss is computed only on the completion."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def tokenize_example(ex: dict, tok, max_len: int) -> dict:
    msgs = ex["prompt"] + ex["completion"]
    prompt = tok.apply_chat_template(ex["prompt"], tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    assert f_ids[: len(p_ids)] == p_ids, "chat template prompt is not a prefix of full conversation"
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    f_ids, labels = f_ids[:max_len], labels[:max_len]
    return {"input_ids": f_ids, "labels": labels}


@dataclass
class PadCollator:
    pad_token_id: int

    def __call__(self, feats: list[dict]) -> dict:
        n = max(len(f["input_ids"]) for f in feats)
        ids = torch.full((len(feats), n), self.pad_token_id, dtype=torch.long)
        lab = torch.full((len(feats), n), -100, dtype=torch.long)
        att = torch.zeros((len(feats), n), dtype=torch.long)
        for i, f in enumerate(feats):
            L = len(f["input_ids"])
            ids[i, :L] = torch.tensor(f["input_ids"])
            lab[i, :L] = torch.tensor(f["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}
