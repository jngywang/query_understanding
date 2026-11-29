"""(Reserved) token-level logit distillation.

Sequence-level distillation is the default (teacher outputs as labels, via trainer.train). To do logit KD:
  - Llama3-8B and students like Qwen use different tokenizers -> pick a same-family student (e.g. Llama-3.2-1B)
    or do token alignment (ULD / MinED, etc.)
  - loss = alpha * CE(student, label) + (1 - alpha) * T^2 * KL(softmax(t/T) || softmax(s/T)), on assistant tokens only
"""

from __future__ import annotations


def kd_loss(student_logits, teacher_logits, labels, temperature: float = 2.0, alpha: float = 0.5):
    import torch.nn.functional as F

    mask = labels != -100
    ce = F.cross_entropy(student_logits[mask], labels[mask])
    t = temperature
    kl = F.kl_div(F.log_softmax(student_logits[mask] / t, -1), F.softmax(teacher_logits[mask] / t, -1),
                  reduction="batchmean") * t * t
    return alpha * ce + (1 - alpha) * kl


# TODO: KDTrainer(Trainer) -- in compute_loss run teacher.forward(no_grad) + kd_loss; labels need shifting.
