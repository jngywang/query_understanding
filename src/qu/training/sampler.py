"""Separate batches per task: each batch contains examples from a single task only.

unit="micro": each micro-batch is single-task (tasks may mix within a grad-accum window)
unit="step" : grad_accum consecutive micro-batches share a task => each optimizer step updates only one task
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterator, Sequence

from torch.utils.data import Sampler


class TaskHomogeneousBatchSampler(Sampler[list[int]]):
    def __init__(self, tasks: Sequence[str], batch_size: int, grad_accum: int = 1, unit: str = "micro",
                 task_weights: dict[str, float] | None = None, drop_last: bool = False, seed: int = 42):
        self.by_task: dict[str, list[int]] = defaultdict(list)
        for i, t in enumerate(tasks):
            self.by_task[t].append(i)
        self.batch_size = batch_size
        self.group = grad_accum if unit == "step" else 1
        self.task_weights = task_weights or {}
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _groups(self) -> list[list[list[int]]]:
        rnd = random.Random(self.seed + self.epoch)
        groups = []
        for task, idx in self.by_task.items():
            idx = idx[:]
            rnd.shuffle(idx)
            # task_weights: simple up/down-sampling
            w = self.task_weights.get(task, 1.0)
            if w != 1.0:
                n = int(len(idx) * w)
                idx = (idx * math.ceil(w))[:n] if w > 1 else idx[:n]
            batches = [idx[i:i + self.batch_size] for i in range(0, len(idx), self.batch_size)]
            if self.drop_last and batches and len(batches[-1]) < self.batch_size:
                batches.pop()
            for i in range(0, len(batches), self.group):
                groups.append(batches[i:i + self.group])
        rnd.shuffle(groups)
        return groups

    def __iter__(self) -> Iterator[list[int]]:
        for g in self._groups():
            yield from g
        self.epoch += 1

    def __len__(self) -> int:
        return sum(len(g) for g in self._groups())
