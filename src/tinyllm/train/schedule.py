from __future__ import annotations

import math
from typing import Any

import torch


class WarmupCosineLR:
    """Linear warmup followed by cosine decay to `base_lr * min_lr_ratio`, with state_dict."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        base_lr: float,
        min_lr_ratio: float = 0.1,
    ) -> None:
        self.optimizer = optimizer
        self.warmup_steps = max(1, int(warmup_steps))
        self.total_steps = max(self.warmup_steps + 1, int(total_steps))
        self.base_lr = float(base_lr)
        self.min_lr_ratio = float(min_lr_ratio)
        self.step_num = 0
        self._last_lr = 0.0

    def _compute_lr(self, step: int) -> float:
        if step <= self.warmup_steps:
            return self.base_lr * (step / self.warmup_steps)
        if step >= self.total_steps:
            return self.base_lr * self.min_lr_ratio
        progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.base_lr * (self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine)

    def step(self) -> float:
        self.step_num += 1
        lr = self._compute_lr(self.step_num)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self._last_lr = lr
        return lr

    def get_last_lr(self) -> float:
        return self._last_lr

    def state_dict(self) -> dict[str, Any]:
        return {
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "base_lr": self.base_lr,
            "min_lr_ratio": self.min_lr_ratio,
            "step_num": self.step_num,
            "last_lr": self._last_lr,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.warmup_steps = int(state["warmup_steps"])
        self.total_steps = int(state["total_steps"])
        self.base_lr = float(state["base_lr"])
        self.min_lr_ratio = float(state["min_lr_ratio"])
        self.step_num = int(state["step_num"])
        self._last_lr = float(state["last_lr"])
        for group in self.optimizer.param_groups:
            group["lr"] = self._last_lr
