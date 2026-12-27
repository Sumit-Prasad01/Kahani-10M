from __future__ import annotations

import torch
import torch.nn as nn


def split_decay_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split trainable params into decay vs no_decay (excludes norms, biases, embeddings)."""
    no_decay_ids: set[int] = set()
    for module in model.modules():
        if isinstance(module, nn.Embedding):
            for p in module.parameters(recurse=False):
                no_decay_ids.add(p.data_ptr())

    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        is_norm_or_bias = param.ndim < 2 or name.endswith(".bias")
        if is_norm_or_bias or ptr in no_decay_ids:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return decay_params, no_decay_params


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    use_fused: bool = True,
) -> torch.optim.AdamW:
    decay_params, no_decay_params = split_decay_params(model)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    on_cuda = any(p.is_cuda for p in decay_params + no_decay_params)
    if use_fused and on_cuda:
        try:
            return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps, fused=True)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(groups, lr=lr, betas=betas, eps=eps)
