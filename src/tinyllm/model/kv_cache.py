from __future__ import annotations

from dataclasses import dataclass

import torch


def crop_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    window: int | None,
    sink: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep first `sink` tokens plus last `window` tokens when exceeding capacity."""
    if window is None or k.size(2) <= (window + sink):
        return k, v
    if sink > 0:
        return (
            torch.cat([k[:, :, :sink, :], k[:, :, -window:, :]], dim=2),
            torch.cat([v[:, :, :sink, :], v[:, :, -window:, :]], dim=2),
        )
    return k[:, :, -window:, :], v[:, :, -window:, :]


@dataclass
class KVCache:
    k: torch.Tensor  # (B, n_kv_heads, T, head_dim)
    v: torch.Tensor  # (B, n_kv_heads, T, head_dim)

    @property
    def T(self) -> int:
        return self.k.size(2)


class RollingKV:
    """Rolling KV buffer keeping first `sink` tokens + last `window` tokens."""

    def __init__(self, window: int, sink: int = 0) -> None:
        self.window = window
        self.sink = sink
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None

    def step(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k is None or self.v is None:
            k_all, v_all = k_new, v_new
        else:
            k_all = torch.cat([self.k, k_new], dim=2)
            v_all = torch.cat([self.v, v_new], dim=2)
        self.k, self.v = crop_kv(k_all, v_all, self.window, self.sink)
        return self.k, self.v
