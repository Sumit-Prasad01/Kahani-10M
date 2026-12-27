from __future__ import annotations

import math

import torch
import torch.nn as nn


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        _, seq_len, _ = x.shape
        pos = torch.arange(start_pos, start_pos + seq_len, device=x.device)
        return x + self.emb(pos).unsqueeze(0)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        _, seq_len, _ = x.shape
        return x + self.pe[start_pos : start_pos + seq_len].unsqueeze(0).to(x.dtype)


class RoPECache:
    """Precomputed cos/sin tables for rotary positional embeddings."""

    def __init__(
        self,
        head_dim: int,
        max_pos: int,
        base: float = 10000.0,
        device: torch.device | None = None,
    ) -> None:
        if head_dim % 2 != 0:
            raise ValueError("RoPE head_dim must be even")
        self.head_dim = head_dim
        self.base = base
        self.device = device
        self._build(max_pos)

    def _build(self, max_pos: int) -> None:
        self.max_pos = max_pos
        idx = torch.arange(0, self.head_dim, 2, device=self.device, dtype=torch.float32)
        inv_freq = 1.0 / (self.base ** (idx / self.head_dim))
        t = torch.arange(max_pos, device=self.device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.cos = torch.cos(freqs)
        self.sin = torch.sin(freqs)

    def get(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if positions.dim() == 2:
            positions = positions[0]
        if self.device != positions.device:
            self.device = positions.device
            self._build(self.max_pos)
        need = int(positions.max().item()) + 1 if positions.numel() > 0 else 1
        if need > self.max_pos:
            self._build(max(need, self.max_pos * 2))
        return self.cos[positions], self.sin[positions]


def apply_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE rotation to interleaved pairs along last dim of (B, H, T, D)."""
    if x.size(-1) % 2 != 0:
        raise ValueError("RoPE requires even head dimension")
    cos_b = cos.to(x.dtype).unsqueeze(0).unsqueeze(0)
    sin_b = sin.to(x.dtype).unsqueeze(0).unsqueeze(0)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., ::2] = x1 * cos_b - x2 * sin_b
    out[..., 1::2] = x1 * sin_b + x2 * cos_b
    return out
