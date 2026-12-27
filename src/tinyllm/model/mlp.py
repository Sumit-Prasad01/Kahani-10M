from __future__ import annotations

import torch
import torch.nn as nn


class SwiGLU(nn.Module):
    """SwiGLU FFN with explicit hidden width `d_ff`."""

    def __init__(self, dim: int, d_ff: int, dropout: float = 0.0, bias: bool = False) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, d_ff, bias=bias)
        self.w2 = nn.Linear(dim, d_ff, bias=bias)
        self.w3 = nn.Linear(d_ff, dim, bias=bias)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w3(self.w1(x) * self.act(self.w2(x))))


class GELUFeedForward(nn.Module):
    """Standard 2-layer GELU FFN with explicit hidden width `d_ff`."""

    def __init__(self, dim: int, d_ff: int, dropout: float = 0.0, bias: bool = False) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, d_ff, bias=bias),
            nn.GELU(),
            nn.Linear(d_ff, dim, bias=bias),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_mlp(
    mlp_type: str,
    dim: int,
    d_ff: int,
    dropout: float = 0.0,
    bias: bool = False,
) -> nn.Module:
    if mlp_type == "swiglu":
        return SwiGLU(dim, d_ff, dropout=dropout, bias=bias)
    if mlp_type == "gelu":
        return GELUFeedForward(dim, d_ff, dropout=dropout, bias=bias)
    raise ValueError(f"Unsupported dense mlp_type: {mlp_type}")
