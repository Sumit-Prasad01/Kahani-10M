from __future__ import annotations

import torch
import torch.nn as nn

from tinyllm.config import ModelConfig

from .attention import CausalSelfAttention
from .kv_cache import KVCache
from .mlp import build_mlp
from .moe import HybridFFN, MoE
from .norms import build_norm


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = build_norm(cfg.norm, cfg.d_model, eps=cfg.norm_eps, bias=cfg.bias)
        self.attn = CausalSelfAttention(
            d_model=cfg.d_model,
            n_head=cfg.n_heads,
            dropout=cfg.dropout,
            rope=(cfg.pos == "rope"),
            max_pos=cfg.context_len,
            rope_base=cfg.rope_base,
            sliding_window=cfg.sliding_window,
            attention_sink=cfg.attention_sink,
            n_kv_head=cfg.n_kv_heads,
            bias=cfg.bias,
        )
        self.ln2 = build_norm(cfg.norm, cfg.d_model, eps=cfg.norm_eps, bias=cfg.bias)
        if cfg.mlp in ("swiglu", "gelu"):
            self.ffn: nn.Module = build_mlp(
                cfg.mlp, cfg.d_model, cfg.d_ff, dropout=cfg.dropout, bias=cfg.bias
            )
            self._is_moe = False
        elif cfg.mlp == "moe":
            self.ffn = MoE(
                dim=cfg.d_model,
                d_ff=cfg.d_ff,
                n_experts=cfg.moe_n_experts,
                top_k=cfg.moe_top_k,
                swiglu=True,
                dropout=cfg.dropout,
                bias=cfg.bias,
                router_jitter=cfg.moe_router_jitter,
                z_loss_coef=cfg.moe_z_loss_coef,
                capacity_factor=cfg.moe_capacity_factor,
                balance_bias_rate=cfg.moe_balance_bias_rate,
            )
            self._is_moe = True
        elif cfg.mlp == "hybrid":
            self.ffn = HybridFFN(
                dim=cfg.d_model,
                d_ff=cfg.d_ff,
                alpha=cfg.hybrid_alpha,
                n_experts=cfg.moe_n_experts,
                top_k=cfg.moe_top_k,
                swiglu=True,
                dropout=cfg.dropout,
                bias=cfg.bias,
                router_jitter=cfg.moe_router_jitter,
                z_loss_coef=cfg.moe_z_loss_coef,
                capacity_factor=cfg.moe_capacity_factor,
                balance_bias_rate=cfg.moe_balance_bias_rate,
            )
            self._is_moe = True
        else:
            raise ValueError(f"Unsupported mlp: {cfg.mlp}")

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, KVCache, torch.Tensor | None]:
        attn_out, new_cache = self.attn(self.ln1(x), kv_cache=kv_cache, start_pos=start_pos)
        x = x + attn_out
        if self._is_moe:
            ffn_out, aux_loss = self.ffn(self.ln2(x))
            return x + ffn_out, new_cache, aux_loss
        x = x + self.ffn(self.ln2(x))
        return x, new_cache, None
