from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kv_cache import KVCache, crop_kv
from .positional import RoPECache, apply_rope_single


class CausalSelfAttention(nn.Module):
    """Causal multi-head / grouped-query attention with optional RoPE and sliding-window sink."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        dropout: float = 0.0,
        rope: bool = True,
        max_pos: int = 512,
        rope_base: float = 10000.0,
        sliding_window: int | None = None,
        attention_sink: int = 0,
        n_kv_head: int | None = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = n_head
        self.n_kv_head = n_kv_head if n_kv_head is not None else n_head
        if self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")
        self.group_size = self.n_head // self.n_kv_head
        self.d_head = d_model // n_head

        self.wq = nn.Linear(d_model, self.n_head * self.d_head, bias=bias)
        self.wk = nn.Linear(d_model, self.n_kv_head * self.d_head, bias=bias)
        self.wv = nn.Linear(d_model, self.n_kv_head * self.d_head, bias=bias)
        self.proj = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

        self.use_rope = rope
        self.rope_base = rope_base
        self.max_pos = max_pos
        self.rope_cache: RoPECache | None = None
        self.sliding_window = sliding_window
        self.attention_sink = attention_sink

    def _maybe_init_rope(self, device: torch.device) -> None:
        if self.use_rope and self.rope_cache is None:
            self.rope_cache = RoPECache(
                self.d_head,
                self.max_pos,
                base=self.rope_base,
                device=device,
            )

    def _build_window_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        q_pos = torch.arange(seq_len, device=device).unsqueeze(1)
        k_pos = torch.arange(seq_len, device=device).unsqueeze(0)
        causal = k_pos <= q_pos
        in_window = (q_pos - k_pos) < self.sliding_window
        if self.attention_sink > 0:
            in_sink = k_pos < self.attention_sink
            return causal & (in_sink | in_window)
        return causal & in_window

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, KVCache]:
        batch, seq_len, dim = x.shape
        self._maybe_init_rope(x.device)

        q = self.wq(x).view(batch, seq_len, self.n_head, self.d_head).transpose(1, 2)
        k = self.wk(x).view(batch, seq_len, self.n_kv_head, self.d_head).transpose(1, 2)
        v = self.wv(x).view(batch, seq_len, self.n_kv_head, self.d_head).transpose(1, 2)

        if self.use_rope and self.rope_cache is not None:
            pos = torch.arange(start_pos, start_pos + seq_len, device=x.device)
            cos, sin = self.rope_cache.get(pos)
            q = apply_rope_single(q, cos, sin)
            k = apply_rope_single(k, cos, sin)

        if kv_cache is not None:
            past_len = kv_cache.T
            k_all = torch.cat([kv_cache.k, k], dim=2)
            v_all = torch.cat([kv_cache.v, v], dim=2)
            k_all, v_all = crop_kv(k_all, v_all, self.sliding_window, self.attention_sink)
        else:
            past_len = 0
            k_all, v_all = k, v

        if self.n_kv_head != self.n_head:
            k_attn = k_all.repeat_interleave(self.group_size, dim=1)
            v_attn = v_all.repeat_interleave(self.group_size, dim=1)
        else:
            k_attn, v_attn = k_all, v_all

        dropout_p = self.dropout.p if self.training else 0.0
        if kv_cache is None:
            if (
                self.sliding_window is not None
                and seq_len > (self.sliding_window + self.attention_sink)
            ):
                attn_mask = self._build_window_causal_mask(seq_len, x.device)
                y = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=False
                )
            else:
                y = F.scaled_dot_product_attention(
                    q, k_attn, v_attn, attn_mask=None, dropout_p=dropout_p, is_causal=True
                )
        elif seq_len == 1:
            y = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=None, dropout_p=dropout_p, is_causal=False
            )
        else:
            total_k = k_all.size(2)
            if total_k != past_len + seq_len:
                raise ValueError(
                    "Chunked prefill (T > 1) with sliding-window cropping is unsupported; "
                    "pass T == 1 when cache is cropped."
                )
            q_pos = past_len + torch.arange(seq_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_k, device=x.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos
            y = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=False
            )

        y = y.transpose(1, 2).contiguous().view(batch, seq_len, dim)
        y = self.proj(y)
        new_cache = KVCache(k_all, v_all)
        return y, new_cache
