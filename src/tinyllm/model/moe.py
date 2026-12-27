from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mlp import build_mlp


class TopKGate(nn.Module):
    """Top-k softmax gating with Switch load-balancing loss, z-loss, and training jitter."""

    def __init__(
        self,
        dim: int,
        n_experts: int,
        top_k: int = 1,
        router_jitter: float = 0.0,
        z_loss_coef: float = 0.0,
        balance_bias_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if not (1 <= top_k <= n_experts):
            raise ValueError("top_k must be in [1, n_experts]")
        self.n_experts = n_experts
        self.top_k = top_k
        self.router_jitter = float(router_jitter)
        self.z_loss_coef = float(z_loss_coef)
        self.balance_bias_rate = float(balance_bias_rate)
        self.w_g = nn.Linear(dim, n_experts, bias=True)
        self.register_buffer("expert_bias", torch.zeros(n_experts))

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training and self.router_jitter > 0.0:
            noise = torch.empty_like(x).uniform_(1.0 - self.router_jitter, 1.0 + self.router_jitter)
            x_gate = x * noise
        else:
            x_gate = x

        logits = self.w_g(x_gate)
        probs = torch.softmax(logits, dim=-1)
        # Auxiliary-loss-free load-balancing bias shifts selection only (probs stay unbiased).
        routing_scores = logits + self.expert_bias.to(logits.dtype)
        _, topk_idx = torch.topk(routing_scores, k=self.top_k, dim=-1)
        topk_vals = probs.gather(-1, topk_idx)
        if self.top_k > 1:
            topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        num_tokens, num_experts = probs.shape
        importance = probs.mean(dim=0)
        hard1 = topk_idx[:, 0]
        load = torch.zeros(num_experts, device=x.device, dtype=probs.dtype)
        load.scatter_add_(0, hard1, torch.ones_like(hard1, dtype=probs.dtype))
        load = load / max(num_tokens, 1)
        aux_loss = num_experts * (importance * load).sum()

        if self.z_loss_coef > 0.0:
            z_loss = torch.logsumexp(logits.float(), dim=-1).square().mean().to(aux_loss.dtype)
            aux_loss = aux_loss + self.z_loss_coef * z_loss

        if self.training and self.balance_bias_rate > 0.0:
            with torch.no_grad():
                target = 1.0 / num_experts
                self.expert_bias.add_(
                    self.balance_bias_rate * (target - load.float())
                )

        return topk_idx, topk_vals, aux_loss, load.detach()


class MoE(nn.Module):
    """Zero-sync batched top-k Mixture-of-Experts layer using stacked `torch.bmm` weights."""

    def __init__(
        self,
        dim: int,
        d_ff: int,
        n_experts: int = 4,
        top_k: int = 1,
        swiglu: bool = True,
        dropout: float = 0.0,
        bias: bool = False,
        router_jitter: float = 0.0,
        z_loss_coef: float = 0.0,
        capacity_factor: float | None = 1.25,
        balance_bias_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if bias:
            raise ValueError("Stacked bmm MoE supports bias=False only.")
        self.dim = dim
        self.d_ff = d_ff
        self.n_experts = n_experts
        self.top_k = top_k
        self.swiglu = swiglu
        self.capacity_factor = capacity_factor
        self.gate = TopKGate(
            dim,
            n_experts=n_experts,
            top_k=top_k,
            router_jitter=router_jitter,
            z_loss_coef=z_loss_coef,
            balance_bias_rate=balance_bias_rate,
        )

        self.w1 = nn.Parameter(torch.empty(n_experts, dim, d_ff))
        self.w3 = nn.Parameter(torch.empty(n_experts, d_ff, dim))
        if swiglu:
            self.w2: nn.Parameter | None = nn.Parameter(torch.empty(n_experts, dim, d_ff))
            self.act: nn.Module = nn.SiLU()
        else:
            self.w2 = None
            self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

        nn.init.normal_(self.w1, mean=0.0, std=0.02)
        nn.init.normal_(self.w3, mean=0.0, std=0.02)
        if self.w2 is not None:
            nn.init.normal_(self.w2, mean=0.0, std=0.02)

        self.last_load: torch.Tensor | None = None
        self.last_drop_frac: torch.Tensor | None = None

    def inactive_parameters(self) -> int:
        per_expert = self.w1[0].numel() + self.w3[0].numel()
        if self.w2 is not None:
            per_expert += self.w2[0].numel()
        return (self.n_experts - self.top_k) * per_expert

    def _dispatch_slot_bmm(
        self,
        x_flat: torch.Tensor,
        exp_id: torch.Tensor,
        w_slot: torch.Tensor,
        cap: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens, dim = x_flat.shape
        num_experts = self.n_experts

        # Compute each token's position within its chosen expert bucket with zero host syncs.
        one_hot = F.one_hot(exp_id, num_classes=num_experts)
        pos_all = torch.cumsum(one_hot, dim=0) - 1
        token_pos = pos_all.gather(1, exp_id.unsqueeze(1)).squeeze(1)

        keep = token_pos < cap
        keep_f = keep.to(x_flat.dtype)
        sentinel = num_experts * cap
        dst = torch.where(keep, exp_id * cap + token_pos, sentinel)

        buf = x_flat.new_zeros((sentinel + 1, dim))
        buf.index_add_(0, dst, x_flat * keep_f.unsqueeze(-1))
        x_exp = buf[:sentinel].view(num_experts, cap, dim)

        if self.w2 is not None:
            hidden = torch.bmm(x_exp, self.w1.to(x_exp.dtype)) * self.act(
                torch.bmm(x_exp, self.w2.to(x_exp.dtype))
            )
        else:
            hidden = self.act(torch.bmm(x_exp, self.w1.to(x_exp.dtype)))
        y_exp = self.drop(torch.bmm(hidden, self.w3.to(hidden.dtype)))

        y_flat = y_exp.reshape(sentinel, dim)
        y_pad = torch.cat([y_flat, y_flat.new_zeros(1, dim)], dim=0)
        y_tok = y_pad.index_select(0, dst)
        out = y_tok * (w_slot.to(x_flat.dtype) * keep_f).unsqueeze(-1)
        drop_frac = (~keep).float().mean().detach()
        return out, drop_frac

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, dim = x.shape
        num_tokens = batch * seq_len
        x_flat = x.reshape(num_tokens, dim)
        idx, weights, aux_loss, load = self.gate(x_flat)
        self.last_load = load

        if self.capacity_factor is None or not self.training:
            cap = max(1, num_tokens)
        else:
            cap = max(1, math.ceil(num_tokens * self.capacity_factor / self.n_experts))

        y = torch.zeros_like(x_flat)
        drop_total = x_flat.new_zeros(())
        for slot in range(self.top_k):
            slot_out, drop_frac = self._dispatch_slot_bmm(x_flat, idx[:, slot], weights[:, slot], cap)
            y = y + slot_out
            drop_total = drop_total + drop_frac
        self.last_drop_frac = (drop_total / self.top_k).detach()
        return y.view(batch, seq_len, dim), aux_loss


class HybridFFN(nn.Module):
    """Blend dense FFN with MoE: y = alpha * Dense(x) + (1 - alpha) * MoE(x)."""

    def __init__(
        self,
        dim: int,
        d_ff: int,
        alpha: float = 0.5,
        n_experts: int = 4,
        top_k: int = 1,
        swiglu: bool = True,
        dropout: float = 0.0,
        bias: bool = False,
        router_jitter: float = 0.0,
        z_loss_coef: float = 0.0,
        capacity_factor: float | None = 1.25,
        balance_bias_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.dense = build_mlp("swiglu" if swiglu else "gelu", dim, d_ff, dropout=dropout, bias=bias)
        self.moe = MoE(
            dim,
            d_ff,
            n_experts=n_experts,
            top_k=top_k,
            swiglu=swiglu,
            dropout=dropout,
            bias=bias,
            router_jitter=router_jitter,
            z_loss_coef=z_loss_coef,
            capacity_factor=capacity_factor,
            balance_bias_rate=balance_bias_rate,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        y_dense = self.dense(x)
        y_moe, aux_loss = self.moe(x)
        return self.alpha * y_dense + (1.0 - self.alpha) * y_moe, aux_loss
