from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from tinyllm.config import ModelConfig

from .block import TransformerBlock
from .kv_cache import KVCache
from .moe import HybridFFN, MoE
from .norms import build_norm
from .positional import LearnedPositionalEncoding, SinusoidalPositionalEncoding


class TinyLLM(nn.Module):
    """Decoder-only Transformer supporting dense and MoE variants via ModelConfig."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg
        self.block_size = cfg.context_len
        self.gradient_checkpointing = False
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.pos == "learned":
            self.pos_enc: nn.Module | None = LearnedPositionalEncoding(cfg.context_len, cfg.d_model)
        elif cfg.pos == "sinusoidal":
            self.pos_enc = SinusoidalPositionalEncoding(cfg.context_len, cfg.d_model)
        else:
            self.pos_enc = None
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = build_norm(cfg.norm, cfg.d_model, eps=cfg.norm_eps, bias=cfg.bias)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        self.apply(self._init_weights)
        if cfg.tie_embeddings:
            self.head.weight = self.tok_emb.weight

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward_hidden(
        self,
        idx: torch.Tensor,
        kv_cache_list: list[KVCache | None] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, list[KVCache], torch.Tensor | None]:
        _, seq_len = idx.shape
        if kv_cache_list is None and seq_len > self.block_size:
            raise ValueError(f"Sequence length {seq_len} exceeds context_len {self.block_size}")

        x = self.tok_emb(idx)
        if self.pos_enc is not None:
            x = self.pos_enc(x, start_pos=start_pos)
        x = self.drop(x)

        new_caches: list[KVCache] = []
        aux_total: torch.Tensor | None = None
        aux_count = 0
        use_ckpt = self.gradient_checkpointing and self.training and kv_cache_list is None
        for i, blk in enumerate(self.blocks):
            cache = None if kv_cache_list is None else kv_cache_list[i]
            if use_ckpt:
                def _run_block(inp: torch.Tensor, _blk: TransformerBlock = blk) -> torch.Tensor:
                    out, _, _ = _blk(inp, kv_cache=None, start_pos=start_pos)
                    return out

                x = grad_checkpoint(_run_block, x, use_reentrant=False)
                new_cache = None
                aux = None
            else:
                x, new_cache, aux = blk(x, kv_cache=cache, start_pos=start_pos)
            if new_cache is not None:
                new_caches.append(new_cache)
            if aux is not None:
                aux_total = aux if aux_total is None else aux_total + aux
                aux_count += 1

        aux_mean = aux_total / aux_count if aux_total is not None and aux_count > 0 else None
        return self.ln_f(x), new_caches, aux_mean

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache_list: list[KVCache | None] | None = None,
        start_pos: int = 0,
        ignore_index: int = -100,
        include_aux_loss: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[KVCache], torch.Tensor | None]:
        hidden, new_caches, aux_loss = self.forward_hidden(
            idx, kv_cache_list=kv_cache_list, start_pos=start_pos
        )
        logits = self.head(hidden)
        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
            if include_aux_loss and aux_loss is not None:
                loss = loss + self.config.moe_aux_coef * aux_loss
        return logits, loss, new_caches, aux_loss

    def count_parameters(self, unique_only: bool = True) -> int:
        if not unique_only:
            return sum(p.numel() for p in self.parameters())
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += p.numel()
        return total

    def count_active_parameters(self) -> int:
        total = self.count_parameters(unique_only=True)
        inactive = 0
        for blk in self.blocks:
            ffn = blk.ffn
            moe_layer = ffn if isinstance(ffn, MoE) else ffn.moe if isinstance(ffn, HybridFFN) else None
            if moe_layer is not None:
                inactive += moe_layer.inactive_parameters()
        return total - inactive
