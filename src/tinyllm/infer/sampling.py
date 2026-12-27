from __future__ import annotations

import torch

from tinyllm.model import TinyLLM


def top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Filter logits (B, vocab) using top-k and/or nucleus (top-p) sampling."""
    _, vocab_size = logits.shape
    filtered = logits.clone()

    if top_k is not None and 0 < top_k < vocab_size:
        topk_vals, _ = torch.topk(filtered, top_k, dim=-1)
        kth = topk_vals[:, -1].unsqueeze(-1)
        filtered[filtered < kth] = float("-inf")

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(filtered, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumsum = torch.cumsum(probs, dim=-1)
        mask = cumsum > top_p
        mask[..., 0] = False
        sorted_logits[mask] = float("-inf")
        filtered = torch.full_like(filtered, float("-inf"))
        filtered.scatter_(1, sorted_idx, sorted_logits)

    return filtered


@torch.no_grad()
def generate(
    model: TinyLLM,
    prompt: torch.Tensor,
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    eos_id: int | None = None,
    use_kv_cache: bool = True,
) -> torch.Tensor:
    """Autoregressively sample tokens from TinyLLM."""
    was_training = model.training
    model.eval()
    idx = prompt
    kvs = None
    has_window = model.config.sliding_window is not None
    seen_pos = 0

    try:
        for _ in range(max_new_tokens):
            if use_kv_cache and (has_window or seen_pos < model.block_size):
                if kvs is None:
                    idx_cond = idx[:, -model.block_size :]
                    start_pos = 0
                    seen_pos = idx_cond.size(1)
                else:
                    idx_cond = idx[:, -1:]
                    start_pos = seen_pos
                    seen_pos += 1
                logits, _, kvs, _ = model(idx_cond, kv_cache_list=kvs, start_pos=start_pos)
            else:
                kvs = None
                idx_cond = idx[:, -model.block_size :]
                logits, _, _, _ = model(idx_cond, kv_cache_list=None, start_pos=0)

            next_logits = logits[:, -1, :] / max(temperature, 1e-6)
            next_logits = top_k_top_p_filtering(next_logits, top_k=top_k, top_p=top_p)
            if temperature == 0.0:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = torch.softmax(next_logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)

            if eos_id is not None and (next_id == eos_id).all():
                break
    finally:
        if was_training:
            model.train()

    return idx
