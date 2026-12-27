from __future__ import annotations

import pytest
import torch

from tinyllm.config import ModelConfig
from tinyllm.infer import generate
from tinyllm.model import RollingKV, TinyLLM


@pytest.mark.parametrize("pos,n_kv_heads", [("rope", 4), ("rope", 2), ("learned", 4), ("sinusoidal", 4)])
def test_kv_cache_matches_full_forward(pos: str, n_kv_heads: int) -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=n_kv_heads,
        d_ff=128,
        context_len=32,
        pos=pos,
        dropout=0.0,
    )
    model = TinyLLM(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 14))

    with torch.no_grad():
        full_logits, _, _, _ = model(idx)

        prefill_len = 6
        logits_pre, _, caches, _ = model(idx[:, :prefill_len])
        parts = [logits_pre]
        for t in range(prefill_len, idx.size(1)):
            step_logits, _, caches, _ = model(
                idx[:, t : t + 1], kv_cache_list=caches, start_pos=t
            )
            parts.append(step_logits)
        cached_logits = torch.cat(parts, dim=1)

    assert torch.allclose(full_logits, cached_logits, atol=1e-5)


def test_chunked_prefill_matches_full_forward() -> None:
    torch.manual_seed(11)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        context_len=32,
        pos="rope",
        dropout=0.0,
    )
    model = TinyLLM(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (2, 12))

    with torch.no_grad():
        full_logits, _, _, _ = model(idx)
        logits_a, _, caches, _ = model(idx[:, :5])
        logits_b, _, _, _ = model(idx[:, 5:], kv_cache_list=caches, start_pos=5)
        chunked_logits = torch.cat([logits_a, logits_b], dim=1)

    assert torch.allclose(full_logits, chunked_logits, atol=1e-5)


def test_sliding_window_matches_full_on_short_inputs_and_caps_cache() -> None:
    torch.manual_seed(13)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        context_len=32,
        pos="rope",
        sliding_window=6,
        attention_sink=2,
        dropout=0.0,
    )
    model = TinyLLM(cfg).eval()

    # Short input (T == sink + window == 8): must match full forward pass.
    short_idx = torch.randint(0, cfg.vocab_size, (1, 8))
    with torch.no_grad():
        full_logits, _, _, _ = model(short_idx)
        pre_logits, _, caches, _ = model(short_idx[:, :4])
        parts = [pre_logits]
        for t in range(4, 8):
            step_logits, _, caches, _ = model(
                short_idx[:, t : t + 1], kv_cache_list=caches, start_pos=t
            )
            parts.append(step_logits)
        cached_logits = torch.cat(parts, dim=1)
    assert torch.allclose(full_logits, cached_logits, atol=1e-5)

    # Long decode: stored cache must never exceed sink + window (8).
    long_idx = torch.randint(0, cfg.vocab_size, (1, 14))
    with torch.no_grad():
        _, _, caches, _ = model(long_idx[:, :4])
        for t in range(4, long_idx.size(1)):
            _, _, caches, _ = model(
                long_idx[:, t : t + 1], kv_cache_list=caches, start_pos=t
            )
            for c in caches:
                assert c.T <= 8


def test_generate_cache_matches_nocache_greedy() -> None:
    torch.manual_seed(19)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        context_len=24,
        pos="rope",
        dropout=0.0,
    )
    model = TinyLLM(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 5))
    out_cached = generate(model, prompt, max_new_tokens=10, temperature=0.0, use_kv_cache=True)
    out_nocache = generate(model, prompt, max_new_tokens=10, temperature=0.0, use_kv_cache=False)
    assert torch.equal(out_cached, out_nocache)


def test_rolling_kv_bounds() -> None:
    kv = RollingKV(window=4, sink=2)
    for _ in range(10):
        k, v = kv.step(torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4))
        assert k.size(2) <= 6
        assert v.size(2) <= 6
