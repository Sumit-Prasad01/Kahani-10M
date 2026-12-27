from __future__ import annotations

import pytest
import torch

from tinyllm.config import ModelConfig
from tinyllm.model import TinyLLM


@pytest.mark.parametrize("pos", ["rope", "learned", "sinusoidal"])
def test_future_token_does_not_change_past_logits(pos: str) -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        d_ff=128,
        context_len=32,
        pos=pos,
        dropout=0.0,
    )
    model = TinyLLM(cfg).eval()

    x1 = torch.randint(0, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    cutoff = 8
    x2[:, cutoff:] = (x2[:, cutoff:] + 13) % cfg.vocab_size

    with torch.no_grad():
        logits1, _, _, _ = model(x1)
        logits2, _, _, _ = model(x2)

    assert torch.allclose(logits1[:, :cutoff, :], logits2[:, :cutoff, :], atol=1e-6)
    assert not torch.allclose(logits1[:, cutoff:, :], logits2[:, cutoff:, :], atol=1e-4)
