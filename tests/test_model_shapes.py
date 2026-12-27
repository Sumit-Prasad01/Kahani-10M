from __future__ import annotations

import pytest
import torch

from tinyllm.config import ModelConfig
from tinyllm.model import TinyLLM
from tinyllm.tokenizer import ByteTokenizer


@pytest.mark.parametrize(
    "norm,pos,mlp,n_kv_heads",
    [
        ("rmsnorm", "rope", "swiglu", 4),
        ("layernorm", "learned", "gelu", 4),
        ("rmsnorm", "sinusoidal", "swiglu", 2),
        ("rmsnorm", "rope", "moe", 2),
        ("rmsnorm", "rope", "hybrid", 4),
    ],
)
def test_model_forward_shapes(norm: str, pos: str, mlp: str, n_kv_heads: int) -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=128,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=n_kv_heads,
        d_ff=128,
        context_len=32,
        norm=norm,
        pos=pos,
        mlp=mlp,
        moe_n_experts=3,
        moe_top_k=2,
    )
    model = TinyLLM(cfg)
    idx = torch.randint(0, cfg.vocab_size, (2, 12))
    targets = torch.randint(0, cfg.vocab_size, (2, 12))
    logits, loss, caches, aux_loss = model(idx, targets=targets)

    assert logits.shape == (2, 12, cfg.vocab_size)
    assert loss is not None and loss.ndim == 0 and torch.isfinite(loss)
    assert len(caches) == cfg.n_layers
    assert caches[0].k.shape == (2, n_kv_heads, 12, 16)
    if mlp in ("moe", "hybrid"):
        assert aux_loss is not None and torch.isfinite(aux_loss)
    else:
        assert aux_loss is None


def test_byte_tokenizer_roundtrip() -> None:
    tok = ByteTokenizer()
    text = "TinyStories — hello 🌍!"
    ids = tok.encode(text)
    assert isinstance(ids, list)
    assert tok.vocab_size == 256
    assert tok.decode(ids) == text
