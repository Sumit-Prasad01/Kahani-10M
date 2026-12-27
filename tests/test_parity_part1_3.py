from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

from tinyllm.infer import top_k_top_p_filtering
from tinyllm.model import (
    CausalSelfAttention,
    LearnedPositionalEncoding,
    RMSNorm,
    RoPECache,
    SinusoidalPositionalEncoding,
    apply_rope_single,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PART_1 = REPO_ROOT / "llm_from_scratch" / "part_1"
PART_3 = REPO_ROOT / "llm_from_scratch" / "part_3"


def _load_module(name: str, path: Path, extra_sys_path: Path | None = None) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    old_path = list(sys.path)
    try:
        if extra_sys_path is not None:
            sys.path.insert(0, str(extra_sys_path))
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = old_path
    return mod


def test_rmsnorm_parity_part3() -> None:
    orig_mod = _load_module("orig_rmsnorm", PART_3 / "rmsnorm.py")
    torch.manual_seed(0)
    x = torch.randn(2, 8, 32)
    old = orig_mod.RMSNorm(32)
    new = RMSNorm(32)
    new.load_state_dict(old.state_dict())
    assert torch.allclose(new(x), old(x), atol=1e-5)


def test_rope_parity_part3() -> None:
    orig_mod = _load_module("orig_rope", PART_3 / "rope_custom.py")
    torch.manual_seed(0)
    x = torch.randn(2, 4, 10, 16)
    pos = torch.arange(10)
    old_cos, old_sin = orig_mod.RoPECache(16, 32).get(pos)
    new_cos, new_sin = RoPECache(16, 32, base=10000.0).get(pos)
    assert torch.allclose(new_cos, old_cos, atol=1e-6)
    assert torch.allclose(new_sin, old_sin, atol=1e-6)
    assert torch.allclose(
        apply_rope_single(x, new_cos, new_sin),
        orig_mod.apply_rope_single(x, old_cos, old_sin),
        atol=1e-6,
    )


def test_positional_encoding_parity_part1() -> None:
    orig_mod = _load_module("orig_pos", PART_1 / "pos_encoding.py")
    torch.manual_seed(0)
    x = torch.randn(2, 12, 32)
    old_l = orig_mod.LearnedPositionalEncoding(32, 32)
    new_l = LearnedPositionalEncoding(32, 32)
    new_l.load_state_dict(old_l.state_dict())
    assert torch.allclose(new_l(x), old_l(x), atol=1e-6)

    old_s = orig_mod.SinusoidalPositionalEncoding(32, 32)
    new_s = SinusoidalPositionalEncoding(32, 32)
    assert torch.allclose(new_s(x), old_s(x), atol=1e-6)


@pytest.mark.parametrize("n_kv_head,rope", [(4, True), (2, True), (4, False)])
def test_attention_parity_part3(n_kv_head: int, rope: bool) -> None:
    orig_mod = _load_module("orig_attn_modern", PART_3 / "attn_modern.py", extra_sys_path=PART_3)
    torch.manual_seed(0)
    x = torch.randn(2, 10, 64)
    old = orig_mod.CausalSelfAttentionModern(
        64, 4, dropout=0.0, rope=rope, max_pos=32, n_kv_head=n_kv_head
    ).eval()
    new = CausalSelfAttention(
        64, 4, dropout=0.0, rope=rope, max_pos=32, rope_base=10000.0, n_kv_head=n_kv_head
    ).eval()
    new.load_state_dict(old.state_dict())
    with torch.no_grad():
        y_old, _ = old(x)
        y_new, _ = new(x)
    assert torch.allclose(y_new, y_old, atol=1e-5)


def test_top_k_top_p_parity_part3() -> None:
    orig_mod = _load_module("orig_utils", PART_3 / "utils.py")
    torch.manual_seed(0)
    logits = torch.randn(3, 50)
    y_old = orig_mod.top_k_top_p_filtering(logits, top_k=10, top_p=0.8)
    y_new = top_k_top_p_filtering(logits, top_k=10, top_p=0.8)
    assert torch.equal(torch.isinf(y_old), torch.isinf(y_new))
    finite = torch.isfinite(y_old)
    assert torch.allclose(y_new[finite], y_old[finite], atol=1e-6)
