from __future__ import annotations

from pathlib import Path

from tinyllm.config import load_model_config
from tinyllm.model import TinyLLM

ROOT = Path(__file__).resolve().parents[1]


def test_main_10m_exact_param_count_and_tying() -> None:
    cfg = load_model_config(ROOT / "configs" / "model_10m.yaml")
    model = TinyLLM(cfg)

    assert model.head.weight.data_ptr() == model.tok_emb.weight.data_ptr()
    assert model.count_parameters(unique_only=True) == 9_999_680
    assert model.count_active_parameters() == 9_999_680
    assert model.ln_f.weight.numel() == cfg.d_model
