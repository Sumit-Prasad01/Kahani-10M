from __future__ import annotations

from pathlib import Path

import torch

from tinyllm.config import load_model_config, load_train_config
from tinyllm.model import TinyLLM
from tinyllm.train.loop import _collect_moe_loads_per_layer, _collect_moe_stats

ROOT = Path(__file__).resolve().parents[1]


def test_moe_config_matches_dense_active_params() -> None:
    dense_cfg = load_model_config(ROOT / "configs" / "model_10m.yaml")
    _, moe_cfg = load_train_config(ROOT / "configs" / "pretrain_moe.yaml")

    dense_model = TinyLLM(dense_cfg)
    moe_model = TinyLLM(moe_cfg)

    dense_active = dense_model.count_active_parameters()
    moe_active = moe_model.count_active_parameters()
    moe_total = moe_model.count_parameters(unique_only=True)

    assert dense_active == 9_999_680
    assert moe_active == 10_009_952
    assert moe_total == 26_230_112
    assert abs(moe_active - dense_active) / dense_active < 0.01

    idx = torch.randint(0, moe_cfg.vocab_size, (2, 8))
    logits, loss, _, aux = moe_model(idx, targets=idx)
    assert logits.shape == (2, 8, moe_cfg.vocab_size)
    assert loss is not None and torch.isfinite(loss)
    assert aux is not None and torch.isfinite(aux)

    per_layer = _collect_moe_loads_per_layer(moe_model)
    assert len(per_layer) == moe_cfg.n_layers
    assert len(per_layer[0]) == moe_cfg.moe_n_experts

    stats = _collect_moe_stats(moe_model)
    assert "moe_load_min" in stats and "moe_load_max" in stats
    assert all(f"moe_exp{e}_load_mean" in stats for e in range(moe_cfg.moe_n_experts))
