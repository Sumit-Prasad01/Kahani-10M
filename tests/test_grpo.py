from __future__ import annotations

import torch

from tinyllm.config import ModelConfig
from tinyllm.model import TinyLLM
from tinyllm.posttrain import compute_group_advantages, grpo_step_loss
from tinyllm.posttrain.rollout import configure_moe_for_rl, gather_logprobs, k3_kl


def test_group_advantages_center_per_prompt_and_handle_zero_variance() -> None:
    rewards = torch.tensor([1.0, 3.0, 2.0, 4.0, 5.0, 5.0, 5.0, 5.0])
    prompt_ids = [0, 0, 0, 0, 1, 1, 1, 1]

    adv, mean_std = compute_group_advantages(rewards, prompt_ids, normalize_by_std=False)
    # Prompt 0 mean = 2.5; Prompt 1 mean = 5.0 (all tied -> exact 0).
    assert torch.allclose(adv[:4], torch.tensor([-1.5, 0.5, -0.5, 1.5]), atol=1e-6)
    assert torch.allclose(adv[:4].sum(), torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(adv[4:], torch.zeros(4), atol=1e-6)
    assert mean_std > 0.0

    # With std normalization, zero-variance group stays exact 0 (no NaN).
    adv_norm, _ = compute_group_advantages(rewards, prompt_ids, normalize_by_std=True)
    assert torch.isfinite(adv_norm).all()
    assert torch.allclose(adv_norm[4:], torch.zeros(4), atol=1e-6)


def test_grpo_loss_uses_nonnegative_k3_kl_and_clip_fraction() -> None:
    old_lp = torch.tensor([0.0, -0.5, -1.0, -0.2])
    new_lp = torch.tensor([0.5, -0.5, -1.8, -0.1])
    ref_lp = torch.tensor([-0.1, -0.6, -1.2, -0.2])
    ent = torch.tensor([1.0, 1.1, 0.9, 1.2])
    adv = torch.tensor([1.0, -0.5, 0.5, -1.0])

    out = grpo_step_loss(
        new_logp=new_lp,
        old_logp=old_lp,
        ref_logp=ref_lp,
        adv=adv,
        entropy_vals=ent,
        clip_ratio=0.2,
        kl_coef=0.10,
    )
    assert torch.isfinite(out.total_loss)
    assert out.kl_ref.item() >= 0.0
    assert out.approx_kl.item() >= 0.0
    assert abs(out.clip_fraction.item() - 0.5) < 1e-6


def test_configure_moe_for_rl_eliminates_eval_train_kl_spike() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=4,
        d_ff=64,
        context_len=16,
        dropout=0.0,
        mlp="moe",
        moe_n_experts=4,
        moe_top_k=1,
        moe_router_jitter=0.05,
        moe_balance_bias_rate=0.05,
        moe_capacity_factor=1.25,
    )
    model = TinyLLM(cfg)
    x = torch.randint(0, 64, (4, 16))

    model.eval()
    with torch.no_grad():
        logits_e, _, _, _ = model(x, include_aux_loss=False)
    lp_eval = gather_logprobs(logits_e[:, :-1, :], x[:, 1:])

    n_updated = configure_moe_for_rl(model)
    assert n_updated == 2

    model.train()
    with torch.no_grad():
        logits_t, _, _, _ = model(x, include_aux_loss=False)
    lp_train = gather_logprobs(logits_t[:, :-1, :], x[:, 1:])

    assert torch.allclose(lp_train, lp_eval, atol=1e-6)
    assert float(k3_kl(lp_train, lp_eval).max().item()) < 1e-6
