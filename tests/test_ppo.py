from __future__ import annotations

import torch

from tinyllm.config import ModelConfig
from tinyllm.posttrain import (
    PolicyWithValue,
    build_action_mask,
    compute_gae_returns,
    k3_kl,
    ppo_step_loss,
    token_entropy,
)


def test_policy_value_head_uses_hidden_dim() -> None:
    cfg = ModelConfig(vocab_size=128, d_model=32, n_layers=1, n_heads=2, d_ff=64, context_len=16)
    pol = PolicyWithValue(cfg)
    assert pol.val_head.in_features == cfg.d_model
    x = torch.randint(0, 128, (2, 10))
    logits, values, _ = pol(x)
    assert logits.shape == (2, 10, 128)
    assert values.shape == (2, 10)


def test_action_mask_includes_eos_and_masks_after_eos() -> None:
    # boundary=3, eos=257 at pos 5 -> positions 3, 4, 5 active; 6, 7 masked.
    seq = [258, 10, 259, 20, 21, 257, 99, 98]
    mask = build_action_mask(seq, boundary=3, eos_id=257, seq_len=8)
    assert mask == [False, False, False, True, True, True, False, False]


def test_gae_propagates_terminal_reward_to_earlier_tokens() -> None:
    token_rewards = torch.tensor([[0.0, 0.0, 1.0, 0.0]])
    values = torch.zeros(1, 4)
    act_mask = torch.tensor([[True, True, True, False]])
    adv, ret = compute_gae_returns(token_rewards, values, act_mask, gamma=1.0, lam=0.95)
    assert adv[0, 2].item() == 1.0
    assert abs(adv[0, 1].item() - 0.95) < 1e-5
    assert abs(adv[0, 0].item() - (0.95**2)) < 1e-5
    assert adv[0, 3].item() == 0.0
    assert torch.allclose(ret, adv)


def test_k3_kl_entropy_and_clip_fraction() -> None:
    old_lp = torch.tensor([0.0, -0.5, -1.0, -0.2])
    new_lp = torch.tensor([0.5, -0.5, -1.8, -0.1])  # ratios: 1.65, 1.0, 0.45, 1.11
    kl = k3_kl(new_lp, old_lp)
    assert bool((kl >= -1e-6).all())
    assert torch.allclose(k3_kl(old_lp, old_lp), torch.zeros_like(old_lp), atol=1e-6)

    logits = torch.randn(4, 16)
    ent = token_entropy(logits)
    assert bool((ent >= 0.0).all())

    stats = ppo_step_loss(
        new_logp=new_lp,
        old_logp=old_lp,
        adv=torch.ones(4),
        new_values=torch.zeros(4),
        returns=torch.ones(4),
        entropy_vals=ent,
        clip_ratio=0.2,
    )
    assert torch.isfinite(stats.total_loss)
    # 2 of 4 ratios (1.65 and 0.45) are outside [0.8, 1.2].
    assert abs(stats.clip_fraction.item() - 0.5) < 1e-6
