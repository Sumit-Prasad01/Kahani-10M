from __future__ import annotations

import math

import torch

from tinyllm.train import WarmupCosineLR


def test_warmup_cosine_decay_to_ten_percent_and_resume() -> None:
    param = torch.nn.Parameter(torch.zeros(4))
    opt = torch.optim.AdamW([param], lr=6e-4)
    sched = WarmupCosineLR(opt, warmup_steps=5, total_steps=55, base_lr=6e-4, min_lr_ratio=0.1)

    lrs = [sched.step() for _ in range(55)]
    assert math.isclose(lrs[0], 6e-4 / 5, rel_tol=1e-6)
    assert math.isclose(lrs[4], 6e-4, rel_tol=1e-6)
    assert math.isclose(lrs[-1], 6e-5, rel_tol=1e-6)
    assert all(lrs[i] < lrs[i + 1] for i in range(4))
    assert all(lrs[i] >= lrs[i + 1] for i in range(4, 54))

    # Save/restore mid-decay must continue the exact same LR curve.
    opt_a = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(4))], lr=6e-4)
    sch_a = WarmupCosineLR(opt_a, warmup_steps=5, total_steps=55, base_lr=6e-4, min_lr_ratio=0.1)
    for _ in range(20):
        sch_a.step()
    state = sch_a.state_dict()

    opt_b = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(4))], lr=0.0)
    sch_b = WarmupCosineLR(opt_b, warmup_steps=1, total_steps=2, base_lr=1.0, min_lr_ratio=0.5)
    sch_b.load_state_dict(state)

    for _ in range(15):
        assert math.isclose(sch_a.step(), sch_b.step(), rel_tol=1e-12)
