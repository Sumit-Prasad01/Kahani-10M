from __future__ import annotations

import json
import math
import random
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tinyllm.config import ModelConfig
from tinyllm.data.tinystories_instruct import read_jsonl
from tinyllm.model import TinyLLM
from tinyllm.tokenizer import BPETokenizer
from tinyllm.tracking import MLflowTracker, close_run_logging, configure_run_logging, get_logger
from tinyllm.train import build_optimizer, save_checkpoint_atomic

from .reward import RewardModel
from .rollout import (
    compute_ref_logprobs_swapped,
    configure_moe_for_rl,
    gather_logprobs,
    generate_rollouts,
    k3_kl,
    pad_trajectories,
    score_rollouts_with_rm,
    token_entropy,
)

_logger = get_logger("posttrain.ppo")


class PolicyWithValue(nn.Module):
    """Policy = SFT TinyLLM + hidden-state value head (d_model -> 1)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg
        self.block_size = cfg.context_len
        self.lm = TinyLLM(cfg)
        self.val_head = nn.Linear(cfg.d_model, 1, bias=False)
        nn.init.normal_(self.val_head.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        hidden, _, aux_loss = self.lm.forward_hidden(idx)
        logits = self.lm.head(hidden)
        values = self.val_head(hidden).squeeze(-1)  # (B, T)
        return logits, values, aux_loss


def compute_gae_returns(
    token_rewards: torch.Tensor,
    values: torch.Tensor,
    act_mask: torch.Tensor,
    gamma: float = 1.0,
    lam: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token GAE advantages & returns strictly over active response tokens.

    Propagates terminal reward backwards through the full response trajectory.
    """
    batch, seq_len = token_rewards.shape
    advantages = torch.zeros_like(token_rewards)
    for i in range(batch):
        last_gae = 0.0
        next_val = 0.0
        for t in range(seq_len - 1, -1, -1):
            if not bool(act_mask[i, t].item()):
                continue
            delta = float(token_rewards[i, t].item()) + gamma * next_val - float(values[i, t].item())
            last_gae = delta + gamma * lam * last_gae
            advantages[i, t] = last_gae
            next_val = float(values[i, t].item())
    returns = advantages + values
    return advantages, returns


@dataclass
class PPOLossStats:
    total_loss: torch.Tensor
    policy_loss: torch.Tensor
    value_loss: torch.Tensor
    entropy: torch.Tensor
    approx_kl: torch.Tensor
    clip_fraction: torch.Tensor


def ppo_step_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    adv: torch.Tensor,
    new_values: torch.Tensor,
    returns: torch.Tensor,
    entropy_vals: torch.Tensor,
    clip_ratio: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.0,
) -> PPOLossStats:
    ratio = torch.exp(torch.clamp(new_logp - old_logp, min=-20.0, max=20.0))
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * adv
    policy_loss = -torch.mean(torch.min(unclipped, clipped))
    value_loss = F.mse_loss(new_values, returns)
    entropy = entropy_vals.mean()
    approx_kl = k3_kl(new_logp, old_logp).mean()
    clip_fraction = ((ratio - 1.0).abs() > clip_ratio).float().mean()
    total_loss = policy_loss + vf_coef * value_loss - ent_coef * entropy
    return PPOLossStats(total_loss, policy_loss, value_loss, entropy, approx_kl, clip_fraction)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_ppo(
    cfg: dict[str, Any],
    total_updates_override: int | None = None,
    out_dir_override: str | None = None,
    force_cpu: bool = False,
    config_path: str | None = None,
    logs_dir: str | Path = "logs",
) -> dict[str, Any]:
    run_name = str(cfg["run_name"])
    log_path = configure_run_logging(run_name, logs_dir=logs_dir)
    seed = int(cfg["seed"])
    _set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
    if device.type == "cuda" and cfg.get("tf32", True):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = bool(cfg.get("precision", "bf16") == "bf16" and device.type == "cuda")

    tokenizer = BPETokenizer.load(cfg["tokenizer_dir"])
    assert tokenizer.sha256 is not None

    sft_ckpt = torch.load(cfg["sft_ckpt"], map_location="cpu", weights_only=False)
    if sft_ckpt.get("tokenizer_sha256") != tokenizer.sha256:
        raise ValueError("SFT checkpoint tokenizer sha256 mismatch!")
    model_cfg = ModelConfig(**sft_ckpt["config"])
    sft_run_id = str(sft_ckpt.get("mlflow_run_id", "none"))

    rm_ckpt = torch.load(cfg["rm_ckpt"], map_location="cpu", weights_only=False)
    if rm_ckpt.get("tokenizer_sha256") != tokenizer.sha256:
        raise ValueError("RM checkpoint tokenizer sha256 mismatch!")
    rm_cfg = ModelConfig(**rm_ckpt["config"])
    rm_run_id = str(rm_ckpt.get("mlflow_run_id", "none"))

    policy = PolicyWithValue(model_cfg).to(device)
    policy.lm.load_state_dict(sft_ckpt["model"], strict=True)
    n_moe = configure_moe_for_rl(policy.lm)
    if n_moe:
        _logger.info("Configured %d MoE layers for deterministic dropless RL routing.", n_moe)

    # Keep frozen ref & RM on CPU and swap onto GPU only during their no_grad phase.
    ref_cpu = TinyLLM(model_cfg).eval()
    ref_cpu.load_state_dict(sft_ckpt["model"], strict=True)
    for p in ref_cpu.parameters():
        p.requires_grad_(False)

    rm_cpu = RewardModel(rm_cfg).eval()
    rm_cpu.load_state_dict(rm_ckpt["model"], strict=True)
    for p in rm_cpu.parameters():
        p.requires_grad_(False)

    optimizer = build_optimizer(
        policy,
        lr=float(cfg["lr"]),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        betas=(float(cfg.get("beta1", 0.9)), float(cfg.get("beta2", 0.95))),
        eps=float(cfg.get("eps", 1e-8)),
        use_fused=bool(cfg.get("fused_adamw", True)),
    )

    prompt_pool = read_jsonl(cfg["prompt_jsonl"])
    rng = random.Random(seed)
    rng.shuffle(prompt_pool)

    prompts_per_update = int(cfg["prompts_per_update"])
    max_new_tokens = int(cfg["max_new_tokens"])
    temperature = float(cfg["temperature"])
    top_k = cfg.get("top_k")
    top_p = cfg.get("top_p")
    ppo_epochs = int(cfg["ppo_epochs"])
    minibatch_size = int(cfg["minibatch_size"])
    kl_coef = float(cfg["kl_coef"])
    gamma = float(cfg["gamma"])
    lam = float(cfg["lam"])
    clip_ratio = float(cfg["clip_ratio"])
    vf_coef = float(cfg["vf_coef"])
    ent_coef = float(cfg["ent_coef"])
    grad_clip = float(cfg["grad_clip"])
    save_every = int(cfg["save_every"])
    total_updates = (
        total_updates_override if total_updates_override is not None else int(cfg["total_updates"])
    )
    aux_coef = float(model_cfg.moe_aux_coef)

    out_dir = Path(out_dir_override or cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = out_dir / "last.pt"
    best_ckpt = out_dir / "best.pt"

    tracker = MLflowTracker(
        experiment="ppo",
        tracking_uri=str(cfg["tracking_uri"]),
        run_name=run_name,
    )
    run_id = tracker.start(
        config={"ppo": cfg, "model": model_cfg.to_dict(), "rm_run_id": rm_run_id},
        tokenizer_sha256=tokenizer.sha256,
        seed=seed,
        param_count=policy.lm.count_parameters(unique_only=True),
        active_param_count=policy.lm.count_active_parameters(),
        parent_run_id=sft_run_id,
    )

    save_requested = {"flag": False}

    def _on_sig(_s, _f) -> None:
        save_requested["flag"] = True

    old_int = signal.signal(signal.SIGINT, _on_sig)
    old_term = signal.signal(signal.SIGTERM, _on_sig)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_rule_score = -1.0
    total_gen_tokens = 0
    pool_idx = 0
    start_t = time.perf_counter()

    try:
        for update in range(1, total_updates + 1):
            if save_requested["flag"]:
                break
            if pool_idx + prompts_per_update > len(prompt_pool):
                pool_idx = 0
                rng.shuffle(prompt_pool)
            batch_examples = prompt_pool[pool_idx : pool_idx + prompts_per_update]
            pool_idx += prompts_per_update

            # Phase A: Generate rollouts (no_grad) + score rule metrics separately from RM.
            rollouts = generate_rollouts(
                policy_lm=policy.lm,
                tokenizer=tokenizer,
                examples=batch_examples,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                device=device,
                completions_per_prompt=1,
            )
            total_gen_tokens += sum(int(r["response_tokens"]) for r in rollouts)
            rm_raw = score_rollouts_with_rm(rm_cpu, tokenizer, rollouts, device, use_bf16=use_bf16)
            rm_t = torch.tensor(rm_raw, dtype=torch.float32, device=device)
            rm_norm = ((rm_t - rm_t.mean()) / rm_t.std().clamp_min(1e-6)).clamp(-5.0, 5.0)

            seq, act_mask = pad_trajectories(
                rollouts,
                pad_id=tokenizer.pad_id,
                eos_id=tokenizer.eos_id,
                context_len=model_cfg.context_len,
                device=device,
            )

            # Phase B: Frozen reference logprobs (swapped onto GPU in chunks).
            ref_lp = compute_ref_logprobs_swapped(ref_cpu, seq, device, use_bf16=use_bf16)

            # Phase C: Snapshot old policy logprobs & values (no_grad).
            policy.eval()
            with torch.no_grad():
                old_lp_parts, old_v_parts = [], []
                for start in range(0, seq.size(0), minibatch_size):
                    with torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        logits_o, vals_o, _ = policy(seq[start : start + minibatch_size])
                    old_lp_parts.append(
                        gather_logprobs(logits_o[:, :-1, :], seq[start : start + minibatch_size, 1:])
                    )
                    old_v_parts.append(vals_o[:, :-1].float())
                old_lp = torch.cat(old_lp_parts, dim=0)
                old_vals = torch.cat(old_v_parts, dim=0)

            # Token rewards: per-token KL penalty + normalized RM reward at last active token.
            tok_kl = k3_kl(old_lp, ref_lp)
            token_rewards = -kl_coef * tok_kl * act_mask.float()
            for i in range(seq.size(0)):
                active_pos = torch.nonzero(act_mask[i], as_tuple=False).squeeze(-1)
                if active_pos.numel() > 0:
                    token_rewards[i, active_pos[-1]] += rm_norm[i]

            advantages, returns = compute_gae_returns(
                token_rewards, old_vals, act_mask, gamma=gamma, lam=lam
            )
            act_adv = advantages[act_mask]
            if act_adv.numel() > 1:
                advantages = (advantages - act_adv.mean()) / act_adv.std().clamp_min(1e-6)

            # Phase D: PPO minibatch epochs.
            policy.train()
            p_losses, v_losses, ents, kls, clips = [], [], [], [], []
            n_traj = seq.size(0)
            for _ in range(ppo_epochs):
                perm = torch.randperm(n_traj, device=device)
                for start in range(0, n_traj, minibatch_size):
                    mb = perm[start : start + minibatch_size]
                    mb_mask = act_mask[mb]
                    if not bool(mb_mask.any().item()):
                        continue
                    with torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        logits_n, vals_n, aux_loss = policy(seq[mb])
                    new_lp_all = gather_logprobs(logits_n[:, :-1, :], seq[mb, 1:])
                    ent_all = token_entropy(logits_n[:, :-1, :])
                    stats = ppo_step_loss(
                        new_logp=new_lp_all[mb_mask],
                        old_logp=old_lp[mb][mb_mask],
                        adv=advantages[mb][mb_mask],
                        new_values=vals_n[:, :-1].float()[mb_mask],
                        returns=returns[mb][mb_mask],
                        entropy_vals=ent_all[mb_mask],
                        clip_ratio=clip_ratio,
                        vf_coef=vf_coef,
                        ent_coef=ent_coef,
                    )
                    loss = stats.total_loss
                    if aux_loss is not None:
                        loss = loss + aux_coef * aux_loss

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), grad_clip)
                    optimizer.step()

                    p_losses.append(float(stats.policy_loss.item()))
                    v_losses.append(float(stats.value_loss.item()))
                    ents.append(float(stats.entropy.item()))
                    kls.append(float(stats.approx_kl.item()))
                    clips.append(float(stats.clip_fraction.item()))

            mean_rule = float(np.mean([r["rule_score"] for r in rollouts]))
            mean_word = float(np.mean([r["word_score"] for r in rollouts]))
            mean_rm = float(np.mean(rm_raw))
            mean_kl_ref = float(tok_kl[act_mask].mean().item()) if bool(act_mask.any()) else 0.0
            mean_rep3 = float(np.mean([r["rep3"] for r in rollouts]))
            vram_mb = (
                torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            )
            metrics = {
                "reward_rule": mean_rule,
                "word_inclusion": mean_word,
                "reward_rm": mean_rm,
                "kl_ref": mean_kl_ref,
                "policy_loss": float(np.mean(p_losses)) if p_losses else 0.0,
                "value_loss": float(np.mean(v_losses)) if v_losses else 0.0,
                "entropy": float(np.mean(ents)) if ents else 0.0,
                "approx_kl": float(np.mean(kls)) if kls else 0.0,
                "clip_fraction": float(np.mean(clips)) if clips else 0.0,
                "rep3": mean_rep3,
                "peak_vram_mb": vram_mb,
                "gen_tokens_total": float(total_gen_tokens),
            }
            tracker.log_metrics(metrics, step=update)
            _logger.info(
                "upd %3d/%d | rule %.3f words %.3f rm %+.3f | kl_ref %.4f ent %.2f clip %.2f vloss %.3f | vram %.0f MiB",
                update,
                total_updates,
                mean_rule,
                mean_word,
                mean_rm,
                mean_kl_ref,
                metrics["entropy"],
                metrics["clip_fraction"],
                metrics["value_loss"],
                vram_mb,
            )

            # Save policy.lm weights cleanly as "model" so standard evaluators load directly.
            if mean_rule > best_rule_score:
                best_rule_score = mean_rule
                save_checkpoint_atomic(
                    best_ckpt,
                    model=policy.lm,
                    optimizer=None,
                    scheduler=None,
                    step=update,
                    epoch=0,
                    best_val_loss=best_rule_score,
                    config=model_cfg.to_dict(),
                    tokenizer_sha256=tokenizer.sha256,
                    mlflow_run_id=run_id,
                )
            if update % save_every == 0 or update == total_updates:
                save_checkpoint_atomic(
                    last_ckpt,
                    model=policy.lm,
                    optimizer=None,
                    scheduler=None,
                    step=update,
                    epoch=0,
                    best_val_loss=best_rule_score,
                    config=model_cfg.to_dict(),
                    tokenizer_sha256=tokenizer.sha256,
                    mlflow_run_id=run_id,
                )

        elapsed_s = time.perf_counter() - start_t
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        )
        _logger.info(
            "Done PPO: updates=%d | gen_tokens=%d | elapsed=%.1fs | peak_vram=%.0f MiB | best_rule=%.4f",
            total_updates,
            total_gen_tokens,
            elapsed_s,
            peak_vram_mb,
            best_rule_score,
        )
        if config_path and Path(config_path).exists():
            tracker.log_artifact(config_path)
        if bool(cfg.get("log_best_checkpoint", True)) and best_ckpt.exists():
            tracker.log_artifact(best_ckpt)
        if log_path.exists():
            tracker.log_artifact(log_path, artifact_path="logs")
        tracker.end(status="FINISHED")
        return {
            "run_id": run_id,
            "updates": total_updates,
            "gen_tokens_total": total_gen_tokens,
            "best_rule_score": best_rule_score,
            "peak_vram_mb": peak_vram_mb,
            "elapsed_s": elapsed_s,
        }
    except Exception:
        _logger.exception("PPO run failed")
        tracker.end(status="FAILED")
        raise
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        close_run_logging()
