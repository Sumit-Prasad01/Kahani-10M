from __future__ import annotations

import random
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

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

_logger = get_logger("posttrain.grpo")


def compute_group_advantages(
    rewards: torch.Tensor,
    prompt_ids: list[int],
    normalize_by_std: bool = False,
) -> tuple[torch.Tensor, float]:
    """GRPO group-relative baseline: advantage = reward - group_mean per prompt.

    Returns `(trajectory_advantages, mean_group_std)`.
    Zero-variance groups receive exact 0 advantage (no NaN/division error).
    """
    adv = torch.zeros_like(rewards)
    groups: dict[int, list[int]] = {}
    for idx, pid in enumerate(prompt_ids):
        groups.setdefault(pid, []).append(idx)

    stds: list[float] = []
    for idxs in groups.values():
        g_idx = torch.tensor(idxs, dtype=torch.long, device=rewards.device)
        g_r = rewards[g_idx]
        mean = g_r.mean()
        std = g_r.std(unbiased=False)
        stds.append(float(std.item()))
        centered = g_r - mean
        if normalize_by_std:
            if float(std.item()) > 1e-6:
                centered = centered / std
            else:
                centered = torch.zeros_like(centered)
        adv[g_idx] = centered

    mean_std = float(np.mean(stds)) if stds else 0.0
    return adv, mean_std


@dataclass
class GRPOLossStats:
    total_loss: torch.Tensor
    policy_loss: torch.Tensor
    kl_ref: torch.Tensor
    entropy: torch.Tensor
    approx_kl: torch.Tensor
    clip_fraction: torch.Tensor


def grpo_step_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    adv: torch.Tensor,
    entropy_vals: torch.Tensor,
    clip_ratio: float = 0.2,
    kl_coef: float = 0.05,
    ent_coef: float = 0.0,
) -> GRPOLossStats:
    """Policy-only clipped PPO objective with explicit non-negative k3 KL(pi || ref)."""
    ratio = torch.exp(torch.clamp(new_logp - old_logp, min=-20.0, max=20.0))
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * adv
    policy_loss = -torch.mean(torch.min(unclipped, clipped))
    kl_ref = k3_kl(new_logp, ref_logp).mean()
    entropy = entropy_vals.mean()
    approx_kl = k3_kl(new_logp, old_logp).mean()
    clip_fraction = ((ratio - 1.0).abs() > clip_ratio).float().mean()
    total_loss = policy_loss + kl_coef * kl_ref - ent_coef * entropy
    return GRPOLossStats(total_loss, policy_loss, kl_ref, entropy, approx_kl, clip_fraction)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_grpo(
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

    # GRPO uses NO value head — pure TinyLLM policy only.
    policy = TinyLLM(model_cfg).to(device)
    policy.load_state_dict(sft_ckpt["model"], strict=True)
    n_moe = configure_moe_for_rl(policy)
    if n_moe:
        _logger.info("Configured %d MoE layers for deterministic dropless RL routing.", n_moe)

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
    group_size = int(cfg["group_size"])
    max_new_tokens = int(cfg["max_new_tokens"])
    temperature = float(cfg["temperature"])
    top_k = cfg.get("top_k")
    top_p = cfg.get("top_p")
    grpo_epochs = int(cfg["grpo_epochs"])
    minibatch_size = int(cfg["minibatch_size"])
    kl_coef = float(cfg["kl_coef"])
    clip_ratio = float(cfg["clip_ratio"])
    ent_coef = float(cfg["ent_coef"])
    grad_clip = float(cfg["grad_clip"])
    normalize_by_std = bool(cfg.get("normalize_by_std", False))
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
        experiment="grpo",
        tracking_uri=str(cfg["tracking_uri"]),
        run_name=run_name,
    )
    run_id = tracker.start(
        config={"grpo": cfg, "model": model_cfg.to_dict(), "rm_run_id": rm_run_id},
        tokenizer_sha256=tokenizer.sha256,
        seed=seed,
        param_count=policy.count_parameters(unique_only=True),
        active_param_count=policy.count_active_parameters(),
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

            # Phase A: Sample k completions per prompt (no_grad).
            rollouts = generate_rollouts(
                policy_lm=policy,
                tokenizer=tokenizer,
                examples=batch_examples,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                device=device,
                completions_per_prompt=group_size,
            )
            total_gen_tokens += sum(int(r["response_tokens"]) for r in rollouts)
            rm_raw = score_rollouts_with_rm(rm_cpu, tokenizer, rollouts, device, use_bf16=use_bf16)
            rm_t = torch.tensor(rm_raw, dtype=torch.float32, device=device)

            # Group-relative baseline broadcast equally to ALL completion tokens (no 0.95^T decay!).
            prompt_ids = [int(r["prompt_idx"]) for r in rollouts]
            traj_adv, group_std_mean = compute_group_advantages(
                rm_t, prompt_ids, normalize_by_std=normalize_by_std
            )

            seq, act_mask = pad_trajectories(
                rollouts,
                pad_id=tokenizer.pad_id,
                eos_id=tokenizer.eos_id,
                context_len=model_cfg.context_len,
                device=device,
            )
            token_adv = traj_adv.unsqueeze(1).expand_as(act_mask.float()) * act_mask.float()

            # Phase B: Frozen ref logprobs (swapped onto GPU).
            ref_lp = compute_ref_logprobs_swapped(ref_cpu, seq, device, use_bf16=use_bf16)

            # Phase C: Snapshot old policy logprobs (no_grad).
            policy.eval()
            with torch.no_grad():
                old_parts = []
                for start in range(0, seq.size(0), minibatch_size):
                    with torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        logits_o, _, _, _ = policy(
                            seq[start : start + minibatch_size], include_aux_loss=False
                        )
                    old_parts.append(
                        gather_logprobs(logits_o[:, :-1, :], seq[start : start + minibatch_size, 1:])
                    )
                old_lp = torch.cat(old_parts, dim=0)

            # Phase D: Policy-only GRPO updates with explicit k3 KL(pi || ref).
            policy.train()
            p_losses, kl_refs, ents, approx_kls, clips = [], [], [], [], []
            n_traj = seq.size(0)
            for _ in range(grpo_epochs):
                perm = torch.randperm(n_traj, device=device)
                for start in range(0, n_traj, minibatch_size):
                    mb = perm[start : start + minibatch_size]
                    mb_mask = act_mask[mb]
                    if not bool(mb_mask.any().item()):
                        continue
                    with torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        logits_n, _, _, aux_loss = policy(seq[mb], include_aux_loss=False)
                    new_lp_all = gather_logprobs(logits_n[:, :-1, :], seq[mb, 1:])
                    ent_all = token_entropy(logits_n[:, :-1, :])
                    stats = grpo_step_loss(
                        new_logp=new_lp_all[mb_mask],
                        old_logp=old_lp[mb][mb_mask],
                        ref_logp=ref_lp[mb][mb_mask],
                        adv=token_adv[mb][mb_mask],
                        entropy_vals=ent_all[mb_mask],
                        clip_ratio=clip_ratio,
                        kl_coef=kl_coef,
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
                    kl_refs.append(float(stats.kl_ref.item()))
                    ents.append(float(stats.entropy.item()))
                    approx_kls.append(float(stats.approx_kl.item()))
                    clips.append(float(stats.clip_fraction.item()))

            mean_rule = float(np.mean([r["rule_score"] for r in rollouts]))
            mean_word = float(np.mean([r["word_score"] for r in rollouts]))
            mean_rm = float(np.mean(rm_raw))
            mean_rep3 = float(np.mean([r["rep3"] for r in rollouts]))
            mean_len = float(np.mean([r["response_tokens"] for r in rollouts]))
            mean_kl_ref = float(np.mean(kl_refs)) if kl_refs else 0.0
            vram_mb = (
                torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
            )
            metrics = {
                "reward_rule": mean_rule,
                "word_inclusion": mean_word,
                "reward_rm": mean_rm,
                "group_reward_std": group_std_mean,
                "avg_response_tokens": mean_len,
                "kl_ref": mean_kl_ref,
                "policy_loss": float(np.mean(p_losses)) if p_losses else 0.0,
                "entropy": float(np.mean(ents)) if ents else 0.0,
                "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
                "clip_fraction": float(np.mean(clips)) if clips else 0.0,
                "rep3": mean_rep3,
                "peak_vram_mb": vram_mb,
                "gen_tokens_total": float(total_gen_tokens),
            }
            tracker.log_metrics(metrics, step=update)
            _logger.info(
                "upd %3d/%d | rule %.3f words %.3f rm %+.3f gstd %.2f len %.0f | kl_ref %.4f ent %.2f clip %.2f | vram %.0f MiB",
                update,
                total_updates,
                mean_rule,
                mean_word,
                mean_rm,
                group_std_mean,
                mean_len,
                mean_kl_ref,
                metrics["entropy"],
                metrics["clip_fraction"],
                vram_mb,
            )

            if mean_rule > best_rule_score:
                best_rule_score = mean_rule
                save_checkpoint_atomic(
                    best_ckpt,
                    model=policy,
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
                    model=policy,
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
            "Done GRPO: updates=%d | gen_tokens=%d | elapsed=%.1fs | peak_vram=%.0f MiB | best_rule=%.4f",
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
        _logger.exception("GRPO run failed")
        tracker.end(status="FAILED")
        raise
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        close_run_logging()
