from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tinyllm.data.preferences import rule_based_story_score
from tinyllm.data.tinystories_instruct import InstructExample
from tinyllm.infer import generate
from tinyllm.model import TinyLLM
from tinyllm.model.moe import HybridFFN, MoE
from tinyllm.tokenizer import BPETokenizer

from .reward import RewardModel


def configure_moe_for_rl(lm: TinyLLM) -> int:
    """Disable stochastic/non-stationary MoE routing for exact eval/train logprob parity.

    RL computes `ref` and `old` logprobs in `.eval()` (dropless, zero jitter, frozen bias).
    Leaving `router_jitter`, `balance_bias_rate`, or `capacity_factor` active during `.train()`
    causes token dropping and hard expert flips, spiking `clip_fraction` and `k3_kl`.
    """
    n_updated = 0
    for blk in lm.blocks:
        ffn = blk.ffn
        moe = ffn if isinstance(ffn, MoE) else ffn.moe if isinstance(ffn, HybridFFN) else None
        if moe is None:
            continue
        moe.gate.router_jitter = 0.0
        moe.gate.balance_bias_rate = 0.0
        moe.capacity_factor = None
        n_updated += 1
    return n_updated


def k3_kl(logp_pi: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """Schulman k3 unbiased non-negative estimator of KL(pi || ref)."""
    log_ratio = torch.clamp(logp_ref - logp_pi, min=-20.0, max=20.0)
    return torch.exp(log_ratio) - log_ratio - 1.0


def gather_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logp = F.log_softmax(logits.float(), dim=-1)
    return logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def token_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Exact categorical entropy -(p * log p).sum(-1) over vocab dimension."""
    logp = F.log_softmax(logits.float(), dim=-1)
    probs = torch.exp(logp)
    return -(probs * logp).sum(dim=-1)


def build_action_mask(
    seq_ids: list[int],
    boundary: int,
    eos_id: int,
    seq_len: int,
) -> list[bool]:
    """Boolean mask over token positions `[0..seq_len-1]` marking active response tokens.

    Includes the first EOS token as a valid action, and masks EVERYTHING after it.
    """
    mask = [False] * seq_len
    end = min(len(seq_ids), seq_len)
    for pos in range(boundary, end):
        mask[pos] = True
        if seq_ids[pos] == eos_id:
            break
    return mask


@torch.no_grad()
def generate_rollouts(
    policy_lm: TinyLLM,
    tokenizer: BPETokenizer,
    examples: list[InstructExample],
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    device: torch.device,
    completions_per_prompt: int = 1,
) -> list[dict]:
    """Generate completions under no_grad with strict EOS truncation."""
    was_training = policy_lm.training
    policy_lm.eval()
    rollouts: list[dict] = []
    max_prompt_len = max(1, policy_lm.block_size - max_new_tokens)

    try:
        for pid, ex in enumerate(examples):
            p_ids = tokenizer.encode(ex.prompt)
            prefix = [tokenizer.user_id] + p_ids + [tokenizer.assistant_id]
            prefix = prefix[-max_prompt_len:]
            idx = torch.tensor([prefix], dtype=torch.long, device=device)

            for _ in range(completions_per_prompt):
                out = generate(
                    policy_lm,
                    idx,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    eos_id=tokenizer.eos_id,
                    use_kv_cache=True,
                )
                full_ids = out[0].tolist()
                resp_ids = full_ids[len(prefix) :]
                ended_eos = False
                if tokenizer.eos_id in resp_ids:
                    cut = resp_ids.index(tokenizer.eos_id)
                    # Keep the EOS token inside full_ids so the policy learns to stop,
                    # but strip it before decoding text for RM/rule scoring.
                    resp_ids_text = resp_ids[:cut]
                    full_ids = prefix + resp_ids[: cut + 1]
                    ended_eos = True
                else:
                    resp_ids_text = resp_ids

                resp_text = tokenizer.decode(resp_ids_text)
                rule_info = rule_based_story_score(resp_text, ex.words)
                rollouts.append(
                    {
                        "prompt_idx": pid,
                        "prompt": ex.prompt,
                        "words": ex.words,
                        "full_ids": full_ids[: policy_lm.block_size],
                        "boundary": len(prefix),
                        "response_text": resp_text,
                        "response_tokens": len(resp_ids_text),
                        "ended_eos": ended_eos,
                        "rule_score": float(rule_info["total"]),
                        "word_score": float(rule_info["word_score"]),
                        "rep3": float(rule_info["rep3"]),
                    }
                )
    finally:
        if was_training:
            policy_lm.train()
    return rollouts


def pad_trajectories(
    rollouts: list[dict],
    pad_id: int,
    eos_id: int,
    context_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad trajectories and return `(seq, act_mask)` where `act_mask` aligns to `seq[:, 1:]`."""
    max_len = min(context_len, max(len(r["full_ids"]) for r in rollouts))
    max_len = max(2, max_len)
    batch = len(rollouts)
    seq = torch.full((batch, max_len), pad_id, dtype=torch.long, device=device)
    token_mask = torch.zeros((batch, max_len), dtype=torch.bool, device=device)

    for i, r in enumerate(rollouts):
        ids = r["full_ids"][:max_len]
        L = len(ids)
        seq[i, :L] = torch.tensor(ids, dtype=torch.long, device=device)
        m = build_action_mask(ids, boundary=int(r["boundary"]), eos_id=eos_id, seq_len=max_len)
        token_mask[i] = torch.tensor(m, dtype=torch.bool, device=device)

    # Shifted labels align to `seq[:, 1:]`.
    return seq, token_mask[:, 1:]


@torch.no_grad()
def score_rollouts_with_rm(
    rm_cpu: RewardModel,
    tokenizer: BPETokenizer,
    rollouts: list[dict],
    device: torch.device,
    use_bf16: bool = True,
) -> list[float]:
    """Swap RM onto GPU, score EOS-stripped responses, then move RM back to CPU."""
    rm_cpu.to(device).eval()
    scores: list[float] = []
    amp_enabled = use_bf16 and device.type == "cuda"
    try:
        for r in rollouts:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                s = rm_cpu.score_text(tokenizer, r["prompt"], r["response_text"], device)
            scores.append(float(s))
    finally:
        rm_cpu.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return scores


@torch.no_grad()
def compute_model_logprobs(
    lm: nn.Module,
    seq: torch.Tensor,
    use_bf16: bool = True,
) -> torch.Tensor:
    device = seq.device
    amp_enabled = use_bf16 and device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        logits, _, _, _ = lm(seq, include_aux_loss=False)
    return gather_logprobs(logits[:, :-1, :], seq[:, 1:])


@torch.no_grad()
def compute_ref_logprobs_swapped(
    ref_cpu: TinyLLM,
    seq: torch.Tensor,
    device: torch.device,
    use_bf16: bool = True,
    chunk_size: int = 8,
) -> torch.Tensor:
    """Temporarily move frozen ref LM to GPU in chunks, then return it to CPU."""
    ref_cpu.to(device).eval()
    chunks: list[torch.Tensor] = []
    try:
        for start in range(0, seq.size(0), chunk_size):
            chunks.append(compute_model_logprobs(ref_cpu, seq[start : start + chunk_size], use_bf16))
        return torch.cat(chunks, dim=0)
    finally:
        ref_cpu.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
