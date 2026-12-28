from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from tinyllm.config import ModelConfig, load_yaml
from tinyllm.data.tinystories_instruct import read_jsonl
from tinyllm.eval import distinct_token_ratio, is_proper_ending
from tinyllm.model import TinyLLM
from tinyllm.posttrain.reward import RewardModel
from tinyllm.posttrain.rollout import (
    compute_model_logprobs,
    compute_ref_logprobs_swapped,
    generate_rollouts,
    k3_kl,
    pad_trajectories,
    score_rollouts_with_rm,
)
from tinyllm.posttrain.sft import SFTDataset, _eval_response_loss
from tinyllm.tokenizer import BPETokenizer
from tinyllm.tracking import MLflowTracker, close_run_logging, configure_run_logging, get_logger

_logger = get_logger("scripts.eval_rl")


def _load_lm(ckpt_path: str, tokenizer: BPETokenizer, device: torch.device) -> tuple[TinyLLM, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("tokenizer_sha256") != tokenizer.sha256:
        raise ValueError(f"Tokenizer sha256 mismatch for {ckpt_path}")
    cfg = ModelConfig(**ckpt["config"])
    model = TinyLLM(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    return model, ckpt


def _eval_one(
    label: str,
    ckpt_path: str,
    sft_ref_cpu: TinyLLM,
    rm_cpu: RewardModel,
    tokenizer: BPETokenizer,
    val_all,
    val_prompts,
    seeds: list[int],
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    device: torch.device,
    use_bf16: bool,
) -> tuple[dict[str, float], list[dict]]:
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else None
    model, _ = _load_lm(ckpt_path, tokenizer, device)
    val_ds = SFTDataset(val_all, tokenizer=tokenizer, context_len=model.block_size)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    resp_loss = _eval_response_loss(model, val_loader, device, amp_dtype)
    ppl = math.exp(min(resp_loss, 50.0))

    seed_rule, seed_word, seed_rm, seed_kl, seed_rep3, seed_dist, seed_end = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    saved_samples: list[dict] = []

    for seed in seeds:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        rollouts = generate_rollouts(
            policy_lm=model,
            tokenizer=tokenizer,
            examples=val_prompts,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            device=device,
            completions_per_prompt=1,
        )
        rm_scores = score_rollouts_with_rm(rm_cpu, tokenizer, rollouts, device, use_bf16=use_bf16)

        # Measure KL(policy || SFT) on generated completions.
        if label == "sft":
            kl_val = 0.0
        else:
            seq, act_mask = pad_trajectories(
                rollouts, tokenizer.pad_id, tokenizer.eos_id, model.block_size, device
            )
            pol_lp = compute_model_logprobs(model, seq, use_bf16=use_bf16)
            ref_lp = compute_ref_logprobs_swapped(sft_ref_cpu, seq, device, use_bf16=use_bf16)
            kl_val = float(k3_kl(pol_lp, ref_lp)[act_mask].mean().item()) if bool(act_mask.any()) else 0.0

        dist_vals = [
            distinct_token_ratio(tokenizer.encode(r["response_text"])) for r in rollouts
        ]
        end_vals = [
            float(is_proper_ending(r["response_text"], ended_with_eos=bool(r["ended_eos"])))
            for r in rollouts
        ]

        seed_rule.append(float(np.mean([r["rule_score"] for r in rollouts])))
        seed_word.append(float(np.mean([r["word_score"] for r in rollouts])))
        seed_rm.append(float(np.mean(rm_scores)))
        seed_kl.append(kl_val)
        seed_rep3.append(float(np.mean([r["rep3"] for r in rollouts])))
        seed_dist.append(float(np.mean(dist_vals)))
        seed_end.append(float(np.mean(end_vals)))

        if seed == seeds[0]:
            for r, rms in zip(rollouts[:6], rm_scores[:6]):
                saved_samples.append({**r, "rm_score": rms})

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    def _ms(xs: list[float]) -> tuple[float, float]:
        return float(np.mean(xs)), (float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0)

    rm_m, rm_s = _ms(seed_rm)
    rl_m, rl_s = _ms(seed_rule)
    wi_m, wi_s = _ms(seed_word)
    kl_m, _ = _ms(seed_kl)
    r3_m, _ = _ms(seed_rep3)
    dt_m, _ = _ms(seed_dist)
    en_m, _ = _ms(seed_end)
    return (
        {
            "rule_score_mean": rl_m,
            "rule_score_std": rl_s,
            "word_inclusion_mean": wi_m,
            "word_inclusion_std": wi_s,
            "rm_score_mean": rm_m,
            "rm_score_std": rm_s,
            "kl_to_sft": kl_m,
            "rep3_mean": r3_m,
            "distinct_mean": dt_m,
            "proper_ending_mean": en_m,
            "val_response_loss": resp_loss,
            "val_perplexity": ppl,
        },
        saved_samples,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SFT vs PPO (and/or GRPO) on held-out val prompts.")
    parser.add_argument("--stage", type=str, default="ppo")
    parser.add_argument("--sft-ckpt", type=str, default="runs/sft_curriculum/best.pt")
    parser.add_argument("--ppo-ckpt", type=str, default=None)
    parser.add_argument("--ppo-label", type=str, default="ppo")
    parser.add_argument("--grpo-ckpt", type=str, default=None)
    parser.add_argument("--grpo-label", type=str, default="grpo")
    parser.add_argument("--rm-ckpt", type=str, default="runs/reward_margin/best.pt")
    parser.add_argument("--val-jsonl", type=str, default="data/sft/val.jsonl")
    parser.add_argument("--eval-config", type=str, default="configs/eval.yaml")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--num-prompts", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--out-report", type=str, default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    log_path = configure_run_logging(f"eval_rl_{args.stage}")
    try:
        eval_cfg = load_yaml(args.eval_config)
        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        use_bf16 = bool(eval_cfg.get("use_bf16", True) and device.type == "cuda")
        tokenizer = BPETokenizer.load(args.tokenizer_dir)
        val_all = read_jsonl(args.val_jsonl)
        val_prompts = val_all[: args.num_prompts]
        seeds = list(eval_cfg["seeds"])
        samp = eval_cfg["sampling"]

        sft_ckpt_data = torch.load(args.sft_ckpt, map_location="cpu", weights_only=False)
        sft_ref_cpu = TinyLLM(ModelConfig(**sft_ckpt_data["config"])).eval()
        sft_ref_cpu.load_state_dict(sft_ckpt_data["model"], strict=True)

        rm_ckpt_data = torch.load(args.rm_ckpt, map_location="cpu", weights_only=False)
        rm_cpu = RewardModel(ModelConfig(**rm_ckpt_data["config"])).eval()
        rm_cpu.load_state_dict(rm_ckpt_data["model"], strict=True)

        targets: list[tuple[str, str]] = [("sft", args.sft_ckpt)]
        if args.ppo_ckpt and Path(args.ppo_ckpt).exists():
            targets.append((args.ppo_label, args.ppo_ckpt))
        if args.grpo_ckpt and Path(args.grpo_ckpt).exists():
            targets.append((args.grpo_label, args.grpo_ckpt))

        results: dict[str, dict[str, float]] = {}
        samples_map: dict[str, list[dict]] = {}
        for lbl, path in targets:
            _logger.info("Evaluating %s (%s)...", lbl, path)
            m, s = _eval_one(
                lbl,
                path,
                sft_ref_cpu,
                rm_cpu,
                tokenizer,
                val_all,
                val_prompts,
                seeds,
                args.max_new_tokens,
                float(samp["temperature"]),
                samp["top_k"],
                samp["top_p"],
                device,
                use_bf16,
            )
            results[lbl] = m
            samples_map[lbl] = s

        sft_ppl = results["sft"]["val_perplexity"]
        for lbl in results:
            results[lbl]["ppl_drift_vs_sft"] = results[lbl]["val_perplexity"] - sft_ppl

        labels = [t[0] for t in targets]
        metric_keys = [
            "rule_score_mean",
            "rule_score_std",
            "word_inclusion_mean",
            "word_inclusion_std",
            "rm_score_mean",
            "rm_score_std",
            "kl_to_sft",
            "rep3_mean",
            "distinct_mean",
            "proper_ending_mean",
            "val_perplexity",
            "ppl_drift_vs_sft",
        ]
        lines = [
            f"# RL Evaluation Report — {args.stage} (Held-Out Val Prompts)",
            "",
            f"- Prompts: `{len(val_prompts)}` × `{len(seeds)}` seeds `{seeds}` (`max_new_tokens={args.max_new_tokens}`)",
            f"- Reward model: `{args.rm_ckpt}` (EOS stripped before scoring; rule score computed separately)",
            "",
            "| Metric | " + " | ".join(labels) + " |",
            "|---|" + "---|" * len(labels),
        ]
        for key in metric_keys:
            vals = " | ".join(f"{results[lbl][key]:.4f}" for lbl in labels)
            lines.append(f"| `{key}` | {vals} |")

        flags: list[str] = []
        for lbl in labels:
            if lbl == "sft":
                continue
            rm_up = results[lbl]["rm_score_mean"] > results["sft"]["rm_score_mean"] + 0.1
            rule_down = results[lbl]["rule_score_mean"] < results["sft"]["rule_score_mean"] - 0.01
            dist_down = results[lbl]["distinct_mean"] < results["sft"]["distinct_mean"] - 0.05
            ppl_up = results[lbl]["ppl_drift_vs_sft"] > 0.5
            if rm_up and (rule_down or dist_down or ppl_up):
                flags.append(
                    f"WARNING ({lbl}): possible reward hacking — RM rose while rule/diversity/perplexity degraded!"
                )
        if flags:
            lines.extend(["", "## Reward-Hacking Check", ""] + [f"- {f}" for f in flags])
        else:
            lines.extend(["", "## Reward-Hacking Check", "", "- No reward-hacking warning triggered."])

        lines.extend(["", "## Side-by-Side Samples (First 6 Prompts, Seed 101)", ""])
        for i in range(min(6, len(val_prompts))):
            ex = val_prompts[i]
            lines.append(f"### Prompt {i + 1}: required words = `{ex.words}`")
            for lbl in labels:
                s = samples_map[lbl][i]
                text = s["response_text"].strip().replace("\n", " ")
                lines.append(
                    f"- **{lbl}** (rule={s['rule_score']:.2f}, words={s['word_score']:.2f}, "
                    f"rm={s['rm_score']:+.2f}, rep3={s['rep3']:.2f}, eos={s['ended_eos']}): {text}"
                )
            lines.append("")

        out_path = Path(args.out_report or f"reports/{args.stage}.md")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        with MLflowTracker(
            experiment="eval",
            tracking_uri=eval_cfg["tracking_uri"],
            run_name=f"eval_{args.stage}_val",
        ) as tracker:
            flat = {}
            for lbl in labels:
                for key in metric_keys:
                    flat[f"{lbl}.{key}"] = results[lbl][key]
            tracker.log_metrics(flat)
            tracker.log_artifact(out_path)
            if log_path.exists():
                tracker.log_artifact(log_path, artifact_path="logs")

        _logger.info("Saved RL eval report to %s", out_path)
        for lbl in labels:
            r = results[lbl]
            _logger.info(
                "  %s: rule=%.4f words=%.4f rm=%+.4f kl=%.4f rep3=%.4f dist=%.4f ppl_drift=%+.4f",
                lbl,
                r["rule_score_mean"],
                r["word_inclusion_mean"],
                r["rm_score_mean"],
                r["kl_to_sft"],
                r["rep3_mean"],
                r["distinct_mean"],
                r["ppl_drift_vs_sft"],
            )
    finally:
        close_run_logging()


if __name__ == "__main__":
    main()
