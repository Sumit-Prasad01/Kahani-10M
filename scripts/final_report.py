from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from tinyllm.config import ModelConfig, load_yaml
from tinyllm.data.preferences import read_pref_jsonl
from tinyllm.data.tinystories_instruct import read_jsonl
from tinyllm.eval import (
    build_word_ngram_set,
    copy_from_train_rate,
    distinct_token_ratio,
    evaluate_generations,
    evaluate_lm_loss,
    is_proper_ending,
    longest_copied_span_words,
)
from tinyllm.model import TinyLLM
from tinyllm.posttrain.reward import PrefPairDataset, RewardModel, evaluate_rm
from tinyllm.posttrain.rollout import (
    compute_model_logprobs,
    compute_ref_logprobs_swapped,
    generate_rollouts,
    k3_kl,
    pad_trajectories,
    score_rollouts_with_rm,
)
from tinyllm.posttrain.sft import SFTDataset, _eval_response_loss
from tinyllm.tokenizer import BPETokenizer, ByteTokenizer
from tinyllm.tracking import MLflowTracker, close_run_logging, configure_run_logging, get_logger

_logger = get_logger("scripts.final_report")


def _load_lm(
    ckpt_path: str,
    tokenizer_sha256: str | None,
    device: torch.device,
) -> tuple[TinyLLM, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if tokenizer_sha256 is not None and ckpt.get("tokenizer_sha256") != tokenizer_sha256:
        raise ValueError(f"Tokenizer sha256 mismatch for {ckpt_path}")
    cfg = ModelConfig(**ckpt["config"])
    model = TinyLLM(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"], strict=True)
    return model, ckpt


def _load_train_stories(path: str, separator: str, max_stories: int) -> list[str]:
    text = Path(path).read_text(encoding="utf-8")
    return [s.strip() for s in text.split(separator) if s.strip()][:max_stories]


def _mean_std(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return 0.0, 0.0
    if len(xs) == 1:
        return float(xs[0]), 0.0
    return float(np.mean(xs)), float(np.std(xs, ddof=1))


def _eval_pretrain_models(
    specs: list[dict[str, str]],
    eval_cfg: dict[str, Any],
    bpe_tok: BPETokenizer,
    device: torch.device,
    use_bf16: bool,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    manifest_50 = json.loads(Path(eval_cfg["manifest_path"]).read_text(encoding="utf-8"))
    byte_tok = ByteTokenizer()
    sep = str(eval_cfg["story_separator"])
    max_train = int(eval_cfg.get("copy_max_train_stories", 10000))
    prompts = list(eval_cfg["prompts"])
    seeds = list(eval_cfg["seeds"])
    samp = eval_cfg["sampling"]

    cache_train: dict[str, tuple[list[str], set[tuple[str, ...]], set[tuple[str, ...]]]] = {}

    def _get_train_refs(train_path: str) -> tuple[list[str], set[tuple[str, ...]], set[tuple[str, ...]]]:
        if train_path not in cache_train:
            stories = _load_train_stories(train_path, sep, max_train)
            ng8 = build_word_ngram_set(stories, n=8)
            ng15 = build_word_ngram_set(stories, n=15)
            cache_train[train_path] = (stories, ng8, ng15)
        return cache_train[train_path]

    rows: list[dict[str, Any]] = []
    samples_map: dict[str, list[dict[str, Any]]] = {}

    for spec in specs:
        ckpt_path = spec["ckpt"]
        if not Path(ckpt_path).exists():
            _logger.warning("Skipping missing pretrain checkpoint: %s", ckpt_path)
            continue
        is_byte = spec["tok"] == "byte"
        tok: BPETokenizer | ByteTokenizer = byte_tok if is_byte else bpe_tok
        expected_sha = None if is_byte else bpe_tok.sha256
        model, ckpt = _load_lm(ckpt_path, expected_sha, device)
        bin_path = eval_cfg["byte_split_paths"]["test"] if is_byte else eval_cfg["split_paths"]["test"]
        bpt = (
            1.0
            if is_byte
            else float(
                manifest_50["interim_splits"]["test"]["bytes"]
                / manifest_50["processed_bpe"]["splits"]["test"]["tokens"]
            )
        )

        _logger.info("Evaluating pretrain model %s (%s) on frozen test split...", spec["name"], ckpt_path)
        lm_m = evaluate_lm_loss(
            model=model,
            bin_path=bin_path,
            context_len=model.block_size,
            batch_size=int(eval_cfg["eval_batch_size"]),
            max_batches=eval_cfg.get("max_eval_batches"),
            device=device,
            bytes_per_token=bpt,
            use_bf16=use_bf16,
        )
        stories, ng8, ng15 = _get_train_refs(spec["train_text"])
        gen_m, samples = evaluate_generations(
            model=model,
            tokenizer=tok,
            prompts=prompts,
            seeds=seeds,
            max_new_tokens=int(samp["max_new_tokens"]),
            temperature=float(samp["temperature"]),
            top_k=samp["top_k"],
            top_p=samp["top_p"],
            device=device,
            eos_id=None if is_byte else bpe_tok.eos_id,
            train_ngrams=ng8,
            copy_ngram_n=8,
        )
        gen_texts = [s["completion"] for s in samples]
        copy15 = copy_from_train_rate(gen_texts, ng15, n=15)
        max_span, span_txt = longest_copied_span_words(gen_texts, stories, seed_n=8)

        rows.append(
            {
                "name": spec["name"],
                "ckpt": ckpt_path,
                "mlflow_run_id": str(ckpt.get("mlflow_run_id", "none")),
                "total_params": model.count_parameters(unique_only=True),
                "active_params": model.count_active_parameters(),
                "test_loss": lm_m["loss"],
                "perplexity": lm_m["perplexity"],
                "bpb": lm_m["bits_per_byte"],
                "tok_per_sec": lm_m["tokens_per_sec"],
                "rep3_mean": gen_m["rep3_mean"],
                "rep3_std": gen_m["rep3_std"],
                "distinct_mean": gen_m["distinct_mean"],
                "distinct_std": gen_m["distinct_std"],
                "ending_mean": gen_m["proper_ending_mean"],
                "ending_std": gen_m["proper_ending_std"],
                "copy8_mean": gen_m.get("copy_from_train_mean", 0.0),
                "copy15": copy15,
                "max_copied_words": max_span,
                "max_copied_snippet": span_txt[:140],
            }
        )
        samples_map[spec["name"]] = [s for s in samples if s["seed"] == seeds[0]][:3]
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows, samples_map


def _eval_reward_models(
    specs: list[dict[str, str]],
    pairs_path: str,
    bpe_tok: BPETokenizer,
    device: torch.device,
    use_bf16: bool,
) -> list[dict[str, Any]]:
    pairs = read_pref_jsonl(pairs_path)
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else None
    rows: list[dict[str, Any]] = []

    for spec in specs:
        ckpt_path = spec["ckpt"]
        if not Path(ckpt_path).exists():
            _logger.warning("Skipping missing RM checkpoint: %s", ckpt_path)
            continue
        _logger.info("Evaluating reward model %s (%s) on frozen test pairs...", spec["name"], ckpt_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ckpt.get("tokenizer_sha256") != bpe_tok.sha256:
            raise ValueError(f"Tokenizer sha256 mismatch for {ckpt_path}")
        rm = RewardModel(ModelConfig(**ckpt["config"])).to(device).eval()
        rm.load_state_dict(ckpt["model"], strict=True)
        loader = DataLoader(
            PrefPairDataset(pairs, bpe_tok, rm.config.context_len), batch_size=16, shuffle=False
        )
        metrics = evaluate_rm(rm, loader, device, amp_dtype)
        s0 = pairs[0]
        eos_diff = abs(
            rm.score_text(bpe_tok, s0.prompt, s0.chosen, device)
            - rm.score_text(bpe_tok, s0.prompt, s0.chosen + "<|endoftext|>", device)
        )
        rows.append(
            {
                "name": spec["name"],
                "ckpt": ckpt_path,
                "mlflow_run_id": str(ckpt.get("mlflow_run_id", "none")),
                **metrics,
                "eos_diff": eos_diff,
            }
        )
        del rm
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return rows


def _eval_alignment_models(
    specs: list[dict[str, str]],
    sft_ref_ckpt: str,
    rm_ckpt: str,
    test_jsonl: str,
    sft_train_jsonl: str,
    eval_cfg: dict[str, Any],
    bpe_tok: BPETokenizer,
    max_prompts: int,
    max_new_tokens: int,
    device: torch.device,
    use_bf16: bool,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], list[str]]:
    test_all = read_jsonl(test_jsonl)
    test_prompts = test_all[:max_prompts]
    train_responses = [ex.story for ex in read_jsonl(sft_train_jsonl)]
    sft_ng15 = build_word_ngram_set(train_responses, n=15)

    seeds = list(eval_cfg["seeds"])
    samp = eval_cfg["sampling"]
    amp_dtype = torch.bfloat16 if (use_bf16 and device.type == "cuda") else None

    sft_ref_cpu, _ = _load_lm(sft_ref_ckpt, bpe_tok.sha256, torch.device("cpu"))
    rm_data = torch.load(rm_ckpt, map_location="cpu", weights_only=False)
    rm_cpu = RewardModel(ModelConfig(**rm_data["config"])).eval()
    rm_cpu.load_state_dict(rm_data["model"], strict=True)

    rows: list[dict[str, Any]] = []
    samples_map: dict[str, list[dict[str, Any]]] = {}

    for spec in specs:
        ckpt_path = spec["ckpt"]
        if not Path(ckpt_path).exists():
            _logger.warning("Skipping missing alignment checkpoint: %s", ckpt_path)
            continue
        _logger.info("Evaluating alignment model %s (%s) on frozen test prompts...", spec["name"], ckpt_path)
        model, ckpt = _load_lm(ckpt_path, bpe_tok.sha256, device)
        val_ds = SFTDataset(test_all, tokenizer=bpe_tok, context_len=model.block_size)
        val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
        resp_loss = _eval_response_loss(model, val_loader, device, amp_dtype)
        ppl = math.exp(min(resp_loss, 50.0))

        s_rule, s_word, s_rm, s_kl, s_kl_med, s_len, s_rep3, s_dist, s_end = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        all_texts: list[str] = []
        saved_samples: list[dict[str, Any]] = []

        for seed in seeds:
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            rollouts = generate_rollouts(
                policy_lm=model,
                tokenizer=bpe_tok,
                examples=test_prompts,
                max_new_tokens=max_new_tokens,
                temperature=float(samp["temperature"]),
                top_k=samp["top_k"],
                top_p=samp["top_p"],
                device=device,
                completions_per_prompt=1,
            )
            rm_scores = score_rollouts_with_rm(rm_cpu, bpe_tok, rollouts, device, use_bf16=use_bf16)

            if spec["name"] == "sft_curriculum":
                kl_mean, kl_med = 0.0, 0.0
            else:
                seq, act_mask = pad_trajectories(
                    rollouts, bpe_tok.pad_id, bpe_tok.eos_id, model.block_size, device
                )
                with torch.no_grad():
                    pol_lp = compute_model_logprobs(model, seq, use_bf16=use_bf16)
                    ref_lp = compute_ref_logprobs_swapped(sft_ref_cpu, seq, device, use_bf16=use_bf16)
                if bool(act_mask.any()):
                    kl_tok = k3_kl(pol_lp, ref_lp)[act_mask]
                    kl_mean = float(kl_tok.mean().item())
                    kl_med = float(kl_tok.median().item())
                else:
                    kl_mean, kl_med = 0.0, 0.0

            texts = [r["response_text"] for r in rollouts]
            all_texts.extend(texts)
            s_rule.append(float(np.mean([r["rule_score"] for r in rollouts])))
            s_word.append(float(np.mean([r["word_score"] for r in rollouts])))
            s_rm.append(float(np.mean(rm_scores)))
            s_kl.append(kl_mean)
            s_kl_med.append(kl_med)
            s_len.append(float(np.mean([r["response_tokens"] for r in rollouts])))
            s_rep3.append(float(np.mean([r["rep3"] for r in rollouts])))
            s_dist.append(float(np.mean([distinct_token_ratio(bpe_tok.encode(t)) for t in texts])))
            s_end.append(
                float(
                    np.mean(
                        [
                            float(is_proper_ending(r["response_text"], ended_with_eos=bool(r["ended_eos"])))
                            for r in rollouts
                        ]
                    )
                )
            )
            if seed == seeds[0]:
                for r, rms in zip(rollouts[:6], rm_scores[:6]):
                    saved_samples.append({**r, "rm_score": rms})

        copy15 = copy_from_train_rate(all_texts, sft_ng15, n=15)
        max_span, span_txt = longest_copied_span_words(all_texts, train_responses, seed_n=8)
        rule_m, rule_s = _mean_std(s_rule)
        word_m, word_s = _mean_std(s_word)
        rm_m, rm_s = _mean_std(s_rm)
        kl_m, _ = _mean_std(s_kl)
        kl_med_m, _ = _mean_std(s_kl_med)
        len_m, _ = _mean_std(s_len)
        rep3_m, _ = _mean_std(s_rep3)
        dist_m, _ = _mean_std(s_dist)
        end_m, _ = _mean_std(s_end)

        rows.append(
            {
                "name": spec["name"],
                "ckpt": ckpt_path,
                "mlflow_run_id": str(ckpt.get("mlflow_run_id", "none")),
                "rule_mean": rule_m,
                "rule_std": rule_s,
                "word_mean": word_m,
                "word_std": word_s,
                "rm_mean": rm_m,
                "rm_std": rm_s,
                "kl_mean": kl_m,
                "kl_med": kl_med_m,
                "avg_len": len_m,
                "rep3": rep3_m,
                "distinct": dist_m,
                "ending": end_m,
                "resp_loss": resp_loss,
                "ppl": ppl,
                "copy15": copy15,
                "max_copied_words": max_span,
                "max_copied_snippet": span_txt[:140],
            }
        )
        samples_map[spec["name"]] = saved_samples
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sft_row = next((r for r in rows if r["name"] == "sft_curriculum"), None)
    flags: list[str] = []
    for r in rows:
        r["ppl_drift"] = (r["ppl"] - sft_row["ppl"]) if sft_row is not None else 0.0
        if sft_row is not None and r["name"] not in ("base_moe_200m", "sft_curriculum"):
            if r["rm_mean"] > sft_row["rm_mean"] + 0.1 and (
                r["rule_mean"] < sft_row["rule_mean"] - 0.01
                or r["distinct"] < sft_row["distinct"] - 0.05
                or r["ppl_drift"] > 0.5
            ):
                flags.append(
                    f"WARNING ({r['name']}): RM rose ({sft_row['rm_mean']:+.2f} -> {r['rm_mean']:+.2f}) "
                    f"while rule/diversity/perplexity degraded (ppl_drift={r['ppl_drift']:+.4f})."
                )
    return rows, samples_map, flags


def _write_report(
    out_path: Path,
    eval_cfg: dict[str, Any],
    pretrain_rows: list[dict[str, Any]],
    pretrain_samples: dict[str, list[dict[str, Any]]],
    rm_rows: list[dict[str, Any]],
    align_rows: list[dict[str, Any]],
    align_samples: dict[str, list[dict[str, Any]]],
    align_flags: list[str],
    test_prompts_preview: list[Any],
    bpe_sha: str,
) -> None:
    seeds = list(eval_cfg["seeds"])
    lines = [
        "# NanoAlign-MoE — Final Test-Split Report (Phase 12)",
        "",
        f"- **Single frozen `test`-split evaluation** (all model choices locked on `val`).",
        f"- **Tokenizer:** `tinyllm-bpe-v1` (`sha256={bpe_sha}`)",
        f"- **Seeds:** `{seeds}` | **Sampling:** `temp={eval_cfg['sampling']['temperature']}, "
        f"top_k={eval_cfg['sampling']['top_k']}, top_p={eval_cfg['sampling']['top_p']}`",
        "",
        "## 1. Pretraining Progression (Frozen `test.bin`, Pure CE)",
        "",
        "| Model | Params (Active) | Test Loss | PPL | **BPB** | Tok/s | rep3 (mean±std) | distinct | ending | copy-8 | copy-15 | max LCS (w) | MLflow Run |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in pretrain_rows:
        lines.append(
            f"| `{r['name']}` | {r['total_params']:,} ({r['active_params']:,}) | "
            f"{r['test_loss']:.4f} | {r['perplexity']:.2f} | **{r['bpb']:.4f}** | "
            f"{r['tok_per_sec']:,.0f} | {r['rep3_mean']:.3f}±{r['rep3_std']:.3f} | "
            f"{r['distinct_mean']:.3f} | {r['ending_mean']:.3f} | "
            f"{r['copy8_mean']:.3f} | {r['copy15']:.3f} | {r['max_copied_words']} | "
            f"`{r['mlflow_run_id']}` |"
        )
    if pretrain_rows:
        lines.extend(["", "**Longest contiguous verbatim match vs train (10k-story sample):**"])
        for r in pretrain_rows:
            lines.append(f"- `{r['name']}`: **{r['max_copied_words']} words** — `\"{r['max_copied_snippet']}\"`")

    lines.extend(
        [
            "",
            "## 2. Reward Model (Frozen `data/prefs/test.jsonl`, EOS Stripped)",
            "",
            "| Model | Pair Acc | Cross-Prompt | Repetitive | Shuffled | Truncated | Margin | Length Corr | EOS Diff | MLflow Run |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in rm_rows:
        lines.append(
            f"| `{r['name']}` | **{r.get('pair_accuracy', float('nan')):.4f}** | "
            f"{r.get('acc_cross_prompt', float('nan')):.4f} | "
            f"{r.get('acc_repetitive', float('nan')):.4f} | "
            f"{r.get('acc_shuffled', float('nan')):.4f} | "
            f"{r.get('acc_truncated', float('nan')):.4f} | "
            f"{r.get('score_margin', float('nan')):.4f} | "
            f"{r.get('length_corr', float('nan')):+.4f} | "
            f"{r['eos_diff']:.6f} | `{r['mlflow_run_id']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Alignment Progression (Frozen `data/sft/test.jsonl`, 32 Prompts × 3 Seeds)",
            "",
            "| Stage | Rule (mean±std) | **Words (mean±std)** | RM Score | KL→SFT (med) | Avg Len | rep3 | distinct | ending | PPL (drift) | copy-15 | max LCS (w) | MLflow Run |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in align_rows:
        lines.append(
            f"| `{r['name']}` | {r['rule_mean']:.4f}±{r['rule_std']:.3f} | "
            f"**{r['word_mean']:.4f}**±{r['word_std']:.3f} | {r['rm_mean']:+.2f} | "
            f"{r['kl_mean']:.4f} ({r['kl_med']:.4f}) | {r['avg_len']:.1f} | "
            f"{r['rep3']:.3f} | {r['distinct']:.3f} | {r['ending']:.3f} | "
            f"{r['ppl']:.2f} ({r['ppl_drift']:+.2f}) | {r['copy15']:.3f} | "
            f"{r['max_copied_words']} | `{r['mlflow_run_id']}` |"
        )

    lines.extend(["", "## 4. Reward-Hacking & Copy Check", ""])
    if align_flags:
        lines.extend(f"- {f}" for f in align_flags)
    else:
        lines.append("- No reward-hacking warning triggered.")
    for r in align_rows:
        lines.append(f"- `{r['name']}` longest verbatim span vs SFT train: **{r['max_copied_words']} words** — `\"{r['max_copied_snippet']}\"`")

    lines.extend(["", "## 5. Side-by-Side Instruct Samples (First 6 Test Prompts, Seed 101)", ""])
    for i, ex in enumerate(test_prompts_preview):
        lines.append(f"### Prompt {i + 1}: required words = `{ex.words}`")
        for r in align_rows:
            s = align_samples[r["name"]][i]
            txt = s["response_text"].strip().replace("\n", " ")
            lines.append(
                f"- **{r['name']}** (rule={s['rule_score']:.2f}, words={s['word_score']:.2f}, "
                f"rm={s['rm_score']:+.2f}, rep3={s['rep3']:.2f}, eos={s['ended_eos']}): {txt}"
            )
        lines.append("")

    if pretrain_samples:
        lines.extend(["## 6. Pretrain Sample Completions (First 3 Prompts, Seed 101)", ""])
        for name, slist in pretrain_samples.items():
            lines.append(f"### `{name}`")
            for s in slist:
                txt = s["completion"].strip().replace("\n", " ")
                lines.append(f"- Prompt `{s['prompt']}` (eos={s['ended_with_eos']}): {txt}")
            lines.append("")

    lines.extend(
        [
            "## 7. Known Failures, Confounders & 10M-Model Limitations",
            "",
            "- **PPO vs GRPO confounder:** `ppo_best` ran with `kl_coef=0.05` and *before* `configure_moe_for_rl()` fixed `.eval()`/`.train()` MoE token dropping (`26%` dropped tokens, update-1 `clip=0.24`), whereas `grpo_last` ran with `kl_coef=0.10` and deterministic dropless RL routing.",
            "- **PPO length collapse:** `ppo/last.pt` (not selected above) collapsed to 15–22 word 1-sentence stubs after update 47 due to `GAE lam=0.95` short-story bias + OOD complete short stubs scoring high on `reward_margin`.",
            "- **Byte vs BPE compute mismatch:** `pretrain_byte` ran 500 steps (~0.33 byte epochs), whereas `pretrain_bpe_50m` ran 8 epochs; BPB comparison reflects both tokenizer and budget.",
            "- **TinyStories clichés vs memorization:** High 8-gram copy rates reflect formulaic openings (`\"Once upon a time, there was a little girl named Lily\"`); 15-gram and LCS columns above separate real memorization from clichés.",
            "- **Small-model (~10M active) limits:** Stories stay coherent but still show occasional grammar/logic slips (`\"a ugly apron\"`, repeated nouns, simple moral endings), and RLHF rollouts on the 26.2M-total MoE are ~2× slower than dense.",
            "- **Synthetic RM negatives:** `reward_margin` achieves high accuracy on offline synthetic negatives (`shuffled`/`truncated`/`repetitive`/`cross_prompt`), which does not guarantee immunity against on-policy reward hacking.",
            "",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 12 final frozen test-split report.")
    parser.add_argument("--eval-config", type=str, default="configs/eval.yaml")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--sft-test-jsonl", type=str, default="data/sft/test.jsonl")
    parser.add_argument("--sft-train-jsonl", type=str, default="data/sft/train.jsonl")
    parser.add_argument("--prefs-test-jsonl", type=str, default="data/prefs/test.jsonl")
    parser.add_argument("--num-prompts", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--out-report", type=str, default="reports/final_report.md")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    log_path = configure_run_logging("final_report_test")
    try:
        eval_cfg = load_yaml(args.eval_config)
        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        use_bf16 = bool(eval_cfg.get("use_bf16", True) and device.type == "cuda")
        bpe_tok = BPETokenizer.load(args.tokenizer_dir)
        assert bpe_tok.sha256 is not None

        pretrain_specs = [
            {"name": "pretrain_byte", "ckpt": "runs/pretrain_byte/best.pt", "tok": "byte", "train_text": "data/interim/train.txt"},
            {"name": "pretrain_bpe_50m", "ckpt": "runs/pretrain_bpe/best.pt", "tok": "bpe", "train_text": "data/interim/train.txt"},
            {"name": "pretrain_bpe_200m", "ckpt": "runs/pretrain_bpe_200m/best.pt", "tok": "bpe", "train_text": "data/interim_200m/train.txt"},
            {"name": "pretrain_moe_200m", "ckpt": "runs/pretrain_moe_200m/best.pt", "tok": "bpe", "train_text": "data/interim_200m/train.txt"},
        ]
        rm_specs = [
            {"name": "reward_bt", "ckpt": "runs/reward_bt/best.pt"},
            {"name": "reward_margin", "ckpt": "runs/reward_margin/best.pt"},
        ]
        align_specs = [
            {"name": "base_moe_200m", "ckpt": "runs/pretrain_moe_200m/best.pt"},
            {"name": "sft_curriculum", "ckpt": "runs/sft_curriculum/best.pt"},
            {"name": "ppo_best", "ckpt": "runs/ppo/best.pt"},
            {"name": "grpo_last", "ckpt": "runs/grpo/last.pt"},
        ]

        pretrain_rows, pretrain_samples = _eval_pretrain_models(
            pretrain_specs, eval_cfg, bpe_tok, device, use_bf16
        )
        rm_rows = _eval_reward_models(rm_specs, args.prefs_test_jsonl, bpe_tok, device, use_bf16)
        align_rows, align_samples, align_flags = _eval_alignment_models(
            align_specs,
            sft_ref_ckpt="runs/sft_curriculum/best.pt",
            rm_ckpt="runs/reward_margin/best.pt",
            test_jsonl=args.sft_test_jsonl,
            sft_train_jsonl=args.sft_train_jsonl,
            eval_cfg=eval_cfg,
            bpe_tok=bpe_tok,
            max_prompts=args.num_prompts,
            max_new_tokens=args.max_new_tokens,
            device=device,
            use_bf16=use_bf16,
        )

        test_preview = read_jsonl(args.sft_test_jsonl)[:6]
        out_path = Path(args.out_report)
        _write_report(
            out_path=out_path,
            eval_cfg=eval_cfg,
            pretrain_rows=pretrain_rows,
            pretrain_samples=pretrain_samples,
            rm_rows=rm_rows,
            align_rows=align_rows,
            align_samples=align_samples,
            align_flags=align_flags,
            test_prompts_preview=test_preview,
            bpe_sha=bpe_tok.sha256,
        )

        with MLflowTracker(
            experiment="eval",
            tracking_uri=str(eval_cfg["tracking_uri"]),
            run_name="final_report_test",
        ) as tracker:
            flat: dict[str, float] = {}
            for r in pretrain_rows:
                flat[f"pretrain.{r['name']}.bpb"] = r["bpb"]
                flat[f"pretrain.{r['name']}.test_loss"] = r["test_loss"]
                flat[f"pretrain.{r['name']}.copy15"] = r["copy15"]
                flat[f"pretrain.{r['name']}.max_lcs"] = float(r["max_copied_words"])
            for r in rm_rows:
                flat[f"rm.{r['name']}.pair_accuracy"] = float(r.get("pair_accuracy", 0.0))
                flat[f"rm.{r['name']}.acc_cross_prompt"] = float(r.get("acc_cross_prompt", 0.0))
            for r in align_rows:
                flat[f"align.{r['name']}.rule"] = r["rule_mean"]
                flat[f"align.{r['name']}.words"] = r["word_mean"]
                flat[f"align.{r['name']}.rm"] = r["rm_mean"]
                flat[f"align.{r['name']}.kl_to_sft"] = r["kl_mean"]
                flat[f"align.{r['name']}.ppl_drift"] = r["ppl_drift"]
            tracker.log_metrics(flat)
            tracker.log_artifact(out_path)
            if log_path.exists():
                tracker.log_artifact(log_path, artifact_path="logs")

        _logger.info("Saved Phase 12 final test report to %s", out_path)
    finally:
        close_run_logging()


if __name__ == "__main__":
    main()
