from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tinyllm.config import ModelConfig, load_yaml
from tinyllm.data.preferences import read_pref_jsonl
from tinyllm.posttrain.reward import PrefPairDataset, RewardModel, evaluate_rm
from tinyllm.tokenizer import BPETokenizer
from tinyllm.tracking import MLflowTracker, close_run_logging, configure_run_logging, get_logger

_logger = get_logger("scripts.eval_rm")


def _eval_one(ckpt_path: str, val_pairs, tokenizer: BPETokenizer, device: torch.device, amp_dtype):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("tokenizer_sha256") != tokenizer.sha256:
        raise ValueError(f"Tokenizer sha256 mismatch for {ckpt_path}")
    model_cfg = ModelConfig(**ckpt["config"])
    model = RewardModel(model_cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    ds = PrefPairDataset(val_pairs, tokenizer, model_cfg.context_len)
    loader = DataLoader(ds, batch_size=16, shuffle=False)
    metrics = evaluate_rm(model, loader, device, amp_dtype)

    # Sanity check 1: EOS-marker invariance (must be exact 0.0).
    sample = val_pairs[0]
    s_plain = model.score_text(tokenizer, sample.prompt, sample.chosen, device)
    s_eos = model.score_text(tokenizer, sample.prompt, sample.chosen + "<|endoftext|>", device)
    eos_diff = abs(s_plain - s_eos)

    # Sanity check 2: longer-only or repetitive text should not score higher than chosen.
    rep_sample = next((p for p in val_pairs if p.neg_type == "repetitive"), None)
    rep_delta = (
        model.score_text(tokenizer, rep_sample.prompt, rep_sample.chosen, device)
        - model.score_text(tokenizer, rep_sample.prompt, rep_sample.rejected, device)
        if rep_sample is not None
        else 0.0
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metrics, eos_diff, rep_delta, str(ckpt.get("mlflow_run_id", "none"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Reward Model(s) on held-out pairs.")
    parser.add_argument("--bt-ckpt", type=str, default="runs/reward_bt/best.pt")
    parser.add_argument("--margin-ckpt", type=str, default=None)
    parser.add_argument("--val-jsonl", type=str, default="data/prefs/val.jsonl")
    parser.add_argument("--eval-config", type=str, default="configs/eval.yaml")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--out-report", type=str, default="reports/reward.md")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    log_path = configure_run_logging("eval_rm")
    try:
        eval_cfg = load_yaml(args.eval_config)
        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and eval_cfg.get("use_bf16", True)) else None
        tokenizer = BPETokenizer.load(args.tokenizer_dir)
        val_pairs = read_pref_jsonl(args.val_jsonl)

        runs = [("reward_bt", args.bt_ckpt)]
        if args.margin_ckpt and Path(args.margin_ckpt).exists():
            runs.append(("reward_margin", args.margin_ckpt))

        rows = {}
        for name, ckpt_path in runs:
            m, eos_diff, rep_delta, run_id = _eval_one(
                ckpt_path, val_pairs, tokenizer, device, amp_dtype
            )
            rows[name] = (m, eos_diff, rep_delta, run_id)

        labels = [r[0] for r in runs]
        all_keys = sorted({k for name in labels for k in rows[name][0].keys()})
        lines = [
            "# Reward Model Evaluation Report (Held-Out Val Pairs)",
            "",
            f"- Pairs evaluated: `{len(val_pairs)}` (split strictly by prompt)",
            "- Pooling: **causal last-non-pad token**; `<|endoftext|>` **stripped** before scoring.",
            "",
            "| Metric | " + " | ".join(labels) + " |",
            "|---|" + "---|" * len(labels),
        ]
        for key in all_keys:
            vals = " | ".join(f"{rows[lbl][0].get(key, float('nan')):.4f}" for lbl in labels)
            lines.append(f"| `{key}` | {vals} |")
        lines.append(
            "| `eos_invariance_max_diff` | "
            + " | ".join(f"{rows[lbl][1]:.6f}" for lbl in labels)
            + " |"
        )
        lines.append(
            "| `sample_chosen_minus_rep_score` | "
            + " | ".join(f"{rows[lbl][2]:+.4f}" for lbl in labels)
            + " |"
        )

        notes = []
        for lbl in labels:
            lc = rows[lbl][0]["length_corr"]
            if abs(lc) > 0.30:
                notes.append(f"WARNING ({lbl}): length_corr={lc:+.3f} (|r| > 0.30 indicates potential length bias).")
            if rows[lbl][1] > 1e-6:
                notes.append(f"FAIL ({lbl}): EOS invariance violated (diff={rows[lbl][1]:.6f}).")
        if notes:
            lines.extend(["", "## Sanity Flags", ""] + [f"- {n}" for n in notes])

        out_path = Path(args.out_report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        with MLflowTracker(
            experiment="eval",
            tracking_uri=eval_cfg["tracking_uri"],
            run_name="eval_reward_val",
        ) as tracker:
            flat = {}
            for lbl in labels:
                for k, v in rows[lbl][0].items():
                    flat[f"{lbl}.{k}"] = v
                flat[f"{lbl}.eos_invariance_diff"] = rows[lbl][1]
            tracker.log_metrics(flat)
            tracker.log_artifact(out_path)
            if log_path.exists():
                tracker.log_artifact(log_path, artifact_path="logs")

        _logger.info("Saved RM report to %s", out_path)
        for lbl in labels:
            m, eos_d, _, _ = rows[lbl]
            _logger.info(
                "  %s: acc=%.4f margin=%.4f len_corr=%+.3f eos_diff=%.6f",
                lbl,
                m["pair_accuracy"],
                m["score_margin"],
                m["length_corr"],
                eos_d,
            )
    finally:
        close_run_logging()


if __name__ == "__main__":
    main()
