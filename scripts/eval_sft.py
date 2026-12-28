from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tinyllm.config import ModelConfig, load_yaml
from tinyllm.data.tinystories_instruct import read_jsonl
from tinyllm.model import TinyLLM
from tinyllm.posttrain.sft import SFTDataset, _eval_response_loss, evaluate_sft_generations
from tinyllm.tokenizer import BPETokenizer
from tinyllm.tracking import MLflowTracker, close_run_logging, configure_run_logging, get_logger

_logger = get_logger("scripts.eval_sft")


def _load_model(ckpt_path: str, tokenizer: BPETokenizer, device: torch.device) -> tuple[TinyLLM, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ckpt.get("tokenizer_sha256") != tokenizer.sha256:
        raise ValueError(f"Tokenizer sha256 mismatch for {ckpt_path}")
    model_cfg = ModelConfig(**ckpt["config"])
    model = TinyLLM(model_cfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    return model, ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare base vs SFT curriculum vs no-curriculum on val.")
    parser.add_argument("--base-ckpt", type=str, default="runs/pretrain_moe_200m/best.pt")
    parser.add_argument("--sft-ckpt", type=str, default="runs/sft_curriculum/best.pt")
    parser.add_argument("--nocurr-ckpt", type=str, default=None)
    parser.add_argument("--val-jsonl", type=str, default="data/sft/val.jsonl")
    parser.add_argument("--eval-config", type=str, default="configs/eval.yaml")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--num-prompts", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--out-report", type=str, default="reports/sft.md")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    log_path = configure_run_logging("eval_sft")
    try:
        eval_cfg = load_yaml(args.eval_config)
        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and eval_cfg.get("use_bf16", True)) else None
        tokenizer = BPETokenizer.load(args.tokenizer_dir)
        val_all = read_jsonl(args.val_jsonl)
        val_subset = val_all[: args.num_prompts]
        samp = eval_cfg["sampling"]
        seeds = list(eval_cfg["seeds"])

        runs: list[tuple[str, str, bool]] = [
            ("base", args.base_ckpt, False),
            ("sft_curriculum", args.sft_ckpt, True),
        ]
        if args.nocurr_ckpt and Path(args.nocurr_ckpt).exists():
            runs.append(("sft_nocurriculum", args.nocurr_ckpt, True))

        results: dict[str, dict[str, float]] = {}
        samples_by_run: dict[str, list[dict]] = {}
        for label, ckpt_path, use_tags in runs:
            _logger.info("Evaluating %s (%s, chat_tags=%s)...", label, ckpt_path, use_tags)
            model, _ = _load_model(ckpt_path, tokenizer, device)
            val_ds = SFTDataset(val_all, tokenizer=tokenizer, context_len=model.block_size)
            val_loader = DataLoader(val_ds, batch_size=int(eval_cfg["eval_batch_size"]), shuffle=False)
            resp_loss = _eval_response_loss(model, val_loader, device, amp_dtype)
            gen_metrics, samples = evaluate_sft_generations(
                model=model,
                tokenizer=tokenizer,
                examples=val_subset,
                seeds=seeds,
                max_new_tokens=args.max_new_tokens,
                temperature=float(samp["temperature"]),
                top_k=samp["top_k"],
                top_p=samp["top_p"],
                device=device,
                use_chat_tags=use_tags,
            )
            results[label] = {"response_loss": resp_loss, **gen_metrics}
            samples_by_run[label] = samples
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        labels = [r[0] for r in runs]
        lines = [
            "# SFT Evaluation Report (Held-Out Val Prompts)",
            "",
            f"- Prompts evaluated: `{len(val_subset)}` × `{len(seeds)}` seeds `{seeds}` (`max_new_tokens={args.max_new_tokens}`)",
            "- Note: `base` runs without `<|user|>`/`<|assistant|>` tags (fairest shot since it never saw them in pretraining).",
            "",
            "| Metric | " + " | ".join(labels) + " |",
            "|---|" + "---|" * len(labels),
        ]
        metric_keys = [
            "response_loss",
            "word_inclusion_mean",
            "word_inclusion_std",
            "token_f1_mean",
            "rep3_mean",
            "distinct_mean",
            "proper_ending_mean",
        ]
        for key in metric_keys:
            row = " | ".join(f"{results[lbl][key]:.4f}" for lbl in labels)
            lines.append(f"| `{key}` | {row} |")

        lines.extend(["", "## Side-by-Side Samples (First 6 Prompts, Seed 101)", ""])
        for i in range(min(6, len(val_subset))):
            ex = val_subset[i]
            lines.append(f"### Prompt {i + 1}: required words = `{ex.words}`")
            for lbl in labels:
                s = samples_by_run[lbl][i]
                text = s["completion"].strip().replace("\n", " ")
                lines.append(
                    f"- **{lbl}** (words={s['word_inclusion']:.2f}, f1={s['token_f1']:.2f}, "
                    f"rep3={s['rep3']:.2f}, eos={s['ended_with_eos']}): {text}"
                )
            lines.append("")

        out_path = Path(args.out_report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        with MLflowTracker(
            experiment="eval",
            tracking_uri=eval_cfg["tracking_uri"],
            run_name="eval_sft_val",
        ) as tracker:
            tracker.log_params(
                {
                    "base_ckpt": args.base_ckpt,
                    "sft_ckpt": args.sft_ckpt,
                    "nocurr_ckpt": args.nocurr_ckpt or "none",
                    "num_prompts": len(val_subset),
                }
            )
            flat_metrics = {}
            for lbl in labels:
                for key in metric_keys:
                    flat_metrics[f"{lbl}.{key}"] = results[lbl][key]
            tracker.log_metrics(flat_metrics)
            tracker.log_artifact(out_path)
            if log_path.exists():
                tracker.log_artifact(log_path, artifact_path="logs")

        _logger.info("Saved SFT report to %s", out_path)
        for lbl in labels:
            _logger.info(
                "  %s: loss=%.4f word_inc=%.4f f1=%.4f rep3=%.4f eos=%.4f",
                lbl,
                results[lbl]["response_loss"],
                results[lbl]["word_inclusion_mean"],
                results[lbl]["token_f1_mean"],
                results[lbl]["rep3_mean"],
                results[lbl]["proper_ending_mean"],
            )
    finally:
        close_run_logging()


if __name__ == "__main__":
    main()
