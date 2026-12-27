from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tinyllm.config import ModelConfig, load_yaml
from tinyllm.eval import evaluate_lm_loss
from tinyllm.model import TinyLLM
from tinyllm.tokenizer import BPETokenizer
from tinyllm.tracking import MLflowTracker, close_run_logging, configure_run_logging, get_logger

_logger = get_logger("scripts.compare_dense_moe")


def _val_bpt(manifest: dict) -> float:
    return float(manifest["interim_splits"]["val"]["bytes"]) / max(
        float(manifest["processed_bpe"]["splits"]["val"]["tokens"]), 1.0
    )


def _eval_ckpt(
    ckpt_path: str,
    bin_path: str,
    tokenizer_dir: str,
    batch_size: int,
    max_batches: int,
    bpt: float,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, float | int | str]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig(**ckpt["config"])
    BPETokenizer.load(tokenizer_dir, expected_sha256=ckpt.get("tokenizer_sha256"))

    model = TinyLLM(model_cfg).to(device)
    model.load_state_dict(ckpt["model"])
    metrics = evaluate_lm_loss(
        model=model,
        bin_path=bin_path,
        context_len=model_cfg.context_len,
        batch_size=batch_size,
        max_batches=max_batches,
        device=device,
        bytes_per_token=bpt,
        use_bf16=use_bf16,
    )
    return {
        "step": int(ckpt.get("step", 0)),
        "total_params": model.count_parameters(unique_only=True),
        "active_params": model.count_active_parameters(),
        "run_id": str(ckpt.get("mlflow_run_id", "none")),
        **metrics,
    }


def _format_moe_usage(usage_path: Path, collapse_threshold: float) -> tuple[list[str], bool]:
    if not usage_path.exists():
        return ["No `moe_expert_usage.json` found."], False
    data = json.loads(usage_path.read_text(encoding="utf-8"))
    per_layer: list[list[float]] = data.get("per_layer_load", [])
    if not per_layer:
        return ["Empty expert usage payload."], False

    num_experts = len(per_layer[0])
    header = "| Layer | " + " | ".join(f"E{e}" for e in range(num_experts)) + " | Min | Max |"
    sep = "|---|" + "---|" * (num_experts + 2)
    lines = [header, sep]
    collapsed = False
    for li, row in enumerate(per_layer):
        rmin, rmax = min(row), max(row)
        if rmin < collapse_threshold:
            collapsed = True
        vals = " | ".join(f"{v:.3f}" for v in row)
        lines.append(f"| L{li} | {vals} | {rmin:.3f} | {rmax:.3f} |")
    return lines, collapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare dense vs MoE checkpoints on val split.")
    parser.add_argument("--dense-ckpt", type=str, default="runs/pretrain_bpe/best.pt")
    parser.add_argument("--moe-ckpt", type=str, default="runs/pretrain_moe/best.pt")
    parser.add_argument("--moe-usage", type=str, default="runs/pretrain_moe/moe_expert_usage.json")
    parser.add_argument("--eval-config", type=str, default="configs/eval.yaml")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--collapse-threshold", type=float, default=0.05)
    parser.add_argument("--out-report", type=str, default="reports/dense_vs_moe.md")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    log_path = configure_run_logging("compare_dense_moe")
    try:
        eval_cfg = load_yaml(args.eval_config)
        manifest = json.loads(Path(eval_cfg["manifest_path"]).read_text(encoding="utf-8"))
        bpt = _val_bpt(manifest)
        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        bin_path = eval_cfg["split_paths"]["val"]

        dense = _eval_ckpt(
            args.dense_ckpt,
            bin_path,
            args.tokenizer_dir,
            int(eval_cfg["eval_batch_size"]),
            int(eval_cfg["max_eval_batches"]),
            bpt,
            device,
            bool(eval_cfg["use_bf16"]),
        )
        moe = _eval_ckpt(
            args.moe_ckpt,
            bin_path,
            args.tokenizer_dir,
            int(eval_cfg["eval_batch_size"]),
            int(eval_cfg["max_eval_batches"]),
            bpt,
            device,
            bool(eval_cfg["use_bf16"]),
        )
        usage_lines, collapsed = _format_moe_usage(Path(args.moe_usage), args.collapse_threshold)

        bpb_delta = float(moe["bits_per_byte"]) - float(dense["bits_per_byte"])
        lines = [
            "# Dense vs MoE Comparison (val)",
            "",
            "| Metric | Dense | MoE | Delta (MoE - Dense) |",
            "|---|---:|---:|---:|",
            f"| Total parameters | {dense['total_params']:,} | {moe['total_params']:,} | "
            f"{int(moe['total_params']) - int(dense['total_params']):+,} |",
            f"| Active parameters | {dense['active_params']:,} | {moe['active_params']:,} | "
            f"{int(moe['active_params']) - int(dense['active_params']):+,} |",
            f"| Best step | {dense['step']} | {moe['step']} | — |",
            f"| Val loss (nats) | {dense['loss']:.4f} | {moe['loss']:.4f} | "
            f"{float(moe['loss']) - float(dense['loss']):+.4f} |",
            f"| Val perplexity | {dense['perplexity']:.2f} | {moe['perplexity']:.2f} | "
            f"{float(moe['perplexity']) - float(dense['perplexity']):+.2f} |",
            f"| Val bits-per-byte | {dense['bits_per_byte']:.4f} | {moe['bits_per_byte']:.4f} | "
            f"{bpb_delta:+.4f} |",
            f"| Eval tokens/sec | {dense['tokens_per_sec']:,.0f} | {moe['tokens_per_sec']:,.0f} | — |",
            f"| MLflow parent run | `{dense['run_id']}` | `{moe['run_id']}` | — |",
            "",
            "## MoE Expert Load Balance (last training step)",
            "",
            *usage_lines,
            "",
            f"**Collapse check** (min load < {args.collapse_threshold:.2f}): "
            f"{'FAIL — collapse detected' if collapsed else 'PASS — no collapse detected'}",
        ]

        out_path = Path(args.out_report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        with MLflowTracker(
            experiment="eval",
            tracking_uri=eval_cfg["tracking_uri"],
            run_name="compare_dense_moe",
        ) as tracker:
            tracker.log_params(
                {
                    "dense_ckpt": args.dense_ckpt,
                    "moe_ckpt": args.moe_ckpt,
                    "dense_run_id": dense["run_id"],
                    "moe_run_id": moe["run_id"],
                    "dense_active_params": dense["active_params"],
                    "moe_active_params": moe["active_params"],
                    "moe_total_params": moe["total_params"],
                    "collapse_detected": collapsed,
                }
            )
            tracker.log_metrics(
                {
                    "dense_val_bpb": float(dense["bits_per_byte"]),
                    "moe_val_bpb": float(moe["bits_per_byte"]),
                    "bpb_delta_moe_minus_dense": bpb_delta,
                }
            )
            tracker.log_artifact(out_path)
            if log_path.exists():
                tracker.log_artifact(log_path, artifact_path="logs")

        _logger.info("Saved comparison report to %s", out_path)
        _logger.info(
            "Dense BPB=%.4f | MoE BPB=%.4f | delta=%+.4f | collapse=%s",
            float(dense["bits_per_byte"]),
            float(moe["bits_per_byte"]),
            bpb_delta,
            collapsed,
        )
    finally:
        close_run_logging()


if __name__ == "__main__":
    main()
