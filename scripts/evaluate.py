from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tinyllm.config import ModelConfig, load_yaml
from tinyllm.data.prepare_tinystories import read_stories_file
from tinyllm.eval import (
    build_word_ngram_set,
    evaluate_generations,
    evaluate_lm_loss,
    save_eval_report,
)
from tinyllm.model import TinyLLM
from tinyllm.tokenizer import BPETokenizer, ByteTokenizer
from tinyllm.tracking import MLflowTracker, close_run_logging, configure_run_logging, get_logger

_logger = get_logger("scripts.evaluate")


def _bytes_per_token(manifest: dict, tok_type: str, split: str) -> float:
    if tok_type == "byte":
        return 1.0
    raw_bytes = float(manifest["interim_splits"][split]["bytes"])
    tok_count = float(manifest["processed_bpe"]["splits"][split]["tokens"])
    return raw_bytes / max(tok_count, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint with frozen prompts and seeds.")
    parser.add_argument("--stage", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--eval-config", type=str, default="configs/eval.yaml")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--tokenizer-type", choices=("bpe", "byte"), default="bpe")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--train-text-path", type=str, default=None)
    parser.add_argument("--out-report", type=str, default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    log_path = configure_run_logging(f"eval_{args.stage}_{args.split}")
    try:
        eval_cfg = load_yaml(args.eval_config)
        manifest = json.loads(Path(eval_cfg["manifest_path"]).read_text(encoding="utf-8"))
        device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        _logger.info("Evaluating stage=%s split=%s ckpt=%s device=%s", args.stage, args.split, args.ckpt, device)

        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model_cfg = ModelConfig(**ckpt["config"])
        model = TinyLLM(model_cfg).to(device)
        model.load_state_dict(ckpt["model"])

        if args.tokenizer_type == "bpe":
            expected_sha = ckpt.get("tokenizer_sha256")
            tokenizer: BPETokenizer | ByteTokenizer = BPETokenizer.load(
                args.tokenizer_dir, expected_sha256=expected_sha
            )
            tok_sha = tokenizer.sha256
            eos_id: int | None = tokenizer.eos_id
            bin_path = eval_cfg["split_paths"][args.split]
        else:
            tokenizer = ByteTokenizer()
            tok_sha = "byte-utf8-256"
            eos_id = None
            bin_path = eval_cfg["byte_split_paths"][args.split]

        bpt = _bytes_per_token(manifest, args.tokenizer_type, args.split)
        lm_metrics = evaluate_lm_loss(
            model=model,
            bin_path=bin_path,
            context_len=model_cfg.context_len,
            batch_size=int(eval_cfg["eval_batch_size"]),
            max_batches=eval_cfg["max_eval_batches"],
            device=device,
            bytes_per_token=bpt,
            use_bf16=bool(eval_cfg["use_bf16"]),
        )

        train_text_path = args.train_text_path or eval_cfg["train_text_path"]
        train_stories = read_stories_file(
            train_text_path, separator=eval_cfg["story_separator"]
        )
        copy_n = int(eval_cfg["copy_ngram_n"])
        train_ngrams = build_word_ngram_set(
            train_stories, n=copy_n, max_texts=int(eval_cfg["copy_max_train_stories"])
        )

        samp = eval_cfg["sampling"]
        gen_metrics, samples = evaluate_generations(
            model=model,
            tokenizer=tokenizer,
            prompts=eval_cfg["prompts"],
            seeds=eval_cfg["seeds"],
            max_new_tokens=int(samp["max_new_tokens"]),
            temperature=float(samp["temperature"]),
            top_k=samp["top_k"],
            top_p=samp["top_p"],
            device=device,
            eos_id=eos_id,
            train_ngrams=train_ngrams,
            copy_ngram_n=copy_n,
        )

        all_metrics = {**lm_metrics, **gen_metrics}
        report_path = Path(args.out_report or f"reports/{args.stage}_{args.split}.md")
        save_eval_report(f"{args.stage} ({args.split})", all_metrics, samples, report_path)

        with MLflowTracker(
            experiment="eval",
            tracking_uri=eval_cfg["tracking_uri"],
            run_name=f"{args.stage}_{args.split}",
        ) as tracker:
            tracker.log_params(
                {
                    "stage": args.stage,
                    "split": args.split,
                    "ckpt": args.ckpt,
                    "tokenizer_type": args.tokenizer_type,
                    "tokenizer_sha256": tok_sha,
                    "parent_run_id": ckpt.get("mlflow_run_id", "none"),
                    "param_count": model.count_parameters(unique_only=True),
                    "active_param_count": model.count_active_parameters(),
                    "bytes_per_token": round(bpt, 6),
                }
            )
            tracker.log_metrics(all_metrics)
            tracker.log_artifact(report_path)
            tracker.log_artifact(args.eval_config)
            if log_path.exists():
                tracker.log_artifact(log_path, artifact_path="logs")

        _logger.info("Saved report to %s", report_path)
        for k, v in all_metrics.items():
            _logger.info("  %s: %.4f", k, v)
    finally:
        close_run_logging()


if __name__ == "__main__":
    main()
