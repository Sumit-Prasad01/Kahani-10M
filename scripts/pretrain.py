from __future__ import annotations

import argparse

from tinyllm.config import load_train_config
from tinyllm.train import run_pretrain


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain TinyLLM on TinyStories.")
    parser.add_argument("--config", type=str, required=True, help="Path to pretrain YAML config.")
    parser.add_argument("--resume", action="store_true", help="Resume from out_dir/last.pt.")
    parser.add_argument(
        "--overfit-one-batch",
        action="store_true",
        help="Debug mode: repeatedly train on a single batch to verify convergence.",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Override total optimizer steps.")
    parser.add_argument("--out-dir", type=str, default=None, help="Override checkpoint output directory.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution.")
    args = parser.parse_args()

    train_cfg, model_cfg = load_train_config(args.config)
    run_pretrain(
        cfg=train_cfg,
        model_cfg=model_cfg,
        resume=args.resume,
        overfit_one_batch=args.overfit_one_batch,
        max_steps_override=args.max_steps,
        out_dir_override=args.out_dir,
        force_cpu=args.cpu,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
