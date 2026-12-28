from __future__ import annotations

import argparse

from tinyllm.config import load_yaml
from tinyllm.posttrain import run_reward_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Train causal last-non-pad Reward Model.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    run_reward_training(
        cfg=cfg,
        resume=args.resume,
        max_steps_override=args.max_steps,
        out_dir_override=args.out_dir,
        force_cpu=args.cpu,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
