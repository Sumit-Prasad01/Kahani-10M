from __future__ import annotations

import argparse

from tinyllm.config import load_yaml
from tinyllm.posttrain import run_grpo


def main() -> None:
    parser = argparse.ArgumentParser(description="RLHF GRPO training on TinyStoriesInstruct.")
    parser.add_argument("--config", type=str, default="configs/grpo.yaml")
    parser.add_argument("--updates", type=int, default=None, help="Override total_updates.")
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    run_grpo(
        cfg=cfg,
        total_updates_override=args.updates,
        out_dir_override=args.out_dir,
        force_cpu=args.cpu,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()
