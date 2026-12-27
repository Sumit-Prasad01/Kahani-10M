from __future__ import annotations

import argparse

from tinyllm.config import load_model_config
from tinyllm.model import TinyLLM


def main() -> None:
    parser = argparse.ArgumentParser(description="Count total and active parameters of a TinyLLM config.")
    parser.add_argument("--config", type=str, required=True, help="Path to model YAML config.")
    args = parser.parse_args()

    cfg = load_model_config(args.config)
    model = TinyLLM(cfg)
    total = model.count_parameters(unique_only=True)
    active = model.count_active_parameters()
    tied = model.head.weight.data_ptr() == model.tok_emb.weight.data_ptr()

    print(f"config: {args.config}")
    print(f"tied_embeddings: {tied}")
    print(f"total_parameters: {total:,}")
    print(f"active_parameters: {active:,}")


if __name__ == "__main__":
    main()
