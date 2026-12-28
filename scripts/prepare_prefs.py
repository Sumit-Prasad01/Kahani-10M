from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from tinyllm.data.preferences import build_preference_pairs, write_pref_jsonl
from tinyllm.data.tinystories_instruct import read_jsonl
from tinyllm.tokenizer import file_sha256
from tinyllm.tracking import close_run_logging, configure_run_logging, get_logger

_logger = get_logger("scripts.prepare_prefs")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build prompt-disjoint rule-based preference pairs.")
    parser.add_argument("--sft-dir", type=str, default="data/sft")
    parser.add_argument("--out-dir", type=str, default="data/prefs")
    parser.add_argument("--pairs-per-example", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    configure_run_logging("prepare_prefs")
    try:
        sft_dir = Path(args.sft_dir)
        out_dir = Path(args.out_dir)
        split_prompts: dict[str, set[str]] = {}
        manifest_splits: dict[str, dict[str, object]] = {}

        for split in ("train", "val", "test"):
            examples = read_jsonl(sft_dir / f"{split}.jsonl")
            pairs = build_preference_pairs(
                examples,
                seed=args.seed + (0 if split == "train" else 1 if split == "val" else 2),
                pairs_per_example=args.pairs_per_example,
            )
            out_path = out_dir / f"{split}.jsonl"
            write_pref_jsonl(pairs, out_path)
            split_prompts[split] = {p.prompt_digest for p in pairs}
            type_counts = dict(Counter(p.neg_type for p in pairs))
            mean_pos = sum(len(p.chosen.split()) for p in pairs) / max(len(pairs), 1)
            mean_neg = sum(len(p.rejected.split()) for p in pairs) / max(len(pairs), 1)
            manifest_splits[split] = {
                "path": str(out_path),
                "pairs": len(pairs),
                "neg_type_counts": type_counts,
                "mean_chosen_words": round(mean_pos, 2),
                "mean_rejected_words": round(mean_neg, 2),
                "sha256": file_sha256(out_path),
            }
            _logger.info(
                "%s: %d pairs | chosen=%.1f words, rejected=%.1f words | types=%s",
                split,
                len(pairs),
                mean_pos,
                mean_neg,
                type_counts,
            )

        assert split_prompts["train"].isdisjoint(split_prompts["val"]), "Train/val prompt leak!"
        assert split_prompts["train"].isdisjoint(split_prompts["test"]), "Train/test prompt leak!"
        assert split_prompts["val"].isdisjoint(split_prompts["test"]), "Val/test prompt leak!"

        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "seed": args.seed,
                    "pairs_per_example": args.pairs_per_example,
                    "eos_stripped_before_scoring": True,
                    "splits": manifest_splits,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        _logger.info("Prompt-disjoint audit PASS. Manifest written to %s", manifest_path)
    finally:
        close_run_logging()


if __name__ == "__main__":
    main()
