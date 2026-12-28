from __future__ import annotations

import argparse
import json
from pathlib import Path

from tinyllm.config import load_yaml
from tinyllm.data.prepare_tinystories import (
    download_prefix_to_file,
    read_stories_file,
    story_digest,
)
from tinyllm.data.tinystories_instruct import (
    InstructExample,
    parse_instruct_text,
    split_by_prompt,
    write_jsonl,
)
from tinyllm.tokenizer import file_sha256
from tinyllm.tracking import close_run_logging, configure_run_logging, get_logger

_logger = get_logger("scripts.prepare_sft_data")


def _dedup_examples(
    items: list[InstructExample],
    exclude_story_digests: set[str],
    exclude_prompt_digests: set[str] | None = None,
) -> tuple[list[InstructExample], int, int]:
    seen_pairs: set[tuple[str, str]] = set()
    kept: list[InstructExample] = []
    dropped_dup = 0
    dropped_overlap = 0
    for ex in items:
        sd = story_digest(ex.story)
        pd = ex.prompt_digest
        if sd in exclude_story_digests or (
            exclude_prompt_digests is not None and pd in exclude_prompt_digests
        ):
            dropped_overlap += 1
            continue
        key = (pd, sd)
        if key in seen_pairs:
            dropped_dup += 1
            continue
        seen_pairs.add(key)
        kept.append(ex)
    return kept, dropped_dup, dropped_overlap


def main() -> None:
    parser = argparse.ArgumentParser(description="Download, parse, and split TinyStoriesInstruct.")
    parser.add_argument("--config", type=str, default="configs/sft_data.yaml")
    args = parser.parse_args()

    configure_run_logging("prepare_sft_data")
    try:
        cfg = load_yaml(args.config)
        raw_dir = Path(cfg["raw_dir"])
        out_dir = Path(cfg["out_dir"])
        sep = str(cfg["story_separator"])
        unicode_norm = str(cfg["unicode_norm"])

        pretrain_manifest = json.loads(
            Path(cfg["pretrain_manifest_path"]).read_text(encoding="utf-8")
        )
        forbidden_stories: set[str] = set()
        for split in ("val", "test"):
            p = Path(pretrain_manifest["interim_splits"][split]["path"])
            for s in read_stories_file(p, separator=sep):
                forbidden_stories.add(story_digest(s))

        train_raw = download_prefix_to_file(
            repo_id=str(cfg["repo_id"]),
            filename=str(cfg["train_filename"]),
            out_path=raw_dir / str(cfg["train_filename"]),
            max_bytes=int(cfg["train_prefix_bytes"]),
        )
        valid_raw = download_prefix_to_file(
            repo_id=str(cfg["repo_id"]),
            filename=str(cfg["valid_filename"]),
            out_path=raw_dir / str(cfg["valid_filename"]),
            max_bytes=None,
        )

        # Parse valid first so held-out val/test prompts are strictly excluded from train.
        valid_text = valid_raw.read_bytes().decode("utf-8", errors="ignore")
        valid_parsed = parse_instruct_text(
            valid_text,
            separator=sep,
            drop_trailing=False,
            unicode_norm=unicode_norm,
        )
        valid_clean, v_dup, v_ov = _dedup_examples(valid_parsed, forbidden_stories)
        _, val_items, test_items = split_by_prompt(
            valid_clean,
            val_count=int(cfg["val_max_examples"]),
            test_count=int(cfg["test_max_examples"]),
            seed=int(cfg["seed"]),
        )
        eval_prompt_digests = {ex.prompt_digest for ex in val_items} | {
            ex.prompt_digest for ex in test_items
        }
        eval_story_digests = {story_digest(ex.story) for ex in val_items} | {
            story_digest(ex.story) for ex in test_items
        }

        train_text = train_raw.read_bytes().decode("utf-8", errors="ignore")
        train_parsed = parse_instruct_text(
            train_text,
            separator=sep,
            drop_trailing=True,
            unicode_norm=unicode_norm,
            max_examples=int(cfg["train_max_examples"]) * 2,
        )
        train_clean, t_dup, t_ov = _dedup_examples(
            train_parsed,
            exclude_story_digests=forbidden_stories | eval_story_digests,
            exclude_prompt_digests=eval_prompt_digests,
        )
        train_items = train_clean[: int(cfg["train_max_examples"])]

        train_prompts = {ex.prompt_digest for ex in train_items}
        val_prompts = {ex.prompt_digest for ex in val_items}
        test_prompts = {ex.prompt_digest for ex in test_items}
        assert train_prompts.isdisjoint(val_prompts), "Train/val prompt leakage!"
        assert train_prompts.isdisjoint(test_prompts), "Train/test prompt leakage!"
        assert val_prompts.isdisjoint(test_prompts), "Val/test prompt leakage!"

        split_paths = {}
        for name, items in (("train", train_items), ("val", val_items), ("test", test_items)):
            p = out_dir / f"{name}.jsonl"
            write_jsonl(items, p)
            split_paths[name] = {
                "path": str(p),
                "examples": len(items),
                "sha256": file_sha256(p),
            }

        manifest = {
            "repo_id": cfg["repo_id"],
            "source_files": {
                "train": cfg["train_filename"],
                "valid": cfg["valid_filename"],
            },
            "seed": cfg["seed"],
            "cleaning_stats": {
                "train_parsed": len(train_parsed),
                "train_dropped_dup": t_dup,
                "train_dropped_overlap": t_ov,
                "valid_parsed": len(valid_parsed),
                "valid_dropped_dup": v_dup,
                "valid_dropped_overlap": v_ov,
            },
            "splits": split_paths,
        }
        manifest_path = Path(cfg["manifest_path"])
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        _logger.info(
            "Prepared SFT splits: train=%d, val=%d, test=%d | overlap dropped: train=%d valid=%d",
            len(train_items),
            len(val_items),
            len(test_items),
            t_ov,
            v_ov,
        )
        _logger.info("Sample prompt: %s", train_items[0].prompt)
        _logger.info("Manifest written to: %s", manifest_path)
    finally:
        close_run_logging()


if __name__ == "__main__":
    main()
