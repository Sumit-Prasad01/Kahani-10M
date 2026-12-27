from __future__ import annotations

import argparse
import json
from pathlib import Path

from tinyllm.config import load_data_config
from tinyllm.data.prepare_tinystories import (
    clean_and_dedup_stories,
    download_prefix_to_file,
    split_stories,
    split_valid_test,
    story_digest,
    take_stories_up_to_bytes,
    write_stories_file,
)
from tinyllm.tokenizer import file_sha256
from tinyllm.tracking import close_run_logging, configure_run_logging, get_logger

_logger = get_logger("scripts.prepare_data")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download, clean, deduplicate, and split TinyStoriesV2-GPT4."
    )
    parser.add_argument("--config", type=str, default="configs/data.yaml")
    args = parser.parse_args()

    configure_run_logging("prepare_data")
    try:
        cfg = load_data_config(args.config)
    raw_dir = Path(cfg.raw_dir)
    interim_dir = Path(cfg.interim_dir)

    train_prefix_bytes = cfg.train_max_bytes + cfg.download_margin_bytes
    train_raw_path = download_prefix_to_file(
        repo_id=cfg.repo_id,
        filename=cfg.train_filename,
        out_path=raw_dir / cfg.train_filename,
        max_bytes=train_prefix_bytes,
    )
    valid_raw_path = download_prefix_to_file(
        repo_id=cfg.repo_id,
        filename=cfg.valid_filename,
        out_path=raw_dir / cfg.valid_filename,
        max_bytes=None,
    )

    # Drop trailing story from prefix download so no story is ever cut in half.
    train_text = train_raw_path.read_bytes().decode("utf-8", errors="ignore")
    train_raw_stories = split_stories(train_text, separator=cfg.story_separator)[:-1]
    train_clean, train_stats = clean_and_dedup_stories(
        train_raw_stories, unicode_norm=cfg.unicode_norm
    )
    train_stories = take_stories_up_to_bytes(
        train_clean, max_bytes=cfg.train_max_bytes, separator=cfg.story_separator
    )
    train_digests = {story_digest(s) for s in train_stories}

    valid_text = valid_raw_path.read_bytes().decode("utf-8")
    valid_raw_stories = split_stories(valid_text, separator=cfg.story_separator)
    valid_clean, valid_stats = clean_and_dedup_stories(
        valid_raw_stories,
        unicode_norm=cfg.unicode_norm,
        exclude_digests=train_digests,
    )
    val_stories, test_stories = split_valid_test(
        valid_clean,
        val_max_bytes=cfg.val_max_bytes,
        test_max_bytes=cfg.test_max_bytes,
        seed=cfg.seed,
        separator=cfg.story_separator,
    )

    val_digests = {story_digest(s) for s in val_stories}
    test_digests = {story_digest(s) for s in test_stories}
    assert train_digests.isdisjoint(val_digests), "Train/val overlap detected!"
    assert train_digests.isdisjoint(test_digests), "Train/test overlap detected!"
    assert val_digests.isdisjoint(test_digests), "Val/test overlap detected!"

    train_out = interim_dir / "train.txt"
    val_out = interim_dir / "val.txt"
    test_out = interim_dir / "test.txt"
    train_bytes = write_stories_file(train_stories, train_out, cfg.story_separator)
    val_bytes = write_stories_file(val_stories, val_out, cfg.story_separator)
    test_bytes = write_stories_file(test_stories, test_out, cfg.story_separator)

    manifest = {
        "repo_id": cfg.repo_id,
        "source_files": {
            "train": cfg.train_filename,
            "valid": cfg.valid_filename,
        },
        "seed": cfg.seed,
        "unicode_norm": cfg.unicode_norm,
        "story_separator": cfg.story_separator,
        "cleaning_stats": {
            "train": train_stats,
            "valid": valid_stats,
        },
        "interim_splits": {
            "train": {
                "path": str(train_out),
                "stories": len(train_stories),
                "bytes": train_bytes,
                "sha256": file_sha256(train_out),
            },
            "val": {
                "path": str(val_out),
                "stories": len(val_stories),
                "bytes": val_bytes,
                "sha256": file_sha256(val_out),
            },
            "test": {
                "path": str(test_out),
                "stories": len(test_stories),
                "bytes": test_bytes,
                "sha256": file_sha256(test_out),
            },
        },
    }
    manifest_path = Path(cfg.manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        _logger.info(
            "Prepared splits: train=%d stories (%s B), val=%d stories (%s B), test=%d stories (%s B)",
            len(train_stories),
            f"{train_bytes:,}",
            len(val_stories),
            f"{val_bytes:,}",
            len(test_stories),
            f"{test_bytes:,}",
        )
        _logger.info("Overlap dropped from valid: %d", valid_stats["dropped_overlap"])
        _logger.info("Manifest written to: %s", manifest_path)
    finally:
        close_run_logging()


if __name__ == "__main__":
    main()
