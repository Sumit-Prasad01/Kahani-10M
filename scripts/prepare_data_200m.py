from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tinyllm.config import load_yaml
from tinyllm.data.prepare_tinystories import (
    clean_and_dedup_stories,
    download_prefix_to_file,
    read_stories_file,
    split_stories,
    story_digest,
    take_stories_up_to_bytes,
    write_stories_file,
)
from tinyllm.tokenizer import BPETokenizer, file_sha256
from tinyllm.tracking import close_run_logging, configure_run_logging, get_logger

_logger = get_logger("scripts.prepare_data_200m")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare 200 MB TinyStories train split reusing frozen val/test & tokenizer."
    )
    parser.add_argument("--config", type=str, default="configs/data_200m.yaml")
    args = parser.parse_args()

    configure_run_logging("prepare_data_200m")
    try:
        cfg = load_yaml(args.config)
        base_manifest = json.loads(Path(cfg["base_manifest_path"]).read_text(encoding="utf-8"))
        sep = str(cfg["story_separator"])
        unicode_norm = str(cfg["unicode_norm"])

        # Exclude all frozen val & test story digests to guarantee zero leakage.
        val_path = Path(base_manifest["interim_splits"]["val"]["path"])
        test_path = Path(base_manifest["interim_splits"]["test"]["path"])
        val_stories = read_stories_file(val_path, separator=sep)
        test_stories = read_stories_file(test_path, separator=sep)
        eval_digests = {story_digest(s) for s in val_stories} | {
            story_digest(s) for s in test_stories
        }
        _logger.info(
            "Loaded %d frozen val + %d test stories for overlap exclusion.",
            len(val_stories),
            len(test_stories),
        )

        max_download = int(cfg["train_max_bytes"]) + int(cfg["download_margin_bytes"])
        raw_path = download_prefix_to_file(
            repo_id=str(cfg["repo_id"]),
            filename=str(cfg["train_filename"]),
            out_path=Path(cfg["raw_dir"]) / str(cfg["train_filename"]),
            max_bytes=max_download,
        )
        _logger.info("Raw prefix ready: %s (%s B)", raw_path, f"{raw_path.stat().st_size:,}")

        # Drop trailing partial story so no story is cut in half.
        train_text = raw_path.read_bytes().decode("utf-8", errors="ignore")
        raw_stories = split_stories(train_text, separator=sep)[:-1]
        cleaned, stats = clean_and_dedup_stories(
            raw_stories,
            unicode_norm=unicode_norm,
            exclude_digests=eval_digests,
        )
        train_stories = take_stories_up_to_bytes(
            cleaned, max_bytes=int(cfg["train_max_bytes"]), separator=sep
        )
        train_digests = {story_digest(s) for s in train_stories}
        assert train_digests.isdisjoint(eval_digests), "Leakage between 200M train and frozen val/test!"

        train_txt = Path(cfg["interim_dir"]) / "train.txt"
        train_bytes = write_stories_file(train_stories, train_txt, separator=sep)
        _logger.info(
            "Cleaned 200M train: %d stories (%s B), dropped_empty=%d, dropped_dup=%d, dropped_overlap=%d",
            len(train_stories),
            f"{train_bytes:,}",
            stats["dropped_empty"],
            stats["dropped_duplicates"],
            stats["dropped_overlap"],
        )

        # Reuse the exact frozen BPE tokenizer from the 50 MB baseline.
        expected_tok_sha = base_manifest["processed_bpe"]["tokenizer_sha256"]
        tokenizer = BPETokenizer.load(cfg["tokenizer_dir"], expected_sha256=expected_tok_sha)
        _logger.info("Loaded frozen BPE tokenizer (sha256=%s)", tokenizer.sha256)

        eos_suffix = [tokenizer.eos_id]
        chunks = [np.asarray(tokenizer.encode(s) + eos_suffix, dtype=np.uint16) for s in train_stories]
        arr = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint16)

        train_bin = Path(cfg["processed_dir"]) / "train.bin"
        train_bin.parent.mkdir(parents=True, exist_ok=True)
        tmp_bin = train_bin.with_suffix(".bin.tmp")
        arr.tofile(tmp_bin)
        tmp_bin.replace(train_bin)
        num_tokens = int(arr.shape[0])

        manifest_200m = {
            "repo_id": cfg["repo_id"],
            "source_files": base_manifest["source_files"],
            "seed": base_manifest["seed"],
            "unicode_norm": unicode_norm,
            "story_separator": sep,
            "cleaning_stats": {"train": stats},
            "interim_splits": {
                "train": {
                    "path": str(train_txt),
                    "stories": len(train_stories),
                    "bytes": train_bytes,
                    "sha256": file_sha256(train_txt),
                },
                "val": base_manifest["interim_splits"]["val"],
                "test": base_manifest["interim_splits"]["test"],
            },
            "processed_bpe": {
                "tokenizer_sha256": tokenizer.sha256,
                "vocab_size": tokenizer.vocab_size,
                "splits": {
                    "train": {
                        "path": str(train_bin),
                        "tokens": num_tokens,
                        "bytes": train_bin.stat().st_size,
                        "sha256": file_sha256(train_bin),
                    },
                    "val": base_manifest["processed_bpe"]["splits"]["val"],
                    "test": base_manifest["processed_bpe"]["splits"]["test"],
                },
            },
        }
        manifest_path = Path(cfg["manifest_path"])
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest_200m, indent=2), encoding="utf-8")

        steps_per_ep = (num_tokens // 512) // 64
        _logger.info(
            "Encoded train.bin: %s tokens (%s B) | ~%d steps/ep (~%d total for 3 ep)",
            f"{num_tokens:,}",
            f"{train_bin.stat().st_size:,}",
            steps_per_ep,
            steps_per_ep * 3,
        )
        _logger.info("Manifest written to: %s", manifest_path)
    finally:
        close_run_logging()


if __name__ == "__main__":
    main()
