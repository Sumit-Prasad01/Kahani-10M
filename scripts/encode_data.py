from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tinyllm.config import load_data_config
from tinyllm.data.prepare_tinystories import read_stories_file
from tinyllm.tokenizer import BPETokenizer, ByteTokenizer, file_sha256
from tinyllm.tracking import close_run_logging, configure_run_logging, get_logger

_logger = get_logger("scripts.encode_data")


def _encode_split(
    stories: list[str],
    tokenizer: BPETokenizer | ByteTokenizer,
    out_path: Path,
    separator: str,
) -> int:
    has_eos = isinstance(tokenizer, BPETokenizer)
    eos_suffix = [tokenizer.eos_id] if has_eos else tokenizer.encode(f"\n{separator}\n")

    chunks: list[np.ndarray] = []
    for story in stories:
        ids = tokenizer.encode(story) + eos_suffix
        chunks.append(np.asarray(ids, dtype=np.uint16))

    arr = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.uint16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    arr.tofile(tmp_path)
    tmp_path.replace(out_path)
    return int(arr.shape[0])


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode interim TinyStories splits to uint16 .bin files.")
    parser.add_argument("--data-config", type=str, default="configs/data.yaml")
    parser.add_argument("--tokenizer-type", choices=("bpe", "byte"), default="bpe")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    configure_run_logging(f"encode_data_{args.tokenizer_type}")
    try:
        cfg = load_data_config(args.data_config)
        if args.tokenizer_type == "bpe":
            tokenizer: BPETokenizer | ByteTokenizer = BPETokenizer.load(args.tokenizer_dir)
            out_dir = Path(args.out_dir or cfg.processed_dir)
            tok_sha = tokenizer.sha256
        else:
            tokenizer = ByteTokenizer()
            out_dir = Path(args.out_dir or f"{cfg.processed_dir}_byte")
            tok_sha = "byte-utf8-256"

        interim_dir = Path(cfg.interim_dir)
        processed_info: dict[str, dict[str, object]] = {}
        for split in ("train", "val", "test"):
            in_path = interim_dir / f"{split}.txt"
            stories = read_stories_file(in_path, separator=cfg.story_separator)
            out_path = out_dir / f"{split}.bin"
            num_tokens = _encode_split(stories, tokenizer, out_path, cfg.story_separator)
            processed_info[split] = {
                "path": str(out_path),
                "tokens": num_tokens,
                "bytes": out_path.stat().st_size,
                "sha256": file_sha256(out_path),
            }
            _logger.info(
                "%s: %s tokens (%s B) -> %s",
                split,
                f"{num_tokens:,}",
                f"{out_path.stat().st_size:,}",
                out_path,
            )

        manifest_path = Path(cfg.manifest_path)
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            key = "processed_bpe" if args.tokenizer_type == "bpe" else "processed_byte"
            manifest[key] = {
                "tokenizer_sha256": tok_sha,
                "vocab_size": tokenizer.vocab_size,
                "splits": processed_info,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            _logger.info("Updated manifest: %s", manifest_path)
    finally:
        close_run_logging()


if __name__ == "__main__":
    main()
