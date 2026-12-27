from __future__ import annotations

import argparse
from pathlib import Path

from tinyllm.config import load_data_config, load_tokenizer_config
from tinyllm.tokenizer import BPETokenizer, measure_bytes_per_token


def main() -> None:
    parser = argparse.ArgumentParser(description="Train byte-level BPE tokenizer on train split only.")
    parser.add_argument("--config", type=str, default="configs/tokenizer.yaml")
    parser.add_argument("--data-config", type=str, default="configs/data.yaml")
    args = parser.parse_args()

    tok_cfg = load_tokenizer_config(args.config)
    data_cfg = load_data_config(args.data_config)

    train_path = Path(tok_cfg.train_text_path)
    val_path = Path(tok_cfg.val_text_path)
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            "Train/val interim text files missing. Run scripts/prepare_data.py first."
        )

    # Train strictly on clean train stories without <|endoftext|> separator lines.
    tokenizer = BPETokenizer(special_tokens=tok_cfg.special_tokens)
    train_corpus = train_path.read_text(encoding="utf-8").replace(data_cfg.story_separator, "\n")
    tmp_train = Path(tok_cfg.output_dir) / "_train_corpus.tmp"
    tmp_train.parent.mkdir(parents=True, exist_ok=True)
    tmp_train.write_text(train_corpus, encoding="utf-8")
    try:
        tokenizer.train(
            files=[tmp_train],
            vocab_size=tok_cfg.vocab_size,
            min_frequency=tok_cfg.min_frequency,
        )
    finally:
        tmp_train.unlink(missing_ok=True)

    val_text = val_path.read_text(encoding="utf-8").replace(data_cfg.story_separator, "")
    bpt = measure_bytes_per_token(tokenizer, val_text)
    sha = tokenizer.save(
        tok_cfg.output_dir,
        extra_meta={
            "train_source": str(train_path),
            "val_bytes_per_token": round(bpt, 6),
            "seed": data_cfg.seed,
        },
    )

    print(f"Saved tokenizer to: {tok_cfg.output_dir}")
    print(f"vocab_size: {tokenizer.vocab_size}")
    print(f"special_token_ids: { {sp: tokenizer.special_id(sp) for sp in tokenizer.special_tokens} }")
    print(f"val_bytes_per_token: {bpt:.4f}")
    print(f"sha256: {sha}")


if __name__ == "__main__":
    main()
