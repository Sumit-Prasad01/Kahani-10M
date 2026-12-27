from __future__ import annotations

import argparse
import json
from pathlib import Path

from tinyllm.tracking import MLflowTracker, close_run_logging, configure_run_logging, get_logger

_logger = get_logger("scripts.log_tokenizer")


def main() -> None:
    parser = argparse.ArgumentParser(description="Log trained tokenizer metadata and artifact to MLflow.")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--manifest", type=str, default="data/manifest.json")
    parser.add_argument("--tracking-uri", type=str, default="sqlite:///mlflow.db")
    args = parser.parse_args()

    configure_run_logging("log_tokenizer")
    try:
        tok_dir = Path(args.tokenizer_dir)
        meta = json.loads((tok_dir / "meta.json").read_text(encoding="utf-8"))
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

        tracker = MLflowTracker(
            experiment="tokenizer",
            tracking_uri=args.tracking_uri,
            run_name=f"bpe_{meta['vocab_size']}",
        )
        tracker.start(
            config=meta,
            data_sha256=manifest["interim_splits"]["train"]["sha256"],
            tokenizer_sha256=meta["sha256"],
            seed=meta.get("seed"),
        )
        with tracker:
            tracker.log_metrics(
                {
                    "vocab_size": float(meta["vocab_size"]),
                    "num_merges": float(meta["num_merges"]),
                    "val_bytes_per_token": float(meta["val_bytes_per_token"]),
                }
            )
            tracker.log_artifact(tok_dir / "meta.json")
            tracker.log_artifact(tok_dir / "tokenizer.json")
            tracker.log_artifact(args.manifest)

        _logger.info("Logged tokenizer run to MLflow (%s)", args.tracking_uri)
    finally:
        close_run_logging()


if __name__ == "__main__":
    main()
