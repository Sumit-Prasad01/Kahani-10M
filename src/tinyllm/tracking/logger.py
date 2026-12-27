from __future__ import annotations

import logging
import re
import sys
from datetime import datetime
from pathlib import Path

_ROOT_LOGGER_NAME = "tinyllm"
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def get_logger(name: str) -> logging.Logger:
    if name == _ROOT_LOGGER_NAME or name.startswith(f"{_ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")


def close_run_logging() -> None:
    root = logging.getLogger(_ROOT_LOGGER_NAME)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()


def configure_run_logging(
    run_name: str,
    logs_dir: str | Path = "logs",
    level: int = logging.INFO,
) -> Path:
    """Configure console + UTF-8 file logging under `logs/<run_name>_<timestamp>.log`."""
    safe_name = _SAFE_NAME_RE.sub("_", run_name).strip("_") or "run"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest_dir = Path(logs_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    log_path = dest_dir / f"{safe_name}_{timestamp}.log"

    close_run_logging()

    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)
    root = logging.getLogger(_ROOT_LOGGER_NAME)
    root.setLevel(level)
    root.propagate = False

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    root.info("Logging initialized -> %s", log_path)
    return log_path
