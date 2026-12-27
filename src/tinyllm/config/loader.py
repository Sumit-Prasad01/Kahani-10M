from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .schema import ModelConfig


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_model_config(path: str | Path) -> ModelConfig:
    data = load_yaml(path)
    section = data.get("model", data)
    return ModelConfig(**section)
