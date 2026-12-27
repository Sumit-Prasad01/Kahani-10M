from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .schema import DataConfig, ModelConfig, TokenizerConfig, TrainConfig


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


def load_data_config(path: str | Path) -> DataConfig:
    data = load_yaml(path)
    return DataConfig(**data)


def load_tokenizer_config(path: str | Path) -> TokenizerConfig:
    data = load_yaml(path)
    return TokenizerConfig(**data)


def load_train_config(path: str | Path) -> tuple[TrainConfig, ModelConfig]:
    data = load_yaml(path)
    train_dict = data["train"]
    train_cfg = TrainConfig(**train_dict)
    if "model" in data:
        model_cfg = ModelConfig(**data["model"])
    elif train_cfg.model_config_path is not None:
        model_cfg = load_model_config(train_cfg.model_config_path)
    else:
        raise ValueError(f"Config {path} must define either 'model' or 'train.model_config_path'")
    return train_cfg, model_cfg
