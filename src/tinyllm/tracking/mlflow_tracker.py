from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import mlflow
import torch

from .logger import get_logger

_BAD_KEY_CHARS = re.compile(r"[^A-Za-z0-9_\-. /]+")
_logger = get_logger("tracking.mlflow")

VALID_EXPERIMENTS: tuple[str, ...] = (
    "tokenizer",
    "pretrain",
    "sft",
    "reward",
    "ppo",
    "grpo",
    "eval",
)


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def get_gpu_name() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"


def _sanitize_param_key(key: str) -> str:
    return _BAD_KEY_CHARS.sub("_", key).strip("_") or "param"


def _flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, val in data.items():
        clean_key = _sanitize_param_key(str(key))
        full_key = f"{prefix}.{clean_key}" if prefix else clean_key
        if isinstance(val, dict):
            flat.update(_flatten_dict(val, prefix=full_key))
        else:
            s = str(val)
            flat[full_key] = s if len(s) <= 450 else s[:447] + "..."
    return flat


class MLflowTracker:
    """Single MLflow tracking wrapper for all NanoAlign-MoE runs (local SQLite only)."""

    def __init__(
        self,
        experiment: str,
        tracking_uri: str = "sqlite:///mlflow.db",
        run_name: str | None = None,
        artifact_location: str | None = None,
    ) -> None:
        if experiment not in VALID_EXPERIMENTS:
            raise ValueError(f"Unknown experiment '{experiment}'. Must be one of {VALID_EXPERIMENTS}")
        self.experiment = experiment
        self.tracking_uri = tracking_uri
        self.run_name = run_name
        self.artifact_location = artifact_location
        self._active_run: mlflow.ActiveRun | None = None
        self.run_id: str | None = None

    def start(
        self,
        resume_run_id: str | None = None,
        config: dict[str, Any] | None = None,
        data_sha256: str | None = None,
        tokenizer_sha256: str | None = None,
        seed: int | None = None,
        param_count: int | None = None,
        active_param_count: int | None = None,
        parent_run_id: str | None = None,
    ) -> str:
        mlflow.set_tracking_uri(self.tracking_uri)
        exp = mlflow.get_experiment_by_name(self.experiment)
        if exp is None:
            exp_id = mlflow.create_experiment(
                self.experiment,
                artifact_location=self.artifact_location,
            )
        else:
            exp_id = exp.experiment_id

        if resume_run_id is not None:
            self._active_run = mlflow.start_run(run_id=resume_run_id, experiment_id=exp_id)
        else:
            self._active_run = mlflow.start_run(experiment_id=exp_id, run_name=self.run_name)
        self.run_id = self._active_run.info.run_id

        if resume_run_id is None:
            meta_params: dict[str, Any] = {
                "git_commit": get_git_commit(),
                "gpu_name": get_gpu_name(),
            }
            if data_sha256 is not None:
                meta_params["data_sha256"] = data_sha256
            if tokenizer_sha256 is not None:
                meta_params["tokenizer_sha256"] = tokenizer_sha256
            if seed is not None:
                meta_params["seed"] = seed
            if param_count is not None:
                meta_params["param_count"] = param_count
            if active_param_count is not None:
                meta_params["active_param_count"] = active_param_count
            if parent_run_id is not None:
                meta_params["parent_run_id"] = parent_run_id
                mlflow.set_tag("parent_run_id", parent_run_id)
            if config is not None:
                meta_params.update(_flatten_dict(config))
            try:
                self.log_params(meta_params)
            except Exception:
                self.end(status="FAILED")
                raise

        _logger.info(
            "MLflow run %s (experiment=%s, resume=%s, uri=%s)",
            self.run_id,
            self.experiment,
            resume_run_id is not None,
            self.tracking_uri,
        )
        return self.run_id

    def log_params(self, params: dict[str, Any]) -> None:
        if not params:
            return
        flat = _flatten_dict(params)
        mlflow.log_params(flat)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        clean = {k: float(v) for k, v in metrics.items()}
        mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Artifact not found: {p}")
        mlflow.log_artifact(str(p), artifact_path=artifact_path)

    def end(self, status: str = "FINISHED") -> None:
        if self._active_run is not None:
            _logger.info("MLflow run %s ended with status=%s", self.run_id, status)
            mlflow.end_run(status=status)
            self._active_run = None

    def __enter__(self) -> MLflowTracker:
        if self._active_run is None:
            self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.end(status="FAILED" if exc_type is not None else "FINISHED")
