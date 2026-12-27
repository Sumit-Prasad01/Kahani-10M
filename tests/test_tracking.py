from __future__ import annotations

from pathlib import Path

import pytest

from tinyllm.tracking import MLflowTracker, close_run_logging, configure_run_logging, get_logger

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_only_tracking_module_imports_mlflow() -> None:
    offenders: list[str] = []
    for path in (REPO_ROOT / "src" / "tinyllm").rglob("*.py"):
        if "tracking" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        if "import mlflow" in text or "from mlflow" in text:
            offenders.append(str(path))
    assert not offenders, f"Direct mlflow imports outside tracking/: {offenders}"


def test_mlflow_tracker_logs_and_resumes_same_run_id(tmp_path: Path) -> None:
    db_path = tmp_path / "test_mlflow.db"
    uri = f"sqlite:///{db_path.as_posix()}"
    artifact_loc = (tmp_path / "mlartifacts").as_uri()
    sample_file = tmp_path / "report.md"
    sample_file.write_text("# test report\n", encoding="utf-8")

    tracker = MLflowTracker(
        experiment="pretrain",
        tracking_uri=uri,
        run_name="unit_test_run",
        artifact_location=artifact_loc,
    )
    run_id = tracker.start(
        config={"lr": 6e-4, "model": {"d_model": 320}, "special_token_ids": {"<|pad|>": 256}},
        data_sha256="abc",
        tokenizer_sha256="def",
        seed=42,
        param_count=9_999_680,
        parent_run_id="parent123",
    )
    tracker.log_metrics({"train_loss": 2.5}, step=1)
    tracker.log_artifact(sample_file)
    tracker.end()

    resumed = MLflowTracker(
        experiment="pretrain",
        tracking_uri=uri,
        artifact_location=artifact_loc,
    )
    resumed_id = resumed.start(resume_run_id=run_id)
    assert resumed_id == run_id
    resumed.log_metrics({"train_loss": 1.8}, step=2)
    resumed.end()


def test_mlflow_tracker_rejects_unknown_experiment() -> None:
    with pytest.raises(ValueError, match="Unknown experiment"):
        MLflowTracker(experiment="invalid_stage")


def test_file_logger_writes_utf8_and_replaces_handlers(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"
    log_path = configure_run_logging("test/run name", logs_dir=logs_dir)
    assert log_path.parent == logs_dir
    child = get_logger("unit.sub")
    child.info("hello utf8 नमस्ते 🚀")
    close_run_logging()

    # Reconfiguring must not duplicate handlers.
    log_path2 = configure_run_logging("test_second", logs_dir=logs_dir)
    child.info("second run line")
    close_run_logging()

    text1 = log_path.read_text(encoding="utf-8")
    text2 = log_path2.read_text(encoding="utf-8")
    assert "hello utf8 नमस्ते 🚀" in text1
    assert text1.count("hello utf8") == 1
    assert "second run line" in text2
    assert "second run line" not in text1
