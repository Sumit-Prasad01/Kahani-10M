from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tinyllm.config import ModelConfig, TrainConfig
from tinyllm.model import TinyLLM
from tinyllm.train import (
    WarmupCosineLR,
    build_optimizer,
    load_checkpoint,
    run_pretrain,
    save_checkpoint_atomic,
)
from tinyllm.train.optim import split_decay_params


def test_weight_decay_excludes_norms_biases_and_embeddings() -> None:
    cfg = ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        context_len=16,
        bias=True,
    )
    model = TinyLLM(cfg)
    decay, no_decay = split_decay_params(model)
    decay_ptrs = {p.data_ptr() for p in decay}
    nodecay_ptrs = {p.data_ptr() for p in no_decay}

    assert decay_ptrs.isdisjoint(nodecay_ptrs)
    assert model.tok_emb.weight.data_ptr() in nodecay_ptrs
    assert model.ln_f.weight.data_ptr() in nodecay_ptrs
    assert sum(p.numel() for p in decay + no_decay) == model.count_parameters(unique_only=True)


def test_atomic_checkpoint_and_hash_guard(tmp_path: Path) -> None:
    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=1, n_heads=2, d_ff=64, context_len=16)
    model = TinyLLM(cfg)
    opt = build_optimizer(model, lr=1e-3, weight_decay=0.1, use_fused=False)
    sched = WarmupCosineLR(opt, warmup_steps=2, total_steps=10, base_lr=1e-3)
    sched.step()

    ckpt_path = tmp_path / "last.pt"
    save_checkpoint_atomic(
        ckpt_path,
        model=model,
        optimizer=opt,
        scheduler=sched,
        step=1,
        epoch=0,
        best_val_loss=4.2,
        config=cfg.to_dict(),
        tokenizer_sha256="abc123",
        mlflow_run_id="run_xyz",
    )
    assert ckpt_path.exists()
    assert not ckpt_path.with_suffix(".pt.tmp").exists()

    model2 = TinyLLM(cfg)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_checkpoint(ckpt_path, model2, expected_tokenizer_sha256="wrong")

    opt2 = build_optimizer(model2, lr=1e-3, weight_decay=0.1, use_fused=False)
    sched2 = WarmupCosineLR(opt2, warmup_steps=1, total_steps=2, base_lr=1.0)
    meta = load_checkpoint(
        ckpt_path, model2, expected_tokenizer_sha256="abc123", optimizer=opt2, scheduler=sched2
    )
    assert meta["step"] == 1
    assert meta["mlflow_run_id"] == "run_xyz"
    assert sched2.step_num == 1


def test_exact_pretrain_resume_loss_parity(tmp_path: Path) -> None:
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    rng = np.random.default_rng(0)
    rng.integers(0, 64, size=1024, dtype=np.uint16).tofile(train_bin)
    rng.integers(0, 64, size=256, dtype=np.uint16).tofile(val_bin)

    db_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    model_cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=1, n_heads=2, d_ff=64, context_len=16)

    def _cfg(out_name: str, max_steps: int) -> TrainConfig:
        return TrainConfig(
            run_name=out_name,
            model_config_path=None,
            train_bin=str(train_bin),
            val_bin=str(val_bin),
            manifest_path=str(tmp_path / "no_manifest.json"),
            tokenizer_type="byte",
            tokenizer_dir=None,
            out_dir=str(tmp_path / out_name),
            tracking_uri=db_uri,
            seed=7,
            precision="fp32",
            tf32=False,
            fused_adamw=False,
            gradient_checkpointing=False,
            micro_batch=2,
            grad_accum=2,
            epochs=2,
            max_steps=max_steps,
            lr=1e-3,
            warmup_frac=0.25,
            min_lr_ratio=0.1,
            weight_decay=0.1,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
            grad_clip=1.0,
            num_workers=0,
            log_every=1,
            eval_every=10,
            eval_batches=2,
            save_every=3,
            early_stop_patience=0,
            log_best_checkpoint=False,
        )

    logs_dir = tmp_path / "logs"
    full = run_pretrain(_cfg("full", 6), model_cfg, force_cpu=True, logs_dir=logs_dir)
    part1 = run_pretrain(
        _cfg("resumed", 6), model_cfg, stop_after_step=3, force_cpu=True, logs_dir=logs_dir
    )
    part2 = run_pretrain(
        _cfg("resumed", 6), model_cfg, resume=True, force_cpu=True, logs_dir=logs_dir
    )

    assert part2["run_id"] == part1["run_id"]
    assert part2["last_train_loss"] == pytest.approx(full["last_train_loss"], abs=1e-5)
