from __future__ import annotations

import json
import math
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from tinyllm.config import ModelConfig, TrainConfig
from tinyllm.data import MemmapDataset
from tinyllm.eval import bits_per_byte, perplexity
from tinyllm.model import HybridFFN, MoE, TinyLLM
from tinyllm.tokenizer import BPETokenizer
from tinyllm.tracking import MLflowTracker, close_run_logging, configure_run_logging, get_logger

from .checkpoint import load_checkpoint, save_checkpoint_atomic
from .optim import build_optimizer
from .schedule import WarmupCosineLR

_logger = get_logger("train.loop")


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_tokenizer_sha(cfg: TrainConfig) -> str:
    if cfg.tokenizer_type == "byte":
        return "byte-utf8-256"
    if cfg.tokenizer_dir is None:
        raise ValueError("tokenizer_dir must be set when tokenizer_type == 'bpe'")
    tok = BPETokenizer.load(cfg.tokenizer_dir)
    assert tok.sha256 is not None
    return tok.sha256


def _resolve_val_bpt(manifest_path: str, tokenizer_type: str) -> float:
    if tokenizer_type == "byte":
        return 1.0
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    raw_bytes = float(manifest["interim_splits"]["val"]["bytes"])
    tok_count = float(manifest["processed_bpe"]["splits"]["val"]["tokens"])
    return raw_bytes / max(tok_count, 1.0)


def _resolve_data_sha(manifest_path: str, tokenizer_type: str) -> str:
    p = Path(manifest_path)
    if not p.exists():
        return "unknown"
    manifest = json.loads(p.read_text(encoding="utf-8"))
    key = "processed_bpe" if tokenizer_type == "bpe" else "processed_byte"
    if key in manifest:
        return str(manifest[key]["splits"]["train"]["sha256"])
    return "unknown"


@torch.no_grad()
def _evaluate_val(
    model: TinyLLM,
    val_loader: DataLoader,
    max_batches: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    val_bpt: float,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    try:
        for i, (xb, yb) in enumerate(val_loader):
            if i >= max_batches:
                break
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype if amp_dtype is not None else torch.float32,
                enabled=(amp_dtype is not None and device.type == "cuda"),
            ):
                _, loss, _, _ = model(xb, targets=yb, include_aux_loss=False)
            assert loss is not None
            n_tok = int(yb.numel())
            total_loss += float(loss.item()) * n_tok
            total_tokens += n_tok
    finally:
        if was_training:
            model.train()

    avg_loss = total_loss / max(total_tokens, 1)
    return {
        "val_loss": avg_loss,
        "val_perplexity": perplexity(avg_loss),
        "val_bpb": bits_per_byte(avg_loss, val_bpt),
    }


def _collect_moe_loads_per_layer(model: TinyLLM) -> list[list[float]]:
    loads: list[list[float]] = []
    for blk in model.blocks:
        ffn = blk.ffn
        moe_layer = ffn if isinstance(ffn, MoE) else ffn.moe if isinstance(ffn, HybridFFN) else None
        if moe_layer is not None and moe_layer.last_load is not None:
            loads.append([float(v) for v in moe_layer.last_load.tolist()])
    return loads


def _collect_moe_stats(model: TinyLLM) -> dict[str, float]:
    per_layer = _collect_moe_loads_per_layer(model)
    if not per_layer:
        return {}
    flat = [v for row in per_layer for v in row]
    num_experts = len(per_layer[0])
    stats: dict[str, float] = {
        "moe_load_min": min(flat),
        "moe_load_max": max(flat),
    }
    for e in range(num_experts):
        stats[f"moe_exp{e}_load_mean"] = sum(row[e] for row in per_layer) / len(per_layer)
    drops: list[float] = []
    for blk in model.blocks:
        ffn = blk.ffn
        moe_layer = ffn if isinstance(ffn, MoE) else ffn.moe if isinstance(ffn, HybridFFN) else None
        if moe_layer is not None and moe_layer.last_drop_frac is not None:
            drops.append(float(moe_layer.last_drop_frac.item()))
    if drops:
        stats["moe_drop_frac"] = sum(drops) / len(drops)
    return stats


def _make_epoch_loader(
    train_ds: MemmapDataset,
    batch_size: int,
    seed: int,
    epoch: int,
    skip_batches: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed + epoch)
    perm = torch.randperm(len(train_ds), generator=g).tolist()
    usable = (len(perm) // batch_size) * batch_size
    start_idx = skip_batches * batch_size
    subset = Subset(train_ds, perm[start_idx:usable])
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def run_pretrain(
    cfg: TrainConfig,
    model_cfg: ModelConfig,
    resume: bool = False,
    overfit_one_batch: bool = False,
    max_steps_override: int | None = None,
    stop_after_step: int | None = None,
    out_dir_override: str | None = None,
    force_cpu: bool = False,
    config_path: str | None = None,
    parent_run_id: str | None = None,
    logs_dir: str | Path = "logs",
) -> dict[str, float | str]:
    run_label = cfg.run_name if not overfit_one_batch else f"{cfg.run_name}_overfit"
    log_path = configure_run_logging(run_label, logs_dir=logs_dir)
    _set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
    _logger.info(
        "Starting pretrain: run=%s device=%s precision=%s micro_batch=%d grad_accum=%d resume=%s",
        run_label,
        device,
        cfg.precision,
        cfg.micro_batch,
        cfg.grad_accum,
        resume,
    )

    if device.type == "cuda" and cfg.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    amp_dtype: torch.dtype | None = None
    use_scaler = False
    if device.type == "cuda":
        if cfg.precision == "bf16":
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("precision='bf16' requested, but GPU reports bf16 unsupported.")
            amp_dtype = torch.bfloat16
        elif cfg.precision == "fp16":
            amp_dtype = torch.float16
            use_scaler = True

    tok_sha = _resolve_tokenizer_sha(cfg)
    data_sha = _resolve_data_sha(cfg.manifest_path, cfg.tokenizer_type)
    val_bpt = _resolve_val_bpt(cfg.manifest_path, cfg.tokenizer_type)

    out_dir = Path(out_dir_override or cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt_path = out_dir / "last.pt"
    best_ckpt_path = out_dir / "best.pt"

    train_ds = MemmapDataset(cfg.train_bin, context_len=model_cfg.context_len)
    val_ds = MemmapDataset(cfg.val_bin, context_len=model_cfg.context_len)
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.micro_batch,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    micro_per_epoch = len(train_ds) // cfg.micro_batch
    if micro_per_epoch < cfg.grad_accum:
        raise ValueError(
            f"Train dataset too small ({len(train_ds)} chunks) for micro_batch={cfg.micro_batch} "
            f"and grad_accum={cfg.grad_accum}"
        )
    steps_per_epoch = micro_per_epoch // cfg.grad_accum
    if max_steps_override is not None:
        total_steps = max_steps_override
    elif cfg.max_steps is not None:
        total_steps = cfg.max_steps
    else:
        total_steps = cfg.epochs * steps_per_epoch

    warmup_steps = max(1, int(math.ceil(total_steps * cfg.warmup_frac)))

    model = TinyLLM(model_cfg).to(device)
    if cfg.gradient_checkpointing:
        if model_cfg.mlp in ("moe", "hybrid"):
            raise ValueError("gradient_checkpointing is not supported with MoE auxiliary loss yet.")
        model.gradient_checkpointing = True

    optimizer = build_optimizer(
        model,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        use_fused=cfg.fused_adamw,
    )
    scheduler = WarmupCosineLR(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        base_lr=cfg.lr,
        min_lr_ratio=cfg.min_lr_ratio,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    step = 0
    best_val_loss = float("inf")
    resume_run_id: str | None = None
    if resume:
        if not last_ckpt_path.exists():
            raise FileNotFoundError(f"Cannot resume: {last_ckpt_path} does not exist.")
        ckpt = load_checkpoint(
            last_ckpt_path,
            model=model,
            expected_tokenizer_sha256=tok_sha,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            restore_rng=True,
            strict=True,
        )
        step = int(ckpt["step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        resume_run_id = ckpt.get("mlflow_run_id")

    tracker = MLflowTracker(
        experiment="pretrain",
        tracking_uri=cfg.tracking_uri,
        run_name=cfg.run_name if not overfit_one_batch else f"{cfg.run_name}_overfit",
    )
    run_id = tracker.start(
        resume_run_id=resume_run_id,
        config={"train": cfg.to_dict(), "model": model_cfg.to_dict()},
        data_sha256=data_sha,
        tokenizer_sha256=tok_sha,
        seed=cfg.seed,
        param_count=model.count_parameters(unique_only=True),
        active_param_count=model.count_active_parameters(),
        parent_run_id=parent_run_id,
    )

    save_requested = {"flag": False}

    def _on_signal(_sig, _frame) -> None:
        save_requested["flag"] = True

    old_sigint = signal.signal(signal.SIGINT, _on_signal)
    old_sigterm = signal.signal(signal.SIGTERM, _on_signal)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    tokens_per_opt_step = cfg.micro_batch * cfg.grad_accum * model_cfg.context_len
    total_run_tokens = 0
    run_start_t = time.perf_counter()
    last_train_loss = float("nan")
    bad_evals = 0
    current_epoch = 0

    try:
        model.train()
        if overfit_one_batch:
            first_loader = _make_epoch_loader(
                train_ds, cfg.micro_batch, cfg.seed, 0, 0, 0, (device.type == "cuda")
            )
            fixed_xb, fixed_yb = next(iter(first_loader))
            fixed_xb = fixed_xb.to(device)
            fixed_yb = fixed_yb.to(device)

            while step < total_steps:
                step_t0 = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype if amp_dtype is not None else torch.float32,
                    enabled=(amp_dtype is not None and device.type == "cuda"),
                ):
                    _, loss, _, aux_loss = model(fixed_xb, targets=fixed_yb)
                assert loss is not None
                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
                    optimizer.step()
                lr = scheduler.step()
                step += 1
                last_train_loss = float(loss.item())
                step_tok = int(fixed_yb.numel())
                total_run_tokens += step_tok
                if step == 1 or step % cfg.log_every == 0 or step == total_steps:
                    dt = max(time.perf_counter() - step_t0, 1e-6)
                    tps = step_tok / dt
                    vram_mb = (
                        torch.cuda.max_memory_allocated(device) / (1024**2)
                        if device.type == "cuda"
                        else 0.0
                    )
                    metrics = {
                        "train_loss": last_train_loss,
                        "lr": lr,
                        "grad_norm": grad_norm,
                        "tokens_per_sec": tps,
                        "peak_vram_mb": vram_mb,
                    }
                    if aux_loss is not None:
                        metrics["moe_aux_loss"] = float(aux_loss.item())
                    tracker.log_metrics(metrics, step=step)
                    _logger.info(
                        "[overfit] step %4d/%d | loss %.4f | lr %.2e | grad %.3f | %s tok/s | vram %.0f MiB",
                        step,
                        total_steps,
                        last_train_loss,
                        lr,
                        grad_norm,
                        f"{tps:,.0f}",
                        vram_mb,
                    )
        else:
            micro_per_opt_epoch = steps_per_epoch * cfg.grad_accum
            start_micro_global = step * cfg.grad_accum
            start_epoch = start_micro_global // micro_per_opt_epoch
            skip_in_first_epoch = start_micro_global % micro_per_opt_epoch

            epoch = start_epoch
            stopped_early = False
            while step < total_steps and not stopped_early:
                current_epoch = epoch
                skip = skip_in_first_epoch if epoch == start_epoch else 0
                loader = _make_epoch_loader(
                    train_ds,
                    batch_size=cfg.micro_batch,
                    seed=cfg.seed,
                    epoch=epoch,
                    skip_batches=skip,
                    num_workers=cfg.num_workers,
                    pin_memory=(device.type == "cuda"),
                )
                micro_count = 0
                loss_accum = 0.0
                aux_accum = 0.0
                has_aux = False
                step_t0 = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)

                for xb, yb in loader:
                    if (
                        step >= total_steps
                        or (stop_after_step is not None and step >= stop_after_step)
                        or save_requested["flag"]
                    ):
                        break
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    with torch.autocast(
                        device_type=device.type,
                        dtype=amp_dtype if amp_dtype is not None else torch.float32,
                        enabled=(amp_dtype is not None and device.type == "cuda"),
                    ):
                        _, loss, _, aux_loss = model(xb, targets=yb)
                    assert loss is not None
                    scaled_loss = loss / cfg.grad_accum
                    if use_scaler:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                    loss_accum += float(loss.item())
                    if aux_loss is not None:
                        aux_accum += float(aux_loss.item())
                        has_aux = True
                    micro_count += 1

                    if micro_count < cfg.grad_accum:
                        continue

                    if use_scaler:
                        scaler.unscale_(optimizer)
                        grad_norm = float(
                            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
                        )
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        grad_norm = float(
                            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
                        )
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    lr = scheduler.step()
                    step += 1

                    dt = max(time.perf_counter() - step_t0, 1e-6)
                    tps = tokens_per_opt_step / dt
                    total_run_tokens += tokens_per_opt_step
                    last_train_loss = loss_accum / cfg.grad_accum
                    avg_aux = aux_accum / cfg.grad_accum if has_aux else None

                    micro_count = 0
                    loss_accum = 0.0
                    aux_accum = 0.0
                    has_aux = False
                    step_t0 = time.perf_counter()

                    if step == 1 or step % cfg.log_every == 0 or step == total_steps:
                        vram_mb = (
                            torch.cuda.max_memory_allocated(device) / (1024**2)
                            if device.type == "cuda"
                            else 0.0
                        )
                        metrics = {
                            "train_loss": last_train_loss,
                            "lr": lr,
                            "grad_norm": grad_norm,
                            "tokens_per_sec": tps,
                            "peak_vram_mb": vram_mb,
                        }
                        if avg_aux is not None:
                            metrics["moe_aux_loss"] = avg_aux
                        metrics.update(_collect_moe_stats(model))
                        tracker.log_metrics(metrics, step=step)
                        _logger.info(
                            "step %5d/%d (ep %d) | loss %.4f | lr %.2e | grad %.3f | %s tok/s | vram %.0f MiB",
                            step,
                            total_steps,
                            epoch,
                            last_train_loss,
                            lr,
                            grad_norm,
                            f"{tps:,.0f}",
                            vram_mb,
                        )

                    if cfg.eval_every > 0 and (step % cfg.eval_every == 0 or step == total_steps):
                        val_metrics = _evaluate_val(
                            model,
                            val_loader,
                            max_batches=cfg.eval_batches,
                            device=device,
                            amp_dtype=amp_dtype,
                            val_bpt=val_bpt,
                        )
                        tracker.log_metrics(val_metrics, step=step)
                        vloss = val_metrics["val_loss"]
                        _logger.info(
                            "  eval @ %5d | val_loss %.4f | ppl %.2f | bpb %.4f",
                            step,
                            vloss,
                            val_metrics["val_perplexity"],
                            val_metrics["val_bpb"],
                        )
                        if vloss < best_val_loss:
                            best_val_loss = vloss
                            bad_evals = 0
                            save_checkpoint_atomic(
                                best_ckpt_path,
                                model=model,
                                optimizer=optimizer,
                                scheduler=scheduler,
                                step=step,
                                epoch=epoch,
                                best_val_loss=best_val_loss,
                                config=model_cfg.to_dict(),
                                tokenizer_sha256=tok_sha,
                                mlflow_run_id=run_id,
                                scaler=scaler,
                            )
                        else:
                            bad_evals += 1
                            if cfg.early_stop_patience > 0 and bad_evals >= cfg.early_stop_patience:
                                _logger.warning(
                                    "Early stopping at step %d: no val improvement for %d evals.",
                                    step,
                                    bad_evals,
                                )
                                stopped_early = True
                                break

                    if cfg.save_every > 0 and step % cfg.save_every == 0:
                        save_checkpoint_atomic(
                            last_ckpt_path,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=step,
                            epoch=epoch,
                            best_val_loss=best_val_loss,
                            config=model_cfg.to_dict(),
                            tokenizer_sha256=tok_sha,
                            mlflow_run_id=run_id,
                            scaler=scaler,
                        )

                if save_requested["flag"] or (stop_after_step is not None and step >= stop_after_step):
                    _logger.info("Saving checkpoint atomically at step %d and exiting.", step)
                    break
                epoch += 1

        if not overfit_one_batch:
            save_checkpoint_atomic(
                last_ckpt_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                epoch=current_epoch,
                best_val_loss=best_val_loss,
                config=model_cfg.to_dict(),
                tokenizer_sha256=tok_sha,
                mlflow_run_id=run_id,
                scaler=scaler,
            )

        elapsed_s = max(time.perf_counter() - run_start_t, 1e-6)
        mean_tps = total_run_tokens / elapsed_s
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        )
        proj_epoch_min = (steps_per_epoch * tokens_per_opt_step / max(mean_tps, 1.0)) / 60.0

        _logger.info(
            "Done: step=%d | elapsed=%.1fs | mean_tps=%s tok/s | peak_vram=%.0f MiB | "
            "best_val_loss=%.4f | projected_1_epoch=%.1f min",
            step,
            elapsed_s,
            f"{mean_tps:,.0f}",
            peak_vram_mb,
            best_val_loss,
            proj_epoch_min,
        )

        if config_path is not None and Path(config_path).exists():
            tracker.log_artifact(config_path)
        moe_loads = _collect_moe_loads_per_layer(model)
        if moe_loads:
            usage_path = out_dir / "moe_expert_usage.json"
            usage_path.write_text(
                json.dumps({"step": step, "per_layer_load": moe_loads}, indent=2),
                encoding="utf-8",
            )
            tracker.log_artifact(usage_path)
        if cfg.log_best_checkpoint and best_ckpt_path.exists() and not overfit_one_batch:
            tracker.log_artifact(best_ckpt_path)
        if log_path.exists():
            tracker.log_artifact(log_path, artifact_path="logs")

        tracker.end(status="FINISHED")
        return {
            "run_id": run_id,
            "step": float(step),
            "last_train_loss": last_train_loss,
            "best_val_loss": best_val_loss,
            "mean_tokens_per_sec": mean_tps,
            "peak_vram_mb": peak_vram_mb,
            "projected_epoch_min": proj_epoch_min,
        }
    except Exception:
        _logger.exception("Pretrain run failed")
        tracker.end(status="FAILED")
        raise
    finally:
        signal.signal(signal.SIGINT, old_sigint)
        signal.signal(signal.SIGTERM, old_sigterm)
        close_run_logging()
