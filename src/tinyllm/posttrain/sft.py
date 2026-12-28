from __future__ import annotations

import json
import math
import random
import re
import signal
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from tinyllm.config import ModelConfig
from tinyllm.data.tinystories_instruct import InstructExample, build_sft_sequence, read_jsonl
from tinyllm.eval import distinct_token_ratio, is_proper_ending, repeated_ngram_rate, required_word_inclusion
from tinyllm.infer import generate
from tinyllm.model import TinyLLM
from tinyllm.tokenizer import BPETokenizer
from tinyllm.tracking import MLflowTracker, close_run_logging, configure_run_logging, get_logger
from tinyllm.train import WarmupCosineLR, build_optimizer, load_checkpoint, save_checkpoint_atomic

_logger = get_logger("posttrain.sft")
_NORM_RE = re.compile(r"[^a-z0-9\s]")


def token_f1(pred: str, gold: str) -> float:
    p_toks = _NORM_RE.sub(" ", pred.lower()).split()
    g_toks = _NORM_RE.sub(" ", gold.lower()).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(g_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


class SFTDataset(Dataset):
    """Tokenizes InstructExamples once with exact response-only loss masking."""

    def __init__(
        self,
        examples: list[InstructExample],
        tokenizer: BPETokenizer,
        context_len: int,
        sort_by_curriculum: bool = False,
    ) -> None:
        super().__init__()
        ordered = (
            sorted(examples, key=lambda ex: ex.difficulty) if sort_by_curriculum else list(examples)
        )
        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.dropped_too_long = 0
        for ex in ordered:
            p_ids = tokenizer.encode(ex.prompt)
            r_ids = tokenizer.encode(ex.story)
            built = build_sft_sequence(
                prompt_ids=p_ids,
                response_ids=r_ids,
                user_id=tokenizer.user_id,
                assistant_id=tokenizer.assistant_id,
                eos_id=tokenizer.eos_id,
                pad_id=tokenizer.pad_id,
                context_len=context_len,
            )
            if built is None:
                self.dropped_too_long += 1
                continue
            x, y = built
            self.samples.append(
                (torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long))
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _eval_response_loss(
    model: TinyLLM,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    max_batches: int | None = None,
) -> float:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_active_tokens = 0
    try:
        for i, (xb, yb) in enumerate(val_loader):
            if max_batches is not None and i >= max_batches:
                break
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            n_active = int((yb != -100).sum().item())
            if n_active == 0:
                continue
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype if amp_dtype is not None else torch.float32,
                enabled=(amp_dtype is not None and device.type == "cuda"),
            ):
                _, loss, _, _ = model(xb, targets=yb, ignore_index=-100, include_aux_loss=False)
            assert loss is not None
            total_loss += float(loss.item()) * n_active
            total_active_tokens += n_active
    finally:
        if was_training:
            model.train()
    return total_loss / max(total_active_tokens, 1)


@torch.no_grad()
def evaluate_sft_generations(
    model: TinyLLM,
    tokenizer: BPETokenizer,
    examples: list[InstructExample],
    seeds: list[int],
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    device: torch.device,
    use_chat_tags: bool = True,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    was_training = model.training
    model.eval()
    seed_word_inc: list[float] = []
    seed_f1: list[float] = []
    seed_rep3: list[float] = []
    seed_dist: list[float] = []
    seed_end: list[float] = []
    samples: list[dict[str, Any]] = []

    try:
        for seed in seeds:
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

            word_vals, f1_vals, rep3_vals, dist_vals, end_vals = [], [], [], [], []
            for ex in examples:
                p_ids = tokenizer.encode(ex.prompt)
                if use_chat_tags:
                    in_ids = [tokenizer.user_id] + p_ids + [tokenizer.assistant_id]
                else:
                    in_ids = p_ids
                idx = torch.tensor([in_ids], dtype=torch.long, device=device)
                out = generate(
                    model,
                    idx,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    eos_id=tokenizer.eos_id,
                    use_kv_cache=True,
                )
                gen_ids = out[0].tolist()[len(in_ids) :]
                ended_eos = False
                if tokenizer.eos_id in gen_ids:
                    cut = gen_ids.index(tokenizer.eos_id)
                    gen_ids = gen_ids[:cut]
                    ended_eos = True
                gen_text = tokenizer.decode(gen_ids)
                w_inc = required_word_inclusion(gen_text, ex.words)
                f1 = token_f1(gen_text, ex.story)
                rep3 = repeated_ngram_rate(gen_ids, n=3)
                dist = distinct_token_ratio(gen_ids)
                proper = is_proper_ending(gen_text, ended_with_eos=ended_eos)

                word_vals.append(w_inc)
                f1_vals.append(f1)
                rep3_vals.append(rep3)
                dist_vals.append(dist)
                end_vals.append(float(proper))
                samples.append(
                    {
                        "seed": seed,
                        "words": ex.words,
                        "prompt": ex.prompt,
                        "completion": gen_text,
                        "gold": ex.story,
                        "word_inclusion": w_inc,
                        "token_f1": f1,
                        "rep3": rep3,
                        "distinct": dist,
                        "ended_with_eos": ended_eos,
                    }
                )

            n = max(len(examples), 1)
            seed_word_inc.append(sum(word_vals) / n)
            seed_f1.append(sum(f1_vals) / n)
            seed_rep3.append(sum(rep3_vals) / n)
            seed_dist.append(sum(dist_vals) / n)
            seed_end.append(sum(end_vals) / n)
    finally:
        if was_training:
            model.train()

    def _ms(vals: list[float]) -> tuple[float, float]:
        if len(vals) <= 1:
            return (vals[0] if vals else 0.0), 0.0
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
        return mean, math.sqrt(var)

    wm, ws = _ms(seed_word_inc)
    fm, fs = _ms(seed_f1)
    rm, rs = _ms(seed_rep3)
    dm, ds = _ms(seed_dist)
    em, es = _ms(seed_end)
    return (
        {
            "word_inclusion_mean": wm,
            "word_inclusion_std": ws,
            "token_f1_mean": fm,
            "token_f1_std": fs,
            "rep3_mean": rm,
            "rep3_std": rs,
            "distinct_mean": dm,
            "distinct_std": ds,
            "proper_ending_mean": em,
            "proper_ending_std": es,
        },
        samples,
    )


def run_sft(
    cfg: dict[str, Any],
    resume: bool = False,
    max_steps_override: int | None = None,
    out_dir_override: str | None = None,
    force_cpu: bool = False,
    config_path: str | None = None,
    logs_dir: str | Path = "logs",
) -> dict[str, Any]:
    run_name = str(cfg["run_name"])
    log_path = configure_run_logging(run_name, logs_dir=logs_dir)
    seed = int(cfg["seed"])
    _set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
    if device.type == "cuda" and cfg.get("tf32", True):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    precision = str(cfg.get("precision", "bf16"))
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and precision == "bf16") else None

    tokenizer = BPETokenizer.load(cfg["tokenizer_dir"])
    assert tokenizer.sha256 is not None

    base_ckpt = torch.load(cfg["base_ckpt"], map_location="cpu", weights_only=False)
    if base_ckpt.get("tokenizer_sha256") != tokenizer.sha256:
        raise ValueError("Base checkpoint tokenizer sha256 mismatch!")
    model_cfg = ModelConfig(**base_ckpt["config"])
    parent_run_id = str(base_ckpt.get("mlflow_run_id", "none"))

    model = TinyLLM(model_cfg).to(device)
    model.load_state_dict(base_ckpt["model"], strict=True)

    curriculum = bool(cfg.get("curriculum", True))
    train_examples = read_jsonl(cfg["train_jsonl"])
    val_examples = read_jsonl(cfg["val_jsonl"])
    train_ds = SFTDataset(
        train_examples,
        tokenizer=tokenizer,
        context_len=model_cfg.context_len,
        sort_by_curriculum=curriculum,
    )
    val_ds = SFTDataset(
        val_examples,
        tokenizer=tokenizer,
        context_len=model_cfg.context_len,
        sort_by_curriculum=False,
    )
    _logger.info(
        "Loaded SFT datasets: train=%d (dropped=%d), val=%d (dropped=%d), curriculum=%s, base=%s",
        len(train_ds),
        train_ds.dropped_too_long,
        len(val_ds),
        val_ds.dropped_too_long,
        curriculum,
        cfg["base_ckpt"],
    )

    micro_batch = int(cfg["micro_batch"])
    grad_accum = int(cfg["grad_accum"])
    epochs = int(cfg["epochs"])
    val_loader = DataLoader(val_ds, batch_size=micro_batch, shuffle=False, drop_last=False)

    steps_per_epoch = max(1, (len(train_ds) // micro_batch) // grad_accum)
    total_steps = (
        max_steps_override
        if max_steps_override is not None
        else (int(cfg["max_steps"]) if cfg.get("max_steps") is not None else epochs * steps_per_epoch)
    )
    warmup_steps = max(1, int(math.ceil(total_steps * float(cfg["warmup_frac"]))))

    optimizer = build_optimizer(
        model,
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
        betas=(float(cfg["beta1"]), float(cfg["beta2"])),
        eps=float(cfg["eps"]),
        use_fused=bool(cfg.get("fused_adamw", True)),
    )
    scheduler = WarmupCosineLR(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        base_lr=float(cfg["lr"]),
        min_lr_ratio=float(cfg["min_lr_ratio"]),
    )

    out_dir = Path(out_dir_override or cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = out_dir / "last.pt"
    best_ckpt = out_dir / "best.pt"

    step = 0
    best_val_loss = float("inf")
    resume_run_id: str | None = None
    if resume and last_ckpt.exists():
        ckpt = load_checkpoint(
            last_ckpt,
            model=model,
            expected_tokenizer_sha256=tokenizer.sha256,
            optimizer=optimizer,
            scheduler=scheduler,
            restore_rng=True,
        )
        step = int(ckpt["step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        resume_run_id = ckpt.get("mlflow_run_id")

    manifest_path = Path(cfg.get("data_manifest_path", "data/sft/manifest.json"))
    data_sha = (
        json.loads(manifest_path.read_text(encoding="utf-8"))["splits"]["train"]["sha256"]
        if manifest_path.exists()
        else "unknown"
    )

    tracker = MLflowTracker(
        experiment="sft",
        tracking_uri=str(cfg["tracking_uri"]),
        run_name=run_name,
    )
    run_id = tracker.start(
        resume_run_id=resume_run_id,
        config={"sft": cfg, "model": model_cfg.to_dict()},
        data_sha256=data_sha,
        tokenizer_sha256=tokenizer.sha256,
        seed=seed,
        param_count=model.count_parameters(unique_only=True),
        active_param_count=model.count_active_parameters(),
        parent_run_id=parent_run_id,
    )

    save_requested = {"flag": False}

    def _on_sig(_s, _f) -> None:
        save_requested["flag"] = True

    old_int = signal.signal(signal.SIGINT, _on_sig)
    old_term = signal.signal(signal.SIGTERM, _on_sig)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    log_every = int(cfg["log_every"])
    eval_every = int(cfg["eval_every"])
    save_every = int(cfg["save_every"])
    grad_clip = float(cfg["grad_clip"])
    start_t = time.perf_counter()
    last_train_loss = float("nan")
    current_epoch = 0

    try:
        model.train()
        epoch = 0
        while step < total_steps and not save_requested["flag"]:
            current_epoch = epoch
            # Curriculum keeps easy->hard order on epoch 0, then shuffles gently on later epochs.
            shuffle_epoch = (not curriculum) or (epoch > 0)
            g = torch.Generator()
            g.manual_seed(seed + epoch)
            loader = DataLoader(
                train_ds,
                batch_size=micro_batch,
                shuffle=shuffle_epoch,
                drop_last=True,
                generator=g if shuffle_epoch else None,
                num_workers=int(cfg.get("num_workers", 0)),
                pin_memory=(device.type == "cuda"),
            )
            micro_count = 0
            loss_accum = 0.0
            optimizer.zero_grad(set_to_none=True)

            for xb, yb in loader:
                if step >= total_steps or save_requested["flag"]:
                    break
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype if amp_dtype is not None else torch.float32,
                    enabled=(amp_dtype is not None and device.type == "cuda"),
                ):
                    _, loss, _, _ = model(xb, targets=yb, ignore_index=-100, include_aux_loss=True)
                assert loss is not None
                (loss / grad_accum).backward()
                loss_accum += float(loss.item())
                micro_count += 1
                if micro_count < grad_accum:
                    continue

                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item()
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                lr = scheduler.step()
                step += 1
                last_train_loss = loss_accum / grad_accum
                micro_count = 0
                loss_accum = 0.0

                if step == 1 or step % log_every == 0 or step == total_steps:
                    vram_mb = (
                        torch.cuda.max_memory_allocated(device) / (1024**2)
                        if device.type == "cuda"
                        else 0.0
                    )
                    tracker.log_metrics(
                        {
                            "train_loss": last_train_loss,
                            "lr": lr,
                            "grad_norm": grad_norm,
                            "peak_vram_mb": vram_mb,
                        },
                        step=step,
                    )
                    _logger.info(
                        "step %4d/%d (ep %d) | loss %.4f | lr %.2e | grad %.3f | vram %.0f MiB",
                        step,
                        total_steps,
                        epoch,
                        last_train_loss,
                        lr,
                        grad_norm,
                        vram_mb,
                    )

                if step % eval_every == 0 or step == total_steps:
                    val_loss = _eval_response_loss(model, val_loader, device, amp_dtype)
                    tracker.log_metrics({"val_response_loss": val_loss}, step=step)
                    _logger.info("  eval @ %4d | val_response_loss %.4f", step, val_loss)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_checkpoint_atomic(
                            best_ckpt,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=step,
                            epoch=epoch,
                            best_val_loss=best_val_loss,
                            config=model_cfg.to_dict(),
                            tokenizer_sha256=tokenizer.sha256,
                            mlflow_run_id=run_id,
                        )

                if step % save_every == 0:
                    save_checkpoint_atomic(
                        last_ckpt,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        step=step,
                        epoch=epoch,
                        best_val_loss=best_val_loss,
                        config=model_cfg.to_dict(),
                        tokenizer_sha256=tokenizer.sha256,
                        mlflow_run_id=run_id,
                    )

            epoch += 1

        save_checkpoint_atomic(
            last_ckpt,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=step,
            epoch=current_epoch,
            best_val_loss=best_val_loss,
            config=model_cfg.to_dict(),
            tokenizer_sha256=tokenizer.sha256,
            mlflow_run_id=run_id,
        )
        elapsed_s = time.perf_counter() - start_t
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        )
        _logger.info(
            "Done SFT: step=%d | elapsed=%.1fs | peak_vram=%.0f MiB | best_val_response_loss=%.4f",
            step,
            elapsed_s,
            peak_vram_mb,
            best_val_loss,
        )
        if config_path and Path(config_path).exists():
            tracker.log_artifact(config_path)
        if bool(cfg.get("log_best_checkpoint", True)) and best_ckpt.exists():
            tracker.log_artifact(best_ckpt)
        if log_path.exists():
            tracker.log_artifact(log_path, artifact_path="logs")
        tracker.end(status="FINISHED")
        return {
            "run_id": run_id,
            "step": step,
            "best_val_response_loss": best_val_loss,
            "peak_vram_mb": peak_vram_mb,
            "elapsed_s": elapsed_s,
        }
    except Exception:
        _logger.exception("SFT run failed")
        tracker.end(status="FAILED")
        raise
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        close_run_logging()
