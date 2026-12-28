from __future__ import annotations

import json
import math
import random
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from tinyllm.config import ModelConfig
from tinyllm.data.preferences import PrefPair, read_pref_jsonl, strip_eos_marker
from tinyllm.model import TinyLLM
from tinyllm.tokenizer import BPETokenizer
from tinyllm.tracking import MLflowTracker, close_run_logging, configure_run_logging, get_logger
from tinyllm.train import WarmupCosineLR, build_optimizer, load_checkpoint, save_checkpoint_atomic

_logger = get_logger("posttrain.reward")


def encode_rm_input(
    tokenizer: BPETokenizer,
    prompt: str,
    response: str,
    context_len: int,
) -> tuple[list[int], int]:
    """Encode `(prompt, response)` for RM with EOS stripped and right-padded.

    Stripping `<|endoftext|>` guarantees the RM cannot shortcut on end-of-story markers.
    Returns `(padded_ids, last_non_pad_index)`.
    """
    clean_resp = strip_eos_marker(response)
    p_ids = tokenizer.encode(prompt)
    r_ids = [tid for tid in tokenizer.encode(clean_resp) if tid != tokenizer.eos_id]
    prefix = [tokenizer.user_id] + p_ids + [tokenizer.assistant_id]
    max_resp = max(1, context_len - len(prefix))
    ids = (prefix + r_ids[:max_resp])[:context_len]
    last_idx = max(0, len(ids) - 1)
    pad_needed = context_len - len(ids)
    if pad_needed > 0:
        ids.extend([tokenizer.pad_id] * pad_needed)
    return ids, last_idx


class RewardModel(nn.Module):
    """Causal TinyLLM backbone + scalar head using last-non-pad-token pooling."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg
        self.block_size = cfg.context_len
        self.backbone = TinyLLM(cfg)
        self.score_head = nn.Linear(cfg.d_model, 1, bias=False)
        nn.init.normal_(self.score_head.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        last_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden, _, aux_loss = self.backbone.forward_hidden(idx)
        batch_indices = torch.arange(idx.size(0), device=idx.device)
        pooled = hidden[batch_indices, last_indices]  # causal last non-pad hidden state
        scores = self.score_head(pooled).squeeze(-1)
        return scores, aux_loss

    @torch.no_grad()
    def score_text(
        self,
        tokenizer: BPETokenizer,
        prompt: str,
        response: str,
        device: torch.device,
    ) -> float:
        was_training = self.training
        self.eval()
        try:
            ids, last_idx = encode_rm_input(tokenizer, prompt, response, self.block_size)
            x = torch.tensor([ids], dtype=torch.long, device=device)
            li = torch.tensor([last_idx], dtype=torch.long, device=device)
            score, _ = self(x, li)
            return float(score[0].item())
        finally:
            if was_training:
                self.train()

    def count_parameters(self, unique_only: bool = True) -> int:
        if not unique_only:
            return sum(p.numel() for p in self.parameters())
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            ptr = p.data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += p.numel()
        return total


def bradley_terry_loss(r_pos: torch.Tensor, r_neg: torch.Tensor) -> torch.Tensor:
    return F.softplus(-(r_pos - r_neg)).mean()


def margin_ranking_loss(
    r_pos: torch.Tensor, r_neg: torch.Tensor, margin: float = 1.0
) -> torch.Tensor:
    return F.margin_ranking_loss(r_pos, r_neg, torch.ones_like(r_pos), margin=margin)


class PrefPairDataset(Dataset):
    def __init__(
        self,
        pairs: list[PrefPair],
        tokenizer: BPETokenizer,
        context_len: int,
    ) -> None:
        super().__init__()
        self.items: list[tuple[torch.Tensor, int, torch.Tensor, int, str, int, int]] = []
        for p in pairs:
            pos_ids, pos_last = encode_rm_input(tokenizer, p.prompt, p.chosen, context_len)
            neg_ids, neg_last = encode_rm_input(tokenizer, p.prompt, p.rejected, context_len)
            self.items.append(
                (
                    torch.tensor(pos_ids, dtype=torch.long),
                    pos_last,
                    torch.tensor(neg_ids, dtype=torch.long),
                    neg_last,
                    p.neg_type,
                    len(p.chosen.split()),
                    len(p.rejected.split()),
                )
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        return self.items[idx]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_rm(
    model: RewardModel,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    margins: list[float] = []
    all_scores: list[float] = []
    all_lens: list[float] = []
    by_type_ok: dict[str, int] = {}
    by_type_n: dict[str, int] = {}

    try:
        for pos_x, pos_l, neg_x, neg_l, neg_types, pos_lens, neg_lens in val_loader:
            pos_x = pos_x.to(device, non_blocking=True)
            pos_l = pos_l.to(device, non_blocking=True)
            neg_x = neg_x.to(device, non_blocking=True)
            neg_l = neg_l.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype if amp_dtype is not None else torch.float32,
                enabled=(amp_dtype is not None and device.type == "cuda"),
            ):
                r_pos, _ = model(pos_x, pos_l)
                r_neg, _ = model(neg_x, neg_l)

            r_pos_f = r_pos.float().cpu().tolist()
            r_neg_f = r_neg.float().cpu().tolist()
            pl = pos_lens.tolist()
            nl = neg_lens.tolist()
            for rp, rn, nt, lp, ln in zip(r_pos_f, r_neg_f, neg_types, pl, nl):
                hit = int(rp > rn)
                correct += hit
                total += 1
                margins.append(rp - rn)
                all_scores.extend([rp, rn])
                all_lens.extend([float(lp), float(ln)])
                by_type_ok[nt] = by_type_ok.get(nt, 0) + hit
                by_type_n[nt] = by_type_n.get(nt, 0) + 1
    finally:
        if was_training:
            model.train()

    acc = correct / max(total, 1)
    margin_mean = float(np.mean(margins)) if margins else 0.0
    if len(all_scores) > 2 and np.std(all_scores) > 1e-8 and np.std(all_lens) > 1e-8:
        len_corr = float(np.corrcoef(all_scores, all_lens)[0, 1])
    else:
        len_corr = 0.0

    metrics: dict[str, float] = {
        "pair_accuracy": acc,
        "score_margin": margin_mean,
        "length_corr": len_corr,
    }
    for nt, n in sorted(by_type_n.items()):
        metrics[f"acc_{nt}"] = by_type_ok[nt] / max(n, 1)
    return metrics


def run_reward_training(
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

    init_ckpt = torch.load(cfg["init_ckpt"], map_location="cpu", weights_only=False)
    if init_ckpt.get("tokenizer_sha256") != tokenizer.sha256:
        raise ValueError("Init checkpoint tokenizer sha256 mismatch!")
    model_cfg = ModelConfig(**init_ckpt["config"])
    parent_run_id = str(init_ckpt.get("mlflow_run_id", "none"))

    model = RewardModel(model_cfg).to(device)
    model.backbone.load_state_dict(init_ckpt["model"], strict=True)

    train_pairs = read_pref_jsonl(cfg["train_jsonl"])
    val_pairs = read_pref_jsonl(cfg["val_jsonl"])
    train_ds = PrefPairDataset(train_pairs, tokenizer, model_cfg.context_len)
    val_ds = PrefPairDataset(val_pairs, tokenizer, model_cfg.context_len)

    micro_batch = int(cfg["micro_batch"])
    grad_accum = int(cfg["grad_accum"])
    epochs = int(cfg["epochs"])
    val_loader = DataLoader(val_ds, batch_size=micro_batch, shuffle=False)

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
    best_acc = -1.0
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
        best_acc = float(ckpt.get("best_val_loss", -1.0))
        resume_run_id = ckpt.get("mlflow_run_id")

    loss_type = str(cfg.get("loss_type", "bt"))
    margin = float(cfg.get("margin", 1.0))
    aux_coef = float(model_cfg.moe_aux_coef)

    tracker = MLflowTracker(
        experiment="reward",
        tracking_uri=str(cfg["tracking_uri"]),
        run_name=run_name,
    )
    run_id = tracker.start(
        resume_run_id=resume_run_id,
        config={"reward": cfg, "model": model_cfg.to_dict()},
        tokenizer_sha256=tokenizer.sha256,
        seed=seed,
        param_count=model.count_parameters(unique_only=True),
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

    try:
        model.train()
        epoch = 0
        while step < total_steps and not save_requested["flag"]:
            g = torch.Generator()
            g.manual_seed(seed + epoch)
            loader = DataLoader(
                train_ds,
                batch_size=micro_batch,
                shuffle=True,
                drop_last=True,
                generator=g,
                num_workers=0,
                pin_memory=(device.type == "cuda"),
            )
            micro_count = 0
            loss_accum = 0.0
            optimizer.zero_grad(set_to_none=True)

            for pos_x, pos_l, neg_x, neg_l, _, _, _ in loader:
                if step >= total_steps or save_requested["flag"]:
                    break
                pos_x = pos_x.to(device, non_blocking=True)
                pos_l = pos_l.to(device, non_blocking=True)
                neg_x = neg_x.to(device, non_blocking=True)
                neg_l = neg_l.to(device, non_blocking=True)

                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype if amp_dtype is not None else torch.float32,
                    enabled=(amp_dtype is not None and device.type == "cuda"),
                ):
                    r_pos, aux_p = model(pos_x, pos_l)
                    r_neg, aux_n = model(neg_x, neg_l)
                    if loss_type == "bt":
                        loss = bradley_terry_loss(r_pos.float(), r_neg.float())
                    elif loss_type == "margin":
                        loss = margin_ranking_loss(r_pos.float(), r_neg.float(), margin=margin)
                    else:
                        raise ValueError(f"Unsupported loss_type: {loss_type}")
                    if aux_p is not None and aux_n is not None:
                        loss = loss + aux_coef * 0.5 * (aux_p + aux_n)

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
                avg_loss = loss_accum / grad_accum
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
                            "train_loss": avg_loss,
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
                        avg_loss,
                        lr,
                        grad_norm,
                        vram_mb,
                    )

                if step % eval_every == 0 or step == total_steps:
                    metrics = evaluate_rm(model, val_loader, device, amp_dtype)
                    tracker.log_metrics({f"val_{k}": v for k, v in metrics.items()}, step=step)
                    _logger.info(
                        "  eval @ %4d | acc %.4f | margin %.4f | len_corr %+.3f",
                        step,
                        metrics["pair_accuracy"],
                        metrics["score_margin"],
                        metrics["length_corr"],
                    )
                    if metrics["pair_accuracy"] > best_acc:
                        best_acc = metrics["pair_accuracy"]
                        save_checkpoint_atomic(
                            best_ckpt,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=step,
                            epoch=epoch,
                            best_val_loss=best_acc,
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
                        best_val_loss=best_acc,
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
            epoch=epoch,
            best_val_loss=best_acc,
            config=model_cfg.to_dict(),
            tokenizer_sha256=tokenizer.sha256,
            mlflow_run_id=run_id,
        )
        elapsed_s = time.perf_counter() - start_t
        peak_vram_mb = (
            torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        )
        _logger.info(
            "Done RM: step=%d | elapsed=%.1fs | peak_vram=%.0f MiB | best_pair_acc=%.4f",
            step,
            elapsed_s,
            peak_vram_mb,
            best_acc,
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
            "best_pair_acc": best_acc,
            "peak_vram_mb": peak_vram_mb,
            "elapsed_s": elapsed_s,
        }
    except Exception:
        _logger.exception("RM training failed")
        tracker.end(status="FAILED")
        raise
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        close_run_logging()
