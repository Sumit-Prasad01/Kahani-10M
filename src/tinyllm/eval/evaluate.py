from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from tinyllm.data import MemmapDataset
from tinyllm.infer import generate
from tinyllm.model import TinyLLM
from tinyllm.tokenizer import BPETokenizer, ByteTokenizer

from .metrics import (
    bits_per_byte,
    copy_from_train_rate,
    distinct_token_ratio,
    is_proper_ending,
    perplexity,
    repeated_ngram_rate,
)


@torch.no_grad()
def evaluate_lm_loss(
    model: TinyLLM,
    bin_path: str | Path,
    context_len: int,
    batch_size: int,
    max_batches: int | None,
    device: torch.device,
    bytes_per_token: float,
    use_bf16: bool = False,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    ds = MemmapDataset(bin_path, context_len=context_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False)

    total_loss = 0.0
    total_tokens = 0
    start_t = time.perf_counter()
    amp_enabled = use_bf16 and device.type == "cuda"

    try:
        for batch_idx, (xb, yb) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                _, loss, _, _ = model(xb, targets=yb, include_aux_loss=False)
            assert loss is not None
            n_tok = int(yb.numel())
            total_loss += float(loss.item()) * n_tok
            total_tokens += n_tok
    finally:
        if was_training:
            model.train()

    elapsed = max(time.perf_counter() - start_t, 1e-6)
    avg_loss = total_loss / max(total_tokens, 1)
    return {
        "loss": avg_loss,
        "perplexity": perplexity(avg_loss),
        "bits_per_byte": bits_per_byte(avg_loss, bytes_per_token),
        "tokens_evaluated": float(total_tokens),
        "tokens_per_sec": total_tokens / elapsed,
    }


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.mean(values)), float(statistics.stdev(values))


@torch.no_grad()
def evaluate_generations(
    model: TinyLLM,
    tokenizer: BPETokenizer | ByteTokenizer,
    prompts: Sequence[str],
    seeds: Sequence[int],
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    device: torch.device,
    eos_id: int | None = None,
    train_ngrams: set[tuple[str, ...]] | None = None,
    copy_ngram_n: int = 8,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    was_training = model.training
    model.eval()

    seed_rep3: list[float] = []
    seed_distinct: list[float] = []
    seed_ending: list[float] = []
    seed_copy: list[float] = []
    samples: list[dict[str, Any]] = []

    try:
        for seed in seeds:
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)

            rep3_vals: list[float] = []
            dist_vals: list[float] = []
            end_vals: list[float] = []
            gen_texts: list[str] = []

            for prompt in prompts:
                p_ids = tokenizer.encode(prompt)
                if not p_ids:
                    p_ids = [eos_id] if eos_id is not None else [10]
                idx = torch.tensor([p_ids], dtype=torch.long, device=device)
                out = generate(
                    model,
                    idx,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    eos_id=eos_id,
                    use_kv_cache=True,
                )
                gen_ids = out[0].tolist()[len(p_ids) :]
                ended_eos = False
                if eos_id is not None and eos_id in gen_ids:
                    cut = gen_ids.index(eos_id)
                    gen_ids = gen_ids[:cut]
                    ended_eos = True
                gen_text = tokenizer.decode(gen_ids)
                rep3 = repeated_ngram_rate(gen_ids, n=3)
                dist = distinct_token_ratio(gen_ids)
                proper = is_proper_ending(gen_text, ended_with_eos=ended_eos)

                rep3_vals.append(rep3)
                dist_vals.append(dist)
                end_vals.append(float(proper))
                gen_texts.append(gen_text)
                samples.append(
                    {
                        "seed": seed,
                        "prompt": prompt,
                        "completion": gen_text,
                        "ended_with_eos": ended_eos,
                        "rep3": rep3,
                        "distinct": dist,
                    }
                )

            seed_rep3.append(sum(rep3_vals) / max(len(rep3_vals), 1))
            seed_distinct.append(sum(dist_vals) / max(len(dist_vals), 1))
            seed_ending.append(sum(end_vals) / max(len(end_vals), 1))
            if train_ngrams:
                seed_copy.append(copy_from_train_rate(gen_texts, train_ngrams, n=copy_ngram_n))
    finally:
        if was_training:
            model.train()

    rep3_m, rep3_s = _mean_std(seed_rep3)
    dist_m, dist_s = _mean_std(seed_distinct)
    end_m, end_s = _mean_std(seed_ending)
    metrics: dict[str, float] = {
        "rep3_mean": rep3_m,
        "rep3_std": rep3_s,
        "distinct_mean": dist_m,
        "distinct_std": dist_s,
        "proper_ending_mean": end_m,
        "proper_ending_std": end_s,
    }
    if train_ngrams:
        copy_m, copy_s = _mean_std(seed_copy)
        metrics["copy_from_train_mean"] = copy_m
        metrics["copy_from_train_std"] = copy_s
    return metrics, samples


def save_eval_report(
    stage: str,
    metrics: dict[str, float],
    samples: Sequence[dict[str, Any]],
    out_path: str | Path,
    notes: Sequence[str] | None = None,
) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Evaluation Report — {stage}",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for key, val in metrics.items():
        lines.append(f"| `{key}` | {val:.4f} |")

    if notes:
        lines.extend(["", "## Notes & Failures", ""])
        for note in notes:
            lines.append(f"- {note}")

    if samples:
        lines.extend(["", "## Samples", ""])
        for i, s in enumerate(samples, start=1):
            lines.append(
                f"### Sample {i} (seed={s['seed']}, rep3={s['rep3']:.3f}, "
                f"distinct={s['distinct']:.3f}, eos={s['ended_with_eos']})"
            )
            lines.append(f"**Prompt:** `{s['prompt']}`")
            lines.append("")
            lines.append(f"> {s['completion'].strip().replace(chr(10), ' ')}")
            lines.append("")

    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest
