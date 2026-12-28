from __future__ import annotations

import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Colorblind-safe Okabe-Ito / Tableau-inspired palette
PALETTE = {
    "byte": "#7F8C8D",
    "bpe50": "#E69F00",
    "bpe200": "#0072B2",
    "moe200": "#009E73",
    "sft": "#56B4E9",
    "nocurr": "#CC79A7",
    "bt": "#E69F00",
    "margin": "#009E73",
    "ppo": "#D55E00",
    "grpo": "#0072B2",
    "base": "#7F8C8D",
    "ink": "#1F2937",
    "muted": "#6B7280",
    "grid": "#E5E7EB",
    "bg": "#FFFFFF",
    "panel": "#F9FAFB",
}

_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
_PRETRAIN_STEP_RE = re.compile(r"step\s+(\d+)/\d+.*?loss\s+([0-9.]+).*?grad\s+([0-9.]+).*?([0-9,]+)\s+tok/s.*?vram\s+(\d+)")
_PRETRAIN_EVAL_RE = re.compile(r"eval @\s+(\d+)\s+\|\s+val_loss\s+([0-9.]+)\s+\|\s+ppl\s+([0-9.]+)\s+\|\s+bpb\s+([0-9.]+)")
_SFT_EVAL_RE = re.compile(r"eval @\s+(\d+)\s+\|\s+val_response_loss\s+([0-9.]+)")
_RM_EVAL_RE = re.compile(r"eval @\s+(\d+)\s+\|\s+acc\s+([0-9.]+)\s+\|\s+margin\s+([0-9.]+)\s+\|\s+len_corr\s+([+-]?[0-9.]+)")
_PPO_UPD_RE = re.compile(
    r"upd\s+(\d+)/\d+\s+\|\s+rule\s+([0-9.]+)\s+words\s+([0-9.]+)\s+rm\s+([+-]?[0-9.]+)"
    r"\s+\|\s+kl_ref\s+([0-9.]+)\s+ent\s+([0-9.]+)\s+clip\s+([0-9.]+)"
)
_GRPO_UPD_RE = re.compile(
    r"upd\s+(\d+)/\d+\s+\|\s+rule\s+([0-9.]+)\s+words\s+([0-9.]+)\s+rm\s+([+-]?[0-9.]+)"
    r"\s+gstd\s+([0-9.]+)\s+len\s+([0-9.]+)\s+\|\s+kl_ref\s+([0-9.]+)\s+ent\s+([0-9.]+)\s+clip\s+([0-9.]+)"
)


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["panel"],
            "axes.edgecolor": "#D1D5DB",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.8,
            "grid.alpha": 0.9,
            "axes.axisbelow": True,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E5E7EB",
            "legend.fontsize": 8.5,
            "font.family": "DejaVu Sans",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.facecolor": PALETTE["bg"],
        }
    )


def _smooth(xs: list[float], window: int = 5) -> np.ndarray:
    arr = np.asarray(xs, dtype=float)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(arr, (pad, window - 1 - pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _parse_pretrain_log(path: Path) -> dict[str, list[float]]:
    tr_s, tr_l, tr_tps, tr_vram = [], [], [], []
    ev_s, ev_l, ev_bpb = [], [], []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _PRETRAIN_STEP_RE.search(line)
        if m:
            tr_s.append(int(m.group(1)))
            tr_l.append(float(m.group(2)))
            tr_tps.append(int(m.group(4).replace(",", "")))
            tr_vram.append(int(m.group(5)))
            continue
        em = _PRETRAIN_EVAL_RE.search(line)
        if em:
            ev_s.append(int(em.group(1)))
            ev_l.append(float(em.group(2)))
            ev_bpb.append(float(em.group(4)))
    return {
        "tr_s": tr_s,
        "tr_l": tr_l,
        "tr_tps": tr_tps,
        "tr_vram": tr_vram,
        "ev_s": ev_s,
        "ev_l": ev_l,
        "ev_bpb": ev_bpb,
    }


def _parse_sft_log(path: Path) -> tuple[list[int], list[float]]:
    steps, vals = [], []
    seen: set[int] = set()
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _SFT_EVAL_RE.search(line)
        if m:
            st = int(m.group(1))
            if st not in seen:
                seen.add(st)
                steps.append(st)
                vals.append(float(m.group(2)))
    return steps, vals


def _parse_rm_log(path: Path) -> dict[str, list[float]]:
    steps, acc, margin, lc = [], [], [], []
    seen: set[int] = set()
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _RM_EVAL_RE.search(line)
        if m:
            st = int(m.group(1))
            if st not in seen:
                seen.add(st)
                steps.append(st)
                acc.append(float(m.group(2)))
                margin.append(float(m.group(3)))
                lc.append(float(m.group(4)))
    return {"step": steps, "acc": acc, "margin": margin, "len_corr": lc}


def _parse_rl_log(path: Path, is_grpo: bool) -> dict[str, list[float]]:
    upd, rule, words, rm, kl, ent, clip, length, dt_s = [], [], [], [], [], [], [], [], []
    prev_ts: datetime | None = None
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        ts_m = _TS_RE.match(line)
        cur_ts = datetime.strptime(ts_m.group(1), "%Y-%m-%d %H:%M:%S") if ts_m else None
        if "MLflow run" in line:
            prev_ts = cur_ts
            continue
        m = (_GRPO_UPD_RE if is_grpo else _PPO_UPD_RE).search(line)
        if not m:
            continue
        upd.append(int(m.group(1)))
        rule.append(float(m.group(2)))
        words.append(float(m.group(3)))
        rm.append(float(m.group(4)))
        if is_grpo:
            length.append(float(m.group(6)))
            kl.append(float(m.group(7)))
            ent.append(float(m.group(8)))
            clip.append(float(m.group(9)))
        else:
            kl.append(float(m.group(5)))
            ent.append(float(m.group(6)))
            clip.append(float(m.group(7)))
        if prev_ts is not None and cur_ts is not None:
            dt_s.append((cur_ts - prev_ts).total_seconds())
        else:
            dt_s.append(float("nan"))
        prev_ts = cur_ts
    return {
        "upd": upd,
        "rule": rule,
        "words": words,
        "rm": rm,
        "kl": kl,
        "ent": ent,
        "clip": clip,
        "len": length,
        "dt_s": dt_s,
    }


def _parse_markdown_tables(report_path: Path) -> list[tuple[str, list[str], list[list[str]]]]:
    """Parse `(section_heading, headers, rows)` tables from a markdown report."""
    tables: list[tuple[str, list[str], list[list[str]]]] = []
    heading = ""
    lines = report_path.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("## "):
            heading = line[3:].strip()
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|---"):
            headers = [c.strip().strip("*`") for c in line.strip("|").split("|")]
            i += 2
            rows: list[list[str]] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip().strip("*`") for c in lines[i].strip("|").split("|")])
                i += 1
            tables.append((heading, headers, rows))
            continue
        i += 1
    return tables


def _num_pair(cell: str) -> tuple[float, float]:
    clean = cell.replace("*", "").replace("`", "")
    parts = clean.split("±")
    m = float(parts[0].strip())
    s = float(parts[1].strip()) if len(parts) > 1 else 0.0
    return m, s


def _first_float(cell: str) -> float:
    m = re.search(r"[+-]?[0-9]+(?:\.[0-9]+)?", cell)
    return float(m.group(0)) if m else float("nan")


def plot_01_pretrain_curves(logs_dir: Path, pretrain_rows: list[dict], out_dir: Path) -> None:
    p_bpe50 = logs_dir / "pretrain_bpe_10m_20261227_220607.log"
    p_bpe200 = logs_dir / "pretrain_bpe_10m_200m_3ep_20261227_233437.log"
    p_moe200 = logs_dir / "pretrain_moe_10m_active_200m_3ep_20261228_002657.log"
    series = [
        ("50 MB Dense (8 ep)", p_bpe50, PALETTE["bpe50"]),
        ("200 MB Dense (3 ep)", p_bpe200, PALETTE["bpe200"]),
        ("200 MB MoE 4×top-1 (3 ep)", p_moe200, PALETTE["moe200"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for label, path, color in series:
        if not path.exists():
            continue
        d = _parse_pretrain_log(path)
        ax1.plot(d["tr_s"], _smooth(d["tr_l"], 5), color=color, alpha=0.38, lw=1.4, label=f"{label} — train")
        ax1.plot(d["ev_s"], d["ev_l"], color=color, lw=2.3, marker="o", ms=3.5, label=f"{label} — val")
        ax2.plot(d["ev_s"], d["ev_bpb"], color=color, lw=2.4, marker="o", ms=3.8, label=f"{label}")

    byte_row = next((r for r in pretrain_rows if r["Model"] == "pretrain_byte"), None)
    if byte_row:
        byte_bpb = _first_float(byte_row["BPB"])
        ax2.axhline(byte_bpb, color=PALETTE["byte"], ls="--", lw=1.6, label=f"Byte baseline test ({byte_bpb:.3f} BPB)")

    ax1.set_title("Pretraining Loss: 50 MB Overfitting vs 200 MB & MoE")
    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Pure Cross-Entropy Loss (nats)")
    ax1.set_ylim(1.15, 3.6)
    ax1.legend(ncol=1, loc="upper right", fontsize=7.8)

    ax2.set_title("Validation Bits-per-Byte (Lower Is Better)")
    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Bits-per-Byte (BPB)")
    ax2.set_ylim(0.42, 1.35)
    ax2.annotate("MoE 200M best\n0.4927 val / 0.4954 test", xy=(4542, 0.4927), xytext=(2950, 0.66),
                 arrowprops={"arrowstyle": "->", "color": PALETTE["moe200"], "lw": 1.3},
                 fontsize=8.2, fontweight="bold", color=PALETTE["moe200"])
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.suptitle("NanoAlign-MoE — Pretraining Learning Curves (RTX 3050 4 GB, bf16)", fontsize=13.5, fontweight="bold", y=1.02)
    fig.savefig(out_dir / "01_pretrain_curves.png")
    plt.close(fig)


def plot_02_byte_vs_bpe_reversal(pretrain_rows: list[dict], out_dir: Path) -> None:
    by_name = {r["Model"]: r for r in pretrain_rows}
    if "pretrain_byte" not in by_name or "pretrain_bpe_50m" not in by_name:
        return
    models = ["pretrain_byte", "pretrain_bpe_50m", "pretrain_bpe_200m", "pretrain_moe_200m"]
    models = [m for m in models if m in by_name]
    labels = ["Byte\n(500 steps)", "BPE 50 MB\n(8 ep)", "BPE 200 MB\n(3 ep)", "MoE 200 MB\n(3 ep)"][: len(models)]
    colors = [PALETTE["byte"], PALETTE["bpe50"], PALETTE["bpe200"], PALETTE["moe200"]][: len(models)]

    raw_loss = [_first_float(by_name[m]["Test Loss"]) for m in models]
    bpb = [_first_float(by_name[m]["BPB"]) for m in models]
    ending = [100.0 * _first_float(by_name[m]["ending"]) for m in models]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.4))
    for ax, vals, title, ylabel, fmt, note in [
        (ax1, raw_loss, "1. Misleading Raw Loss (nats/tok)", "Loss per token (lower looks better)", "{:.3f}", "Byte looks #1 only because\n1 token = 1 byte (~4× shorter)"),
        (ax2, bpb, "2. Fair Metric: Bits-per-Byte (BPB)", "BPB (lower is better)", "{:.4f}", "Reverses verdict: BPE & MoE\nbeat byte by 2.1× – 2.5×"),
        (ax3, ending, "3. Proper Story Endings (%)", "Stories ending properly (%)", "{:.0f}%", "Coherent completions\nvs 0% for byte baseline"),
    ]:
        bars = ax.bar(labels, vals, color=colors, width=0.62, edgecolor="#1F2937", linewidth=0.6)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ymax = max(vals) * 1.42 if max(vals) > 0 else 1.0
        ax.set_ylim(0, ymax)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + ymax * 0.02, fmt.format(v),
                    ha="center", va="bottom", fontsize=9, fontweight="bold", color=PALETTE["ink"])
        ax.text(0.5, 0.96, note, transform=ax.transAxes, ha="center", va="top",
                fontsize=7.6, color=PALETTE["muted"], bbox={"boxstyle": "round,pad=0.28", "fc": "#FFFFFF", "ec": "#E5E7EB"})

    fig.suptitle("Why Cross-Tokenizer Evaluation Must Use Bits-per-Byte (Frozen Test Split)", fontsize=13.5, fontweight="bold", y=1.03)
    fig.savefig(out_dir / "02_byte_vs_bpe_reversal.png")
    plt.close(fig)


def plot_03_moe_expert_heatmap(usage_json: Path, pretrain_rows: list[dict], out_dir: Path) -> None:
    if not usage_json.exists():
        return
    data = json.loads(usage_json.read_text(encoding="utf-8"))
    load = np.asarray(data["per_layer_load"], dtype=float) * 100.0  # (8, 4) in %

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    im = ax1.imshow(load, cmap="YlGnBu", vmin=15.0, vmax=35.0, aspect="auto")
    ax1.set_xticks(range(load.shape[1]), [f"Expert {e}" for e in range(load.shape[1])])
    ax1.set_yticks(range(load.shape[0]), [f"Layer {l}" for l in range(load.shape[0])])
    ax1.set_title(f"MoE Final Token Load (%) @ Step {data['step']}\n(Ideal Uniform = 25.0% | Min {load.min():.1f}%, Max {load.max():.1f}%)")
    ax1.grid(False)
    for i in range(load.shape[0]):
        for j in range(load.shape[1]):
            val = load[i, j]
            txt_c = "#FFFFFF" if val > 28.5 else PALETTE["ink"]
            ax1.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_c, fontsize=9.5, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Share of Tokens (%)")

    # Right panel: Dense vs MoE matched active-param comparison
    by_name = {r["Model"]: r for r in pretrain_rows}
    if "pretrain_bpe_200m" in by_name and "pretrain_moe_200m" in by_name:
        dense = by_name["pretrain_bpe_200m"]
        moe = by_name["pretrain_moe_200m"]
        metrics = ["Active Params\n(M)", "Total Params\n(M)", "Test BPB\n(×10)", "Eval Speed\n(×100k tok/s)"]
        d_vals = [10.00, 10.00, _first_float(dense["BPB"]) * 10, _first_float(dense["Tok/s"].replace(",", "")) / 1e5]
        m_vals = [10.01, 26.23, _first_float(moe["BPB"]) * 10, _first_float(moe["Tok/s"].replace(",", "")) / 1e5]
        x = np.arange(len(metrics))
        w = 0.36
        b1 = ax2.bar(x - w / 2, d_vals, w, color=PALETTE["bpe200"], label="200 MB Dense", edgecolor="#1F2937", lw=0.6)
        b2 = ax2.bar(x + w / 2, m_vals, w, color=PALETTE["moe200"], label="200 MB MoE (4×top-1)", edgecolor="#1F2937", lw=0.6)
        ax2.set_xticks(x, metrics)
        ax2.set_title("Matched Active-Param Tradeoff\n(Stronger Quality vs ~2.1× Slower Eval)")
        ax2.set_ylim(0, max(m_vals) * 1.25)
        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.1f}" if v >= 10 else f"{v:.2f}",
                         ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax2.legend(loc="upper left")

    fig.suptitle("MoE Auxiliary-Loss-Free Load Balancing Eliminated Expert Collapse (0 / 32 Collapsed)", fontsize=13.2, fontweight="bold", y=1.02)
    fig.savefig(out_dir / "03_moe_expert_load_heatmap.png")
    plt.close(fig)


def plot_04_sft_and_rm(logs_dir: Path, rm_rows: list[dict], out_dir: Path) -> None:
    p_sft_curr = logs_dir / "sft_moe200m_curriculum_20261228_142932.log"
    p_sft_nocurr = logs_dir / "sft_moe200m_nocurriculum_20261228_134314.log"
    p_rm_bt = logs_dir / "reward_bt_moe200m_20261228_145458.log"
    p_rm_mg = logs_dir / "reward_margin_moe200m_20261228_152333.log"

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.6))

    if p_sft_curr.exists():
        st, vl = _parse_sft_log(p_sft_curr)
        ax1.plot(st, vl, color=PALETTE["sft"], lw=2.4, marker="o", ms=4, label="SFT curriculum (clean)")
    if p_sft_nocurr.exists():
        st, vl = _parse_sft_log(p_sft_nocurr)
        ax1.plot(st, vl, color=PALETTE["nocurr"], lw=2.0, ls="--", marker="s", ms=3.5, label="SFT no-curriculum (pre-fix)")
    ax1.set_title("A. SFT Val Response Loss")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Response CE Loss (nats)")
    ax1.legend()

    if p_rm_bt.exists() and p_rm_mg.exists():
        bt = _parse_rm_log(p_rm_bt)
        mg = _parse_rm_log(p_rm_mg)
        ax2.plot(bt["step"], [a * 100 for a in bt["acc"]], color=PALETTE["bt"], lw=2.2, marker="o", ms=3.5, label="Bradley-Terry Acc (%)")
        ax2.plot(mg["step"], [a * 100 for a in mg["acc"]], color=PALETTE["margin"], lw=2.4, marker="s", ms=3.5, label="Margin=1.0 Acc (%)")
        ax2.set_title("B. Reward Model Val Pair Accuracy")
        ax2.set_xlabel("Step")
        ax2.set_ylabel("Held-Out Pair Accuracy (%)")
        ax2.set_ylim(85, 101)
        ax2.legend(loc="lower right")

    by_rm = {r["Model"]: r for r in rm_rows}
    if "reward_bt" in by_rm and "reward_margin" in by_rm:
        cats = ["Cross-Prompt", "Repetitive", "Shuffled", "Truncated"]
        bt_v = [_first_float(by_rm["reward_bt"][c]) * 100 for c in cats]
        mg_v = [_first_float(by_rm["reward_margin"][c]) * 100 for c in cats]
        x = np.arange(len(cats))
        w = 0.36
        b1 = ax3.bar(x - w / 2, bt_v, w, color=PALETTE["bt"], label="Bradley-Terry", edgecolor="#1F2937", lw=0.6)
        b2 = ax3.bar(x + w / 2, mg_v, w, color=PALETTE["margin"], label="Margin=1.0 (selected)", edgecolor="#1F2937", lw=0.6)
        ax3.set_xticks(x, cats)
        ax3.set_ylim(75, 105)
        ax3.set_ylabel("Accuracy (%)")
        ax3.set_title("C. RM Frozen Test Accuracy by Type\n(EOS Stripped | |len_corr|: 0.108 → 0.013)")
        for bars in (b1, b2):
            for bar in bars:
                v = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}",
                         ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax3.legend(loc="lower right")

    fig.suptitle("Post-Training Foundations: SFT Convergence & Margin RM Breakthrough on Cross-Prompt Pairs", fontsize=13.2, fontweight="bold", y=1.03)
    fig.savefig(out_dir / "04_sft_and_rm_curves.png")
    plt.close(fig)


def plot_05_ppo_vs_grpo_dynamics(logs_dir: Path, out_dir: Path) -> None:
    p_ppo = logs_dir / "ppo_moe200m_rm_margin_20261228_160222.log"
    p_grpo = logs_dir / "grpo_moe200m_rm_margin_20261228_165749.log"
    if not p_ppo.exists() or not p_grpo.exists():
        return
    ppo = _parse_rl_log(p_ppo, is_grpo=False)
    grpo = _parse_rl_log(p_grpo, is_grpo=True)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
    (ax1, ax2), (ax3, ax4) = axes

    for ax, key, title, ylabel in [
        (ax1, "rule", "Rule-Based Story Score (Smoothed w=5)", "Rule Score"),
        (ax2, "words", "Required-Word Inclusion (Smoothed w=5)", "Word Inclusion"),
        (ax3, "kl", "KL Divergence to Frozen SFT (kl_ref)", "k3 KL(π || SFT)"),
        (ax4, "dt_s", "Seconds per Update (Proxy for Story Length Collapse)", "Wall-Time / Update (s)"),
    ]:
        ax.plot(ppo["upd"], ppo[key], color=PALETTE["ppo"], alpha=0.22, lw=1.0)
        ax.plot(ppo["upd"], _smooth(ppo[key], 5), color=PALETTE["ppo"], lw=2.3, label="PPO (kl_coef=0.05, GAE λ=0.95)")
        ax.plot(grpo["upd"], grpo[key], color=PALETTE["grpo"], alpha=0.22, lw=1.0)
        ax.plot(grpo["upd"], _smooth(grpo[key], 5), color=PALETTE["grpo"], lw=2.3, label="GRPO (kl_coef=0.10, uniform adv)")
        ax.set_title(title)
        ax.set_xlabel("RL Update Step")
        ax.set_ylabel(ylabel)
        ax.axvline(35, color="#9CA3AF", ls=":", lw=1.2)
        ax.legend(loc="best", fontsize=8)

    ax2.annotate("PPO collapse\n(after upd 35)", xy=(52, 0.31), xytext=(36, 0.24),
                 arrowprops={"arrowstyle": "->", "color": PALETTE["ppo"], "lw": 1.3},
                 fontsize=8.2, fontweight="bold", color=PALETTE["ppo"])
    ax3.annotate("PPO KL drift\n(0.553 @ upd 60)", xy=(59, 0.55), xytext=(36, 0.48),
                 arrowprops={"arrowstyle": "->", "color": PALETTE["ppo"], "lw": 1.3},
                 fontsize=8.2, fontweight="bold", color=PALETTE["ppo"])
    ax4.annotate("PPO stubs:\n44s → 13s/upd", xy=(58, 13.5), xytext=(12, 16),
                 arrowprops={"arrowstyle": "->", "color": PALETTE["ppo"], "lw": 1.3},
                 fontsize=8.2, fontweight="bold", color=PALETTE["ppo"])

    fig.suptitle("PPO Length Collapse vs GRPO Stability (60 Updates, 960 Rollouts Each)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.savefig(out_dir / "05_ppo_vs_grpo_dynamics.png")
    plt.close(fig)


def plot_06_final_test_dashboard(align_rows: list[dict], out_dir: Path) -> None:
    if not align_rows:
        return
    order = ["base_moe_200m", "sft_curriculum", "ppo_best", "grpo_last"]
    by_name = {r["Stage"]: r for r in align_rows}
    names = [n for n in order if n in by_name]
    labels = ["Base\nMoE 200M", "SFT\nCurriculum", "PPO\n(best.pt)*", "GRPO\n(last.pt)"][: len(names)]
    colors = [PALETTE["base"], PALETTE["sft"], PALETTE["ppo"], PALETTE["grpo"]][: len(names)]

    word_m, word_s = zip(*[_num_pair(by_name[n]["Words (mean±std)"]) for n in names])
    rule_m, rule_s = zip(*[_num_pair(by_name[n]["Rule (mean±std)"]) for n in names])
    rm_m = [_first_float(by_name[n]["RM Score"]) for n in names]
    ending = [100.0 * _first_float(by_name[n]["ending"]) for n in names]
    rep3 = [_first_float(by_name[n]["rep3"]) for n in names]
    kl_m = [_first_float(by_name[n]["KL→SFT (med)"]) for n in names]
    ppl_drift = [float(re.search(r"\(([+-]?[0-9.]+)\)", by_name[n]["PPL (drift)"]).group(1)) for n in names]

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))
    (ax1, ax2), (ax3, ax4) = axes

    b = ax1.bar(labels, [w * 100 for w in word_m], yerr=[s * 100 for s in word_s], capsize=4,
                color=colors, width=0.6, edgecolor="#1F2937", lw=0.6)
    ax1.set_title("Required-Word Inclusion (mean ± std, 3 seeds)")
    ax1.set_ylabel("Word Inclusion (%)")
    ax1.set_ylim(0, 76)
    for bar, v, sd in zip(b, word_m, word_s):
        ax1.text(bar.get_x() + bar.get_width() / 2, v * 100 + sd * 100 + 1.8, f"{v*100:.1f}%",
                 ha="center", va="bottom", fontsize=9, fontweight="bold")

    x = np.arange(len(labels))
    ax2.bar(x - 0.18, rule_m, 0.36, yerr=rule_s, capsize=3, color=PALETTE["grpo"], label="Rule Score (independent)", edgecolor="#1F2937", lw=0.6)
    ax2_r = ax2.twinx()
    ax2_r.plot(x + 0.18, rm_m, color=PALETTE["ppo"], marker="D", ms=7, lw=2.2, label="RM Score (learned)")
    ax2.set_xticks(x, labels)
    ax2.set_ylim(0, 1.0)
    ax2_r.set_ylim(-0.5, 3.8)
    ax2.set_ylabel("Rule Score")
    ax2_r.set_ylabel("RM Score (EOS stripped)")
    ax2.set_title("Rule Score vs Learned RM Score")
    lines1, lab1 = ax2.get_legend_handles_labels()
    lines2, lab2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lab1 + lab2, loc="upper left", fontsize=8)

    b3 = ax3.bar(labels, ending, color=colors, width=0.6, edgecolor="#1F2937", lw=0.6)
    ax3.set_title("Proper Story Endings (%) & Repeated 3-Gram Rate")
    ax3.set_ylabel("Proper Endings (%)")
    ax3.set_ylim(0, 118)
    for bar, e, r3 in zip(b3, ending, rep3):
        ax3.text(bar.get_x() + bar.get_width() / 2, e + 2.5, f"{e:.1f}%\n(rep3={r3:.3f})",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    for lx, k, pd, c in zip(labels, kl_m, ppl_drift, colors):
        ax4.scatter(k, pd, s=220, color=c, edgecolor="#1F2937", lw=1.1, zorder=4)
        offset_y = 0.05 if lx != "GRPO\n(last.pt)" else -0.09
        ax4.annotate(lx.replace("\n", " "), (k, pd), xytext=(k + 0.012, pd + offset_y),
                     fontsize=8.5, fontweight="bold", color=PALETTE["ink"])
    ax4.axhline(0.5, color=PALETTE["ppo"], ls="--", lw=1.2, alpha=0.7, label="PPL drift warning (+0.50)")
    ax4.set_title("Fluency vs KL Drift Tradeoff (Closer to Bottom-Left Is Safer)")
    ax4.set_xlabel("True .eval() KL(π || SFT)")
    ax4.set_ylabel("Test Perplexity Drift vs SFT")
    ax4.set_xlim(-0.03, 0.54)
    ax4.set_ylim(-0.12, 0.90)
    ax4.legend(loc="upper left", fontsize=8)

    fig.subplots_adjust(hspace=0.42, wspace=0.28)
    fig.suptitle("Frozen Test-Split Alignment Scorecard (32 Prompts × 3 Seeds)", fontsize=13.5, fontweight="bold", y=1.00)
    fig.text(0.5, -0.01, "*Disclosed confounder: PPO ran with kl_coef=0.05 & pre-configure_moe_for_rl(); GRPO ran with kl_coef=0.10 & deterministic dropless MoE routing.",
             ha="center", fontsize=8, color=PALETTE["muted"], style="italic")
    fig.savefig(out_dir / "06_final_test_alignment_dashboard.png")
    plt.close(fig)


def plot_07_copy_check(pretrain_rows: list[dict], align_rows: list[dict], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6))

    p_labels = [r["Model"].replace("pretrain_", "") for r in pretrain_rows]
    c8 = [100.0 * _first_float(r["copy-8"]) for r in pretrain_rows]
    c15 = [100.0 * _first_float(r["copy-15"]) for r in pretrain_rows]
    x = np.arange(len(p_labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, c8, w, color=PALETTE["bpe50"], label="8-gram match (%)", edgecolor="#1F2937", lw=0.6)
    b2 = ax1.bar(x + w / 2, c15, w, color=PALETTE["moe200"], label="15-gram match (%)", edgecolor="#1F2937", lw=0.6)
    ax1.set_xticks(x, p_labels)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Stories With ≥1 Match vs Train (%)")
    ax1.set_title("Pretrain: Clichés (8-gram) vs Memorization (15-gram)")
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.legend()

    all_labels = [r["Model"].replace("pretrain_", "PT:") for r in pretrain_rows] + [r["Stage"].replace("_curriculum", "").replace("_moe_200m", "") for r in align_rows]
    lcs_vals = [_first_float(r["max LCS (w)"]) for r in pretrain_rows] + [_first_float(r["max LCS (w)"]) for r in align_rows]
    bar_colors = [PALETTE["bpe200"]] * len(pretrain_rows) + [PALETTE["grpo"]] * len(align_rows)
    bars = ax2.barh(all_labels[::-1], lcs_vals[::-1], color=bar_colors[::-1], edgecolor="#1F2937", lw=0.6)
    ax2.axvline(15, color=PALETTE["ppo"], ls="--", lw=1.2, label="15-word threshold")
    ax2.set_xlabel("Longest Contiguous Verbatim Match (words)")
    ax2.set_title("Max Verbatim Span vs Train (All Cliché Openers ≤ 24w)")
    ax2.set_xlim(0, max(lcs_vals) * 1.2)
    for bar, v in zip(bars, lcs_vals[::-1]):
        ax2.text(v + 0.5, bar.get_y() + bar.get_height() / 2, f"{int(v)} w", va="center", fontsize=8.2, fontweight="bold")
    ax2.legend(loc="lower right")

    fig.suptitle("Training-Data Copy Check: TinyStories Formulaic Openers vs Real Memorization", fontsize=13.2, fontweight="bold", y=1.02)
    fig.savefig(out_dir / "07_copy_check_cliches_vs_lcs.png")
    plt.close(fig)


def plot_08_pipeline_diagram(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14.4, 3.6))
    ax.set_xlim(0, 14.4)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    boxes = [
        ("1. Data & BPE", "200 MB TinyStories\n244k stories | 0 overlap\nPure-Py BPE (4096)", "#E0F2FE", "#0284C7"),
        ("2. MoE Pretrain", "26.2M total / 10.0M act\n3 ep | 61.9m | 2.2 GB\nTest BPB: 0.4954", "#DCFCE7", "#059669"),
        ("3. SFT (Instruct)", "12k pairs | 3 ep\n8.6m | 2.2 GB VRAM\nTest Words: 52.1%", "#E0E7FF", "#4F46E5"),
        ("4. Margin RM", "24k pairs | EOS strip\n27.4m | 1.9 GB VRAM\nTest Acc: 99.55%", "#FEF3C7", "#D97706"),
        ("5. GRPO Alignment", "60 upd | 960 rollouts\n41.0m | 697 MiB VRAM\nKL: 0.110 | 0 hacks", "#DBEAFE", "#1D4ED8"),
        ("6. Frozen Test", "32 prompts × 3 seeds\nRule: 0.782 | Words: 60.4%\nrep3: 0.025 | End: 94.8%", "#F3E8FF", "#7C3AED"),
    ]
    w, h, y, gap, x0 = 2.05, 1.9, 0.72, 0.30, 0.28
    for i, (title, body, fc, ec) in enumerate(boxes):
        x = x0 + i * (w + gap)
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", fc=fc, ec=ec, lw=1.8)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.34, title, ha="center", va="center", fontsize=10.2, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.72, body, ha="center", va="center", fontsize=8.3, color=PALETTE["ink"], linespacing=1.45)
        if i < len(boxes) - 1:
            arr = FancyArrowPatch((x + w + 0.05, y + h / 2), (x + w + gap - 0.05, y + h / 2),
                                  arrowstyle="-|>,head_length=6,head_width=4", color="#4B5563", lw=1.6)
            ax.add_patch(arr)

    ax.text(7.2, 3.12, "NanoAlign-MoE — End-to-End Local Pipeline on Laptop RTX 3050 (4 GB VRAM)",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color=PALETTE["ink"])
    ax.text(7.2, 0.26, "All runs tracked in local MLflow (sqlite:///mlflow.db)  •  Zero external tokenizer dependencies  •  50/50 unit tests passing",
            ha="center", va="center", fontsize=8.6, color=PALETTE["muted"])
    fig.savefig(out_dir / "08_architecture_pipeline_diagram.png")
    plt.close(fig)


def _export_summary_csv(
    pretrain_rows: list[dict],
    rm_rows: list[dict],
    align_rows: list[dict],
    out_dir: Path,
) -> Path:
    dest = out_dir / "summary_metrics.csv"
    with dest.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["section", "model", "metric", "value"])
        for r in pretrain_rows:
            for k in ("Test Loss", "PPL", "BPB", "Tok/s", "distinct", "ending", "copy-8", "copy-15", "max LCS (w)"):
                w.writerow(["pretrain", r["Model"], k, r[k]])
        for r in rm_rows:
            for k in ("Pair Acc", "Cross-Prompt", "Repetitive", "Shuffled", "Truncated", "Margin", "Length Corr", "EOS Diff"):
                w.writerow(["reward_model", r["Model"], k, r[k]])
        for r in align_rows:
            for k in ("Rule (mean±std)", "Words (mean±std)", "RM Score", "KL→SFT (med)", "Avg Len", "rep3", "distinct", "ending", "PPL (drift)", "copy-15", "max LCS (w)"):
                w.writerow(["alignment", r["Stage"], k, r[k]])
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark charts and diagrams for NanoAlign-MoE.")
    parser.add_argument("--logs-dir", type=str, default="logs")
    parser.add_argument("--report-path", type=str, default="reports/final_report.md")
    parser.add_argument("--moe-usage", type=str, default="runs/pretrain_moe_200m/moe_expert_usage.json")
    parser.add_argument("--out-dir", type=str, default="reports/figures")
    args = parser.parse_args()

    _apply_style()
    logs_dir = Path(args.logs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = _parse_markdown_tables(Path(args.report_path))
    pretrain_rows = [dict(zip(h, r)) for sec, h, rs in tables if "Pretraining Progression" in sec for r in rs]
    rm_rows = [dict(zip(h, r)) for sec, h, rs in tables if "Reward Model" in sec for r in rs]
    align_rows = [dict(zip(h, r)) for sec, h, rs in tables if "Alignment Progression" in sec for r in rs]

    plot_01_pretrain_curves(logs_dir, pretrain_rows, out_dir)
    plot_02_byte_vs_bpe_reversal(pretrain_rows, out_dir)
    plot_03_moe_expert_heatmap(Path(args.moe_usage), pretrain_rows, out_dir)
    plot_04_sft_and_rm(logs_dir, rm_rows, out_dir)
    plot_05_ppo_vs_grpo_dynamics(logs_dir, out_dir)
    plot_06_final_test_dashboard(align_rows, out_dir)
    plot_07_copy_check(pretrain_rows, align_rows, out_dir)
    plot_08_pipeline_diagram(out_dir)
    csv_path = _export_summary_csv(pretrain_rows, rm_rows, align_rows, out_dir)

    pngs = sorted(out_dir.glob("*.png"))
    print(f"Generated {len(pngs)} figures + {csv_path.name} in {out_dir}:")
    for p in pngs:
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
