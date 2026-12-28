from __future__ import annotations

import argparse
import csv
import html
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from tinyllm.config import ModelConfig
from tinyllm.data.preferences import read_pref_jsonl
from tinyllm.posttrain.reward import PrefPairDataset, RewardModel
from tinyllm.tokenizer import BPETokenizer

PALETTE = {
    "byte": "#7F8C8D",
    "bpe50": "#E69F00",
    "bpe200": "#0072B2",
    "moe200": "#009E73",
    "sft": "#56B4E9",
    "bt": "#E69F00",
    "margin": "#009E73",
    "ppo": "#D55E00",
    "grpo": "#0072B2",
    "ink": "#1F2937",
    "muted": "#6B7280",
    "grid": "#E5E7EB",
    "bg": "#FFFFFF",
    "panel": "#F9FAFB",
}

_DONE_RE = re.compile(r"elapsed=([0-9.]+)s.*?peak_vram=(\d+)\s+MiB")
_GRPO_SMOKE_RE = re.compile(r"upd\s+(\d+)/\d+.*?kl_ref\s+([0-9.]+).*?clip\s+([0-9.]+)")
_PROMPT_HDR_RE = re.compile(r"^### Prompt (\d+): required words = `\[(.*?)\]`")
_SAMPLE_LINE_RE = re.compile(
    r"^- \*\*([a-z0-9_]+)\*\* \(rule=([0-9.]+), words=([0-9.]+), rm=([+-]?[0-9.]+), "
    r"rep3=([0-9.]+), eos=(True|False)\): (.*)$"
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
            "axes.axisbelow": True,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["ink"],
            "ytick.color": PALETTE["ink"],
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E5E7EB",
            "legend.fontsize": 8.3,
            "font.family": "DejaVu Sans",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.facecolor": PALETTE["bg"],
        }
    )


def plot_09_moe_collapse_before_after(out_dir: Path) -> None:
    specs = [
        ("v1 Switch-Only (Step 50)\n27.2k tok/s • Collapsed", Path("runs/pretrain_moe_smoke/moe_expert_usage.json")),
        ("v3 Aux-Loss-Free Bias (Step 50)\n43.5k tok/s • Balanced", Path("runs/pretrain_moe_smoke_v3/moe_expert_usage.json")),
        ("Final 200M MoE (Step 4542)\n40.1k tok/s • 0 / 32 Collapsed", Path("runs/pretrain_moe_200m/moe_expert_usage.json")),
    ]
    avail = [(lbl, p) for lbl, p in specs if p.exists()]
    if not avail:
        return

    fig, axes = plt.subplots(1, len(avail), figsize=(4.6 * len(avail) + 1.0, 5.2), sharey=True)
    if len(avail) == 1:
        axes = [axes]
    im = None
    for idx, (ax, (title, path)) in enumerate(zip(axes, avail)):
        load = np.asarray(json.loads(path.read_text(encoding="utf-8"))["per_layer_load"], dtype=float) * 100.0
        im = ax.imshow(load, cmap="RdYlGn", vmin=0.0, vmax=50.0, aspect="auto")
        ax.set_xticks(range(load.shape[1]), [f"E{e}" for e in range(load.shape[1])])
        if idx == 0:
            ax.set_yticks(range(load.shape[0]), [f"Layer {l}" for l in range(load.shape[0])])
        ax.set_title(f"{title}\nmin={load.min():.1f}%, max={load.max():.1f}%")
        ax.grid(False)
        for i in range(load.shape[0]):
            for j in range(load.shape[1]):
                v = load[i, j]
                tc = "#FFFFFF" if (v < 8.0 or v > 42.0) else PALETTE["ink"]
                ax.text(j, i, f"{v:.1f}%", ha="center", va="center", color=tc, fontsize=8.5, fontweight="bold")
    if im is not None:
        cbar = fig.colorbar(im, ax=axes, fraction=0.022, pad=0.02)
        cbar.set_label("Share of Routed Tokens (%)")
    fig.suptitle("MoE Engineering Fix: Eliminating Expert Starvation (Ideal = 25.0%)", fontsize=13.5, fontweight="bold", y=1.09)
    fig.savefig(out_dir / "09_moe_collapse_before_after.png")
    plt.close(fig)


def plot_10_vram_and_runtime_budget(logs_dir: Path, out_dir: Path) -> None:
    runs = [
        ("50M Dense (8 ep)", "pretrain_bpe_10m_20261227_220607.log", PALETTE["bpe50"]),
        ("200M Dense (3 ep)", "pretrain_bpe_10m_200m_3ep_20261227_233437.log", PALETTE["bpe200"]),
        ("200M MoE (3 ep)", "pretrain_moe_10m_active_200m_3ep_20261228_002657.log", PALETTE["moe200"]),
        ("SFT Curriculum", "sft_moe200m_curriculum_20261228_142932.log", PALETTE["sft"]),
        ("Reward Model (BT)", "reward_bt_moe200m_20261228_145458.log", PALETTE["bt"]),
        ("Reward Model (Margin)", "reward_margin_moe200m_20261228_152333.log", PALETTE["margin"]),
        ("PPO (60 upd)", "ppo_moe200m_rm_margin_20261228_160222.log", PALETTE["ppo"]),
        ("GRPO (60 upd)", "grpo_moe200m_rm_margin_20261228_165749.log", PALETTE["grpo"]),
    ]
    labels, mins, vrams, colors = [], [], [], []
    seen: set[str] = set()
    for lbl, fname, col in runs:
        if lbl in seen:
            continue
        p = logs_dir / fname
        if not p.exists():
            continue
        m = None
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            mm = _DONE_RE.search(line)
            if mm:
                m = mm
        if m:
            seen.add(lbl)
            labels.append(lbl)
            mins.append(float(m.group(1)) / 60.0)
            vrams.append(int(m.group(2)))
            colors.append(col)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), sharey=True)
    y = np.arange(len(labels))[::-1]
    b1 = ax1.barh(y, vrams, color=colors, edgecolor="#1F2937", lw=0.6)
    ax1.axvline(4096, color="#DC2626", ls="--", lw=1.6, label="RTX 3050 limit (4,096 MiB)")
    ax1.axvline(3306, color="#F59E0B", ls=":", lw=1.4, label="Idle free VRAM (3,306 MiB)")
    ax1.set_yticks(y, labels)
    ax1.set_xlim(0, 4650)
    ax1.set_xlabel("Peak Allocated VRAM (MiB)")
    ax1.set_title("Peak VRAM Budget (GPU Phase Swapping Kept RL < 700 MiB)")
    for bar, v in zip(b1, vrams):
        ax1.text(v + 60, bar.get_y() + bar.get_height() / 2, f"{v:,} MiB", va="center", fontsize=8.2, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=7.8)

    b2 = ax2.barh(y, mins, color=colors, edgecolor="#1F2937", lw=0.6)
    ax2.set_xlim(0, max(mins) * 1.24)
    ax2.set_xlabel("Wall-Clock Runtime (minutes)")
    ax2.set_title(f"Training Runtime (Total ≈ {sum(mins):.0f} min = {sum(mins)/60:.1f} hr)")
    for bar, t in zip(b2, mins):
        ax2.text(t + 0.9, bar.get_y() + bar.get_height() / 2, f"{t:.1f} min", va="center", fontsize=8.2, fontweight="bold")

    fig.suptitle("NanoAlign-MoE — Measured Hardware & Time Budget on Laptop RTX 3050 (4 GB)", fontsize=13.4, fontweight="bold", y=1.02)
    fig.savefig(out_dir / "10_vram_and_runtime_budget.png")
    plt.close(fig)


@torch.no_grad()
def _collect_rm_scores(ckpt_path: str, pairs_path: str, tokenizer_dir: str, device: torch.device) -> dict[str, tuple[list[float], list[float]]]:
    tok = BPETokenizer.load(tokenizer_dir)
    pairs = read_pref_jsonl(pairs_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    rm = RewardModel(ModelConfig(**ckpt["config"])).to(device).eval()
    rm.load_state_dict(ckpt["model"], strict=True)
    loader = DataLoader(PrefPairDataset(pairs, tok, rm.config.context_len), batch_size=32, shuffle=False)
    out: dict[str, tuple[list[float], list[float]]] = {}
    amp = device.type == "cuda"
    for pos_x, pos_l, neg_x, neg_l, neg_types, _, _ in loader:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            rp, _ = rm(pos_x.to(device), pos_l.to(device))
            rn, _ = rm(neg_x.to(device), neg_l.to(device))
        for rpv, rnv, nt in zip(rp.float().cpu().tolist(), rn.float().cpu().tolist(), neg_types):
            pos_l_out, neg_l_out = out.setdefault(nt, ([], []))
            pos_l_out.append(rpv)
            neg_l_out.append(rnv)
    del rm
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def plot_11_rm_score_distributions(out_dir: Path, pairs_path: str, tokenizer_dir: str, force_cpu: bool) -> None:
    bt_p, mg_p = Path("runs/reward_bt/best.pt"), Path("runs/reward_margin/best.pt")
    if not bt_p.exists() or not mg_p.exists() or not Path(pairs_path).exists():
        return
    device = torch.device("cuda" if torch.cuda.is_available() and not force_cpu else "cpu")
    bt_scores = _collect_rm_scores(str(bt_p), pairs_path, tokenizer_dir, device)
    mg_scores = _collect_rm_scores(str(mg_p), pairs_path, tokenizer_dir, device)
    cats = ["cross_prompt", "repetitive", "shuffled", "truncated"]

    fig, axes = plt.subplots(2, 4, figsize=(15.0, 6.8), sharex=False, sharey=False)
    for row_idx, (title_pfx, sc_map) in enumerate([("Bradley-Terry", bt_scores), ("Margin=1.0 (Selected)", mg_scores)]):
        for col_idx, cat in enumerate(cats):
            ax = axes[row_idx, col_idx]
            pos, neg = sc_map.get(cat, ([], []))
            bins = np.linspace(min(min(pos), min(neg)) - 0.5, max(max(pos), max(neg)) + 0.5, 24)
            ax.hist(neg, bins=bins, alpha=0.60, color=PALETTE["ppo"], label="Rejected")
            ax.hist(pos, bins=bins, alpha=0.60, color=PALETTE["moe200"], label="Chosen")
            acc = 100.0 * float(np.mean([p > n for p, n in zip(pos, neg)]))
            ax.set_title(f"{title_pfx}\n{cat} (acc={acc:.1f}%)", fontsize=9.8)
            ax.set_xlabel("RM Score (EOS stripped)", fontsize=8.5)
            if col_idx == 0:
                ax.set_ylabel("Pair Count")
            if row_idx == 0 and col_idx == 3:
                ax.legend(loc="upper left", fontsize=7.8)
    fig.subplots_adjust(hspace=0.45, wspace=0.25)
    fig.suptitle("Reward Model Calibration: Chosen vs Rejected Score Distributions (Held-Out Val Pairs)", fontsize=13.5, fontweight="bold", y=1.01)
    fig.savefig(out_dir / "11_rm_score_distributions.png")
    plt.close(fig)


def plot_12_rl_moe_fix(logs_dir: Path, out_dir: Path) -> None:
    p_before = logs_dir / "grpo_moe200m_rm_margin_20261228_164859.log"
    p_after = logs_dir / "grpo_moe200m_rm_margin_20261228_165313.log"
    if not p_before.exists() or not p_after.exists():
        return

    def _parse(p: Path) -> dict[int, tuple[float, float]]:
        d = {}
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            m = _GRPO_SMOKE_RE.search(line)
            if m:
                d[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
        return d

    b, a = _parse(p_before), _parse(p_after)
    if 1 not in b or 2 not in b or 1 not in a or 2 not in a:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))
    x = np.arange(2)
    w = 0.36
    b_kl = [b[1][0], b[2][0]]
    a_kl = [a[1][0], a[2][0]]
    bars1 = ax1.bar(x - w / 2, b_kl, w, color=PALETTE["ppo"], label="Before fix (jitter + 26% drop)", edgecolor="#1F2937", lw=0.6)
    bars2 = ax1.bar(x + w / 2, a_kl, w, color=PALETTE["moe200"], label="After configure_moe_for_rl()", edgecolor="#1F2937", lw=0.6)
    ax1.set_yscale("log")
    ax1.set_xticks(x, ["Update 1", "Update 2"])
    ax1.set_ylim(1e-3, 3e3)
    ax1.set_ylabel("k3 KL(π || ref)  [log scale]")
    ax1.set_title("GRPO Smoke KL Spike (31,899× Lower @ Upd 1)")
    for bars in (bars1, bars2):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v * 1.25, f"{v:.4f}" if v < 1 else f"{v:.1f}",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8)

    b_cl = [b[1][1] * 100, b[2][1] * 100]
    a_cl = [a[1][1] * 100, a[2][1] * 100]
    c1 = ax2.bar(x - w / 2, b_cl, w, color=PALETTE["ppo"], label="Before fix", edgecolor="#1F2937", lw=0.6)
    c2 = ax2.bar(x + w / 2, a_cl, w, color=PALETTE["moe200"], label="After fix", edgecolor="#1F2937", lw=0.6)
    ax2.set_xticks(x, ["Update 1", "Update 2"])
    ax2.set_ylim(0, 30)
    ax2.set_ylabel("PPO Clip Fraction (%)")
    ax2.set_title("Spurious Policy Clipping at Initialization")
    for bars in (c1, c2):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8)

    fig.suptitle("MoE Eval/Train Routing Mismatch Fix Verified on 2-Update GPU Smoke Check", fontsize=13.0, fontweight="bold", y=1.03)
    fig.savefig(out_dir / "12_rl_moe_routing_fix_before_after.png")
    plt.close(fig)


def _parse_final_samples(report_path: Path) -> list[dict]:
    prompts: list[dict] = []
    cur: dict | None = None
    in_sec5 = False
    for line in report_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## 5."):
            in_sec5 = True
            continue
        if in_sec5 and line.startswith("## "):
            break
        if not in_sec5:
            continue
        pm = _PROMPT_HDR_RE.match(line.strip())
        if pm:
            words = [w.strip().strip("'\"") for w in pm.group(2).split(",") if w.strip()]
            cur = {"num": int(pm.group(1)), "words": words, "samples": []}
            prompts.append(cur)
            continue
        sm = _SAMPLE_LINE_RE.match(line.strip())
        if sm and cur is not None:
            cur["samples"].append(
                {
                    "model": sm.group(1),
                    "rule": float(sm.group(2)),
                    "words": float(sm.group(3)),
                    "rm": float(sm.group(4)),
                    "rep3": float(sm.group(5)),
                    "eos": sm.group(6) == "True",
                    "text": sm.group(7),
                }
            )
    return prompts


def _word_hit(text: str, word: str) -> bool:
    return bool(re.search(rf"\b{re.escape(word.lower())}\b", text.lower()))


def _highlight_words_html(text: str, words: list[str]) -> str:
    esc = html.escape(text)
    for w in words:
        esc = re.sub(
            rf"\b({re.escape(html.escape(w))})\b",
            r'<mark style="background:#bbf7d0;color:#065f46;padding:0 2px;border-radius:3px;font-weight:600;">\1</mark>',
            esc,
            flags=re.IGNORECASE,
        )
    return esc


def _highlight_words_md(text: str, words: list[str]) -> str:
    out = text
    for w in words:
        out = re.sub(rf"\b({re.escape(w)})\b", r"**\1**", out, flags=re.IGNORECASE)
    return out


def generate_sample_cards_and_hit_matrix(report_path: Path, out_dir: Path) -> None:
    prompts = _parse_final_samples(report_path)
    if not prompts:
        return

    # 13: HTML & Markdown highlighted side-by-side cards
    html_parts = [
        '<!doctype html><html><head><meta charset="utf-8"><title>NanoAlign-MoE Sample Quality Cards</title>',
        '<style>body{font-family:system-ui,-apple-system,sans-serif;max-width:1100px;margin:28px auto;padding:0 16px;color:#1f2937;background:#f9fafb;}'
        '.card{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:16px 20px;margin-bottom:20px;box-shadow:0 1px 2px rgba(0,0,0,.04);}'
        '.hdr{font-size:15px;font-weight:700;margin-bottom:10px;}.chip{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;margin-right:4px;background:#e0f2fe;color:#0369a1;font-weight:600;}'
        '.row{padding:8px 10px;border-left:4px solid #cbd5e1;margin:8px 0;background:#f8fafc;border-radius:4px;font-size:13.5px;line-height:1.5;}'
        '.row.grpo_last{border-left-color:#0072B2;background:#eff6ff;}.row.ppo_best{border-left-color:#D55E00;background:#fff7ed;}.row.sft_curriculum{border-left-color:#56B4E9;}'
        '.meta{font-size:12px;color:#4b5563;margin-bottom:3px;font-weight:600;}</style></head><body>',
        '<h1>NanoAlign-MoE — Test-Split Sample Comparison (Seed 101)</h1>',
        '<p style="color:#6b7280;font-size:13px;">Exact required-word hits are highlighted in green. Parsed directly from <code>reports/final_report.md</code>.</p>',
    ]
    md_parts = ["# NanoAlign-MoE — Highlighted Test Sample Cards (Seed 101)", ""]
    for p in prompts:
        chips = "".join(f'<span class="chip">{html.escape(w)}</span>' for w in p["words"])
        html_parts.append(f'<div class="card"><div class="hdr">Prompt {p["num"]} &nbsp; {chips}</div>')
        md_parts.append(f"## Prompt {p['num']}: required words = `{p['words']}`")
        for s in p["samples"]:
            html_parts.append(
                f'<div class="row {s["model"]}"><div class="meta">{s["model"]} — '
                f'rule={s["rule"]:.2f} | words={s["words"]:.2f} | rm={s["rm"]:+.2f} | rep3={s["rep3"]:.2f} | eos={s["eos"]}</div>'
                f'{_highlight_words_html(s["text"], p["words"])}</div>'
            )
            md_parts.append(
                f"- **`{s['model']}`** (rule={s['rule']:.2f}, words={s['words']:.2f}, rm={s['rm']:+.2f}, eos={s['eos']}): "
                f"{_highlight_words_md(s['text'], p['words'])}"
            )
        html_parts.append("</div>")
        md_parts.append("")
    html_parts.append("</body></html>")
    (out_dir / "13_sample_quality_card.html").write_text("\n".join(html_parts), encoding="utf-8")
    (out_dir / "13_sample_quality_card.md").write_text("\n".join(md_parts), encoding="utf-8")

    # 15: Word-hit heatmap across the 6 reported test prompts (exact-word match + score)
    models = [s["model"] for s in prompts[0]["samples"]]
    mat = np.zeros((len(prompts), len(models)))
    annots: list[list[str]] = []
    for i, p in enumerate(prompts):
        row_a = []
        for j, s in enumerate(p["samples"]):
            hits = sum(_word_hit(s["text"], w) for w in p["words"])
            mat[i, j] = hits / max(len(p["words"]), 1)
            row_a.append(f"{hits}/{len(p['words'])}\n(rule {s['rule']:.2f})")
        annots.append(row_a)

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    im = ax.imshow(mat * 100.0, cmap="YlGn", vmin=0.0, vmax=100.0, aspect="auto")
    ax.set_xticks(range(len(models)), [m.replace("_curriculum", "").replace("_moe_200m", "") for m in models])
    ax.set_yticks(range(len(prompts)), [f"P{p['num']}: {', '.join(p['words'])}" for p in prompts])
    ax.grid(False)
    for i in range(len(prompts)):
        for j in range(len(models)):
            tc = "#FFFFFF" if mat[i, j] > 0.72 else PALETTE["ink"]
            ax.text(j, i, annots[i][j], ha="center", va="center", color=tc, fontsize=8.4, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Exact Required-Word Hits (%)")
    ax.set_title("Per-Prompt Word-Hit Matrix (Frozen Test Sample Set, Seed 101)")
    fig.savefig(out_dir / "15_sample_word_hit_matrix.png")
    plt.close(fig)


def generate_readme_and_latex_tables(csv_path: Path, out_dir: Path) -> None:
    if not csv_path.exists():
        return
    sections: dict[str, dict[str, dict[str, str]]] = {}
    metric_order: dict[str, list[str]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            sec, mod, met, val = row["section"], row["model"], row["metric"], row["value"]
            sections.setdefault(sec, {}).setdefault(mod, {})[met] = val
            ml = metric_order.setdefault(sec, [])
            if met not in ml:
                ml.append(met)

    def _tex_esc(s: str) -> str:
        return s.replace("_", "\\_").replace("%", "\\%").replace("±", "$\\pm$").replace("→", "$\\rightarrow$")

    out = ["# Auto-Generated README & LaTeX Tables", "", "Generated directly from `reports/figures/summary_metrics.csv`.", ""]
    for sec in ("pretrain", "reward_model", "alignment"):
        if sec not in sections:
            continue
        cols = metric_order[sec]
        title = sec.replace("_", " ").title()
        out.extend([f"## {title} — Markdown", "", "| Model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)])
        for mod, kv in sections[sec].items():
            out.append(f"| `{mod}` | " + " | ".join(kv.get(c, "—") for c in cols) + " |")
        out.extend(
            [
                "",
                f"## {title} — LaTeX (`booktabs`)",
                "",
                "```latex",
                "\\begin{table}[h]",
                "\\centering",
                f"\\caption{{NanoAlign-MoE frozen test-split results: {title}}}",
                "\\begin{tabular}{l" + "r" * len(cols) + "}",
                "\\toprule",
                "Model & " + " & ".join(_tex_esc(c) for c in cols) + " \\\\",
                "\\midrule",
            ]
        )
        for mod, kv in sections[sec].items():
            out.append(_tex_esc(mod) + " & " + " & ".join(_tex_esc(kv.get(c, "--")) for c in cols) + " \\\\")
        out.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", "```", ""])

    (out_dir / "14_readme_and_latex_tables.md").write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate extended NanoAlign-MoE diagnostics, cards, and tables.")
    parser.add_argument("--logs-dir", type=str, default="logs")
    parser.add_argument("--report-path", type=str, default="reports/final_report.md")
    parser.add_argument("--csv-path", type=str, default="reports/figures/summary_metrics.csv")
    parser.add_argument("--val-prefs", type=str, default="data/prefs/val.jsonl")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--out-dir", type=str, default="reports/figures")
    parser.add_argument("--skip-rm-hist", action="store_true", help="Skip loading RM checkpoints for val score histograms.")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    _apply_style()
    logs_dir = Path(args.logs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_09_moe_collapse_before_after(out_dir)
    plot_10_vram_and_runtime_budget(logs_dir, out_dir)
    if not args.skip_rm_hist:
        plot_11_rm_score_distributions(out_dir, args.val_prefs, args.tokenizer_dir, args.cpu)
    plot_12_rl_moe_fix(logs_dir, out_dir)
    generate_sample_cards_and_hit_matrix(Path(args.report_path), out_dir)
    generate_readme_and_latex_tables(Path(args.csv_path), out_dir)

    print(f"Generated extended visuals, cards & tables in {out_dir}:")
    for p in sorted(out_dir.iterdir()):
        if p.name.startswith(("09_", "10_", "11_", "12_", "13_", "14_", "15_")):
            print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
