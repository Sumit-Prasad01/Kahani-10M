from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import torch

from tinyllm.config import ModelConfig
from tinyllm.model import TinyLLM

_FIGURES = [
    "08_architecture_pipeline_diagram.png",
    "01_pretrain_curves.png",
    "02_byte_vs_bpe_reversal.png",
    "03_moe_expert_load_heatmap.png",
    "04_sft_and_rm_curves.png",
    "05_ppo_vs_grpo_dynamics.png",
    "06_final_test_alignment_dashboard.png",
    "07_copy_check_cliches_vs_lcs.png",
    "09_moe_collapse_before_after.png",
    "10_vram_and_runtime_budget.png",
    "11_rm_score_distributions.png",
    "12_rl_moe_routing_fix_before_after.png",
    "15_sample_word_hit_matrix.png",
]


def _copy_tokenizer(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("tokenizer.json", "meta.json"):
        shutil.copy2(src_dir / fname, dst_dir / fname)


def _copy_figures(fig_names: list[str], src_dir: Path, dst_dir: Path) -> list[str]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for name in fig_names:
        p = src_dir / name
        if p.exists():
            shutil.copy2(p, dst_dir / name)
            copied.append(name)
    return copied


def _export_weights_only(ckpt_path: Path, out_dir: Path) -> dict[str, Any]:
    """Save pure tensor state_dict (safe for `weights_only=True`) + separate config.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ModelConfig(**ckpt["config"])
    model = TinyLLM(model_cfg)
    model.load_state_dict(ckpt["model"], strict=True)

    clean_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    model_out = out_dir / "model.pt"
    torch.save(clean_state, model_out)

    # Verify safe loading with weights_only=True and strict state_dict match.
    reloaded = torch.load(model_out, map_location="cpu", weights_only=True)
    check_model = TinyLLM(model_cfg)
    check_model.load_state_dict(reloaded, strict=True)

    meta = {
        "model_config": model_cfg.to_dict(),
        "total_parameters": model.count_parameters(unique_only=True),
        "active_parameters": model.count_active_parameters(),
        "tokenizer_sha256": ckpt.get("tokenizer_sha256"),
        "source_checkpoint": str(ckpt_path.as_posix()),
        "mlflow_run_id": str(ckpt.get("mlflow_run_id", "none")),
        "step": int(ckpt.get("step", 0)),
        "best_val_loss": float(ckpt.get("best_val_loss", 0.0)),
    }
    (out_dir / "config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return {
        "size_mb": model_out.stat().st_size / (1024**2),
        "total_params": meta["total_parameters"],
        "active_params": meta["active_parameters"],
        "mlflow_run_id": meta["mlflow_run_id"],
        "step": meta["step"],
        "tokenizer_sha256": meta["tokenizer_sha256"],
    }


def _load_env_token(env_var: str, env_file: Path | None = None) -> str | None:
    token = os.environ.get(env_var)
    if token and token.strip():
        return token.strip()
    if env_file is not None and env_file.exists():
        for raw in env_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == env_var:
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    return None


def _write_combined_card(
    out_dir: Path,
    repo_id: str,
    base_info: dict[str, Any],
    grpo_info: dict[str, Any],
) -> None:
    card = f"""---
language:
- en
license: mit
tags:
- pytorch
- moe
- mixture-of-experts
- grpo
- rlhf
- tinystories
- small-language-model
- bpe-from-scratch
datasets:
- roneneldan/TinyStories
- roneneldan/TinyStoriesInstruct
pipeline_tag: text-generation
---

# Kahani-10M

Two **10M-active / 26.2M-total parameter** Decoder-only **Mixture-of-Experts (4 experts, top-1)** language models trained **entirely from scratch** (including a zero-dependency pure-Python byte-level BPE tokenizer, `vocab_size=4096`) on a **single laptop RTX 3050 (4 GB VRAM)**.

*Kahani* (कहानी) means *"story"*.

## Included Models

| Subfolder | Description | Size (`model.pt`) | Key Frozen-Test Result |
|---|---|---:|---|
| **`Kahani-10M-MoE/`** | Pretrained base MoE (`200 MB` TinyStories × 3 ep, `0/32` collapsed) | `{base_info['size_mb']:.1f} MB` | **`0.4954` BPB**, `3.99` PPL, `0.040` `rep3` |
| **`Kahani-10M-grpo/`** | Aligned instruct model (SFT → Margin RM → GRPO, `697 MiB` peak VRAM) | `{grpo_info['size_mb']:.1f} MB` | **`60.4%` word inclusion** (`10.9×` base), `0.7815` rule, `KL=0.1099` |
| **`tokenizer/`** | Shared pure-Python byte-level BPE (`vocab_size=4096`) | `68.7 KB` | `sha256={base_info['tokenizer_sha256']}` |

Both `model.pt` files store **pure detached tensor `state_dict`s only** (safe for `torch.load(..., weights_only=True)`).

![Pipeline Overview](figures/08_architecture_pipeline_diagram.png)

## Frozen Test-Split Benchmarks

### Pretraining (`test.bin`, Pure Cross-Entropy)
| Model | Params (Active) | Test Loss | PPL | **BPB** | `rep3` | `distinct` | Proper End | `copy-15` | `max LCS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Byte baseline (500 steps) | 8.77M (8.77M) | 0.8597 | 2.36 | **1.2403** | 0.168 | 0.211 | 0.000 | 0.000 | 12w |
| Dense BPE 50 MB (8 ep) | 10.00M (10.00M) | 1.6310 | 5.11 | **0.5839** | 0.060 | 0.571 | 0.500 | 0.056 | 18w |
| Dense BPE 200 MB (3 ep) | 10.00M (10.00M) | 1.4415 | 4.23 | **0.5161** | 0.043 | 0.585 | 0.667 | 0.167 | 19w |
| **`Kahani-10M-MoE`** | **26.23M (10.01M)** | **1.3838** | **3.99** | **`0.4954`** | **0.040** | **0.578** | **0.611** | **0.111** | **16w** |

### Alignment (`data/sft/test.jsonl`, 32 Prompts × 3 Seeds)
| Stage | Rule (mean±std) | **Required Words (mean±std)** | RM Score | KL→SFT (med) | Avg Len | `rep3` | Proper End | PPL (drift) | Check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Base (`Kahani-10M-MoE`) | 0.4419±0.007 | **5.6%**±0.6% | +0.07 | 0.4475 (0.0350) | 105.4 | 0.046 | 66.7% | 4.71 (+0.57) | — |
| SFT (`TinyStoriesInstruct`) | 0.6550±0.040 | **52.1%**±4.5% | +0.54 | 0.0000 (0.0000) | 153.8 | 0.033 | 40.6% | 4.14 (+0.00) | — |
| PPO (`best.pt`, upd 47)* | 0.6734±0.028 | **41.0%**±3.9% | +2.75 | 0.2833 (0.0291) | 50.5 | 0.045 | 99.0% | 4.85 (+0.71) | WARNING |
| **`Kahani-10M-grpo`** | **`0.7815`±0.020** | **`60.4%`±3.6%** | **+2.84** | **`0.1099` (0.0065)** | **99.1** | **`0.025`** | **94.8%** | **4.48 (+0.34)** | **CLEAN** |

*\\*Disclosed confounder:* PPO ran with `kl_coef=0.05` and prior to the `configure_moe_for_rl()` fix (which disabled MoE jitter, in-place bias updates, and `capacity_factor=1.25` token dropping during RL `.train()` passes). GRPO ran with `kl_coef=0.10` and deterministic dropless MoE routing (`update-1 kl_ref` dropped from `437.0 → 0.0137`).

![Pretraining Curves](figures/01_pretrain_curves.png)
![MoE Collapse Before and After](figures/09_moe_collapse_before_after.png)
![PPO vs GRPO Dynamics](figures/05_ppo_vs_grpo_dynamics.png)
![Final Test Alignment Dashboard](figures/06_final_test_alignment_dashboard.png)

## Quickstart (Using `tinyllm` from the Repo)

### 1. Base Storytelling (`Kahani-10M-MoE`)
```python
import json, torch
from huggingface_hub import snapshot_download
from tinyllm.config import ModelConfig
from tinyllm.infer import generate
from tinyllm.model import TinyLLM
from tinyllm.tokenizer import BPETokenizer

repo = snapshot_download("{repo_id}")
meta = json.loads(open(f"{{repo}}/Kahani-10M-MoE/config.json").read())
tok = BPETokenizer.load(f"{{repo}}/tokenizer", expected_sha256=meta["tokenizer_sha256"])
model = TinyLLM(ModelConfig(**meta["model_config"])).eval()
model.load_state_dict(torch.load(f"{{repo}}/Kahani-10M-MoE/model.pt", map_location="cpu", weights_only=True), strict=True)

idx = torch.tensor([tok.encode("Once upon a time, there was a little")])
out = generate(model, idx, max_new_tokens=128, temperature=0.8, top_k=40, top_p=0.95, eos_id=tok.eos_id)
print(tok.decode(out[0].tolist()))
```

### 2. Instruction-Following (`Kahani-10M-grpo`)
```python
prompt = "Write a short story using these words: put, helmet, impressive."
meta = json.loads(open(f"{{repo}}/Kahani-10M-grpo/config.json").read())
model = TinyLLM(ModelConfig(**meta["model_config"])).eval()
model.load_state_dict(torch.load(f"{{repo}}/Kahani-10M-grpo/model.pt", map_location="cpu", weights_only=True), strict=True)

ids = [tok.user_id] + tok.encode(prompt) + [tok.assistant_id]
out = generate(model, torch.tensor([ids]), max_new_tokens=160, temperature=0.8, top_k=40, top_p=0.95, eos_id=tok.eos_id)
resp_ids = out[0].tolist()[len(ids):]
if tok.eos_id in resp_ids:
    resp_ids = resp_ids[:resp_ids.index(tok.eos_id)]
print(tok.decode(resp_ids))
```

## Limitations
- Scoped strictly to English children's stories (`TinyStories` / `TinyStoriesInstruct`).
- Occasional 10M-scale grammar slips (`"a ugly apron"`, `"rides ride"`) and formulaic openings (`Lily`, `Tim`).
- MoE routing runs ~2.1× slower at inference than a matched 10M dense model on a single GPU.
- Reward model was trained on synthetic offline negatives (`shuffled`, `truncated`, `repetitive`, `cross_prompt`).
"""
    (out_dir / "README.md").write_text(card, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Kahani-10M (single HF repo) and optionally upload via HF_TOKEN.")
    parser.add_argument("--repo-id", type=str, required=True, help="Target Hugging Face repo, e.g. username/Kahani-10M")
    parser.add_argument("--token-env", type=str, default="HF_TOKEN", help="Environment variable holding HF write token.")
    parser.add_argument("--env-file", type=str, default=".env", help="Optional fallback .env file to read token from.")
    parser.add_argument("--base-ckpt", type=str, default="runs/pretrain_moe_200m/best.pt")
    parser.add_argument("--grpo-ckpt", type=str, default="runs/grpo/last.pt")
    parser.add_argument("--tokenizer-dir", type=str, default="artifacts/tokenizer")
    parser.add_argument("--figures-dir", type=str, default="reports/figures")
    parser.add_argument("--out-dir", type=str, default="dist/Kahani-10M")
    parser.add_argument("--private", action="store_true", help="Create repo as private when uploading.")
    parser.add_argument("--upload", action="store_true", help="Upload exported folder to Hugging Face using token env var.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    base_info = _export_weights_only(Path(args.base_ckpt), out_dir / "Kahani-10M-MoE")
    grpo_info = _export_weights_only(Path(args.grpo_ckpt), out_dir / "Kahani-10M-grpo")
    _copy_tokenizer(Path(args.tokenizer_dir), out_dir / "tokenizer")
    copied_figs = _copy_figures(_FIGURES, Path(args.figures_dir), out_dir / "figures")
    _write_combined_card(out_dir, args.repo_id, base_info, grpo_info)

    print(
        f"Exported single HF repo -> {out_dir}\n"
        f"  - Kahani-10M-MoE/model.pt  ({base_info['size_mb']:.1f} MB, weights_only=True verified)\n"
        f"  - Kahani-10M-grpo/model.pt ({grpo_info['size_mb']:.1f} MB, weights_only=True verified)\n"
        f"  - tokenizer/ (tokenizer.json, meta.json)\n"
        f"  - figures/ ({len(copied_figs)} PNGs)\n"
        f"  - README.md (model card for {args.repo_id})"
    )

    if args.upload:
        token = _load_env_token(args.token_env, Path(args.env_file))
        if not token:
            raise RuntimeError(
                f"Hugging Face token not found in environment variable '{args.token_env}' "
                f"(or '{args.env_file}'). Set $env:{args.token_env} before running with --upload."
            )
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Upload Kahani-10M (Kahani-10M-MoE + Kahani-10M-grpo, tokenizer, model card, figures)",
        )
        print(f"Uploaded successfully -> https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
