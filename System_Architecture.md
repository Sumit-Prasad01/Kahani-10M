# Kahani-10M — System Architecture

**Kahani-10M** is a modular, from-scratch decoder-only **Mixture-of-Experts (MoE)** language model (`src/tinyllm/`) trained, aligned (SFT → Margin Reward Model → PPO / GRPO), tracked, and evaluated **entirely on a single laptop NVIDIA GeForce RTX 3050 (4 GB VRAM)**.

![End-to-End Pipeline](reports/figures/08_architecture_pipeline_diagram.png)

---

## 1. Design Principles & Hardware Envelope

| Constraint / Target | Verified Value / Design Choice |
|---|---|
| GPU Hardware | `NVIDIA GeForce RTX 3050 Laptop GPU`, **4,096 MiB** total VRAM (`3,306 MiB` free idle, cc 8.6) |
| Runtime Stack | Python **3.12.9**, `torch 2.16.0+cu132`, CUDA **13.2**, native `bf16` + TF32 + fused AdamW |
| Active Parameter Target | ~`10M` active parameters (`9,999,680` dense; **`10,009,952`** active / **`26,230,112`** total MoE) |
| External Tokenizer Deps | **Zero** — custom pure-Python byte-level BPE (`vocab_size=4096`) |
| Experiment Tracking | Local MLflow (`sqlite:///mlflow.db`, artifacts under `mlruns/`) + UTF-8 file logs (`logs/`) |
| Config Discipline | Zero magic numbers in training loops; all hyperparameters in YAML (`configs/*.yaml`) |
| Verification | **50/50** unit, parity, causal-mask, KV-cache, resume, MoE, SFT, RM, PPO, and GRPO tests |

---

## 2. End-to-End System Pipeline

```mermaid
flowchart LR
    D1["TinyStoriesV2-GPT4<br/>(200 MB train, 5 MB val/test)"] --> TOK["Pure-Python Byte-BPE<br/>vocab=4096, SHA-256 locked"]
    TOK --> BIN["uint16 np.memmap<br/>non-overlapping 512-tok chunks"]
    BIN --> PT["MoE Pretraining<br/>26.2M total / 10.0M active<br/>3 ep, bf16 (61.9m, 2.23 GB)"]
    D2["TinyStoriesInstruct<br/>(12k train, 1k val/test)"] --> SFT["SFT (Curriculum)<br/>exact single-seq masking<br/>3 ep (8.8m, 2.20 GB)"]
    PT --> SFT
    D3["Rule-Based Pref Pairs<br/>(24k train, 2k val/test)<br/>4 neg types, EOS stripped"] --> RM["Margin=1.0 Reward Model<br/>causal last-non-pad pooling<br/>2 ep (27.4m, 1.94 GB)"]
    SFT --> RM
    SFT --> RL["RLHF: PPO vs GRPO<br/>GPU phase-swapping<br/>60 upd x 16 = 960 rollouts<br/>(41.0m, 697 MiB peak)"]
    RM --> RL
    RL --> EV["Frozen Test Report<br/>BPB, 15-gram/LCS copy,<br/>3 seeds, clean .eval() KL"]
    PT --> EV
    SFT --> EV
    RM --> EV
    EV --> HF["HF Export (dist/Kahani-10M)<br/>weights_only=True state_dicts"]
```

---

## 3. Model Architecture (`src/tinyllm/model/`)

Both the dense baseline (`configs/model_10m.yaml`) and the sparse MoE (`configs/pretrain_moe_200m.yaml`) share a single configurable `TinyLLM` class (`src/tinyllm/model/transformer.py`).

### 3.1 Forward Dataflow & Tensor Shapes

```mermaid
flowchart TD
    IN["Input token IDs: (B, T), T ≤ 512"] --> EMB["tok_emb: Embedding(4096, 320)<br/>(B, T, 320)  [tied with lm_head]"]
    EMB --> BLK["× 8 TransformerBlock layers"]
    subgraph BLOCK ["TransformerBlock (Pre-Norm)"]
        X0["x: (B, T, 320)"] --> N1["RMSNorm(320, eps=1e-8)"]
        N1 --> ATTN["Causal MHA + RoPE(base=10000)<br/>5 heads × head_dim=64, no bias<br/>SDPA + KVCache (optional window/sink)"]
        ATTN --> R1["Residual Add: x + attn_out"]
        X0 --> R1
        R1 --> N2["RMSNorm(320, eps=1e-8)"]
        N2 --> FFN["FFN: SwiGLU Dense (d_ff=704)<br/>OR Stacked-bmm MoE (4×top-1, d_ff=704)"]
        FFN --> R2["Residual Add: x + ffn_out"]
        R1 --> R2
    end
    BLK --> LNF["Final RMSNorm(320, eps=1e-8)"]
    LNF --> HEAD["head: Linear(320, 4096, bias=False)<br/>[shares data_ptr with tok_emb]"]
    HEAD --> LOGITS["logits: (B, T, 4096)"]
```

### 3.2 Exact Parameter Budget

Every figure below is computed directly from instantiated `TinyLLM` modules:

| Component | Dense (`model_10m.yaml`) | MoE 4×top-1 (`pretrain_moe_200m.yaml`) | Active per Token (MoE) |
|---|---:|---:|---:|
| `tok_emb` *(tied with `head`)* | `1,310,720` | `1,310,720` | `1,310,720` |
| `ln1` (RMSNorm) × 8 | `2,560` | `2,560` | `2,560` |
| `attn` (Q, K, V, O; no bias) × 8 | `3,276,800` | `3,276,800` | `3,276,800` |
| `ln2` (RMSNorm) × 8 | `2,560` | `2,560` | `2,560` |
| `gate` (`Linear(320, 4, bias=True)`) × 8 | `0` | `10,272` | `10,272` |
| `SwiGLU` experts (`w1, w2, w3`, `d_ff=704`) × 8 | `5,406,720` *(1 exp)* | `21,626,880` *(4 exp)* | `5,406,720` *(top-1)* |
| `ln_f` (final RMSNorm) | `320` | `320` | `320` |
| **Total Unique Parameters** | **`9,999,680`** | **`26,230,112`** | **`10,009,952`** *(+0.10% vs dense)* |

### 3.3 Key Architecture Details
- **Attention & KV Cache (`attention.py`, `kv_cache.py`):** Supports standard MHA, GQA (`n_kv_heads`), sliding-window + attention-sink cropping, and exact causal masking during chunked prefill (`T > 1` with existing `kv_cache`). Verified against full non-cached forward passes (`atol=1e-5`).
- **Positional Encoding (`positional.py`):** Rotary Position Embeddings (`RoPE`) using configured `rope_base=10000.0`, with optional learned/sinusoidal modes for ablation.
- **Weight Tying & Pure CE:** `head.weight = tok_emb.weight` (`data_ptr()` verified identical). `TinyLLM.forward(..., include_aux_loss=False)` guarantees reported validation/test `loss`, `ppl`, and `BPB` are **100% pure cross-entropy**, never polluted by MoE auxiliary terms.

---

## 4. Zero-Sync Mixture-of-Experts (`src/tinyllm/model/moe.py`)

### 4.1 Why v1 Failed & How v2/v3 Fixed It
1. **Eliminating GPU→CPU syncs (`27.2k → 43.5k tok/s`, +58%):** Early loop-based dispatch (`for e in range(E): if sel.any()`) forced **32 blocking host syncs per micro-step**. Rewritten using stacked `nn.Parameter` weights (`w1`, `w2`, `w3`) and fixed-capacity **`torch.bmm`** dispatch via `F.one_hot → cumsum → index_add_` with a zero sentinel row for dropped overflow tokens. Numerical parity verified against the naive reference loop (`atol=1e-5`).
2. **DeepSeek-V3 Auxiliary-Loss-Free Load Balancing:** Gentle Switch aux loss (`0.01`) alone starved experts (`1.4%` vs `52.4%` load in 3 layers at step 50). We added a non-gradient `expert_bias` buffer updated on routing load error:
   \[
   \text{routing\_scores} = \text{logits} + b_{\text{expert}}, \qquad b_{\text{expert}} \leftarrow b_{\text{expert}} + \eta \left(\frac{1}{E} - \text{load}\right)
   \]
   Crucially, `probs = softmax(logits)` remains **unbiased** — `expert_bias` shifts **selection only**. Combined with `moe_router_jitter = 0.05` and `moe_z_loss_coef = 0.001`:
   - `aux_loss` is **averaged** across all 8 MoE layers (depth-independent).
   - Across the entire 4,542-step 200 MB run, **all 32 experts stayed balanced (`20.5%–31.8%`, zero collapsed layers)**.

![MoE Collapse Before and After](reports/figures/09_moe_collapse_before_after.png)

![MoE Expert Load Heatmap](reports/figures/03_moe_expert_load_heatmap.png)

### 4.2 Deterministic Dropless MoE Routing for RL (`configure_moe_for_rl`)
During RL (PPO/GRPO), `ref_lp` and `old_lp` are computed in `.eval()` (zero jitter, frozen bias, dropless), whereas `new_lp` runs in `.train()`. Leaving training-time MoE settings enabled caused **`26.1%` (up to `46.6%`) of tokens to be dropped to zero** on padded RL minibatches — spiking update-1 `k3_kl` to **`437.0164`** and `clip_fraction` to **`0.23`**. Calling `configure_moe_for_rl(policy)` sets `router_jitter=0.0`, `balance_bias_rate=0.0`, and `capacity_factor=None` during RL, yielding **exact `0.00000000` eval/train logprob parity** at initialization.

![RL MoE Routing Fix](reports/figures/12_rl_moe_routing_fix_before_after.png)

---

## 5. Data & Custom Pure-Python Tokenizer (`src/tinyllm/data/`, `src/tinyllm/tokenizer/`)

### 5.1 Pure-Python Byte-Level BPE (`bpe.py`)
`tokenizers 1.0.1` removed `tokenizers.trainers`, so we implemented a **zero-dependency pure-Python byte-level BPE** from scratch using unique pre-tokenized word counts and a max-heap with lazy invalidation:
- IDs `0..255`: raw UTF-8 bytes (lossless fallback, zero `<unk>`).
- IDs `256..259`: `<|pad|>=256`, `<|endoftext|>=257`, `<|user|>=258`, `<|assistant|>=259` (never emitted by `encode()` on untrusted text).
- IDs `260..4095`: `3,836` learned merges trained **strictly on the 50 MB train split**.
- **Hash guard:** `sha256 = 37a22daf8ae8fb2e79bef7c88782a062ee4defff0dd5e0a9b64f58a1ecc7de5b` checked automatically on every load/checkpoint resume.

### 5.2 Dataset Splits & Leakage Guarantees

| Dataset | Split | Count | Size / Tokens | Duplicate / Overlap Guarantee |
|---|---|---:|---:|---|
| Pretrain 50 MB (`TinyStoriesV2-GPT4`) | train | `61,002` stories | `49.999 MB` / `12,406,743` tok | `0` dup, `0` val/test overlap |
| Pretrain 200 MB (`TinyStoriesV2-GPT4`) | train | `244,229` stories | `199.999 MB` / `49,637,765` tok | `0` dup, `0` val/test overlap |
| Pretrain Frozen Eval (`TinyStoriesV2-GPT4`) | val / test | `6,212` / `6,085` stories | `1,241,015` / `1,240,717` tok | Disjoint whole stories (`uint16` `np.memmap`) |
| SFT (`TinyStoriesInstruct`) | train / val / test | `12,000` / `1,000` / `1,000` | Prompt-digest split | `0` dup, `0` `Random sentence:` leak, `66+46` pretrain overlaps dropped |
| Preferences (`data/prefs/`) | train / val / test | `24,000` / `2,000` / `2,000` | 4 balanced neg types | Prompt-disjoint; `<|endoftext|>` stripped |

---

## 6. Post-Training & Alignment Architecture (`src/tinyllm/posttrain/`)

### 6.1 SFT (`sft.py`)
Single-sequence exact masking eliminates BPE boundary drift:
```text
[<|user|>] + prompt_ids + [<|assistant|>] + story_ids + [<|endoftext|>]
  -100         -100            -100          active          active
```
Exact prompt template (`format_instruct_prompt`): `"Write a short story using these words: w1, w2, w3."`  
Curriculum option sorts epoch 0 by difficulty (`len(words)*20 + len(story.split())`), then shuffles epochs 1–2.

### 6.2 Reward Model (`reward.py`)
- Initialized from `runs/sft_curriculum/best.pt` + linear scalar head `Linear(d_model, 1)`.
- **Causal last-non-pad-token pooling** (strictly matching causal pretraining/SFT attention).
- **Anti-shortcut rule:** `<|endoftext|>` is **stripped** before tokenization/scoring (`eos_invariance_max_diff = 0.000000`).
- **Negative types (balanced):** `shuffled`, `truncated`, `repetitive`, and length-matched `cross_prompt`.
- **Two objectives compared:**
  - Bradley-Terry: \(\mathcal{L}_{\text{BT}} = -\log \sigma(r^+ - r^-)\)
  - Margin Ranking (`margin=1.0`, **selected**): \(\mathcal{L}_{\text{margin}} = \max(0,\, 1.0 - (r^+ - r^-))\)

### 6.3 PPO vs GRPO (`rollout.py`, `ppo.py`, `grpo.py`)

Both algorithms share the **exact same `960`-rollout budget** (`60` updates × `16` trajectories) and use **GPU phase swapping** so only **one** model sits on GPU at a time:

```mermaid
sequenceDiagram
    participant CPU as CPU RAM (Frozen Models)
    participant GPU as RTX 3050 (4 GB VRAM)
    Note over GPU: Phase A: policy.eval() generates rollouts (KV cache, no_grad)
    CPU->>GPU: Swap RM onto GPU (Phase B1)
    Note over GPU: Score EOS-stripped responses (no_grad)
    GPU->>CPU: Return RM to CPU + empty_cache()
    CPU->>GPU: Swap ref LM onto GPU in chunks (Phase B2)
    Note over GPU: Compute ref_lp (no_grad)
    GPU->>CPU: Return ref LM to CPU + empty_cache()
    Note over GPU: Phase C: old_lp snapshot (policy.eval(), no_grad)
    Note over GPU: Phase D: policy.train() clipped updates (dropless MoE)
```

Peak VRAM dropped to just **`615 MiB` (PPO)** and **`697 MiB` (GRPO)** — under **17% of the 4 GB RTX 3050**.

- **PPO objective:** Hidden-state value head + GAE (`γ=1.0, λ=0.95`) + per-token KL reward `-kl_coef * k3_kl`. *Observed flaw:* `0.95^T` discounts terminal reward exponentially, giving 20-token stubs ~790× stronger credit at token 0 than 150-token stories.
- **GRPO objective (selected):** **No value head.** Samples `group_size=4` completions per prompt (`4 prompts × 4 = 16`), computes uniform group-relative advantage \(A_i = r_i - \bar{r}_g\) broadcast equally to **every** active completion token (zero `0.95^T` length bias), and adds explicit non-negative Schulman **k3 KL** directly to the policy loss:
  \[
  \mathcal{L}_{\text{GRPO}} = -\mathbb{E}\!\left[\min\!\left(\rho_t A_i,\; \mathrm{clip}(\rho_t, 1-\epsilon, 1+\epsilon) A_i\right)\right] + \beta\, D_{\text{KL}}^{(k3)}(\pi_\theta \,\|\, \pi_{\text{ref}})
  \]
  where \(D_{\text{KL}}^{(k3)} = \exp(\log \pi_{\text{ref}} - \log \pi_\theta) - (\log \pi_{\text{ref}} - \log \pi_\theta) - 1 \ge 0\).

![VRAM and Runtime Budget](reports/figures/10_vram_and_runtime_budget.png)

---

## 7. Hyperparameter Summary Across All Final Stages

| Parameter | MoE Pretrain (`pretrain_moe_200m`) | SFT (`sft`) | Margin RM (`reward_margin`) | PPO (`ppo`) | GRPO (`grpo`) |
|---|---:|---:|---:|---:|---:|
| Optimizer | Fused AdamW | Fused AdamW | Fused AdamW | Fused AdamW | Fused AdamW |
| Learning Rate | `6.0e-4` | `1.0e-4` | `5.0e-5` | `1.0e-5` | `1.0e-5` |
| Betas / Weight Decay | `0.9, 0.95` / `0.1` | `0.9, 0.95` / `0.1` | `0.9, 0.999` / `0.05` | `0.9, 0.95` / `0.01` | `0.9, 0.95` / `0.01` |
| Batch / Rollouts | `16 × 4 = 64` seqs | `16 × 2 = 32` seqs | `8 × 4 = 32` pairs | `16` prompts × `60` upd | `4×4` group × `60` upd |
| Schedule / Epochs | Warmup 5% + Cosine 10%, `3` ep | Warmup 5% + Cosine 10%, `3` ep | Warmup 5% + Cosine 10%, `2` ep | `2` ppo_ep, `mb=4` | `2` grpo_ep, `mb=4` |
| `kl_coef` / `clip_ratio` | — | — | — | `0.05` / `0.2` | **`0.10`** / `0.2` |
| Precision / TF32 | `bf16` / `true` | `bf16` / `true` | `bf16` / `true` | `bf16` / `true` | `bf16` / `true` |
| Measured Runtime / VRAM | `61.9m` / `2,225 MiB` | `8.8m` / `2,197 MiB` | `27.4m` / `1,936 MiB` | `35.1m` / `615 MiB` | `41.0m` / `697 MiB` |

---

## 8. Repository Layout

```text
Kahani-10M/
├── configs/                # All YAML hyperparameters (zero magic numbers in loops)
├── src/tinyllm/
│   ├── config/             # ModelConfig, DataConfig, TokenizerConfig, TrainConfig
│   ├── data/               # TinyStories memmap, TinyStoriesInstruct, preference pairs
│   ├── tokenizer/          # ByteTokenizer + pure-Python byte-level BPETokenizer
│   ├── model/              # TinyLLM, Attention+KVCache, RoPE, SwiGLU, bmm MoE
│   ├── train/              # AdamW split-decay, WarmupCosineLR, atomic checkpoint, loop
│   ├── posttrain/          # SFT, RewardModel, rollout+phase-swap, PPO, GRPO
│   ├── eval/               # Pure-CE LM eval, generation eval, BPB, 8/15-gram + LCS copy
│   ├── infer/              # KV-cached sampling (temperature, top-k, top-p, EOS)
│   └── tracking/           # Single MLflow wrapper + UTF-8 run file logger
├── scripts/                # Entry points: prepare/train/eval/infer/compare/final_report/visuals/export_hf
├── tests/                  # 50 passing unit, parity, masking, resume, MoE & RL tests
├── reports/                # Markdown reports + 13 PNG charts, CSV, HTML cards, LaTeX tables
├── Evaluation_Report.md    # Research-grade empirical report
└── System_Architecture.md  # This document
```

---

## 9. Silent Bugs Caught & Fixed During Engineering

| Stage | Silent Bug | Fix & Proof |
|---|---|---|
| Architecture | Final RMSNorm replaced by `nn.Identity()`; `head` untied (`+1.31M` params); `RoPECache` hardcoded `10000.0` | Fixed in `transformer.py` & `positional.py`; exact `9,999,680` params verified |
| KV Cache | Uncropped K/V stored back into cache; `is_causal = kv_cache is None` broke prefill with `T > 1` | Stored cropped tensors + explicit causal-offset mask; `atol=1e-5` parity test |
| Pretrain Resume | `WarmupCosineLR` lacked `state_dict()` (reset LR to step 0) | Full scheduler + RNG + MLflow `run_id` atomic persistence; `abs=1e-5` resume parity |
| MoE Eval | `aux_loss` summed across 8 layers and added into reported `val_loss`/`BPB` (`~+0.40` nats inflation) | Averaged across layers + `include_aux_loss=False` in eval |
| SFT Parser | `Random sentence:` metadata glued onto 3rd required word in `1,126/89/91` rows | Updated `_FIELD_RE` + inline split; rebuilt dataset (`0` leaks) + regression test |
| RL MoE Routing | `.eval()`/`.train()` mismatch dropped `26%` of tokens & spiked update-1 `kl_ref=437.0` | Shared `configure_moe_for_rl()`; `kl_ref` dropped **`437.0 → 0.0137`** |
| RL Evaluator | `_load_lm()` omitted `.eval()`, inflating `reports/grpo.md` `kl_to_sft` to `144.52` | Added `.eval()` in `eval_rl.py`; clean 3-seed KL verified (`0.1099` test) |
