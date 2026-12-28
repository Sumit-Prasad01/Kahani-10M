# Engineering Log — Kahani-10M

Living record of **what broke**, **how we fixed it**, **why every major decision was made**, and **verified measured results** across all phases.
All numbers come directly from actual command outputs, manifests, logs, and evaluation reports — nothing is estimated unless explicitly labeled.

---

## Quick Decision Index

| Area | Decision | Why |
|---|---|---|
| Project / package layout | `Kahani-10M` distribution name; `src/tinyllm/` import package | Matches `AGENTS.md` layout while using the project's real name in `pyproject.toml` and `README.md`. |
| Cleanup strategy | Keep `llm_from_scratch/part_*` untouched until all parts are converted; delete whole folder at the end | Preserves parity-test imports and migration reference with one clean final removal after git commit + approval. |
| Main dense model | `vocab=4096, d_model=320, n_layers=8, n_heads=5, d_ff=704, ctx=512`, RMSNorm, RoPE, SwiGLU, tied embeddings, no bias (**9,999,680** params) | Matches `.agents/skills/model-architecture/SKILL.md` and `count_params.py` exactly. |
| Tokenizer | Pure-Python byte-level BPE from scratch (`0..255` raw bytes, `256..259` specials, `260..4095` merges) | Zero dependency on `tokenizers` (v1.0.1 removed `trainers`), full ownership, lossless UTF-8 fallback, zero special-token injection. |
| Pretrain dataset format | `uint16` `np.memmap`, non-overlapping `512`-token chunks, HTTP Range prefix download | 4× smaller than `int64`, avoids downloading 2.23 GB for 50–200 MB subsets, eliminates stride-1 epoch inflation. |
| Cross-tokenizer metric | **Bits-per-byte (`BPB`)** = `loss_nats / (ln(2) * bytes_per_token)` | Raw per-token loss/perplexity cannot compare byte (`1.0` B/tok) vs BPE (`~4.03` B/tok) models. |
| MoE dispatch & balancing | Stacked `torch.bmm` fixed-capacity dispatch + DeepSeek-V3 auxiliary-loss-free `expert_bias` + router jitter + z-loss | Eliminates 32 blocking GPU→CPU `.any()` syncs per micro-step and stops early expert collapse without polluting CE gradients. |
| Base data scale | Scaled from **50 MB × 8 epochs** to **200 MB × 3 epochs** (frozen `val`/`test` & tokenizer) | Closer to Chinchilla (`20N ≈ 200M` tokens for 10M model); cut train→val overfitting gap ~7× (`+0.32 → +0.046` nats). |
| Base checkpoint for post-training | **`runs/pretrain_moe_200m/best.pt`** (`26.23M` total / `10.01M` active) | Strongest model on frozen `val` (`BPB = 0.4927`, `ppl = 3.96`), zero expert collapse (`min = 0.205`). Tradeoff accepted: ~2× slower RLHF rollouts and `+640 MiB` VRAM vs dense. |
| Phase 9 RM pooling *(locked)* | **Causal last-non-pad-token pooling** | Strictly matches causal attention used during pretraining and SFT. |
| Phase 9 RM anti-cheat *(locked)* | **Strip `<|endoftext|>` before RM scoring** | Prevents the judge from learning `"EOS marker present == good"` and ignoring actual story quality. |

---

## Phase 1 — Setup & Environment Verification

### Verified Hardware & Software
- **GPU:** `NVIDIA GeForce RTX 3050 Laptop GPU` — **4,096 MiB total**, **3,306 MiB free at idle**, compute capability **8.6** (Ampere)
- **Python / PyTorch / CUDA:** Python **3.12.9**, `torch 2.16.0+cu132`, CUDA **13.2**, `cuda.is_available() == True`, **`bf16 == True`**
- **Disk (`C:`):** **30.61 GB free** (`424.50 GB` used)
- **Pre-installed key packages:** `mlflow 3.19.0`, `datasets 5.2.0`, `huggingface_hub 2.8.0`, `numpy 2.5.5`, `PyYAML 6.0.5`, `pytest 9.2.0`, `tqdm 4.70.2`, `Kahani-10M 0.1.0` (editable).
- **Unavailable inside sandbox:** `nvidia-smi` (not on PATH) and `Get-CimInstance` (CIM access denied), so exact Windows build and system RAM were not read.

### Issues & Fixes
- **`.gitignore` gap:** Repo did not ignore `data/`, `runs/`, `artifacts/`, `checkpoints/`, `logs/`, `mlflow.db*`, `mlartifacts/`, `mlruns/`, `*.pt`, `*.bin`. **Fix:** Added all of them to `.gitignore`.
- **Root files unrelated/broken:** Old `opus_books` en→it tutorial (`config.py`, `dataset.py`, `logger.py`, `model.py`, `train.py`, `requirements.txt`) had multiple crash bugs (documented in `docs/INVENTORY.md`). Left untouched for final cleanup.
- **Agent execution policy:** Updated `AGENTS.md` (with user approval) so the agent runs diagnostics, editable installs, unit/parity tests, and short smoke checks, while the user runs final/full training, final evaluations, and approves deletions.

---

## Phase 2 — Modular Refactor (`src/tinyllm/`) & Parity Tests

### Silent Bugs Found in Original `part_1`..`part_5` (All Fixed in `src/tinyllm/`)
Every one of these ran **without throwing an error** in the original tutorial code:

| Original File | Silent Bug | Fix | Proof |
|---|---|---|---|
| `part_3/model_modern.py` | `self.ln_f = nn.Identity() if use_rmsnorm else nn.LayerNorm(...)` dropped final RMSNorm (`320` missing params). | Always build `ln_f = build_norm(cfg.norm, cfg.d_model, ...)` in `src/tinyllm/model/transformer.py`. | `tests/test_param_count.py` |
| `part_3/model_modern.py` | `head` was untied from `tok_emb` (`+1,310,720` unintended params). | `self.head.weight = self.tok_emb.weight` when `tie_embeddings=True`. | `tests/test_param_count.py` (`9,999,680` exact, matching `data_ptr()`) |
| `part_3/attn_modern.py` | Cropped `k_all`/`v_all` for sliding-window+sink attention, but stored **uncropped** tensors into `new_cache` (unbounded growth). | Store cropped `crop_kv()` output into `KVCache` in `src/tinyllm/model/attention.py`. | `tests/test_kv_cache_parity.py` |
| `part_3/attn_modern.py` | `is_causal = kv_cache is None` broke causality whenever `kv_cache` was passed with `T > 1`. | Build explicit causal-offset mask when `kv_cache is not None` and `T > 1`. | `test_chunked_prefill_matches_full_forward` |
| `part_3/rope_custom.py` | `RoPECache._build()` hardcoded `10000.0` instead of `self.base`. | Use `self.base` in `src/tinyllm/model/positional.py`. | `tests/test_parity_part1_3.py` |
| `part_3/swiglu.py` | Took `mult` (`4 * dim`) instead of explicit `d_ff` (`704`). | Explicit `d_ff` in `src/tinyllm/model/mlp.py`. | `tests/test_param_count.py` |
| `part_3/model_modern.py` | `generate()` defaulted `eos_id=1` (collides with byte `0x01`/non-EOS BPE ID) and had debug `print()` calls. | `eos_id=None` default, clean cache-boundary guard in `src/tinyllm/infer/sampling.py`. | `test_generate_cache_matches_nocache_greedy` |
| `part_2/tokenizer.py` vs `part_3/tokenizer.py` | Duplicate classes; `encode()` returned `Tensor` instead of `list[int]`. | Single `ByteTokenizer` in `src/tinyllm/tokenizer/byte.py` returning `list[int]`. | `test_byte_tokenizer_roundtrip` |
| `part_5/gating.py` | Commented debug prints; top-k weights not renormalized for `k > 1`; no per-expert load metric. | Renormalized top-k weights + `load` output in `src/tinyllm/model/moe.py`. | `tests/test_moe.py` |
| `part_5/block_hybrid.py` | Hardcoded GELU dense branch even when `swiglu=True`. | Uses `build_mlp("swiglu" if swiglu else "gelu", ...)`. | `tests/test_moe.py` |

- **Why old tests missed these:** They only checked shapes (e.g., `k.size(2) <= 6`) instead of numerical parity against full forward passes (`atol=1e-5`), causal invariance (`atol=1e-6`), or exact parameter counts.
- **Verified:** `count_params.py` → **`9,999,680` unique/active**, `tied_embeddings: True`; `pytest` → **`27 passed in 5.90s`**.

---

## Phase 3 — Cleanup Audit

- Documented duplicate candidates (`part_2/utils.py` ↔ `part_3/utils.py`, `part_8/{policy,rollout,eval_ppo}.py` ↔ `part_9/{policy,rollout,eval_ppo}.py`), root `opus_books` files, and committed demo artifacts in `docs/CLEANUP_CANDIDATES.md`.
- **Decision:** Keep `llm_from_scratch/` untouched until Phases 4–12 finish, then retire `tests/test_parity_part1_3.py` and delete the entire `llm_from_scratch/` folder in one clean approved commit.

---

## Phase 4 — Data Pipeline & Pure-Python BPE Tokenizer

### What Broke & How We Fixed It
- **Failure:** `ImportError: cannot import name 'trainers' from 'tokenizers'`.
  - **Root cause:** `.venv` has Hugging Face **`tokenizers 1.0.1`**, which temporarily removed `tokenizers.trainers` (`BpeTrainer`) and `pre_tokenizers.ByteLevel`.
  - **Fix (user choice):** Removed `tokenizers` from `pyproject.toml` and implemented a **zero-dependency pure-Python byte-level BPE** in `src/tinyllm/tokenizer/bpe.py`:
    - IDs `0..255`: raw UTF-8 bytes (lossless fallback, zero `<unk>`).
    - IDs `256..259`: `<|pad|>`, `<|endoftext|>`, `<|user|>`, `<|assistant|>` (never emitted by `encode()` on untrusted text).
    - IDs `260..4095`: `3,836` learned merges via unique pre-tokenized word counts + max-heap with lazy invalidation.
    - `save()`/`load()` enforces SHA-256 verification against both `meta.json` and checkpoint hashes.
- **Tests:** `tests/test_tokenizer.py` and `tests/test_data_pipeline.py` passed (**`32 passed in 6.24s`** total suite).

### Verified 50 MB Dataset & Tokenizer (`data/manifest.json`, `artifacts/tokenizer/meta.json`)
- Source: `roneneldan/TinyStories` (`TinyStoriesV2-GPT4-train.txt` via HTTP Range prefix; full `TinyStoriesV2-GPT4-valid.txt`). Trailing partial story dropped so no story is ever cut in half.
- **Train:** `61,002` stories | `49,999,456` B | `12,406,743` BPE tokens (`uint16`)
- **Val:** `6,212` stories | `4,999,790` B | `1,241,015` BPE tokens (`uint16`)
- **Test:** `6,085` stories | `4,999,963` B | `1,240,717` BPE tokens (`uint16`)
- **Duplicates / overlap:** `0` duplicates, `0` train/val/test overlap.
- **Tokenizer compression:** `vocab_size = 4096`, `val_bytes_per_token = 3.9440`, `sha256 = 37a22daf8ae8fb2e79bef7c88782a062ee4defff0dd5e0a9b64f58a1ecc7de5b`.

---

## Phase 5 — MLflow Tracking, File Logger & Eval Harness

### What Broke & How We Fixed It
- **Failure:** `scripts/log_tokenizer.py` failed with `MlflowException: Invalid value "special_token_ids.<|pad|>"`.
  - **Root cause:** MLflow forbids `<`, `|`, `>` in param keys. Also, calling `tracker.start()` inside `with MLflowTracker(...)` triggered double-start.
  - **Fix:** Added `_sanitize_param_key()` and `try/except -> end("FAILED")` cleanup inside `MLflowTracker.start()`, fixed `log_tokenizer.py` to call `start()` before `with tracker:`, and added special-char key coverage to `tests/test_tracking.py`.
- **Logging addition (user request):** Built `src/tinyllm/tracking/logger.py` writing UTF-8 console + file logs under `logs/<run_name>_<timestamp>.log` (clean handler replacement/closure so tests don't leak handles or duplicate lines), wired across `train/loop.py`, `mlflow_tracker.py`, `posttrain/sft.py`, and all scripts, with log files attached as MLflow artifacts.
- **Verified:** Full suite **`38 passed in 48.91s`**; logging + tracking tests **`7 passed in 25.82s`**; tokenizer logged to `sqlite:///mlflow.db`.

---

## Phase 6 — Pretraining (4 GB RTX 3050) & 200 MB Scaling Experiment

### Bugs Fixed from `part_4`
- Deprecated `torch.cuda.amp.GradScaler` → native `bf16` autocast (no scaler needed), TF32 on, fused AdamW.
- `WarmupCosineLR` lacked `state_dict()`/`load_state_dict()` and decayed to `0` → added full state persistence and cosine decay to `10%` `min_lr`.
- Non-atomic checkpoint saves without RNG/hash/run_id → `fsync` + `os.replace`, full Python/NumPy/Torch/CUDA RNG state, tokenizer SHA-256 refusal check, MLflow `run_id` reuse.
- `dataset_bpe.py` loaded raw text into RAM as `int64` with stride-1 windows → `uint16` `np.memmap` non-overlapping chunks.
- Weight decay applied to norms/embeddings → `split_decay_params()` excludes 1D norms, biases, and embeddings.
- `it_t0` timed only last micro-step → times full accumulated optimizer step.
- **Test bug caught:** Initial `test_exact_pretrain_resume_loss_parity` passed `max_steps=3` for `part1` vs `max_steps=6` for `full` (different cosine schedules!). Fixed by adding `stop_after_step=3` while keeping `max_steps=6` — matching real interruption & resume. Verified exact loss parity (`abs=1e-5`) and same MLflow `run_id` (`42/42` tests passing).

### Verified GPU Smoke Checks (RTX 3050, `bf16`, `micro_batch=16`, `grad_accum=4`)
- **Overfit one batch (150 steps):** loss **`8.3755 → 0.1982`** in `23.3s`, `1,547 MiB` peak VRAM, `52,832 tok/s` mean.
- **50-step smoke run:** `val_loss` **`5.8784`** (@25) → **`5.6119`** (@50, `bpb = 2.0096`), `1,585 MiB` peak VRAM, `47,732 tok/s` mean (~`55k` steady-state).

### Misleading Raw-Loss Comparison Caught (Byte vs BPE)
- `pretrain_byte` (500 steps, ~0.33 byte epochs): raw `val_loss = 0.8592` (`ppl = 2.36`), **`val_bpb = 1.2395`**, `rep3 = 0.1680`, `distinct = 0.2114`, `proper_ending = 0.0000`.
- `pretrain_bpe` (50 MB, 8 epochs): raw `val_loss = 1.6209` (`ppl = 5.06`), **`val_bpb = 0.5805`**, `rep3 = 0.0602`, `distinct = 0.5713`, `proper_ending = 0.5000`.
- **Lesson:** Raw per-token loss made byte look better; **bits-per-byte** reversed the verdict cleanly (BPE ~2.13× better!). Compute-budget caveat noted: 500 byte steps vs 8 BPE epochs.

### Why We Scaled to 200 MB × 3 Epochs (Chinchilla Decision)
- Log audit of `logs/pretrain_bpe_10m_20261227_220607.log` showed **classic multi-epoch overfitting on 50 MB**: `train_loss = 1.3072` vs `val_loss = 1.6243` (**`+0.32` nat gap**), grad norm climbing (`0.579 → 0.731`), and `val_loss` bottoming at epoch 6 (`step 2600`).
- **Chinchilla math:** For `N ≈ 10M`, `20N ≈ 200M` tokens. `200 MB` unique stories = `244,229` stories / `49,637,765` BPE tokens (`0` overlap with frozen `val`/`test`) × `3` epochs ≈ **`149M` tokens seen**.
- **Result (`runs/pretrain_bpe_200m/best.pt`, MLflow `6c259a2ac9354c0ba47600c9938d6bf1`):**
  - `val_loss`: **`1.4307`** (`−0.1902` vs 50 MB), `ppl`: **`4.18`**, **`val_bpb`: `0.5123`** (`−11.8%`)
  - Train→val gap shrank **~7×**: **`+0.32 → +0.046` nats** (still improving at final step `4542`).
  - `rep3`: **`0.0425`** (`−29.4%`), `distinct`: **`0.5847`**, `proper_ending`: **`0.6667`** (12/18 EOS).
  - Actual runtime: **`47.1 min`** (`52,629 tok/s` mean), **`1,585 MiB`** peak VRAM.
  - Caveat: 8-gram `copy_from_train_mean` ticked up `0.8333 → 0.8889` (4× larger cliché pool; Phase 12 will add 15-gram/LCS check).

---

## Phase 7 — Optional MoE Experiment (4-Expert Top-1, Matched Active Params)

### What Broke in MoE v1 & v2 — and Exact Fixes
1. **Throughput halved (`~54k → 27.2k tok/s`) in v1:**
   - **Root cause:** Python `for e in range(E): ... if sel.any():` forced **32 blocking GPU→CPU syncs per micro-step** + ragged small kernels.
   - **Fix:** Rewrote `src/tinyllm/model/moe.py` with stacked `nn.Parameter` weights (`w1`, `w2`, `w3`) and zero-sync fixed-capacity `torch.bmm` dispatch using `F.one_hot` + `cumsum` + `index_add_` with a zero sentinel row for dropped tokens. Removed unused `ExpertMLP`. Verified exact parity (`atol=1e-5`) vs reference loop in `tests/test_moe.py`.
   - **Measured speedup:** steady-state jumped **`27.7k–33.8k → 43.5k–44.0k tok/s`** (**+50–58%**).
2. **Early expert collapse (`1.4%–1.5%` load in 3 layers) in v1 & v2:**
   - **Root cause:** Gentle Switch aux loss (`0.01`) alone did not stop top-1 argmax starvation once an expert fell slightly behind (gradient scales with `load ≈ 0`!).
   - **Fix:** Added DeepSeek-V3-style **auxiliary-loss-free load-balancing bias** (`expert_bias` buffer, `moe_balance_bias_rate: 0.05` — shifts routing selection only, leaving gate probabilities unbiased), plus `moe_router_jitter: 0.05` and `moe_z_loss_coef: 0.001`.
   - **Measured balance (step 50 smoke):** min load rose **`0.0137 → 0.1368`** (0 collapsed layers).
3. **Pure-CE eval bug caught in v2:**
   - **Root cause:** `TinyLLM.forward()` summed `aux_loss` across 8 layers (`≈ 8.0`) and **added `moe_aux_coef * aux_loss` into reported `val_loss` / `val_bpb`**, inflating MoE v2 `val_loss` by `~+0.40` nats (`+0.14` BPB)!
   - **Fix:** Averaged `aux_loss` across MoE layers (depth-independent) and added `include_aux_loss=False` in `_evaluate_val()` and `evaluate_lm_loss()` so reported `val_loss`/`ppl`/`bpb` are **100% pure cross-entropy**.

### Verified 200 MB × 3-Epoch Dense vs MoE (`reports/dense_vs_moe_200m.md`)

| Metric | 200 MB Dense | **200 MB MoE (4×top-1)** | Delta |
|---|---:|---:|---:|
| Total params | `9,999,680` | `26,230,112` | `+16,230,432` |
| Active params | `9,999,680` | **`10,009,952`** | `+10,272` (+0.10%) |
| **Pure-CE `val_loss`** | `1.4307` | **`1.3760`** | **`−0.0547`** |
| **Val `perplexity`** | `4.18` | **`3.96`** | **`−0.22`** |
| **Val `bits_per_byte`** | `0.5123` | **`0.4927`** | **`−0.0196`** |
| `rep3_mean` | `0.0425` | **`0.0398`** | `−0.0027` |
| `distinct_mean` | **`0.5847`** | `0.5779` | `−0.0068` |
| `proper_ending_mean` | **`0.6667`** | `0.6111` | `−0.0556` |
| Expert load (all 32 experts) | — | **min `0.205`, max `0.318`** | **PASS (0 collapsed)** |
| Runtime / mean tok/s | `47.1 min` / `52,629` | `61.9 min` / `40,103` | `+14.8 min` |
| Eval tok/s | `169,494` | `79,251` | ~2.1× slower |
| Peak VRAM | `1,585 MiB` | `2,225 MiB` | `+640 MiB` |

- **Decision:** Use **`runs/pretrain_moe_200m/best.pt`** (MLflow `ea3f5f70ebd84615b5a562b05a1402aa`) as the base checkpoint for SFT → RM → PPO → GRPO. Tradeoff accepted: ~2× slower RLHF rollouts and `+640 MiB` VRAM for the strongest base model (`0.4927` BPB).

---

## Phase 8 — Supervised Fine-Tuning (`roneneldan/TinyStoriesInstruct`)

### Design Decisions
- **Dataset:** `TinyStories-Instruct-train.txt` (40 MB prefix → `12,000` train) and full `TinyStories-Instruct-valid.txt` (`1,000` val, `1,000` test), strictly split by normalized prompt digest and excluding pretrain frozen `val`/`test` stories.
- **Exact single-sequence masking:** `[<|user|>] + prompt_ids + [<|assistant|>] + story_ids + [<|endoftext|>]` with prompt, `<|assistant|>`, and pad labels set to `-100` (zero BPE boundary drift).
- **Curriculum ablation:** `configs/sft.yaml` (`curriculum: true` — easiest/shortest on epoch 0, shuffled epochs 1–2) vs `configs/sft_nocurriculum.yaml` (`curriculum: false` — shuffled from step 1), `lr: 1e-4`, `micro_batch: 16`, `grad_accum: 2`, `3` epochs (`1,092` steps).

### Initial SFT Results (`reports/sft.md`, BEFORE parser fix below)

| Metric | `base` (MoE 200M) | **`sft_curriculum`** | `sft_nocurriculum` |
|---|---:|---:|---:|
| `response_loss` | `1.5475` | `1.4201` | **`1.4186`** |
| **`word_inclusion_mean`** | `0.0408` | **`0.4722`** *(11.6× base!)* | `0.4401` |
| `word_inclusion_std` | `0.0261` | **`0.0330`** *(2× tighter)* | `0.0679` |
| `token_f1_mean` | `0.1576` | **`0.3783`** | `0.3703` |
| `rep3_mean` | `0.0597` | **`0.0484`** | `0.0499` |
| `proper_ending_mean` | `0.7708` | `0.3333` *(cap effect)* | `0.3854` |
| Runtime / peak VRAM | — | `8.6 min` (`515s`) / `2,197 MiB` | `8.7 min` (`523s`) / `2,197 MiB` |

*(Why `proper_ending_mean` dropped: `base` starts mid-story near endings and finishes in ~35 tokens, whereas SFT writes full `"Once upon a time..."` stories that often exceed `max_new_tokens=160`.)*

### Bug Caught by Inspecting Samples & Fixed Immediately
- **Bug:** `TinyStoriesInstruct` contains a `Random sentence:` metadata field that `_FIELD_RE` in `src/tinyllm/data/tinystories_instruct.py` did not recognize — gluing `Random sentence: "..."` onto the 3rd required word in **`1,126` train / `89` val / `91` test** rows (~9.4% of data!).
- **Fix:** Added `Random sentence:` to `_FIELD_RE` plus inline regex split safety, added regression tests in `tests/test_sft_masking.py` (**`3 passed in 8.60s`**), and rebuilt `data/sft/{train,val,test}.jsonl` from local cache → verified **`leaked_after_fix: {'train': 0, 'val': 0, 'test': 0}`**.
- **Clean post-fix SFT run (`runs/sft_curriculum/best.pt`, `max_new_tokens=256`, 32 val prompts × 3 seeds):**
  - `response_loss`: `1.5354` (base) → **`1.4165`**
  - `word_inclusion_mean`: `0.0347` (base) → **`0.4306`** (**12.4× jump!** `std = 0.0241`)
  - `token_f1_mean`: `0.1682` (base) → **`0.3824`** (**2.27×**)
  - `rep3_mean`: `0.0498` (base) → `0.0552` | `distinct_mean`: `0.5337` → `0.4963`
  - `proper_ending_mean`: `0.9479` (base) → **`0.9792` (94/96 stories ended cleanly at `<|endoftext|>`)**
  - **Zero metadata leakage** in all sampled prompts. Plenty of headroom left (`43.1% → higher`) for RM + PPO + GRPO!

---

## Upcoming Phases (Placeholders)

### Phase 9 — Reward Model
- **Locked decisions:** Initialized from `runs/sft_curriculum/best.pt`; **causal last-non-pad-token pooling**; **strip `<|endoftext|>` before RM scoring** so the judge cannot shortcut on EOS.
- **Data (`data/prefs/manifest.json`):** `24,000` train / `2,000` val / `2,000` test rule-based pairs split strictly by prompt (`0` leakage), balanced across `shuffled`, `truncated`, `repetitive`, and length-matched `cross_prompt` negatives.
- **Verified results (`reports/reward.md`, 2,000 held-out val pairs, `1,936 MiB` peak VRAM, ~`27.5 min` each for 2 epochs):**

| Metric | `reward_bt` (BT) | **`reward_margin` (Margin=1.0)** |
|---|---:|---:|
| **`pair_accuracy`** | `0.9595` | **`0.9945`** *(step 1300)* |
| **`acc_cross_prompt`** *(checks prompt words)* | `0.8266` | **`0.9807`** *(+15.4 pp)* |
| `acc_repetitive` / `acc_shuffled` / `acc_truncated` | `1.000` / `1.000` / `1.000` | `1.000` / `0.998` / `0.998` |
| **`length_corr`** *(target ≈ 0)* | `+0.1061` | **`-0.0264`** |
| `score_margin` | `8.5370` | **`5.4937`** *(better calibrated)* |
| `eos_invariance_max_diff` | **`0.000000`** | **`0.000000`** |
| `sample_chosen_minus_rep_score` | `+8.8956` | `+4.9583` |
| Runtime (`1,500` steps) | `27.6 min` (`1,657s`) | `27.4 min` (`1,645s`) |

- **Why `reward_margin` won decisively:** Bradley-Terry never hits zero gradient on easy corrupted pairs (`grad 3–9` at step 1475, pushing margin to `8.54`), whereas margin ranking zeroes loss on solved pairs (`grad ~0.002`) and focuses capacity on the hard `cross_prompt` pairs (`82.7% → 98.1%`).
- **Selected RM for PPO & GRPO:** **`runs/reward_margin/best.pt`** (MLflow `f099bdeeb8d649edad7b7aa0453ad8ef`).
- **Honest caveat:** High accuracy on offline synthetic negatives does not guarantee immunity against on-policy reward hacking — Phases 10 & 11 track independent rule-based scores, diversity, repetition, and perplexity drift separately.

### Phase 10 — PPO
- **Setup:** Initialized policy & frozen ref from `runs/sft_curriculum/best.pt`; RM = `runs/reward_margin/best.pt` (EOS stripped); hidden-state value head (`d_model → 1`); GAE (`γ=1.0, λ=0.95`); `kl_coef=0.05`, `clip=0.2`, `ppo_epochs=2`, `minibatch_size=4`, `60` updates × `16` prompts (`960` rollouts, `94,539` generated tokens); GPU phase swapping kept peak VRAM at **`615 MiB`** (`35.1 min`).
- **Verified eval (`reports/ppo.md`, `last.pt` vs `sft`, 32 held-out val prompts × 3 seeds):**

| Metric | `sft` | `ppo (last.pt)` | Note |
|---|---:|---:|---|
| `rule_score_mean` | `0.6110` | `0.6492` | Driven by `eos=1.0` & `rep3=0.016`, **not** words! |
| **`word_inclusion_mean`** | **`0.4549`** | **`0.3715`** *(↓ −8.3 pp)* | **Degraded** vs SFT! |
| **`rm_score_mean`** | `-0.3821` | **`+3.6354`** *(+4.02!)* | **Reward hacking signal** |
| **`kl_to_sft`** | `0.0000` | **`0.5524`** | Excessive drift |
| `proper_ending_mean` | `0.3333` | **`1.0000`** | Collapsed to 15–22 word stubs |
| `rep3_mean` / `distinct_mean` | `0.0329` / `0.5150` | `0.0161` / `0.7353` | Artifact of tiny stubs |
| **`val_perplexity` (`drift`)** | `4.1227` (`0.0`) | **`5.1486` (`+1.0259`)** | **Fluency degraded** |

- **Reward-hacking warning triggered & confirmed visually:** `logs/ppo_moe200m_rm_margin_20261228_160222.log` clearly showed two phases:
  1. **Updates 1–35 (~44s/upd, healthy):** `word_inclusion` climbed `0.417 → 0.604`, `rule` climbed `0.558 → 0.715`, `kl_ref = 0.121`, `rm = +1.86`.
  2. **Updates 48–60 (16s → 13s/upd, length collapse!):** completions shrank ~3.4× into 1-sentence stubs ending in a period (e.g. Prompt 2: *"Johnny was so happy. He had a blast of his hair..."*, `words=0.00, rm=+2.28`), `kl_ref` exploded to `0.553`, and `words` crashed to `0.271–0.354`.
- **Root causes diagnosed:** (1) `GAE lam=0.95` decays terminal reward by `0.95^T` (giving a 20-token stub ~**790×** stronger credit to token 0 than a 150-token story!) while every extra token pays `-kl_coef * kl`; (2) `kl_coef=0.05` let `kl_ref` drift past `0.55`; (3) short *complete* 1-sentence stubs were out-of-distribution for `reward_margin` (whose short negatives were *truncated without periods*), so even after stripping EOS the judge still rewarded them `+3.75` to `+5.12`.
- **Next:** Compare `runs/ppo/best.pt` (update 47, before severe collapse) AND test **Phase 11 GRPO** (value-head-free, uniform broadcast `reward - group_mean` with **no `0.95^T` short-story bias!**) on the exact same `960`-rollout budget.

### Phase 11 — GRPO
- **Setup:** Value-head-free `TinyLLM` policy + frozen `ref` initialized from `runs/sft_curriculum/best.pt`; RM = `runs/reward_margin/best.pt` (EOS stripped); exact same `960`-rollout budget as PPO (`prompts_per_update=4 × group_size=4 × 60 updates`); `normalize_by_std=false` (`advantage = reward - group_mean` broadcast uniformly across ALL completion tokens — no `0.95^T` GAE short-story bias); **`kl_coef=0.10`** (vs PPO's `0.05`, intentional stabilization after PPO's `kl_ref=0.552` drift); `clip=0.2`, `grpo_epochs=2`, `minibatch_size=4`.
- **Run (`runs/grpo/{best,last}.pt`, MLflow `6b38e74c6b8546c0a090d1a4a7331dd3`, log `logs/grpo_moe200m_rm_margin_20261228_165749.log`):** **`40.95 min`** (`2,457s`), `113,615` generated tokens (vs PPO's `94,539`), **`697 MiB` peak VRAM**, `best_rule=0.7754` (update 49), final update-60 `kl_ref=0.1230`, `clip=0.02`, `len=93`.

#### Two Silent MoE Eval/Train Mode Bugs Caught & Fixed
1. **Training-side MoE routing mismatch (`src/tinyllm/posttrain/{rollout,grpo,ppo}.py`):**
   - **Symptom:** First 2-update GRPO smoke run spiked to **`kl_ref = 437.0164`** on update 1 (`10.3522` on update 2, `clip = 0.23`), even though `policy == ref` at step 0!
   - **Root cause (isolated with diagnostic):** `dropout=0.0`, so 100% of the spike came from switching `.eval()` (`ref_lp`, `old_lp`) → `.train()` (`new_lp`) with MoE `router_jitter=0.05`, in-place `expert_bias` updates (`balance_bias_rate=0.05`), and **`capacity_factor=1.25` — which dropped `26.1%` (up to `46.6%`) of tokens to zero** on RL minibatches (`mean_kl=58.94` before any optimizer step!). This same mismatch also caused PPO's `clip=0.24` on update 1 (PPO escaped the `437` gradient spike only because its KL term lived in `.eval()` `token_rewards`).
   - **Fix:** Added shared `configure_moe_for_rl()` in `src/tinyllm/posttrain/rollout.py` (sets `router_jitter=0.0`, `balance_bias_rate=0.0`, `capacity_factor=None`) and wired it into both `grpo.py` and `ppo.py`. Also added `avg_response_tokens` logging in `grpo.py` and a regression test in `tests/test_grpo.py` (`7/7` PPO+GRPO tests passed).
   - **Proof (exact same 2-update smoke run):** update-1 `kl_ref` dropped **`437.0164 → 0.0137`** (**31,899×** lower), update-2 `kl_ref` **`10.3522 → 0.0050`**, `clip` **`0.23 → 0.08`** (`0.03` on upd 2), peak VRAM `694 MiB`.
   - **Transparency note:** The existing `runs/ppo/{best,last}.pt` checkpoints were trained *before* `configure_moe_for_rl()` was added.
2. **Eval-side missing `.eval()` (`scripts/eval_rl.py`):**
   - **Symptom:** `reports/grpo.md` printed **`kl_to_sft = 144.5226`** for `grpo` even though training logged `kl_ref = 0.1230` at update 60.
   - **Root cause:** `_load_lm()` returned `model` in `.train()` mode; `generate_rollouts()` restored `.train()` in `finally:`, so `compute_model_logprobs(model, seq)` ran with MoE jitter/dropping while `sft_ref_cpu` ran in `.eval()`. `_eval_response_loss()` and `generate_rollouts()` *do* call `.eval()`, so all other metrics in `reports/ppo.md` and `reports/grpo.md` are valid.
   - **Fix:** Added `.eval()` inside `_load_lm()` in `scripts/eval_rl.py` and re-measured true 3-seed `kl_to_sft` & `avg_len` directly in `.eval()`.

#### Verified Eval (`reports/grpo.md`, 32 held-out val prompts × 3 seeds, MLflow `b1a4c3065b644e8a8dce5f6ab4a67bc6`)

| Metric | `sft` | `ppo (best.pt, upd 47)` | **`grpo (last.pt, upd 60)`** |
|---|---:|---:|---:|
| **`rule_score_mean`** | `0.6110` | `0.6459` | **`0.7501`** *(+0.139 vs SFT, +0.104 vs PPO)* |
| **`word_inclusion_mean`** | `0.4549` | `0.3368` *(↓ −11.8 pp)* | **`0.5417`** *(+8.7 pp vs SFT, +20.5 pp vs PPO)* |
| `rm_score_mean` | `-0.3821` | `+2.3957` | `+2.2193` |
| `kl_to_sft` *(fixed `.eval()`)* | `0.0000` | `0.3056` *(med `0.0409`)* | **`0.1130`** *(med `0.0069`)* |
| `avg_response_tokens` *(3-seed)* | — | `53.6` tok | **`104.8` tok** *(full stories!)* |
| `rep3_mean` | `0.0329` | `0.0315` | **`0.0285`** |
| `distinct_mean` | `0.5150` | `0.6246` | `0.5834` |
| `proper_ending_mean` | `0.3333` | `1.0000` | **`0.9583`** |
| **`val_perplexity` (`drift`)** | `4.1227` (`0.0`) | `4.8195` (`+0.6968`) | **`4.4637` (`+0.3411`)** |
| **Reward-hacking check** | — | **WARNING triggered** | **CLEAN (no warning)** |

*(Caveat: `reports/grpo.md` still shows the stale pre-fix `kl_to_sft` values `0.3344` / `144.5226` from before the `_load_lm().eval()` fix; Phase 12 `final_report.py` will report clean `.eval()` KL on the frozen `test` split. Note also that GRPO's `kl_coef=0.10` vs PPO's `0.05` and the post-PPO `configure_moe_for_rl()` fix are both disclosed confounders — the comparison reflects both the algorithm change and those two stabilization fixes.)*
- **Winner for Phase 12:** **`runs/grpo/last.pt`** (and note `runs/grpo/best.pt` at update 49 had `best_rule=0.7754` on train batch; Phase 12 should evaluate `grpo/last.pt` or compare `best.pt` cleanly on val first — we will lock checkpoint selection before touching `test`).

### Phase 12 — Final Test Report & Cleanup
- **Validation checkpoint lock before touching `test`:** Compared `runs/grpo/best.pt` (upd 49) vs `runs/grpo/last.pt` (upd 60) on frozen `val` (`reports/grpo_best_vs_last.md`, clean `.eval()` KL): `grpo_last` edged out `grpo_best` on `rule_score` (`0.7511` vs `0.7476`), `word_inclusion` (`0.5382±0.0060` vs `0.5347±0.0262`, **4.4× tighter seed std**), `rm_score` (`+2.17` vs `+1.91`), `distinct` (`0.5815` vs `0.5616`), and `proper_ending` (`0.9688` vs `0.9479`), with `kl_to_sft=0.1098` and zero reward-hacking warning. Locked **`runs/grpo/last.pt`**.
- **Bug fixed before final run:** `scripts/final_report.py` initially indexed `manifest["splits"]` instead of `manifest["interim_splits"]["test"]["bytes"] / manifest["processed_bpe"]["splits"]["test"]["tokens"]` (`bpt = 4.029898`), fixed to match `scripts/evaluate.py`.
- **Single frozen `test`-split run (`reports/final_report.md`, MLflow `9413d1b17f20455dabff2cab814b8aab`, `18.8 min`, log `logs/final_report_test_20261228_184058.log`):**
  - **Pretraining (`test.bin`, pure CE):** `pretrain_byte` `BPB=1.2403` (`rep3=0.168`, `ending=0.000`) → `pretrain_bpe_50m` `BPB=0.5839` (`rep3=0.060`, `ending=0.500`) → `pretrain_bpe_200m` `BPB=0.5161` (`rep3=0.043`, `ending=0.667`) → **`pretrain_moe_200m` `BPB=0.4954`** (`PPL=3.99`, `rep3=0.040`, `ending=0.611`, `copy-15=0.111`, `max LCS=16w`).
  - **Reward Model (`data/prefs/test.jsonl`, EOS stripped):** `reward_bt` `pair_acc=0.9630` (`cross_prompt=0.8478`, `len_corr=+0.1079`) vs **`reward_margin` `pair_acc=0.9955`** (`cross_prompt=0.9831`, `len_corr=-0.0132`, `eos_diff=0.000000`).
  - **Alignment (`data/sft/test.jsonl`, 32 prompts × 3 seeds):** `base_moe_200m` `words=0.0556` (`rule=0.4419`) → `sft_curriculum` `words=0.5208` (`rule=0.6550`, `ppl=4.14`, `ending=0.406`, `copy-15=0.635`, `max LCS=24w`) → `ppo_best` `words=0.4097` (`rule=0.6734`, `kl=0.2833`, `len=50.5`, `ppl=4.85`, **WARNING triggered**) → **`grpo_last` `words=0.6042±0.036`** (`rule=0.7815±0.020`, `rm=+2.84`, **`kl=0.1099`**, `med=0.0065`, `len=99.1`, `rep3=0.025`, `ending=0.948`, `ppl=4.48 (+0.34)`, `copy-15=0.490`, `max LCS=22w`, **CLEAN**).
  - **Copy-check verdict:** Longest matches are formulaic TinyStories openings (`"once upon a time there was a little girl named lily..."`), not verbatim story memorization.
- **Disclosed confounders:** PPO vs GRPO gap combines the algorithm change (no `0.95^T` GAE short-story bias) with GRPO's `kl_coef=0.10` (vs `0.05`) and `configure_moe_for_rl()` fix.
- **Cleanup status:** Full audit completed (see assistant message & `docs/CLEANUP_CANDIDATES.md`). Awaiting user git commit + explicit approval before deleting any files or fixing the 2 syntax errors / 4 unused imports (`scripts/prepare_data.py`, `scripts/train_tokenizer.py`, `ppo.py`, `reward.py`, `test_checkpoint_resume.py`). Do NOT delete `mlruns/` (`4.62 GB`) or `mlflow.db`.
