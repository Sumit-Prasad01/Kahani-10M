# Kahani-10M — Evaluation Report

## Abstract

We evaluate **Kahani-10M**, a `10.0M`-active / `26.2M`-total parameter decoder-only Mixture-of-Experts (4 experts, top-1) language model trained and aligned **from scratch** on a single laptop **RTX 3050 (4 GB VRAM)** in **4.7 hours** of total training compute (`282 min` across all stages and ablations). All model selection occurred strictly on validation splits; the frozen **`test`** split was evaluated **once** at Phase 12 (`scripts/final_report.py`, MLflow `9413d1b17f20455dabff2cab814b8aab`).

**Key findings on the frozen `test` split:**
1. **Cross-tokenizer metric reversal:** Raw per-token loss favors byte (`0.8597`) over BPE (`1.6310`), while **bits-per-byte (`BPB`)** reverses the conclusion cleanly: BPE 50 MB **`0.5839`** (`2.12×` better), BPE 200 MB **`0.5161`**, MoE 200 MB **`0.4954`**.
2. **Matched active-parameter MoE win:** With only `+0.10%` more active params (`10.01M` vs `10.00M`), 4-expert top-1 MoE with DeepSeek-V3 auxiliary-loss-free balancing reduces pure-CE `test_loss` by **`−0.0577` nats** (`BPB 0.5161 → 0.4954`, `PPL 4.23 → 3.99`) with **zero collapsed experts (`20.5%–31.8%` across 32 experts)**.
3. **Margin ranking RM eliminates shortcut learning:** With causal last-non-pad pooling and `<|endoftext|>` stripped, Margin=1.0 beats Bradley-Terry overall (**`99.55%` vs `96.30%`**) and jumps **`+13.5 pp`** on length-matched `cross_prompt` pairs (**`98.31%` vs `84.78%`**) with near-zero length correlation (`r = -0.0132`).
4. **GRPO avoids PPO length collapse:** On 32 unseen `TinyStoriesInstruct` test prompts × 3 seeds, **`Kahani-10M-grpo`** reaches **`60.4% ± 3.6%` required-word inclusion** (`10.9×` base MoE `5.6%`, `+8.3 pp` over SFT `52.1%`, `+19.5 pp` over PPO `41.0%`), **`0.7815` rule score**, **`94.8%` proper endings**, **`rep3 = 0.025`**, and **`KL→SFT = 0.1099` (median `0.0065`)** with **no reward-hacking warning**, while `PPO` degrades word inclusion and triggers reward-hacking flags (`+0.71` PPL drift).

---

## 1. Experimental Protocol & Integrity Controls

- **Frozen tokenizer:** `tinyllm-bpe-v1` (`vocab_size=4096`, `sha256=37a22daf8ae8fb2e79bef7c88782a062ee4defff0dd5e0a9b64f58a1ecc7de5b`), trained strictly on the 50 MB train split (`test` ratio: `4.0299` bytes/token).
- **Zero train/val/test leakage:** Whole-story digest deduplication and disjoint splitting across pretrain (`0` overlap), SFT (`66` train + `46` valid overlaps with pretrain val/test dropped), and preference pairs (split strictly by prompt digest).
- **Pure cross-entropy reporting:** All LM loss, perplexity, and BPB figures disable MoE auxiliary loss (`include_aux_loss=False`) and execute in `.eval()` mode.
- **Independent metrics:** Rule-based story score (`word_inclusion`, repetition, ending) is always computed separately from the learned reward model (`rm_score`).
- **Frozen sampling:** `seeds = [101, 202, 303]`, `temperature = 0.8`, `top_k = 40`, `top_p = 0.95` (`max_new_tokens = 128` pretrain, `160` alignment).
- **Single-use `test` discipline:** All checkpoint decisions (`pretrain_moe_200m`, `sft_curriculum`, `reward_margin`, `grpo/last.pt`) were locked on `val` **before** running `scripts/final_report.py` on `test`.

---

## 2. Pretraining Results

### 2.1 Cross-Tokenizer Comparison: Why Raw Loss Misleads
Raw per-token loss cannot compare tokenizers with different bytes-per-token (`1.00` for byte vs `4.03` for BPE). Converting via \(\mathrm{BPB} = \mathcal{L}_{\text{nats}} / (\ln 2 \cdot \text{bytes/token})\) reverses the ranking completely:

![Byte vs BPE Metric Reversal](reports/figures/02_byte_vs_bpe_reversal.png)

### 2.2 Scaling (50 MB × 8 ep → 200 MB × 3 ep) & Dense vs MoE

Moving from 50 MB × 8 epochs to 200 MB × 3 epochs (`~149M` tokens seen, closer to Chinchilla \(20N \approx 200\text{M}\)) cut the train→val overfitting gap **~7×** (`+0.32 → +0.046` nats). Switching to 4-expert top-1 MoE improved BPB further across the entire training curve.

![Pretraining Curves](reports/figures/01_pretrain_curves.png)

### 2.3 Frozen `test.bin` Pretraining Table (Pure CE)

| Model | Total (Active) Params | Test Loss | PPL | **BPB** | Eval Tok/s | `rep3` (mean±std) | `distinct` | Proper End | `copy-8` | `copy-15` | `max LCS` | MLflow Run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `pretrain_byte` *(500 steps)* | `8,770,880` (`8,770,880`) | 0.8597 | 2.36 | **1.2403** | 186,421 | 0.168±0.014 | 0.211 | 0.000 | 0.111 | 0.000 | 12w | `ec898e220c5e4df8b6b273f6d2d150d5` |
| `pretrain_bpe_50m` *(8 ep)* | `9,999,680` (`9,999,680`) | 1.6310 | 5.11 | **0.5839** | 156,662 | 0.060±0.005 | 0.571 | 0.500 | 0.833 | 0.056 | 18w | `36049ada190a4726a404dce00c2a1b4b` |
| `pretrain_bpe_200m` *(3 ep)* | `9,999,680` (`9,999,680`) | 1.4415 | 4.23 | **0.5161** | 171,547 | 0.043±0.023 | 0.585 | **0.667** | 0.889 | 0.167 | 19w | `6c259a2ac9354c0ba47600c9938d6bf1` |
| **`pretrain_moe_200m` *(3 ep)*** | **`26,230,112` (`10,009,952`)** | **1.3838** | **3.99** | **`0.4954`** | 79,078 | **0.040±0.006** | 0.578 | 0.611 | 0.889 | **0.111** | **16w** | `ea3f5f70ebd84615b5a562b05a1402aa` |

### 2.4 MoE Load-Balancing Verification

![MoE Expert Load Heatmap](reports/figures/03_moe_expert_load_heatmap.png)

Replacing Switch-only gating with DeepSeek-V3 auxiliary-loss-free bias (`rate=0.05`) + jitter (`0.05`) + z-loss (`0.001`) + zero-sync `torch.bmm` dispatch raised steady-state speed (`27.2k → 43.5k tok/s` smoke, `40.1k` full mean) and eliminated expert starvation (**all 32 experts within `20.5%–31.8%` at step 4,542**).

![MoE Collapse Before and After](reports/figures/09_moe_collapse_before_after.png)

---

## 3. Supervised Fine-Tuning & Reward Model Evaluation

### 3.1 SFT (`TinyStoriesInstruct`) & Data-Leak Discovery
Sample inspection caught a silent parser bug where `Random sentence:` metadata leaked into the 3rd required word of **`1,126` train / `89` val / `91` test** rows (`~9.4%`). Fixing `_FIELD_RE` and rebuilding the splits reduced leakage to **`0 / 0 / 0`**.
- **Pre-fix curriculum ablation (`val`, `max_new_tokens=160`):** `sft_curriculum` beat `sft_nocurriculum` (`word_inclusion = 0.4722 ± 0.0330` vs `0.4401 ± 0.0679` — **2× tighter variance**).
- **Clean post-fix SFT (`val`, `max_new_tokens=256`):** `response_loss` `1.5354 → 1.4165`, `word_inclusion` **`0.0347 → 0.4306` (`12.4×` base)**, `token_f1` `0.1682 → 0.3824`, `proper_ending` **`0.9792`**.

### 3.2 Reward Model Ablation (Frozen `data/prefs/test.jsonl`, 2,000 Pairs, EOS Stripped)

| Model | Pair Acc | **Cross-Prompt** | Repetitive | Shuffled | Truncated | Score Margin | `length_corr` | EOS Diff | MLflow Run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `reward_bt` (Bradley-Terry) | `0.9630` | `0.8478` | `1.0000` | `0.9980` | `0.9981` | `8.5873` | `+0.1079` | **`0.000000`** | `817142a5fa47470d8ccd1cde40cc1225` |
| **`reward_margin` (`margin=1.0`)** | **`0.9955`** | **`0.9831`** | `1.0000` | `0.9980` | `1.0000` | **`5.3629`** | **`-0.0132`** | **`0.000000`** | `f099bdeeb8d649edad7b7aa0453ad8ef` |

![SFT and RM Curves](reports/figures/04_sft_and_rm_curves.png)

Score histograms on held-out **`val`** pairs explain the gap immediately: Bradley-Terry keeps pushing easy corrupted negatives (`repetitive`, `shuffled`, `truncated`) down to **`−8` to `−10`**, leaving `cross_prompt` overlapping (`82.7%` val). Margin=1.0 zeroes loss on solved pairs and redirects capacity to **`cross_prompt` (`98.1%` val / `98.3%` test)**.

![RM Score Distributions](reports/figures/11_rm_score_distributions.png)

---

## 4. RL Alignment: PPO vs GRPO

### 4.1 Training Dynamics (60 Updates, Exact 960-Rollout Budget)

![PPO vs GRPO Dynamics](reports/figures/05_ppo_vs_grpo_dynamics.png)

PPO exhibited two clear regimes:
- **Updates 1–35 (~44s/upd, healthy):** `word_inclusion` climbed `0.417 → 0.604`, `rule` `0.558 → 0.715`, `kl_ref = 0.121`.
- **Updates 48–60 (16s → 13s/upd, length collapse):** Completions shrank ~3.4× into 15–22 word 1-sentence stubs ending in a period (OOD for `reward_margin`, whose short negatives were *truncated without periods*), `kl_ref` climbed to **`0.553`**, and `word_inclusion` crashed to `0.271–0.354`.

By contrast, **GRPO** (uniform group-centered advantage with no `0.95^T` GAE decay, explicit `k3_kl`, `kl_coef=0.10`, and deterministic dropless MoE routing) kept healthy lengths (`90–128` tokens, `113,615` total gen tok vs PPO's `94,539`), bounded `kl_ref ≤ 0.123`, and improved steadily without collapsing.

### 4.2 Validation Checkpoint Lock (`grpo_best` vs `grpo_last` Before Touching `test`)

| Metric (`val`, 32 × 3 seeds, clean `.eval()`) | `sft` | `grpo_best` (upd 49) | **`grpo_last` (upd 60, locked)** |
|---|---:|---:|---:|
| `rule_score_mean` | `0.6110` | `0.7476` (±0.0147) | **`0.7511`** (±0.0087) |
| `word_inclusion_mean` | `0.4549` | `0.5347` (±0.0262) | **`0.5382`** (±0.0060, **4.4× tighter**) |
| `rm_score_mean` | `-0.3821` | `+1.9126` | **`+2.1743`** |
| `kl_to_sft` | `0.0000` | **`0.0648`** | `0.1098` |
| `distinct_mean` / `proper_ending_mean` | `0.5150` / `0.3333` | `0.5616` / `0.9479` | **`0.5815` / `0.9688`** |
| `ppl_drift_vs_sft` | `0.0000` | **`+0.2306`** | `+0.3411` |

---

## 5. Final Frozen `test`-Split Alignment Scorecard

| Stage | Rule (mean±std) | **Words (mean±std)** | RM Score | KL→SFT (med) | Avg Len | `rep3` | `distinct` | Proper End | PPL (drift) | `copy-15` | `max LCS` | Check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `base_moe_200m` | `0.4419±0.007` | **`0.0556±0.006`** | `+0.07` | `0.4475` (`0.0350`) | `105.4` | `0.046` | `0.619` | `0.667` | `4.71` (`+0.57`) | `0.010` | `15w` | — |
| `sft_curriculum` | `0.6550±0.040` | **`0.5208±0.045`** | `+0.54` | `0.0000` (`0.0000`) | `153.8` | `0.033` | `0.512` | `0.406` | `4.14` (`+0.00`) | `0.635` | `24w` | — |
| `ppo_best` *(upd 47)*\* | `0.6734±0.028` | **`0.4097±0.039`** | `+2.75` | `0.2833` (`0.0291`) | `50.5` | `0.045` | `0.620` | `0.990` | `4.85` (`+0.71`) | `0.052` | `18w` | **WARNING** |
| **`grpo_last` *(upd 60)*** | **`0.7815±0.020`** | **`0.6042±0.036`** | **`+2.84`** | **`0.1099` (`0.0065`)** | **`99.1`** | **`0.025`** | `0.584` | **`0.948`** | **`4.48` (`+0.34`)** | `0.490` | `22w` | **CLEAN** |

![Final Test Alignment Dashboard](reports/figures/06_final_test_alignment_dashboard.png)

> **\*Reward-hacking warning (`ppo_best`):** RM rose (`+0.54 → +2.75`) while required-word inclusion *fell* below SFT (`52.1% → 41.0%`), average length halved (`153.8 → 50.5` tokens), and test perplexity drifted **`+0.7059`**.

---

## 6. Copy-from-Train & Memorization Audit

![Copy Check: Clichés vs LCS](reports/figures/07_copy_check_cliches_vs_lcs.png)

- **Pretrain:** Apparent high `copy-8` (`83%–89%`) collapses to **`copy-15 = 5.6%–16.7%`** (`max LCS = 16–19w`), e.g.: `"wanted to know what was inside the box he tried to open it but it was"`.
- **Alignment:** `sft_curriculum` (`copy-15 = 0.635`, `max LCS = 24w`) and `grpo_last` (`copy-15 = 0.490`, `max LCS = 22w`) share formulaic TinyStories openings (`"once upon a time there was a little girl named lily she loved to..."`), not copied story plots.

---

## 7. Hardware Efficiency & Compute Budget

![VRAM and Runtime Budget](reports/figures/10_vram_and_runtime_budget.png)

Every stage stayed far below the `4,096 MiB` RTX 3050 limit (max **`2,225 MiB`** during MoE pretraining; **`615–697 MiB`** during RL thanks to GPU phase swapping). Total measured wall-clock across all 8 full runs: **`282 min` (`4.7 hr`)**.

---

## 8. Qualitative Sample Analysis (Seed 101, Frozen `test`)

![Per-Prompt Word-Hit Matrix](reports/figures/15_sample_word_hit_matrix.png)

- **Prompt 1 (`['put', 'helmet', 'impressive']`):** Base `0/3` → SFT `0/3` → PPO `1/3` (short stub) → **`grpo_last` `3/3`** (`rule=0.98`, `eos=True`).
- **Prompt 2 (`['search', 'wisdom', 'noisy']`):** Base `0/3` → SFT `2/3` (`eos=False`) → PPO `1/3` → **`grpo_last` `2/3`** (`rule=0.83`, `eos=True`).
- **Prompt 3 (`['trust', 'hut', 'incredible']`):** Base `0/3` → SFT `2/3` (`eos=False`) → PPO `2/3` (`rep3=0.09`) → **`grpo_last` `2/3`** (`rule=0.83`, `rep3=0.01`, `eos=True`).
- **Prompt 5 (`['please', 'shell', 'enthusiastic']`):** Base `1/3` → SFT `1/3` → PPO `1/3` → **`grpo_last` `2/3`** (`rule=0.82`, `eos=True`).
- **Prompt 6 (`['blink', 'stick', 'soft']`):** Base `0/3` → SFT `1/3` (`eos=False`) → PPO `2/3` → **`grpo_last` `2/3`** (`rule=0.83`, `rm=+6.22`, `eos=True`).

Full highlighted side-by-side text cards: [`reports/figures/13_sample_quality_card.html`](reports/figures/13_sample_quality_card.html) and [`reports/final_report.md`](reports/final_report.md).

---

## 9. Threats to Validity, Confounders & Limitations

1. **PPO vs GRPO confounder:** The performance gap reflects both the algorithm change (no `0.95^T` GAE short-story bias) **and** two stabilization fixes applied after PPO ran: GRPO's `kl_coef = 0.10` (vs PPO's `0.05`) and `configure_moe_for_rl()` eliminating the `26%` MoE token-drop bug. An exact apples-to-apples rerun of PPO with both fixes remains future work.
2. **Byte vs BPE compute budget:** `pretrain_byte` ran `500` steps (`~0.33` byte epochs) vs `8` epochs for `pretrain_bpe_50m`; BPB comparison reflects both tokenizer and compute budget.
3. **Synthetic RM negatives:** `reward_margin` achieves `99.55%` on offline corrupted/cross-prompt pairs, which does not rule out exploitation by OOD fluent-but-short stubs without KL regularization.
4. **Small-model (~10M active) limits:** Generated stories remain coherent and on-topic, yet exhibit occasional grammar slips (`"a ugly apron"`, `"rides ride"`), repeated nouns, and heavy reliance on TinyStories archetypes (`Lily`, `Tim`).
5. **Eval speed tradeoff:** 4-expert MoE evaluates ~`2.1×` slower than the matched 10M dense model (`79k` vs `172k tok/s`).
6. **Stale pre-fix KL in `reports/grpo.md`:** `reports/grpo.md` predates the `_load_lm().eval()` fix in `scripts/eval_rl.py`; all `KL→SFT` figures in this report come from clean `.eval()` runs (`reports/grpo_best_vs_last.md` and `reports/final_report.md`).

---

## 10. Artifact Provenance & Reproduction

| Stage | MLflow Run ID | Checkpoint / Report |
|---|---|---|
| Byte baseline | `ec898e220c5e4df8b6b273f6d2d150d5` | `runs/pretrain_byte/best.pt` |
| Dense BPE 50 MB | `36049ada190a4726a404dce00c2a1b4b` | `runs/pretrain_bpe/best.pt` |
| Dense BPE 200 MB | `6c259a2ac9354c0ba47600c9938d6bf1` | `runs/pretrain_bpe_200m/best.pt` |
| **MoE 200 MB (`Kahani-10M-MoE`)** | `ea3f5f70ebd84615b5a562b05a1402aa` | `runs/pretrain_moe_200m/best.pt` |
| SFT Curriculum | `21f4929e58004026b9333d98bf66d9ad` | `runs/sft_curriculum/best.pt` |
| RM Bradley-Terry | `817142a5fa47470d8ccd1cde40cc1225` | `runs/reward_bt/best.pt` |
| RM Margin=1.0 (selected) | `f099bdeeb8d649edad7b7aa0453ad8ef` | `runs/reward_margin/best.pt` |
| PPO (`last`/`best`) | `276db5853f3e4f4eb236a18cb4c05428` | `runs/ppo/{best,last}.pt` |
| **GRPO (`Kahani-10M-grpo`)** | `6b38e74c6b8546c0a090d1a4a7331dd3` | `runs/grpo/last.pt` |
| Frozen `test` final eval | `9413d1b17f20455dabff2cab814b8aab` | [`reports/final_report.md`](reports/final_report.md) |

**Regenerate all figures, tables & HF export:**
```powershell
.\.venv\Scripts\python.exe scripts/generate_visuals.py --out-dir reports/figures
.\.venv\Scripts\python.exe scripts/generate_extra_visuals.py --out-dir reports/figures
.\.venv\Scripts\python.exe scripts/export_hf.py --repo-id YOUR_HF_USERNAME/Kahani-10M
```
