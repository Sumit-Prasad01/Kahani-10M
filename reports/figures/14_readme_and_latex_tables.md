# Auto-Generated README & LaTeX Tables

Generated directly from `reports/figures/summary_metrics.csv`.

## Pretrain — Markdown

| Model | Test Loss | PPL | BPB | Tok/s | distinct | ending | copy-8 | copy-15 | max LCS (w) |
|---|---|---|---|---|---|---|---|---|---|
| `pretrain_byte` | 0.8597 | 2.36 | 1.2403 | 186,421 | 0.211 | 0.000 | 0.111 | 0.000 | 12 |
| `pretrain_bpe_50m` | 1.6310 | 5.11 | 0.5839 | 156,662 | 0.571 | 0.500 | 0.833 | 0.056 | 18 |
| `pretrain_bpe_200m` | 1.4415 | 4.23 | 0.5161 | 171,547 | 0.585 | 0.667 | 0.889 | 0.167 | 19 |
| `pretrain_moe_200m` | 1.3838 | 3.99 | 0.4954 | 79,078 | 0.578 | 0.611 | 0.889 | 0.111 | 16 |

## Pretrain — LaTeX (`booktabs`)

```latex
\begin{table}[h]
\centering
\caption{NanoAlign-MoE frozen test-split results: Pretrain}
\begin{tabular}{lrrrrrrrrr}
\toprule
Model & Test Loss & PPL & BPB & Tok/s & distinct & ending & copy-8 & copy-15 & max LCS (w) \\
\midrule
pretrain\_byte & 0.8597 & 2.36 & 1.2403 & 186,421 & 0.211 & 0.000 & 0.111 & 0.000 & 12 \\
pretrain\_bpe\_50m & 1.6310 & 5.11 & 0.5839 & 156,662 & 0.571 & 0.500 & 0.833 & 0.056 & 18 \\
pretrain\_bpe\_200m & 1.4415 & 4.23 & 0.5161 & 171,547 & 0.585 & 0.667 & 0.889 & 0.167 & 19 \\
pretrain\_moe\_200m & 1.3838 & 3.99 & 0.4954 & 79,078 & 0.578 & 0.611 & 0.889 & 0.111 & 16 \\
\bottomrule
\end{tabular}
\end{table}
```

## Reward Model — Markdown

| Model | Pair Acc | Cross-Prompt | Repetitive | Shuffled | Truncated | Margin | Length Corr | EOS Diff |
|---|---|---|---|---|---|---|---|---|
| `reward_bt` | 0.9630 | 0.8478 | 1.0000 | 0.9980 | 0.9981 | 8.5873 | +0.1079 | 0.000000 |
| `reward_margin` | 0.9955 | 0.9831 | 1.0000 | 0.9980 | 1.0000 | 5.3629 | -0.0132 | 0.000000 |

## Reward Model — LaTeX (`booktabs`)

```latex
\begin{table}[h]
\centering
\caption{NanoAlign-MoE frozen test-split results: Reward Model}
\begin{tabular}{lrrrrrrrr}
\toprule
Model & Pair Acc & Cross-Prompt & Repetitive & Shuffled & Truncated & Margin & Length Corr & EOS Diff \\
\midrule
reward\_bt & 0.9630 & 0.8478 & 1.0000 & 0.9980 & 0.9981 & 8.5873 & +0.1079 & 0.000000 \\
reward\_margin & 0.9955 & 0.9831 & 1.0000 & 0.9980 & 1.0000 & 5.3629 & -0.0132 & 0.000000 \\
\bottomrule
\end{tabular}
\end{table}
```

## Alignment — Markdown

| Model | Rule (mean±std) | Words (mean±std) | RM Score | KL→SFT (med) | Avg Len | rep3 | distinct | ending | PPL (drift) | copy-15 | max LCS (w) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `base_moe_200m` | 0.4419±0.007 | 0.0556**±0.006 | +0.07 | 0.4475 (0.0350) | 105.4 | 0.046 | 0.619 | 0.667 | 4.71 (+0.57) | 0.010 | 15 |
| `sft_curriculum` | 0.6550±0.040 | 0.5208**±0.045 | +0.54 | 0.0000 (0.0000) | 153.8 | 0.033 | 0.512 | 0.406 | 4.14 (+0.00) | 0.635 | 24 |
| `ppo_best` | 0.6734±0.028 | 0.4097**±0.039 | +2.75 | 0.2833 (0.0291) | 50.5 | 0.045 | 0.620 | 0.990 | 4.85 (+0.71) | 0.052 | 18 |
| `grpo_last` | 0.7815±0.020 | 0.6042**±0.036 | +2.84 | 0.1099 (0.0065) | 99.1 | 0.025 | 0.584 | 0.948 | 4.48 (+0.34) | 0.490 | 22 |

## Alignment — LaTeX (`booktabs`)

```latex
\begin{table}[h]
\centering
\caption{NanoAlign-MoE frozen test-split results: Alignment}
\begin{tabular}{lrrrrrrrrrrr}
\toprule
Model & Rule (mean$\pm$std) & Words (mean$\pm$std) & RM Score & KL$\rightarrow$SFT (med) & Avg Len & rep3 & distinct & ending & PPL (drift) & copy-15 & max LCS (w) \\
\midrule
base\_moe\_200m & 0.4419$\pm$0.007 & 0.0556**$\pm$0.006 & +0.07 & 0.4475 (0.0350) & 105.4 & 0.046 & 0.619 & 0.667 & 4.71 (+0.57) & 0.010 & 15 \\
sft\_curriculum & 0.6550$\pm$0.040 & 0.5208**$\pm$0.045 & +0.54 & 0.0000 (0.0000) & 153.8 & 0.033 & 0.512 & 0.406 & 4.14 (+0.00) & 0.635 & 24 \\
ppo\_best & 0.6734$\pm$0.028 & 0.4097**$\pm$0.039 & +2.75 & 0.2833 (0.0291) & 50.5 & 0.045 & 0.620 & 0.990 & 4.85 (+0.71) & 0.052 & 18 \\
grpo\_last & 0.7815$\pm$0.020 & 0.6042**$\pm$0.036 & +2.84 & 0.1099 (0.0065) & 99.1 & 0.025 & 0.584 & 0.948 & 4.48 (+0.34) & 0.490 & 22 \\
\bottomrule
\end{tabular}
\end{table}
```
