# Reward Model Evaluation Report (Held-Out Val Pairs)

- Pairs evaluated: `2000` (split strictly by prompt)
- Pooling: **causal last-non-pad token**; `<|endoftext|>` **stripped** before scoring.

| Metric | reward_bt | reward_margin |
|---|---|---|
| `acc_cross_prompt` | 0.8266 | 0.9807 |
| `acc_repetitive` | 1.0000 | 1.0000 |
| `acc_shuffled` | 1.0000 | 0.9980 |
| `acc_truncated` | 1.0000 | 0.9981 |
| `length_corr` | 0.1061 | -0.0264 |
| `pair_accuracy` | 0.9595 | 0.9945 |
| `score_margin` | 8.5370 | 5.4937 |
| `eos_invariance_max_diff` | 0.000000 | 0.000000 |
| `sample_chosen_minus_rep_score` | +8.8956 | +4.9583 |
