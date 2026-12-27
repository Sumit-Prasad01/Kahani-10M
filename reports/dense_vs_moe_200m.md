# Dense vs MoE Comparison (val)

| Metric | Dense | MoE | Delta (MoE - Dense) |
|---|---:|---:|---:|
| Total parameters | 9,999,680 | 26,230,112 | +16,230,432 |
| Active parameters | 9,999,680 | 10,009,952 | +10,272 |
| Best step | 4542 | 4542 | — |
| Val loss (nats) | 1.4307 | 1.3760 | -0.0547 |
| Val perplexity | 4.18 | 3.96 | -0.22 |
| Val bits-per-byte | 0.5123 | 0.4927 | -0.0196 |
| Eval tokens/sec | 169,494 | 79,251 | — |
| MLflow parent run | `6c259a2ac9354c0ba47600c9938d6bf1` | `ea3f5f70ebd84615b5a562b05a1402aa` | — |

## MoE Expert Load Balance (last training step)

| Layer | E0 | E1 | E2 | E3 | Min | Max |
|---|---|---|---|---|---|---|
| L0 | 0.242 | 0.213 | 0.289 | 0.255 | 0.213 | 0.289 |
| L1 | 0.246 | 0.287 | 0.239 | 0.228 | 0.228 | 0.287 |
| L2 | 0.226 | 0.218 | 0.238 | 0.318 | 0.218 | 0.318 |
| L3 | 0.239 | 0.259 | 0.250 | 0.252 | 0.239 | 0.259 |
| L4 | 0.222 | 0.258 | 0.256 | 0.265 | 0.222 | 0.265 |
| L5 | 0.267 | 0.229 | 0.299 | 0.205 | 0.205 | 0.299 |
| L6 | 0.282 | 0.248 | 0.239 | 0.230 | 0.230 | 0.282 |
| L7 | 0.246 | 0.242 | 0.263 | 0.248 | 0.242 | 0.263 |

**Collapse check** (min load < 0.05): PASS — no collapse detected
