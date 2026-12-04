# Experiment C: stronger damping in the correction solve

## Question

In Experiments A and B, the full OBS step (`obs_scale` 1.0) always made results worse. Does stronger regularization of the H_SS solve fix that overshoot? Does it improve the best result?

## Setup

Same as the ratio-0.8 runs of [Experiment B](../B_skiplmhead/SUMMARY.md), with one change: `obs_damping` is 1e-2 instead of 1e-5.

| Item | Value |
|---|---|
| Model | `facebook/opt-125m`, float32, CPU |
| Layers compressed | 72 decoder linear layers (`lm_head` dense) |
| Compression ratio | 0.8 |
| `obs_damping` | **1e-2** (Experiment B: 1e-5) |
| `obs_hdamping` | 1.0, unchanged |
| `obs_scale` | 0.25, 0.5, 1.0 |
| `alpha` | 0.3 |
| Fisher (`Hbar`) | the same file as Experiments A and B |
| Evaluation | first 20 of 140 WikiText-2 test windows |

`obs_damping` adds `damping × mean(diag(H_SS)) × I` to H_SS before solving `delta = H_SS⁻¹ H_SC σ_C`. It affects only the correction size. Selection scoring uses `obs_hdamping`, which is unchanged, so both experiments keep the same singular values.

## Results

Perplexity of the uncompressed model: **29.52**. Change is measured against the same setting in Experiment B (damping 1e-5).

| Method | `obs_scale` | B: damping 1e-5 | C: damping 1e-2 | Change |
|---|---|---|---|---|
| Plain SVD | – | 658.3 | 658.3 | 0.0% |
| Update | 0.25 | 611.2 | 619.8 | +1.4% |
| Update | 0.5 | 601.6 | 613.1 | +1.9% |
| Update | 1.0 | 789.8 | 719.8 | −8.9% |
| Update + selection | 0.25 | 524.8 | 531.6 | +1.3% |
| Update + selection | 0.5 | **513.6** | 520.3 | +1.3% |
| Update + selection | 1.0 | 661.8 | 605.9 | −8.4% |

## Findings

- **Higher damping reduces the overshoot at `obs_scale` 1.0** (8–9% lower perplexity) but doesn't remove it. Update + selection at s=1.0 is still worse than at s=0.5.
- **At the best step sizes, higher damping is slightly worse,** by 1–2%. The best result moves from 513.6 to 520.3.
- **Damping and `obs_scale` partly do the same job.** Both shrink the correction, and a smaller `obs_scale` alone gave the best result. For this setup, tune `obs_scale` first.
- **Plain SVD is unchanged (658.3),** as expected. This is a sanity check that the damping setting doesn't leak into the baseline.

## Caveats

- **Only ratio 0.8 and two damping values were tested.** Damping might matter more at other ratios or with a better Fisher estimate.
- **Differences of 1–2% are within what 20 test windows and one seed can resolve,** so treat them as "no meaningful change".
- **Evaluation used 20 test windows only.**

## Comparison with the SVD-Surgeon paper

This experiment differs from the paper's setup in three ways:
- **Base method:** plain SVD here; the paper uses SVD-LLM (whitening). At ρ = 20% on OPT-125m, plain SVD gives 682.8 against 38.9 for SVD-LLM ([Experiment G](../G_svdllm_quant/SUMMARY.md)).
- **Model:** OPT-125m here; the paper uses OPT-1.3B and larger.
- **Fisher samples:** 128 here; the paper uses 16,384 for OPT-1.3B.

The paper uses `obs_damping` (d_S) of 1e-5 for WikiText-2 and 1e-2 for C4 on OPT-1.3B. Both values tested here appear in the paper, but its setting combines them with λ = 1 and a much larger Fisher.

## Files and reproduction

- Raw results: [../results/C_damp1e-2.jsonl](../results/C_damp1e-2.jsonl)
- Log: [../logs/C.log](../logs/C.log)

```bash
cd small-experiments
../.venv/bin/python run_experiments.py grid --hbar hbar_full_128.pt \
    --methods svd surgeon surgeon_sel --scales 0.25 0.5 1.0 --eval_windows 20 \
    --ratios 0.8 --damping 1e-2 --skip_lm_head --skip_base --results results/C_damp1e-2.jsonl
```

Runtime: about 10 minutes for 7 runs.
