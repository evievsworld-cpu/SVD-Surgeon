# Experiment B: keep `lm_head` dense

## Question

Experiment A compressed `lm_head`, which breaks OPT's weight tying and adds parameters. Do Experiment A's conclusions hold when `lm_head` stays dense and only the 72 decoder linear layers are compressed?

## Setup

Same as [Experiment A](../A_lmhead/SUMMARY.md), with one change: `lm_head` is not compressed (`--skip_lm_head`).

| Item | Value |
|---|---|
| Model | `facebook/opt-125m`, float32, CPU |
| Layers compressed | 72 decoder linear layers (q, k, v, out_proj, fc1, fc2 × 12 blocks) |
| Compression ratios | 0.9, 0.8, 0.6 per layer |
| Linear parameters kept, counting the dense `lm_head` | 93.0%, 86.2%, 72.4% |
| Methods | plain SVD; Surgeon update only; Surgeon update + selection |
| `obs_scale` | 0.25, 0.5, 1.0 |
| `alpha` / `obs_damping` / `obs_hdamping` | 0.3 / 1e-5 / 1.0 |
| Fisher (`Hbar`) | the same file as Experiment A (128 × 512 tokens) |
| Evaluation | first 20 of 140 WikiText-2 test windows (2048 tokens each) |

## Results

Perplexity of the uncompressed model on the same 20 windows: **29.52**. The best value in each row is in bold.

| Ratio | Plain SVD | Update, s=0.25 | Update, s=0.5 | Update, s=1.0 | Upd+Sel, s=0.25 | Upd+Sel, s=0.5 | Upd+Sel, s=1.0 |
|---|---|---|---|---|---|---|---|
| 0.9 | 396.2 | 419.3 | 1,676.2 | 7,107.1 | **339.4** | 451.0 | 4,396.3 |
| 0.8 | 658.3 | 611.2 | 601.6 | 789.8 | 524.8 | **513.6** | 661.8 |
| 0.6 | 3,340.6 | 3,119.6 | 3,446.7 | 8,807.1 | **3,075.9** | 3,169.2 | 4,576.5 |

Best Surgeon setting against plain SVD:

| Ratio | Plain SVD | Best Surgeon | Setting | Change |
|---|---|---|---|---|
| 0.9 | 396.2 | 339.4 | update + selection, s=0.25 | −14.3% |
| 0.8 | 658.3 | 513.6 | update + selection, s=0.5 | −22.0% |
| 0.6 | 3,340.6 | 3,075.9 | update + selection, s=0.25 | −7.9% |

Experiment B against Experiment A:

| Ratio | Plain SVD, A → B | Best Surgeon, A → B |
|---|---|---|
| 0.9 | 442.0 → 396.2 | 374.1 → 339.4 |
| 0.8 | 753.1 → 658.3 | 607.6 → 513.6 |
| 0.6 | 2,954.5 → 3,340.6 | 2,727.2 → 3,075.9 |

## Findings

- **Experiment A's pattern holds.** Update + selection is best at every ratio, 8–22% below plain SVD, and the best `obs_scale` per ratio is the same (0.25, 0.5, 0.25).
- **The update alone is again mixed.** Compared with plain SVD, it is 5.8% worse at ratio 0.9 (s=0.25), 8.6% better at 0.8 (s=0.5), and 6.6% better at 0.6 (s=0.25).
- **`obs_scale` 1.0 is again worse than plain SVD in every case.**
- **Keeping `lm_head` dense lowers perplexity at ratios 0.9 and 0.8 but raises it at 0.6,** for plain SVD and Surgeon alike. I don't have an explanation for the 0.6 result. It's worth checking on the full test set before drawing a conclusion.

## Caveats

- **Experiments A and B are not parameter-matched.** At a given ratio, B keeps more linear parameters, because `lm_head` stays dense, and it keeps the embedding tie. So differences between A and B aren't a fair comparison of where to spend the budget.
- **Evaluated on 20 test windows only, with `obs_scale` chosen on those same windows.** Experiment D re-evaluates on the full test set.
- **Single seed, single calibration set.**

## Comparison with the SVD-Surgeon paper

This experiment differs from the paper's setup in three ways:
- **Base method:** plain SVD here; the paper uses SVD-LLM (whitening). Plain SVD is a much weaker base. At ρ = 20% on OPT-125m it gives 682.8, against 38.9 for SVD-LLM ([Experiment G](../G_svdllm_quant/SUMMARY.md)).
- **Model:** OPT-125m here; the paper uses OPT-1.3B and larger.
- **Fisher samples:** 128 here; the paper uses 16,384 for OPT-1.3B.

`--ratio` here is the fraction of parameters kept. The paper's compression ratio is ρ = 1 − ratio, so ratios 0.9, 0.8 and 0.6 are ρ = 10, 20 and 40%.

The paper uses the full OBS step (λ = 1, `obs_scale` here) for every OPT model, and it works there. In this experiment λ = 1 was always worse than plain SVD. That difference likely comes from the weak base and the small Fisher, so it doesn't contradict the paper.

## Files and reproduction

- Raw results: [../results/B_skiplmhead.jsonl](../results/B_skiplmhead.jsonl)
- Log: [../logs/B.log](../logs/B.log)

```bash
cd small-experiments
../.venv/bin/python run_experiments.py grid --hbar hbar_full_128.pt \
    --methods svd surgeon surgeon_sel --scales 0.25 0.5 1.0 --eval_windows 20 \
    --ratios 0.9 0.8 0.6 --skip_lm_head --skip_base --results results/B_skiplmhead.jsonl
```

Runtime: about 27 minutes for 21 runs, with 15–28 s per compression.
