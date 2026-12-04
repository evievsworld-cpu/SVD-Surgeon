# Experiment D: full test set check of the best settings

## Question

Experiments A–C measured perplexity on only the first 20 of 140 WikiText-2 test windows. Do the conclusions hold on the full test set?

## Setup

Same as [Experiment B](../B_skiplmhead/SUMMARY.md) (`lm_head` dense, 128-sample Fisher, `alpha` 0.3, `obs_damping` 1e-5), with two changes:

| Item | Value |
|---|---|
| Evaluation | full WikiText-2 test set: 140 windows of 2048 tokens (286,720 tokens) |
| `obs_scale` | the best value per ratio from Experiment B: 0.25 at ratio 0.9, 0.5 at 0.8, 0.25 at 0.6 |
| Methods | plain SVD; Surgeon update only; Surgeon update + selection |

## Results

Uncompressed perplexity on the full test set: **27.66**.

| Ratio | `obs_scale` | Plain SVD | Update | Update + selection |
|---|---|---|---|---|
| 0.9 | 0.25 | 401.9 | 424.8 (+5.7%) | **339.6 (−15.5%)** |
| 0.8 | 0.5 | 682.8 | 623.1 (−8.7%) | **538.8 (−21.1%)** |
| 0.6 | 0.25 | 3,296.5 | 3,086.9 (−6.4%) | **3,061.5 (−7.1%)** |

Percentages are relative to plain SVD at the same ratio.

20-window values (Experiment B) against the full test set:

| Ratio | Plain SVD, 20 → 140 windows | Update + selection, 20 → 140 windows |
|---|---|---|
| 0.9 | 396.2 → 401.9 | 339.4 → 339.6 |
| 0.8 | 658.3 → 682.8 | 513.6 → 538.8 |
| 0.6 | 3,340.6 → 3,296.5 | 3,075.9 → 3,061.5 |

## Findings

- **The 20-window conclusions hold on the full test set.** The method ranking is the same at every ratio, and the gains change by at most 1 percentage point.
- **Update + selection beats plain SVD by 7–21%.**
- **The update alone is mixed:** 5.7% worse than plain SVD at ratio 0.9, and 6–9% better at 0.8 and 0.6.
- **The gain from Surgeon is largest at ratio 0.8 and smallest at 0.6.** At 0.6 the base model is so degraded (perplexity above 3,000) that a correction to the kept singular values can't recover much.

## Caveats

- **`obs_scale` was tuned on test data.** It was chosen on the first 20 test windows, which are part of the full test set. The Surgeon numbers therefore lean slightly optimistic. A clean protocol would tune on the validation split.
- **One seed, one Fisher (128 samples).** [Experiment E](../E_fisher_size/SUMMARY.md) shows that results depend strongly on the Fisher sample set.

## Comparison with the SVD-Surgeon paper

This experiment differs from the paper's setup in three ways:
- **Base method:** plain SVD here; the paper uses SVD-LLM (whitening).
- **Model:** OPT-125m here; the paper uses OPT-1.3B and larger.
- **Fisher samples:** 128 here; the paper uses 16,384 for OPT-1.3B.

`--ratio` here is the fraction of parameters kept, so ratios 0.9, 0.8 and 0.6 are the paper's ρ = 10, 20 and 40%.

SVD-LLM alone, on the same model and test set, beats every result above: 38.9 at ρ = 20% and 72.6 at ρ = 40% ([Experiment G](../G_svdllm_quant/SUMMARY.md)). That compares bases, not methods. The paper's comparison is Surgeon on top of SVD-LLM against SVD-LLM, which hasn't been run on OPT-125m yet.

## Files and reproduction

- Raw results: [../results/D_full_eval.jsonl](../results/D_full_eval.jsonl)
- Plot: [../plots/0_lines.1.png](../plots/0_lines.1.png) shows perplexity against ρ, using the same encoding and axes as Experiments [G](../G_svdllm_quant/plots/G1.1_ppl_vs_ratio.png) and [H](../H_surgeon_quant/plots/H3.1_ppl_lines.png). Hollow markers mark the plain-SVD host. Its curve stops at ρ = 40%, the highest ratio run here.
- Logs: [../logs/D1.log](../logs/D1.log), [../logs/D2.log](../logs/D2.log), [../logs/D3.log](../logs/D3.log)

```bash
cd small-experiments
COMMON="--hbar hbar_full_128.pt --methods svd surgeon surgeon_sel --skip_lm_head --results results/D_full_eval.jsonl"
../.venv/bin/python run_experiments.py grid $COMMON --ratios 0.9 --scales 0.25
../.venv/bin/python run_experiments.py grid $COMMON --ratios 0.8 --scales 0.5 --skip_base
../.venv/bin/python run_experiments.py grid $COMMON --ratios 0.6 --scales 0.25 --skip_base
```

Runtime: about 1.5 hours for 9 runs plus the baseline, or roughly 9 minutes per full-test evaluation.
