# Experiment E: amount of Fisher calibration data

## Question

In Experiments A–D, the full OBS step (`obs_scale` 1.0) always did worse than plain SVD. One explanation is that a Fisher built from 128 samples is too noisy. If so, more calibration samples should improve Surgeon and move the best `obs_scale` toward 1.0. Does it?

## Setup

| Item | Value |
|---|---|
| Model | `facebook/opt-125m`, float32, CPU |
| Fisher samples | **32, 128, 512, 1024** WikiText-2 train samples of 512 tokens, seed 3 |
| Compression ratio | 0.8, `lm_head` dense |
| Methods | plain SVD; Surgeon update + selection |
| `obs_scale` | 0.25, 0.5, 1.0 |
| `alpha` / `obs_damping` / `obs_hdamping` | 0.3 / 1e-5 / 1.0 |
| Evaluation | first 20 of 140 WikiText-2 test windows |

All sizes use the same seed, so the sample sets are nested. The 512-sample set contains the 128-sample set, and so on.

## Results

Plain SVD perplexity: **658.3** at every size, since it doesn't use the Fisher. Uncompressed perplexity: 29.52. The change relative to plain SVD is in brackets.

| Fisher samples | Upd+Sel, s=0.25 | Upd+Sel, s=0.5 | Upd+Sel, s=1.0 | Best |
|---|---|---|---|---|
| 32 | 630.5 (−4.2%) | 803.3 (+22.0%) | 8,883.4 (13.5×) | s=0.25 |
| 128 | 524.8 (−20.3%) | **513.6 (−22.0%)** | 661.8 (+0.5%) | s=0.5 |
| 512 | 712.5 (+8.2%) | 4,087.0 (6.2×) | 11,335.0 (17.2×) | s=0.25, still worse than SVD |
| 1024 | 517.7 (−21.4%) | 549.5 (−16.5%) | 715.6 (+8.7%) | s=0.25 |

Fisher collection time: 63 s (32 samples), 656 s (128), 918 s (512), 1,831 s (1024).

## Findings

- **The hypothesis isn't supported.** More calibration data didn't move the best `obs_scale` toward 1.0. At every size, s=1.0 is worse than plain SVD.
- **Results don't improve steadily with more data.** 128 and 1024 samples give similar best results (513.6 and 517.7). 512 samples is much worse: no setting beats plain SVD, and s=0.5 is 6× worse.
- **32 samples is too few.** The best setting gains only 4%.
- **Because the sets are nested, the 512 result can't come from losing good samples.** Adding samples 129–512 made the Fisher worse, and adding 513–1024 recovered it. A likely explanation is that a few calibration samples have very large gradients and dominate the Fisher sum. With one seed per size, I can't separate the effect of sample count from the effect of which samples were drawn.
- **Reruns reproduce exactly.** The 128-sample rows match Experiment B to two decimal places (524.77, 513.62, 661.82), so a rerun with the same Fisher file gives the same numbers.

## Suggested follow-ups

- **Run several seeds per size,** to measure how much results vary with the sample draw.
- **Inspect each sample's contribution to the Fisher,** for example the norm of the projected gradient, to check whether a few samples dominate it.
- **Try normalizing gradients per sample, or clipping outliers,** before accumulating the Fisher.

## Caveats

- **Only one seed per size, one ratio (0.8) and 20 test windows.**
- **`obs_scale` takes only three values,** so the best value between them isn't resolved.

## Comparison with the SVD-Surgeon paper

This experiment differs from the paper's setup in three ways:
- **Base method:** plain SVD here; the paper uses SVD-LLM (whitening).
- **Model:** OPT-125m here; the paper uses OPT-1.3B and larger.
- **Fisher samples:** 32–1,024 here, of 512 tokens each. The paper uses N = 16,384 for OPT-1.3B, chosen "large enough for the projected Hessian to be well converged".

Even the largest Fisher here is 16× smaller than the paper's, so these results show the under-sampled range. The paper's seed spread is also much smaller than what [Experiment F](../F_seeds/SUMMARY.md) measured: ±0.01–0.05 perplexity at ρ = 20–40%. That fits the idea that the instability seen here comes from too few samples.

## Files and reproduction

- Raw results: [../results/E_fisher_size.jsonl](../results/E_fisher_size.jsonl). Each line records the Fisher settings, git commit, library versions and timestamp.
- Fisher settings files: `hbar_full_{32,128,512,1024}.pt.json`. The `.pt` files themselves (164 MB each) are git-ignored and can be rebuilt with the commands below.
- Logs: `../logs/fisher_{32,512,1024}.log`, `../logs/E_{32,128,512,1024}.log`

```bash
cd small-experiments
for n in 32 128 512 1024; do
  ../.venv/bin/python run_experiments.py fisher --nsamples $n --seqlen 512 --out hbar_full_$n.pt
  ../.venv/bin/python run_experiments.py grid --hbar hbar_full_$n.pt --ratios 0.8 \
      --methods svd surgeon_sel --scales 0.25 0.5 1.0 --eval_windows 20 \
      --skip_lm_head --skip_base --results results/E_fisher_size.jsonl
done
```

Runtime: about 1 hour in total.
