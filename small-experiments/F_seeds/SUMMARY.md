# Experiment F: does the gain survive a different calibration draw?

## Question

Every headline number in Experiments A–D comes from one Fisher, built from 128 samples drawn with seed 3. Experiment E showed results can swing a lot with the sample set. Is the Surgeon gain over plain SVD real, or did seed 3 happen to be a lucky draw?

## Setup

Same as the ratio-0.8 runs of [Experiment B](../B_skiplmhead/SUMMARY.md). Only the calibration seed changes.

| Item | Value |
|---|---|
| Model | `facebook/opt-125m`, float32, CPU |
| Fisher | 128 WikiText-2 train samples of 512 tokens, **seeds 0, 1, 2, 3, 4** (5 independent draws) |
| Compression ratio | 0.8, `lm_head` dense |
| Methods | plain SVD; Surgeon update only; Surgeon update + selection |
| `obs_scale` | 0.25, 0.5, 1.0 |
| `alpha` / `obs_damping` / `obs_hdamping` | 0.3 / 1e-5 / 1.0 |
| Evaluation | first 20 of 140 WikiText-2 test windows |

## Checks

- **Plain SVD gives 658.3 for every seed.** It doesn't use the Fisher, so this confirms nothing else changed between seeds.
- **Seed 3 reproduces Experiment B exactly** (524.8, 513.6, 661.8 for update + selection), so the rerun is deterministic.

## Results

Perplexity per seed. Plain SVD is 658.3 throughout. "Wins" counts seeds where the setting beats plain SVD.

| Method | `obs_scale` | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean change vs SVD | Std dev (points) | Wins |
|---|---|---|---|---|---|---|---|---|---|
| Update | 0.25 | 685.1 | 665.2 | 620.3 | 611.2 | 648.2 | −1.9% | 4.7 | 3/5 |
| Update | 0.5 | 750.2 | 709.3 | 620.9 | 601.6 | 679.9 | +2.1% | 9.3 | 2/5 |
| Update | 1.0 | 943.7 | 952.3 | 785.1 | 789.8 | 872.8 | +32.0% | 12.2 | 0/5 |
| **Update + selection** | **0.25** | 565.8 | 536.6 | 506.2 | 524.8 | 551.6 | **−18.4%** | **3.5** | **5/5** |
| Update + selection | 0.5 | 616.2 | 538.6 | 492.3 | 513.6 | 565.3 | −17.2% | 7.3 | 5/5 |
| Update + selection | 1.0 | 796.1 | 688.2 | 631.4 | 661.8 | 702.7 | +5.7% | 9.4 | 1/5 |

For update + selection at s=0.25, the change ranges from −14.1% (seed 0) to −23.1% (seed 2).

## Findings

- **The gain from update + selection holds across calibration draws.** At s=0.25 it beats plain SVD for all 5 seeds, by 14–23% (mean 18.4%, std dev 3.5 points). At s=0.5 it also wins 5/5, with about twice the spread.
- **Seed 3 was a slightly favourable draw but not an outlier.** Its −20.3% lies inside the range of the other seeds. The headline numbers in A–D are about 2 points optimistic, not wrong.
- **The update alone is not reliable.** At its best (s=0.25) it averages −1.9% and wins only 3 of 5 seeds. Its small gains in Experiments B and D were within seed noise.
- **The full OBS step (s=1.0) consistently hurts.** Update only loses on all 5 seeds (+19% to +45%), and update + selection loses on 4 of 5. This comes from the method in this setup, not from one bad draw.
- **s=0.25 is the safer choice.** It gives about the same mean as s=0.5 with half the spread.

## What this means

In this setup, the useful part of SVD-Surgeon is the **selection** step: choosing which singular values to keep by OBS saliency helps on every draw. Correcting the kept values helps only when scaled down a lot, and hurts at full strength.

The current runs can't tell whether the correction adds anything on top of selection. Running selection with `obs_scale` 0, which keeps the selected singular values unchanged, would separate the two effects.

## Caveats

- **20 test windows, one ratio (0.8), one model.**
- **`obs_scale` and the method were chosen on test windows.** Tuning on the validation split would make the comparison clean.
- **Experiment E's 512-sample Fisher was much worse than any 128-sample draw here.** Five 128-sample seeds spread over about 9 points, so E's 512-sample result isn't explained by ordinary draw-to-draw variation. It needs a separate look.

## Comparison with the SVD-Surgeon paper

This experiment differs from the paper's setup in three ways:
- **Base method:** plain SVD here; the paper uses SVD-LLM (whitening). At ρ = 20% on OPT-125m, plain SVD gives 682.8 against 38.9 for SVD-LLM ([Experiment G](../G_svdllm_quant/SUMMARY.md)).
- **Model:** OPT-125m here; the paper uses OPT-1.3B and larger.
- **Fisher samples:** 128 here; the paper uses 16,384 for OPT-1.3B.

The paper also reports 3 seeds, with much smaller spread: on OPT-1.3B the two variants vary by ±0.01–0.07 perplexity at ρ = 20–50%. In the paper the update alone and selection + update are close. Here, selection carries most of the gain. That gap may come from the weak base and small Fisher, so it isn't evidence that the paper's update step fails.

## Files and reproduction

- Raw results: [../results/F_seeds.jsonl](../results/F_seeds.jsonl). Each line records `fisher_seed`, the Fisher settings, git commit and library versions.
- Fisher files: `hbar_full_128.pt` (seed 3) and `hbar_full_128_seed{0,1,2,4}.pt`, each with a `.json` settings file. The `.pt` files are git-ignored.
- Logs: `../logs/fisher_128_seed{0,1,2,4}.log`, `../logs/F_seed{0,1,2,3,4}.log`
- Plot: [../plots/5_seeds.png](../plots/5_seeds.png)

```bash
cd small-experiments
for s in 0 1 2 4; do
  ../.venv/bin/python run_experiments.py --seed $s fisher --nsamples 128 --seqlen 512 \
      --out hbar_full_128_seed$s.pt
done
for H in hbar_full_128.pt hbar_full_128_seed{0,1,2,4}.pt; do
  ../.venv/bin/python run_experiments.py grid --hbar $H --ratios 0.8 \
      --methods svd surgeon surgeon_sel --scales 0.25 0.5 1.0 --eval_windows 20 \
      --skip_lm_head --skip_base --results results/F_seeds.jsonl
done
```

Runtime: about 40 minutes. Each new Fisher took about 170 s, and each seed's 7 runs took about 5 minutes.
