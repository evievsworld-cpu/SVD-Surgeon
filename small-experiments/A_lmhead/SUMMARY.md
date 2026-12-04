# Experiment A: compress every linear layer, including `lm_head`

## Question

When every `nn.Linear` in OPT-125m is compressed, does SVD-Surgeon give lower perplexity than plain SVD truncation? Which `obs_scale` works, and does OBS-based selection help?

## Setup

| Item | Value |
|---|---|
| Model | `facebook/opt-125m`, float32, CPU (6 cores, no GPU) |
| Layers compressed | all 73 `nn.Linear` layers, including `lm_head` |
| Compression ratios | 0.9, 0.8, 0.6 (fraction of each layer's parameters kept) |
| Methods | plain SVD; Surgeon update only; Surgeon update + selection |
| `obs_scale` | 0.25, 0.5, 1.0 |
| `alpha` (candidate pool) | 0.3 |
| `obs_damping` / `obs_hdamping` | 1e-5 / 1.0 |
| Fisher (`Hbar`) | 128 WikiText-2 train samples of 512 tokens, seed 3, collected once at full rank (656 s) |
| Evaluation | WikiText-2 test perplexity on the first 20 of 140 windows of 2048 tokens (40,960 of 287,645 tokens, about 14%) |

A parameter ratio translates into a much lower rank ratio. For a 768×768 layer, ratio 0.9 keeps rank 345 of 768 (45% of the singular values). Ratio 0.6 keeps rank 230 (30%).

`Hbar[i, j]` depends only on the singular-direction indices i and j. So one full-rank Fisher file serves every ratio and `alpha`, and each run uses the leading `full_k × full_k` block.

## Results

Perplexity of the uncompressed model on the same 20 windows: **29.52**. The best value in each row is in bold.

| Ratio | Plain SVD | Update, s=0.25 | Update, s=0.5 | Update, s=1.0 | Upd+Sel, s=0.25 | Upd+Sel, s=0.5 | Upd+Sel, s=1.0 |
|---|---|---|---|---|---|---|---|
| 0.9 | 442.0 | 454.3 | 1,739.5 | 6,822.1 | **374.1** | 473.6 | 4,183.6 |
| 0.8 | 753.1 | 696.2 | 697.4 | 989.4 | 609.5 | **607.6** | 837.3 |
| 0.6 | 2,954.5 | 2,878.7 | 3,308.1 | 10,511.8 | **2,727.2** | 2,833.6 | 4,996.6 |

Best Surgeon setting against plain SVD:

| Ratio | Plain SVD | Best Surgeon | Setting | Change |
|---|---|---|---|---|
| 0.9 | 442.0 | 374.1 | update + selection, s=0.25 | −15.4% |
| 0.8 | 753.1 | 607.6 | update + selection, s=0.5 | −19.3% |
| 0.6 | 2,954.5 | 2,727.2 | update + selection, s=0.25 | −7.7% |

## Findings

- **Update + selection was best at every ratio,** 8–19% below plain SVD.
- **The update alone helps little.** At s=0.25 it is 7.6% better than plain SVD at ratio 0.8 and 2.6% better at 0.6, but 2.8% worse at 0.9.
- **The default `obs_scale` of 1.0 is always worse than plain SVD,** by up to 15× at ratio 0.9 (6,822 against 442). The full OBS step overshoots. A likely cause is that a Fisher built from 128 samples is a noisy estimate of the Hessian.
- **Every compressed model is far from the uncompressed 29.5.** Plain SVD without activation whitening is a weak base, and the paper applies Surgeon on top of SVD-LLM for that reason. These results show relative gains over plain SVD and are not comparable to the paper's numbers.

## Caveats

- **Compressing `lm_head` adds parameters to the model.** OPT ties `lm_head` to the token embedding. Replacing `lm_head` with two factors breaks that tie, so the embedding stays and the factors add about 34.7M parameters at ratio 0.9. Experiment B keeps `lm_head` dense to avoid this.
- **Only 20 test windows were evaluated,** and `obs_scale` was chosen on those same windows, so the best-setting numbers lean optimistic. Experiment D re-evaluates on the full test set.
- **Single seed, single calibration set, one small model.**

## Comparison with the SVD-Surgeon paper

This experiment differs from the paper's setup in three ways:
- **Base method:** plain SVD here; the paper uses SVD-LLM (whitening). Plain SVD is a much weaker base. At ρ = 20% on OPT-125m it gives 682.8, against 38.9 for SVD-LLM ([Experiment G](../G_svdllm_quant/SUMMARY.md)).
- **Model:** OPT-125m here; the paper uses OPT-1.3B and larger.
- **Fisher samples:** 128 here; the paper uses 16,384 for OPT-1.3B.

`--ratio` here is the fraction of parameters kept. The paper's compression ratio is ρ = 1 − ratio, so ratios 0.9, 0.8 and 0.6 are ρ = 10, 20 and 40%. The paper also never compresses `lm_head`. The results above describe Surgeon on a weak base with a small Fisher, and may not carry over to the paper's setting.

## Files and reproduction

- Raw results: [../results/A_lmhead.jsonl](../results/A_lmhead.jsonl), one JSON line per run
- Log: [../logs/A.log](../logs/A.log)
- Tables: `python summarize.py`

```bash
cd small-experiments
../.venv/bin/python run_experiments.py fisher --nsamples 128 --seqlen 512 --out hbar_full_128.pt
../.venv/bin/python run_experiments.py grid --hbar hbar_full_128.pt \
    --methods svd surgeon surgeon_sel --scales 0.25 0.5 1.0 --eval_windows 20 \
    --ratios 0.9 0.8 0.6 --results results/A_lmhead.jsonl
```

Runtime: about 30 minutes for 21 compression runs plus the uncompressed baseline. Each compression took 18–24 s, and each 20-window evaluation took about 1 minute.
