# Experiment H: SVD-Surgeon on SVD-LLM, then RTN and GPTQ quantization

## Question

Supervisor's question (1): does OBS compensation make low-rank compressed models more or less robust to subsequent quantization, and does the answer differ between RTN and GPTQ?

[Experiment G](../G_svdllm_quant/SUMMARY.md) measured how much quantization hurts SVD-LLM checkpoints. This experiment builds SVD-Surgeon checkpoints on top of the same SVD-LLM base, quantizes them the same way, and compares the two. OPT-125m results come first; [OPT-1.3B](#opt-13b-kislurm) follows at the end, with N = 6,144 and the paper's N = 16,384.

## Setup

Everything not listed here is the same as Experiment G: OPT-125m, the same 256-sample seed-3 whitening, the same quantization driver and settings, and the full WikiText-2 test set.

| Item | Value |
|---|---|
| Surgeon variants | update-only (U) and select-and-update (S) |
| Hyperparameters | the paper's OPT values (its Table 3): λ = 1, d_S = 1e-5, d = 1, α = 0.3 |
| Fisher | **N = 6,144** WikiText-2 train samples of 2048 tokens, calibration seed 4 |
| Fisher reuse | collected once at ρ = 20% (the largest `full_k`) and reused at all ratios, as the paper does ("reused across all compression ratios") |
| Compression ratio ρ | 20, 40, 60, 80% of parameters removed |
| Quantization | RTN and GPTQ, 4-bit and 8-bit, plus FP32 |

**Why N = 6,144.** The paper uses N = 16,384 for OPT-1.3B, where the Fisher block per layer (`full_k`) is 1,187–1,531. That makes N 11–14 times `full_k`. On OPT-125m `full_k` is 445–574, so N = 6,144 gives the same ratio. N = 16,384 would have taken about 2 days on this CPU.

**Why seed 4.** The paper draws the Fisher set "from the same source as the host's whitening data but keep[s] it separate". The fork always uses seed 3 for both, so its Fisher set contains the whitening samples. Using seed 4 keeps the two sets separate.

### Implementation check

I compared the fork's code with the paper's equations (Sections 3.4–3.7 and Appendix A, read from page images, not extracted text):

- **Projected gradient** ḡ = diag(UᵀGV) with Vᵀ = ṼᵀS⁻¹ (Eq. 12, Sec. 3.7): matches.
- **Update** δσ_S = H̄_SS⁻¹ H̄_SC σ_C, scaled by λ (Eq. 15): matches.
- **Selection score** σᵢ² / [H̄⁻¹]ᵢᵢ (Eq. 20): matches.
- **Damping and block truncation:** match.

Small differences from the paper:
- **The fork omits the 1/N factor.** It doesn't change the update, the relative damping or the selection ranking.
- **The fork clips negative singular values at zero.**
- **The fork rounds the rank down,** while the paper rounds to the nearest integer.

### Changes needed to run on this VPS

The scripts are in this folder and in [../G_svdllm_quant/](../G_svdllm_quant/).

- **Gradient checkpointing during Fisher collection** (`FORK_GRAD_CKPT=1` in `run_fork_cpu.py`). Without it the backward pass needed more than 6.5 GB. It recomputes activations instead of storing them, so the gradients are the same. The fork turns it on itself for models over 1B parameters.
- **Chunked Fisher collection,** using the fork's own step 7. It runs in 24 chunks of 256 samples, each saved to disk, so a crash loses at most one chunk. [merge_hbar_chunks.py](merge_hbar_chunks.py) sums the chunks. On an 8-sample test, one chunk reproduced step 6's Fisher exactly, and the merge reproduced the sum of chunks exactly.
- **Calibration seed override** (`FORK_CALIB_SEED=4` in `run_fork_cpu.py`), as explained above.

## Results

Perplexity on the full WikiText-2 test set. Uncompressed: 27.66. The SVD-LLM rows come from Experiment G.

| ρ | Method | FP32 | RTN 8 | GPTQ 8 | RTN 4 | GPTQ 4 |
|---|---|---|---|---|---|---|
| 20% | SVD-LLM | 38.92 | 38.93 | 38.90 | 87.21 | 62.69 |
| | Surgeon (U) | 37.89 | 37.92 | 37.90 | 89.04 | 64.90 |
| | Surgeon (S) | 37.62 | 37.63 | 37.70 | 87.03 | 64.72 |
| 40% | SVD-LLM | 72.56 | 72.36 | 72.38 | 181.40 | 123.65 |
| | Surgeon (U) | 61.92 | 61.93 | 62.01 | 158.76 | 111.55 |
| | Surgeon (S) | 60.48 | 60.49 | 60.44 | 150.64 | 100.95 |
| 60% | SVD-LLM | 293.78 | 290.32 | 290.55 | 643.04 | 643.26 |
| | Surgeon (U) | 184.07 | 183.22 | 183.50 | 456.51 | 362.64 |
| | Surgeon (S) | 180.86 | 180.34 | 181.14 | 414.16 | 345.18 |
| 80% | SVD-LLM | 1,857.87 | 1,798.20 | 1,835.57 | 2,056.52 | 2,048.83 |
| | Surgeon (U) | 1,054.96 | 1,041.12 | 1,051.71 | 1,524.41 | 1,522.28 |
| | Surgeon (S) | 1,065.35 | 1,051.32 | 1,059.22 | 1,587.95 | 1,497.02 |

### Surgeon's gain over SVD-LLM, before and after quantization

Perplexity change of Surgeon against SVD-LLM at the same ρ and the same quantization. Negative means Surgeon is better.

| ρ | FP32 (U / S) | RTN 4-bit (U / S) | GPTQ 4-bit (U / S) |
|---|---|---|---|
| 20% | −2.6% / −3.3% | +2.1% / −0.2% | +3.5% / +3.2% |
| 40% | −14.7% / −16.7% | −12.5% / −17.0% | −9.8% / −18.4% |
| 60% | −37.3% / −38.4% | −29.0% / −35.6% | −43.6% / −46.3% |
| 80% | −43.2% / −42.7% | −25.9% / −22.8% | −25.7% / −26.9% |

### Quantization penalty

Perplexity increase from 4-bit quantization, relative to the same checkpoint in FP32:

| ρ | RTN 4: SVD-LLM / U / S | GPTQ 4: SVD-LLM / U / S |
|---|---|---|
| 20% | +124% / +135% / +131% | +61% / +71% / +72% |
| 40% | +150% / +156% / +149% | +70% / +80% / +67% |
| 60% | +119% / +148% / +129% | +119% / +97% / +91% |
| 80% | +11% / +44% / +49% | +10% / +44% / +41% |

Plots. The `.1` versions share one encoding with [Experiment D](../plots/0_lines.1.png) and [Experiment G](../G_svdllm_quant/plots/G1.1_ppl_vs_ratio.png), set in [../plot_style.py](../plot_style.py): black dashed = uncompressed FP32 model, colour = precision, line style = method, same axes.
- [plots/H3.1_ppl_lines.png](plots/H3.1_ppl_lines.png) is the main figure. It has one panel each for FP32, RTN 4-bit and GPTQ 4-bit. SVD-LLM is dotted, Surgeon (U) is dash-dot and Surgeon (S) is solid. U is drawn thinner, on top of S, because the two overlap almost everywhere.
- [plots/H1.1_ppl_vs_ratio.png](plots/H1.1_ppl_vs_ratio.png) shows the same nine lines in a single panel.
- [plots/H2_quant_penalty.png](plots/H2_quant_penalty.png) shows the quantization penalty as bars, for all three methods.
- Earlier versions, kept for reference: [plots/H1_ppl_vs_ratio.png](plots/H1_ppl_vs_ratio.png) shows SVD-LLM and Surgeon (U) only, without S. [plots/H3_ppl_lines.png](plots/H3_ppl_lines.png) colours by method instead of precision.

## Findings

**In FP32, Surgeon on SVD-LLM reproduces the paper's pattern on OPT-125m.** It improves SVD-LLM at every ratio, and the gain grows with compression: about 3% at ρ = 20%, about 15% at 40% and about 40% at 60–80%. The paper's OPT-1.3B gains are 1.8%, 14%, 62% and 59%. Selection + update (S) is slightly better than update-only (U) at ρ = 20–60%, as in the paper.

**Answer to question (1), on OPT-125m with one seed:**

- **Relative to their own FP32, Surgeon checkpoints are mostly more sensitive to 4-bit quantization.** With RTN, update-only loses more than SVD-LLM at every ratio. With GPTQ it loses more at 3 of 4 ratios. The exception is GPTQ at ρ = 60%, where both Surgeon variants lose less (+97% and +91% against +119%).
- **In absolute perplexity, Surgeon's FP32 gain mostly survives quantization.** At ρ = 40–80%, Surgeon is still 10–46% better than SVD-LLM after 4-bit. At ρ = 20%, the 3% FP32 gain disappears: after GPTQ 4-bit Surgeon is about 3% worse.
- **RTN and GPTQ behave similarly.** GPTQ shrinks the penalty for every checkpoint, and at ρ = 60% it reverses the comparison.
- **Selection + update is less sensitive than update-only** in 6 of 8 ratio/quantizer pairs.

**The ρ = 80% comparison is confounded.** SVD-LLM's small penalty there (+10–11%) is because its FP32 model is already at 1,858, so quantization has little left to destroy. Relative penalties are only comparable when the FP32 starting points are similar, which holds best at ρ = 20%.

**8-bit quantization costs nothing** for any checkpoint: within 1.5% of FP32 everywhere.

## Negative result: 512 Fisher samples

A first run with N = 512 made Surgeon much *worse* than SVD-LLM, for example 5,043 against 38.9 at ρ = 20%. Its results are in the same results file, marked `fisher_nsamples: 512`, and the run script is [run_h.sh](run_h.sh).

Cause: a Fisher built from N samples has rank at most N. At ρ = 20% the MLP layers keep 491 of 574 candidate singular values, with only 512 samples behind the Fisher. Measured condition numbers of the damped H̄_SS:

| Layers | ρ = 20% | ρ = 40% |
|---|---|---|
| Attention (`full_k` 445) | 4×10² to 1.4×10⁴ | 2×10² to 5×10³ |
| MLP (`full_k` 574) | 7×10⁴ to 1.4×10⁶ | 3×10³ to 3×10⁴ |

With the full step (λ = 1), the update blows up. This is the same failure seen with plain SVD in Experiments A–F. It shows that N must be well above `full_k`, which the paper satisfies (N/`full_k` = 11–14) and the first run did not (0.9–1.15).

## Caveats

- **One seed for everything:** whitening seed 3, Fisher seed 4, GPTQ calibration seed 0. The noise level isn't measured. The differences of a few percent at ρ = 20%, in both directions, may be within it.
- **Dropout is active during Fisher collection** (the fork uses training mode), and each chunk restarts the random number generator. On 8 samples, splitting into 2 chunks changed the Fisher by 80% in relative norm. Over 6,144 samples this should average out, but the Fisher isn't identical to a single-pass collection.
- **N = 6,144, not the paper's 16,384.** The N/`full_k` ratio matches the paper, but the absolute number doesn't.
- **These caveats are for OPT-125m.** OPT-1.3B has its own, in [OPT-1.3B](#opt-13b-kislurm).

## Next

1. **Repeat with 2 more Fisher seeds** to measure the noise level. Each seed takes about 22 hours on this VPS, or much less on a GPU.
2. Done: OPT-1.3B on KISLURM, in [OPT-1.3B](#opt-13b-kislurm) below.
3. Done: **Question (2),** symmetries of the factorization before quantization, in [Experiment I](../I_factor_symmetry/SUMMARY.md).

## Files and reproduction

- Raw results: [../results/H_surgeon_quant.jsonl](../results/H_surgeon_quant.jsonl), 80 lines: 40 with `fisher_nsamples: 6144` and 40 with 512. Each records ρ, base (`surgeon_upd` or `surgeon_sel`), quantization method, bits, perplexity, Fisher size and seed, fork commit and timestamp.
- Checkpoints and the Fisher are in `/root/Desktop/master-thesis/SVD-LLM/checkpoints_N6144/`, about 4.1 GB including the 24 Fisher chunks. Logs are in `.../SVD-LLM/logs/H6144_*`. The merged Fisher's settings are in `hbar_opt125m_wikitext2_N6144_fseed4_r0.8.pt.json`.
- Plots: `../../.venv/bin/python plot_h.py`

```bash
# Crash-safe and resumable: rerunning skips finished chunks and results.
systemd-run --unit=h6144 --collect -p MemoryMax=6500M -p MemorySwapMax=0 \
    /bin/bash /root/Desktop/master-thesis/SVD-Surgeon/small-experiments/H_surgeon_quant/run_h_n6144.sh
tail -f /root/Desktop/master-thesis/SVD-LLM/logs/H6144_status.log
```

Runtime: about 22 hours on 6 CPU cores. The Fisher took about 17 hours (24 chunks of 38–46 minutes), and the 40 evaluations about 5 hours.

## OPT-1.3B (KISLURM)

Same method and settings as above on `facebook/opt-1.3b`, with two Fisher sizes: N = 6,144, the same N as the OPT-125m run, and N = 16,384, the paper's value. The SVD-LLM rows come from [Experiment G on OPT-1.3B](../G_svdllm_quant/SUMMARY.md#opt-13b-kislurm).

### What differs from the OPT-125m run

- **Fisher collection on a GPU (GTX 1080 Ti), in fp16.** For models over 1B parameters the fork itself switches to fp16 with gradient checkpointing (`collect_spectral_fisher_in_chunks` in `SVDSurgeon.py`). On OPT-125m it ran in fp32 on the CPU. The Fisher is accumulated in fp32 in both cases.
- **One collection gives both N.** The seed-4 sample list for N = 6,144 is exactly the start of the list for N = 16,384 (checked sample by sample). The Fisher ran as 8 chunks of 2,048 samples: chunks 0–2 merged give N = 6,144, all 8 give N = 16,384.
- **N = 16,384 is 16,374 samples in practice.** The fork's sampler drops a draw whose text is too short and does not redraw, so the last chunk holds 2,038. The OPT-125m run had the same behaviour (6,142 of 6,144). The N = 6,144 Fisher here has all 6,144.
- **Surgeon checkpoints and evaluations ran on CPU nodes,** float32, as on the VPS. Each checkpoint took 5–6 minutes, each set of 5 evaluations about 3 hours.
- Job scripts in [../opt13b_cluster/](../opt13b_cluster/): [03_fisher_chunks.sbatch](../opt13b_cluster/03_fisher_chunks.sbatch), [05_merge_fisher.sbatch](../opt13b_cluster/05_merge_fisher.sbatch), [06_h_surgeon_cpu.sbatch](../opt13b_cluster/06_h_surgeon_cpu.sbatch).

### Check against the paper

At N = 16,384 in FP32, Surgeon (U) reproduces the paper's OPT-1.3B results. The paper reports 17.50 at ρ = 20%, the same value as here.

| ρ | SVD-LLM | Surgeon (U) | Gain here | Gain in the paper |
|---|---|---|---|---|
| 20% | 17.83 | 17.50 | −1.9% | −1.8% |
| 40% | 27.35 | 23.41 | −14.4% | −14% |
| 60% | 142.25 | 53.94 | −62.1% | −62% |
| 80% | 4,227.60 | 1,722.08 | −59.3% | −59% |

### Results, N = 16,384

Perplexity on the full WikiText-2 test set. Uncompressed: 14.62.

| ρ | Method | FP32 | RTN 8 | GPTQ 8 | RTN 4 | GPTQ 4 |
|---|---|---|---|---|---|---|
| 20% | SVD-LLM | 17.83 | 17.81 | 17.85 | 173.05 | 27.58 |
| | Surgeon (U) | 17.50 | 17.50 | 17.50 | 120.04 | 27.18 |
| | Surgeon (S) | 17.49 | 17.50 | 17.52 | 109.54 | 27.64 |
| 40% | SVD-LLM | 27.35 | 27.32 | 27.28 | 584.02 | 51.19 |
| | Surgeon (U) | 23.41 | 23.42 | 23.46 | 347.52 | 39.11 |
| | Surgeon (S) | 23.32 | 23.32 | 23.35 | 494.26 | 39.04 |
| 60% | SVD-LLM | 142.25 | 142.02 | 140.87 | 2,174.32 | 317.70 |
| | Surgeon (U) | 53.94 | 54.00 | 53.77 | 1,128.73 | 115.60 |
| | Surgeon (S) | 53.48 | 53.57 | 53.58 | 1,147.65 | 102.52 |
| 80% | SVD-LLM | 4,227.60 | 4,145.74 | 4,262.82 | 7,807.59 | 4,380.08 |
| | Surgeon (U) | 1,722.08 | 1,777.86 | 1,744.81 | 10,849.91 | 2,545.36 |
| | Surgeon (S) | 1,517.22 | 1,560.65 | 1,535.19 | 9,330.96 | 2,485.29 |

<details>
<summary>Results, N = 6,144</summary>

| ρ | Method | FP32 | RTN 8 | GPTQ 8 | RTN 4 | GPTQ 4 |
|---|---|---|---|---|---|---|
| 20% | SVD-LLM | 17.83 | 17.81 | 17.85 | 173.05 | 27.58 |
| | Surgeon (U) | 17.71 | 17.71 | 17.72 | 137.74 | 28.38 |
| | Surgeon (S) | 17.69 | 17.69 | 17.71 | 114.83 | 28.26 |
| 40% | SVD-LLM | 27.35 | 27.32 | 27.28 | 584.02 | 51.19 |
| | Surgeon (U) | 23.85 | 23.86 | 23.85 | 380.52 | 41.80 |
| | Surgeon (S) | 23.71 | 23.70 | 23.70 | 388.10 | 40.22 |
| 60% | SVD-LLM | 142.25 | 142.02 | 140.87 | 2,174.32 | 317.70 |
| | Surgeon (U) | 55.86 | 55.82 | 55.72 | 1,511.64 | 122.28 |
| | Surgeon (S) | 55.50 | 55.59 | 55.34 | 1,695.06 | 122.08 |
| 80% | SVD-LLM | 4,227.60 | 4,145.74 | 4,262.82 | 7,807.59 | 4,380.08 |
| | Surgeon (U) | 1,832.56 | 1,902.36 | 1,850.52 | 9,802.72 | 2,576.86 |
| | Surgeon (S) | 1,471.97 | 1,505.31 | 1,487.04 | 9,884.61 | 2,381.39 |

</details>

### Surgeon's gain over SVD-LLM, before and after quantization

Perplexity change of Surgeon against SVD-LLM at the same ρ and quantization. Negative means Surgeon is better. Each cell is U / S.

| ρ | FP32, N = 6,144 | FP32, N = 16,384 | RTN 4, N = 6,144 | RTN 4, N = 16,384 | GPTQ 4, N = 6,144 | GPTQ 4, N = 16,384 |
|---|---|---|---|---|---|---|
| 20% | −0.7% / −0.8% | −1.9% / −1.9% | −20.4% / −33.6% | −30.6% / −36.7% | +2.9% / +2.5% | −1.5% / +0.2% |
| 40% | −12.8% / −13.3% | −14.4% / −14.7% | −34.8% / −33.5% | −40.5% / −15.4% | −18.3% / −21.4% | −23.6% / −23.7% |
| 60% | −60.7% / −61.0% | −62.1% / −62.4% | −30.5% / −22.0% | −48.1% / −47.2% | −61.5% / −61.6% | −63.6% / −67.7% |
| 80% | −56.7% / −65.2% | −59.3% / −64.1% | +25.6% / +26.6% | +39.0% / +19.5% | −41.2% / −45.6% | −41.9% / −43.3% |

### Quantization penalty

Perplexity increase from 4-bit quantization, relative to the same checkpoint in FP32. N = 16,384:

| ρ | RTN 4: SVD-LLM / U / S | GPTQ 4: SVD-LLM / U / S |
|---|---|---|
| 20% | +871% / +586% / +526% | +55% / +55% / +58% |
| 40% | +2,035% / +1,384% / +2,019% | +87% / +67% / +67% |
| 60% | +1,429% / +1,993% / +2,046% | +123% / +114% / +92% |
| 80% | +85% / +530% / +515% | +4% / +48% / +64% |

<details>
<summary>Quantization penalty, N = 6,144</summary>

| ρ | RTN 4: SVD-LLM / U / S | GPTQ 4: SVD-LLM / U / S |
|---|---|---|
| 20% | +871% / +678% / +549% | +55% / +60% / +60% |
| 40% | +2,035% / +1,496% / +1,537% | +87% / +75% / +70% |
| 60% | +1,429% / +2,606% / +2,954% | +123% / +119% / +120% |
| 80% | +85% / +435% / +572% | +4% / +41% / +62% |

</details>

Plots, in the shared encoding with a wider y range (10–10,000). The penalty plots give RTN and GPTQ separate y scales.
- [plots/H3.1_13b_N16384_ppl_lines.png](plots/H3.1_13b_N16384_ppl_lines.png) and [plots/H2_13b_N16384_quant_penalty.png](plots/H2_13b_N16384_quant_penalty.png)
- [plots/H3.1_13b_N6144_ppl_lines.png](plots/H3.1_13b_N6144_ppl_lines.png) and [plots/H2_13b_N6144_quant_penalty.png](plots/H2_13b_N6144_quant_penalty.png)

### Findings on OPT-1.3B

**In FP32, the paper's result reproduces at N = 16,384,** within 0.3 percentage points at every ratio. The larger Fisher beats N = 6,144 at every ratio for update-only and at ρ = 20–60% for select-and-update.

**Answer to question (1) on OPT-1.3B, with one seed:**

- **GPTQ 4-bit, the quantizer that matters in practice.** At ρ = 20%, Surgeon's small FP32 gain is gone after quantization: between −1.5% and +2.9% against SVD-LLM depending on N and variant, too small for one seed to resolve. At ρ = 40–80%, Surgeon stays 18–68% better. Relative to their own FP32, Surgeon checkpoints lose about the same as SVD-LLM at ρ = 20% (+55–60% against +55%) and less at 40–60% (+67% to +120% against +87% and +123%).
- **RTN 4-bit.** Every compressed checkpoint loses several hundred to several thousand percent, so all of them are badly broken. Within that, Surgeon loses less than SVD-LLM at ρ = 20% (+526% to +678% against +871%) and 40% (+1,384% to +2,019% against +2,035%), and more at 60% (+1,993% to +2,954% against +1,429%). In absolute perplexity Surgeon is 15–48% better at ρ = 20–60% and 20–39% worse at 80%.
- **This differs from OPT-125m.** There, Surgeon checkpoints were mostly more sensitive to 4-bit quantization than SVD-LLM, relative to their own FP32 (with RTN, update-only at every ratio). On OPT-1.3B they are less sensitive under RTN at ρ = 20–40%, and under GPTQ about equally sensitive at ρ = 20% and less sensitive at 40–60%.
- **No consistent ranking between update-only and select-and-update** after quantization. With RTN 4-bit at N = 16,384, S is better at ρ = 20% (109.54 against 120.04) and much worse at 40% (494.26 against 347.52).
- **8-bit costs nothing:** within 1% of FP32 at ρ ≤ 60% and within 3.8% at 80%, for every checkpoint and both N.

**The ρ = 80% comparison is confounded,** as on OPT-125m: SVD-LLM's FP32 model is already at 4,228.

### Caveats (OPT-1.3B)

- **One seed for everything:** whitening seed 3, Fisher seed 4, GPTQ calibration seed 0. At ρ = 20% with GPTQ, the sign of Surgeon's gain flips between N = 6,144 and N = 16,384, so differences of a few percent there are not resolved.
- **The Fisher was collected in fp16 here and in fp32 on OPT-125m.** This follows the fork's own setting for models over 1B parameters.
- **Chunked Fisher:** 8 chunks, each restarting the dropout random number generator, against 24 chunks on OPT-125m. The same caveat as above applies.
- **RTN 4-bit leaves every compressed model unusable,** so the RTN comparison is about how badly each checkpoint breaks.

### Files and reproduction (OPT-1.3B)

- Raw results: [../results/opt13b/](../results/opt13b/), one file per checkpoint, `H13b_N<N>_<base>_r<ratio>.jsonl`, with 5 lines each and 80 lines in total. The fields are the same as above, plus `device`.
- Checkpoints, Fisher chunks and the merged Fishers are on KISLURM in `/work/dlc2workfs3/dangh-svd/ckpt13b/`. The workspace (`svd`) expires on 2027-03-12; extend it with `ws_allocate -x svd 100`.
- Plots: `../../.venv/bin/python ../opt13b_cluster/plot_13b.py`

```bash
# on KISLURM; each step waits for the previous one with --dependency=afterok:<jobid>
cd /work/dlc2workfs3/dangh-svd/scripts/opt13b_cluster
sbatch 01_whitening.sbatch                                  # ~45 min, 1 GPU
sbatch 03_fisher_chunks.sbatch                              # 8 chunks of ~5.7 h, 2 at a time
sbatch --export=ALL,NF=6144,NCH=3 05_merge_fisher.sbatch    # after chunks 0-2
sbatch --export=ALL,NF=16384,NCH=8 05_merge_fisher.sbatch   # after all 8
sbatch --export=ALL,NF=6144 06_h_surgeon_cpu.sbatch         # 8 CPU tasks of ~3 h, 4 at a time
sbatch --export=ALL,NF=16384 06_h_surgeon_cpu.sbatch
```

Runtime: the Fisher took about 45 GPU-hours on GTX 1080 Ti (8 chunks of 5 h 40 min, 2 at a time, 23 hours of wall-clock time). Checkpoints and evaluations took about 24 CPU-node-hours per N.
