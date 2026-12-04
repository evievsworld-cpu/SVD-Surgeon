# Experiment I: symmetries of the factorization before quantization

## Question

Supervisor's question (2), from the thesis notes:

> Can the quantization sensitivity introduced by low-rank factorization or OBS compensation be reduced through a simple symmetry operation, e.g. change of factor scaling: W = AB = (a A) (B / a)?

The supervisor also asked for a rotation to be tested.

## Idea

Each compressed layer stores two factors, A (out × r) and B (r × in), and computes A(Bx). For any invertible r × r matrix M, (AM)(M⁻¹B) = AB, so the FP32 model does not change. RTN and GPTQ quantize each row of a weight on its own min–max grid, so M can change the quantized model. Three kinds of M were tested:

| Transform | M | What it does to the quantization grids |
|---|---|---|
| Scalar | a·I | Nothing: Q(aA) = a·Q(A) and Q(B/a) = Q(B)/a for per-row grids. GPTQ's Hessian and its 1% damping scale the same way. |
| Split β | diag(σₖ^(β−½)) | A = UΣ^β, B = Σ^(1−β)VᵀS⁻¹. The stored factors use β = ½. Scaling the rows of B cancels in its per-row grid; scaling the columns of A changes how values spread within each row of A. |
| Rotation | random orthogonal R | A ← AR, B ← RᵀB. Spreads each row of A more evenly over its entries, and mixes the rows of B, which carry very different scales. |

The rotation is applied inside the factorization, (AR)(RᵀB). A QuaRot-style rotation of the activations or the residual stream is a different operation and was not tested. This interpretation was not confirmed with the supervisor.

## Setup

| Item | Value |
|---|---|
| Checkpoints | SVD-LLM, Surgeon update-only (U) and select-and-update (S), at ρ = 20% and 40%. Surgeon Fisher: N = 6,144 on OPT-125m ([Experiment H](../H_surgeon_quant/SUMMARY.md)), N = 16,384 on OPT-1.3B. |
| Quantization | RTN and GPTQ, 4-bit, as in [Experiment G](../G_svdllm_quant/SUMMARY.md): per-row asymmetric min–max, no grouping, GPTQ on 128 × 2048 C4 tokens. Evaluation on the full WikiText-2 test set. |
| OPT-125m | GTX 1080 Ti on KISLURM, float32. All baselines were rerun on the GPU, so every comparison uses one device. |
| OPT-1.3B | KISLURM CPU nodes, float32. The baselines are the G and H runs, which used the same device and code. |
| Rotation | Haar-random orthogonal matrix per layer, from the QR decomposition of a Gaussian matrix, seeded by (seed, layer index, layer name). Seeds 0, 1, 2. |
| Rotation strength | R = exp(angle · K / √r) with K a random skew-symmetric matrix. Its distance from the identity, ‖R − I‖_F / √(2r), is 0 for no rotation and about 1 for a Haar-random rotation. |

Code: [factor_symmetry.py](factor_symmetry.py) applies the transforms. [../G_svdllm_quant/quant_opt.py](../G_svdllm_quant/quant_opt.py) gained `--factor_scale`, `--factor_beta`, `--rotate_seed` and `--rotate_angle`. All are off by default, so G and H are unaffected, and each result line records them.

Runs: 184 on OPT-125m (steps 0–4 below) and 50 on OPT-1.3B (rotation, β = 0.25 and an FP32 check). All finished without failures.

## Checks

- **The transforms leave FP32 unchanged.** Rotated FP32 perplexity equals the baseline for all 6 OPT-125m checkpoints and for both OPT-1.3B checkpoints tested (17.8285 and 17.4953). The product AB changes by at most 3×10⁻⁷ relative.
- **The stored factors have the expected form.** In SVD-LLM and both Surgeon checkpoints, the off-diagonal of AᵀA is below 5×10⁻⁷ of its diagonal, so A = UΣ^½ and the column norms of A give σ. The β transform depends on this.
- **The scalar changes nothing,** as predicted. OPT-125m SVD-LLM at ρ = 20%:

  | | RTN 4-bit | GPTQ 4-bit |
  |---|---|---|
  | stored factors | 87.21 | 63.94 |
  | a = 4 | 87.21 | 63.94 |
  | a = 3 | 87.21 | 65.49 |

  a = 4 is a power of two, so the result is identical. a = 3 adds floating-point rounding, which RTN absorbs and GPTQ amplifies by 2.4%.
- **GPTQ has a noise floor of about 3%.** Besides the a = 3 case, GPTQ on the GPU gives 63.94 where the VPS CPU gave 62.69 (+2.0%), while RTN and FP32 agree exactly across devices. GPTQ differences of about 3% or less are therefore not resolved.

## Results

### Main comparison

Perplexity after 4-bit quantization. Rotation is the mean of 3 seeds. Percentages are changes against the stored factors.

**OPT-125m**

| Checkpoint | FP32 | RTN 4: stored | β = 0.25 | rotation | GPTQ 4: stored | β = 0.25 | rotation |
|---|---|---|---|---|---|---|---|
| SVD-LLM, ρ 20% | 38.92 | 87.21 | 78.28 (−10%) | **59.68 (−32%)** | 63.94 | 64.75 (+1%) | **49.85 (−22%)** |
| Surgeon (U), ρ 20% | 37.89 | 89.04 | 78.10 (−12%) | **61.15 (−31%)** | 65.40 | 60.66 (−7%) | **49.44 (−24%)** |
| Surgeon (S), ρ 20% | 37.62 | 87.03 | 77.43 (−11%) | **59.81 (−31%)** | 65.34 | 61.04 (−7%) | **50.04 (−23%)** |
| SVD-LLM, ρ 40% | 72.57 | 181.40 | 180.64 (−0%) | **135.23 (−25%)** | 125.68 | 134.94 (+7%) | **96.94 (−23%)** |
| Surgeon (U), ρ 40% | 61.92 | 158.76 | 157.64 (−1%) | **115.75 (−27%)** | 108.63 | 108.33 (−0%) | **85.39 (−21%)** |
| Surgeon (S), ρ 40% | 60.48 | 150.64 | 143.74 (−5%) | **105.94 (−30%)** | 102.33 | 104.18 (+2%) | **82.72 (−19%)** |

**OPT-1.3B**

| Checkpoint | FP32 | RTN 4: stored | β = 0.25 | rotation | GPTQ 4: stored | β = 0.25 | rotation |
|---|---|---|---|---|---|---|---|
| SVD-LLM, ρ 20% | 17.83 | 173.05 | **88.72 (−49%)** | 218.56 (+26%) | 27.58 | 22.99 (−17%) | **21.56 (−22%)** |
| Surgeon (U), ρ 20% | 17.50 | 120.04 | **72.82 (−39%)** | 256.44 (+114%) | 27.18 | 22.61 (−17%) | **22.18 (−18%)** |
| Surgeon (S), ρ 20% | 17.49 | 109.54 | **69.38 (−37%)** | 205.69 (+88%) | 27.64 | 21.76 (−21%) | **21.93 (−21%)** |
| SVD-LLM, ρ 40% | 27.35 | 584.02 | **296.73 (−49%)** | 843.60 (+44%) | 51.19 | 39.32 (−23%) | **34.31 (−33%)** |
| Surgeon (U), ρ 40% | 23.41 | 347.52 | **184.02 (−47%)** | 767.83 (+121%) | 39.11 | 31.48 (−20%) | **30.75 (−21%)** |
| Surgeon (S), ρ 40% | 23.32 | 494.26 | **186.58 (−62%)** | 612.77 (+24%) | 39.04 | 31.40 (−20%) | **30.77 (−21%)** |

<details>
<summary>Rotation results per seed (0 / 1 / 2)</summary>

| Checkpoint | 125m RTN 4 | 125m GPTQ 4 | 1.3B RTN 4 | 1.3B GPTQ 4 |
|---|---|---|---|---|
| SVD-LLM, ρ 20% | 58.94 / 60.58 / 59.51 | 50.07 / 49.63 / 49.85 | 153.15 / 161.71 / 340.81 | 21.60 / 22.16 / 20.93 |
| Surgeon (U), ρ 20% | 60.26 / 61.41 / 61.79 | 49.35 / 48.96 / 50.00 | 123.86 / 178.40 / 467.06 | 22.03 / 22.79 / 21.70 |
| Surgeon (S), ρ 20% | 60.32 / 60.86 / 58.25 | 50.74 / 50.80 / 48.58 | 154.99 / 323.93 / 138.16 | 22.58 / 21.91 / 21.28 |
| SVD-LLM, ρ 40% | 128.42 / 146.65 / 130.62 | 94.84 / 99.48 / 96.50 | 693.92 / 714.68 / 1,122.20 | 33.18 / 34.16 / 35.59 |
| Surgeon (U), ρ 40% | 116.96 / 113.39 / 116.90 | 88.32 / 82.96 / 84.88 | 680.44 / 355.01 / 1,268.06 | 29.09 / 30.80 / 32.36 |
| Surgeon (S), ρ 40% | 106.40 / 106.56 / 104.88 | 82.21 / 84.09 / 81.88 | 752.61 / 483.17 / 602.54 | 30.53 / 31.16 / 30.62 |

The spread between seeds is at most 14% on OPT-125m and 11% on OPT-1.3B with GPTQ, but up to 3.8× on OPT-1.3B with RTN.

</details>

### Quantization penalty

Perplexity increase from 4-bit quantization, relative to the same checkpoint in FP32. Each cell is stored factors / β = 0.25 / rotation.

| Model | Checkpoint | RTN 4-bit | GPTQ 4-bit |
|---|---|---|---|
| OPT-125m | SVD-LLM, ρ 20% | +124% / +101% / +53% | +64% / +66% / +28% |
| | Surgeon (U), ρ 20% | +135% / +106% / +61% | +73% / +60% / +30% |
| | Surgeon (S), ρ 20% | +131% / +106% / +59% | +74% / +62% / +33% |
| | SVD-LLM, ρ 40% | +150% / +149% / +86% | +73% / +86% / +34% |
| | Surgeon (U), ρ 40% | +156% / +155% / +87% | +75% / +75% / +38% |
| | Surgeon (S), ρ 40% | +149% / +138% / +75% | +69% / +72% / +37% |
| OPT-1.3B | SVD-LLM, ρ 20% | +871% / +398% / +1,126% | +55% / +29% / +21% |
| | Surgeon (U), ρ 20% | +586% / +316% / +1,366% | +55% / +29% / +27% |
| | Surgeon (S), ρ 20% | +526% / +297% / +1,076% | +58% / +24% / +25% |
| | SVD-LLM, ρ 40% | +2,035% / +985% / +2,985% | +87% / +44% / +25% |
| | Surgeon (U), ρ 40% | +1,384% / +686% / +3,180% | +67% / +34% / +31% |
| | Surgeon (S), ρ 40% | +2,019% / +700% / +2,527% | +67% / +35% / +32% |

### Split β (OPT-125m)

Perplexity for A = UΣ^β, B = Σ^(1−β)V^T. The stored factors use β = 0.5.

| Quantizer | Checkpoint | β = 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|---|
| RTN 4 | SVD-LLM, ρ 20% | 191.06 | 78.28 | 87.21 | 152.93 | 1,330.17 |
| | Surgeon (U), ρ 20% | 192.32 | 78.10 | 89.04 | 148.99 | 1,454.94 |
| | Surgeon (S), ρ 20% | 192.85 | 77.43 | 87.03 | 146.18 | 1,436.27 |
| | SVD-LLM, ρ 40% | 347.24 | 180.64 | 181.40 | 267.61 | 1,472.37 |
| | Surgeon (U), ρ 40% | 324.78 | 157.64 | 158.76 | 241.83 | 1,398.27 |
| | Surgeon (S), ρ 40% | 305.47 | 143.74 | 150.64 | 220.46 | 1,295.26 |
| GPTQ 4 | SVD-LLM, ρ 20% | 101.01 | 64.75 | 63.94 | 96.11 | 819.08 |
| | Surgeon (U), ρ 20% | 97.96 | 60.66 | 65.40 | 106.89 | 845.11 |
| | Surgeon (S), ρ 20% | 93.81 | 61.04 | 65.34 | 97.64 | 864.94 |
| | SVD-LLM, ρ 40% | 362.85 | 134.94 | 125.68 | 158.61 | 894.99 |
| | Surgeon (U), ρ 40% | 383.99 | 108.33 | 108.63 | 155.56 | 868.12 |
| | Surgeon (S), ρ 40% | 228.97 | 104.18 | 102.33 | 140.84 | 853.85 |

### Rotation strength (OPT-125m)

Mean of 3 seeds. The column headers give each rotation's distance from the identity in brackets.

| Quantizer | Checkpoint | none (0) | angle 0.5 (0.35) | angle 1 (0.65) | angle 2 (1.02) | full random (1.00) |
|---|---|---|---|---|---|---|
| RTN 4 | SVD-LLM, ρ 20% | 87.21 | 90.82 | 64.81 | 61.81 | 59.68 |
| | Surgeon (S), ρ 20% | 87.03 | 88.35 | 66.47 | 62.00 | 59.81 |
| | SVD-LLM, ρ 40% | 181.40 | 176.85 | 148.41 | 123.73 | 135.23 |
| | Surgeon (S), ρ 40% | 150.64 | 156.72 | 115.75 | 107.78 | 105.94 |
| GPTQ 4 | SVD-LLM, ρ 20% | 63.94 | 66.25 | 51.14 | 48.69 | 49.85 |
| | Surgeon (S), ρ 20% | 65.34 | 62.85 | 51.06 | 48.64 | 50.04 |
| | SVD-LLM, ρ 40% | 125.68 | 128.65 | 107.46 | 94.78 | 96.94 |
| | Surgeon (S), ρ 40% | 102.33 | 105.32 | 89.25 | 82.23 | 82.72 |

### Plots

- [plots/I1_transforms.png](plots/I1_transforms.png) is the main figure: stored factors, β = 0.25 and rotation for both models and both quantizers, with each checkpoint's FP32 perplexity dashed.
- [plots/I2_beta_sweep_125m.png](plots/I2_beta_sweep_125m.png) plots perplexity against β on OPT-125m.
- [plots/I3_rotation_strength_125m.png](plots/I3_rotation_strength_125m.png) plots perplexity against the distance of the rotation from the identity on OPT-125m.

## Findings

**Answer to question (2).** A symmetry of the factorization can roughly halve the 4-bit quantization damage, but the scalar operation in the notes does nothing. Which operation works depends on the quantizer and the model.

- **A single scalar a changes nothing.** Per-row grids absorb it exactly. Any change in the result comes from floating-point rounding.
- **Rotation works with GPTQ on both models.** It lowers perplexity by 18–33% and cuts the penalty from +55–87% to +21–38%, for SVD-LLM and Surgeon alike.
- **Rotation does not carry over to RTN on OPT-1.3B.** On OPT-125m it helps RTN by 25–32%. On OPT-1.3B it makes RTN worse by 24–121% on average, and the result varies up to 3.8× between seeds. The cause is not known. One untested guess: rotation mixes rows of B whose scales √σₖ differ more on the larger model, and RTN cannot correct the resulting rounding error the way GPTQ can.
- **The split β = 0.25 is the robust choice for RTN.** On OPT-1.3B it cuts RTN perplexity by 37–62% and GPTQ perplexity by 17–23%. On OPT-125m it helps RTN by 0–12% and changes GPTQ by −7% to +7%. The β curve is U-shaped with its minimum between 0.25 and 0.5. Putting all of Σ into A (β = 1) is 7–17 times worse than the stored split.
- **A rotation has to mix the factors strongly to help.** At distance 0.35 it changes nothing. Most of the gain comes between distances 0.35 and 1, and rotating further than a full random rotation adds nothing.
- **Neither operation removes Surgeon's extra sensitivity specifically.** Both help SVD-LLM and Surgeon by similar amounts. After rotation with GPTQ, Surgeon still loses slightly more than SVD-LLM relative to its own FP32: +25–32% against +21–25% on OPT-1.3B. On OPT-1.3B at ρ = 40%, Surgeon's GPTQ penalty was lower than SVD-LLM's before rotation (+67% against +87%) and slightly higher after it (+31–32% against +25%).
- **Surgeon's absolute advantage survives at ρ = 40% only.** With GPTQ and rotation, Surgeon is 10–15% better than SVD-LLM at ρ = 40% on both models. At ρ = 20% the two are within ±3%, inside the GPTQ noise floor.

## Caveats

- **One checkpoint seed and one GPTQ calibration seed.** Rotation has 3 seeds; β has no random part.
- **Two ratios only:** ρ = 20% and 40%. Higher ratios were left out because their FP32 starting points differ too much for quantization penalties to be compared fairly.
- **4-bit only, per-row grids, no grouping.** Group-wise quantization might change the picture, since rotation and β act within rows.
- **RTN 4-bit leaves every compressed OPT-1.3B model far worse than FP32,** so the RTN comparison there is between badly broken models.
- **The rotation interpretation is an assumption.** See [Idea](#idea).

## Next

1. **Combine β = 0.25 with rotation** on both models. With less scale in B, mixing its rows may cost less.
2. **Find out why rotation hurts RTN on OPT-1.3B.** Measure each layer's quantization error before and after rotation, separately for A and B, and compare the singular-value spread between the two models.
3. **Choose M per layer from calibration data,** for example the β or rotation seed that minimizes each layer's output error, instead of one global setting.
4. **Confirm with the supervisor** which rotation was meant.

## Files and reproduction

- Raw results: [../results/I/](../results/I/) has the 184 OPT-125m runs and [../results/I13b/](../results/I13b/) the 50 OPT-1.3B runs. There is one file per run, named by its run id (for example `s3_svd_llm_r0.8_rtn4_rot0.jsonl`), with one JSON line in the format of `quant_opt.py`, plus `factor_scale`, `factor_beta`, `rotate_seed`, `rotate_angle` and `symmetry_stats`.
- Job scripts: [run_i.sbatch](run_i.sbatch) for OPT-125m (steps 0–4, 2 GPUs) and [run_i_13b.sbatch](run_i_13b.sbatch) for OPT-1.3B (CPU nodes). Both skip runs whose result file exists, so resubmitting resumes. Paths come from [../opt13b_cluster/env.sh](../opt13b_cluster/env.sh).
- Plots: `../../.venv/bin/python plot_i.py` ([plot_i.py](plot_i.py)).

```bash
# on KISLURM
cd /work/dlc2workfs3/dangh-svd/scripts/I_factor_symmetry
sbatch run_i.sbatch       # OPT-125m checkpoints in $W/ckpt125m/
sbatch run_i_13b.sbatch   # OPT-1.3B checkpoints from Experiments G and H
```

Runtime: OPT-125m took about 3 hours on 2 GTX 1080 Ti, 1 h 38 min for steps 0–3 and 1 h 13 min for step 4. OPT-1.3B took 6 CPU tasks of 4.4–5.4 hours each, 4 at a time, about 10 hours of wall-clock time.
