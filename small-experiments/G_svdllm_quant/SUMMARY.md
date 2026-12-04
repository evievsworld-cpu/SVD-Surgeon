# Experiment G: SVD-LLM, then RTN and GPTQ quantization

## Question

This is the first step toward the supervisor's question (1): does OBS compensation make low-rank compressed models more or less robust to quantization, and does the answer differ between RTN and GPTQ?

This experiment covers the baseline half: how much does quantization hurt an **SVD-LLM** compressed model, compared with the uncompressed model? The Surgeon-on-SVD-LLM half is [Experiment H](../H_surgeon_quant/SUMMARY.md). OPT-125m results come first; [OPT-1.3B](#opt-13b-kislurm) follows below.

## Setup

| Item | Value |
|---|---|
| Model | `facebook/opt-125m`, float32, CPU |
| Low-rank method | SVD-LLM (truncation-aware whitening), from the authors' fork [`mahmoud-safari/SVD-LLM`](https://github.com/mahmoud-safari/SVD-LLM/tree/svd_surgeon) at commit `8941437` |
| Compression ratio ρ | 0 (uncompressed), 20, 40, 60, 80% of parameters removed per layer. In the code, `--ratio` is the fraction kept, so ρ = 20% is `--ratio 0.8`. |
| Whitening calibration | 256 WikiText-2 train samples of 2048 tokens, seed 3 (the paper's N_cal) |
| Quantization | RTN and GPTQ, 4-bit and 8-bit, weights only |
| Quantized layers | every `nn.Linear` inside the 12 decoder blocks, including both SVD factors (144 matrices for SVD-LLM, 72 for the dense model). Embeddings and `lm_head` stay in full precision. |
| Quantization grid | per-row asymmetric min-max, no grouping (the GPTQ paper's setup) |
| GPTQ calibration | 128 C4 segments of 2048 tokens, seed 0, 1% dampening, blocks quantized one after another |
| Evaluation | perplexity on the full WikiText-2 test set (140 windows of 2048 tokens), batch size 1 |

The fork's SVD-LLM code matches the original paper repo (`AIoT-MLSys-Lab/SVD-LLM`). The whitening and truncation functions are identical apart from formatting, and the OPT layer and GPTQ code are byte-identical.

### Changes needed to run on this VPS

None of these change the method. All three scripts are in this folder.

- **[run_fork_cpu.py](run_fork_cpu.py)** runs the fork's `SVDSurgeon.py` unchanged, but loads the model in float32. The fork loads FP16, and torch 2.1.2 has no FP16 LayerNorm on CPU.
- **[profile_whitening.py](profile_whitening.py)** replaces the fork's whitening statistics step. The fork keeps all 256 samples' activations and attention masks in memory at once, about 7 GB, which crashed this VPS. This version processes one sample at a time and uses the fork's own calibration sampler. On 8 samples it matches the fork's output to a relative difference of 8×10⁻⁹. The fork's compression and evaluation code then run unchanged on the saved statistics.
- **[quant_opt.py](quant_opt.py)** applies RTN and GPTQ to OPT. The fork's GPTQ script only supports LLaMA. This driver reuses the fork's unchanged GPTQ core and evaluator and adds only the OPT layer handling.

The fork's code needs older libraries than experiments A–F, so it runs in its own venv: Python 3.10, torch 2.1.2+cpu, transformers 4.35.2, datasets 2.16.1.

## Checks

- **The uncompressed model matches the GPTQ paper:** 27.66 here against 27.65 there.
- **Uncompressed RTN 4-bit is 37.28 here and 37.28 in the GPTQ paper.** GPTQ 4-bit is 30.98 here and 31.12 there. The small GPTQ difference fits a different C4 calibration draw.
- **The quantization driver evaluates the same way as the fork:** its unquantized runs reproduce the fork's own step-4 perplexities exactly.

## Results

Perplexity on the full WikiText-2 test set. Lower is better.

| ρ (removed) | FP32 | RTN 8-bit | GPTQ 8-bit | RTN 4-bit | GPTQ 4-bit |
|---|---|---|---|---|---|
| 0% (uncompressed) | 27.66 | 27.66 | 27.76 | 37.28 | 30.98 |
| 20% | 38.92 | 38.93 | 38.90 | 87.21 | 62.69 |
| 40% | 72.56 | 72.36 | 72.38 | 181.40 | 123.65 |
| 60% | 293.78 | 290.32 | 290.55 | 643.04 | 643.26 |
| 80% | 1,857.87 | 1,798.20 | 1,835.57 | 2,056.52 | 2,048.83 |

How much 4-bit quantization raises perplexity, relative to FP32 at the same ρ:

| ρ | RTN 4-bit | GPTQ 4-bit |
|---|---|---|
| 0% | +34.8% | +12.0% |
| 20% | +124.1% | +61.1% |
| 40% | +150.0% | +70.4% |
| 60% | +118.9% | +119.0% |
| 80% | +10.7% | +10.3% |

Plots:
- [plots/G1.1_ppl_vs_ratio.png](plots/G1.1_ppl_vs_ratio.png) shows perplexity against ρ. It uses the same encoding and axes as [Experiment D](../plots/0_lines.1.png) and [Experiment H](../H_surgeon_quant/plots/H3.1_ppl_lines.png), set in [../plot_style.py](../plot_style.py). The 8-bit lines lie under FP32.
- [plots/G2_quant_penalty.png](plots/G2_quant_penalty.png) shows the increase from quantization.
- [plots/G1_ppl_vs_ratio.png](plots/G1_ppl_vs_ratio.png) is the earlier version of G1.1, with its own colours.

## Findings

- **8-bit quantization costs nothing** at any ρ, with RTN or GPTQ. All 8-bit results are within 3.5% of FP32. At ρ = 60–80% they are 1–3% *below* FP32, which is most likely noise, not a real gain.
- **Low-rank compression makes the model more fragile under 4-bit quantization.** RTN 4-bit adds 35% to the uncompressed model's perplexity, but 124% at ρ = 20% and 150% at ρ = 40%.
- **GPTQ recovers about half of that damage at ρ = 20–40%,** cutting the increase from 124% to 61% and from 150% to 70%. At ρ = 60% and above, GPTQ and RTN give the same result.
- **The small increase at ρ = 80% is not robustness.** The FP32 model is already at 1,858, so quantization has little left to destroy.
- **For this model, quantization is far more memory-efficient than low-rank compression.** Uncompressed GPTQ 4-bit stores decoder weights in about 25% of their FP16 size and reaches 30.98. SVD-LLM at ρ = 80% stores 20% of them in FP16 and reaches 1,858. Combining the two, ρ = 20% plus GPTQ 4-bit, gives 62.69 at about 20% of FP16 size, which is still worse than uncompressed GPTQ 4-bit at a similar size.

## OPT-1.3B (KISLURM)

Same method, settings and quantization grid as above, on `facebook/opt-1.3b`, run on the Freiburg KI cluster.

### What differs from the OPT-125m run

- **Whitening statistics:** forward passes on a GTX 1080 Ti, with the sums and Cholesky factors kept on the CPU. Same 256 seed-3 samples. [profile_whitening.py](profile_whitening.py) gained a `--device` option for this; the default is still `cpu`.
- **Compression and all evaluations:** cluster CPU nodes, float32, as on the VPS. GPTQ took 28–43 minutes per run.
- **Environment:** the fork's venv rebuilt with torch 2.1.2+cu121 instead of +cpu, all other packages unchanged. No internet on the cluster, so WikiText-2 and C4 are read from local copies of the same files ([offline_data.py](offline_data.py)).
- Job scripts: [../opt13b_cluster/](../opt13b_cluster/), with paths in [env.sh](../opt13b_cluster/env.sh). This experiment is [04_g_svdllm_cpu.sbatch](../opt13b_cluster/04_g_svdllm_cpu.sbatch).

### Checks

- **Uncompressed:** 14.62 here, 14.63 in the GPTQ paper (its Table 3, FP16).
- **Uncompressed RTN 4-bit:** 48.20 here, 48.17 in the GPTQ paper. GPTQ 4-bit is 15.70 here and 15.47 there, the same kind of gap as on OPT-125m, which fits a different C4 calibration draw.
- **SVD-LLM at ρ = 20%:** 17.83 here, 17.82 in the SVD-Surgeon paper.

### Results

Perplexity on the full WikiText-2 test set. Lower is better.

| ρ (removed) | FP32 | RTN 8-bit | GPTQ 8-bit | RTN 4-bit | GPTQ 4-bit |
|---|---|---|---|---|---|
| 0% (uncompressed) | 14.62 | 14.68 | 14.65 | 48.20 | 15.70 |
| 20% | 17.83 | 17.81 | 17.85 | 173.05 | 27.58 |
| 40% | 27.35 | 27.32 | 27.28 | 584.02 | 51.19 |
| 60% | 142.25 | 142.02 | 140.87 | 2,174.32 | 317.70 |
| 80% | 4,227.60 | 4,145.74 | 4,262.82 | 7,807.59 | 4,380.08 |

How much 4-bit quantization raises perplexity, relative to FP32 at the same ρ (OPT-125m in brackets):

| ρ | RTN 4-bit | GPTQ 4-bit |
|---|---|---|
| 0% | +229.6% (+34.8%) | +7.4% (+12.0%) |
| 20% | +870.7% (+124.1%) | +54.7% (+61.1%) |
| 40% | +2,035.4% (+150.0%) | +87.2% (+70.4%) |
| 60% | +1,428.5% (+118.9%) | +123.3% (+119.0%) |
| 80% | +84.7% (+10.7%) | +3.6% (+10.3%) |

Plot: [plots/G1.1_13b_ppl_vs_ratio.png](plots/G1.1_13b_ppl_vs_ratio.png), in the shared encoding but with a wider y range (10–10,000). Made by [../opt13b_cluster/plot_13b.py](../opt13b_cluster/plot_13b.py).

### Findings on OPT-1.3B

- **8-bit costs nothing:** within 1% of FP32 at ρ ≤ 60% and within 2% at 80%.
- **RTN 4-bit breaks the compressed 1.3B model.** It already adds 230% to the uncompressed model, but 871% at ρ = 20% and 2,035% at 40%. On OPT-125m the same steps were 35%, 124% and 150%.
- **GPTQ removes almost all of that damage:** +55% at ρ = 20% and +87% at 40%, close to the OPT-125m values. The gap between RTN and GPTQ is about ten times larger than on OPT-125m.
- **Quantization alone still beats low-rank compression for memory.** Uncompressed GPTQ 4-bit (15.70) is better than SVD-LLM at ρ = 20% without any quantization (17.83).
- **The small increases at ρ = 80% are not robustness,** for the same reason as on OPT-125m: the FP32 model is already at 4,228.

## Notes

- **In blocks 0–7, the `fc2` input statistics were not positive definite.** The fork's standard fallback was applied: a small diagonal shift. `fc2` reads the output of a ReLU, so many of its inputs are exactly zero. The authors' code would take the same path.
- **One model, one whitening seed, one GPTQ calibration seed.** The paper reports SVD-LLM as deterministic for fixed calibration data, but GPTQ results vary with the calibration draw.
- **OPT-1.3B doesn't fit on the VPS** (float32 weights about 5.2 GB, about 5 GB free), so it ran on KISLURM; see [OPT-1.3B](#opt-13b-kislurm) above.

## Next

1. Done: Surgeon on SVD-LLM, in [Experiment H](../H_surgeon_quant/SUMMARY.md).
2. Done: OPT-1.3B, above.
3. Done: **Question (2),** symmetries of the factorization before quantization, in [Experiment I](../I_factor_symmetry/SUMMARY.md).

## Files and reproduction

- Raw results: [../results/G_svdllm_quant.jsonl](../results/G_svdllm_quant.jsonl), 25 lines. Each records ρ, base, quantization method, bits, perplexity, calibration settings, fork commit, torch version and timestamp.
- Checkpoints, whitening statistics and logs are in `/root/Desktop/master-thesis/SVD-LLM/checkpoints/` and `.../SVD-LLM/logs/`, outside this repo. The checkpoints and statistics take about 2.5 GB.
- Plots: `../../.venv/bin/python plot_g.py`

```bash
cd /root/Desktop/master-thesis/SVD-LLM
G=/root/Desktop/master-thesis/SVD-Surgeon/small-experiments/G_svdllm_quant
CAP="systemd-run --scope --quiet -p MemoryMax=5G -p MemorySwapMax=0"
PROF=./checkpoints/facebook_opt_125m_profiling_wikitext2_256_3.pt
BASE="--model facebook/opt-125m --dataset wikitext2 --seed 3 --model_seq_len 2048 --DEV cpu --save_path ./checkpoints"

# 1. whitening statistics (256 samples, ~17 min)
$CAP .venv/bin/python $G/profile_whitening.py --nsamples 256 --out $PROF
# 2. SVD-LLM compression and FP32 evaluation (~6 min per ratio)
for r in 0.8 0.6 0.4 0.2; do
  $CAP .venv/bin/python $G/run_fork_cpu.py $BASE --step 1 --ratio $r --profiling_mat_path $PROF
  $CAP .venv/bin/python $G/run_fork_cpu.py $BASE --step 4 --ratio $r --model_path svd_llm --eval_batch_size 1
done
# 3. quantization grid (RTN ~6 min, GPTQ ~12-17 min per run)
for r in 0.8 0.6 0.4 0.2; do for q in "rtn 4" "gptq 4" "rtn 8" "gptq 8" "none 32"; do set -- $q
  $CAP .venv/bin/python $G/quant_opt.py --model_path ./checkpoints/facebook_opt_125m_wikitext2_svd_llm_r${r}_seed3.pt \
      --ratio_kept $r --quant $1 --wbits $2
done; done
# uncompressed model: --model_path original --ratio_kept 1.0
```

Runtime: about 5.5 hours in total on 6 CPU cores.
