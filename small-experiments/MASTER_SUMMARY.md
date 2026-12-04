# Small experiments: master summary

Index of experiments A–I on SVD-Surgeon ([paper](../relevant_papers/2606.23568.pdf)). Each experiment's SUMMARY.md has the full tables, caveats and reproduction steps. Perplexity is on the WikiText-2 test set; ρ is the share of parameters removed; U and S are Surgeon's update-only and select-and-update variants.

## The supervisor's questions

**(1) Does OBS compensation make low-rank models more or less robust to quantization, and does RTN differ from GPTQ?** Experiments [G](G_svdllm_quant/SUMMARY.md) and [H](H_surgeon_quant/SUMMARY.md).

- **8-bit costs nothing:** within 4% of FP32 for every checkpoint on both models.
- **4-bit, relative to each checkpoint's own FP32:** on OPT-125m, Surgeon is mostly more sensitive than SVD-LLM. On OPT-1.3B (N = 16,384) it is about equally sensitive with GPTQ at ρ = 20% (+55–58% against +55%) and less sensitive at 40–60%. With RTN it is less sensitive at ρ = 20–40% and more at 60%.
- **In absolute perplexity,** Surgeon's FP32 gain survives GPTQ 4-bit at ρ ≥ 40%: 18–68% better than SVD-LLM. At ρ = 20% it disappears, within ±3% of SVD-LLM, which is inside GPTQ's noise.
- **RTN 4-bit breaks compressed OPT-1.3B:** +526% to +2,954% over FP32 at ρ = 20–60%. GPTQ keeps it to +55% to +123%.

**(2) Can a symmetry W = (AM)(M⁻¹B) reduce that sensitivity?** Experiment [I](I_factor_symmetry/SUMMARY.md).

- **A scalar a, as in the notes, does nothing.** Per-row quantization grids absorb it exactly.
- **A random rotation (AR)(RᵀB) works with GPTQ:** 18–33% lower perplexity on both models, about half the penalty. With RTN it helps OPT-125m (−25% to −32%) but hurts OPT-1.3B (+24% to +121%, varying strongly with the seed).
- **Splitting the singular values as A = UΣ^0.25, B = Σ^0.75Vᵀ** cuts OPT-1.3B perplexity by 37–62% with RTN and 17–23% with GPTQ. On OPT-125m the effect is small.
- **Neither removes Surgeon's extra sensitivity.** Both help SVD-LLM and Surgeon by similar amounts.

## Experiments

| | Question | Setup | Result |
|---|---|---|---|
| [A](A_lmhead/SUMMARY.md) | Surgeon vs plain SVD, all 73 linear layers | OPT-125m, plain SVD, 128-sample Fisher, 20 test windows | S 8–19% better than plain SVD. The full step (λ = 1) is always worse. |
| [B](B_skiplmhead/SUMMARY.md) | Same, `lm_head` kept dense | as A | Same pattern, S 8–22% better. |
| [C](C_damp1e-2/SUMMARY.md) | Stronger damping (1e-2) in the update | as B, ρ = 20% | Reduces λ = 1's overshoot without removing it. Best result 1.3% worse. |
| [D](D_full_eval/SUMMARY.md) | Do A–C hold on the full test set? | as B, full test set | Yes. S 7–21% better. |
| [E](E_fisher_size/SUMMARY.md) | More Fisher samples (32–1,024) | as B, ρ = 20% | No steady gain: 512 samples is worse than 128. λ = 1 still worse. |
| [F](F_seeds/SUMMARY.md) | 5 Fisher seeds | as B, ρ = 20% | S wins on all 5 (−14% to −23%). U alone is not reliable. |
| [G](G_svdllm_quant/SUMMARY.md) | SVD-LLM, then RTN / GPTQ | OPT-125m and 1.3B | Matches the GPTQ paper and the SVD-Surgeon paper (17.83 against 17.82). Low-rank models are far more fragile under 4-bit than dense ones. |
| [H](H_surgeon_quant/SUMMARY.md) | Surgeon on SVD-LLM, then RTN / GPTQ | OPT-125m (N = 6,144); 1.3B (N = 6,144 and 16,384) | 1.3B at N = 16,384 reproduces the paper's FP32 gains within 0.3 percentage points (17.50 at ρ = 20%). On OPT-125m, N = 512 fails (5,043 against 38.9). |
| [I](I_factor_symmetry/SUMMARY.md) | Symmetries of the factorization | OPT-125m and 1.3B, ρ = 20–40% | See question (2). |

**A–F are not the paper's setup.** They use plain SVD as the base, which is far weaker than the paper's SVD-LLM (682.8 against 38.9 at ρ = 20% on OPT-125m), and a 128-sample Fisher instead of 16,384. Their finding that λ = 1 hurts does not hold on SVD-LLM with a large Fisher (H). G–I follow the paper's setup.

## Open points

- **One seed** for checkpoints, whitening and GPTQ calibration. GPTQ moves by about 3% from rounding alone, so differences of a few percent at ρ = 20% are not resolved.
- **The rotation in (2) is assumed to act inside the factorization;** not yet confirmed with the supervisor.
- **Why rotation hurts RTN on OPT-1.3B** is unknown, and β = 0.25 combined with rotation is untested.

## Layout

- `results/` holds raw results, one JSON line per run. `plots/` and each experiment's `plots/` hold the figures; [plot_style.py](plot_style.py) sets the shared encoding.
- [opt13b_cluster/](opt13b_cluster/) holds the KISLURM job scripts for OPT-1.3B.
