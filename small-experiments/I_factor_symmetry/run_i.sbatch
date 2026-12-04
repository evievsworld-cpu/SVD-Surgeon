#!/bin/bash
# Experiment I (question 2): does a symmetry of the factorization, W = (AM)(M^-1 B),
# change how much 4-bit quantization hurts? OPT-125m, rho = 20% and 40%,
# checkpoints SVD-LLM, Surgeon (U) and Surgeon (S) (N = 6144, Fisher seed 4),
# RTN and GPTQ 4-bit. Transforms in factor_symmetry.py via quant_opt.py.
#
#   step 0  scale a = 4 and 3 (expected: no change)        svd_llm r0.8, RTN + GPTQ
#   step 1  baselines on GPU (FP32, RTN 4, GPTQ 4)          6 checkpoints
#   step 2  beta in {0, 0.25, 0.75, 1} (stored split 0.5)   6 checkpoints x RTN/GPTQ
#   step 3  random rotation, seeds 0-2                      6 checkpoints x RTN/GPTQ
#           plus FP32 with rotation seed 0 (should equal the FP32 baseline)
#
# Each run writes its own results file, results/I/<run id>.jsonl, and is skipped
# if that file exists, so resubmitting resumes. Runs are split over the array
# tasks by line number; %2 respects the 2-GPU limit.
#SBATCH -p gki_gpu-1080ti
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH -J exp-i
#SBATCH --array=0-1%2
#SBATCH -o /work/dlc2workfs3/dangh-svd/logs/%x-%A_%a.out
set -uo pipefail
source /work/dlc2workfs3/dangh-svd/scripts/opt13b_cluster/env.sh
MODEL=facebook/opt-125m
CK=$W/ckpt125m
OUT=$W/results/I
mkdir -p "$OUT"
NTASKS=2

declare -A CKPT=(
  [svd_llm_r0.8]=facebook_opt_125m_wikitext2_svd_llm_r0.8_seed3.pt
  [svd_llm_r0.6]=facebook_opt_125m_wikitext2_svd_llm_r0.6_seed3.pt
  [surgeon_upd_r0.8]=facebook_opt_125m_wikitext2_svd_surgeon_selFalse_r0.8_sc1_d1e-05_hd1_a0.3_seed3.pt
  [surgeon_upd_r0.6]=facebook_opt_125m_wikitext2_svd_surgeon_selFalse_r0.6_sc1_d1e-05_hd1_a0.3_seed3.pt
  [surgeon_sel_r0.8]=facebook_opt_125m_wikitext2_svd_surgeon_selTrue_r0.8_sc1_d1e-05_hd1_a0.3_seed3.pt
  [surgeon_sel_r0.6]=facebook_opt_125m_wikitext2_svd_surgeon_selTrue_r0.6_sc1_d1e-05_hd1_a0.3_seed3.pt
)
KEYS=(svd_llm_r0.8 surgeon_upd_r0.8 surgeon_sel_r0.8 svd_llm_r0.6 surgeon_upd_r0.6 surgeon_sel_r0.6)

# run list: "<run id>|<checkpoint key>|<quant> <wbits>|<transform args>"
RUNS=()
# a = 4 is a power of two, so the identity is exact in floating point; a = 3 adds
# rounding, which can move a few values to a neighbouring grid point.
for a in 4 3; do for q in "rtn 4" "gptq 4"; do
  set -- $q; RUNS+=("s0_svd_llm_r0.8_$1$2_scale$a|svd_llm_r0.8|$q|--factor_scale $a"); done; done
for k in "${KEYS[@]}"; do for q in "none 32" "rtn 4" "gptq 4"; do
  set -- $q; RUNS+=("s1_${k}_$1$2|$k|$q|"); done; done
for b in 0 0.25 0.75 1; do for k in "${KEYS[@]}"; do for q in "rtn 4" "gptq 4"; do
  set -- $q; RUNS+=("s2_${k}_$1$2_beta$b|$k|$q|--factor_beta $b"); done; done; done
for k in "${KEYS[@]}"; do RUNS+=("s3_${k}_none32_rot0|$k|none 32|--rotate_seed 0"); done
for s in 0 1 2; do for k in "${KEYS[@]}"; do for q in "rtn 4" "gptq 4"; do
  set -- $q; RUNS+=("s3_${k}_$1$2_rot$s|$k|$q|--rotate_seed $s"); done; done; done

# step 4: rotation strength. partial_rotation() with angle 0.5 / 1 / 2 (distance from
# the identity about 0.35 / 0.65 / 1.0; a full random rotation is 1.0), 3 seeds,
# SVD-LLM and Surgeon (S) at both ratios. Added after steps 0-3; resubmitting the
# array runs only these.
for ang in 0.5 1 2; do for s in 0 1 2; do
  for k in svd_llm_r0.8 surgeon_sel_r0.8 svd_llm_r0.6 surgeon_sel_r0.6; do for q in "rtn 4" "gptq 4"; do
    set -- $q; RUNS+=("s4_${k}_$1$2_ang${ang}_rot$s|$k|$q|--rotate_seed $s --rotate_angle $ang"); done; done
done; done

echo "task $SLURM_ARRAY_TASK_ID of $NTASKS, ${#RUNS[@]} runs in total"
for idx in "${!RUNS[@]}"; do
  [ $(( idx % NTASKS )) -eq "$SLURM_ARRAY_TASK_ID" ] || continue
  IFS='|' read -r id key qb targs <<< "${RUNS[$idx]}"
  res=$OUT/$id.jsonl
  [ -s "$res" ] && { echo "skip $id (done)"; continue; }
  set -- $qb
  base=${key%_r0.*}; r=${key##*_r}
  fargs=""; [ "$base" != svd_llm ] && fargs="--fisher_nsamples 6144 --fisher_seed $FSEED"
  s=$(date +%s)
  # shellcheck disable=SC2086
  $PY $G/quant_opt.py --model $MODEL --model_path "$CK/${CKPT[$key]}" --ratio_kept $r \
      --quant $1 --wbits $2 --device cuda --base $base $fargs $targs --results "$res.tmp" \
    && mv "$res.tmp" "$res" \
    && echo "$id ok in $(( $(date +%s) - s ))s: $(grep -o '"ppl": [0-9.e+]*' "$res")" \
    || { rm -f "$res.tmp"; echo "$id FAILED"; }
done
echo "task $SLURM_ARRAY_TASK_ID finished"
