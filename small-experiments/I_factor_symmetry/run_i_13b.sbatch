#!/bin/bash
# Experiment I on OPT-1.3B, reduced grid: the two transforms that mattered on
# OPT-125m. rho = 20% and 40%, SVD-LLM and Surgeon (U) / (S) at N = 16384,
# RTN and GPTQ 4-bit, on CPU nodes (float32), like the G and H 1.3B runs, so
# the G/H results serve as baselines (same device, same code path).
#
#   rotation   full random rotation, seeds 0-2        36 runs
#   beta 0.25  singular-value split A = U S^0.25        12 runs
#   FP32 check rotation seed 0 without quantization    2 runs (should equal FP32)
#
# Submitted by hand (sbatch run_i_13b.sbatch); no other script calls it.
# One results file per run in results/I13b/<run id>.jsonl, one JSON line with
# quant_opt.py's fields; skipped if present, so resubmitting resumes.
# CPU partition: uses no GPU slot.
#SBATCH -p gki_cpu-cascadelake
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH -J exp-i13b
#SBATCH --array=0-5%4
#SBATCH -o /work/dlc2workfs3/dangh-svd/logs/%x-%A_%a.out
set -uo pipefail
source /work/dlc2workfs3/dangh-svd/scripts/opt13b_cluster/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
OUT=$W/results/I13b
mkdir -p "$OUT"
NTASKS=6
SUFFIX=_sc1_d1e-05_hd1_a0.3_seed3.pt

declare -A CKPT=(
  [svd_llm_r0.8]=$CK/svdllm/facebook_opt_1.3b_wikitext2_svd_llm_r0.8_seed3.pt
  [svd_llm_r0.6]=$CK/svdllm/facebook_opt_1.3b_wikitext2_svd_llm_r0.6_seed3.pt
  [surgeon_upd_r0.8]=$CK/surgeon_N16384/facebook_opt_1.3b_wikitext2_svd_surgeon_selFalse_r0.8$SUFFIX
  [surgeon_upd_r0.6]=$CK/surgeon_N16384/facebook_opt_1.3b_wikitext2_svd_surgeon_selFalse_r0.6$SUFFIX
  [surgeon_sel_r0.8]=$CK/surgeon_N16384/facebook_opt_1.3b_wikitext2_svd_surgeon_selTrue_r0.8$SUFFIX
  [surgeon_sel_r0.6]=$CK/surgeon_N16384/facebook_opt_1.3b_wikitext2_svd_surgeon_selTrue_r0.6$SUFFIX
)
KEYS=(svd_llm_r0.8 surgeon_upd_r0.8 surgeon_sel_r0.8 svd_llm_r0.6 surgeon_upd_r0.6 surgeon_sel_r0.6)

RUNS=()
# RTN first in each group: cheaper, so early results arrive sooner
for s in 0 1 2; do for q in "rtn 4" "gptq 4"; do for k in "${KEYS[@]}"; do
  set -- $q; RUNS+=("rot_${k}_$1$2_rot$s|$k|$q|--rotate_seed $s"); done; done; done
for q in "rtn 4" "gptq 4"; do for k in "${KEYS[@]}"; do
  set -- $q; RUNS+=("beta_${k}_$1$2_beta0.25|$k|$q|--factor_beta 0.25"); done; done
for k in svd_llm_r0.8 surgeon_upd_r0.8; do RUNS+=("fp32rot_${k}_none32_rot0|$k|none 32|--rotate_seed 0"); done

echo "task $SLURM_ARRAY_TASK_ID of $NTASKS, ${#RUNS[@]} runs in total"
for idx in "${!RUNS[@]}"; do
  [ $(( idx % NTASKS )) -eq "$SLURM_ARRAY_TASK_ID" ] || continue
  IFS='|' read -r id key qb targs <<< "${RUNS[$idx]}"
  res=$OUT/$id.jsonl
  [ -s "$res" ] && { echo "skip $id (done)"; continue; }
  set -- $qb
  base=${key%_r0.*}; r=${key##*_r}
  fargs=""; [ "$base" != svd_llm ] && fargs="--fisher_nsamples 16384 --fisher_seed $FSEED"
  s=$(date +%s)
  # shellcheck disable=SC2086
  $PY $G/quant_opt.py --model $MODEL --model_path "${CKPT[$key]}" --ratio_kept $r \
      --quant $1 --wbits $2 --device cpu --base $base $fargs $targs --results "$res.tmp" \
    && mv "$res.tmp" "$res" \
    && echo "$id ok in $(( $(date +%s) - s ))s: $(grep -o '"ppl": [0-9.e+]*' "$res")" \
    || { rm -f "$res.tmp"; echo "$id FAILED"; }
done
echo "task $SLURM_ARRAY_TASK_ID finished"
