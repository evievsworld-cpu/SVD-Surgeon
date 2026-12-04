#!/bin/bash
# Experiment H on OPT-1.3B: SVD-Surgeon checkpoints on top of SVD-LLM, from a
# merged Fisher (05_merge_fisher.sbatch), then FP32 and RTN/GPTQ at 4 and 8 bits.
# Same settings as the OPT-125m run_h_n6144.sh: paper Table 3 hyperparameters,
# whitening seed 3, Fisher seed 4, Fisher reused at all ratios.
# Runs on CPU (no Fisher collection here), so it uses no GPU slot.
#
# Array task t -> sel = t / 4 (0 update-only, 1 select+update), ratio = RATIOS[t % 4].
# Each task builds its checkpoint if missing, then runs the 5 evaluations it has
# not yet recorded in its own results file. Resubmitting resumes.
# Submit with: sbatch --export=ALL,NF=6144 06_h_surgeon_cpu.sbatch
#SBATCH -p gki_cpu-cascadelake
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=20:00:00
#SBATCH -J opt13b-h
#SBATCH --array=0-7%4
#SBATCH -o /work/dlc2workfs3/dangh-svd/logs/%x-%A_%a.out
set -uo pipefail
source /work/dlc2workfs3/dangh-svd/scripts/opt13b_cluster/env.sh
: "${NF:?set NF}"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

RATIOS=(0.8 0.6 0.4 0.2)
t=$SLURM_ARRAY_TASK_ID
r=${RATIOS[$(( t % 4 ))]}
if [ $(( t / 4 )) -eq 1 ]; then SELF=True; SELARG=--select_by_loss; BASE=surgeon_sel
else SELF=False; SELARG=""; BASE=surgeon_upd; fi

HBAR=$CK/fisher/hbar_opt13b_wikitext2_N${NF}_fseed${FSEED}_r0.8.pt
SD=$CK/surgeon_N$NF
RES=$W/results/H13b_N${NF}_${BASE}_r${r}.jsonl
mkdir -p "$SD" "$W/results"
[ -f "$HBAR" ] || { echo "missing Fisher $HBAR"; exit 1; }

CKPT=$SD/facebook_opt_1.3b_wikitext2_svd_surgeon_sel${SELF}_r${r}_sc1_d1e-05_hd1_a0.3_seed3.pt
# the fork writes the timing json after the checkpoint, so it marks a complete save
if [ ! -f "${CKPT%.pt}_timing.json" ]; then
  s=$(date +%s)
  /usr/bin/time -v $PY $G/run_fork_cpu.py --model $MODEL --dataset wikitext2 --seed 3 \
      --model_seq_len 2048 --DEV cpu --profiling_mat_path $PROF --step 6 --ratio $r \
      --save_path "$SD" $SURGEON $SELARG --obs_nsamples $NF --obs_batches $NF \
      --hbar_save_path "$HBAR" --reuse_hbars \
    || { echo "compress r$r sel$SELF FAILED"; exit 1; }
  echo "compress r$r sel$SELF ok in $(( $(date +%s) - s ))s"
fi

for q in "none 32" "rtn 4" "gptq 4" "rtn 8" "gptq 8"; do
  set -- $q
  if [ -f "$RES" ] && grep -qF "\"quant\": \"$1\", \"wbits\": $2," "$RES"; then
    echo "skip $BASE r$r $1$2 (done)"; continue
  fi
  s=$(date +%s)
  $PY $G/quant_opt.py --model $MODEL --model_path "$CKPT" --ratio_kept $r \
      --quant $1 --wbits $2 --device cpu --base $BASE \
      --fisher_nsamples $NF --fisher_seed $FSEED --results "$RES" \
    && echo "$BASE r$r $1$2 ok in $(( $(date +%s) - s ))s: $(tail -1 "$RES" | grep -o '"ppl": [0-9.e+]*')" \
    || echo "$BASE r$r $1$2 FAILED"
done
