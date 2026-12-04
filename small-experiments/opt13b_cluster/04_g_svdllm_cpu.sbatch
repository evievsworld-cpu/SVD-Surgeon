#!/bin/bash
# Experiment G on OPT-1.3B: SVD-LLM checkpoints at rho = 20/40/60/80% plus the
# dense model, each evaluated in FP32 and with RTN/GPTQ at 4 and 8 bits.
# Runs on the CPU partition, like the OPT-125m G runs on the VPS, so it does not
# use a GPU slot while the Fisher array holds both (2-GPU limit).
# Array task -> ratio kept: 0:0.8 1:0.6 2:0.4 3:0.2 4:1.0 (dense, no compression).
# Each task writes its own results file (concurrent appends to one NFS file are
# unsafe) and skips runs already in it, so resubmitting resumes.
#SBATCH -p gki_cpu-cascadelake
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH -J opt13b-g
#SBATCH --array=0-4%3
#SBATCH -o /work/dlc2workfs3/dangh-svd/logs/%x-%A_%a.out
set -uo pipefail
source /work/dlc2workfs3/dangh-svd/scripts/opt13b_cluster/env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

RATIOS=(0.8 0.6 0.4 0.2 1.0)
r=${RATIOS[$SLURM_ARRAY_TASK_ID]}
RES=$W/results/G13b_r${r}.jsonl
SD=$CK/svdllm
mkdir -p "$SD" "$W/results"
CPU_ARGS="--model $MODEL --dataset wikitext2 --seed 3 --model_seq_len 2048 --DEV cpu --save_path $SD"

if [ "$r" = 1.0 ]; then
  MP=original
else
  MP=$SD/facebook_opt_1.3b_wikitext2_svd_llm_r${r}_seed3.pt
  # the fork writes the timing json after the checkpoint, so it marks a complete save
  if [ ! -f "${MP%.pt}_timing.json" ]; then
    s=$(date +%s)
    /usr/bin/time -v $PY $G/run_fork_cpu.py $CPU_ARGS --step 1 --ratio $r --profiling_mat_path $PROF \
      || { echo "compress r$r FAILED"; exit 1; }
    echo "compress r$r ok in $(( $(date +%s) - s ))s"
  fi
fi

for q in "none 32" "rtn 4" "gptq 4" "rtn 8" "gptq 8"; do
  set -- $q
  if [ -f "$RES" ] && grep -qF "\"quant\": \"$1\", \"wbits\": $2," "$RES"; then
    echo "skip r$r $1$2 (done)"; continue
  fi
  s=$(date +%s)
  $PY $G/quant_opt.py --model $MODEL --model_path "$MP" --ratio_kept $r \
      --quant $1 --wbits $2 --device cpu --results "$RES" \
    && echo "r$r $1$2 ok in $(( $(date +%s) - s ))s: $(tail -1 "$RES" | grep -o '"ppl": [0-9.e+]*')" \
    || echo "r$r $1$2 FAILED"
done
