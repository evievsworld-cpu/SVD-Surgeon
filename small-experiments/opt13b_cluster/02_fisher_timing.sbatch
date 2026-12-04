#!/bin/bash
# Timing probe for the OPT-1.3B Fisher: 64 seed-4 samples through the fork's step 7
# at rho = 20% (ratio 0.8, the largest full_k). Measures seconds per sample and
# peak GPU/CPU memory, to choose between one chunk per N and 8 chunks of 2048.
# For models over 1B parameters the fork itself switches to fp16 + gradient
# checkpointing on the GPU (SVDSurgeon.py, collect_spectral_fisher_in_chunks).
#SBATCH -p gki_gpu-1080ti
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH -J opt13b-ftime
#SBATCH -o /work/dlc2workfs3/dangh-svd/logs/%x-%j.out
set -euo pipefail
source /work/dlc2workfs3/dangh-svd/scripts/opt13b_cluster/env.sh

N=64
OUT=$CK/timing
mkdir -p "$OUT"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv -l 30 > "$OUT/gpu_mem_${SLURM_JOB_ID}.csv" &
SMI=$!
s=$(date +%s)
FORK_CALIB_SEED=$FSEED /usr/bin/time -v $PY $G/run_fork_cpu.py $BASE_ARGS --step 7 \
    --ratio 0.8 --save_path "$OUT" --obs_nsamples $N --obs_batches $N $SURGEON \
    --hbar_save_path "$OUT/hbar_N${N}" --hbar_num_chunks 1 --hbar_chunk_id 0
kill $SMI || true
echo "TOTAL_S $(( $(date +%s) - s ))"
echo "PEAK_GPU_MIB $(cut -d, -f1 "$OUT/gpu_mem_${SLURM_JOB_ID}.csv" | grep -oE '[0-9]+' | sort -n | tail -1)"
cat "$OUT"/*_timing_hbar.json
