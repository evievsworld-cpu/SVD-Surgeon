#!/bin/bash
# OPT-1.3B Fisher (Hbar) for Experiment H: 16,384 seed-4 WikiText-2 samples
# (16,374 after the fork's sampler skips short texts), collected at rho = 20%
# (ratio 0.8, the largest full_k) with the fork's step 7, in 8 chunks of 2048.
#
# One collection gives both Fisher sizes, because the seed-4 sample list for
# N = 6144 is exactly the start of the list for N = 16384 (checked on the VPS):
#   chunks 0-2 merged -> N = 6144     all 8 merged -> N = 16374
# (the last chunk has 2038 samples, since the list holds 16,374)
#
# Timing probe (job 30681423): 14.4 s per sample on a GTX 1080 Ti, peak GPU
# 8.3 GB, peak RAM 43 GB. 2048 samples -> about 8.2 h per chunk.
# A chunk counts as done only after a clean exit (.done marker); resubmitting
# the array skips finished chunks. %2 keeps at most 2 GPUs in use.
#SBATCH -p gki_gpu-1080ti
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=14:00:00
#SBATCH -J opt13b-fisher
#SBATCH --array=0-7%2
#SBATCH -o /work/dlc2workfs3/dangh-svd/logs/%x-%A_%a.out
set -euo pipefail
source /work/dlc2workfs3/dangh-svd/scripts/opt13b_cluster/env.sh

N=16384
CHUNKS=8
i=$SLURM_ARRAY_TASK_ID
FD=$CK/fisher
PREFIX=$FD/hbar_N${N}_fseed${FSEED}
mkdir -p "$FD/meta_chunk$i"     # step 7 writes a timing json into --save_path

if [ -f "${PREFIX}_chunk$i.done" ]; then echo "chunk $i already done"; exit 0; fi
FORK_CALIB_SEED=$FSEED /usr/bin/time -v $PY $G/run_fork_cpu.py $BASE_ARGS --step 7 \
    --ratio 0.8 --save_path "$FD/meta_chunk$i" --obs_nsamples $N --obs_batches $N $SURGEON \
    --hbar_save_path "$PREFIX" --hbar_num_chunks $CHUNKS --hbar_chunk_id $i
touch "${PREFIX}_chunk$i.done"
echo "chunk $i done"
