#!/bin/bash
# Whitening statistics for OPT-1.3B: 256 WikiText-2 samples, seed 3, as in Experiment G.
# Forward passes on the GPU; the sums and Cholesky factors stay on the CPU.
# Output: about 17 GB (float64 Cholesky factors, 24 layers x 6 linears).
#SBATCH -p gki_gpu-1080ti
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH -J opt13b-whiten
#SBATCH -o /work/dlc2workfs3/dangh-svd/logs/%x-%j.out
set -euo pipefail
source /work/dlc2workfs3/dangh-svd/scripts/opt13b_cluster/env.sh   # sbatch runs a spool copy, so no $0

if [ -f "$PROF" ]; then echo "exists: $PROF"; exit 0; fi
/usr/bin/time -v $PY $G/profile_whitening.py --model $MODEL --nsamples 256 \
    --device cuda --out "$PROF.tmp"
mv "$PROF.tmp" "$PROF"
ls -la "$PROF"
