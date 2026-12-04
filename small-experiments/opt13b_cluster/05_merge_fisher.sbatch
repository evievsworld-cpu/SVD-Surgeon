#!/bin/bash
# Merge the first NCH Fisher chunks of 03_fisher_chunks.sbatch into one Hbar file
# that the fork's step 6 reads with --reuse_hbars (06_h_surgeon_cpu.sbatch).
#   NF=6144  NCH=3 -> chunks 0-2, 6,144 samples
#   NF=16384 NCH=8 -> all chunks, 16,374 actual samples (label 16384, the paper's N;
#                     the fork's sampler skips short texts, as on OPT-125m)
# Submit with: sbatch --export=ALL,NF=6144,NCH=3 05_merge_fisher.sbatch
#SBATCH -p gki_cpu-cascadelake
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -J opt13b-merge
#SBATCH -o /work/dlc2workfs3/dangh-svd/logs/%x-%j.out
set -euo pipefail
source /work/dlc2workfs3/dangh-svd/scripts/opt13b_cluster/env.sh
: "${NF:?set NF}" "${NCH:?set NCH}"

PREFIX=$CK/fisher/hbar_N16384_fseed${FSEED}
OUT=$CK/fisher/hbar_opt13b_wikitext2_N${NF}_fseed${FSEED}_r0.8.pt
if [ -f "$OUT" ]; then echo "exists: $OUT"; exit 0; fi
for i in $(seq 0 $(( NCH - 1 ))); do
  [ -f "${PREFIX}_chunk$i.done" ] || { echo "chunk $i not done"; exit 1; }
done
$PY $H/merge_hbar_chunks.py --prefix "$PREFIX" --num_chunks $NCH --out "$OUT" \
  --meta "{\"model\": \"$MODEL\", \"nsamples\": $NF, \"seqlen\": 2048, \"calib_seed\": $FSEED, \"ratio_for_full_k\": 0.8, \"alpha\": 0.3, \"chunk_size\": 2048, \"whitening\": \"$PROF\", \"fisher_precision\": \"fp16 + gradient checkpointing on GTX 1080 Ti (fork default for >1B params)\"}"
ls -la "$OUT"
