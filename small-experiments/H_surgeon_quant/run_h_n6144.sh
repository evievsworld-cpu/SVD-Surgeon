#!/bin/bash
# Experiment H with a paper-sized Fisher: N = 6144 samples of 2048 tokens.
#
# Why 6144: the paper's N/full_k ratio on OPT-1.3B is 11-14 (N = 16384,
# full_k = 1187-1531). On OPT-125m full_k is 445-574, so N = 6144 gives 11-14.
# The N = 512 run (run_h.sh) had N/full_k of 0.9-1.15, a near-singular H_SS.
#
# Fisher samples use calibration seed 4, so they are drawn separately from the
# seed-3 whitening samples, as the paper describes. Whitening statistics are
# the same seed-3 file as Experiment G.
#
# Crash safety:
#   - The Fisher is collected in 24 chunks of 256 samples (~45 min each) with
#     the fork's step 7. A chunk counts as done only after its process exits
#     cleanly (a .done marker), so a crash mid-save is recomputed.
#   - A failed chunk is retried once.
#   - Every later step skips work whose output already exists.
#   - Rerunning this script resumes where it stopped, including after a reboot.
#
# Start (memory-capped, survives the session closing):
#   systemd-run --unit=h6144 --collect -p MemoryMax=6500M -p MemorySwapMax=0 \
#       /bin/bash /root/Desktop/master-thesis/SVD-Surgeon/small-experiments/H_surgeon_quant/run_h_n6144.sh
# Progress: tail -f /root/Desktop/master-thesis/SVD-LLM/logs/H6144_status.log

set -u
FORK=/root/Desktop/master-thesis/SVD-LLM
G=/root/Desktop/master-thesis/SVD-Surgeon/small-experiments/G_svdllm_quant
H=/root/Desktop/master-thesis/SVD-Surgeon/small-experiments/H_surgeon_quant
RES=/root/Desktop/master-thesis/SVD-Surgeon/small-experiments/results/H_surgeon_quant.jsonl
N=6144
CHUNKS=24
FSEED=4
PROF=./checkpoints/facebook_opt_125m_profiling_wikitext2_256_3.pt
CK=./checkpoints_N6144
PREFIX=$CK/hbar_parts/hbar_N${N}_fseed${FSEED}
HBAR=$CK/hbar_opt125m_wikitext2_N${N}_fseed${FSEED}_r0.8.pt
PY=$FORK/.venv/bin/python
STATUS=$FORK/logs/H6144_status.log
SURGEON="--obs_scale 1 --obs_damping 1e-5 --obs_hdamping 1 --alpha 0.3"
BASE_ARGS="--model facebook/opt-125m --dataset wikitext2 --seed 3 --model_seq_len 2048 --DEV cpu --profiling_mat_path $PROF"

cd "$FORK" || exit 1
mkdir -p "$CK/hbar_parts" logs
log() { echo "$(date -u +%Y-%m-%d_%H:%M:%S) $*" | tee -a "$STATUS"; }

fisher_chunk() {  # $1 chunk id
  [ -f "${PREFIX}_chunk$1.done" ] && return 0
  local attempt s
  for attempt in 1 2; do
    s=$(date +%s)
    if FORK_GRAD_CKPT=1 FORK_CALIB_SEED=$FSEED $PY $G/run_fork_cpu.py $BASE_ARGS --step 7 \
         --ratio 0.8 --save_path $CK --obs_nsamples $N --obs_batches $N $SURGEON \
         --hbar_save_path $PREFIX --hbar_num_chunks $CHUNKS --hbar_chunk_id $1 \
         > logs/H6144_chunk$1.log 2>&1; then
      touch "${PREFIX}_chunk$1.done"
      log "fisher chunk $(( $1 + 1 ))/$CHUNKS ok in $(( $(date +%s) - s ))s"
      return 0
    fi
    log "fisher chunk $(( $1 + 1 ))/$CHUNKS attempt $attempt FAILED (logs/H6144_chunk$1.log)"
  done
  return 1
}

ckpt() {  # $1 ratio  $2 sel(True/False)
  echo "$CK/facebook_opt_125m_wikitext2_svd_surgeon_sel$2_r$1_sc1_d1e-05_hd1_a0.3_seed3.pt"
}

compress() {  # $1 ratio  $2 sel(True/False)
  [ -f "$(ckpt "$1" "$2")" ] && return 0
  local sel=""; [ "$2" = True ] && sel="--select_by_loss"
  local s; s=$(date +%s)
  $PY $G/run_fork_cpu.py $BASE_ARGS --step 6 --ratio "$1" --save_path $CK $SURGEON $sel \
      --obs_nsamples $N --obs_batches $N --hbar_save_path $HBAR --reuse_hbars \
      > logs/H6144_step6_r$1_sel$2.log 2>&1 \
    && log "compress r$1 sel$2 ok in $(( $(date +%s) - s ))s" \
    || { log "compress r$1 sel$2 FAILED"; return 1; }
}

quant() {  # $1 ratio  $2 sel  $3 quant  $4 wbits
  local base=surgeon_upd; [ "$2" = True ] && base=surgeon_sel
  local wb=$4; [ "$3" = none ] && wb=32
  if [ -f "$RES" ] && grep -F "\"ratio_kept\": $1, " "$RES" \
       | grep -qF "\"base\": \"$base\", \"fisher_nsamples\": $N, \"quant\": \"$3\", \"wbits\": $wb,"; then
    return 0
  fi
  local s; s=$(date +%s)
  $PY $G/quant_opt.py --model_path "$(ckpt "$1" "$2")" --ratio_kept "$1" --quant "$3" --wbits "$4" \
      --base $base --fisher_nsamples $N --fisher_seed $FSEED --results "$RES" \
      > logs/H6144_quant_${base}_r$1_$3$4.log 2>&1 \
    && log "$base r$1 $3$4 ok in $(( $(date +%s) - s ))s: $(tail -1 logs/H6144_quant_${base}_r$1_$3$4.log | grep -o '"ppl": [0-9.e+]*')" \
    || log "$base r$1 $3$4 FAILED"
}

log "=== H6144 start (N=$N, $CHUNKS chunks, Fisher seed $FSEED)"

# 1. Fisher, chunked (~18 h)
for i in $(seq 0 $(( CHUNKS - 1 ))); do fisher_chunk "$i" || { log "stopping: chunk $i failed twice"; exit 1; }; done

# 2. Merge chunks
if [ ! -f "$HBAR" ]; then
  $PY $H/merge_hbar_chunks.py --prefix $PREFIX --num_chunks $CHUNKS --out $HBAR \
      --meta "{\"model\": \"facebook/opt-125m\", \"nsamples\": $N, \"seqlen\": 2048, \"calib_seed\": $FSEED, \"ratio_for_full_k\": 0.8, \"alpha\": 0.3, \"whitening\": \"$PROF\"}" \
      >> "$STATUS" 2>&1 || { log "merge FAILED"; exit 1; }
fi

# 3. Surgeon checkpoints (update-only and selection + update) at all four ratios
for sel in False True; do for r in 0.8 0.6 0.4 0.2; do compress $r $sel || exit 1; done; done

# 4. FP32 first: shows quickly whether the larger Fisher fixed the N=512 failure
for sel in False True; do for r in 0.8 0.6 0.4 0.2; do quant $r $sel none 32; done; done
# 5. 4-bit (the main comparison with Experiment G)
for sel in False True; do for r in 0.8 0.6 0.4 0.2; do quant $r $sel rtn 4; quant $r $sel gptq 4; done; done
# 6. 8-bit (lossless in Experiments G and H-512, so last)
for sel in False True; do for r in 0.8 0.6 0.4 0.2; do quant $r $sel rtn 8; quant $r $sel gptq 8; done; done

log "=== H6144 done"
