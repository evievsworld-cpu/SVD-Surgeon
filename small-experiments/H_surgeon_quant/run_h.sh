#!/bin/bash
# Experiment H: SVD-Surgeon on top of SVD-LLM (OPT-125m), then RTN/GPTQ.
# Second half of the supervisor's question (1); compare with Experiment G.
#
# Paper settings for OPT (Table 3): lambda=1, d_S=1e-5, d=1, alpha=0.3.
# Fisher: N samples of 2048 tokens (paper: 16384 for OPT-1.3B; CPU-limited here),
# collected once at ratio 0.8 (largest full_k) and reused for all ratios.
#
# Run as one memory-capped systemd unit so it survives the session:
#   systemd-run --unit=h-surgeon --collect -p MemoryMax=6500M -p MemorySwapMax=0 \
#       /bin/bash /root/Desktop/master-thesis/SVD-Surgeon/small-experiments/H_surgeon_quant/run_h.sh
# Progress: tail -f /root/Desktop/master-thesis/SVD-LLM/logs/H_status.log
# Safe to rerun: finished checkpoints and results are skipped.

set -u
FORK=/root/Desktop/master-thesis/SVD-LLM
G=/root/Desktop/master-thesis/SVD-Surgeon/small-experiments/G_svdllm_quant
RES=/root/Desktop/master-thesis/SVD-Surgeon/small-experiments/results/H_surgeon_quant.jsonl
N=512
PROF=./checkpoints/facebook_opt_125m_profiling_wikitext2_256_3.pt
HBAR=./checkpoints/hbar_opt125m_wikitext2_N${N}_seed3_fullk_r0.8.pt
PY=$FORK/.venv/bin/python
STATUS=$FORK/logs/H_status.log
cd "$FORK" || exit 1
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$STATUS"; }

ckpt() {  # $1 ratio  $2 sel(True/False)
  echo "./checkpoints/facebook_opt_125m_wikitext2_svd_surgeon_sel$2_r$1_sc1_d1e-05_hd1_a0.3_seed3.pt"
}

compress() {  # $1 ratio  $2 sel(True/False)
  local c; c=$(ckpt "$1" "$2")
  [ -f "$c" ] && { log "skip compress r$1 sel$2 (exists)"; return 0; }
  local reuse="--reuse_hbars"; [ -f "$HBAR" ] || reuse=""
  local sel=""; [ "$2" = True ] && sel="--select_by_loss"
  local s; s=$(date +%s)
  FORK_GRAD_CKPT=1 $PY $G/run_fork_cpu.py --model facebook/opt-125m --dataset wikitext2 --seed 3 \
      --model_seq_len 2048 --DEV cpu --save_path ./checkpoints --step 6 --ratio "$1" \
      --profiling_mat_path $PROF --obs_nsamples $N --obs_batches $N \
      --obs_scale 1 --obs_damping 1e-5 --obs_hdamping 1 --alpha 0.3 $sel \
      --hbar_save_path $HBAR $reuse > logs/H_step6_r$1_sel$2.log 2>&1 \
    && log "compress r$1 sel$2 ok in $(( $(date +%s) - s ))s${reuse:+ (reused Fisher)}" \
    || { log "compress r$1 sel$2 FAILED"; return 1; }
}

quant() {  # $1 ratio  $2 sel  $3 quant  $4 wbits
  local base=surgeon_upd; [ "$2" = True ] && base=surgeon_sel
  local wb=$4; [ "$3" = none ] && wb=32
  if [ -f "$RES" ] && grep -F "\"ratio_kept\": $1, " "$RES" \
       | grep -qF "\"base\": \"$base\", \"fisher_nsamples\": $N, \"quant\": \"$3\", \"wbits\": $wb,"; then
    log "skip $base r$1 $3$4 (done)"; return 0
  fi
  local s; s=$(date +%s)
  $PY $G/quant_opt.py --model_path "$(ckpt "$1" "$2")" --ratio_kept "$1" --quant "$3" --wbits "$4" \
      --base $base --fisher_nsamples $N --results "$RES" > logs/H_quant_${base}_r$1_$3$4.log 2>&1 \
    && log "$base r$1 $3$4 ok in $(( $(date +%s) - s ))s: $(tail -1 logs/H_quant_${base}_r$1_$3$4.log | grep -o '"ppl": [0-9.e+]*')" \
    || log "$base r$1 $3$4 FAILED"
}

log "=== H start (N=$N)"
# 1. Fisher (at r0.8) + update-only checkpoints at all ratios
for r in 0.8 0.6 0.4 0.2; do compress $r False || exit 1; done
# 2. update-only: FP32 + 4-bit (the main comparison with Experiment G)
for r in 0.8 0.6 0.4 0.2; do for q in "none 32" "rtn 4" "gptq 4"; do quant $r False $q; done; done
# 3. selection + update: checkpoints, FP32 + 4-bit
for r in 0.8 0.6 0.4 0.2; do compress $r True || exit 1; done
for r in 0.8 0.6 0.4 0.2; do for q in "none 32" "rtn 4" "gptq 4"; do quant $r True $q; done; done
# 4. 8-bit for both (lossless in Experiment G, so lowest priority)
for sel in False True; do for r in 0.8 0.6 0.4 0.2; do for q in "rtn 8" "gptq 8"; do quant $r $sel $q; done; done; done
log "=== H done"
