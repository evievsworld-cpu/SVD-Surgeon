# Shared settings for the OPT-1.3B runs of Experiments G and H on KISLURM.
# Sourced by every job script in this folder. See .claude/rules/kislurm_instruction.md.
W=/work/dlc2workfs3/dangh-svd          # workspace (ws_allocate svd)
export HF_HOME=$W/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export FORK_DIR=$W/SVD-LLM               # fork commit 8941437, code only
export LOCAL_DATA_DIR=$W/data            # wikitext2 parquet + c4 shards (offline_data.py)
PY=$W/env/fork-venv/bin/python           # py3.10, torch 2.1.2+cu121, transformers 4.35.2
G=$W/scripts/G_svdllm_quant
H=$W/scripts/H_surgeon_quant
CK=$W/ckpt13b                            # checkpoints, whitening, Fisher
LOGS=$W/logs
MODEL=facebook/opt-1.3b
PROF=$CK/facebook_opt_1.3b_profiling_wikitext2_256_3.pt   # whitening, seed 3
BASE_ARGS="--model $MODEL --dataset wikitext2 --seed 3 --model_seq_len 2048 --DEV cuda --profiling_mat_path $PROF"
SURGEON="--obs_scale 1 --obs_damping 1e-5 --obs_hdamping 1 --alpha 0.3"   # paper Table 3 (OPT)
FSEED=4                                  # Fisher calibration seed, separate from whitening
mkdir -p "$CK" "$LOGS"
echo "== $(date -u +%FT%TZ) job ${SLURM_JOB_ID:-local} on $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-none}"
