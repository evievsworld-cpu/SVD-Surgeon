"""
Run the SVD-LLM fork's SVDSurgeon.py unchanged, but on CPU.

The fork's loader (utils/model_utils.get_model_from_huggingface) loads models in
float16. On CPU, torch 2.1.2 has no float16 LayerNorm kernel, so step 1 crashes.
This wrapper replaces only that loader with a float32 version, then executes
SVDSurgeon.py as __main__ with the given arguments. No fork file is modified.

Usage (from anywhere; run with the fork's venv):
  /root/Desktop/master-thesis/SVD-LLM/.venv/bin/python run_fork_cpu.py \
      --model facebook/opt-125m --step 1 --ratio 0.8 --DEV cpu --save_path ./checkpoints
"""

import os
import runpy
import sys

FORK = os.environ.get("FORK_DIR", "/root/Desktop/master-thesis/SVD-LLM")  # override on the cluster

os.chdir(FORK)                 # the fork uses relative paths (cache/, results/)
sys.path.insert(0, FORK)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_data            # noqa: E402,F401  (no-op unless LOCAL_DATA_DIR is set)

import torch                   # noqa: E402
import utils.model_utils as mu  # noqa: E402


def get_model_from_huggingface_fp32(model_id):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map="cpu", torch_dtype=torch.float32, trust_remote_code=True)
    model.seqlen = 2048
    if os.environ.get("FORK_GRAD_CKPT") == "1":
        # Fisher collection backpropagates through 2048-token sequences; without
        # checkpointing the saved attention activations exceed this VPS's memory.
        # Checkpointing recomputes them in the backward pass: same gradients,
        # less memory. It only acts in train mode, so compression and eval are
        # unaffected. (The fork enables it itself only for models > 1B params.)
        model.gradient_checkpointing_enable()
        print("gradient checkpointing enabled (FORK_GRAD_CKPT=1)", flush=True)
    return model, tokenizer


# SVDSurgeon.py does `from utils.model_utils import *`. The module is already
# cached in sys.modules, so that import picks up the patched function.
mu.get_model_from_huggingface = get_model_from_huggingface_fp32

# Optional: draw calibration samples with a different seed. The fork always
# calls get_calib_train_data() without a seed (default 3), so its Fisher set
# overlaps its whitening set. The paper keeps the two sets separate; setting
# FORK_CALIB_SEED does that. Use it only together with --profiling_mat_path,
# so the whitening statistics stay at seed 3.
import utils.data_utils as du  # noqa: E402

if os.environ.get("FORK_CALIB_SEED") is not None:
    _orig_calib = du.get_calib_train_data
    _calib_seed = int(os.environ["FORK_CALIB_SEED"])

    def _seeded_calib(name, tokenizer, nsamples, seqlen=2048, seed=3, batch_size=1,
                      dataset_cache_dir=None):
        return _orig_calib(name, tokenizer, nsamples, seqlen=seqlen, seed=_calib_seed,
                           batch_size=batch_size, dataset_cache_dir=dataset_cache_dir)

    du.get_calib_train_data = _seeded_calib
    print(f"calibration seed overridden: {_calib_seed} (FORK_CALIB_SEED)", flush=True)

sys.argv = [os.path.join(FORK, "SVDSurgeon.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
