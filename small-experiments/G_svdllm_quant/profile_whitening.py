"""
Low-memory replacement for the SVD-LLM fork's whitening profiling step.

The fork's profle_svdllm_low_resource() keeps every calibration sample's hidden
states plus one 2048x2048 attention mask per sample in memory at once. For 256
samples on OPT-125m that is ~7 GB, more than this VPS has.

This script computes the same thing one sample at a time:
  1. Draw calibration samples with the fork's own get_calib_train_data().
  2. Run the ORIGINAL model forward per sample; a forward hook on every linear
     layer of every decoder block accumulates sum_n X_n^T X_n.
  3. Cholesky-factor each sum in float64, with the fork's fallback
     (add (-min_eig + 1e-6) I when not positive definite).
  4. Save {layer_idx: {linear_name: L}}, the format the fork's whitening()
     reads via --profiling_mat_path.

Running the full original model gives each layer the same input as the fork's
layer-by-layer propagation, so the result matches up to float summation order.
Use --check to compare against a profile saved by the fork itself.

Run with the fork's venv:
  /root/Desktop/master-thesis/SVD-LLM/.venv/bin/python profile_whitening.py \
      --nsamples 256 --out ./checkpoints/facebook_opt_125m_profiling_wikitext2_256_3.pt
"""

import argparse
import os
import sys
import time

FORK = os.environ.get("FORK_DIR", "/root/Desktop/master-thesis/SVD-LLM")  # override on the cluster
os.chdir(FORK)  # share the fork's cache/ directory and relative paths
sys.path.insert(0, FORK)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_data  # noqa: E402,F401  (no-op unless LOCAL_DATA_DIR is set)

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from utils.data_utils import get_calib_train_data  # noqa: E402
from utils.model_utils import find_layers  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/opt-125m")
    p.add_argument("--dataset", default="wikitext2")
    p.add_argument("--nsamples", type=int, default=256)
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--out", required=True)
    p.add_argument("--check", default=None, help="fork-made profile to compare against")
    p.add_argument("--device", default="cpu",
                   help="cpu (VPS default) or cuda; sums are always kept on the CPU")
    a = p.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)
    model.eval().to(a.device)
    model.config.use_cache = False

    # The fork's step 1 calls this without a seed, so its default (seed=3) applies.
    data = get_calib_train_data(a.dataset, tok, a.nsamples, seqlen=a.seqlen)
    print(f"calibration samples: {len(data)}", flush=True)

    acc, hooks = {}, []
    for i, layer in enumerate(model.model.decoder.layers):
        for name, mod in find_layers(layer).items():
            key = (i, name)
            acc[key] = 0

            def hook(_m, inp, _out, key=key):
                x = inp[0].detach().float()
                if x.dim() == 2:
                    x = x.unsqueeze(0)
                # computed on the model's device, accumulated on the CPU (OPT-1.3B's
                # 24 fc2 sums alone are 6 GB, too much for an 11 GB GPU next to the model)
                acc[key] = acc[key] + torch.sum(torch.matmul(x.transpose(1, 2), x), dim=0).cpu()

            hooks.append(mod.register_forward_hook(hook))

    t0 = time.time()
    with torch.no_grad():
        for n, batch in enumerate(data):
            model(**{k: v.to(a.device) for k, v in batch.items()})
            if n % 32 == 0:
                print(f"sample {n}/{len(data)}  {time.time() - t0:.0f}s", flush=True)
    for h in hooks:
        h.remove()

    prof = {}
    for (i, name), H in acc.items():
        H = H.double()
        try:
            L = torch.linalg.cholesky(H)
        except Exception:
            print(f"Warning: layer {i} {name} not positive definite, shifting")
            eig = torch.linalg.eigvalsh(H)
            H = H + (-eig[0] + 1e-6) * torch.eye(H.shape[0], dtype=H.dtype)
            L = torch.linalg.cholesky(H)
        prof.setdefault(i, {})[name] = L
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(prof, a.out)
    print(f"saved {a.out} ({len(acc)} matrices) in {time.time() - t0:.0f}s", flush=True)

    if a.check:
        ref = torch.load(a.check)
        worst = 0.0
        for i in prof:
            for name in prof[i]:
                diff = (prof[i][name] - ref[i][name]).abs().max()
                worst = max(worst, (diff / ref[i][name].abs().max()).item())
        print(f"check vs {a.check}: max relative difference {worst:.2e}")


if __name__ == "__main__":
    main()
