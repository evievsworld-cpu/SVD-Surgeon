"""
RTN / GPTQ weight quantization for OPT models, dense or SVD-LLM compressed.

The SVD-LLM fork ships GPTQ only for LLaMA (quant_llama.py hardcodes
model.model.layers). This driver reuses the fork's unchanged GPTQ core
(gptq/gptq.py, gptq/quant.py) and evaluator (evaluater.ppl_eval) and adds the
OPT-specific layer walk, following the GPTQ paper's setup (Frantar et al., 2023):
  - weights of every nn.Linear inside the decoder blocks are quantized;
    embeddings and lm_head stay in full precision
  - per-row asymmetric min-max grid, no grouping
  - GPTQ: 128 calibration segments of 2048 tokens from C4, 1% dampening,
    blocks processed sequentially, all linears of a block quantized together
  - RTN: round to nearest on the same grid

For an SVD-LLM checkpoint both factors of each layer (x_u_proj and x_v_proj)
are quantized.

Run with the fork's venv:
  /root/Desktop/master-thesis/SVD-LLM/.venv/bin/python quant_opt.py \
      --model_path ./checkpoints/facebook_opt_125m_wikitext2_svd_llm_r0.8_seed3.pt \
      --ratio_kept 0.8 --quant gptq --wbits 4
  (use --model_path original for the uncompressed model)
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

FORK = os.environ.get("FORK_DIR", "/root/Desktop/master-thesis/SVD-LLM")  # override on the cluster
RESULTS = Path(__file__).resolve().parents[1] / "results" / "G_svdllm_quant.jsonl"
os.chdir(FORK)
sys.path.insert(0, FORK)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offline_data  # noqa: E402,F401  (no-op unless LOCAL_DATA_DIR is set)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

if not torch.cuda.is_available():
    torch.cuda.synchronize = lambda *a, **k: None  # fasterquant() calls it; no-op on CPU

from evaluater import ppl_eval  # noqa: E402
from gptq.gptq import GPTQ  # noqa: E402
from gptq.quant import Quantizer, quantize  # noqa: E402
from utils.data_utils import get_loaders  # noqa: E402
from utils.model_utils import find_layers, get_model_from_local  # noqa: E402


def load(model_path, model_id):
    if model_path == "original":
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    else:
        model, tok = get_model_from_local(model_path)
    model = model.float().eval()
    model.seqlen = 2048
    model.config.use_cache = False
    return model, tok


def make_quantizer(wbits):
    q = Quantizer()
    q.configure(wbits, perchannel=True, sym=False, mse=False)
    return q


@torch.no_grad()
def rtn(model, wbits):
    n = 0
    for layer in model.model.decoder.layers:
        for _, mod in find_layers(layer).items():
            W = mod.weight.data
            q = make_quantizer(wbits)
            q.find_params(W, weight=True)
            mod.weight.data = quantize(W, q.scale, q.zero, q.maxq).to(W.dtype)
            n += 1
    return n


@torch.no_grad()
def gptq(model, loader, wbits, percdamp):
    layers = model.model.decoder.layers
    inps, cache = [], {}

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, **kwargs):
            inps.append(inp)
            cache["attention_mask"] = kwargs["attention_mask"]
            raise ValueError

    dev = next(model.parameters()).device
    layers[0] = Catcher(layers[0])
    for batch in loader:
        try:
            model(batch[0].to(dev))
        except ValueError:
            pass
    layers[0] = layers[0].module
    mask = cache["attention_mask"]

    n = 0
    for i, layer in enumerate(layers):
        subset = find_layers(layer)
        g = {name: GPTQ(mod) for name, mod in subset.items()}
        for name in g:
            g[name].quantizer = make_quantizer(wbits)

        def add_batch(name):
            def hook(_m, inp, out):
                g[name].add_batch(inp[0].data, out.data)
            return hook

        handles = [subset[name].register_forward_hook(add_batch(name)) for name in subset]
        for x in inps:
            layer(x, attention_mask=mask)
        for h in handles:
            h.remove()
        for name in subset:
            g[name].fasterquant(percdamp=percdamp, groupsize=-1, actorder=False)
            g[name].free()
            n += 1
        inps = [layer(x, attention_mask=mask)[0] for x in inps]  # quantized block's output
        print(f"block {i} done", flush=True)
    return n


def git_commit(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/opt-125m")
    p.add_argument("--model_path", required=True, help="checkpoint .pt, or 'original'")
    p.add_argument("--ratio_kept", type=float, default=1.0, help="1.0 for the dense model")
    p.add_argument("--quant", choices=["none", "rtn", "gptq"], required=True)
    p.add_argument("--wbits", type=int, default=16)
    p.add_argument("--calib", default="c4")
    p.add_argument("--nsamples", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--percdamp", type=float, default=0.01)
    p.add_argument("--base", default=None,
                   help="label for the checkpoint, e.g. surgeon_upd; default: dense or svd_llm")
    p.add_argument("--fisher_nsamples", type=int, default=None,
                   help="Fisher samples behind a Surgeon checkpoint (recorded only)")
    p.add_argument("--fisher_seed", type=int, default=None,
                   help="calibration seed of the Fisher behind a Surgeon checkpoint (recorded only)")
    p.add_argument("--skip_eval", action="store_true", help="smoke test only")
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--device", default="cpu", help="cpu (VPS default) or cuda")
    # Experiment I: symmetries of the factorization, applied before quantization.
    # All off by default, so Experiments G and H are unaffected.
    p.add_argument("--factor_scale", type=float, default=None, help="A <- aA, B <- B/a")
    p.add_argument("--factor_beta", type=float, default=None,
                   help="A = U Sigma^beta, B = Sigma^(1-beta) V^T (stored split is 0.5)")
    p.add_argument("--rotate_seed", type=int, default=None,
                   help="A <- A R, B <- R^T B with a random orthogonal R per layer")
    p.add_argument("--rotate_angle", type=float, default=None,
                   help="rotation strength (needs --rotate_seed); default: full random rotation")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    model, tok = load(a.model_path, a.model)
    sym = None
    if a.factor_scale is not None or a.factor_beta is not None or a.rotate_seed is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "I_factor_symmetry"))
        import factor_symmetry
        sym = factor_symmetry.apply(model, scale=a.factor_scale, beta=a.factor_beta,
                                    rotate_seed=a.rotate_seed, rotate_angle=a.rotate_angle)
        print(f"factor symmetry: {sym}", flush=True)
    model = model.to(a.device)
    t0 = time.time()
    n = 0
    if a.quant == "rtn":
        n = rtn(model, a.wbits)
    elif a.quant == "gptq":
        loader, _ = get_loaders(a.calib, nsamples=a.nsamples, seed=a.seed,
                                seqlen=2048, tokenizer=tok)
        n = gptq(model, loader, a.wbits, a.percdamp)
        # Release calibration activations before evaluation. Without this the
        # dense-model GPTQ runs exceeded the 5 GB cap during ppl_eval.
        del loader, _
        import ctypes
        import gc
        gc.collect()
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    t_quant = time.time() - t0
    print(f"quantized {n} linear layers in {t_quant:.0f}s", flush=True)
    if a.skip_eval:
        return

    ppl = ppl_eval(model, tok, datasets=["wikitext2"], model_seq_len=2048,
                   batch_size=1, device=a.device)["wikitext2"]
    rec = {
        "model": a.model, "ratio_kept": a.ratio_kept, "rho": round(1 - a.ratio_kept, 4),
        "base": a.base or ("dense" if a.model_path == "original" else "svd_llm"),
        "fisher_nsamples": a.fisher_nsamples,
        "quant": a.quant, "wbits": a.wbits if a.quant != "none" else 32,
        "ppl": ppl, "eval": "wikitext2 test, full, seqlen 2048",
        "calib": a.calib if a.quant == "gptq" else None,
        "nsamples": a.nsamples if a.quant == "gptq" else None,
        "seed": a.seed, "percdamp": a.percdamp if a.quant == "gptq" else None,
        "n_quantized_linears": n, "quant_s": round(t_quant, 1),
        "model_path": a.model_path, "fork_commit": git_commit(FORK),
        "torch": torch.__version__, "fisher_seed": a.fisher_seed, "device": a.device,
        "factor_scale": a.factor_scale, "factor_beta": a.factor_beta,
        "rotate_seed": a.rotate_seed, "rotate_angle": a.rotate_angle, "symmetry_stats": sym,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    Path(a.results).parent.mkdir(parents=True, exist_ok=True)
    with open(a.results, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
