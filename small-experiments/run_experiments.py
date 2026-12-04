"""
Small CPU experiments for SVD-Surgeon on a small HF model (default OPT-125m).

Two subcommands:

  fisher  Collect the spectral Fisher once at FULL rank (alpha=1).
          Hbar_ij only depends on singular-direction indices i, j, so the
          Hbar for any smaller candidate pool full_k is the leading
          [:full_k, :full_k] block. One Fisher file serves every ratio/alpha.

  grid    Compress copies of the model for a grid of settings, evaluate
          WikiText-2 perplexity, and append one JSON line per run.

Examples:
  python run_experiments.py fisher --nsamples 128 --seqlen 512 --out hbar_full.pt
  python run_experiments.py grid --hbar hbar_full.pt --ratios 0.9 0.8 \
      --methods svd surgeon surgeon_sel --alphas 0.3 --scales 1.0
"""

import argparse
import copy
import itertools
import json
import random
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from svd_surgeon import _find_linear_layers, collect_spectral_fisher, compress_model  # noqa: E402

DATASET = ("Salesforce/wikitext", "wikitext-2-raw-v1")


def load_model(name):
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
    model.eval()
    return model, tok


def calib_batches(tok, nsamples, seqlen, seed):
    text = "\n\n".join(load_dataset(*DATASET, split="train")["text"])
    rng = random.Random(seed)
    out = []
    while len(out) < nsamples:
        i = rng.randint(0, len(text) - seqlen * 10 - 1)
        ids = tok(text[i : i + seqlen * 10], return_tensors="pt").input_ids
        if ids.shape[1] < seqlen:
            continue
        ids = ids[:, :seqlen]
        out.append({"input_ids": ids, "attention_mask": torch.ones_like(ids)})
    return out


def test_ids(tok):
    text = "\n\n".join(load_dataset(*DATASET, split="test")["text"])
    return tok(text, return_tensors="pt").input_ids


@torch.no_grad()
def eval_ppl(model, ids, seqlen, max_windows=None):
    model.eval()
    n = ids.numel() // seqlen
    if max_windows:
        n = min(n, max_windows)
    nlls = []
    for i in range(n):
        batch = ids[:, i * seqlen : (i + 1) * seqlen]
        logits = model(batch).logits[:, :-1]
        nlls.append(torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1)).item())
    return float(torch.exp(torch.tensor(nlls).mean()))


def layer_names(model, skip_lm_head):
    names = list(_find_linear_layers(model))
    return [n for n in names if not (skip_lm_head and n == "lm_head")]


def linear_params(model):
    return sum(m.weight.numel() for m in _find_linear_layers(model).values())


def run_meta(a):
    """Settings needed to reproduce a run: Fisher sidecar, code and library versions."""
    import subprocess
    import transformers
    meta = {"model": a.model}
    side = Path(a.hbar + ".json")
    if side.exists():
        meta.update(json.loads(side.read_text()))
    try:
        meta["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            cwd=Path(__file__).parent).strip()
    except Exception:
        meta["git_commit"] = None
    meta.update({"torch": torch.__version__, "transformers": transformers.__version__,
                 "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return meta


def cmd_fisher(a):
    torch.manual_seed(a.seed)
    model, tok = load_model(a.model)
    names = layer_names(model, skip_lm_head=False)
    info = {}
    with torch.no_grad():
        for n, m in _find_linear_layers(model).items():
            if n not in names:
                continue
            U, S, Vh = torch.linalg.svd(m.weight.float(), full_matrices=False)
            info[n] = {"U": U, "Vh": Vh, "S": S, "full_k": S.numel()}
    data = calib_batches(tok, a.nsamples, a.seqlen, a.seed)
    t0 = time.time()
    collect_spectral_fisher(model, data, info, num_batches=a.nsamples,
                            device="cpu", hbar_save_path=a.out)
    dt = time.time() - t0
    print(f"Fisher: {a.nsamples} x {a.seqlen} tokens in {dt:.0f}s "
          f"({dt / a.nsamples:.2f}s/batch)")
    meta = {"model": a.model, "fisher_nsamples": a.nsamples,
            "fisher_seqlen": a.seqlen, "fisher_seed": a.seed,
            "fisher_s": round(dt, 1)}
    Path(a.out + ".json").write_text(json.dumps(meta, indent=1))


def cmd_grid(a):
    base, tok = load_model(a.model)
    ids = test_ids(tok)
    out = Path(a.results)
    out.parent.mkdir(parents=True, exist_ok=True)
    base_lin = linear_params(base)

    if not a.skip_base:
        ppl = eval_ppl(base, ids, a.eval_seqlen, a.eval_windows)
        rec = {"method": "original", "ppl": ppl, "eval_windows": a.eval_windows}
        print(json.dumps(rec))
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    grid = itertools.product(a.ratios, a.methods, a.alphas, a.scales)
    for ratio, method, alpha, scale in grid:
        if method == "svd" and (alpha != a.alphas[0] or scale != a.scales[0]):
            continue  # plain SVD ignores alpha/scale
        model = copy.deepcopy(base)
        targets = layer_names(model, a.skip_lm_head)
        t0 = time.time()
        compress_model(
            model, calib_data=[], ratio=ratio, obs_scale=scale,
            obs_damping=a.damping, obs_hdamping=a.hdamping, alpha=alpha,
            select_by_loss=(method == "surgeon_sel"), no_obs=(method == "svd"),
            device="cpu", hbar_save_path=a.hbar, reuse_hbars=True,
            target_layers=targets)
        t_comp = time.time() - t0
        ppl = eval_ppl(model, ids, a.eval_seqlen, a.eval_windows)
        rec = {
            "method": method, "ratio": ratio, "alpha": alpha, "scale": scale,
            "damping": a.damping, "hdamping": a.hdamping,
            "skip_lm_head": a.skip_lm_head, "ppl": ppl,
            "linear_param_frac": round(linear_params(model) / base_lin, 4),
            "compress_s": round(t_comp, 1), "eval_windows": a.eval_windows,
            "hbar": a.hbar, **run_meta(a),
        }
        print(json.dumps(rec), flush=True)
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        del model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/opt-125m")
    p.add_argument("--seed", type=int, default=3)
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fisher")
    f.add_argument("--nsamples", type=int, default=128)
    f.add_argument("--seqlen", type=int, default=512)
    f.add_argument("--out", default="hbar_full.pt")

    g = sub.add_parser("grid")
    g.add_argument("--hbar", default="hbar_full.pt")
    g.add_argument("--ratios", type=float, nargs="+", default=[0.9])
    g.add_argument("--methods", nargs="+", default=["svd", "surgeon"],
                   choices=["svd", "surgeon", "surgeon_sel"])
    g.add_argument("--alphas", type=float, nargs="+", default=[0.3])
    g.add_argument("--scales", type=float, nargs="+", default=[1.0])
    g.add_argument("--damping", type=float, default=1e-5)
    g.add_argument("--hdamping", type=float, default=1.0)
    g.add_argument("--skip_lm_head", action="store_true")
    g.add_argument("--skip_base", action="store_true")
    g.add_argument("--eval_seqlen", type=int, default=2048)
    g.add_argument("--eval_windows", type=int, default=None,
                   help="Evaluate only the first N windows (fast sweeps)")
    g.add_argument("--results", default="results/results.jsonl")

    a = p.parse_args()
    {"fisher": cmd_fisher, "grid": cmd_grid}[a.cmd](a)


if __name__ == "__main__":
    main()
