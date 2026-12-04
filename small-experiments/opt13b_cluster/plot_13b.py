"""
Plots for Experiments G and H on OPT-1.3B (KISLURM runs), in the shared encoding
of ../plot_style.py, so they read side by side with the OPT-125m H3.1 / H2 figures.

Reads ../results/opt13b/G13b_*.jsonl and H13b_*.jsonl (copied from the cluster).
Fields used per line: base, rho, quant, wbits, ppl, fisher_nsamples.
Writes G_svdllm_quant/plots/G1.1_13b_ppl_vs_ratio.png (SVD-LLM alone, all
precisions) and, to H_surgeon_quant/plots/ (with the OPT-125m H figures):
  H3.1_13b_N<N>_ppl_lines.png    one panel each for FP32, RTN 4-bit, GPTQ 4-bit;
                                 SVD-LLM, Surgeon (U), Surgeon (S)
  H2_13b_N<N>_quant_penalty.png  perplexity increase from 4-bit quantization,
                                 relative to the same checkpoint in FP32

The y range is wider than plot_style's 20-5,000: OPT-1.3B goes down to 14.6
(uncompressed) and up to about 10,000 (RTN 4-bit at rho = 80%).

Run with the main venv (has matplotlib):
  ../../.venv/bin/python plot_13b.py            # all figures, N = 6144 and 16384
  ../../.venv/bin/python plot_13b.py 16384      # H figures for one N (plus G)
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plot_style as ps  # noqa: E402

RES = HERE.parent / "results" / "opt13b"
OUT = HERE.parent / "H_surgeon_quant" / "plots"  # next to the OPT-125m H figures
G_OUT = HERE.parent / "G_svdllm_quant" / "plots"  # next to the OPT-125m G figures
RHOS = [0.2, 0.4, 0.6, 0.8]
PRECS = [("none", 32), ("rtn", 4), ("gptq", 4)]
ROLE_BASE = {"host": "svd_llm", "U": "surgeon_upd", "S": "surgeon_sel"}
YLIM = (10, 12000)
YTICKS = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000]


def load(n):
    p = {}
    for f in sorted(RES.glob("G13b_*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            p[(r["base"], r["rho"], r["quant"], r["wbits"])] = r["ppl"]
    found = 0
    for f in sorted(RES.glob("H13b_*.jsonl")):
        for line in f.open():
            r = json.loads(line)
            if r.get("fisher_nsamples") == n:
                p[(r["base"], r["rho"], r["quant"], r["wbits"])] = r["ppl"]
                found += 1
    if not found:
        sys.exit(f"no H results with fisher_nsamples = {n} in {RES}")
    return p


def series(p, role, q, b):
    """rho = 0 point is the uncompressed model in the same precision."""
    return [p[("dense", 0.0, q, b)]] + [p[(ROLE_BASE[role], r, q, b)] for r in RHOS]


def save(fig, name, out=None):
    out = out or OUT
    out.mkdir(exist_ok=True)
    fig.savefig(out / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.parent.name}/plots/{name}")


def fig_g(p):
    """G1.1 for OPT-1.3B: SVD-LLM in all five precisions, shared encoding."""
    base = p[("dense", 0.0, "none", 32)]
    rhos = [0.0] + RHOS
    fig, ax = plt.subplots(figsize=ps.FIGSIZE_1)
    ps.baseline(ax, base)
    for q, b in ps.PREC:
        ys = [p[("dense" if r == 0 else "svd_llm", r, q, b)] for r in rhos]
        ax.plot([ps.pct(r) for r in rhos], ys, **ps.style("host", "svd_llm", q, b))
    ps.setup_axes(ax)
    ax.set_ylim(*YLIM)
    ax.set_yticks(YTICKS)
    ax.set_title("Experiment G: OPT-1.3B, SVD-LLM, then weight quantization\n"
                 "(full WikiText-2 test set; GPTQ on 128 × 2048 C4 tokens; "
                 "8-bit lines lie under FP32)", fontsize=9)
    ps.encoding_legend(ax, ["host"], "svd_llm", list(ps.PREC), base, **ps.LEGEND_BELOW)
    save(fig, "G1.1_13b_ppl_vs_ratio.png", G_OUT)


def fig_lines(p, n):
    base = p[("dense", 0.0, "none", 32)]
    xs = [0] + [ps.pct(r) for r in RHOS]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for i, (ax, (q, b)) in enumerate(zip(axes, PRECS)):
        ps.baseline(ax, base)
        for role in ps.ROLE_ORDER:
            ax.plot(xs, series(p, role, q, b), **ps.style(role, "svd_llm", q, b))
        ps.setup_axes(ax, ylabel=(i == 0))
        ax.set_ylim(*YLIM)
        ax.set_yticks(YTICKS)
        ax.set_title(ps.PREC[(q, b)][0], fontsize=11)
    fig.suptitle("Experiment H: OPT-1.3B, perplexity vs. compression ratio, without and with "
                 "4-bit quantization\n(full WikiText-2 test set; ρ = 0% is the uncompressed model "
                 f"in the panel's precision; Surgeon Fisher N = {n})", fontsize=10)
    fig.tight_layout()
    ps.encoding_legend(fig, ps.LEGEND_ROLES, "svd_llm", PRECS, base,
                       loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(fig, f"H3.1_13b_N{n}_ppl_lines.png")


def fig_penalty(p, n):
    methods = [("svd_llm", "SVD-LLM", "#9e9e9e"), ("surgeon_upd", "Surgeon (U)", "#e8a33d"),
               ("surgeon_sel", "Surgeon (S)", "#c8433a")]
    w = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))  # own y scale per panel: RTN >> GPTQ
    for ax, (q, b, title) in zip(axes, [("rtn", 4, "RTN 4-bit"), ("gptq", 4, "GPTQ 4-bit")]):
        top = 0
        for j, (m, ml, c) in enumerate(methods):
            ys = [(p[(m, r, q, b)] / p[(m, r, "none", 32)] - 1) * 100 for r in RHOS]
            xs = [i + (j - 1) * w for i in range(len(RHOS))]
            ax.bar(xs, ys, w, color=c, label=ml)
            for x, y in zip(xs, ys):
                ax.text(x, max(y, 0), f"{y:.0f}", ha="center", va="bottom", fontsize=7)
            top = max(top, max(ys))
        ax.set_xticks(range(len(RHOS)), [f"{ps.pct(r)}%" for r in RHOS])
        ax.set_xlabel("compression ratio ρ (% of parameters removed)")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, top * 1.12)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, loc="upper right", frameon=False)
    axes[0].set_ylabel("perplexity increase from quantization (%)\n"
                       "vs. the same checkpoint in FP32 · lower is better ↓")
    fig.suptitle("Does OBS compensation change sensitivity to 4-bit quantization?\n"
                 f"(OPT-1.3B, full WikiText-2 test set; Surgeon Fisher N = {n}; "
                 "note the different y scales)", fontsize=10)
    fig.tight_layout()
    save(fig, f"H2_13b_N{n}_quant_penalty.png")


if __name__ == "__main__":
    ns = [int(a) for a in sys.argv[1:]] or [6144, 16384]
    for i, n in enumerate(ns):
        p = load(n)
        if i == 0:
            fig_g(p)
        fig_lines(p, n)
        fig_penalty(p, n)
