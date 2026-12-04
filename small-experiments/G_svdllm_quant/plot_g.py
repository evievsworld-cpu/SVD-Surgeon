"""
Plots for Experiment G (SVD-LLM + RTN/GPTQ on OPT-125m).

Reads ../results/G_svdllm_quant.jsonl and writes G_svdllm_quant/plots/:
  G1_ppl_vs_ratio.png     perplexity vs. compression ratio, one line per
                          quantization setting; unquantized model in black
  G2_quant_penalty.png    perplexity increase caused by quantization,
                          relative to the unquantized model at the same ratio

Run with the main venv (has matplotlib):
  ../../.venv/bin/python plot_g.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "G_svdllm_quant.jsonl"
OUT = HERE / "plots"

SETTINGS = [  # (quant, wbits, label, style)
    ("none", 32, "FP32 (no quantization)", dict(color="black", ls="--", marker="o", lw=2)),
    ("rtn", 8, "RTN 8-bit", dict(color="#9ecae1", ls=":", marker="s", lw=2)),
    ("gptq", 8, "GPTQ 8-bit", dict(color="#fcae91", ls="-", marker="s", lw=1.5)),
    ("rtn", 4, "RTN 4-bit", dict(color="#3a75b0", ls=":", marker="^", lw=2)),
    ("gptq", 4, "GPTQ 4-bit", dict(color="#c8433a", ls="-", marker="^", lw=2)),
]
PLAIN = FuncFormatter(lambda v, _: f"{v:,.0f}")


def load():
    rows = [json.loads(l) for l in RESULTS.open() if l.strip()]
    return {(r["rho"], r["quant"], r["wbits"]): r["ppl"] for r in rows}


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote G_svdllm_quant/plots/{name}")


def fig_ppl(ppl, rhos):
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for q, b, label, style in SETTINGS:
        xs = [r for r in rhos if (r, q, b) in ppl]
        z = 5 if q == "none" else 3  # keep the FP32 baseline visible above the 8-bit lines
        ax.plot([100 * r for r in xs], [ppl[(r, q, b)] for r in xs], label=label, ms=6,
                zorder=z, **style)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_minor_formatter(FuncFormatter(
        lambda v, _: f"{v:,.0f}" if f"{v:.0e}"[0] in "25" else ""))
    ax.set_xticks([100 * r for r in rhos])
    ax.grid(which="both", alpha=0.25)
    ax.set_xlabel("compression ratio ρ (% of parameters removed by SVD-LLM)\n0% = uncompressed")
    ax.set_ylabel("Perplexity on WikiText-2 (log scale)\nlower is better ↓")
    ax.set_title("OPT-125m: SVD-LLM, then weight quantization\n"
                 "(full WikiText-2 test set; GPTQ calibrated on 128 × 2048 C4 tokens)",
                 fontsize=10)
    ax.legend(fontsize=8.5, loc="upper left")
    save(fig, "G1_ppl_vs_ratio.png")


def fig_penalty(ppl, rhos):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.axhline(0, color="black", ls="--", lw=1.5, label="FP32 at the same ratio (0%)")
    for q, b, label, style in SETTINGS[1:]:
        xs = [r for r in rhos if (r, q, b) in ppl and (r, "none", 32) in ppl]
        ys = [(ppl[(r, q, b)] / ppl[(r, "none", 32)] - 1) * 100 for r in xs]
        ax.plot([100 * r for r in xs], ys, label=label, ms=6, **style)
        if b == 4:  # RTN labels above its points, GPTQ labels below, so equal values stay readable
            for x, y in zip(xs, ys):
                if q == "rtn":
                    off, ha, va = (0, 8), "center", "bottom"
                elif y < 30:  # near the 8-bit lines: put the label beside the point
                    off, ha, va = ((-9, 3), "right", "bottom") if x > 0.5 else ((9, 3), "left", "bottom")
                else:
                    off, ha, va = (0, -10), "center", "top"
                ax.annotate(f"{y:+.0f}%", (100 * x, y), textcoords="offset points",
                            xytext=off, ha=ha, va=va, fontsize=7.5, color=style["color"])
    ax.set_xticks([100 * r for r in rhos])
    ax.grid(alpha=0.25)
    ax.set_xlabel("compression ratio ρ (% of parameters removed by SVD-LLM)\n0% = uncompressed")
    ax.set_ylabel("perplexity increase from quantization (%)\nlower is better ↓")
    ax.set_title("How much quantization hurts, relative to the unquantized model\n"
                 "(OPT-125m, full WikiText-2 test set)", fontsize=10)
    ax.set_ylim(-20, 175)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3,
              frameon=False)
    save(fig, "G2_quant_penalty.png")


def fig_ppl_1(ppl, rhos):
    """G1.1: G1 in the shared encoding (../plot_style.py)."""
    import sys
    sys.path.insert(0, str(HERE.parent))
    import plot_style as ps
    base = ppl[(0.0, "none", 32)]
    fig, ax = plt.subplots(figsize=ps.FIGSIZE_1)
    ps.baseline(ax, base)
    for q, b in ps.PREC:
        pts = [r for r in rhos if (r, q, b) in ppl]
        ax.plot([ps.pct(r) for r in pts], [ppl[(r, q, b)] for r in pts],
                **ps.style("host", "svd_llm", q, b))
    ps.setup_axes(ax)
    ax.set_title("Experiment G: OPT-125m, SVD-LLM, then weight quantization\n"
                 "(full WikiText-2 test set; GPTQ on 128 × 2048 C4 tokens; "
                 "8-bit lines lie under FP32, within 3.5%)", fontsize=9)
    ps.encoding_legend(ax, ["host"], "svd_llm", list(ps.PREC), base, **ps.LEGEND_BELOW)
    save(fig, "G1.1_ppl_vs_ratio.png")


if __name__ == "__main__":
    ppl = load()
    rhos = sorted({k[0] for k in ppl})
    fig_ppl(ppl, rhos)
    fig_ppl_1(ppl, rhos)
    fig_penalty(ppl, rhos)
