"""
Plots for Experiment H (SVD-Surgeon on SVD-LLM, then RTN/GPTQ), compared with
Experiment G (SVD-LLM alone). Uses only the N = 6144 Fisher runs of H.

Writes H_surgeon_quant/plots/:
  H1_ppl_vs_ratio.png    perplexity vs. compression ratio for SVD-LLM and
                         Surgeon (U), in FP32 and after 4-bit RTN / GPTQ
  H2_quant_penalty.png   perplexity increase caused by 4-bit quantization,
                         relative to the same checkpoint in FP32

Run with the main venv (has matplotlib):
  ../../.venv/bin/python plot_h.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
OUT = HERE / "plots"
N = 6144
RHOS = [0.2, 0.4, 0.6, 0.8]


def load():
    p = {}
    for line in (RES / "G_svdllm_quant.jsonl").open():
        r = json.loads(line)
        p[(r["base"], r["rho"], r["quant"], r["wbits"])] = r["ppl"]
    for line in (RES / "H_surgeon_quant.jsonl").open():
        r = json.loads(line)
        if r.get("fisher_nsamples") == N:
            p[(r["base"], r["rho"], r["quant"], r["wbits"])] = r["ppl"]
    return p


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote H_surgeon_quant/plots/{name}")


def fig_ppl(p):
    quants = [("none", 32, "FP32", "black"), ("rtn", 4, "RTN 4-bit", "#3a75b0"),
              ("gptq", 4, "GPTQ 4-bit", "#c8433a")]
    methods = [("svd_llm", "SVD-LLM", ":", "s", 1.8), ("surgeon_upd", "SVD-Surgeon (U)", "-", "o", 2.2)]
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    base = p[("dense", 0.0, "none", 32)]
    ax.axhline(base, color="gray", ls="--", lw=1, label=f"uncompressed, FP32 ({base:.1f})")
    xs = [100 * r for r in RHOS]
    for q, b, ql, c in quants:
        for m, ml, ls, mk, lw in methods:
            ax.plot(xs, [p[(m, r, q, b)] for r in RHOS], color=c, ls=ls, marker=mk, lw=lw, ms=5,
                    label=f"{ml}, {ql}")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(
        lambda v, _: f"{v:,.0f}" if f"{v:.0e}"[0] in "25" else ""))
    ax.set_xticks(xs)
    ax.grid(which="both", alpha=0.25)
    ax.set_xlabel("compression ratio ρ (% of parameters removed)")
    ax.set_ylabel("Perplexity on WikiText-2 (log scale)\nlower is better ↓")
    ax.set_title("OPT-125m: SVD-LLM vs. SVD-Surgeon (U) on SVD-LLM, then 4-bit quantization\n"
                 f"(full WikiText-2 test set; Surgeon Fisher N = {N})", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    save(fig, "H1_ppl_vs_ratio.png")


def fig_penalty(p):
    methods = [("svd_llm", "SVD-LLM", "#9e9e9e"), ("surgeon_upd", "Surgeon (U)", "#e8a33d"),
               ("surgeon_sel", "Surgeon (S)", "#c8433a")]
    w = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, (q, b, title) in zip(axes, [("rtn", 4, "RTN 4-bit"), ("gptq", 4, "GPTQ 4-bit")]):
        for j, (m, ml, c) in enumerate(methods):
            ys = [(p[(m, r, q, b)] / p[(m, r, "none", 32)] - 1) * 100 for r in RHOS]
            xs = [i + (j - 1) * w for i in range(len(RHOS))]
            ax.bar(xs, ys, w, color=c, label=ml)
            for x, y in zip(xs, ys):
                ax.text(x, y + 2, f"{y:.0f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(RHOS)), [f"{int(round(100 * r))}%" for r in RHOS])
        ax.set_xlabel("compression ratio ρ (% of parameters removed)")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 205)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("perplexity increase from quantization (%)\n"
                       "vs. the same checkpoint in FP32 · lower is better ↓")
    axes[0].legend(fontsize=8, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Does OBS compensation change sensitivity to 4-bit quantization?\n"
                 f"(OPT-125m, full WikiText-2 test set; Surgeon Fisher N = {N})", fontsize=10)
    fig.tight_layout()
    save(fig, "H2_quant_penalty.png")


def fig_lines(p):
    """GPTQ-paper style: one panel per precision, uncompressed model in black,
    one line per method. All lines start at rho = 0, where every method is the
    uncompressed model quantized the same way."""
    panels = [("none", 32, "FP32 (no quantization)"), ("rtn", 4, "RTN 4-bit"),
              ("gptq", 4, "GPTQ 4-bit")]
    methods = [("svd_llm", "SVD-LLM", dict(color="#3a75b0", ls=":", marker="s", lw=2)),
               ("surgeon_upd", "SVD-Surgeon (U): update only",
                dict(color="#e8a33d", ls="-", marker="^", lw=2)),
               ("surgeon_sel", "SVD-Surgeon (S): select + update",
                dict(color="#c8433a", ls="-", marker="o", lw=2))]
    dense = p[("dense", 0.0, "none", 32)]
    xs = [0] + [100 * r for r in RHOS]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, (q, b, title) in zip(axes, panels):
        start = p[("dense", 0.0, q, b)]
        ax.axhline(dense, color="black", ls="--", lw=1.8, zorder=1,
                   label=f"Uncompressed, FP32 ({dense:.1f})")
        for m, label, style in methods:
            ys = [start] + [p[(m, r, q, b)] for r in RHOS]
            ax.plot(xs, ys, ms=5, label=label, zorder=3, **style)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(
            lambda v, _: f"{v:,.0f}" if f"{v:.0e}"[0] in "25" else ""))
        ax.set_xticks(xs)
        ax.grid(which="both", alpha=0.25)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("compression ratio ρ (% of parameters removed)")
    axes[0].set_ylabel("Perplexity on WikiText-2 (log scale)\nlower is better ↓")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("OPT-125m: perplexity vs. compression ratio, without and with 4-bit quantization\n"
                 f"(full WikiText-2 test set; ρ = 0% is the uncompressed model; "
                 f"Surgeon Fisher N = {N})", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "H3_ppl_lines.png")


def _ps():
    import sys
    sys.path.insert(0, str(HERE.parent))
    import plot_style
    return plot_style


ROLE_BASE = {"host": "svd_llm", "U": "surgeon_upd", "S": "surgeon_sel"}
PRECS_H = [("none", 32), ("rtn", 4), ("gptq", 4)]


def _series(p, role, q, b):
    """rho = 0 point is the uncompressed model in the same precision."""
    return [p[("dense", 0.0, q, b)]] + [p[(ROLE_BASE[role], r, q, b)] for r in RHOS]


def fig_ppl_1(p):
    """H1.1: H1 with Surgeon (S) added, in the shared encoding (../plot_style.py)."""
    ps = _ps()
    base = p[("dense", 0.0, "none", 32)]
    xs = [0] + [ps.pct(r) for r in RHOS]
    fig, ax = plt.subplots(figsize=ps.FIGSIZE_1)
    ps.baseline(ax, base)
    for q, b in PRECS_H:
        for role in ps.ROLE_ORDER:
            ax.plot(xs, _series(p, role, q, b), **ps.style(role, "svd_llm", q, b))
    ps.setup_axes(ax)
    ax.set_title("Experiment H: OPT-125m, SVD-LLM vs. Surgeon on SVD-LLM, then 4-bit quantization\n"
                 f"(full WikiText-2 test set; Surgeon Fisher N = {N})", fontsize=9)
    ps.encoding_legend(ax, ps.LEGEND_ROLES, "svd_llm", PRECS_H, base, **ps.LEGEND_BELOW)
    save(fig, "H1.1_ppl_vs_ratio.png")


def fig_lines_1(p):
    """H3.1: H3 in the shared encoding (../plot_style.py)."""
    ps = _ps()
    base = p[("dense", 0.0, "none", 32)]
    xs = [0] + [ps.pct(r) for r in RHOS]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for i, (ax, (q, b)) in enumerate(zip(axes, PRECS_H)):
        ps.baseline(ax, base)
        for role in ps.ROLE_ORDER:
            ax.plot(xs, _series(p, role, q, b), **ps.style(role, "svd_llm", q, b))
        ps.setup_axes(ax, ylabel=(i == 0))
        ax.set_title(ps.PREC[(q, b)][0], fontsize=11)
    fig.suptitle("Experiment H: OPT-125m, perplexity vs. compression ratio, without and with "
                 "4-bit quantization\n(full WikiText-2 test set; ρ = 0% is the uncompressed model "
                 f"in the panel's precision; Surgeon Fisher N = {N})", fontsize=10)
    fig.tight_layout()
    ps.encoding_legend(fig, ps.LEGEND_ROLES, "svd_llm", PRECS_H, base,
                       loc="upper center", bbox_to_anchor=(0.5, 0.0))
    save(fig, "H3.1_ppl_lines.png")


if __name__ == "__main__":
    p = load()
    fig_ppl(p)
    fig_ppl_1(p)
    fig_penalty(p)
    fig_lines(p)
    fig_lines_1(p)
