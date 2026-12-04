"""
Shared plot encoding for the small experiments, so figures from different
experiments can be read side by side. Used by the ".1" figures:
  plots/0_lines.1.png                         Experiment D (plots.py)
  G_svdllm_quant/plots/G1.1_ppl_vs_ratio.png  Experiment G (plot_g.py)
  H_surgeon_quant/plots/H1.1_ppl_vs_ratio.png Experiment H (plot_h.py)
  H_surgeon_quant/plots/H3.1_ppl_lines.png    Experiment H (plot_h.py)

Encoding, identical in every figure:
  black dashed horizontal line  uncompressed model, FP32
  colour                        precision: FP32 (grey), RTN / GPTQ 8-bit (light
                                blue / light red), RTN / GPTQ 4-bit (blue / red)
  line style + marker           method: host truncation (dotted, squares),
                                Surgeon (U) (dash-dot, triangles),
                                Surgeon (S) (solid, circles); U is drawn
                                thinner and on top of S, so both stay visible
                                where they overlap
  marker fill                   host: filled = SVD-LLM, hollow = plain SVD
  x axis                        compression ratio rho, % of parameters removed,
                                0-80%; rho = 0 is the uncompressed model in the
                                line's own precision
  y axis                        WikiText-2 perplexity, log scale, 20-5,000
"""

from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

XLIM = (-4, 84)
XTICKS = list(range(0, 81, 10))
YLIM = (20, 5000)
YTICKS = [20, 50, 100, 200, 500, 1000, 2000, 5000]
XLABEL = "compression ratio ρ (% of parameters removed)"
YLABEL = "Perplexity on WikiText-2 (log scale)\nlower is better ↓"
FIGSIZE_1 = (6.8, 4.6)
LEGEND_BELOW = dict(loc="upper center", bbox_to_anchor=(0.5, -0.16))

PREC = {  # (quant, wbits) -> (label, colour)
    ("none", 32): ("FP32", "#4d4d4d"),
    ("rtn", 8): ("RTN 8-bit", "#92c5de"),
    ("gptq", 8): ("GPTQ 8-bit", "#f4a582"),
    ("rtn", 4): ("RTN 4-bit", "#2166ac"),
    ("gptq", 4): ("GPTQ 4-bit", "#b2182b"),
}
HOST = {"plain_svd": "plain SVD", "svd_llm": "SVD-LLM"}
ROLE = {
    "host": dict(ls=":", marker="s", lw=2.0, ms=6, zorder=3),
    "U": dict(ls="-.", marker="^", lw=1.5, ms=5, zorder=4),
    "S": dict(ls="-", marker="o", lw=2.6, ms=6, zorder=3),
}
ROLE_ORDER = ["host", "S", "U"]  # draw order: U last, on top of S
LEGEND_ROLES = ["host", "U", "S"]
KEY_GREY = "#8c8c8c"


def pct(x):
    """Fraction -> whole percent, e.g. 1 - 0.9 -> 10."""
    return int(round(100 * x))


def _fill(host):
    return dict(markerfacecolor="white", markeredgewidth=1.4) if host == "plain_svd" else {}


def style(role, host, quant, wbits):
    """Keyword arguments for ax.plot()."""
    s = dict(ROLE[role])
    if (quant, wbits) == ("none", 32):
        s["zorder"] += 2  # FP32 above the quantized lines it overlaps
    s.update(color=PREC[(quant, wbits)][1], **_fill(host))
    return s


def label(role, host):
    return HOST[host] if role == "host" else f"Surgeon ({role}) on {HOST[host]}"


def baseline(ax, ppl):
    ax.axhline(ppl, color="black", ls="--", lw=1.6, zorder=2)


def setup_axes(ax, ylabel=True):
    ax.set_xlim(*XLIM)
    ax.set_xticks(XTICKS)
    ax.set_yscale("log")
    ax.set_ylim(*YLIM)
    ax.set_yticks(YTICKS)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which="major", alpha=0.25)
    ax.set_xlabel(XLABEL)
    if ylabel:
        ax.set_ylabel(YLABEL)


def encoding_legend(target, roles, host, precs, base_ppl, **kw):
    """One legend in two columns: the baseline and the methods (grey, told
    apart by line style) and the precisions (told apart by colour).
    target is an Axes or a Figure."""
    col1 = [Line2D([], [], color="black", ls="--", lw=1.6,
                   label=f"uncompressed, FP32 ({base_ppl:.1f})")]
    for r in roles:
        st = {k: v for k, v in ROLE[r].items() if k != "zorder"}
        col1.append(Line2D([], [], color=KEY_GREY, label=label(r, host), **st, **_fill(host)))
    col2 = [Line2D([], [], color=PREC[p][1], lw=3, label=PREC[p][0]) for p in precs]
    n = max(len(col1), len(col2))

    def pad(col):
        return col + [Line2D([], [], alpha=0, label=" ") for _ in range(n - len(col))]

    return target.legend(handles=pad(col1) + pad(col2), ncol=2, fontsize=8, frameon=False,
                         title="line style = method   ·   colour = precision",
                         title_fontsize=8, **kw)
