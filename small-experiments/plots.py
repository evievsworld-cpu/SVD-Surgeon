"""
Plot the small-experiment results from results/*.jsonl into plots/*.png.

Usage:
  ../.venv/bin/python plots.py

Figures:
  0_lines.png          Experiment D as a line plot: PPL vs. ratio, baseline in black
  1_full_test.png      Experiment D: methods per ratio on the full test set
  2_obs_scale.png      Experiment B: perplexity vs. obs_scale, per ratio
  3_fisher_size.png    Experiment E: perplexity vs. number of Fisher samples
  4_damping.png        Experiment C: obs_damping 1e-5 vs. 1e-2 at ratio 0.8
  5_seeds.png          Experiment F: change vs. plain SVD across 5 calibration seeds
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "plots"

COLORS = {"svd": "#7f7f7f", "surgeon": "#1f77b4", "surgeon_sel": "#d62728"}
LABELS = {"svd": "Plain SVD", "surgeon": "Surgeon (update)",
          "surgeon_sel": "Surgeon (update + selection)"}
PLAIN = FuncFormatter(lambda v, _: f"{v:,.0f}")


def load(name):
    path = RESULTS / name
    return [json.loads(l) for l in path.open() if l.strip()] if path.exists() else []


def runs(rows, **match):
    return [r for r in rows if all(r.get(k) == v for k, v in match.items())]


def log_axis(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(PLAIN)
    # Also label the 2x and 5x minor ticks, so panels without a power of 10 have numbers.
    ax.yaxis.set_minor_formatter(FuncFormatter(
        lambda v, _: f"{v:,.0f}" if f"{v:.0e}"[0] in "25" else ""))
    ax.grid(axis="y", which="both", alpha=0.25)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote plots/{name}")


def fig_full_test():
    rows = load("D_full_eval.jsonl")
    if not rows:
        return
    base = runs(rows, method="original")[0]["ppl"]
    ratios = sorted({r["ratio"] for r in rows if "ratio" in r}, reverse=True)
    methods = ["svd", "surgeon", "surgeon_sel"]
    width = 0.26
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for j, m in enumerate(methods):
        for i, ratio in enumerate(ratios):
            r = runs(rows, method=m, ratio=ratio)[0]
            x = i + (j - 1) * width
            ax.bar(x, r["ppl"], width, color=COLORS[m], label=LABELS[m] if i == 0 else None)
            note = f"{r['ppl']:,.0f}"
            if m != "svd":
                svd = runs(rows, method="svd", ratio=ratio)[0]["ppl"]
                note += f"\n{(r['ppl'] / svd - 1) * 100:+.0f}%"
            ax.text(x, r["ppl"] * 1.06, note, ha="center", va="bottom", fontsize=7.5)
    ax.axhline(base, color="black", ls=":", lw=1)
    ax.text(len(ratios) - 0.5, base * 1.08, f"uncompressed {base:.1f}",
            ha="right", fontsize=8)
    ax.set_xticks(range(len(ratios)),
                  [f"ratio {r}\n(obs_scale {runs(rows, method='surgeon', ratio=r)[0]['scale']})"
                   for r in ratios])
    log_axis(ax)
    ax.set_ylim(base * 0.7, max(r["ppl"] for r in rows) * 2.2)
    ax.set_ylabel("WikiText-2 perplexity (log scale)\nlower is better ↓")
    ax.set_title("OPT-125m, full WikiText-2 test set (lm_head dense, 128-sample Fisher)",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "1_full_test.png")


def fig_obs_scale():
    rows = load("B_skiplmhead.jsonl")
    if not rows:
        return
    ratios = sorted({r["ratio"] for r in rows}, reverse=True)
    ticks = [0.75, 1, 2, 5, 10, 20]
    fig, axes = plt.subplots(1, len(ratios), figsize=(11, 3.6), sharey=True)
    for ax, ratio in zip(axes, ratios):
        svd = runs(rows, method="svd", ratio=ratio)[0]["ppl"]
        ax.axhline(1.0, color=COLORS["svd"], ls="--", lw=1.5,
                   label="Plain SVD (= 1×)")
        for m in ("surgeon", "surgeon_sel"):
            rs = sorted(runs(rows, method=m, ratio=ratio), key=lambda r: r["scale"])
            ax.plot([r["scale"] for r in rs], [r["ppl"] / svd for r in rs], "o-",
                    color=COLORS[m], label=LABELS[m])
        ax.set_yscale("log")
        ax.set_yticks(ticks, [f"{t:g}×" for t in ticks])
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.grid(axis="y", alpha=0.25)
        ax.set_xticks([0.25, 0.5, 1.0])
        ax.set_xlabel("obs_scale (OBS step size)")
        ax.set_title(f"ratio {ratio}  (plain SVD PPL {svd:,.0f})", fontsize=10)
    axes[0].set_ylabel("perplexity relative to plain SVD (log scale)\nlower is better ↓")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Smaller OBS steps help; the default full step (1.0) is always worse "
                 "than plain SVD\n(Experiment B: lm_head dense, 128-sample Fisher, "
                 "first 20 test windows)", fontsize=10)
    fig.tight_layout()
    save(fig, "2_obs_scale.png")


def fig_fisher_size():
    rows = load("E_fisher_size.jsonl")
    if not rows:
        return
    sizes = sorted({r["fisher_nsamples"] for r in rows})
    svd = runs(rows, method="svd")[0]["ppl"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.axhline(svd, color=COLORS["svd"], ls="--", lw=1.5, label=f"Plain SVD ({svd:.0f})")
    shades = {0.25: "#f4a582", 0.5: "#d6604d", 1.0: "#67001f"}
    for s, c in shades.items():
        pts = sorted((r["fisher_nsamples"], r["ppl"])
                     for r in runs(rows, method="surgeon_sel", scale=s))
        ax.plot(*zip(*pts), "o-", color=c, label=f"Update + selection, obs_scale {s}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes, [str(n) for n in sizes])
    log_axis(ax)
    ax.set_xlabel("Fisher calibration samples (512 tokens each, nested sets, seed 3)")
    ax.set_ylabel("perplexity (log scale)\nlower is better ↓")
    ax.set_title("More calibration data does not steadily help; 512 samples is worst\n"
                 "(Experiment E: ratio 0.8, lm_head dense, first 20 test windows)",
                 fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "3_fisher_size.png")


def fig_damping():
    b = runs(load("B_skiplmhead.jsonl"), ratio=0.8)
    c = load("C_damp1e-2.jsonl")
    if not b or not c:
        return
    cases = [("surgeon", s) for s in (0.25, 0.5, 1.0)] + \
            [("surgeon_sel", s) for s in (0.25, 0.5, 1.0)]
    width = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, (m, s) in enumerate(cases):
        for j, (rows, damp, alpha) in enumerate(((b, "1e-5", 1.0), (c, "1e-2", 0.5))):
            r = runs(rows, method=m, scale=s)[0]
            ax.bar(i + (j - 0.5) * width, r["ppl"], width, color=COLORS[m], alpha=alpha,
                   edgecolor="black", lw=0.5,
                   label=f"obs_damping {damp}" if i == 0 else None)
    svd = runs(b, method="svd")[0]["ppl"]
    ax.axhline(svd, color=COLORS["svd"], ls="--", lw=1.5, label=f"Plain SVD ({svd:.0f})")
    ax.set_xticks(range(len(cases)),
                  [f"{'Update' if m == 'surgeon' else 'Upd+Sel'}\ns={s}" for m, s in cases])
    ax.set_ylim(400, 850)
    ax.yaxis.set_major_formatter(PLAIN)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylabel("perplexity\nlower is better ↓")
    ax.set_title("Stronger damping only softens the full step (s=1.0)\n"
                 "(Experiment C vs. B: ratio 0.8, lm_head dense, first 20 test windows; "
                 "solid = 1e-5, faded = 1e-2)", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "4_damping.png")


def fig_seeds():
    rows = load("F_seeds.jsonl")
    if not rows:
        return
    svd = {r["fisher_seed"]: r["ppl"] for r in runs(rows, method="svd")}
    cases = [(m, s) for m in ("surgeon", "surgeon_sel") for s in (0.25, 0.5, 1.0)]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.axhline(0, color=COLORS["svd"], ls="--", lw=1.5, label="Plain SVD (0%)")
    for i, (m, s) in enumerate(cases):
        rs = runs(rows, method=m, scale=s)
        ch = [(r["ppl"] / svd[r["fisher_seed"]] - 1) * 100 for r in rs]
        ax.scatter([i] * len(ch), ch, color=COLORS[m], alpha=0.6, s=30,
                   label=LABELS[m] + " (one dot per seed)" if s == 0.25 else None)
        mean = sum(ch) / len(ch)
        ax.plot([i - 0.25, i + 0.25], [mean, mean], color="black", lw=2)
        wins = sum(c < 0 for c in ch)
        ax.text(i, max(ch) + 2.5, f"{mean:+.1f}%\n{wins}/{len(ch)} wins",
                ha="center", fontsize=7.5)
    ax.set_xticks(range(len(cases)),
                  [f"{'Update' if m == 'surgeon' else 'Upd+Sel'}\ns={s}" for m, s in cases])
    ax.set_ylim(-30, 60)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylabel("perplexity change vs. plain SVD (%)\nlower is better ↓")
    ax.set_title("Selection helps on every calibration draw; the update alone does not\n"
                 "(Experiment F: 5 seeds x 128 samples, ratio 0.8, lm_head dense, "
                 "first 20 test windows; bar = mean)", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17),
              ncol=3, frameon=False)
    save(fig, "5_seeds.png")


def fig_lines():
    """GPTQ-style line plot: perplexity vs. ratio, uncompressed baseline in black."""
    rows = load("D_full_eval.jsonl")
    if not rows:
        return
    base = runs(rows, method="original")[0]["ppl"]
    ratios = sorted({r["ratio"] for r in rows if "ratio" in r}, reverse=True)
    styles = {
        "svd": dict(color="#3a75b0", ls=":", marker="s", lw=2),
        "surgeon": dict(color="#e8a33d", ls="-", marker="^", lw=1.5, alpha=0.8),
        "surgeon_sel": dict(color="#c8433a", ls="-", marker="s", lw=2),
    }
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for m in ("svd", "surgeon", "surgeon_sel"):
        ys = [runs(rows, method=m, ratio=r)[0]["ppl"] for r in ratios]
        ax.plot(ratios, ys, label=LABELS[m], ms=6, **styles[m])
    ax.plot(ratios, [base] * len(ratios), "o--", color="black", lw=2, ms=6,
            label=f"Uncompressed ({base:.1f})")
    ax.set_xticks(ratios, [f"{r}\n(s={runs(rows, method='surgeon', ratio=r)[0]['scale']})"
                           for r in ratios])
    ax.invert_xaxis()
    log_axis(ax)
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlabel("fraction of parameters kept per layer  (obs_scale used)")
    ax.set_ylabel("Perplexity on WikiText-2 (log scale)\nlower is better ↓")
    ax.set_title("OPT-125m, full WikiText-2 test set", fontsize=11)
    ax.legend(fontsize=8.5, loc="upper left")
    save(fig, "0_lines.png")


def fig_lines_1():
    """0_lines.1: Experiment D in the shared encoding (plot_style.py), so it can
    be read next to G1.1, H1.1 and H3.1."""
    import plot_style as ps
    rows = load("D_full_eval.jsonl")
    if not rows:
        return
    base = runs(rows, method="original")[0]["ppl"]
    ratios = sorted({r["ratio"] for r in rows if "ratio" in r}, reverse=True)
    xs = [0] + [ps.pct(1 - r) for r in ratios]
    methods = {"host": "svd", "U": "surgeon", "S": "surgeon_sel"}
    fig, ax = plt.subplots(figsize=ps.FIGSIZE_1)
    ps.baseline(ax, base)
    for role in ps.ROLE_ORDER:
        ys = [base] + [runs(rows, method=methods[role], ratio=r)[0]["ppl"] for r in ratios]
        ax.plot(xs, ys, **ps.style(role, "plain_svd", "none", 32))
    ps.setup_axes(ax)
    lam = ", ".join(f"{ps.pct(1 - r)}%: λ={runs(rows, method='surgeon', ratio=r)[0]['scale']}"
                    for r in ratios)
    ax.set_title("Experiment D: OPT-125m, plain-SVD host, FP32\n"
                 f"(full WikiText-2 test set; Fisher N = 128; step size {lam})", fontsize=9)
    ps.encoding_legend(ax, ps.LEGEND_ROLES, "plain_svd", [("none", 32)], base, **ps.LEGEND_BELOW)
    save(fig, "0_lines.1.png")


if __name__ == "__main__":
    fig_lines()
    fig_lines_1()
    fig_full_test()
    fig_obs_scale()
    fig_fisher_size()
    fig_damping()
    fig_seeds()
