"""
Plots for Experiment I (supervisor's question 2): symmetries of the factorization,
W = (A M)(M^-1 B), applied before 4-bit quantization.

Reads (one JSON line per file; fields used: ppl, base, rho, quant, wbits,
fisher_nsamples, symmetry_stats.mean_rotation_distance):
  ../results/I/*.jsonl       OPT-125m runs (run_i.sbatch), file name = run id
  ../results/I13b/*.jsonl    OPT-1.3B runs (run_i_13b.sbatch)
  ../results/opt13b/*.jsonl  OPT-1.3B baselines from Experiments G and H (N = 16384)
Writes I_factor_symmetry/plots/:
  I1_transforms.png          baseline vs beta = 0.25 vs rotation, both models,
                             RTN and GPTQ 4-bit; FP32 of each checkpoint dashed
  I2_beta_sweep_125m.png     perplexity vs beta (stored split beta = 0.5), OPT-125m
  I3_rotation_strength_125m.png  perplexity vs distance of the rotation from the
                             identity, OPT-125m

Run by hand with the main venv (has matplotlib):
  ../../.venv/bin/python plot_i.py
"""

import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
OUT = HERE / "plots"
KEYS = [("svd_llm", 0.8), ("surgeon_upd", 0.8), ("surgeon_sel", 0.8),
        ("svd_llm", 0.6), ("surgeon_upd", 0.6), ("surgeon_sel", 0.6)]
LABEL = {"svd_llm": "SVD-LLM", "surgeon_upd": "Surgeon (U)", "surgeon_sel": "Surgeon (S)"}
MCOLOR = {"svd_llm": "#4d4d4d", "surgeon_upd": "#e8a33d", "surgeon_sel": "#c8433a"}
QS = [("rtn4", "RTN 4-bit"), ("gptq4", "GPTQ 4-bit")]
TCOLOR = {"none": "#b0b0b0", "beta": "#5aa0d0", "rot": "#2a9d8f"}
PLAIN = FuncFormatter(lambda v, _: f"{v:,.0f}")


def rho(r):
    return int(round(100 * (1 - r)))


def load_dir(d):
    out = {}
    for f in (RES / d).glob("*.jsonl"):
        lines = [l for l in f.read_text().splitlines() if l.strip()]
        out[f.stem] = json.loads(lines[-1])
    return out


def cells():
    """{model: {(base, ratio, q): dict(base, fp32, beta, rot=[...])}}"""
    i125, i13 = load_dir("I"), load_dir("I13b")
    g13 = {}
    for f in (RES / "opt13b").glob("*.jsonl"):
        for l in f.read_text().splitlines():
            r = json.loads(l)
            if r["base"] in ("svd_llm", "dense") or r.get("fisher_nsamples") == 16384:
                g13[(r["base"], r["rho"], r["quant"], r["wbits"])] = r["ppl"]
    out = {"OPT-125m": {}, "OPT-1.3B": {}}
    for b, r in KEYS:
        k = f"{b}_r{r}"
        for q, _ in QS:
            out["OPT-125m"][(b, r, q)] = dict(
                base=i125[f"s1_{k}_{q}"]["ppl"], fp32=i125[f"s1_{k}_none32"]["ppl"],
                beta=i125[f"s2_{k}_{q}_beta0.25"]["ppl"],
                rot=[i125[f"s3_{k}_{q}_rot{s}"]["ppl"] for s in range(3)])
            qq, wb = q[:-1], int(q[-1])
            out["OPT-1.3B"][(b, r, q)] = dict(
                base=g13[(b, round(1 - r, 4), qq, wb)], fp32=g13[(b, round(1 - r, 4), "none", 32)],
                beta=i13[f"beta_{k}_{q}_beta0.25"]["ppl"],
                rot=[i13[f"rot_{k}_{q}_rot{s}"]["ppl"] for s in range(3)])
    return out, i125


def log_axes(ax):
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(PLAIN)
    # also label the 2x and 5x minor ticks, so values can be read off narrow ranges
    ax.yaxis.set_minor_formatter(FuncFormatter(
        lambda v, _: f"{v:,.0f}" if f"{v:.0e}"[0] in "25" else ""))
    ax.grid(axis="y", which="both", alpha=0.2)


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote I_factor_symmetry/plots/{name}")


def fig_transforms(c):
    w = 0.26
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))
    for row, model in enumerate(["OPT-125m", "OPT-1.3B"]):
        for col, (q, qlabel) in enumerate(QS):
            ax = axes[row, col]
            for x, (b, r) in enumerate(KEYS):
                d = c[model][(b, r, q)]
                rm = st.mean(d["rot"])
                vals = [("none", d["base"]), ("beta", d["beta"]), ("rot", rm)]
                for j, (t, v) in enumerate(vals):
                    xx = x + (j - 1) * w
                    kw = {}
                    if t == "rot":
                        kw = dict(yerr=[[rm - min(d["rot"])], [max(d["rot"]) - rm]],
                                  capsize=2, error_kw=dict(lw=0.9))
                    ax.bar(xx, v, w, color=TCOLOR[t], **kw)
                    if t != "none":
                        top = max(d["rot"]) if t == "rot" else v
                        ax.text(xx, top * 1.06, f"{(v / d['base'] - 1) * 100:+.0f}%",
                                ha="center", va="bottom", fontsize=6.5)
                ax.hlines(d["fp32"], x - 1.5 * w, x + 1.5 * w, colors="black", ls="--", lw=1.1)
            ax.axvline(2.5, color="black", lw=0.6, alpha=0.4)
            ax.set_xticks(range(len(KEYS)),
                          [f"{LABEL[b]}\nρ = {rho(r)}%" for b, r in KEYS], fontsize=8)
            log_axes(ax)
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi * 1.6)
            ax.set_title(f"{model}, {qlabel}", fontsize=10)
        axes[row, 0].set_ylabel("Perplexity on WikiText-2 (log scale)\nlower is better ↓")
    handles = [plt.Rectangle((0, 0), 1, 1, color=TCOLOR["none"], label="stored factors (β = 0.5)"),
               plt.Rectangle((0, 0), 1, 1, color=TCOLOR["beta"], label="β = 0.25: A = UΣ^0.25, B = Σ^0.75 Vᵀ"),
               plt.Rectangle((0, 0), 1, 1, color=TCOLOR["rot"],
                             label="random rotation (AR)(RᵀB): mean of 3 seeds, bar = min–max"),
               Line2D([], [], color="black", ls="--", lw=1.1, label="same checkpoint in FP32")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8.5, frameon=False,
               bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Experiment I: does a symmetry of the factorization reduce 4-bit quantization damage?\n"
                 "(full WikiText-2 test set; % = change against the stored factors; "
                 "Surgeon Fisher N = 6144 on OPT-125m, 16384 on OPT-1.3B)", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, "I1_transforms.png")


def fig_beta(i125):
    betas = [0, 0.25, 0.5, 0.75, 1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (q, qlabel) in zip(axes, QS):
        for b, r in KEYS:
            k = f"{b}_r{r}"
            ys = [i125[f"s1_{k}_{q}"]["ppl"] if x == 0.5 else
                  i125[f"s2_{k}_{q}_beta{x:g}"]["ppl"] for x in betas]
            ax.plot(betas, ys, color=MCOLOR[b], ls="-" if r == 0.8 else "--", marker="o", ms=4,
                    lw=1.6, label=f"{LABEL[b]}, ρ = {rho(r)}%")
        ax.axvline(0.5, color="black", lw=0.8, alpha=0.4)
        ax.set_xticks(betas)
        ax.set_xlabel("β: A = UΣ^β, B = Σ^(1−β) Vᵀ   (stored factors: β = 0.5)")
        log_axes(ax)
        ax.set_title(qlabel, fontsize=10)
    axes[0].set_ylabel("Perplexity on WikiText-2 (log scale)\nlower is better ↓")
    axes[1].legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.suptitle("Experiment I, OPT-125m: moving the singular values between the two factors",
                 fontsize=10)
    fig.tight_layout()
    save(fig, "I2_beta_sweep_125m.png")


def fig_strength(i125):
    keys = [("svd_llm", 0.8), ("surgeon_sel", 0.8), ("svd_llm", 0.6), ("surgeon_sel", 0.6)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, (q, qlabel) in zip(axes, QS):
        for b, r in keys:
            k = f"{b}_r{r}"
            xs, ys, lo, hi = [0.0], [i125[f"s1_{k}_{q}"]["ppl"]], [0.0], [0.0]
            for a in ["0.5", "1", "2"]:
                runs = [i125[f"s4_{k}_{q}_ang{a}_rot{s}"] for s in range(3)]
                v = [x["ppl"] for x in runs]
                xs.append(st.mean(x["symmetry_stats"]["mean_rotation_distance"] for x in runs))
                ys.append(st.mean(v)); lo.append(ys[-1] - min(v)); hi.append(max(v) - ys[-1])
            style = dict(color=MCOLOR[b], ls="-" if r == 0.8 else "--", lw=1.6)
            ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", ms=4, capsize=2,
                        label=f"{LABEL[b]}, ρ = {rho(r)}%", **style)
            full = [i125[f"s3_{k}_{q}_rot{s}"] for s in range(3)]
            # step-3 runs predate the distance field; a Haar rotation measured 1.00
            fx = st.mean(x["symmetry_stats"].get("mean_rotation_distance") or 1.0 for x in full)
            ax.plot([fx], [st.mean(x["ppl"] for x in full)], marker="*", ms=11,
                    color=MCOLOR[b], ls="none")
        ax.set_xlabel("distance of the rotation from the identity, ‖R − I‖_F / √(2r)\n"
                      "(0 = no rotation; angles 0.5, 1, 2; ★ = full random rotation)")
        log_axes(ax)
        ax.set_title(qlabel, fontsize=10)
    axes[0].set_ylabel("Perplexity on WikiText-2 (log scale)\nlower is better ↓")
    axes[1].legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.suptitle("Experiment I, OPT-125m: how strong must the rotation be?\n"
                 "(mean of 3 seeds, bars = min–max)", fontsize=10)
    fig.tight_layout()
    save(fig, "I3_rotation_strength_125m.png")


if __name__ == "__main__":
    c, i125 = cells()
    fig_transforms(c)
    fig_beta(i125)
    fig_strength(i125)
