"""
Turn results/*.jsonl into markdown tables for the report.

Usage:
  python summarize.py                 # print tables for all stages
  python summarize.py > results/tables.md
"""

import json
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
STAGES = [
    ("A_lmhead.jsonl", "Stage A: all linear layers compressed (incl. lm_head)"),
    ("B_skiplmhead.jsonl", "Stage B: lm_head kept dense"),
    ("C_damp1e-2.jsonl", "Stage C: lm_head kept dense, obs_damping = 1e-2"),
    ("D_full_eval.jsonl", "Stage D: full WikiText-2 test set, best settings"),
]
METHOD_NAMES = {"svd": "Plain SVD", "surgeon": "Surgeon (update)",
                "surgeon_sel": "Surgeon (update + selection)"}


def load(name):
    path = RESULTS / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def fmt(x):
    return f"{x:,.1f}" if x < 1e4 else f"{x:.2e}"


def grid_table(rows):
    """Rows: ratio; columns: SVD, then each Surgeon variant at each scale."""
    runs = [r for r in rows if r["method"] != "original"]
    if not runs:
        return "_no runs yet_\n"
    scales = sorted({r["scale"] for r in runs if r["method"] != "svd"})
    cols = [("svd", None)] + [(m, s) for m in ("surgeon", "surgeon_sel") for s in scales]
    cell = {(r["ratio"], r["method"], None if r["method"] == "svd" else r["scale"]): r["ppl"]
            for r in runs}
    hdr = ["Ratio"] + [METHOD_NAMES["svd"] if m == "svd" else
                       f"{'Upd' if m == 'surgeon' else 'Upd+Sel'} s={s}" for m, s in cols]
    out = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    for ratio in sorted({r["ratio"] for r in runs}, reverse=True):
        vals = {c: cell.get((ratio,) + c) for c in cols}
        present = [v for v in vals.values() if v is not None]
        best = min(present) if present else None
        line = [str(ratio)]
        for c in cols:
            v = vals[c]
            line.append("–" if v is None else (f"**{fmt(v)}**" if v == best else fmt(v)))
        out.append("| " + " | ".join(line) + " |")
    return "\n".join(out) + "\n"


def best_vs_svd(rows):
    """Per ratio: plain SVD vs. best Surgeon setting, with relative change."""
    by_ratio = defaultdict(list)
    for r in rows:
        if r["method"] != "original":
            by_ratio[r["ratio"]].append(r)
    out = ["| Ratio | Plain SVD | Best Surgeon | Setting | Change vs SVD |",
           "|---|---|---|---|---|"]
    for ratio in sorted(by_ratio, reverse=True):
        rs = by_ratio[ratio]
        svd = next((r for r in rs if r["method"] == "svd"), None)
        sur = [r for r in rs if r["method"] != "svd"]
        if not svd or not sur:
            continue
        b = min(sur, key=lambda r: r["ppl"])
        change = (b["ppl"] / svd["ppl"] - 1) * 100
        out.append(f"| {ratio} | {fmt(svd['ppl'])} | {fmt(b['ppl'])} | "
                   f"{METHOD_NAMES[b['method']]}, scale={b['scale']} | {change:+.1f}% |")
    return "\n".join(out) + "\n"


def main():
    for fname, title in STAGES:
        rows = load(fname)
        if not rows:
            continue
        print(f"### {title}\n")
        orig = next((r for r in rows if r["method"] == "original"), None)
        win = rows[-1].get("eval_windows")
        print(f"Eval: {'full test set' if win is None else f'first {win} windows of 2048 tokens'}."
              + (f" Uncompressed PPL: {orig['ppl']:.2f}." if orig else "") + "\n")
        print(grid_table(rows))
        print(best_vs_svd(rows))


if __name__ == "__main__":
    main()
