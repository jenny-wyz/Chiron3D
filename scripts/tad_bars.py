#!/usr/bin/env python3
"""One figure: every model's TAD-boundary score next to chance and the ceiling.

Usage (repo root):
  python3 scripts/tad_bars.py --chrom chrX --radius 8000 \
      --ceiling results/tad/ceiling_h1_h2_chrX --out results/tad/bars_chrX_r8000.png \
      results/tad/chiron_v4c_s80_chrX results/tad/chiron_v7a_w10_map_chrX results/tad/chiron_v7a_w10_head_chrX

Positional arguments: tad_eval.py output directories, in the order to plot (name=dir sets a label).
Three panels (F1, depth ratio, strength rho). Lines:
  green dashed  = replicate ceiling: half of the reads (h1) scored like a model (from tad_ceiling.py)
  black solid   = the full real map scored like a model (limit of the recipe; taken from the FIRST run)
  grey dotted   = chance (F1 panel only)
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(run, chrom, radius):
    name, path = run.split("=", 1) if "=" in run else (None, run)
    S = json.load(open(os.path.join(path, "tad_summary.json")))
    c = S["radii"][f"r{radius}"]["per_chrom"][chrom]
    return (name or S["tag"].replace("chiron_", "").replace("chim_", "Chimaera ")), c


def vals(c, key):
    m = c[key]["matched_count"]
    return dict(F1=m["f1"], depth=c[key].get("depth_ratio_pred_over_obs", 1.0), rho=c[key]["strength_rho"],
                chance=m["chance_precision"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ceiling", required=True, help="output directory of tad_ceiling.py")
    ap.add_argument("--chrom", required=True)
    ap.add_argument("--radius", type=int, default=8000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    runs = [load(r, a.chrom, a.radius) for r in a.runs]
    names = [n for n, _ in runs]
    V = [vals(c, "pred") for _, c in runs]
    full = vals(runs[0][1], "obs")                       # the full real map, same recipe
    _, cc = load(a.ceiling, a.chrom, a.radius)
    ceil = vals(cc, "pred")                              # h1 scored like a model
    chance = float(np.mean([v["chance"] for v in V]))

    panels = [("F1", "boundary F1 vs TableS3", full["F1"], ceil["F1"], chance),
              ("depth", "depth ratio (model dip / real dip)", 1.0, ceil["depth"], None),
              ("rho", "strength rho (ranks strong vs weak walls)", full["rho"], ceil["rho"], None)]
    fig, axes = plt.subplots(1, 3, figsize=(max(9, 1.1 * len(names) * 3), 4.2), layout="constrained")
    x = np.arange(len(names))
    for ax, (key, title, v_full, v_ceil, v_chance) in zip(axes, panels):
        y = [v[key] for v in V]
        ax.bar(x, y, color="tab:orange", width=0.65)
        for xi, yi in zip(x, y):
            ax.text(xi, yi + 0.01, f"{yi:.2f}", ha="center", va="bottom", fontsize=8)
        ax.axhline(v_full, color="k", lw=1.5, label=f"full real map {v_full:.2f}")
        ax.axhline(v_ceil, color="tab:green", lw=1.5, ls="--", label=f"replicate ceiling {v_ceil:.2f}")
        if v_chance is not None:
            ax.axhline(v_chance, color="grey", lw=1.2, ls=":", label=f"chance {v_chance:.2f}")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        top = max([v_full, v_ceil] + y)
        ax.set_ylim(min(0, min(y) - 0.05), top * 1.45)        # head-room so the legend never covers bars or lines
        ax.set_title(title, fontsize=10); ax.legend(fontsize=8, loc="upper left", ncol=1, frameon=False)
    fig.suptitle(f"{a.chrom}, insulation radius {a.radius // 1000} kb", fontsize=11)
    fig.savefig(a.out, dpi=140); plt.close(fig)

    print(f"{'model':28s} {'F1':>5s} {'% of replicate ceiling':>23s} {'depth ratio':>12s} {'rho':>6s}")
    for n, v in zip(names, V):
        print(f"{n:28s} {v['F1']:5.2f} {100 * v['F1'] / ceil['F1']:22.0f}% {v['depth']:12.2f} {v['rho']:6.2f}")
    print(f"{'replicate ceiling (h1)':28s} {ceil['F1']:5.2f} {100:22.0f}% {ceil['depth']:12.2f} {ceil['rho']:6.2f}")
    print(f"{'full real map':28s} {full['F1']:5.2f} {100 * full['F1'] / ceil['F1']:22.0f}% {1.0:12.2f} {full['rho']:6.2f}")
    print(f"{'chance':28s} {chance:5.2f}")
    print(f"[write] {a.out}")


if __name__ == "__main__":
    main()