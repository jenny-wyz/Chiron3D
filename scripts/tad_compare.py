#!/usr/bin/env python3
"""Compare several tad_eval.py runs on ONE chromosome and radius.

Usage (from the repo root):
  python3 scripts/tad_compare.py --chrom chrX --radius 8000 --out results/tad/compare_chrX_r8000 \
      results/tad/chiron_v4c_s80_chrX results/tad/chiron_v7a_w5_map_chrX results/tad/chiron_v7a_w5_head_chrX

Each positional argument is a tad_eval.py --out directory. The FIRST one is the reference (e.g. s80).
Writes:
  pileup.png        mean IS_norm around GT boundaries: real map (black) + every run's prediction
  track.png         the same 1.5 Mb stretch for every run, GT boundaries in blue
  hits_vs_ref.tsv   per run: GT boundaries found by both / only the reference / only this run / neither
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(run, chrom, radius):
    d = os.path.join(run, f"r{radius}")
    tr = np.load(os.path.join(d, f"tad_tracks_{chrom}.npz"))
    hits = pd.read_csv(os.path.join(d, f"gt_hits_{chrom}.tsv"), sep="\t")
    tag = json.load(open(os.path.join(run, "tad_summary.json")))["tag"]
    return tag, tr, hits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--chrom", required=True)
    ap.add_argument("--radius", type=int, default=8000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start-mb", type=float, default=None, help="start of the 1.5 Mb track window (default: as in tad_eval)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [load(r, a.chrom, a.radius) for r in a.runs]

    # 1. pile-up (each run on its own bin grid; x in kb, so different bin sizes overlay correctly)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for k, (tag, tr, _) in enumerate(runs):
        binbp = float(tr["edges_bp"][1] - tr["edges_bp"][0])
        W = int(round(20000 / binbp))
        gi = np.round(tr["gt_pos"] / binbp).astype(int)
        for key, style in (("ISn_obs", dict(color="k", lw=2.5, label="real map (obs)")),
                           ("ISn_pred", dict(lw=1.5, label=tag))):
            if key == "ISn_obs" and k > 0:
                continue                                         # draw obs once (from the reference run)
            if key not in tr.files:
                continue
            rows = [tr[key][g - W:g + W + 1] for g in gi if g - W >= 0 and g + W + 1 <= len(tr[key])]
            ax.plot(np.arange(-W, W + 1) * binbp / 1000, np.nanmean(np.stack(rows), 0), **style)
    ax.axhline(0, color="grey", lw=0.6); ax.axvline(0, color="grey", lw=0.6)
    ax.set(xlabel="distance from GT boundary (kb)", ylabel="mean IS_norm (log contact)",
           title=f"{a.chrom}, radius {a.radius // 1000} kb: pile-up at GT boundaries")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(a.out, "pileup.png"), dpi=130); plt.close(fig)

    # 2. track overlay
    tr0 = runs[0][1]; gpos = tr0["gt_pos"]; span = 1_500_000
    if a.start_mb is not None:
        s0 = int(a.start_mb * 1e6)
    else:
        starts = np.arange(0, max(1, int(tr0["edges_bp"][-1]) - span), span // 2)
        s0 = int(starts[int(np.argmax([((gpos >= s) & (gpos < s + span)).sum() for s in starts]))])
    fig, axes = plt.subplots(len(runs), 1, figsize=(14, 2.2 * len(runs)), sharex=True, layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, (tag, tr, _) in zip(axes, runs):
        e = tr["edges_bp"]; m = (e >= s0) & (e < s0 + span)
        ax.plot(e[m] / 1e6, tr["ISn_obs"][m], color="k", lw=0.8, label="obs")
        ax.plot(e[m] / 1e6, tr["ISn_pred"][m], color="tab:orange", lw=1.0, label=tag)
        for g in gpos[(gpos >= s0) & (gpos < s0 + span)]:
            ax.axvline(g / 1e6, color="tab:blue", alpha=0.3, lw=0.7)
        ax.set_ylabel("IS_norm"); ax.legend(fontsize=8, loc="lower right")
    axes[-1].set_xlabel(f"{a.chrom} (Mb)")
    fig.savefig(os.path.join(a.out, "track.png"), dpi=120); plt.close(fig)

    # 3. which GT boundaries each run finds, compared with the reference (matched-count calls)
    ref_tag, _, ref_hits = runs[0]
    rows = []
    for tag, _, h in runs[1:]:
        j = ref_hits[["position", "hit_pred"]].merge(h[["position", "hit_pred"]], on="position", suffixes=("_ref", ""))
        rows.append(dict(run=tag, reference=ref_tag, n_GT_common=len(j),
                         both=int((j.hit_pred_ref & j.hit_pred).sum()),
                         only_reference=int((j.hit_pred_ref & ~j.hit_pred).sum()),
                         only_this_run=int((~j.hit_pred_ref & j.hit_pred).sum()),
                         neither=int((~j.hit_pred_ref & ~j.hit_pred).sum())))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "hits_vs_ref.tsv"), sep="\t", index=False)
    print(df.to_string(index=False))
    print(f"[write] {a.out}/pileup.png  track.png  hits_vs_ref.tsv")


if __name__ == "__main__":
    main()