#!/usr/bin/env python3
"""One consistent set of map metrics for every Chiron3D dump, for the "Chiron Versions" table.

For each dump directory (from evaluation.py --dump-matrices) and one chromosome (default chrX) it reports:
  MSE        mean over windows of the masked per-window MSE        (same as evaluation.py "MSE mean")
  ins_r      mean over windows of the interior insulation Pearson,  (same as evaluation.py "Pearson mean")
             radius 25 kb
  map_r      pooled Pearson over all valid pixels of all windows, separations 2 .. N-1
             (diagonals 0 and 1 excluded, as in the loss weights and in Chimaera)
  skill      1 - MSE / distance-decay MSE in the bands 0-8, 8-40, 40-120, 120-523 kb
             (same as eval_bands_masked.py, but on one chromosome only)

Usage (from the repo root):
    python3 scripts/version_metrics.py dump_dcnn_v4b_chrX dump_dcnn_v4c_s80_chrX ... \
        --chrom chrX --out results/versions/map_metrics_chrX.tsv
"""
import argparse, glob, os, sys
import numpy as np

sys.path.insert(0, os.getcwd())
from src.models.evaluation.metrics import insulation_corr_interior   # noqa: E402

BANDS = [(1, 10), (10, 50), (50, 150), (150, None)]


def load(dump, chrom):
    f = os.path.join(dump, f"matrices_{chrom}.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f)
    P = z["pred"].astype(np.float32)
    O = z["obs"].astype(np.float32)
    K = z["mask"].astype(bool) if "mask" in z.files else np.ones(O.shape, bool)
    return P, O, K, int(z["resolution"])


def metrics(P, O, K, res):
    W, N, _ = O.shape
    d = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])
    up = np.triu(np.ones((N, N), bool), k=0)

    mse_w = [((P[w] - O[w]) ** 2)[K[w]].mean() for w in range(W)]

    ins = []
    for w in range(W):
        r, _ = insulation_corr_interior(P[w], O[w], res=res, radius=25000)
        if np.isfinite(r):
            ins.append(r)

    sel = K & (up & (d >= 2))[None]
    p, o = P[sel].astype(np.float64), O[sel].astype(np.float64)
    map_r = float(np.corrcoef(p, o)[0, 1])

    prof = np.array([O[:, d == k][K[:, d == k]].mean() if K[:, d == k].any() else np.nan for k in range(N)])
    skill = []
    for lo, hi in BANDS:
        hi_ = N if hi is None else hi
        m = (d >= lo) & (d < hi_)
        s = K[:, m]
        mse = ((P[:, m] - O[:, m]) ** 2)[s].mean()
        base = ((np.broadcast_to(prof[d][m], O[:, m].shape) - O[:, m]) ** 2)[s].mean()
        skill.append(1 - mse / base)
    return dict(windows=W, MSE=float(np.mean(mse_w)), ins_r=float(np.mean(ins)), map_r=map_r,
                skill_0_8=skill[0], skill_8_40=skill[1], skill_40_120=skill[2], skill_120_523=skill[3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dumps", nargs="+")
    ap.add_argument("--chrom", default="chrX")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for dump in a.dumps:
        x = load(dump, a.chrom)
        if x is None:
            print(f"[skip] {dump}: no matrices_{a.chrom}.npz"); continue
        m = metrics(*x)
        m["dump"] = os.path.basename(os.path.normpath(dump))
        rows.append(m)
        print(f"{m['dump']:40s} n={m['windows']:3d}  MSE {m['MSE']:.4f}  ins_r {m['ins_r']:.3f}  map_r {m['map_r']:.3f}  "
              f"skill {m['skill_0_8']:+.3f} / {m['skill_8_40']:+.3f} / {m['skill_40_120']:+.3f} / {m['skill_120_523']:+.3f}")
    if a.out and rows:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        cols = ["dump", "windows", "MSE", "ins_r", "map_r", "skill_0_8", "skill_8_40", "skill_40_120", "skill_120_523"]
        with open(a.out, "w") as fh:
            fh.write("\t".join(cols) + "\n")
            for m in rows:
                fh.write("\t".join(str(m[c]) if c in ("dump", "windows") else f"{m[c]:.4f}" for c in cols) + "\n")
        print("wrote", a.out)


if __name__ == "__main__":
    main()