#!/usr/bin/env python3
"""Replicate ceiling for the TAD-boundary benchmark.

Idea: split the reads of the experiment into two halves (h1, h2; made earlier with
scripts/replicate_ceiling.py split). Treat h1 as if it were a model's prediction and h2 as the
observation, and score it with exactly the same code as every model (scripts/tad_eval.py).
h1 knows everything that is real in the data and nothing about h2's noise, so it is what a
"perfect model" looks like under this metric. Because each half has only half the reads, this is a
slightly pessimistic (conservative) ceiling.

Step 1 (this script): write a pseudo-dump with pred = h1, obs = h2 on the SAME windows and masks
as a model dump (taken from --template-dump), then run tad_eval.py on it and print a summary.

Usage (repo root):
  python3 scripts/tad_ceiling.py \
      --template-dump /cluster/work/boeva/wangyiz/Chiron3D/dump_dcnn_v4c_s80_chrX \
      --cool1 data/lbm.800.h1.cool --cool2 data/lbm.800.h2.cool \
      --gt data/TableS3_boundaries.xlsx --out results/tad/ceiling_h1_h2_chrX
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np
import pandas as pd
import cooler


def open_balanced(path):
    c = cooler.Cooler(path)
    if "weight" not in c.bins().columns:
        sys.exit(f"{path} has no balancing weights. Balance it once (same as the full map), e.g.:\n"
                 f"  cooler balance -p 8 {path}")
    return c


def chrom_name(c, chrom):
    if chrom in c.chromnames:
        return chrom
    alt = chrom[3:] if chrom.startswith("chr") else "chr" + chrom
    if alt in c.chromnames:
        return alt
    sys.exit(f"{chrom} not in {c.filename}")


def fetch_log(c, chrom, s, e, scale):
    """Same transform as the training target / model dumps: log(balanced * scale + 1); NaN where unbalanced."""
    m = np.asarray(c.matrix(balance=True).fetch(f"{chrom_name(c, chrom)}:{s}-{e}"), dtype=np.float64)
    bad = ~np.isfinite(m)
    return np.log(np.nan_to_num(m, nan=0.0) * scale + 1.0).astype(np.float32), bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template-dump", required=True, help="any model dump of the chromosome (gives windows + masks)")
    ap.add_argument("--cool1", required=True, help="half 1 (plays the prediction)")
    ap.add_argument("--cool2", required=True, help="half 2 (plays the observation)")
    ap.add_argument("--matrix-scale", type=float, default=2621.2)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True, help="tad_eval output directory, e.g. results/tad/ceiling_h1_h2_chrX")
    ap.add_argument("--tag", default="ceiling_h1_vs_h2")
    ap.add_argument("--radius-bp", type=int, nargs="+", default=[8000, 4000])
    a = ap.parse_args()

    c1, c2 = open_balanced(a.cool1), open_balanced(a.cool2)
    tfile = sorted(glob.glob(os.path.join(a.template_dump, "matrices_*.npz")))
    if not tfile:
        sys.exit(f"no matrices_*.npz in {a.template_dump}")
    dump_dir = a.out.rstrip("/") + "_dump"
    os.makedirs(dump_dir, exist_ok=True)

    for f in tfile:
        z = np.load(f, allow_pickle=True)
        res, n = int(z["resolution"]), len(z["region_start"])
        assert c1.binsize == res and c2.binsize == res, f"cooler bin size must be {res}"
        K = z["mask"].copy() if "mask" in z.files else np.ones(z["obs"].shape, bool)
        P = np.zeros(z["obs"].shape, np.float16); O = np.zeros_like(P)
        for w in range(n):
            ch, s, e = str(z["chrom"][w]), int(z["region_start"][w]), int(z["region_end"][w])
            m1, b1 = fetch_log(c1, ch, s, e, a.matrix_scale)
            m2, b2 = fetch_log(c2, ch, s, e, a.matrix_scale)
            P[w], O[w] = m1, m2
            K[w] &= ~(b1 | b2)                       # also drop pixels a half could not balance
        extra = 100 * (z["mask"].mean() - K.mean()) if "mask" in z.files else 0.0
        np.savez_compressed(os.path.join(dump_dir, os.path.basename(f)), pred=P, obs=O, mask=K,
                            chrom=z["chrom"], region_start=z["region_start"], region_end=z["region_end"],
                            resolution=z["resolution"], n_bins=z["n_bins"])
        print(f"[dump] {os.path.basename(f)}: {n} windows, pred = {a.cool1}, obs = {a.cool2}; "
              f"{extra:.1f}% more pixels masked than in the template")

    # same scoring code as for every model
    here = os.path.dirname(os.path.abspath(__file__))
    cmd = [sys.executable, os.path.join(here, "tad_eval.py"), "--chiron-dump", dump_dir, "--tag", a.tag,
           "--gt", a.gt, "--out", a.out, "--radius-bp", *map(str, a.radius_bp)]
    print("[run]", " ".join(cmd)); subprocess.run(cmd, check=True)

    # summary + two extra, GT-free numbers
    sys.path.insert(0, here)
    from tad_eval import match, prf                                   # noqa: E402
    S = json.load(open(os.path.join(a.out, "tad_summary.json")))
    print("\n================ replicate ceiling (h1 scored like a model, h2 = observation) ================")
    for rkey, R in S["radii"].items():
        for chrom, c in R["per_chrom"].items():
            p, o = c["pred"], c["obs"]
            r_half = c["IS_pearson_pred_vs_obs"]
            r_ceil = float(np.sqrt(2 * r_half / (1 + r_half)))        # Spearman-Brown, then sqrt: perfect model vs full-depth data
            d = os.path.join(a.out, rkey)
            c1_ = pd.read_csv(os.path.join(d, f"calls_pred_{chrom}.tsv"), sep="\t").position.to_numpy(float)
            c2_ = pd.read_csv(os.path.join(d, f"calls_obs_{chrom}.tsv"), sep="\t").position.to_numpy(float)
            tp, fp, fn, _ = match(np.sort(c1_), np.sort(c2_), c["tol_bp"])
            rep_f1 = prf(tp, fp, fn)[2]
            extra = dict(call_reproducibility_f1=rep_f1, IS_pearson_half_vs_half=r_half, IS_pearson_ceiling_full_depth=r_ceil)
            c["ceiling_extra"] = extra
            print(f"\n{chrom}, radius {c['radius_bp']} bp, {c['n_gt_covered']} GT boundaries covered")
            print(f"  F1 vs TableS3        : h1 {p['matched_count']['f1']:.3f} | h2 {o['matched_count']['f1']:.3f}   "
                  f"(models: compare with h1; chance {p['matched_count']['chance_precision']:.2f})")
            print(f"  depth ratio h1 / h2  : {p['depth_ratio_pred_over_obs']:.2f}        (a perfect model: about 1)")
            print(f"  strength rho         : h1 {p['strength_rho']:+.3f} | h2 {o['strength_rho']:+.3f}")
            print(f"  IS Pearson h1 vs h2  : {r_half:.3f}  -> ceiling for a perfect model vs the full-depth map: {r_ceil:.3f}")
            print(f"  h1 calls vs h2 calls : F1 {rep_f1:.3f}   (how reproducible boundary calling itself is, no TableS3 involved)")
    json.dump(S, open(os.path.join(a.out, "tad_summary.json"), "w"), indent=1, default=float)
    print(f"\n[write] {a.out}/tad_summary.json (+ ceiling_extra)   pseudo-dump: {dump_dir}")


if __name__ == "__main__":
    main()