#!/usr/bin/env python3
"""
gap_ceiling.py  --  how much of the train-vs-test gap is real?

For each chromosome it puts three things side by side, on exactly the same pixels:
  1. the model's band skill   (1 - MSE / distance-decay MSE, as in eval_bands_masked.py)
  2. the replicate CEILING of that skill: what a perfect model could score on this chromosome,
     given how noisy this chromosome's map is
  3. share = skill / ceiling: the part of the achievable score the model reaches

How the ceiling is measured (no model involved):
  the reads were split into two halves (h1, h2; scripts/replicate_ceiling.py split, then cooler balance).
  r_half = Pearson between the two halves' log O/E maps in a band. The halves share the real signal
  and have independent noise, so r_half says how much of a half map is signal.
  Full-depth map (twice the reads):   signal share = 2 r_half / (1 + r_half)      (Spearman-Brown)
  A perfect model predicts the signal and none of the noise, so
      skill ceiling   = 2 r_half / (1 + r_half)
      Pearson ceiling = sqrt(skill ceiling)
  This treats noise as additive in log space; it is an approximation, good where counts are not tiny.

Usage (repo root, CPU, ~10 min, ~16 GB):
  python3 scripts/gap_ceiling.py --cool1 data/lbm.800.h1.cool --cool2 data/lbm.800.h2.cool \
      --model v7r_rc=dump_dcnn_v7r_rc --model v9_max=dump_dcnn_v9_max \
      --chroms chr3R chr2L chrX --out results/gap
  (--model takes tag=prefix; the dump read is <prefix>_<chrom>/matrices_<chrom>.npz)
"""
import argparse, json, os, sys
import numpy as np
import cooler

BANDS = [(1, 10), (10, 50), (50, 150), (150, None)]          # bins, same as eval_bands_masked.py


def open_balanced(path):
    if not os.path.exists(path):
        sys.exit(f"[STOP] {path} not found")
    c = cooler.Cooler(path)
    if "weight" not in c.bins().columns:
        sys.exit(f"[STOP] {path} has no balancing weights. Run once:  cooler balance -p 8 {path}")
    return c


def chrom_name(c, chrom):
    for n in (chrom, chrom[3:] if chrom.startswith("chr") else "chr" + chrom):
        if n in c.chromnames:
            return n
    sys.exit(f"[STOP] {chrom} not in {c.filename}")


def fetch_log(c, chrom, s, e, scale):
    """log(balanced * scale + 1), the space of the model dumps; second value marks unbalanced pixels."""
    m = np.asarray(c.matrix(balance=True).fetch(f"{chrom_name(c, chrom)}:{s}-{e}"), dtype=np.float64)
    bad = ~np.isfinite(m)
    return np.log(np.nan_to_num(m, nan=0.0) * scale + 1.0).astype(np.float32), bad


def diag_profile(M, K):
    """Mean over valid pixels at each separation k (pooled over windows). Returns (N,)."""
    N = M.shape[-1]
    prof = np.zeros(N, np.float64)
    for k in range(N):
        m = K.diagonal(k, axis1=1, axis2=2)
        prof[k] = M.diagonal(k, axis1=1, axis2=2)[m].mean() if m.any() else 0.0
    return prof


def band_masks(N):
    d = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])
    return d, [((d >= lo) & (d < (N if hi is None else hi))) for lo, hi in BANDS]


def load_dump(prefix, chrom):
    f = os.path.join(f"{prefix}_{chrom}", f"matrices_{chrom}.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f)
    K = z["mask"].astype(bool) if "mask" in z.files else np.ones(z["obs"].shape, bool)
    return dict(P=z["pred"].astype(np.float32), O=z["obs"].astype(np.float32), K=K,
                start=z["region_start"].astype(np.int64), res=int(z["resolution"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cool1", required=True)
    ap.add_argument("--cool2", required=True)
    ap.add_argument("--model", action="append", required=True, help="tag=dump_prefix (repeatable)")
    ap.add_argument("--chroms", nargs="+", default=["chr3R", "chr2L", "chrX"])
    ap.add_argument("--matrix-scale", type=float, default=2621.2)
    ap.add_argument("--out", default="results/gap")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    c1, c2 = open_balanced(a.cool1), open_balanced(a.cool2)
    models = [m.split("=", 1) for m in a.model]
    rows, res_json = [], {}

    for chrom in a.chroms:
        dumps = {t: load_dump(p, chrom) for t, p in models}
        have = [t for t, _ in models if dumps[t] is not None]
        for t, p in models:
            if dumps[t] is None:
                print(f"[{chrom}] {t}: no dump {p}_{chrom}/matrices_{chrom}.npz -> skipped")
        if not have:
            print(f"[{chrom}] no dump at all -> chromosome skipped"); continue
        T = dumps[have[0]]
        res, W, N = T["res"], T["O"].shape[0], T["O"].shape[-1]
        assert c1.binsize == res and c2.binsize == res, f"half coolers must have {res} bp bins"
        for t in have[1:]:
            assert np.array_equal(dumps[t]["start"], T["start"]), f"{t}: windows differ from {have[0]} on {chrom}"
        H1 = np.zeros((W, N, N), np.float32); H2 = np.zeros_like(H1)
        K = T["K"].copy()
        for t in have[1:]:
            K &= dumps[t]["K"]
        k0 = K.mean()
        for w in range(W):
            s = int(T["start"][w]); e = s + N * res
            H1[w], b1 = fetch_log(c1, chrom, s, e, a.matrix_scale)
            H2[w], b2 = fetch_log(c2, chrom, s, e, a.matrix_scale)
            K[w] &= ~(b1 | b2)
        print(f"\n[{chrom}] {W} windows; pixels used {K.mean():.1%} (model masks alone: {k0:.1%})")

        d, masks = band_masks(N)
        E1, E2 = diag_profile(H1, K)[d], diag_profile(H2, K)[d]
        O = T["O"]; EO = diag_profile(O, K)[d]
        res_json[chrom] = {}
        for (lo, hi), m in zip(BANDS, masks):
            name = f"{lo * res // 1000}-{(N if hi is None else hi) * res // 1000} kb"
            sel = K[:, m]
            x = (H1[:, m] - E1[m])[sel].astype(np.float64); y = (H2[:, m] - E2[m])[sel].astype(np.float64)
            r_half = float(np.corrcoef(x, y)[0, 1])
            ceil = 2 * r_half / (1 + r_half) if r_half > 0 else float("nan")
            o = (O[:, m] - EO[m])[sel].astype(np.float64)
            base = float((o ** 2).mean())
            entry = dict(r_half=r_half, skill_ceiling=ceil, pearson_ceiling=float(np.sqrt(ceil)) if ceil == ceil else float("nan"))
            for t in have:
                P = dumps[t]["P"]
                mse = float((((P[:, m] - O[:, m])[sel]).astype(np.float64) ** 2).mean())
                skill = 1 - mse / base
                EP = diag_profile(P, K)[d]
                p = (P[:, m] - EP[m])[sel].astype(np.float64)
                r = float(np.corrcoef(p, o)[0, 1])
                entry[t] = dict(skill=skill, share_of_ceiling=skill / ceil, pearson=r,
                                pearson_share=r / entry["pearson_ceiling"])
                rows.append((chrom, name, t, skill, ceil, skill / ceil, r, entry["pearson_ceiling"]))
            res_json[chrom][name] = entry
        del H1, H2

    json.dump(res_json, open(os.path.join(a.out, "gap_ceiling.json"), "w"), indent=1)
    with open(os.path.join(a.out, "gap_ceiling.tsv"), "w") as f:
        f.write("chrom\tband\tmodel\tskill\tskill_ceiling\tshare_of_ceiling\tpearson\tpearson_ceiling\n")
        for r in rows:
            f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.4f}\t{r[4]:.4f}\t{r[5]:.4f}\t{r[6]:.4f}\t{r[7]:.4f}\n")

    tags = [t for t, _ in models]
    print("\n================ skill, its ceiling, and share of ceiling reached ================")
    bands = list(dict.fromkeys(r[1] for r in rows))
    for b in bands:
        print(f"\nband {b}")
        print(f"  {'chrom':7s}{'ceiling':>9s}" + "".join(f"{t + ' skill':>16s}{'share':>8s}" for t in tags))
        for chrom in a.chroms:
            rr = {r[2]: r for r in rows if r[0] == chrom and r[1] == b}
            if not rr:
                continue
            ceil = next(iter(rr.values()))[4]
            print(f"  {chrom:7s}{ceil:9.3f}" + "".join(
                (f"{rr[t][3]:16.3f}{rr[t][5]:8.0%}" if t in rr else f"{'-':>16s}{'-':>8s}") for t in tags))
    print("""
How to read it:
  ceiling much lower on chrX than on chr3R  -> chrX is simply a noisier/harder target; part of the gap is not memorisation
  share on chr2L ~ share on chrX, both well below chr3R -> real generalisation gap (chr2L and chrX DNA never trained the weights)
  share on chr2L well above chrX            -> chrX is special (biology or depth); judge generalisation on chr2L too
  share on chr3R near 100%                  -> the model fits the training chromosome up to its noise limit
Note: chr2L picked the checkpoints (validation), so its numbers are slightly optimistic.""")
    print(f"[done] {a.out}/gap_ceiling.tsv")


if __name__ == "__main__":
    main()