#!/usr/bin/env python3
"""Helper files for the embryo target of v8, written to NEW paths (the larval files are never touched):
    data/expected_log_800_bal_embryo.npy   per-diagonal mean of log(balanced * scale + 1), training chroms
    data/bad_bins_800_bal_embryo.npz       bins ICE could not balance (weight NaN)
and it prints the embryo --matrix-scale to use.

How the embryo scale is chosen (so that the pseudocount "+1" means the same thing in both tissues):
    r = median over valid pixels of raw / balanced  (converts balanced values back to read counts)
    scale_embryo = 2621.2 * r_embryo / r_larval
i.e. the larval scale is kept, and the embryo scale is moved by the ratio of the two maps' count levels.
Both r are measured with the same code on the same training windows.

Usage (from the repo root; a few minutes, CPU):
    python3 scripts/make_embryo_aux.py
"""
import sys
import cooler, numpy as np, pandas as pd

LARVAL = "/cluster/work/boeva/Gambetta_collaboration/Micro-C/larval_brain_merge.mcool::resolutions/800"
EMBRYO = "data/embryo_yw.800.cool"
LARVAL_SCALE = 2621.2
BED = "data/windows_dm6_C523200_f1024.bed"
OUT_EXP = "data/expected_log_800_bal_embryo.npy"
OUT_BAD = "data/bad_bins_800_bal_embryo.npz"

if len(sys.argv) > 1:
    EMBRYO = sys.argv[1]

bed = pd.read_csv(BED, sep="\t", names=["chr", "start", "end"])
train = bed[~bed.chr.isin(["chr2L", "chrX"])].reset_index(drop=True)
sample = train.iloc[::10]                                     # every 10th training window for the scale


def count_ratio(path):
    c = cooler.Cooler(path)
    ratios = []
    for r in sample.itertuples():
        reg = f"{r.chr}:{r.start}-{r.end}"
        raw = c.matrix(balance=False).fetch(reg).astype(float)
        bal = c.matrix(balance=True).fetch(reg)
        ok = np.isfinite(bal) & (bal > 0) & (raw > 0)
        ratios.append(raw[ok] / bal[ok])
    return float(np.median(np.concatenate(ratios)))


r_lar, r_emb = count_ratio(LARVAL), count_ratio(EMBRYO)
scale = LARVAL_SCALE * r_emb / r_lar
print(f"median raw/balanced: larval {r_lar:.1f}, embryo {r_emb:.1f}")
print(f"==> embryo --matrix-scale {scale:.1f}   (larval stays {LARVAL_SCALE})")

c = cooler.Cooler(EMBRYO)
assert "weight" in c.bins().columns, "no 'weight' column: run `cooler balance` first"
w = c.bins()[:]
bad = ~np.isfinite(w["weight"].values)
M = np.stack([np.log(np.nan_to_num(c.matrix(balance=True).fetch(f"{r.chr}:{r.start}-{r.end}"), nan=0.0) * scale + 1.0)
              for r in train.itertuples()])
N = M.shape[-1]
d = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])
G = np.stack([~bad[((w.chrom == r.chr) & (w.start >= r.start) & (w.start < r.end)).values]
              for r in train.itertuples()])
G2 = G[:, :, None] & G[:, None, :]
prof = np.array([M[:, d == k][G2[:, d == k]].mean() for k in range(N)])
np.save(OUT_EXP, prof)
np.savez(OUT_BAD, chrom=w.chrom.astype(str).values, start=w.start.values, bad=bad)
print(f"wrote {OUT_EXP}: {prof[:4].round(3)} ... {prof[-2:].round(3)}")
print(f"wrote {OUT_BAD}: bad bins {bad.sum()} / {len(bad)} = {100 * bad.mean():.1f}%")
lar = np.load("data/expected_log_800_bal.npy")
print(f"for comparison, larval expected: {lar[:4].round(3)} ... {lar[-2:].round(3)}")