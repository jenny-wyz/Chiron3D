#!/usr/bin/env python3
"""Is our embryo map the same data Chimaera trained on?

Chimaera's preprocessed file per chromosome is a stack of square tiles, shape (n_tiles, P, P, 1).
This script finds out how the tiles sit on the chromosome (pixel size, stride, start offset) by testing
the plausible geometries against our balanced 1 kb map, then reports the per-diagonal Spearman
correlation between their tiles and our map for the best geometry. Spearman is rank-based, so their
log / O/E / scaling transforms do not matter. Pixels equal to 0 in their tiles are treated as masked.

  same data      -> best geometry has per-diagonal Spearman roughly > 0.8 at short range
  different data -> all geometries low (< ~0.5)

Usage (from the repo root, CPU, a few minutes):
    python3 scripts/check_vs_chimaera.py \
        /cluster/work/boeva/wangyiz/chimaera_runs/published/dmel/Drosophila_melanogaster_preprocessed_Hi-C__len=80000_res=1000/chr2L_23513712.npy
"""
import sys
import cooler, numpy as np
from scipy.stats import spearmanr

npy = sys.argv[1]
ours = sys.argv[2] if len(sys.argv) > 2 else "data/embryo_yw.1000.cool"
chrom = npy.split("/")[-1].split("_")[0]
A = np.load(npy, allow_pickle=True).astype(np.float64)
A = A.reshape(A.shape[0], A.shape[1], A.shape[2])            # drop the trailing channel axis
T, P, _ = A.shape
A[A == 0] = np.nan                                            # 0 = masked in their preprocessing
sym = np.nanmean(np.abs(A[0] - A[0].T)) / (np.nanmean(np.abs(A[0])) + 1e-12)
print(f"published: {T} tiles of {P}x{P}, finite {np.isfinite(A).mean():.3f}, asymmetry {sym:.3f} (0 = symmetric square)")

c = cooler.Cooler(ours)
assert c.binsize == 1000, "expects the 1 kb embryo cool"
M = c.matrix(balance=True).fetch(chrom)
n = M.shape[0]
print(f"our map: {chrom}, {n} bins of 1 kb")


def tile_of_ours(k, stride, off, px):
    """our map cut and resampled to the same P x P grid as their tile k (px = their pixel size in kb)."""
    span = int(round(P * px))                                 # tile size in 1 kb bins
    s0 = off + k * stride
    if s0 < 0 or s0 + span > n:
        return None
    sub = M[s0:s0 + span, s0:s0 + span]
    if px == 1:
        return sub
    if px == 0.5:                                             # their pixels are 500 bp: repeat ours 2x2
        return np.kron(sub, np.ones((2, 2)))
    raise ValueError(px)


def score(stride, off, px, tiles, dmin=2, dmax=40):
    """mean over diagonals d of the Spearman correlation on diagonal d (pooled over tiles).
    Correlating each diagonal separately removes the distance decay, which would otherwise make
    any geometry look good."""
    per = {d: ([], []) for d in range(dmin, min(dmax, P))}
    for k in tiles:
        o = tile_of_ours(k, stride, off, px)
        if o is None:
            continue
        for d in per:
            a, b = np.diagonal(A[k], d), np.diagonal(o, d)
            ok = np.isfinite(a) & np.isfinite(b)
            per[d][0].append(a[ok]); per[d][1].append(b[ok])
    rs = []
    for d, (xa, ya) in per.items():
        if not xa:
            continue
        x, y = np.concatenate(xa), np.concatenate(ya)
        if len(x) > 50:
            rs.append(spearmanr(x, y)[0])
    return float(np.nanmean(rs)) if rs else np.nan


# candidate geometries: (pixel size in kb, stride in our 1 kb bins)
cands = []
for px in (1, 0.5):
    span = int(round(P * px))
    for stride in sorted({span // 2, span, 80, 40}):
        max_off = n - span - (T - 1) * stride
        if max_off < 0:
            continue
        cands.append((px, stride, max_off))
if not cands:
    sys.exit("no tiling geometry fits this many tiles on the chromosome; send this output to Claude")

probe = list(range(0, T, max(1, T // 15)))[:15]               # ~15 tiles spread along the chromosome
best = (-1, None)
for px, stride, max_off in cands:
    offs = range(0, max_off + 1, max(1, (max_off + 1) // 40)) if max_off > 40 else range(0, max_off + 1)
    r_off = [(score(stride, o, px, probe), o) for o in offs]
    r, o = max(((r if np.isfinite(r) else -1), o) for r, o in r_off)
    # refine around the best coarse offset
    for o2 in range(max(0, o - 3), min(max_off, o + 3) + 1):
        r2 = score(stride, o2, px, probe)
        if np.isfinite(r2) and r2 > r:
            r, o = r2, o2
    print(f"geometry: pixel {px * 1000:.0f} bp, stride {stride} kb, best start offset {o} kb -> Spearman {r:.3f}")
    if r > best[0]:
        best = (r, (px, stride, o))

r, (px, stride, off) = best
print(f"\nbest geometry: pixel {px * 1000:.0f} bp, tile {P * px:.0f} kb, stride {stride} kb, offset {off} kb")
alltiles = range(T)
per_d = [(d, score(stride, off, px, alltiles, d, d + 1)) for d in (2, 5, 10, 20, 40, 80) if d < P]
print("per-diagonal Spearman over all tiles: " + ", ".join(f"d={d}: {s:.3f}" for d, s in per_d))
print(f"mean per-diagonal Spearman, d=2..39, all tiles: {score(stride, off, px, alltiles):.3f}")
print("Read: > ~0.8 = same data; < ~0.5 = different samples or stage.")