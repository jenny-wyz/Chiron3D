#!/usr/bin/env python3
"""Put numbers on "larval has more / sharper small boundaries than embryo nc14".

For both 800 bp balanced maps, on the same chromosomes, with the same caller (cooltools insulation,
diamond windows 4 kb and 8 kb, Li threshold):
  boundaries per Mb                    how many boundaries each tissue has
  median boundary strength             how deep the average boundary is
  shared (+-2 kb)                      fraction of each tissue's boundaries found in the other
  insulation track correlation         how similar the two tracks are overall
  vs TableS3 (+-2 kb, larval GT)       recall of the published larval boundaries in each tissue

Usage (from the repo root; CPU, a few minutes):
    python3 scripts/tissue_boundaries.py
    python3 scripts/tissue_boundaries.py --chroms chr3R chrX
"""
import argparse
import cooler, cooltools, numpy as np, pandas as pd

LARVAL = "/cluster/work/boeva/Gambetta_collaboration/Micro-C/larval_brain_merge.mcool::resolutions/800"
EMBRYO = "data/embryo_yw.800.cool"
GT = "data/TableS3_boundaries.xlsx"


def call(path, chroms, windows):
    clr = cooler.Cooler(path)
    view = pd.DataFrame({"chrom": chroms, "start": 0, "end": [clr.chromsizes[c] for c in chroms], "name": chroms})
    return cooltools.insulation(clr, windows, view_df=view, ignore_diags=2, verbose=False)


def positions(ins, w):
    b = ins[ins[f"is_boundary_{w}"].fillna(False).astype(bool)]
    return {c: (g.start.values + g.end.values) // 2 for c, g in b.groupby("chrom")}, b[f"boundary_strength_{w}"]


def frac_matched(a, b, tol):
    hit = n = 0
    for c, pa in a.items():
        pb = np.sort(b.get(c, np.array([])))
        n += len(pa)
        if len(pb):
            i = np.clip(np.searchsorted(pb, pa), 1, len(pb) - 1) if len(pb) > 1 else np.zeros(len(pa), int)
            d = np.minimum(np.abs(pb[i] - pa), np.abs(pb[i - 1] - pa)) if len(pb) > 1 else np.abs(pb[0] - pa)
            hit += int((d <= tol).sum())
    return hit / max(n, 1)


def load_gt(chroms):
    """TableS3: first three columns = chromosome, position, score (same convention as tad_eval.py)."""
    try:
        g = pd.read_excel(GT)
    except Exception as e:
        print(f"[skip TableS3] {e}"); return None
    g = g.rename(columns={g.columns[0]: "chr", g.columns[1]: "position"})
    g["chr"] = g["chr"].astype(str)
    g.loc[~g["chr"].str.startswith("chr"), "chr"] = "chr" + g["chr"]
    g = g[g["chr"].isin(chroms)]
    return {c: grp["position"].astype(int).values for c, grp in g.groupby("chr")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chroms", nargs="+", default=["chr2L", "chr2R", "chr3L", "chr3R", "chrX"])
    ap.add_argument("--tol-bp", type=int, default=2000)
    a = ap.parse_args()
    windows = [4000, 8000]
    L, E = call(LARVAL, a.chroms, windows), call(EMBRYO, a.chroms, windows)
    mb = sum(cooler.Cooler(EMBRYO).chromsizes[c] for c in a.chroms) / 1e6
    gt = load_gt(a.chroms)
    rows = []
    for w in windows:
        pl, sl = positions(L, w)
        pe, se = positions(E, w)
        col = f"log2_insulation_score_{w}"
        m = pd.merge(L[["chrom", "start", col]], E[["chrom", "start", col]], on=["chrom", "start"], suffixes=("_l", "_e"))
        ok = np.isfinite(m[col + "_l"]) & np.isfinite(m[col + "_e"])
        r = np.corrcoef(m.loc[ok, col + "_l"], m.loc[ok, col + "_e"])[0, 1]
        row = dict(window=f"{w // 1000} kb",
                   larval_per_Mb=sum(map(len, pl.values())) / mb, embryo_per_Mb=sum(map(len, pe.values())) / mb,
                   larval_strength=float(np.median(sl)), embryo_strength=float(np.median(se)),
                   larval_found_in_embryo=frac_matched(pl, pe, a.tol_bp), embryo_found_in_larval=frac_matched(pe, pl, a.tol_bp),
                   track_r=r)
        if gt:
            row["TableS3_recall_larval"] = frac_matched(gt, pl, a.tol_bp)
            row["TableS3_recall_embryo"] = frac_matched(gt, pe, a.tol_bp)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("window").T
    print(f"chromosomes: {', '.join(a.chroms)}  ({mb:.0f} Mb), match tolerance +-{a.tol_bp} bp\n")
    print(df.to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()