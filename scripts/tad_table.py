#!/usr/bin/env python3
"""Collect several tad_eval.py outputs into one markdown table.

Usage:
  python3 scripts/tad_table.py results/tad/*/tad_summary.json [--radius 8000] [--chrom chrX] [--out results/tad/table.md]

One row per (tag, chromosome). The 'obs' row of each input is the ceiling of the metric on that
model's own observed map (same bins, same masked pixels), so read every model against its own obs row.
"""
import argparse, json, os
import pandas as pd


def rows_from(path, radius, chrom_filter):
    S = json.load(open(path))
    tag = S["tag"]
    rkey = f"r{radius}"
    if rkey not in S["radii"]:
        print(f"[skip] {path}: no radius {radius} (has {list(S['radii'])})"); return []
    out = []
    for chrom, c in S["radii"][rkey]["per_chrom"].items():
        if chrom_filter and chrom not in chrom_filter:
            continue
        mo = c["obs"]["matched_count"]
        ceil_above = mo["f1"] - mo["chance_precision"]            # this run's own ceiling, above chance
        for key in ("obs", "pred"):
            if key not in c:
                continue
            m = c[key]["matched_count"]
            out.append(dict(
                model=tag, chrom=chrom, what=key, binbp=c["binbp"],
                cov=f"{100 * c['covered_frac']:.0f}%", n_GT=c["n_gt_covered"],
                IS_pearson=(f"{c['IS_pearson_pred_vs_obs']:.2f}" if key == "pred" else "1"),
                depth=f"{c[key]['depth_at_GT']:+.2f}",
                depth_ratio=(f"{c[key]['depth_ratio_pred_over_obs']:.2f}" if key == "pred" else "1"),
                strength_rho=f"{c[key]['strength_rho']:+.2f}",
                TP=m["tp"], FP=m["fp"], FN=m["fn"],
                P_R_F1=f"{m['precision']:.2f}", chance_P=f"{m['chance_precision']:.2f}",
                F1_norm=(f"{(m['f1'] - m['chance_precision']) / ceil_above:.2f}" if ceil_above > 0 else "nan"),
                AP=f"{c[key]['AP']:.2f}",
            ))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summaries", nargs="+")
    ap.add_argument("--radius", type=int, default=8000)
    ap.add_argument("--chrom", nargs="+", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for p in a.summaries:
        rows += rows_from(p, a.radius, a.chrom)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("nothing to tabulate")
    dup = df[df.duplicated(["model", "chrom", "what"], keep=False)]
    if len(dup):
        raise SystemExit("the same tag appears in several summaries (old and new run of one arm?):\n"
                         + dup[["model", "chrom", "what"]].drop_duplicates().to_string(index=False)
                         + "\npass each arm's tad_summary.json once, or give the runs different --tag values")
    df = df.sort_values(["chrom", "model", "what"], ascending=[True, True, False])
    md = df.to_markdown(index=False) if hasattr(df, "to_markdown") else df.to_string(index=False)
    hdr = (f"TAD-boundary metrics vs TableS3, insulation radius {a.radius} bp, match tolerance from the runs.\n"
           "P_R_F1: at the matched-count operating point (#calls = #GT) precision = recall = F1.\n"
           "depth: mean IS_norm at GT boundaries (more negative = deeper dip); depth_ratio = pred/obs.\n"
           "strength_rho: Spearman(model dip at GT, GT insulation score); obs row = ceiling.\n"
           "F1_norm = (F1 - chance_P) / (F1_obs - chance_P_obs): share of the achievable F1 above chance, against the\n"
           "run's own obs row (1 = as good as the real map, 0 = no better than random positions).\n\n")
    print(hdr + md)
    if a.out:
        open(a.out, "w").write(hdr + md + "\n")
        print(f"[write] {a.out}")


if __name__ == "__main__":
    main()