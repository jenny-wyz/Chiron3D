#!/usr/bin/env python3
"""Print per-epoch train loss, val loss and val insulation r for several runs side by side,
from Lightning's CSV logs. Shows where each run peaked and how fast it overfits.

Usage (from the repo root):
    python3 scripts/curves.py checkpoints_dcnn_v4c_s80 checkpoints_dcnn_v6a_max checkpoints_dcnn_v6a_meanmax
"""
import glob, os, sys
import pandas as pd

ALL = "--all-versions" in sys.argv          # default: only the newest run in each folder
for run in [a for a in sys.argv[1:] if not a.startswith("--")]:
    files = sorted(glob.glob(os.path.join(run, "csv", "**", "metrics.csv"), recursive=True))
    if not files:
        print(f"{run}: no metrics.csv found"); continue
    if len(files) > 1 and not ALL:
        newest = max(files, key=os.path.getmtime)
        print(f"[{run}] {len(files)} runs logged in this folder; showing only the newest: {os.path.dirname(newest)}")
        files = [newest]
    df = pd.concat([pd.read_csv(f) for f in files])
    if "step" in df.columns and df["epoch"].isna().any():   # LR-monitor rows carry no epoch: take it from the next row
        df = df.sort_values("step", kind="stable")
        df["epoch"] = df["epoch"].bfill().ffill()
    lr_cols = [c for c in df.columns if c.startswith("lr-")][:1]
    cols = [c for c in ("train_loss", "val_loss", "pearson_corr_val") if c in df.columns] + lr_cols
    last_valid = lambda s: s.dropna().iloc[-1] if s.notna().any() else float("nan")
    g = df.groupby("epoch")[cols].agg(last_valid)
    best = g["val_loss"].idxmin() if "val_loss" in g else None
    tail = g["val_loss"].tail(20)
    print(f"\n=== {run}  ({len(g)} epochs, best val_loss {g['val_loss'].min():.4f} at epoch {best}; "
          f"last-20-epoch val_loss median {tail.median():.4f}, min {tail.min():.4f}, max {tail.max():.4f}) ===")
    print(f"{'epoch':>5} " + " ".join(f"{c:>16}" for c in cols) + "   train-val gap")
    for ep, row in g.iterrows():
        gap = row["train_loss"] - row["val_loss"] if {"train_loss", "val_loss"} <= set(cols) else float("nan")
        flag = "  <- best" if ep == best else ""
        print(f"{int(ep):>5} " + " ".join((f"{row[c]:16.1e}" if c.startswith("lr-") else f"{row[c]:16.4f}") for c in cols) + f" {gap:+14.4f}{flag}")