#!/usr/bin/env python3
"""Compare Chiron3D versions: predicted maps next to the observed map, plus metrics, in one go.

Inputs are evaluation dumps (evaluation.py --dump-matrices), one per version and chromosome:
    <prefix>_chrX/matrices_chrX.npz   (test chromosome, required)
    <prefix>_chr3R/matrices_chr3R.npz (training chromosome, optional; gives the memorization gap)

Outputs in --out (default results/compare):
    metrics_<chrom>.tsv        MSE, insulation r, pooled map r, band skill per version (same code as version_metrics.py)
    bands.png                  band skill on chrX per version, with chr3R next to it when available
    maps_<start>.png           observed vs every version, log2 observed/expected, a 200 kb crop of one chrX window
    insulation_<start>.png     insulation tracks (8 kb diamond) of the same full window, observed vs versions

Only ICE-balanced dumps (v4b onwards) belong together here; their values are log(balanced * 2621.2 + 1)
with the expected profile added back, so log O/E = value - expected profile.

Usage (from the repo root; CPU, ~5-10 min):
    python3 scripts/compare_versions.py \
        --version s80=dump_dcnn_v4c_s80 --version v5a=dump_dcnn_v5a_fix --version v8=dump_dcnn_v8_w1 \
        --version v4b=dump_dcnn_v4b --version v6a_max=dump_dcnn_v6a_max
  (give each version as tag=prefix; the script appends _chrX and _chr3R itself)
"""
import argparse, importlib.util, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.getcwd())
_spec = importlib.util.spec_from_file_location("vm", os.path.join(os.path.dirname(os.path.abspath(__file__)), "version_metrics.py"))
vm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(vm)

BAND_NAMES = ["0-8 kb", "8-40 kb", "40-120 kb", "120-523 kb"]


def dump_path(prefix, chrom):
    for cand in (f"{prefix}_{chrom}", prefix):
        f = os.path.join(cand, f"matrices_{chrom}.npz")
        if os.path.exists(f):
            return cand
    return None


def insulation_track(M, valid, w):
    """mean over the w x w square rows [x-w, x) x cols [x, x+w), nan where < 80 % valid; minus +-125-bin running mean."""
    n = M.shape[0]
    IS = np.full(n, np.nan)
    for x in range(w, n - w + 1):
        sq, ok = M[x - w:x, x:x + w], valid[x - w:x, x:x + w]
        if ok.mean() >= 0.8:
            IS[x] = sq[ok].mean()
    k = 125
    out = np.full(n, np.nan)
    for x in range(n):
        seg = IS[max(0, x - k):x + k + 1]
        if np.isfinite(IS[x]) and np.isfinite(seg).any():
            out[x] = IS[x] - np.nanmean(seg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", action="append", required=True, help="tag=dump_prefix (repeatable, order = column order)")
    ap.add_argument("--expected", default="data/expected_log_800_bal.npy")
    ap.add_argument("--windows", type=int, nargs="+", default=None,
                    help="chrX window start positions (bp) to plot; default: 3 spread windows + the one around 3.84 Mb")
    ap.add_argument("--crop-kb", type=int, default=200)
    ap.add_argument("--out", default="results/compare")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vers = [v.split("=", 1) for v in a.version]

    # ---------------- metrics
    table = {}
    keep_maps = {}
    for chrom in ("chrX", "chr3R"):
        for tag, pre in vers:
            d = dump_path(pre, chrom)
            if d is None:
                print(f"[{chrom}] {tag}: no dump found for prefix {pre}")
                continue
            x = vm.load(d, chrom)
            m = vm.metrics(*x)
            table[(tag, chrom)] = m
            print(f"[{chrom}] {tag:10s} MSE {m['MSE']:.4f}  ins_r {m['ins_r']:.3f}  map_r {m['map_r']:.3f}  skill "
                  + " / ".join(f"{m[k]:+.3f}" for k in ("skill_0_8", "skill_8_40", "skill_40_120", "skill_120_523")))
            if chrom == "chrX":
                P, O, K, res = x
                z = np.load(os.path.join(d, "matrices_chrX.npz"))
                keep_maps[tag] = (P, O, K, z["region_start"], res)
            del x
    for chrom in ("chrX", "chr3R"):
        rows = [(t, table[(t, chrom)]) for t, _ in vers if (t, chrom) in table]
        if not rows:
            continue
        cols = ["MSE", "ins_r", "map_r", "skill_0_8", "skill_8_40", "skill_40_120", "skill_120_523"]
        with open(os.path.join(a.out, f"metrics_{chrom}.tsv"), "w") as fh:
            fh.write("version\t" + "\t".join(cols) + "\n")
            for t, m in rows:
                fh.write(t + "\t" + "\t".join(f"{m[c]:.4f}" for c in cols) + "\n")

    # ---------------- band skill figure
    keys = ["skill_0_8", "skill_8_40", "skill_40_120", "skill_120_523"]
    tags = [t for t, _ in vers if (t, "chrX") in table]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), layout="constrained", sharey=False)
    xs = np.arange(len(tags))
    for ax, k, name in zip(axes, keys, BAND_NAMES):
        test = [table[(t, "chrX")][k] for t in tags]
        train = [table[(t, "chr3R")][k] if (t, "chr3R") in table else np.nan for t in tags]
        ax.bar(xs - 0.2, test, 0.4, label="chrX (test)", color="#d95f02")
        ax.bar(xs + 0.2, train, 0.4, label="chr3R (train)", color="#bbbbbb")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(xs, tags, rotation=45, ha="right", fontsize=8)
        ax.set_title(f"skill {name}", fontsize=10)
    axes[0].set_ylabel("1 - MSE / distance-decay MSE")
    axes[0].legend(fontsize=8)
    fig.suptitle("Band skill per version (higher is better; grey = training chromosome, the gap to orange = memorization)")
    fig.savefig(os.path.join(a.out, "bands.png"), dpi=130); plt.close(fig)

    # ---------------- maps and insulation for chosen windows
    prof = np.load(a.expected)
    any_tag = tags[0]
    _, O0, K0, starts0, res = keep_maps[any_tag]
    N = O0.shape[-1]
    E = prof[np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])]
    if a.windows:
        wins = [int(np.argmin(np.abs(starts0 - s))) for s in a.windows]
    else:
        good = [i for i in range(len(starts0)) if K0[i].mean() > 0.85]
        spread = [good[int(q * (len(good) - 1))] for q in (0.2, 0.5, 0.8)]
        target = int(np.argmin(np.abs(starts0 + N * res // 2 - 3_840_000)))
        wins = list(dict.fromkeys(spread + [target]))      # drop a duplicate if the target is already in
    crop = a.crop_kb * 1000 // res
    for w in wins:
        s0 = int(starts0[w])
        c0 = (N - crop) // 2
        sl = slice(c0, c0 + crop)
        panels = [("observed", O0[w])] + [(t, keep_maps[t][0][int(np.argmin(np.abs(keep_maps[t][3] - s0)))]) for t in tags]
        n = len(panels)
        fig, axes = plt.subplots(1, n, figsize=(3.3 * n, 3.8), layout="constrained")
        ext = [(s0 + c0 * res) / 1e6, (s0 + (c0 + crop) * res) / 1e6] * 1
        ext = [ext[0], ext[1], ext[1], ext[0]]
        for ax, (name, M) in zip(np.atleast_1d(axes), panels):
            oe = (M - E)[sl, sl] / np.log(2)
            oe = np.where(K0[w][sl, sl], oe, np.nan)
            im = ax.imshow(oe, cmap="RdBu_r", vmin=-1.5, vmax=1.5, extent=ext, interpolation="none")
            ax.set_title(name, fontsize=10); ax.tick_params(labelsize=7)
        fig.colorbar(im, ax=axes, shrink=0.8, label="log2 obs / exp")
        fig.suptitle(f"chrX window starting {s0 / 1e6:.3f} Mb, central {a.crop_kb} kb (masked bins blank)", fontsize=10)
        fig.savefig(os.path.join(a.out, f"maps_{s0}.png"), dpi=130); plt.close(fig)

        wbin = max(1, 8000 // res)
        x_mb = (s0 + np.arange(N) * res) / 1e6
        fig, ax = plt.subplots(figsize=(14, 3.5), layout="constrained")
        ax.plot(x_mb, insulation_track(O0[w], K0[w], wbin), color="k", lw=2, label="observed")
        for t, (_, M) in zip(tags, panels[1:]):
            ax.plot(x_mb, insulation_track(M, K0[w], wbin), lw=1, label=t)
        ax.axhline(0, color="grey", lw=0.5)
        ax.set_xlabel("chrX (Mb)"); ax.set_ylabel("insulation (8 kb), dips = boundaries")
        ax.legend(ncol=len(tags) + 1, fontsize=8)
        fig.savefig(os.path.join(a.out, f"insulation_{s0}.png"), dpi=130); plt.close(fig)
        print(f"wrote maps_{s0}.png and insulation_{s0}.png")
    print(f"all outputs in {a.out}/")


if __name__ == "__main__":
    main()