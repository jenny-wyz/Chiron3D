#!/usr/bin/env python3
"""
v9_figures.py  --  three figures comparing Chiron3D versions (and optionally one Chimaera arm) on one chromosome.

  fig1_pearson_by_distance.png   Pearson(pred, observed) at every genomic separation, pooled over all windows
  fig2_maps.png                  observed map next to each version's predicted map, one region, log2 obs/exp
  fig3_strips.png                the same region as "distance vs position" strips up to --strip-kb,
                                 so a Chimaera arm (which only predicts such a strip) can sit next to Chiron3D

Run from the Chiron3D repo root (CPU, a few minutes, ~10 GB RAM):
  python3 scripts/v9_figures.py \
     --version v9_max=dump_dcnn_v9_max_chrX --version v7r_rc=dump_dcnn_v7r_rc_chrX \
     --version v4c_s80=dump_dcnn_v4c_s80_chrX \
     --chimaera "Chimaera S=/path/to/armS_80k_pubparams/pred_chrX.npz" \
     --out results/v9_figures

The FIRST --version is the focal one (drawn in orange). Dumps come from evaluation.py --dump-matrices.
Only ICE-balanced O/E dumps (v4b and later) belong together: their observed maps are identical.
--chimaera is optional. Its file must hold y_pred, y_true (tiles, rows, cols), map_start, col_bp, row_sep_bp
(and optionally keep); if the layout differs the script prints what it found and skips Chimaera.
"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORANGE, BLUE, BLACK = "#d95f02", "#1f78b4", "#000000"       # Chiron3D / Chimaera / observed (project convention)
GREYS = ["#555555", "#9a9a9a", "#c4c4c4", "#7a6a5a"]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                     "savefig.dpi": 400, "savefig.bbox": "tight", "xtick.direction": "out", "ytick.direction": "out"})


def load_dump(d, chrom):
    f = os.path.join(d, f"matrices_{chrom}.npz")
    if not os.path.exists(f):
        sys.exit(f"[STOP] {f} not found")
    z = np.load(f)
    K = z["mask"].astype(bool) if "mask" in z.files else np.ones(z["obs"].shape, bool)
    return dict(P=z["pred"].astype(np.float32), O=z["obs"].astype(np.float32), K=K,
                start=z["region_start"].astype(np.int64), res=int(z["resolution"]))


def pearson_by_diag(P, O, K, kmin=2):
    """Pearson over all valid pixels of all windows, separately for each separation k (in bins)."""
    N = O.shape[-1]
    r = np.full(N, np.nan)
    for k in range(kmin, N - 5):
        m = K.diagonal(k, axis1=1, axis2=2)
        if m.sum() < 200:
            continue
        p = P.diagonal(k, axis1=1, axis2=2)[m].astype(np.float64)
        o = O.diagonal(k, axis1=1, axis2=2)[m].astype(np.float64)
        if p.std() > 0 and o.std() > 0:
            r[k] = np.corrcoef(p, o)[0, 1]
    return r


def load_chimaera(path):
    if not os.path.exists(path):
        print(f"[chimaera] {path} not found -> skipped"); return None
    z = np.load(path)
    need = ["y_pred", "y_true", "map_start", "col_bp", "row_sep_bp"]
    miss = [k for k in need if k not in z.files]
    if miss:
        print(f"[chimaera] {path} lacks {miss}; it has " +
              ", ".join(f"{k}{z[k].shape}" for k in z.files) + " -> skipped"); return None
    yp, yt = z["y_pred"].astype(np.float32), z["y_true"].astype(np.float32)
    sep = np.asarray(z["row_sep_bp"], float).ravel()
    col = float(np.asarray(z["col_bp"]).ravel()[0])
    if yp.ndim != 3 or yp.shape != yt.shape or yp.shape[1] != len(sep):
        print(f"[chimaera] unexpected shapes y_pred{yp.shape} y_true{yt.shape} row_sep_bp{sep.shape} -> skipped")
        return None
    T, R, C = yp.shape
    ms = np.asarray(z["map_start"], float).ravel()
    if len(ms) == 1:
        ms = ms[0] + np.arange(T) * C * col
        print("[chimaera] map_start is a single number: assuming consecutive, non-overlapping tiles")
    elif len(ms) != T:
        print(f"[chimaera] map_start has {len(ms)} entries for {T} tiles -> skipped"); return None
    keep = np.isfinite(yp) & np.isfinite(yt)
    if "keep" in z.files:
        k = np.asarray(z["keep"]).astype(bool)
        if k.shape == yp.shape:
            keep &= k
        elif k.shape == (T,):
            keep &= k[:, None, None]
        elif k.shape == (T, C):
            keep &= k[:, None, :]
        else:
            print(f"[chimaera] keep has shape {k.shape}, not understood: using finite pixels only")
    print(f"[chimaera] {T} tiles of {R} x {C}, columns {col:g} bp, separations "
          f"{sep.min() / 1e3:.1f}-{sep.max() / 1e3:.1f} kb, {keep.mean():.0%} pixels kept")
    return dict(yp=yp, yt=yt, keep=keep, start=ms, col=col, sep=sep)


def chim_pearson(c):
    r = np.full(len(c["sep"]), np.nan)
    for i in range(len(c["sep"])):
        m = c["keep"][:, i, :]
        if m.sum() > 200:
            p, o = c["yp"][:, i, :][m].astype(np.float64), c["yt"][:, i, :][m].astype(np.float64)
            if p.std() > 0 and o.std() > 0:
                r[i] = np.corrcoef(p, o)[0, 1]
    return r


def square_to_strip(M, valid, kmax):
    """Rows = separation k (1..kmax bins), value at column i = pixel (i, i+k); its midpoint is bin i + k/2."""
    N = M.shape[0]
    S = np.full((kmax, N), np.nan, np.float32)
    for k in range(1, kmax + 1):
        d = np.where(np.diagonal(valid, k), np.diagonal(M, k), np.nan)
        S[k - 1, :N - k] = d
    return S


def draw_strip(ax, S, x0, res, lim, x_lo, x_hi):
    kmax, N = S.shape
    k = np.arange(1, kmax + 1)[:, None]
    X = (x0 + (np.arange(N)[None, :] + k / 2 + 0.5) * res) / 1e6
    Y = np.broadcast_to(k * res / 1e3, X.shape)
    im = ax.pcolormesh(X, Y, np.ma.masked_invalid(S), cmap="RdBu_r", vmin=-lim, vmax=lim, shading="nearest",
                       rasterized=True)
    ax.set_xlim(x_lo / 1e6, x_hi / 1e6)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="append", required=True, help="tag=dump_dir (first = focal)")
    ap.add_argument("--chimaera", default=None, help='"label=pred_file.npz" (optional)')
    ap.add_argument("--chrom", default="chrX")
    ap.add_argument("--region", default="5100000-5350000", help="start-end in bp on --chrom, for the maps")
    ap.add_argument("--strip-kb", type=float, default=40.0)
    ap.add_argument("--expected", default="data/expected_log_800_bal.npy")
    ap.add_argument("--out", default="results/v9_figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    vers = [v.split("=", 1) for v in a.version]
    D = {t: load_dump(p, a.chrom) for t, p in vers}
    tags = [t for t, _ in vers]
    colors = {t: (ORANGE if i == 0 else GREYS[(i - 1) % len(GREYS)]) for i, t in enumerate(tags)}
    f0 = D[tags[0]]
    res, N = f0["res"], f0["O"].shape[-1]
    for t in tags[1:]:
        assert D[t]["res"] == res and D[t]["O"].shape == f0["O"].shape, f"{t}: different geometry than {tags[0]}"
        dmax = float(np.abs(D[t]["O"][0].astype(np.float32) - f0["O"][0]).max())
        if dmax > 0.05:
            print(f"[WARNING] {t}: its observed map differs from {tags[0]}'s (max diff {dmax:.2f}). "
                  f"Do not mix raw-count and ICE dumps.")
    chim = None
    if a.chimaera:
        clab, cpath = a.chimaera.split("=", 1)
        chim = load_chimaera(cpath)

    # ------------------------------------------------------------------ fig 1: Pearson by separation
    sep_kb = np.arange(N) * res / 1e3
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    curves = {}
    for t in reversed(tags):                                  # focal drawn last = on top
        r = pearson_by_diag(D[t]["P"], D[t]["O"], D[t]["K"])
        curves[t] = r
        ax.plot(sep_kb, r, color=colors[t], lw=2.0 if t == tags[0] else 1.2, label=t, zorder=3 if t == tags[0] else 2)
    if chim is not None:
        rc = chim_pearson(chim)
        ax.plot(chim["sep"] / 1e3, rc, color=BLUE, lw=1.4, ls="--", marker="o", ms=2.5, label=f"{clab} (own grid and target)")
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 500], ["2", "5", "10", "20", "50", "100", "200", "500"])
    ax.set_xlim(1.4, N * res / 1e3)
    ax.axhline(0, color="k", lw=0.5)
    ax.margins(y=0.05)
    ax.set_xlabel("genomic separation (kb, log scale)")
    ax.set_ylabel("Pearson r, predicted vs observed")
    ax.set_title(f"Agreement with the observed map at each separation, {a.chrom} (test), {res} bp bins")
    h, l = ax.get_legend_handles_labels()
    order = [l.index(t) for t in tags] + ([len(l) - 1] if chim is not None else [])
    ax.legend([h[i] for i in order], [l[i] for i in order], loc="upper right")
    f1 = os.path.join(a.out, "fig1_pearson_by_distance.png")
    fig.savefig(f1); plt.close(fig)
    with open(os.path.join(a.out, "pearson_by_distance.tsv"), "w") as fh:
        fh.write("separation_kb\t" + "\t".join(tags) + "\n")
        for k in range(N):
            if any(np.isfinite(curves[t][k]) for t in tags):
                fh.write(f"{sep_kb[k]:.1f}\t" + "\t".join(f"{curves[t][k]:.4f}" for t in tags) + "\n")
    print("[fig1]", f1)
    print(f"  {'separation':>12s}" + "".join(f"{t:>12s}" for t in tags))
    for kb in (2.4, 4, 8, 16, 40, 100, 200, 400):
        k = int(round(kb * 1e3 / res))
        print(f"  {k * res / 1e3:9.1f} kb" + "".join(f"{curves[t][k]:12.3f}" for t in tags))
    if chim is not None:
        print("  " + clab + ": " + "  ".join(f"{s / 1e3:.1f} kb {v:.3f}" for s, v in list(zip(chim["sep"], rc))[::6]))

    # ------------------------------------------------------------------ region and window
    r_lo, r_hi = (int(x) for x in a.region.replace(",", "").split("-"))
    span = N * res
    ok = [i for i, s in enumerate(f0["start"]) if s <= r_lo and s + span >= r_hi]
    if not ok:
        sys.exit(f"[STOP] no {a.chrom} window contains {r_lo}-{r_hi}; windows are {span / 1e3:.1f} kb long")
    w = min(ok, key=lambda i: abs(f0["start"][i] + span / 2 - (r_lo + r_hi) / 2))
    s0 = int(f0["start"][w])
    b0, b1 = (r_lo - s0) // res, int(np.ceil((r_hi - s0) / res))
    sl = slice(b0, b1)
    prof = np.load(a.expected)
    E = prof[np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])]
    win = {t: int(np.argmin(np.abs(D[t]["start"] - s0))) for t in tags}
    Kw = f0["K"][w]
    oe = lambda M: (M - E) / np.log(2)                         # log2 observed/expected
    panels = [("observed", oe(f0["O"][w]))] + [(t, oe(D[t]["P"][win[t]])) for t in tags]
    wdesc = (f"{a.chrom}:{(s0 + b0 * res) / 1e6:.3f}-{(s0 + b1 * res) / 1e6:.3f} Mb "
             f"({(b1 - b0) * res / 1e3:.0f} kb shown, {res} bp bins; cut from the {span / 1e3:.1f} kb model window "
             f"starting at {s0 / 1e6:.3f} Mb)")

    # ------------------------------------------------------------------ fig 2: square maps
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(7.2, 7.2 / n + 0.9), layout="constrained")
    ext = [(s0 + b0 * res) / 1e6, (s0 + b1 * res) / 1e6, (s0 + b1 * res) / 1e6, (s0 + b0 * res) / 1e6]
    for i, (ax, (name, M)) in enumerate(zip(axes, panels)):
        im = ax.imshow(np.where(Kw[sl, sl], M[sl, sl], np.nan), cmap="RdBu_r", vmin=-1.5, vmax=1.5, extent=ext,
                       interpolation="none")
        ax.set_title(name, color=BLACK if i == 0 else colors[name])
        for sp in ax.spines.values():
            sp.set_visible(True)
        ax.set_xlabel(f"{a.chrom} (Mb)")
        ax.set_xticks(np.round(np.linspace(ext[0], ext[1], 3), 2))
        if i:
            ax.set_yticks(np.round(np.linspace(ext[0], ext[1], 3), 2), [])
        else:
            ax.set_yticks(np.round(np.linspace(ext[0], ext[1], 3), 2))
    cb = fig.colorbar(im, ax=axes, shrink=0.75, ticks=[-1.5, 0, 1.5], pad=0.02)
    cb.set_label("log2 observed / expected")
    fig.suptitle(wdesc + "; white = masked bins", fontsize=7, x=0.01, ha="left")
    f2 = os.path.join(a.out, "fig2_maps.png")
    fig.savefig(f2); plt.close(fig)
    print("[fig2]", f2, "\n   ", wdesc)

    # ------------------------------------------------------------------ fig 3: strips
    kmax = int(a.strip_kb * 1e3 // res)
    rows = [(f"observed ({res} bp)", square_to_strip(panels[0][1], Kw, kmax), "chiron", BLACK)]
    rows += [(t, square_to_strip(M, Kw, kmax), "chiron", colors[t]) for t, M in panels[1:]]
    if chim is not None:
        rows += [(f"{clab}: its own observed ({chim['col']:g} bp)", "yt", "chim", BLACK), (f"{clab}: predicted", "yp", "chim", BLUE)]
    fig, axes = plt.subplots(len(rows), 1, figsize=(7.2, 0.95 * len(rows) + 0.6), sharex=True, layout="constrained")
    im_ch = im_ci = None
    for ax, (name, S, kind, col) in zip(axes, rows):
        if kind == "chiron":
            im_ch = draw_strip(ax, S, s0, res, 1.5, r_lo, r_hi)
        else:
            C = chim["yp"].shape[2]
            sel = [i for i in range(len(chim["start"])) if chim["start"][i] < r_hi and chim["start"][i] + C * chim["col"] > r_lo]
            vals = np.concatenate([np.where(chim["keep"][i], chim["yt"][i], np.nan).ravel() for i in sel]) if sel else np.array([np.nan])
            lim = float(np.nanpercentile(np.abs(vals), 98)) if np.isfinite(vals).any() else 1.0
            for i in sel:
                X = (chim["start"][i] + (np.arange(C) + 0.5) * chim["col"]) / 1e6
                Z = np.where(chim["keep"][i], chim[S][i], np.nan)
                im_ci = ax.pcolormesh(X, chim["sep"] / 1e3, np.ma.masked_invalid(Z), cmap="RdBu_r", vmin=-lim, vmax=lim,
                                      shading="nearest", rasterized=True)
            if not sel:
                ax.text(0.5, 0.5, "no Chimaera tile covers this region", transform=ax.transAxes, ha="center", fontsize=8)
            ax.set_xlim(r_lo / 1e6, r_hi / 1e6)
        ax.set_ylim(0, a.strip_kb)
        ax.set_title(name, color=col, pad=2)
    axes[len(rows) // 2].set_ylabel("separation (kb)")
    axes[-1].set_xlabel(f"{a.chrom} position of the pixel's midpoint (Mb)")
    nch = sum(1 for r_ in rows if r_[2] == "chiron")
    cb = fig.colorbar(im_ch, ax=axes[:nch], shrink=0.8, ticks=[-1.5, 0, 1.5], pad=0.01)
    cb.set_label("log2 obs / exp")
    if im_ci is not None:
        cb2 = fig.colorbar(im_ci, ax=axes[nch:], shrink=0.8, pad=0.01)
        cb2.set_label("Chimaera units")
    f3 = os.path.join(a.out, "fig3_strips.png")
    fig.savefig(f3); plt.close(fig)
    print("[fig3]", f3)


if __name__ == "__main__":
    main()