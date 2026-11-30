#!/usr/bin/env python3
"""TAD-boundary evaluation against TableS3 ground truth (GT), for any model output.

Works on two input formats, auto-detected:
  * Chiron3D dump directory  (matrices_<chrom>.npz: pred, obs, [mask], region_start, resolution)
  * Chimaera prediction file (pred_*.npz: y_pred, y_true, keep, map_start, col_bp, row_sep_bp)

Both are converted to the same chromosome-wide "band" representation
    band[s, 2*i + s] = contact value of pixel (bin i, bin i+s)      (s = separation in bins)
so every metric below is computed by one code path for prediction and observation alike.

Pipeline (per chromosome):
  1. band (pred) and band (obs), averaged over overlapping windows / tiles, NaN where masked.
  2. insulation score IS(x) = mean of band values in the w x w diamond left/right of bin edge x
     (radius w = --radius-bp). NaN where < --min-frac of the diamond's pixels have data.
  3. IS_norm = IS - running mean over +-(--smooth-bp)   (removes slow trends; ~0 away from boundaries)
  4. boundary calls = local minima of IS_norm (scipy.find_peaks on -IS_norm) with prominence >= tau.

Metrics (pred and obs are both scored against GT; obs is the ceiling of this metric):
  coverage         fraction of the chromosome where IS is defined; number of GT boundaries inside it
  IS_pearson       Pearson(IS_pred, IS_obs) over covered bins (continuous, no calling)
  depth_at_GT      mean IS_norm within +-1 bin of GT boundaries (negative = dip); depth_ratio = pred/obs
  strength_rho     Spearman(IS_norm at GT boundary, GT insulation score). Both negative = strong,
                   so rho > 0 means the model ranks boundary strength correctly
  matched-count    tau chosen so #calls == #GT(covered): TP / FP / FN / precision / recall / F1 at +-tol,
                   plus chance precision from a +1 Mb-shifted GT
  obs-threshold    the obs-calibrated tau applied to pred: shows whether predicted dips are too shallow
  (--head: "pred" is the TAD head's track itself; IS_pearson is then computed on IS_norm tracks)
  AP               average precision over the whole tau sweep (threshold-free summary)

Usage
-----
  python3 scripts/tad_eval.py --chiron-dump dump_dcnn_v4c_s80_chrX --tag chiron_v4c_s80 \
      --gt data/TableS3_boundaries.xlsx --out results/tad/chiron_v4c_s80
  python3 scripts/tad_eval.py --chimaera-pred $CHIM/armF_80k_finetune/pred_chrX.npz --tag chim_F \
      --gt data/TableS3_boundaries.xlsx --out results/tad/chim_F_chrX
  python3 scripts/tad_eval.py --chiron-dump dump_dcnn_v4c_s80_chrX --obs-only --tag obs800 ...   # ceiling

Several --chimaera-pred files (e.g. chrX and chr2L segments) can be given to one call.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import pearsonr, spearmanr

HEAD_MIN_FRAC = 0.8   # must match insulation_target(min_frac) used in training (src/models/model/tad_head.py)

DM6 = {"chr2L": 23513712, "chr2R": 25286936, "chr3L": 28110227,
       "chr3R": 32079331, "chr4": 1348131, "chrX": 23542271}


# --------------------------------------------------------------------------- GT
def load_gt(path):
    if path.endswith((".xlsx", ".xls")):
        try:
            df = pd.read_excel(path)
        except ImportError:
            sys.exit("reading .xlsx needs openpyxl: pip install openpyxl, or convert once with\n"
                     "  python3 -c \"import pandas as pd; pd.read_excel('%s').to_csv('%s.tsv', sep='\\t', index=False)\""
                     % (path, path[:-5]))
    else:
        df = pd.read_csv(path, sep="\t")
    df = df.rename(columns={df.columns[0]: "chr", df.columns[1]: "position", df.columns[2]: "score"})
    df["chr"] = df["chr"].astype(str)
    df.loc[~df["chr"].str.startswith("chr"), "chr"] = "chr" + df["chr"]
    return df[["chr", "position", "score"]].sort_values(["chr", "position"]).reset_index(drop=True)


# ------------------------------------------------------------------ band builders
class Band:
    """Chromosome-wide sum/count accumulators in (separation, doubled-midpoint) coordinates."""

    def __init__(self, chrom, binbp, s_max):
        self.chrom, self.binbp, self.s_max = chrom, int(binbp), int(s_max)
        self.nbins = -(-DM6[chrom] // self.binbp)
        shape = (self.s_max + 1, 2 * self.nbins + 2)
        self.sum = np.zeros(shape, np.float64)
        self.cnt = np.zeros(shape, np.int32)
        self.seps_seen = set()

    def add_square(self, M, valid, start_bin):
        """M: (N,N) window matrix, valid: (N,N) bool, start_bin: window start in chromosome bins."""
        N = M.shape[0]
        for s in range(1, min(self.s_max, N - 1) + 1):
            v = np.diagonal(M, s).astype(np.float64)
            ok = np.diagonal(valid, s) & np.isfinite(v)
            i = np.arange(N - s)[ok]
            cols = 2 * (start_bin + i) + s
            np.add.at(self.sum[s], cols, v[ok])
            np.add.at(self.cnt[s], cols, 1)
            self.seps_seen.add(s)

    def add_rotated(self, R, keep, row_sep_bp, start_bin):
        """R: (h, W) Chimaera strip; column c at separation s (odd, in bins) is pixel (c-m, c+m+1), s=2m+1."""
        h, W = R.shape
        for r in range(h):
            s = int(round(row_sep_bp[r] / self.binbp))
            if s < 1 or s > self.s_max:
                continue
            v = R[r].astype(np.float64)
            ok = keep[r] & np.isfinite(v)
            c = np.arange(W)[ok]
            cols = 2 * (start_bin + c) + 1          # (c-m) + (c+m+1) = 2c+1
            np.add.at(self.sum[s], cols, v[ok])
            np.add.at(self.cnt[s], cols, 1)
            self.seps_seen.add(s)

    def mean(self):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.cnt > 0, self.sum / np.maximum(self.cnt, 1), np.nan)


def load_chiron_dump(dump_dir, s_max, obs_only=False, head=None):
    """head: None, or a dict that is filled with the stitched TAD-head tracks:
    head[chrom][radius_bp] = track over chromosome bin edges (mean over overlapping windows, nan = no data)."""
    files = sorted(glob.glob(os.path.join(dump_dir, "matrices_*.npz")))
    if not files:
        sys.exit(f"no matrices_*.npz in {dump_dir}")
    bands, acc = {}, {}
    for f in files:
        z = np.load(f, allow_pickle=True)
        binbp = int(z["resolution"])
        P, O = z["pred"].astype(np.float32), z["obs"].astype(np.float32)
        K = z["mask"] if "mask" in z.files else np.ones(O.shape, bool)
        chroms = [str(c) for c in z["chrom"]]
        starts = z["region_start"].astype(np.int64)
        for w in range(len(P)):
            ch = chroms[w]
            if ch not in bands:
                bands[ch] = (Band(ch, binbp, s_max), Band(ch, binbp, s_max))
            assert starts[w] % binbp == 0, f"window start {starts[w]} not on the {binbp} bp grid"
            sb = starts[w] // binbp
            if not obs_only:
                bands[ch][0].add_square(P[w], K[w], sb)
            bands[ch][1].add_square(O[w], K[w], sb)
            if head is not None:
                if "tad_pred" not in z.files:
                    sys.exit(f"--head: {f} has no tad_pred (checkpoint without a TAD head, or dump made before the v7a patch)")
                N = P.shape[-1]
                # integral image of this window's mask: number of unmasked pixels in any rectangle in 4 lookups
                Ki = np.pad(K[w].astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
                for ri, r_bp in enumerate(int(r) for r in z["tad_radii_bp"]):
                    wb = r_bp // binbp
                    a = acc.setdefault(ch, {}).setdefault(r_bp, [np.zeros(bands[ch][1].nbins + 2), np.zeros(bands[ch][1].nbins + 2)])
                    x = np.arange(wb, min(N - wb + 1, N))          # square fits inside the window
                    n_ok = Ki[x, x + wb] - Ki[x - wb, x + wb] - Ki[x, x] + Ki[x - wb, x]   # rows [x-wb,x) x cols [x,x+wb)
                    x = x[n_ok >= HEAD_MIN_FRAC * wb * wb]         # same rule as in training: elsewhere the head was never trained
                    a[0][sb + x] += z["tad_pred"][w, ri, x]
                    a[1][sb + x] += 1
        print(f"[load] {f}: {len(P)} windows, {binbp} bp bins, {P.shape[-1]} bins/window, "
              f"{100 * (~K).mean():.1f}% pixels masked")
    if head is not None:
        for ch, d in acc.items():
            head[ch] = {r: np.where(c > 0, s / np.maximum(c, 1), np.nan) for r, (s, c) in d.items()}
    return bands, binbp


def load_chimaera_preds(files, s_max, obs_only=False):
    bands, binbp = {}, None
    owner = {}                                   # chromosome -> file it came from
    for f in files:
        if os.path.basename(f).endswith(tuple(f"_ch{k}.npz" for k in range(1, 10))):
            sys.exit(f"{f}: this is a non-primary output channel (e.g. arm J's embryo head). TableS3 is larval brain:\n"
                     f"  use the channel-0 file (pred_<region>.npz without _ch1).")
        z = np.load(f, allow_pickle=True)
        for ch in sorted(set(str(c) for c in z["chrom"])):
            if ch in owner and owner[ch] != f:
                sys.exit(f"chromosome {ch} appears in two --chimaera-pred files:\n  {owner[ch]}\n  {f}\n"
                         f"their tiles would be averaged together. Pass only one file per chromosome.")
            owner[ch] = f
        b = int(z["col_bp"])
        binbp = binbp or b
        assert b == binbp, "all --chimaera-pred files must share col_bp"
        Yp, Yt, K = z["y_pred"], z["y_true"], z["keep"]
        rs = np.asarray(z["row_sep_bp"], float)
        s_bins = np.round(rs / b).astype(int)
        chroms = [str(c) for c in z["chrom"]]
        starts = z["map_start"].astype(np.int64)
        for t in range(len(Yp)):
            ch = chroms[t]
            if ch not in bands:
                bands[ch] = (Band(ch, b, s_max), Band(ch, b, s_max))
            assert starts[t] % b == 0, f"map_start {starts[t]} not on the {b} bp grid"
            sb = starts[t] // b
            if not obs_only:
                bands[ch][0].add_rotated(Yp[t], K[t], rs, sb)
            bands[ch][1].add_rotated(Yt[t], K[t], rs, sb)
        print(f"[load] {f}: {len(Yp)} tiles, {b} bp cols, {Yp.shape[2]} cols/tile, "
              f"separations {s_bins.min()}..{s_bins.max()} bins (step {np.diff(np.sort(s_bins))[0]}), "
              f"{100 * (~K).mean():.1f}% pixels dropped")
    return bands, binbp


# ------------------------------------------------------------ insulation score
def insulation(band_mean, w, min_frac, seps_available):
    """IS(x) for every bin edge x: mean of band over pixels (i in [x-w, x), j in [x, x+w)).
    Returns IS (nan where undefined) and frac (fraction of the *available* diamond pixels with data;
    separations that this dataset never carries, e.g. Chimaera's removed first diagonals and
    even separations, are excluded from the denominator)."""
    S, C2 = band_mean.shape
    nbins = (C2 - 2) // 2
    di = np.arange(-w, 0)[:, None]          # i = x + di
    dj = np.arange(0, w)[None, :]           # j = x + dj
    s = (dj - di).ravel()                   # separation of each diamond pixel
    o = (di + dj).ravel()                   # (i + j) - 2x
    use = (s <= S - 1) & np.isin(s, list(seps_available))
    s, o = s[use], o[use]
    xs = np.arange(nbins + 1)
    cols = 2 * xs[None, :] + o[:, None]     # (npix, nx)
    cols = np.clip(cols, 0, C2 - 1)
    vals = band_mean[s[:, None], cols]
    with np.errstate(invalid="ignore"):
        n_ok = np.isfinite(vals).sum(0)
        IS = np.nansum(vals, 0) / np.maximum(n_ok, 1)
    frac = n_ok / len(s)
    IS[frac < min_frac] = np.nan
    return IS, frac


def running_mean_nan(x, half):
    """nan-aware centered running mean, window 2*half+1."""
    ok = np.isfinite(x)
    xv = np.where(ok, x, 0.0)
    k = np.ones(2 * half + 1)
    num = np.convolve(xv, k, "same")
    den = np.convolve(ok.astype(float), k, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def call_boundaries(IS_norm, binbp, tau, min_sep_bp):
    """Local minima of IS_norm with prominence >= tau. Returns (positions_bp, prominences)."""
    y = -IS_norm
    yf = np.where(np.isfinite(y), y, 0.0)        # IS_norm ~ 0 away from boundaries: gaps become flat baseline
    pk, prop = find_peaks(yf, prominence=max(tau, 1e-9), distance=max(1, int(round(min_sep_bp / binbp))))
    ok = np.isfinite(y[pk])                      # never call a boundary inside a gap
    return pk[ok] * binbp, prop["prominences"][ok]


def match(calls_bp, gt_bp, tol):
    """One-to-one greedy matching by distance. Returns TP, FP, FN, and per-GT matched flag."""
    if len(calls_bp) == 0:
        return 0, 0, len(gt_bp), np.zeros(len(gt_bp), bool)
    if len(gt_bp) == 0:
        return 0, len(calls_bp), 0, np.zeros(0, bool)
    ci = np.searchsorted(gt_bp, calls_bp)
    pairs = []
    for k, (c, idx) in enumerate(zip(calls_bp, ci)):
        for g in (idx - 1, idx):
            if 0 <= g < len(gt_bp) and abs(gt_bp[g] - c) <= tol:
                pairs.append((abs(gt_bp[g] - c), k, g))
    pairs.sort()
    used_c, used_g = set(), set()
    for _, k, g in pairs:
        if k not in used_c and g not in used_g:
            used_c.add(k); used_g.add(g)
    tp = len(used_c)
    hit = np.zeros(len(gt_bp), bool); hit[list(used_g)] = True
    return tp, len(calls_bp) - tp, len(gt_bp) - tp, hit


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if (p + r) and np.isfinite(p + r) else float("nan")
    return p, r, f


def tau_for_count(IS_norm, binbp, n_target, min_sep_bp):
    """Smallest prominence tau whose call count is <= n_target (bisection on the sorted prominences)."""
    pos, prom = call_boundaries(IS_norm, binbp, 0.0, min_sep_bp)
    if len(prom) == 0:
        return float("inf")
    prom_sorted = np.sort(prom)[::-1]
    if n_target >= len(prom_sorted):
        return float(prom_sorted[-1])
    return float(prom_sorted[n_target - 1]) if n_target > 0 else float("inf")


def pr_sweep(IS_norm, binbp, gt_bp, tol, min_sep_bp, n_steps=40):
    pos, prom = call_boundaries(IS_norm, binbp, 0.0, min_sep_bp)
    if len(prom) == 0:
        return [], float("nan")
    taus = np.quantile(prom, np.linspace(0, 0.995, n_steps))
    rows = []
    for t in taus:
        sel = prom >= t
        tp, fp, fn, _ = match(pos[sel], gt_bp, tol)
        p, r, f = prf(tp, fp, fn)
        rows.append(dict(tau=float(t), n_calls=int(sel.sum()), tp=tp, fp=fp, fn=fn,
                         precision=p, recall=r, f1=f))
    # average precision (step-wise, recall decreasing with tau)
    rr = np.array([x["recall"] for x in rows]); pp = np.array([x["precision"] for x in rows])
    order = np.argsort(rr); rr, pp = rr[order], pp[order]
    ap = float(np.nansum(np.diff(np.concatenate([[0.0], rr])) * pp))
    return rows, ap


# --------------------------------------------------------------------- scoring
def score_chrom(chrom, IS_p, IS_o, binbp, gt, args, have_pred, pred_is_norm=False):
    L = DM6[chrom]
    nx = len(IS_o)
    edges_bp = np.arange(nx) * binbp
    covered_o = np.isfinite(IS_o)
    covered = covered_o & (np.isfinite(IS_p) if have_pred else True)
    half = max(1, int(round(args.smooth_bp / binbp)))
    ISn_o = IS_o - running_mean_nan(IS_o, half)
    ISn_o = np.where(covered, ISn_o, np.nan)       # calls, tau and PR curve use covered positions only
    if not have_pred:
        ISn_p = None
    elif pred_is_norm:                       # TAD-head output: already IS_norm, use as is
        ISn_p = np.where(covered, IS_p, np.nan)
    else:
        ISn_p = np.where(covered, IS_p - running_mean_nan(IS_p, half), np.nan)

    g = gt[gt.chr == chrom]
    gpos = g.position.to_numpy(float); gsc = g.score.to_numpy(float)
    gidx = np.clip(np.round(gpos / binbp).astype(int), 0, nx - 1)
    in_cov = covered[gidx]
    gt_cov = gpos[in_cov]; sc_cov = gsc[in_cov]; gidx_cov = gidx[in_cov]
    # window-edge GT excluded too (within tol of an uncovered stretch would bias precision slightly; ignored)

    out = dict(chrom=chrom, binbp=binbp, radius_bp=args.radius_bp_current, tol_bp=args.tol_bp,
               n_gt_total=int(len(g)), n_gt_covered=int(in_cov.sum()),
               covered_frac=float(covered.mean()))

    def at_gt(ISn):
        v = np.stack([ISn[np.clip(gidx_cov + d, 0, nx - 1)] for d in (-1, 0, 1)], 0)
        return np.nanmean(v, 0)

    def shifted(pos):
        return (pos + args.shift_bp) % L

    def calls_block(ISn, prefix, tau):
        pos, prom = call_boundaries(ISn, binbp, tau, args.min_sep_bp)
        keep = covered[np.clip((pos // binbp).astype(int), 0, nx - 1)]
        pos = pos[keep]
        tp, fp, fn, hit = match(pos, gt_cov, args.tol_bp)
        p, r, f = prf(tp, fp, fn)
        sgt = np.sort(shifted(gt_cov)); sgt = sgt[covered[np.clip((sgt // binbp).astype(int), 0, nx - 1)]]
        tp_s, fp_s, _, _ = match(pos, sgt, args.tol_bp)
        p_s = tp_s / (tp_s + fp_s) if tp_s + fp_s else float("nan")
        return dict(tau=tau, n_calls=int(len(pos)), tp=int(tp), fp=int(fp), fn=int(fn),
                    precision=p, recall=r, f1=f, chance_precision=p_s), pos, prom, hit

    res = {}
    # --- observed (ceiling of the metric) ---
    d_o = at_gt(ISn_o)
    tau_o = tau_for_count(ISn_o, binbp, len(gt_cov), args.min_sep_bp)
    blk_o, pos_o, _, hit_o = calls_block(ISn_o, "obs", tau_o)
    sweep_o, ap_o = pr_sweep(ISn_o, binbp, gt_cov, args.tol_bp, args.min_sep_bp)
    res["obs"] = dict(depth_at_GT=float(np.nanmean(d_o)),
                      depth_at_shift=float(np.nanmean(ISn_o[np.clip((shifted(gt_cov) // binbp).astype(int), 0, nx - 1)])),
                      strength_rho=float(spearmanr(d_o, sc_cov, nan_policy="omit")[0]) if len(d_o) > 3 else float("nan"),
                      matched_count=blk_o, AP=ap_o, pr_curve=sweep_o)
    calls = {"obs": (pos_o, hit_o)}
    # --- prediction ---
    if have_pred:
        d_p = at_gt(ISn_p)
        m = covered
        a_, b_ = (ISn_p, ISn_o) if pred_is_norm else (IS_p, IS_o)     # head: compare normalised tracks
        res["IS_pearson_pred_vs_obs"] = float(pearsonr(a_[m], b_[m])[0]) if m.sum() > 10 else float("nan")
        tau_p = tau_for_count(ISn_p, binbp, len(gt_cov), args.min_sep_bp)
        blk_p, pos_p, _, hit_p = calls_block(ISn_p, "pred", tau_p)
        blk_pt, pos_pt, _, _ = calls_block(ISn_p, "pred_obs_tau", tau_o)
        sweep_p, ap_p = pr_sweep(ISn_p, binbp, gt_cov, args.tol_bp, args.min_sep_bp)
        res["pred"] = dict(depth_at_GT=float(np.nanmean(d_p)),
                           depth_at_shift=float(np.nanmean(ISn_p[np.clip((shifted(gt_cov) // binbp).astype(int), 0, nx - 1)])),
                           depth_ratio_pred_over_obs=float(np.nanmean(d_p) / np.nanmean(d_o)) if np.nanmean(d_o) != 0 else float("nan"),
                           strength_rho=float(spearmanr(d_p, sc_cov, nan_policy="omit")[0]) if len(d_p) > 3 else float("nan"),
                           matched_count=blk_p, at_obs_tau=blk_pt, AP=ap_p, pr_curve=sweep_p)
        calls["pred"] = (pos_p, hit_p)
    out.update(res)
    tracks = dict(edges_bp=edges_bp, IS_obs=IS_o, ISn_obs=ISn_o,
                  IS_pred=IS_p if have_pred else None, ISn_pred=ISn_p if have_pred else None,
                  gt_pos=gt_cov, gt_score=sc_cov)
    return out, tracks, calls


def fmt(blk):
    return (f"n={blk['n_calls']:4d} TP={blk['tp']:4d} FP={blk['fp']:4d} FN={blk['fn']:4d} "
            f"P={blk['precision']:.3f} R={blk['recall']:.3f} F1={blk['f1']:.3f} (chance P={blk['chance_precision']:.3f})")


def print_report(tag, out, have_pred):
    c = out["chrom"]
    print(f"\n=== {tag} :: {c}  bins={out['binbp']} bp  radius={out['radius_bp']} bp  tol=+-{out['tol_bp']} bp ===")
    print(f"coverage: {100 * out['covered_frac']:.1f}% of chromosome; GT boundaries {out['n_gt_covered']}/{out['n_gt_total']} inside")
    o = out["obs"]
    print(f"[obs ]  depth@GT={o['depth_at_GT']:+.3f} (shift {o['depth_at_shift']:+.3f})  strength_rho={o['strength_rho']:+.3f}  AP={o['AP']:.3f}")
    print(f"[obs ]  matched-count  tau={o['matched_count']['tau']:.3f}  {fmt(o['matched_count'])}")
    if have_pred:
        p = out["pred"]
        print(f"[pred]  IS Pearson vs obs = {out['IS_pearson_pred_vs_obs']:.3f}")
        print(f"[pred]  depth@GT={p['depth_at_GT']:+.3f} (shift {p['depth_at_shift']:+.3f})  "
              f"depth ratio pred/obs = {p['depth_ratio_pred_over_obs']:.2f}  strength_rho={p['strength_rho']:+.3f}  AP={p['AP']:.3f}")
        print(f"[pred]  matched-count  tau={p['matched_count']['tau']:.3f}  {fmt(p['matched_count'])}")
        print(f"[pred]  at obs tau     tau={p['at_obs_tau']['tau']:.3f}  {fmt(p['at_obs_tau'])}")


# ----------------------------------------------------------------------- plots
def make_plots(tag, chrom, tracks, calls, out, odir, have_pred, binbp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # 1. PR curves
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for key, col in (("obs", "k"), ("pred", "tab:orange")):
        if key not in out:
            continue
        cur = out[key]["pr_curve"]
        if cur:
            ax[0].plot([x["recall"] for x in cur], [x["precision"] for x in cur], "-o", ms=3, color=col,
                       label=f"{key} (AP {out[key]['AP']:.2f})")
            mc = out[key]["matched_count"]
            ax[0].plot(mc["recall"], mc["precision"], "*", ms=14, color=col)
    ax[0].axhline(out["obs"]["matched_count"]["chance_precision"], ls="--", color="grey", lw=1, label="chance (shifted GT)")
    ax[0].set(xlabel="recall", ylabel="precision", xlim=(0, 1), ylim=(0, 1), title=f"{tag} {chrom}: boundary calls vs GT (+-{out['tol_bp']} bp)")
    ax[0].legend(fontsize=8)
    # 2. GT pile-up of IS_norm
    W = int(round(20000 / binbp))
    for key, ISn, col in (("obs", tracks["ISn_obs"], "k"), ("pred", tracks["ISn_pred"], "tab:orange")):
        if ISn is None:
            continue
        gi = np.round(tracks["gt_pos"] / binbp).astype(int)
        rows = [ISn[g - W:g + W + 1] for g in gi if g - W >= 0 and g + W + 1 <= len(ISn)]
        if not rows:
            continue
        prof = np.nanmean(np.stack(rows), 0)
        ax[1].plot((np.arange(-W, W + 1) * binbp) / 1000, prof, color=col, label=key)
    ax[1].axvline(0, color="grey", lw=0.8); ax[1].axhline(0, color="grey", lw=0.8)
    ax[1].set(xlabel="distance from GT boundary (kb)", ylabel="IS_norm (mean)", title="pile-up at GT boundaries")
    ax[1].legend()
    fig.savefig(os.path.join(odir, f"tad_pr_pileup_{chrom}.png"), dpi=130); plt.close(fig)

    # 3. example track: 1.5 Mb region with the most GT boundaries covered
    e = tracks["edges_bp"]; span = min(1_500_000, DM6[chrom])
    gpos = tracks["gt_pos"]
    if len(gpos) and DM6[chrom] > span:
        starts = np.arange(0, DM6[chrom] - span, span // 2)
        n = [((gpos >= s) & (gpos < s + span)).sum() for s in starts]
        s0 = starts[int(np.argmax(n))]
    else:
        s0 = DM6[chrom] // 2
    sel = (e >= s0) & (e < s0 + span)
    fig, ax = plt.subplots(figsize=(14, 3.5), layout="constrained")
    ax.plot(e[sel] / 1e6, tracks["ISn_obs"][sel], color="k", lw=1, label="obs")
    if have_pred:
        ax.plot(e[sel] / 1e6, tracks["ISn_pred"][sel], color="tab:orange", lw=1, label="pred")
    ymin = np.nanmin(tracks["ISn_obs"][sel]) if np.isfinite(tracks["ISn_obs"][sel]).any() else -1
    for gp in gpos[(gpos >= s0) & (gpos < s0 + span)]:
        ax.axvline(gp / 1e6, color="tab:blue", alpha=0.35, lw=0.8)
    for key, col, yoff in (("obs", "k", 0.0), ("pred", "tab:orange", 0.08)):
        if key in calls:
            pos, hit = calls[key]
            m = (pos >= s0) & (pos < s0 + span)
            ax.plot(pos[m] / 1e6, np.full(m.sum(), ymin * (1.15 + yoff)), "|", color=col, ms=10, label=f"{key} calls")
    ax.set(xlabel=f"{chrom} (Mb)", ylabel="IS_norm", title=f"{tag}: insulation track, blue = GT boundaries")
    ax.legend(fontsize=8, ncol=4)
    fig.savefig(os.path.join(odir, f"tad_track_{chrom}.png"), dpi=130); plt.close(fig)


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--chiron-dump", help="Chiron3D --dump-matrices directory")
    src.add_argument("--chimaera-pred", nargs="+", help="one or more Chimaera pred_*.npz files (same col_bp)")
    ap.add_argument("--gt", required=True, help="TableS3_boundaries.xlsx (or a 3-column tsv: chr position score)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chroms", nargs="+", default=None, help="restrict to these chromosomes (default: all in input)")
    ap.add_argument("--radius-bp", type=int, nargs="+", default=[8000, 4000],
                    help="insulation diamond radius/radii in bp (default: 8000 4000; the first is the headline)")
    ap.add_argument("--tol-bp", type=int, default=2000, help="match tolerance call<->GT (default +-2 kb)")
    ap.add_argument("--smooth-bp", type=int, default=100000, help="running-mean half-window for IS_norm")
    ap.add_argument("--min-sep-bp", type=int, default=2400, help="minimum distance between two calls (GT min spacing is 2.5 kb)")
    ap.add_argument("--min-frac", type=float, default=0.8, help="IS undefined if fewer than this fraction of diamond pixels have data")
    ap.add_argument("--shift-bp", type=int, default=1_000_000, help="shift for the chance control")
    ap.add_argument("--obs-only", action="store_true", help="score only the observed map (metric ceiling)")
    ap.add_argument("--head", action="store_true",
                    help="score the TAD head's own track (tad_pred in a v7a Chiron3D dump) instead of the predicted map")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    gt = load_gt(args.gt)
    have_pred = not args.obs_only

    if args.chiron_dump:
        # load with a generous s_max first to learn binbp, then set s_max = 2w
        probe = np.load(sorted(glob.glob(os.path.join(args.chiron_dump, "matrices_*.npz")))[0])
        binbp = int(probe["resolution"])
    else:
        binbp = int(np.load(args.chimaera_pred[0])["col_bp"])
    radii = list(args.radius_bp)
    ws = [int(round(r / binbp)) for r in radii]
    s_max = 2 * max(ws)
    head_tracks = {} if args.head else None
    if args.head and not args.chiron_dump:
        sys.exit("--head needs --chiron-dump")
    if args.chiron_dump:
        bands, _ = load_chiron_dump(args.chiron_dump, s_max, obs_only=args.obs_only or args.head, head=head_tracks)
    else:
        bands, _ = load_chimaera_preds(args.chimaera_pred, s_max, obs_only=args.obs_only)
    print(f"[geom] bin={binbp} bp  radii={radii} bp = {ws} bins")
    band_means = {ch: (bp_.mean() if have_pred and not args.head else None, bo_.mean(), sorted(bo_.seps_seen))
                  for ch, (bp_, bo_) in bands.items()}

    summary = dict(tag=args.tag, source=args.chiron_dump or args.chimaera_pred, args=vars(args), radii={})
    for r_bp, w in zip(radii, ws):
        rtag = f"r{r_bp}"
        rdir = os.path.join(args.out, rtag); os.makedirs(rdir, exist_ok=True)
        per_chrom = {}
        print(f"\n################ radius {r_bp} bp = {w} bins ################")
        for chrom in sorted(band_means):
            if args.chroms and chrom not in args.chroms:
                continue
            Bp, Bo, seps = band_means[chrom]
            seps_w = [s for s in seps if s < 2 * w]
            missing = [s for s in range(1, 2 * w) if s not in seps]
            n_pix = sum(min(s, 2 * w - s) for s in seps_w)
            if missing:
                print(f"[geom] {chrom}: diamond separations without data: {missing}"
                      f" (expected for Chimaera strips: removed first diagonals / every 2nd separation)")
            if n_pix == 0:
                print(f"[geom] {chrom}: no data inside a {r_bp} bp diamond -- skipped"); continue
            print(f"[geom] {chrom}: diamond uses {n_pix}/{w * w} pixels (separations {seps_w[0]}..{seps_w[-1]}, {len(seps_w)} of {2 * w - 1})")
            args.radius_bp_current = r_bp
            IS_o, _ = insulation(Bo, w, args.min_frac, seps)
            if args.head:
                if r_bp not in head_tracks.get(chrom, {}):
                    print(f"[head] {chrom}: the head has no {r_bp} bp track (has {sorted(head_tracks.get(chrom, {}))}) -- skipped"); continue
                IS_p = head_tracks[chrom][r_bp][:len(IS_o)]
            else:
                IS_p = insulation(Bp, w, args.min_frac, seps)[0] if have_pred else np.full_like(IS_o, np.nan)
            out, tracks, calls = score_chrom(chrom, IS_p, IS_o, binbp, gt, args, have_pred, pred_is_norm=args.head)
            out["radius_bp"] = r_bp
            print_report(args.tag, out, have_pred)
            per_chrom[chrom] = out
            np.savez_compressed(os.path.join(rdir, f"tad_tracks_{chrom}.npz"),
                                **{k: v for k, v in tracks.items() if v is not None})
            for key, (pos, hit) in calls.items():
                pd.DataFrame({"chrom": chrom, "position": pos}).to_csv(
                    os.path.join(rdir, f"calls_{key}_{chrom}.tsv"), sep="\t", index=False)
            pd.DataFrame({"chrom": chrom, "position": tracks["gt_pos"], "score": tracks["gt_score"],
                          **{f"hit_{k}": v[1] for k, v in calls.items()}}).to_csv(
                os.path.join(rdir, f"gt_hits_{chrom}.tsv"), sep="\t", index=False)
            if not args.no_plots:
                make_plots(f"{args.tag} r={r_bp // 1000}kb", chrom, tracks, calls, out, rdir, have_pred, binbp)
        pooled = {}
        for key in ("obs", "pred"):
            blks = [c[key]["matched_count"] for c in per_chrom.values() if key in c]
            if blks:
                tp, fp, fn = (sum(b[k] for b in blks) for k in ("tp", "fp", "fn"))
                p, r, f = prf(tp, fp, fn)
                pooled[key] = dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=f)
        summary["radii"][rtag] = dict(radius_bp=r_bp, per_chrom=per_chrom, pooled_matched_count=pooled)
    with open(os.path.join(args.out, "tad_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    print(f"\n[write] {args.out}/tad_summary.json")


if __name__ == "__main__":
    main()