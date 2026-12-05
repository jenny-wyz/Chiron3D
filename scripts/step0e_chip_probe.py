#!/usr/bin/env python3
"""
step0e_chip_probe.py  --  does the trained DCNN trunk know protein-binding motifs?

Question (1a vs 1b):
  1a  the trunk never learned motif-like features          -> pretraining is the fix
  1b  the trunk knows them, the 400-position average hides -> fix the pooling instead

Method. For every 1 kb DNA window of labels_1kb.npz (made by make_labels.py):
  * run the trunk exactly as in training (525,248 bp input, 1,024 bp flank trimmed),
    take its output BEFORE projector/pooling: 256 numbers at each of 500 positions
  * squeeze the 500 positions two ways:  mean  (what Chiron3D does)  and  max
  * fit a plain logistic regression  features -> "is protein X bound here?"
    on the training chromosomes, pick the L2 strength on chr2L, score on chrX
Compared feature sets:
  kmer3        2-mer + 3-mer frequencies (80)      pure composition
  kmer6        6-mer frequencies (4096)            "bag of short motifs", no neural net
  trunk_mean   trained trunk, mean over the window (256)
  trunk_max    trained trunk, max over the window  (256)
  trunk_both   mean + max (512)
  random_both  same trunk architecture with RANDOM weights, mean + max (512)

Run from the Chiron3D repo root on a GPU node (see step0e.sbatch):
  python3 scripts/step0e_chip_probe.py \
     --ckpt checkpoints_dcnn_v4c_s80/models/epoch=39-step=3280.ckpt \
     --fasta /cluster/work/boeva/wangyiz/Gambetta/data_new/dm6.fa \
     --labels /cluster/work/boeva/wangyiz/dm6chip/labels/labels_1kb.npz \
     --out results/step0e/s80

--ckpt may also be a stage-1 trunk_best.pt (pretrain_trunk.py): its trunk is then run on 525,248 bp
inputs, exactly as Chiron3D feeds it, to check that it still reads motifs at that input length.

Stage 1 (features) is cached in <out>_feats.npz; rerun with the same --out to redo only the probes.
"""
import argparse, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.getcwd())

WIN = 1000
LAMBDAS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


# ----------------------------------------------------------------------------- sequence
def onehot(seq):
    """str -> (4, L) float32, order A,C,G,T, N = all zeros (same as the training dataset)."""
    lut = np.full(256, 4, np.uint8)
    for i, ch in enumerate("ACGT"):
        lut[ord(ch)] = i; lut[ord(ch.lower())] = i
    idx = lut[np.frombuffer(seq.encode("ascii"), np.uint8)]
    out = np.zeros((5, len(idx)), np.float32)
    out[idx, np.arange(len(idx))] = 1
    return out[:4]


def kmer_freq(code, k, n_win):
    """code: (n_win*WIN,) int in 0..3, or 4 for N. Returns (n_win, 4**k) frequencies per window."""
    L = len(code)
    idx = np.zeros(L - k + 1, np.int64); ok = np.ones(L - k + 1, bool)
    for j in range(k):
        c = code[j:L - k + 1 + j]
        idx = idx * 4 + np.minimum(c, 3); ok &= c < 4
    nk = 4 ** k
    pos = np.arange(L - k + 1)
    w = pos // WIN
    keep = ok & ((pos + k - 1) // WIN == w)          # k-mer must lie inside one window
    flat = np.bincount(w[keep] * nk + idx[keep], minlength=n_win * nk).reshape(n_win, nk).astype(np.float32)
    return flat / np.maximum(flat.sum(1, keepdims=True), 1)


# ----------------------------------------------------------------------------- features
def extract(a, dev):
    import pyfaidx
    from src.models.model.dcnn_trunk import DCNNTrunk

    lab = np.load(a.labels, allow_pickle=False)
    key = {(c, int(s)): i for i, (c, s) in enumerate(zip(lab["chrom"], lab["start"]))}
    assert int(lab["end"][0] - lab["start"][0]) == WIN, "labels must be 1 kb windows (make_labels.py default)"

    if a.ckpt == "RANDOM":                            # plumbing test only
        input_width, flank, trunk = a.test_width, 1024, DCNNTrunk().to(dev).eval()
        print("[step0e] --ckpt RANDOM: no checkpoint, 'trained' trunk is random too (test mode)")
    elif a.ckpt.endswith(".pt"):                     # a stage-1 trunk_best.pt from pretrain_trunk.py
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        if "trunk" not in ck:
            sys.exit(f"{a.ckpt} has no 'trunk' entry: not a pretrain_trunk.py file")
        trunk = DCNNTrunk(use_checkpoint=False)
        norm = ck.get("args", {}).get("trunk_norm", "bn")
        if norm == "gn":                            # same conversion as convert_bn_to_gn_keep_affine (utils.py)
            def to_gn(m):
                for name, child in m.named_children():
                    if isinstance(child, torch.nn.BatchNorm1d):
                        setattr(m, name, torch.nn.GroupNorm(1, child.num_features, eps=child.eps))
                    else:
                        to_gn(child)
            to_gn(trunk)
        trunk.load_state_dict(ck["trunk"], strict=True)
        trunk = trunk.to(dev).eval()
        input_width, flank = a.test_width, 1024      # default 525,248 bp: exactly how Chiron3D feeds it
        print(f"[step0e] pretrained trunk {a.ckpt}: norm={norm}, pretrain epoch {ck.get('epoch')}, "
              f"input {input_width:,} bp (stage 1 used 2,024 bp)")
    else:
        torch.serialization.add_safe_globals([argparse.Namespace])
        from src.models.training.module import TrainModule
        module = TrainModule.load_from_checkpoint(a.ckpt, map_location=dev).to(dev).eval()
        m, ck = module.model, module.hparams["args"]
        assert ck.trunk == "dcnn", f"this probe is for --trunk dcnn checkpoints, got {ck.trunk}"
        input_width, flank, trunk = int(m.input_width), int(m.flank), m.trunk
        print(f"[step0e] checkpoint: res={ck.resolution} N={ck.n_bins} flank={flank} "
              f"input={input_width} pool={getattr(m, 'pool_mode', 'mean')}")
    torch.manual_seed(0)
    rnd = DCNNTrunk().to(dev).eval()                  # same architecture, random weights
    n_tr = sum(p.numel() for p in trunk.parameters()); n_rd = sum(p.numel() for p in rnd.parameters())
    print(f"[step0e] trunk params: trained {n_tr:,}  random control {n_rd:,}")

    core = (input_width - 2 * flank) // WIN * WIN     # 523,000 bp of each 523,200 bp window are used
    n_win = core // WIN
    fa = pyfaidx.Fasta(a.fasta)
    names = {(c if c.startswith("chr") else "chr" + c): c for c in fa.keys()}
    out = {k: [] for k in ("row", "kmer3", "kmer6", "t_mean", "t_max", "r_mean", "r_max")}
    t0 = time.time()
    for chrom in a.chroms:
        if chrom not in names:
            sys.exit(f"{chrom} not in {a.fasta}; it has {list(fa.keys())[:8]}")
        rec = fa[names[chrom]]; L = len(rec)
        n_chunks = L // core
        if a.max_chunks:
            n_chunks = min(n_chunks, a.max_chunks)
        for ci in range(n_chunks):
            s0 = ci * core                            # first base of the scored part
            lo, hi = s0 - flank, s0 - flank + input_width
            seq = rec[max(lo, 0):min(hi, L)].seq
            seq = "N" * (0 - min(lo, 0)) + seq + "N" * (max(hi, L) - L)
            assert len(seq) == input_width
            oh = onehot(seq)
            x = torch.from_numpy(oh)[None].to(dev)
            feats = []
            with torch.no_grad():
                for net in (trunk, rnd):
                    h = net(x)                                        # (1, 256, input_width/2) @ 2 bp
                    h = h[..., flank // 2: flank // 2 + core // 2]     # drop flank, keep the scored part
                    h = h.float().view(1, 256, n_win, WIN // 2)
                    feats += [h.mean(-1)[0].T.cpu().numpy(), h.amax(-1)[0].T.cpu().numpy()]
            code = np.where(oh.sum(0) > 0, oh.argmax(0), 4)[flank:flank + core]
            rows = np.array([key.get((chrom, s0 + j * WIN), -1) for j in range(n_win)])
            good = (rows >= 0) & ((code.reshape(n_win, WIN) < 4).mean(1) > 0.5)   # skip mostly-N windows
            out["row"].append(rows[good])
            out["kmer3"].append(np.concatenate([kmer_freq(code, 2, n_win), kmer_freq(code, 3, n_win)], 1)[good])
            out["kmer6"].append(kmer_freq(code, 6, n_win)[good].astype(np.float16))
            for k, f in zip(("t_mean", "t_max", "r_mean", "r_max"), feats):
                out[k].append(f[good].astype(np.float32))
            if ci % 10 == 0:
                print(f"  {chrom} chunk {ci + 1}/{n_chunks}  ({time.time() - t0:.0f} s)", flush=True)
    res = {k: np.concatenate(v) for k, v in out.items()}
    r = res["row"]
    res.update(labels=lab["labels"][r], split=lab["split"][r], chrom=lab["chrom"][r],
               start=lab["start"][r], tracks=lab["tracks"])
    np.savez(a.out + "_feats.npz", **res)
    print(f"[step0e] features for {len(r):,} windows -> {a.out}_feats.npz")
    return res


# ----------------------------------------------------------------------------- probe
def auroc(y, s):
    order = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    ss = s[order]; i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j + 2) / 2
        i = j + 1
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def avg_prec(y, s):
    o = np.argsort(-s, kind="mergesort"); yy = y[o]
    tp = np.cumsum(yy); prec = tp / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / max(yy.sum(), 1))


def fit_logreg(Xtr, Ytr, lam, dev, iters=300):
    """Multi-label logistic regression (one independent classifier per track), L2 = lam."""
    D, T = Xtr.shape[1], Ytr.shape[1]
    W = torch.zeros(D, T, device=dev, requires_grad=True)
    b = torch.zeros(T, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, history_size=20,
                            tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Xtr @ W + b, Ytr, reduction="mean") * T + lam * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def probe(res, a, dev):
    tracks = [str(t) for t in res["tracks"]]
    sp = res["split"]; tr, va, te = sp == "train", sp == "val", sp == "test"
    Y = res["labels"].astype(np.float32)
    print(f"\n[probe] windows: train {tr.sum():,}  val {va.sum():,}  test {te.sum():,}")
    print("[probe] test positives: " + ", ".join(f"{t} {int(Y[te, i].sum())}" for i, t in enumerate(tracks)))
    sets = {
        "kmer3": res["kmer3"],
        "kmer6": res["kmer6"].astype(np.float32),
        "trunk_mean": res["t_mean"],
        "trunk_max": res["t_max"],
        "trunk_both": np.concatenate([res["t_mean"], res["t_max"]], 1),
        "random_both": np.concatenate([res["r_mean"], res["r_max"]], 1),
    }
    Yt = torch.tensor(Y, device=dev)
    rows = []
    for name, X in sets.items():
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xs = torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev)
        best = [(-1, None)] * len(tracks)
        for lam in LAMBDAS:
            W, b = fit_logreg(Xs[tr], Yt[tr], lam, dev)
            S = (Xs @ W + b).cpu().numpy()
            for i in range(len(tracks)):
                v = avg_prec(Y[va, i], S[va, i]) if Y[va, i].sum() > 0 else 0.0
                if v > best[i][0]:
                    best[i] = (v, (lam, auroc(Y[tr, i], S[tr, i]), auroc(Y[te, i], S[te, i]),
                                   avg_prec(Y[te, i], S[te, i])))
        for i, t in enumerate(tracks):
            lam, a_tr, a_te, ap_te = best[i][1]
            rows.append((name, t, a_tr, a_te, ap_te, lam))
        print(f"  fitted {name} ({X.shape[1]} features)", flush=True)

    base = {t: float(Y[te, i].mean()) for i, t in enumerate(tracks)}
    with open(a.out + "_probe.tsv", "w") as f:
        f.write("features\ttrack\tauroc_train\tauroc_test\tauprc_test\tchance_auprc\tlambda\n")
        for name, t, a_tr, a_te, ap, lam in rows:
            f.write(f"{name}\t{t}\t{a_tr:.4f}\t{a_te:.4f}\t{ap:.4f}\t{base[t]:.4f}\t{lam:g}\n")

    for title, col in (("AUROC on chrX (0.5 = chance, 1 = perfect)", 3),
                       ("AUPRC on chrX (chance = share of positive windows, 1 = perfect)", 4)):
        print(f"\n{title}")
        print(f"  {'features':12s}" + "".join(f"{t:>8s}" for t in tracks) + f"{'mean':>8s}")
        if col == 4:
            print(f"  {'(chance)':12s}" + "".join(f"{base[t]:8.3f}" for t in tracks))
        for name in sets:
            v = [r[col] for r in rows if r[0] == name]
            print(f"  {name:12s}" + "".join(f"{x:8.3f}" for x in v) + f"{np.mean(v):8.3f}")
    print(f"\n[done] {a.out}_probe.tsv")
    print("""
How to read it (use the AUPRC table, 'mean' column and the single proteins):
  trunk_both ~ kmer3, well below kmer6   -> 1a: the trunk carries composition only. Pretrain it.
  trunk_max  >> trunk_mean, >= kmer6     -> 1b: the trunk knows motifs, the average hides them.
  trunk_both ~ random_both               -> Micro-C training taught the trunk nothing a random net lacks.
  auroc_train >> auroc_test (in the tsv) -> the features memorise training DNA.""")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True, help="output prefix")
    ap.add_argument("--chroms", nargs="+", default=["chr2L", "chr2R", "chr3L", "chr3R", "chr4", "chrX"])
    ap.add_argument("--max-chunks", type=int, default=0, help="debug: only the first K chunks per chromosome")
    ap.add_argument("--redo-features", action="store_true")
    ap.add_argument("--test-width", type=int, default=525248,
                    help="input bp for --ckpt RANDOM or a trunk_best.pt (default = Chiron3D's 525,248)")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[step0e] device {dev}")
    cache = a.out + "_feats.npz"
    if os.path.exists(cache) and not a.redo_features:
        print(f"[step0e] using cached features {cache}")
        z = np.load(cache, allow_pickle=False); res = {k: z[k] for k in z.files}
    else:
        res = extract(a, dev)
    probe(res, a, dev)


if __name__ == "__main__":
    main()