#!/usr/bin/env python3
"""
pretrain_trunk.py  --  stage 1: teach the DCNN trunk to read DNA, using ChIP/ATAC peak labels.

What it trains
    DNA (1,000 bp window + 512 bp flank each side = 2,024 bp)
      -> DCNNTrunk  (the SAME class Chiron3D_DCNN uses, random start)   256 numbers every 2 bp
      -> keep the middle 500 positions (= the 1,000 bp window), GELU, MAX over them
      -> dropout -> one linear layer -> one yes/no answer per track (CTCF, Cp190, ...)
    Loss: binary cross-entropy, every track counts the same.
    Only the trunk is kept afterwards; the linear layer is thrown away.

Data split (never changes; identical to the Micro-C models)
    train = chr2R, chr3L, chr3R, chr4      val = chr2L (early stopping)      test = chrX (scored once, at the end)

Run from the Chiron3D repo root on a GPU node (see pretrain_trunk.sbatch):
    python3 scripts/pretrain_trunk.py \
        --fasta  /cluster/work/boeva/wangyiz/Gambetta/data_new/dm6.fa \
        --labels /cluster/work/boeva/wangyiz/dm6chip/labels/labels_1kb_s200.npz \
        --out    checkpoints_trunk_pretrain/p1

Writes into --out/
    trunk_best.pt     {"trunk": state_dict of DCNNTrunk, "tracks", "args", "val", "test"}   <- used by stage 2
    last.pt           full training state (for --resume)
    log.tsv           one line per epoch: loss, val AUROC/AUPRC per track
    test_metrics.tsv  final chrX scores of the best epoch, comparable with step0e's tables

Val/test are always scored on the windows whose start is a multiple of 1,000, i.e. exactly the
windows step0e_chip_probe.py scored, so the chrX AUPRC here can be put next to kmer6 (mean 0.376).
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata

sys.path.insert(0, os.getcwd())

WIN = 1000
DM6 = {"chr2L": 23513712, "chr2R": 25286936, "chr3L": 28110227,
       "chr3R": 32079331, "chr4": 1348131, "chrX": 23542271}
HELD_OUT = {"chrX": "test", "chr2L": "val"}


# ----------------------------------------------------------------------------- model
def bn_to_gn(module):
    """BatchNorm1d -> GroupNorm(1, C), keeping weight/bias. Same as convert_bn_to_gn_keep_affine in
    src/models/training/utils.py, which Chiron3D applies to the trunk for --trunk-norm gn (v7 recipe)."""
    n = 0
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm1d):
            gn = nn.GroupNorm(num_groups=1, num_channels=child.num_features, eps=child.eps)
            with torch.no_grad():
                gn.weight.copy_(child.weight); gn.bias.copy_(child.bias)
            setattr(module, name, gn); n += 1
        else:
            n += bn_to_gn(child)
    return n


class TrunkClassifier(nn.Module):
    def __init__(self, n_tracks, flank, dropout_head=0.2, trunk_norm="bn"):
        super().__init__()
        from src.models.model.dcnn_trunk import DCNNTrunk
        self.trunk = DCNNTrunk(asap_ckpt=None, dropout=0.1, use_checkpoint=False)
        if trunk_norm == "gn":
            print(f"[model] trunk BatchNorm -> GroupNorm: {bn_to_gn(self.trunk)} layers")
        self.lo, self.hi = flank // 2, flank // 2 + WIN // 2          # middle 500 positions (2 bp each)
        self.drop = nn.Dropout(dropout_head)
        self.head = nn.Linear(self.trunk.out_channels, n_tracks)

    def forward(self, x):                       # x: (B, 4, 2*flank + 1000)
        h = self.trunk(x)                       # (B, 256, L/2)
        h = F.gelu(h[..., self.lo:self.hi])     # same order as Chiron3D --pool max: GELU, then max
        return self.head(self.drop(h.amax(-1)))


# ----------------------------------------------------------------------------- data
def load_genome(fasta, flank, test_genome=False):
    """All six chromosomes as one uint8 array (0..3 = A,C,G,T, 4 = N), with N padding around each."""
    import pyfaidx
    fa = pyfaidx.Fasta(fasta)
    names = {(c if c.startswith("chr") else "chr" + c): c for c in fa.keys()}
    lut = np.full(256, 4, np.uint8)
    for i, ch in enumerate("ACGT"):
        lut[ord(ch)] = i; lut[ord(ch.lower())] = i
    parts, offset, pos = [], {}, 0
    pad = np.full(flank + WIN, 4, np.uint8)
    sizes = {c: len(fa[n]) for c, n in names.items()} if test_genome else DM6
    for c, L in sizes.items():
        if c not in names:
            sys.exit(f"[data] {c} not found in {fasta} (it has {list(fa.keys())[:8]})")
        seq = np.frombuffer(str(fa[names[c]][:].seq).encode("ascii"), np.uint8)
        if len(seq) != L:
            sys.exit(f"[data] {c} is {len(seq):,} bp in the fasta but dm6 has {L:,}: wrong genome build")
        parts += [pad, lut[seq]]
        offset[c] = pos + len(pad)
        pos += len(pad) + L
    parts.append(pad)
    g = np.concatenate(parts)
    print(f"[data] genome loaded: {len(g):,} bases incl. padding, N fraction {np.mean(g == 4):.4f}")
    return g, offset


def prepare(a):
    z = np.load(a.labels, allow_pickle=False)
    chrom, start, Y, split = z["chrom"], z["start"].astype(np.int64), z["labels"], z["split"]
    tracks = [str(t) for t in z["tracks"]]
    assert int(z["end"][0] - z["start"][0]) == WIN, "labels must be 1,000 bp windows"
    for c, s in HELD_OUT.items():                                  # the split must be the agreed one
        got = set(split[chrom == c])
        assert got == {s}, f"{c} must be '{s}' in the label file, found {got}"
    assert not (set(chrom[split == "train"]) & set(HELD_OUT)), "held-out chromosome in the training split"
    if a.drop_tracks:
        keep = [i for i, t in enumerate(tracks) if t not in a.drop_tracks]
        missing = set(a.drop_tracks) - set(tracks)
        assert not missing, f"--drop-tracks {missing} not in {tracks}"
        Y, tracks = Y[:, keep], [tracks[i] for i in keep]

    G, off = load_genome(a.fasta, a.flank, a.test_genome)
    missing = set(str(c) for c in np.unique(chrom)) - set(off)
    assert not missing, f"label file has chromosomes not in the genome: {missing}"
    gstart = np.array([off[str(c)] for c in chrom], dtype=np.int64) + start   # position in G
    # drop windows that are mostly N
    csum = np.concatenate([[0], np.cumsum(G == 4)])
    n_frac = (csum[gstart + WIN] - csum[gstart]) / WIN
    ok = n_frac <= 0.5
    on_grid = (start % WIN) == 0                                   # the windows step0e scored
    idx = {"train": np.flatnonzero(ok & (split == "train")),
           "val": np.flatnonzero(ok & (split == "val") & on_grid),
           "test": np.flatnonzero(ok & (split == "test") & on_grid)}
    print(f"[data] windows  train {len(idx['train']):,}  val {len(idx['val']):,}  test {len(idx['test']):,}"
          f"   (dropped {int((~ok).sum()):,} mostly-N windows)")
    print(f"[data] {'track':8s} {'train+':>9s} {'val+':>7s} {'test+':>7s} {'train frac':>11s}")
    for i, t in enumerate(tracks):
        tr, va, te = (Y[idx[k], i] for k in ("train", "val", "test"))
        print(f"[data] {t:8s} {int(tr.sum()):9,d} {int(va.sum()):7,d} {int(te.sum()):7,d} {tr.mean():11.4f}")
        assert tr.sum() > 0 and va.sum() > 0 and te.sum() > 0, f"track {t} has a split with no positives"
    return G, gstart, Y, idx, tracks


def batch_onehot(G_t, gstart_t, rows, flank, dev, rc=None):
    """rows: LongTensor of window indices. Returns (B, 4, 2*flank+WIN) float one-hot, N = zeros."""
    L = WIN + 2 * flank
    pos = (gstart_t[rows] - flank)[:, None] + torch.arange(L, device=dev)[None, :]
    code = G_t[pos].long()                                         # (B, L) 0..4
    x = F.one_hot(code, 5)[..., :4].permute(0, 2, 1).float()       # (B, 4, L), A,C,G,T
    if rc is not None and rc.any():                                # reverse complement: flip length and channels
        x[rc] = x[rc].flip(1).flip(2)
    return x


# ----------------------------------------------------------------------------- metrics
def auroc(y, s):
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y, s):
    o = np.argsort(-s, kind="mergesort"); yy = y[o]
    prec = np.cumsum(yy) / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / max(yy.sum(), 1))


@torch.no_grad()
def evaluate(model, G_t, gstart_t, Y, rows, a, dev, both_strands=True):
    model.eval()
    out = []
    rows_t = torch.as_tensor(rows, device=dev)
    for i in range(0, len(rows), a.batch * 2):
        r = rows_t[i:i + a.batch * 2]
        x = batch_onehot(G_t, gstart_t, r, a.flank, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            lg = model(x).float()
            if both_strands:                                       # average forward and reverse-complement
                lg = 0.5 * (lg + model(x.flip(1).flip(2)).float())
        out.append(lg.cpu().numpy())
    S = np.concatenate(out); y = Y[rows].astype(np.int8)
    return ([auroc(y[:, i], S[:, i]) for i in range(y.shape[1])],
            [auprc(y[:, i], S[:, i]) for i in range(y.shape[1])])


# ----------------------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--labels", required=True, help="npz from make_labels.py (use --stride 200 for training)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--drop-tracks", nargs="*", default=[], help="track names to leave out, e.g. ATAC")
    ap.add_argument("--trunk-norm", default="bn", choices=["bn", "gn"],
                    help="must match the Chiron3D run that will load this trunk (v7 recipe uses gn)")
    ap.add_argument("--flank", type=int, default=512, help="bp of context on each side of the 1 kb window")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--neg-keep", type=float, default=0.5,
                    help="share of all-negative training windows used per epoch (re-drawn every epoch)")
    ap.add_argument("--patience", type=int, default=3, help="stop after this many epochs without a better val AUPRC")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    ap.add_argument("--max-steps-per-epoch", type=int, default=0, help="debug only")
    ap.add_argument("--test-genome", action="store_true", help="debug only: accept a non-dm6 toy fasta")
    a = ap.parse_args()
    assert a.flank % 2 == 0 and a.flank >= 352, "flank must be even and >= 352 bp (half the trunk's ~700 bp view)"
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] device {dev}; args {vars(a)}")

    G, gstart, Y, idx, tracks = prepare(a)
    G_t = torch.as_tensor(G, device=dev); gstart_t = torch.as_tensor(gstart, device=dev)
    Y_t = torch.as_tensor(Y, dtype=torch.float32, device=dev)

    model = TrunkClassifier(len(tracks), a.flank, trunk_norm=a.trunk_norm).to(dev)
    n_par = sum(p.numel() for p in model.trunk.parameters())
    print(f"[setup] trunk parameters {n_par:,}; tracks {tracks}")

    tr = idx["train"]
    is_pos = Y[tr].sum(1) > 0
    pos_rows, neg_rows = tr[is_pos], tr[~is_pos]
    n_neg = int(round(a.neg_keep * len(neg_rows)))
    steps_per_epoch = (len(pos_rows) + n_neg) // a.batch
    if a.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, a.max_steps_per_epoch)
    total = steps_per_epoch * a.epochs
    print(f"[setup] per epoch: {len(pos_rows):,} windows with a label + {n_neg:,} of {len(neg_rows):,} without "
          f"= {steps_per_epoch:,} steps of {a.batch}")

    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr)

    def lr_at(step):
        if step < a.warmup_steps:
            return (step + 1) / a.warmup_steps
        return 0.5 * (1 + math.cos(math.pi * (step - a.warmup_steps) / max(1, total - a.warmup_steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    start_ep, best, bad, step = 0, -1.0, 0, 0
    last = os.path.join(a.out, "last.pt")
    if a.resume:
        if not os.path.exists(last):
            sys.exit(f"--resume given but {last} does not exist")
        ck = torch.load(last, map_location=dev, weights_only=False)
        assert ck["tracks"] == tracks, "label tracks differ from the run being resumed"
        has_bn = any("running_mean" in k for k in ck["model"])
        assert has_bn == (a.trunk_norm == "bn"), "--trunk-norm differs from the run being resumed"
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_ep, best, bad, step = ck["epoch"] + 1, ck["best"], ck["bad"], ck["step"]
        print(f"[resume] continuing at epoch {start_ep + 1}, best val AUPRC so far {best:.4f}")
    else:
        if os.path.exists(os.path.join(a.out, "trunk_best.pt")):
            sys.exit(f"{a.out}/trunk_best.pt already exists. Use a new --out, or --resume.")
        with open(os.path.join(a.out, "log.tsv"), "w") as f:
            f.write("epoch\ttrain_loss\tval_auprc_mean\tval_auroc_mean\t" +
                    "\t".join(f"val_auprc_{t}" for t in tracks) + "\tminutes\n")

    rng = np.random.default_rng(a.seed + 1000 * start_ep)
    t0 = time.time()
    for ep in range(start_ep, a.epochs):
        model.train()
        rows = np.concatenate([pos_rows, rng.choice(neg_rows, n_neg, replace=False)])
        rng.shuffle(rows)
        rows_t = torch.as_tensor(rows, device=dev)
        run, n_run = 0.0, 0
        for bi in range(steps_per_epoch):
            r = rows_t[bi * a.batch:(bi + 1) * a.batch]
            rc = torch.rand(len(r), device=dev) < 0.5
            x = batch_onehot(G_t, gstart_t, r, a.flank, dev, rc)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits.float(), Y_t[r])
            if not torch.isfinite(loss):
                sys.exit(f"[train] loss is {loss.item()} at epoch {ep + 1} step {bi}: stopping. "
                         f"Try --lr {a.lr / 3:g}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            run += loss.item(); n_run += 1
            if bi % 200 == 0:
                el = time.time() - t0
                print(f"  epoch {ep + 1}/{a.epochs} step {bi}/{steps_per_epoch} loss {run / n_run:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e}  ({el / 60:.1f} min)", flush=True)
        roc, prc = evaluate(model, G_t, gstart_t, Y, idx["val"], a, dev)
        m_prc, m_roc = float(np.mean(prc)), float(np.nanmean(roc))
        mins = (time.time() - t0) / 60
        print(f"[epoch {ep + 1}] train loss {run / n_run:.4f} | val (chr2L) AUPRC mean {m_prc:.4f}  "
              f"AUROC mean {m_roc:.4f} | " + "  ".join(f"{t} {v:.3f}" for t, v in zip(tracks, prc)), flush=True)
        with open(os.path.join(a.out, "log.tsv"), "a") as f:
            f.write(f"{ep + 1}\t{run / n_run:.5f}\t{m_prc:.4f}\t{m_roc:.4f}\t" +
                    "\t".join(f"{v:.4f}" for v in prc) + f"\t{mins:.1f}\n")
        if m_prc > best:
            best, bad = m_prc, 0
            torch.save({"trunk": model.trunk.state_dict(), "head": model.head.state_dict(), "tracks": tracks,
                        "args": vars(a), "epoch": ep + 1, "val_auprc": dict(zip(tracks, prc)),
                        "val_auroc": dict(zip(tracks, roc))}, os.path.join(a.out, "trunk_best.pt"))
            print(f"[epoch {ep + 1}] new best, saved trunk_best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best, "bad": bad, "step": step, "tracks": tracks}, last)
        if bad >= a.patience:
            print(f"[stop] no better val AUPRC for {a.patience} epochs")
            break

    # ---- final: reload the best trunk into a FRESH DCNNTrunk (strict), score chrX once ----
    ck = torch.load(os.path.join(a.out, "trunk_best.pt"), map_location=dev, weights_only=False)
    fresh = TrunkClassifier(len(tracks), a.flank, trunk_norm=ck["args"].get("trunk_norm", "bn")).to(dev)
    fresh.trunk.load_state_dict(ck["trunk"], strict=True)
    fresh.head.load_state_dict(ck["head"], strict=True)
    roc, prc = evaluate(fresh, G_t, gstart_t, Y, idx["test"], a, dev)
    chance = [float(Y[idx["test"], i].mean()) for i in range(len(tracks))]
    ck["test_auprc"], ck["test_auroc"] = dict(zip(tracks, prc)), dict(zip(tracks, roc))
    torch.save(ck, os.path.join(a.out, "trunk_best.pt"))
    with open(os.path.join(a.out, "test_metrics.tsv"), "w") as f:
        f.write("track\tauroc_chrX\tauprc_chrX\tchance_auprc\n")
        for t, r_, p_, c_ in zip(tracks, roc, prc, chance):
            f.write(f"{t}\t{r_:.4f}\t{p_:.4f}\t{c_:.4f}\n")
        f.write(f"mean\t{np.nanmean(roc):.4f}\t{np.mean(prc):.4f}\t\n")
    print(f"\n[final] best epoch {ck['epoch']}; chrX (never used for training or model choice):")
    print(f"  {'':10s}" + "".join(f"{t:>8s}" for t in tracks) + f"{'mean':>8s}")
    print(f"  {'(chance)':10s}" + "".join(f"{c:8.3f}" for c in chance))
    print(f"  {'AUPRC':10s}" + "".join(f"{p:8.3f}" for p in prc) + f"{np.mean(prc):8.3f}")
    print(f"  {'AUROC':10s}" + "".join(f"{r:8.3f}" for r in roc) + f"{np.nanmean(roc):8.3f}")
    print("  Compare the AUPRC row with the kmer6 row of step0e (same windows, same labels).")
    print(f"[done] {a.out}/trunk_best.pt  (keys: {json.dumps(list(ck.keys()))})")


if __name__ == "__main__":
    main()