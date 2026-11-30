#!/usr/bin/env python3
"""Check the TAD head inside a v7a dump, only where it was trained.
Usage (repo root): python3 scripts/head_check.py DUMP_DIR [DUMP_DIR ...]
For each radius: fraction of valid positions, std of head vs target there, Pearson(head, target) there,
and the std of the head at positions it was never trained on (window edges, next to masked bins)."""
import glob, os, sys
import numpy as np
import torch
sys.path.insert(0, os.getcwd())
from src.models.model.tad_head import insulation_target  # noqa: E402

for d in sys.argv[1:]:
    z = np.load(glob.glob(os.path.join(d, "matrices_*.npz"))[0])
    binbp, radii = int(z["resolution"]), [int(r) for r in z["tad_radii_bp"]]
    H = z["tad_pred"]; n = len(H)
    T, V = [], []
    for s in range(0, n, 16):                                  # target from the real map, same code as training
        t, v = insulation_target(torch.tensor(z["obs"][s:s + 16].astype(np.float32)),
                                 torch.tensor(z["mask"][s:s + 16].astype(np.float32)),
                                 [r // binbp for r in radii])
        T.append(t.numpy()); V.append(v.numpy())
    T, V = np.concatenate(T), np.concatenate(V)
    print(f"\n{d}: {n} windows")
    for i, r in enumerate(radii):
        h, t, v = H[:, i], T[:, i], V[:, i]
        r_ = np.corrcoef(h[v], t[v])[0, 1]
        print(f"  radius {r:5d} bp: valid {v.mean():.0%} | head std {h[v].std():.3f} vs target std {t[v].std():.3f} "
              f"| Pearson(head, target) {r_:+.3f} | head std at untrained positions {h[~v].std():.2f}")