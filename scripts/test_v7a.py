#!/usr/bin/env python3
"""v7a self-test: no data, no GPU, about a minute. Run from the repo root after the patch:
    python3 scripts/test_v7a.py
Builds a tiny model (64 bins) with the TAD head, runs one training step on random input and checks that
the head trains, that its loss is added with the right weight, and that a model without the head is unchanged."""
import argparse, os, sys
import torch
sys.path.insert(0, os.getcwd())
from src.models.training.module import TrainModule                      # noqa: E402
from src.models.model.tad_head import insulation_target                 # noqa: E402


def args(**kw):
    a = argparse.Namespace(trunk="dcnn", borzoi=False, local=True, resolution=800, n_bins=64, flank=1024,
                           asap_ckpt=None, pool="mean", num_genom_feat=0, accum=2, oe_target=False,
                           balance=False, loop_file=None, dist_weight_file=None)
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def quiet(mod):
    mod.log = lambda *a, **k: None
    mod.log_dict = lambda *a, **k: None
    return mod


torch.manual_seed(0)
N, L = 64, 64 * 800 + 2048
seq = torch.zeros(2, 4, L).scatter_(1, torch.randint(0, 4, (2, 1, L)), 1.0)
mat = torch.randn(2, N, N); mat = (mat + mat.transpose(1, 2)) / 2
good = torch.ones(2, N); good[0, 20:23] = 0                              # 3 masked bins in window 0
batch = {"sequence": seq, "matrix": mat, "mask": good[:, :, None] * good[:, None, :]}
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


print("1. target track")
t, v = insulation_target(mat, batch["mask"], (10, 5), smooth_bins=125)
check("shape (B, R, N)", tuple(t.shape) == (2, 2, N))
check("edges where the square does not fit are invalid", not v[:, 0, :10].any() and not v[:, 0, 55:].any())
t1, v1 = insulation_target(mat[1:], batch["mask"][1:], (10,), smooth_bins=125)
check("value = square mean minus running mean (window without masks)",
      abs(float(t1[0, 0, 30]) - float(mat[1, 20:30, 30:40].mean() - torch.stack(
          [mat[1, x - 10:x, x:x + 10].mean() for x in range(10, 55)]).mean())) < 1e-4)
check("positions next to masked bins are invalid", not v[0, 1, 21] and v[1, 1, 21])

print("2. model with head")
mod = quiet(TrainModule(args(tad_radii=[8000, 4000], tad_weight=5.0)))
out = mod(seq)
total, lmap, _ = mod._compute_loss(out, mat, batch)
check("head output (B, 2, N)", tuple(mod.model.last_tad.shape) == (2, 2, N))
check("total = map + 5 * tad", abs(float(total) - float(lmap) - 5 * float(mod._tad_loss)) < 1e-4)
total.backward()
g = lambda p: p.grad is not None and float(p.grad.abs().sum()) > 0       # noqa: E731
check("gradient reaches head, trunk and decoder",
      g(mod.model.tad_head.net[0].weight) and g(next(mod.model.trunk.parameters())) and g(next(mod.model.decoder.parameters())))
check("training_step and validation step run", float(mod.training_step(batch, 0).detach()) > 0 and float(mod._shared_eval_step(batch, 0)) > 0)

print("3. model without head (old behaviour)")
old = quiet(TrainModule(args()))
o = old(seq); t0, l0, _ = old._compute_loss(o, mat, batch)
check("no head, total == map loss, no head weights in the checkpoint",
      old.model.tad_head is None and bool(t0 == l0) and not any("tad_head" in k for k in old.state_dict()))
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
