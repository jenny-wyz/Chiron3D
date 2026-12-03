#!/usr/bin/env python3
"""Pre-flight check for v5a: draws training samples with use_aug on and verifies that
  (1) the DNA input is never blanked (every position still has exactly one base, except real N's),
  (2) about half of the samples are reverse-complemented,
  (3) a reverse-complemented sample is exactly the reverse complement of the same window without RC,
      and its matrix and mask are flipped on both axes.
CPU only, ~2 minutes. Run from the repo root:
    python3 scripts/check_rc_aug.py
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.getcwd())
from src.models.dataset.genomic_dataset import GenomicDataset   # noqa: E402

COOL = "/cluster/work/boeva/Gambetta_collaboration/Micro-C/larval_brain_merge.mcool::resolutions/800"
kw = dict(regions_file_path="data/windows_dm6_C523200_f1024.bed", cool_file_path=COOL,
          fasta_dir="data/dmel_chromosomes", mode="train", val_chroms=["chr2L"], test_chroms=["chrX"],
          use_pretrained_backbone=True, resolution=800, n_bins=654, flank=1024,
          oe_target=True, balance=True, matrix_scale=2621.2)

ds_aug = GenomicDataset(use_aug=True, **kw)
ds_ref = GenomicDataset(use_aug=False, **kw)

# (1) + (2): draw samples, count blanked positions and RC'd samples
n, rc, worst = 40, 0, 0
for k in range(n):
    i = (k * 16) % len(ds_aug)
    torch.manual_seed(1000 + k)
    s = ds_aug[i]
    torch.manual_seed(1000 + k)                      # same shift draw for the reference sample
    r = ds_ref[i]
    blank = int((s["sequence"].sum(0) == 0).sum()) - int((r["sequence"].sum(0) == 0).sum())   # minus real N's
    worst = max(worst, blank)
    assert blank == 0, (f"sample {k}: {blank} DNA positions blanked -> the old reverse_complement call "
                        f"(genomic_dataset.py, inside build_output) is still active")
    rc_seq = torch.flip(r["sequence"], dims=[1])[[3, 2, 1, 0], :]
    if torch.equal(s["sequence"], rc_seq):
        rc += 1
        assert torch.allclose(s["matrix"], torch.flip(r["matrix"], dims=[0, 1])), "matrix not flipped with the DNA"
        assert torch.equal(s["mask"], torch.flip(r["mask"], dims=[0, 1])), "mask not flipped with the DNA"
    else:
        assert torch.equal(s["sequence"], r["sequence"]), "sample is neither original nor a clean reverse complement"
        assert torch.allclose(s["matrix"], r["matrix"]), "matrix changed without RC"

print(f"samples: {n}   reverse-complemented: {rc}   extra blank positions (worst sample): {worst}")
assert worst == 0, "DNA is still being blanked: the old reverse_complement call is still active"
assert 8 <= rc <= 32, f"{rc}/{n} reverse-complemented; expected about half"
print("OK: augmentation is correct, safe to train v5a")