#!/usr/bin/env python3
"""Self-consistency ground truth: OUR boundary caller run on the REAL larval map, saved in TableS3's format.

Takes the observed-map calls that tad_eval.py already wrote (calls_obs_<chrom>.tsv) for one run on the FULL
800 bp larval matrix (a Chiron3D dump, or an --obs-only run on it).  Those calls were made at the matched-count
operating point, i.e. exactly as many calls as TableS3 has boundaries in the covered region, so the two GT sets
are the same size.  Score = the observed IS_norm at the call (negative = strong), like TableS3's insulation score.

Usage (repo root):
  python3 scripts/make_self_gt.py --run results/tad/chiron_v4c_s80 --radius 8000 --chroms chrX chr2L \
      --out data/self_gt_r8000.tsv
Then score any model against it exactly like against TableS3:
  python3 scripts/tad_eval.py --gt data/self_gt_r8000.tsv --radius-bp 8000 ... --out results/tad_self/<tag>
Read the results like this:
  * the 800 bp obs row of a Chiron3D run scores F1 = 1 (by construction: same map, same caller, same count)
  * a 625 bp Chimaera obs row scores < 1 (its strip sees fewer pixels): that is its ceiling in this view
  * the honest "perfect model" ceiling is the half-vs-half run (tad_ceiling.py with --gt this file)
Only use this GT at the radius it was made with (a GT made at 8 kb scored at 4 kb no longer gives obs F1 = 1)."""
import argparse, json, os, sys
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="tad_eval.py --out directory of a run on the FULL 800 bp larval map")
ap.add_argument("--radius", type=int, default=8000)
ap.add_argument("--chroms", nargs="+", default=["chrX"])
ap.add_argument("--out", required=True)
a = ap.parse_args()
S = json.load(open(os.path.join(a.run, "tad_summary.json")))
rk = f"r{a.radius}"
if rk not in S["radii"]:
    sys.exit(f"{a.run} has no radius {a.radius} (has {list(S['radii'])})")
rows = []
for ch in a.chroms:
    c = S["radii"][rk]["per_chrom"].get(ch)
    if c is None:
        sys.exit(f"{a.run}: no {ch} at radius {a.radius}")
    if c["binbp"] != 800:
        print(f"WARNING: {a.run} is a {c['binbp']} bp run. The self-GT should come from the full 800 bp larval matrix "
              f"(a Chiron3D dump), so that every model is scored against the same list.")
    d = os.path.join(a.run, rk)
    calls = pd.read_csv(os.path.join(d, f"calls_obs_{ch}.tsv"), sep="\t")
    tr = np.load(os.path.join(d, f"tad_tracks_{ch}.npz"))
    e, isn = tr["edges_bp"], tr["ISn_obs"]
    idx = np.clip(np.searchsorted(e, calls.position.values), 0, len(e) - 1)
    score = isn[idx]
    assert np.all(np.isfinite(score)), f"{ch}: a call without an observed IS_norm value (should not happen)"
    n_gt = c["n_gt_covered"]
    print(f"{ch}: {len(calls)} self-GT boundaries (TableS3 had {n_gt} in the same covered region; "
          f"observed F1 vs TableS3 was {c['obs']['matched_count']['f1']:.2f})")
    rows.append(pd.DataFrame({"chr": ch, "position": calls.position.astype(int), "score": score}))
gt = pd.concat(rows).sort_values(["chr", "position"])
gt.to_csv(a.out, sep="\t", index=False)
print(f"wrote {a.out}: {len(gt)} boundaries; columns chr / position / score (same layout as TableS3)")