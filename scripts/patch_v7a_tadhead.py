#!/usr/bin/env python3
"""v7a: add a TAD (insulation-track) head to Chiron3D_DCNN.

Run ONCE from the repo root, after copying src/models/model/tad_head.py into place:
    python3 scripts/patch_v7a_tadhead.py

Edits 5 files in place (a .bak_v7a copy of each is kept). Every edit checks that the text it
replaces occurs exactly once, so the script stops loudly instead of patching the wrong place.
Running it a second time changes nothing.

Without --tad-radii the code behaves exactly as before (old checkpoints load and evaluate unchanged).
"""
import os, shutil, sys

MARK = "v7a"


def patch(path, edits):
    src = open(path).read()
    if "tad_head" in src or "tad_radii" in src:
        print(f"[skip] {path} already patched"); return
    out = src
    for old, new in edits:
        n = out.count(old)
        if n != 1:
            sys.exit(f"[FAIL] {path}: expected exactly 1 occurrence, found {n}, of:\n{old}")
        out = out.replace(old, new)
    shutil.copy(path, path + ".bak_v7a")
    open(path, "w").write(out)
    print(f"[ok]   {path}: {len(edits)} edits")


if not os.path.exists("src/models/model/tad_head.py"):
    sys.exit("copy tad_head.py to src/models/model/ first")

# ---------------------------------------------------------------- 1. model
patch("src/models/model/chiron_model.py", [
    ("from src.models.model.dcnn_trunk import DCNNTrunk\n",
     "from src.models.model.dcnn_trunk import DCNNTrunk\n"
     "from src.models.model.tad_head import TADHead\n"),
    ("flank=1024, asap_ckpt=None, dropout=0.1, loop_head=False, pool_mode='mean'):",
     "flank=1024, asap_ckpt=None, dropout=0.1, loop_head=False, pool_mode='mean',\n"
     "                 tad_radii_bins=None):"),
    ("        self.attn = blocks.AttnModuleSmall(hidden=mid_hidden, record_attn=False)\n"
     "        self.loop_head = bool(loop_head)\n",
     "        self.attn = blocks.AttnModuleSmall(hidden=mid_hidden, record_attn=False)\n"
     "        # v7a: optional 1D head predicting the insulation track (one channel per radius)\n"
     "        self.tad_head = TADHead(mid_hidden, n_out=len(tad_radii_bins)) if tad_radii_bins else None\n"
     "        self.last_tad = None            # (B, R, N) from the latest forward; read by the training module\n"
     "        self.loop_head = bool(loop_head)\n"),
    ("        x = self.attn(x)\n"
     "        x = move_feature_forward(x)\n"
     "        x = diagonalize_small(x)\n"
     "        x = self.decoder(x)                       # (B, C, N, N)\n",
     "        x = self.attn(x)\n"
     "        x = move_feature_forward(x)               # (B, 128, N) bin embeddings\n"
     "        self.last_tad = self.tad_head(x) if self.tad_head is not None else None   # v7a\n"
     "        x = diagonalize_small(x)\n"
     "        x = self.decoder(x)                       # (B, C, N, N)\n"),
])

# ---------------------------------------------------------------- 2. model factory
patch("src/models/training/utils.py", [
    ("def get_model(args):\n",
     "def tad_radii_bins(args):\n"
     "    \"\"\"--tad-radii (bp) -> tuple of radii in bins, or None when the TAD head is off.\"\"\"\n"
     "    radii = getattr(args, 'tad_radii', None)\n"
     "    if not radii:\n"
     "        return None\n"
     "    assert all(r % args.resolution == 0 and r > 0 for r in radii), \\\n"
     "        f'--tad-radii {radii} must be positive multiples of --resolution {args.resolution}'\n"
     "    assert getattr(args, 'trunk', None) == 'dcnn', 'the TAD head is implemented for --trunk dcnn only'\n"
     "    return tuple(int(r // args.resolution) for r in radii)\n"
     "\n\n"
     "def get_model(args):\n"),
    ("                              pool_mode=getattr(args, 'pool', 'mean'))\n",
     "                              pool_mode=getattr(args, 'pool', 'mean'),\n"
     "                              tad_radii_bins=tad_radii_bins(args))\n"),
])

# ---------------------------------------------------------------- 3. train CLI
patch("src/models/training/train.py", [
    ("    parser.add_argument('--loop-alpha', dest='loop_alpha', type=float, default=0.999)\n",
     "    parser.add_argument('--loop-alpha', dest='loop_alpha', type=float, default=0.999)\n"
     "    # v7a: TAD head\n"
     "    parser.add_argument('--tad-radii', dest='tad_radii', type=int, nargs='+', default=None,\n"
     "                        help='v7a: enable the TAD head; insulation radii in bp, e.g. 8000 4000')\n"
     "    parser.add_argument('--tad-weight', dest='tad_weight', type=float, default=5.0,\n"
     "                        help='v7a: weight of the insulation-track MSE in the total loss')\n"
     "    parser.add_argument('--tad-smooth-bp', dest='tad_smooth_bp', type=int, default=100000,\n"
     "                        help='v7a: half-window of the running mean removed from the target track')\n"),
])

# ---------------------------------------------------------------- 4. training module
patch("src/models/training/module.py", [
    ("from src.models.training.utils import get_learnable_params, get_model\n",
     "from src.models.training.utils import get_learnable_params, get_model, tad_radii_bins\n"
     "from src.models.model.tad_head import insulation_target, masked_pearson\n"),
    ("        self._last_preview_epoch = -1\n",
     "        self._last_preview_epoch = -1\n"
     "        # v7a: TAD head settings (None = head off, everything below is skipped)\n"
     "        self.tad_bins = tad_radii_bins(args)\n"
     "        self.tad_smooth = max(1, int(getattr(args, 'tad_smooth_bp', 100000)) // int(args.resolution))\n"
     "        self._tad_loss = self._tad_r = None\n"
     "        if self.tad_bins:\n"
     "            print(f'[TrainModule] TAD head on: radii {self.tad_bins} bins, '\n"
     "                  f'weight {getattr(args, \"tad_weight\", 5.0)}, smooth +-{self.tad_smooth} bins')\n"),
    ("    def _compute_loss(self, outputs, mat, batch):\n",
     "    def _add_tad(self, total, mat, batch):\n"
     "        \"\"\"v7a: add weight * MSE(head track, insulation track of the target map). No-op when head is off.\"\"\"\n"
     "        if not self.tad_bins:\n"
     "            return total\n"
     "        pred = self.model.last_tad.float()                       # (B, R, N), set by the forward just done\n"
     "        target, valid = insulation_target(mat, batch['mask'].to(mat.device), self.tad_bins, self.tad_smooth)\n"
     "        loss_tad = (((pred - target) ** 2) * valid).sum() / valid.sum().clamp(min=1)\n"
     "        self._tad_loss = loss_tad.detach()\n"
     "        self._tad_r = masked_pearson(pred.detach(), target, valid)\n"
     "        return total + float(getattr(self.args, 'tad_weight', 5.0)) * loss_tad\n"
     "\n"
     "    def _compute_loss(self, outputs, mat, batch):\n"),
    ("            return loss_map, loss_map, zero\n",
     "            return self._add_tad(loss_map, mat, batch), loss_map, zero\n"),
    ("        return loss_map + w * loss_loop, loss_map, loss_loop\n",
     "        return self._add_tad(loss_map + w * loss_loop, mat, batch), loss_map, loss_loop\n"),
    ("                   'train_step_loop': loss_loop}\n",
     "                   'train_step_loop': loss_loop}\n"
     "        if self.tad_bins:\n"
     "            metrics['train_step_tad'] = self._tad_loss\n"),
    ("        loss, _, _ = self._compute_loss(outputs, mat, batch)\n"
     "        return loss\n",
     "        loss, loss_map, _ = self._compute_loss(outputs, mat, batch)\n"
     "        if self.tad_bins:                                        # v7a: per-epoch validation curves\n"
     "            m = {'val_map_loss': loss_map, 'val_tad_loss': self._tad_loss}\n"
     "            if torch.isfinite(self._tad_r):\n"
     "                m['val_tad_r'] = self._tad_r\n"
     "            self.log_dict(m, on_step=False, on_epoch=True, sync_dist=True, batch_size=inputs.shape[0])\n"
     "        return loss\n"),
])

# ---------------------------------------------------------------- 5. evaluation: dump the head track
patch("src/models/evaluation/evaluation.py", [
    ("        dump_pred, dump_obs, dump_chr, dump_start, dump_end, dump_mask = [], [], [], [], [], []\n",
     "        dump_pred, dump_obs, dump_chr, dump_start, dump_end, dump_mask = [], [], [], [], [], []\n"
     "        dump_tad = []                                            # v7a: head track per window\n"),
    ("                output = torch.clamp(output, min=0)\n",
     "                output = torch.clamp(output, min=0)\n"
     "                tad_out = getattr(getattr(model, 'model', None), 'last_tad', None)   # v7a: (B, R, N) or None\n"),
    ("                    dump_end.append(int(batch[\"region_end\"][k]))\n",
     "                    dump_end.append(int(batch[\"region_end\"][k]))\n"
     "                    if tad_out is not None:\n"
     "                        dump_tad.append(tad_out[k].float().cpu().numpy())\n"),
    ("                n_bins=np.int64(P.shape[-1]),\n"
     "            )\n",
     "                n_bins=np.int64(P.shape[-1]),\n"
     "                **({'tad_pred': np.stack(dump_tad).astype(np.float32),\n"
     "                    'tad_radii_bp': np.asarray(getattr(ck, 'tad_radii', []), np.int64)} if dump_tad else {}),\n"
     "            )\n"),
])
print("done. New training flags: --tad-radii 8000 4000 [--tad-weight 5] ; dumps gain tad_pred / tad_radii_bp")
