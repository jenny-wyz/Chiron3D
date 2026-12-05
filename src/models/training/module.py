import torch
import pytorch_lightning as pl
from torch.optim.lr_scheduler import LinearLR, SequentialLR
from src.models.dataset.genomic_dataset import GenomicDataset
from src.models.training.utils import get_learnable_params, get_model, tad_radii_bins
from src.models.model.tad_head import insulation_target, masked_pearson
from einops import rearrange
import os
import numpy as np
from src.models.evaluation.metrics import mse, insulation_corr, insulation_corr_interior
import math

LOOP_POS_MASS = 20.67

def sigmoid_focal_loss(logits, targets, alpha=0.999, gamma=2.0, normalizer=None):
    p = torch.sigmoid(logits)
    ce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)
    if alpha >= 0:
        a_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = a_t * loss
    if normalizer is None:
        normalizer = LOOP_POS_MASS * logits.shape[0]      # constant, never batch-dependent
    return loss.sum() / normalizer
    

class TrainModule(pl.LightningModule):

    def __init__(self, args):
        super().__init__()
        self.model = get_model(args)
        self.args = args
        self.save_hyperparameters()
        # v4c: optional per-distance loss weights (one value per diagonal), broadcast to an (N, N) buffer
        self.register_buffer("dist_w", None, persistent=False)
        dw = getattr(args, "dist_weight_file", None)
        if dw:
            if os.path.exists(dw):
                w = np.load(dw).astype(np.float32)
                idx = np.abs(np.arange(len(w))[:, None] - np.arange(len(w))[None, :])
                self.register_buffer("dist_w", torch.tensor(w[idx]), persistent=False)
                print(f"[TrainModule] distance loss weights from {dw}: "
                      f"w(d=2)={w[2]:.3f} w(d=last)={w[-1]:.3f} ({len(w)} diagonals)")
            else:
                print(f"[TrainModule] WARNING: {dw} not found; training WITHOUT distance weights")
        self._last_preview_epoch = -1
        # v7a: TAD head settings (None = head off, everything below is skipped)
        self.tad_bins = tad_radii_bins(args)
        self.tad_smooth = max(1, int(getattr(args, 'tad_smooth_bp', 100000)) // int(args.resolution))
        self._tad_loss = self._tad_r = None
        if self.tad_bins:
            print(f'[TrainModule] TAD head on: radii {self.tad_bins} bins, '
                  f'weight {getattr(args, "tad_weight", 5.0)}, smooth +-{self.tad_smooth} bins')
        # validation insulation metric: expected profile to add back for --oe-target runs
        self.register_buffer('val_expected_2d', None, persistent=False)
        if getattr(args, 'oe_target', False):
            ef = getattr(args, 'expected_file', None) or (
                'data/expected_log_800_bal.npy' if getattr(args, 'balance', False) else 'data/expected_log_800.npy')
            prof = np.load(ef)
            idx = np.abs(np.arange(args.n_bins)[:, None] - np.arange(args.n_bins)[None, :])
            self.register_buffer('val_expected_2d', torch.tensor(prof[idx], dtype=torch.float32), persistent=False)
            print(f'[TrainModule] val insulation metric adds expected back from {ef}')
        # v8: second tissue as auxiliary target (decoder channel 1)
        self.aux_on = bool(getattr(args, 'aux_cool', None))
        self.aux_w = float(getattr(args, 'aux_weight', 1.0))
        self._aux_loss = None
        if self.aux_on:
            print(f'[TrainModule] v8 aux target on: {args.aux_cool}, weight {self.aux_w}; '
                  f'val_loss = main (larval) part only')

    def forward(self, x):
        return self.model(x)

    def proc_batch(self, batch):
        inputs = batch["sequence"]

        if "features" in batch:
            inputs = torch.cat((inputs, batch["features"]), dim=1)  # TODO: Check this works with COrigami model too.

        return inputs, batch["matrix"]

    def on_validation_epoch_start(self):
        self._val_pearsons = []
        self._val_spearmans = []

    def _accumulate_corr(self, outputs, mats, store: str):
        with torch.no_grad():
            if self.val_expected_2d is not None:              # O/E run: back to log-count space
                e = self.val_expected_2d.to(outputs.device, outputs.dtype)
                outputs = outputs + e
                mats = mats + e
            outputs = torch.clamp(outputs, min=0)
            for out, true in zip(outputs, mats):
                out_c = out.detach().to(torch.float32).cpu()
                true_c = true.detach().to(torch.float32).cpu()

                r_pearson, r_spearman = insulation_corr_interior(out_c, true_c, res=self.args.resolution,
                                                                 radius=25000)

                if store == "val":
                    if not np.isnan(r_pearson):
                        self._val_pearsons.append(float(r_pearson))
                    if not np.isnan(r_spearman):
                        self._val_spearmans.append(float(r_spearman))

    def _add_tad(self, total, mat, batch):
        """v7a: add weight * MSE(head track, insulation track of the target map). No-op when head is off."""
        if not self.tad_bins:
            return total
        pred = self.model.last_tad.float()                       # (B, R, N), set by the forward just done
        target, valid = insulation_target(mat, batch['mask'].to(mat.device), self.tad_bins, self.tad_smooth)
        loss_tad = (((pred - target) ** 2) * valid).sum() / valid.sum().clamp(min=1)
        self._tad_loss = loss_tad.detach()
        self._tad_r = masked_pearson(pred.detach(), target, valid)
        return total + float(getattr(self.args, 'tad_weight', 5.0)) * loss_tad

    def _compute_loss(self, outputs, mat, batch):
        """Returns (total, loss_map, loss_loop). Reduces to v2/v3a when no loop head."""
        mask = batch["mask"].to(outputs.device)
        if self.dist_w is not None:
            mask = mask * self.dist_w                # weighted, masked MSE: sum(w*err^2) / sum(w)
        if getattr(self.args, "loop_file", None):
            pred_map, pred_loop = outputs[:, 0], outputs[:, 1]
        elif self.aux_on:                                   # v8: channel 0 larval, channel 1 aux
            pred_map, pred_loop = outputs[:, 0], None
        else:
            pred_map, pred_loop = outputs, None

        loss_map = (((pred_map - mat) ** 2) * mask).sum() / mask.sum().clamp(min=1)
        if pred_loop is None:
            zero = torch.zeros((), device=outputs.device)
            total = loss_map
            if self.aux_on:                                 # v8: same weighted, masked MSE on the aux tissue
                m2 = batch['mask2'].to(outputs.device)
                if self.dist_w is not None:
                    m2 = m2 * self.dist_w
                t2 = batch['matrix2'].to(outputs.device)
                loss_aux = (((outputs[:, 1] - t2) ** 2) * m2).sum() / m2.sum().clamp(min=1)
                self._aux_loss = loss_aux.detach()
                total = total + self.aux_w * loss_aux
            return self._add_tad(total, mat, batch), loss_map, zero

        loss_loop = sigmoid_focal_loss(pred_loop, batch["loop_hm"].to(outputs.device),
                                       alpha=float(getattr(self.args, "loop_alpha", 0.999)),
                                       gamma=2.0)
        w = float(getattr(self.args, "loop_weight", 50.0))

        with torch.no_grad():
            hm = batch["loop_hm"].to(outputs.device)
            pos = hm > 0.5
            p = torch.sigmoid(pred_loop)
            B = pred_loop.shape[0]
            self.log("bs", float(B), prog_bar=True)
            self.log("npos_per_win", pos.sum().float() / B, prog_bar=True)
            self.log("loop_p_neg", p[~pos].mean(), prog_bar=True)
            if pos.any():
                self.log("loop_p_pos", p[pos].mean(), prog_bar=True)
            
        return self._add_tad(loss_map + w * loss_loop, mat, batch), loss_map, loss_loop

    def _map_channel(self, outputs):
        return outputs[:, 0] if (getattr(self.args, "loop_file", None) or self.aux_on) else outputs

    def training_step(self, batch, batch_idx):
        inputs, mat = self.proc_batch(batch)
        inputs.requires_grad_()
        outputs = self(inputs)

        loss, loss_map, loss_loop = self._compute_loss(outputs, mat, batch)

        metrics = {'train_step_loss': loss,
                   'train_step_map': loss_map,
                   'train_step_loop': loss_loop}
        if self.tad_bins:
            metrics['train_step_tad'] = self._tad_loss
        if self.aux_on:
            metrics['train_step_aux'] = self._aux_loss
        self.log_dict(metrics, batch_size=inputs.shape[0], prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        ret_metrics = self._shared_eval_step(batch, batch_idx)

        if getattr(self.trainer, "sanity_checking", False):
            return ret_metrics
        inputs, mat = self.proc_batch(batch)
        with torch.no_grad():
            outputs = self(inputs)
        self._accumulate_corr(self._map_channel(outputs), mat, store="val")
        return ret_metrics

    def test_step(self, batch, batch_idx):
        ret_metrics = self._shared_eval_step(batch, batch_idx)
        return ret_metrics

    def _shared_eval_step(self, batch, batch_idx):
        inputs, mat = self.proc_batch(batch)
        outputs = self(inputs)
        loss, loss_map, _ = self._compute_loss(outputs, mat, batch)
        if self.aux_on:                                     # v8: select / stop on the larval part only
            self.log('val_aux_loss', self._aux_loss, on_step=False, on_epoch=True, sync_dist=True,
                     batch_size=inputs.shape[0])
            loss = loss - self.aux_w * self._aux_loss
        if self.tad_bins:                                        # v7a: per-epoch validation curves
            m = {'val_map_loss': loss_map, 'val_tad_loss': self._tad_loss}
            if torch.isfinite(self._tad_r):
                m['val_tad_r'] = self._tad_r
            self.log_dict(m, on_step=False, on_epoch=True, sync_dist=True, batch_size=inputs.shape[0])
        return loss

    def training_epoch_end(self, step_outputs):
        step_outputs = [out['loss'] for out in step_outputs]
        ret_metrics = self._shared_epoch_end(step_outputs)

        metrics = {
            'train_loss': ret_metrics['loss'] * self.args.accum,
        }

        self.log_dict(metrics, prog_bar=True, sync_dist=True)   # same value on every GPU

    def validation_epoch_end(self, step_outputs):
        ret_metrics = self._shared_epoch_end(step_outputs)

        val_p = float(np.mean(self._val_pearsons)) if len(self._val_pearsons) else float("nan")
        val_s = float(np.mean(self._val_spearmans)) if len(self._val_spearmans) else float("nan")

        metrics = {
            'val_loss': ret_metrics['loss'],
            'pearson_corr_val': torch.tensor(val_p, device=self.device),
            'spearman_corr_val': torch.tensor(val_s, device=self.device),
        }
        self.log_dict(metrics, prog_bar=True, sync_dist=True)   # same value on every GPU

    def _shared_epoch_end(self, step_outputs):
        loss = torch.tensor(step_outputs).mean()
        return {'loss': loss}

    def configure_optimizers(self):
        params = get_learnable_params(self.model, weight_decay=float(getattr(self.args, 'weight_decay', 1e-5)))
        optimizer = torch.optim.AdamW(params)

        if getattr(self.args, 'sched', 'plateau') == 'cosine':          # v7 recipe
            n_ep = int(self.args.trainer_max_epochs)
            n_wu = int(getattr(self.args, 'warmup_epochs', 2))
            def lr_factor(ep):
                if ep < n_wu:
                    return (ep + 1) / (n_wu + 1)
                t = min(1.0, (ep - n_wu) / max(1, n_ep - 1 - n_wu))
                return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))
            print(f'[configure_optimizers] cosine schedule: warmup {n_wu} epochs, 1% of LR at epoch {n_ep - 1}')
            n_fr = int(getattr(self.args, 'freeze_trunk_epochs', 0) or 0)   # v9
            if n_fr > 0:
                assert len(params) == 4, f'expected head(2) + trunk(2) parameter groups, got {len(params)}'
                def trunk_factor(ep):                    # 0 while frozen, then 1/3, 2/3, 1 of the normal factor
                    if ep < n_fr:
                        return 0.0
                    return lr_factor(ep) * min(1.0, (ep - n_fr + 1) / 3)
                print(f'[configure_optimizers] v9: trunk lr = 0 for the first {n_fr} epochs, then ramps up')
                sched = torch.optim.lr_scheduler.LambdaLR(
                    optimizer, [lr_factor, lr_factor, trunk_factor, trunk_factor])
            else:
                sched = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
            return {'optimizer': optimizer,
                    'lr_scheduler': {'scheduler': sched, 'interval': 'epoch', 'frequency': 1}}

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.1,
            patience=5,
            min_lr=1e-7,
        )

        scheduler_config = {
            'scheduler': scheduler,
            'interval': 'epoch',
            'frequency': 1,
            'monitor': 'val_loss',
            'strict': True,
        }
        return {'optimizer': optimizer, 'lr_scheduler': scheduler_config}

    def get_dataset(self, args, mode):
        if args.num_genom_feat == 0:
            args.genom_feat_path = None  # Dont set it if num genomic features is 0

        use_pretrained_backbone = args.trunk in ('borzoi', 'dcnn', 'tower')   # all want 4-channel one-hot
        flank = None if args.trunk == 'borzoi' else args.flank

        dataset = GenomicDataset(
            regions_file_path=args.regions_file,
            cool_file_path=args.cool_file,
            fasta_dir=args.fasta_dir,
            genomic_feature_path=args.genom_feat_path,
            mode=mode,
            # val_chroms=["chr5", "chr12", "chr13", "chr21"],
            # test_chroms=["chr2", "chr6", "chr19"],
            val_chroms=["chr2L"],
            test_chroms=["chrX"],
            use_pretrained_backbone=use_pretrained_backbone,
            resolution=args.resolution,
            n_bins=args.n_bins,
            flank=flank,
            oe_target=getattr(args, 'oe_target', False),
            loop_file=getattr(args, 'loop_file', None),
            use_aug=bool(getattr(args, 'use_aug', False)) and mode == 'train',
            balance=getattr(args, 'balance', False),
            matrix_scale=getattr(args, 'matrix_scale', 1.0),
            expected_file=getattr(args, 'expected_file', None),
            bad_bins_file=getattr(args, 'bad_bins_file', None),
            shift_bins=int(getattr(args, 'shift_bins', 9)),
            aux_cool_path=getattr(args, 'aux_cool', None),
            aux_matrix_scale=getattr(args, 'aux_matrix_scale', 1.0),
            aux_expected_file=getattr(args, 'aux_expected_file', None),
            aux_bad_bins_file=getattr(args, 'aux_bad_bins_file', None),
        )

        return dataset

    def get_dataloader(self, args, mode):
        dataset = self.get_dataset(args, mode)

        shuffle = False  # validation and test settings
        if mode == 'train':
            shuffle = True

        batch_size = args.dataloader_batch_size
        num_workers = args.dataloader_num_workers
        if not args.dataloader_ddp_disabled:
            gpus = args.trainer_num_gpu
            batch_size = int(args.dataloader_batch_size / gpus)
            num_workers = int(args.dataloader_num_workers / gpus)

        dataloader = torch.utils.data.DataLoader(
            dataset,
            shuffle=shuffle,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True,
            prefetch_factor=None,
            persistent_workers=False
        )
        return dataloader
