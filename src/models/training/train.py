import sys
import torch
import argparse
import pytorch_lightning as pl
import pytorch_lightning.callbacks as callbacks
from src.models.training.module import TrainModule
torch.serialization.add_safe_globals([argparse.Namespace])


def init_parser():
    parser = argparse.ArgumentParser(description='C.Origami Training Module.')

    # Data and Run Directories
    parser.add_argument('--seed', dest='run_seed', default=2077, type=int, help='Random seed for training')
    parser.add_argument('--save_path', dest='run_save_path', default='checkpoints', help='Path to the model checkpoint')
    parser.add_argument('--ckpt-path', dest='ckpt_path', default=None, help='Path to resume checkpoint')

    # Data directories
    parser.add_argument('--regions-file', dest='regions_file', help='Regions for training, validation and test data',
                        required=True)
    parser.add_argument('--fasta-dir', dest='fasta_dir', required=True, help='Directory with chromosome fasta files')
    parser.add_argument('--cool-file', dest='cool_file', required=True, help='Interaction matrix path')
    parser.add_argument('--genom-feat-path', dest='genom_feat_path', default=None,
                        help='Path to the genomic feature file (default: None)')

    # Model parameters
    parser.add_argument('--num-genom-feat', dest='num_genom_feat', type=int, default=0,
                        help='Number of genomic features to consider (default: 0)')

    # Training Parameters
    parser.add_argument('--patience', dest='trainer_patience', default=30, type=int,
                        help='Epoches before early stopping')
    parser.add_argument('--max-epochs', dest='trainer_max_epochs', default=60, type=int, help='Max epochs')
    parser.add_argument('--save-top-n', dest='trainer_save_top_n', default=5, type=int, help='Top n models to save')
    parser.add_argument('--num-gpu', dest='trainer_num_gpu', default=1, type=int, help='Number of GPUs to use')
    parser.add_argument('--local', action='store_true', help='Local test run (with CPU)')

    # Dataloader Parameters
    parser.add_argument('--batch-size', dest='dataloader_batch_size', default=8, type=int, help='Batch size')
    parser.add_argument('--accum', dest='accum', type=int, default=8, help='gradient accumulation steps')
    parser.add_argument('--ddp-disabled', dest='dataloader_ddp_disabled', action='store_false',
                        help='Using ddp, adjust batch size')
    parser.add_argument('--num-workers', dest='dataloader_num_workers', default=16, type=int, help='Dataloader workers')

    # If using backbone for embeddings
    parser.add_argument('--borzoi', action='store_true', help='Use borzoi backbone for embeddings')

    # Output-matrix geometry
    parser.add_argument('--resolution', dest='resolution', type=int, default=400,
                        help='Contact-map bin size in bp; must equal the --cool-file binsize')
    parser.add_argument('--n-bins', dest='n_bins', type=int, default=512,
                        help='Side length N of the predicted map; predicted span C = N * resolution')

    # Trunk (borzoi, convnextdcnn)
    parser.add_argument('--trunk', dest='trunk', default='corigami',
                        choices=['borzoi', 'dcnn', 'corigami', 'tower'], help='Sequence trunk')
    parser.add_argument('--flank', dest='flank', type=int, default=1024,
                        help='bp of context each side for local trunks (ignored by borzoi)')
    parser.add_argument('--asap-ckpt', dest='asap_ckpt', default=None)
    # v7 recipe
    parser.add_argument('--trunk-norm', dest='trunk_norm', default='bn', choices=['bn', 'gn'],
                        help='v7: gn replaces BatchNorm in the DCNN trunk by GroupNorm(1, C)')
    parser.add_argument('--sched', dest='sched', default='plateau', choices=['plateau', 'cosine'],
                        help='v7: cosine = warmup + cosine decay to 1%% of the LR at --max-epochs')
    parser.add_argument('--warmup-epochs', dest='warmup_epochs', type=int, default=2)
    parser.add_argument('--weight-decay', dest='weight_decay', type=float, default=1e-5,
                        help='v7: AdamW weight decay on weight matrices')
    parser.add_argument('--shift-bins', dest='shift_bins', type=int, default=9,
                        help='v7: random training shift of the window, in bins (each side)')
    # v9: pretrained trunk (scripts/pretrain_trunk.py)
    parser.add_argument('--trunk-ckpt', dest='trunk_ckpt', default=None,
                        help='v9: trunk_best.pt from pretrain_trunk.py, loaded into the DCNN trunk')
    parser.add_argument('--freeze-trunk-epochs', dest='freeze_trunk_epochs', type=int, default=0,
                        help='v9: trunk learning rate is 0 for the first N epochs (needs --sched cosine)')
    # v6b: tower trunk
    parser.add_argument('--tower-blocks', dest='tower_blocks', type=int, default=8,
                        help='v6b: number of dilated residual blocks at 32 bp')
    parser.add_argument('--tower-dil-mult', dest='tower_dil_mult', type=float, default=2.0,
                        help='v6b: dilation growth factor per block (2.0 -> 1,2,4,...)')
    parser.add_argument('--tower-pool', dest='tower_pool', default='attn', choices=['attn', 'max', 'meanmax'],
                        help='v6b: 32 bp -> 800 bp bin pooling')
    parser.add_argument('--tower-channels', dest='tower_channels', default='256,320,384,448,512',
                        help='v6b: stem + 4 tower stage widths')
    parser.add_argument('--pool', dest='pool', default='mean', choices=['mean', 'max', 'meanmax'],
                        help='v6a: how the 400 trunk positions of a bin are pooled (mean = v4 behaviour)')

    # v3a
    parser.add_argument('--use-aug', dest='use_aug', action='store_true',
                        help='v5a: random reverse-complement of sequence + map (train set only)')
    parser.add_argument('--oe-target', dest='oe_target', action='store_true',
                        help='predict log observed/expected with unmappable bins masked')
    # v4: ICE-balanced target
    parser.add_argument('--balance', dest='balance', action='store_true',
                        help='use ICE-balanced contacts (cool must have a weight column); bad bins masked')
    parser.add_argument('--matrix-scale', dest='matrix_scale', type=float, default=1.0,
                        help='with --balance: target = log(balanced * scale + 1); use 1/psi (e.g. 2621.2)')
    parser.add_argument('--expected-file', dest='expected_file', default=None,
                        help='per-diagonal mean profile for --oe-target (default picks raw/bal file)')
    parser.add_argument('--dist-weight-file', dest='dist_weight_file', default=None,
                        help='v4c: .npy with one loss weight per diagonal (see scripts/make_dist_weights.py)')
    parser.add_argument('--bad-bins-file', dest='bad_bins_file', default=None,
                        help='npz of bad bins to mask (default picks raw/bal file)')
    # v3b
    parser.add_argument('--loop-file', dest='loop_file', default=None,
                        help='TSV of curated loop anchors; enables the 2nd decoder channel')
    parser.add_argument('--loop-weight', dest='loop_weight', type=float, default=50.0,
                        help='weight on the focal loop loss')
    parser.add_argument('--loop-alpha', dest='loop_alpha', type=float, default=0.999)
    # v8: second tissue as an auxiliary target (channel 1)
    parser.add_argument('--aux-cool', dest='aux_cool', default=None,
                        help='v8: balanced cooler of a second tissue at the same resolution')
    parser.add_argument('--aux-matrix-scale', dest='aux_matrix_scale', type=float, default=1.0)
    parser.add_argument('--aux-expected-file', dest='aux_expected_file', default=None)
    parser.add_argument('--aux-bad-bins-file', dest='aux_bad_bins_file', default=None)
    parser.add_argument('--aux-weight', dest='aux_weight', type=float, default=1.0,
                        help='v8: weight of the second-tissue loss')
    # v7a: TAD head
    parser.add_argument('--tad-radii', dest='tad_radii', type=int, nargs='+', default=None,
                        help='v7a: enable the TAD head; insulation radii in bp, e.g. 8000 4000')
    parser.add_argument('--tad-weight', dest='tad_weight', type=float, default=5.0,
                        help='v7a: weight of the insulation-track MSE in the total loss')
    parser.add_argument('--tad-smooth-bp', dest='tad_smooth_bp', type=int, default=100000,
                        help='v7a: half-window of the running mean removed from the target track')

    args = parser.parse_args(args=None if sys.argv[1:] else ['--help'])
    if getattr(args, 'borzoi', False):
        args.trunk = 'borzoi'          # legacy flag still works
    return args


def init_training(args):
    # Early_stopping
    early_stop_callback = callbacks.EarlyStopping(monitor='val_loss',
                                                  min_delta=0.00,
                                                  patience=args.trainer_patience,
                                                  verbose=False,
                                                  mode="min")
    # Checkpoints
    checkpoint_callback = callbacks.ModelCheckpoint(dirpath=f'{args.run_save_path}/models',
                                                    save_top_k=20,
                                                    monitor='val_loss')

    # LR monitor
    lr_monitor = callbacks.LearningRateMonitor(logging_interval='epoch')

    # Logger
    csv_logger = pl.loggers.CSVLogger(save_dir=f'{args.run_save_path}/csv')

    # Assign seed
    pl.seed_everything(args.run_seed, workers=True)
    pl_module = TrainModule(args)
    if getattr(args, 'freeze_trunk_epochs', 0) > 0:
        assert getattr(args, 'trunk_ckpt', None), '--freeze-trunk-epochs only makes sense with --trunk-ckpt'
        assert getattr(args, 'sched', 'plateau') == 'cosine', '--freeze-trunk-epochs needs --sched cosine'
    if getattr(args, 'trunk_ckpt', None):                # v9
        from src.models.training.utils import load_pretrained_trunk
        load_pretrained_trunk(pl_module.model, args.trunk_ckpt, getattr(args, 'trunk_norm', 'bn'))

    pl_trainer = get_trainer(args, csv_logger, early_stop_callback, checkpoint_callback, lr_monitor)

    trainloader = pl_module.get_dataloader(args, 'train')
    valloader = pl_module.get_dataloader(args, 'val')

    if args.ckpt_path:
        print(f"Resuming from checkpoint: {args.ckpt_path}")
        pl_trainer.fit(pl_module, trainloader, valloader, ckpt_path=args.ckpt_path)
    else:
        pl_trainer.fit(pl_module, trainloader, valloader)

    best_ckpt_path = checkpoint_callback.best_model_path
    if not pl_trainer.is_global_zero:
        return                                   # only the main process reports
    if best_ckpt_path:
        print(f"Training finished. Best checkpoint (lowest val_loss) is:\n {best_ckpt_path}")
    else:
        print("[DEBUG]: No best checkpoint found.")


def get_trainer(args, all_loggers, early_stop_callback, checkpoint_callback, lr_monitor):
    # Local test run
    if args.local:
        return pl.Trainer(accelerator="cpu",
                          devices=1,
                          gradient_clip_val=1.0,
                          logger=all_loggers,
                          precision="bf16",
                          callbacks=[early_stop_callback,
                                     checkpoint_callback,
                                     lr_monitor],
                          max_epochs=args.trainer_max_epochs)
    else:
        return pl.Trainer(strategy="ddp",
                          accelerator="gpu", devices=args.trainer_num_gpu,
                          accumulate_grad_batches=args.accum,
                          gradient_clip_val=1.0,
                          logger=all_loggers,
                          precision="bf16",
                          callbacks=[early_stop_callback,
                                     checkpoint_callback,
                                     lr_monitor],
                          max_epochs=args.trainer_max_epochs)


def main():
    args = init_parser()
    init_training(args)


if __name__ == '__main__':
    main()
