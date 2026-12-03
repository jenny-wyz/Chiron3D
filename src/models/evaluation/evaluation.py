from src.models.dataset.genomic_dataset import GenomicDataset
from src.models.training.module import TrainModule
from src.models.model.corigami_model import ConvTransModelSmall
from src.models.evaluation.metrics import mse, insulation_corr, distance_stratified_correlation, insulation_corr_interior
import torch, numpy as np, argparse, os
from torch.utils.data import DataLoader
from tqdm import tqdm
torch.serialization.add_safe_globals([argparse.Namespace])
import re
from collections import OrderedDict

def _normalize_state_dict_keys(sd, root_prefix_candidates=("model.", "module.", "")):
    """
    Try to strip common wrapper prefixes so keys match the bare model.
    E.g., Lightning checkpoints often store weights under 'model.'.
    """
    # Heuristic: if most keys share a prefix, strip it.
    keys = list(sd.keys())
    for prefix in root_prefix_candidates:
        if prefix and all(k.startswith(prefix) for k in keys):
            return OrderedDict((k[len(prefix):], v) for k, v in sd.items())
    # No single shared prefix; try to drop a leading known segment per key (tolerant)
    cleaned = OrderedDict()
    for k, v in sd.items():
        k_clean = re.sub(r'^(model\.|module\.)', '', k)
        cleaned[k_clean] = v
    return cleaned

def _load_weights_into(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    sd = ckpt.get("state_dict", ckpt)  # Lightning saves under 'state_dict'; raw torch.save may not
    sd = _normalize_state_dict_keys(sd, root_prefix_candidates=("model.", "module.", "net.", "backbone."))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"[load_weights] Missing keys: {sorted(missing)[:8]}{'...' if len(missing)>8 else ''}")
    if unexpected:
        print(f"[load_weights] Unexpected keys: {sorted(unexpected)[:8]}{' ...' if len(unexpected)>8 else ''}")
    return model

def init_parser():
    p = argparse.ArgumentParser(description="C.Origami Evaluation Module")
    p.add_argument('--regions-file', required=True)
    p.add_argument('--cool-file', required=True)
    p.add_argument('--fasta-dir', required=True)
    p.add_argument('--genomic-feature', dest='genomic_feature_path', required=True)
    p.add_argument('--num-genom-feat', dest='num_genom_feat', type=int, default=0)
    p.add_argument('--ckpt-path', required=True)
    p.add_argument('--borzoi', action='store_true')
    p.add_argument('--trunk', dest='trunk', default=None,
                   choices=['borzoi', 'dcnn', 'corigami', 'tower'], help='Sequence trunk')
    p.add_argument('--flank', dest='flank', type=int, default=1024,
                   help='bp of context each side for local trunks (ignored by borzoi)')
    p.add_argument('--resolution', dest='resolution', type=int, default=400)
    p.add_argument('--n-bins', dest='n_bins', type=int, default=512)
    p.add_argument('--test-chroms', dest='test_chroms', nargs='+', default=["chrX"])
    p.add_argument('--max-offset', type=int, default=None)
    p.add_argument('--dump-matrices', dest='dump_matrices', default=None,
                   help='directory to write per-chromosome obs/pred matrix npz')
    p.add_argument('--insulation-radius', dest='insulation_radius', type=int, default=25000)
    p.add_argument('--oe-target', dest='oe_target', action='store_true',
                   help='checkpoint predicts log O/E; add expected back before scoring')
    p.add_argument('--loop-file', dest='loop_file', default=None)
    p.add_argument('--balance', dest='balance', action='store_true',
                   help='checkpoint was trained on ICE-balanced data (auto-detected from hparams if present)')
    p.add_argument('--matrix-scale', dest='matrix_scale', type=float, default=None,
                   help='scale used in training (auto-detected from hparams if present)')
    p.add_argument('--expected-file', dest='expected_file', default=None)
    p.add_argument('--bad-bins-file', dest='bad_bins_file', default=None)
    return p.parse_args()


def main():
    args = init_parser()
    if args.num_genom_feat == 0:
        args.genomic_feature_path = None    # <-- ok

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(args.borzoi)
    if args.trunk is None:                       # legacy: --borzoi implied the trunk
        args.trunk = 'borzoi' if args.borzoi else 'corigami'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[eval] trunk={args.trunk}")

    if args.trunk == 'corigami':
        model = ConvTransModelSmall(mid_hidden=128, num_genomic_features=args.num_genom_feat).to(device)
        model = _load_weights_into(model, args.ckpt_path, device)
    else:                                        # borzoi and dcnn both live in TrainModule
        model = TrainModule.load_from_checkpoint(args.ckpt_path, map_location=device).to(device)
    model.eval()
    if os.environ.get('BN_TRAIN') == '1':            # step 0d: batch-stat BatchNorm in the trunk
        n_bn = 0
        for mod in model.modules():
            if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
                mod.train(); mod.momentum = 0.0; n_bn += 1
        print(f'[step0d] BN_TRAIN=1: {n_bn} BatchNorm layers use batch statistics (running stats frozen)')

    if args.trunk != 'corigami':
        ck = model.hparams["args"]
        ck_r, ck_n = getattr(ck, "resolution", 5000), getattr(ck, "n_bins", 105)
        ck_trunk = getattr(ck, "trunk", "borzoi")
        ck_flank = getattr(ck, "flank", None)
        print(f"[eval] checkpoint geometry: trunk={ck_trunk} resolution={ck_r} "
              f"n_bins={ck_n} flank={ck_flank}")
        assert (args.resolution, args.n_bins) == (ck_r, ck_n), \
            f"CLI (r={args.resolution}, N={args.n_bins}) != checkpoint (r={ck_r}, N={ck_n})"
        assert args.trunk == ck_trunk, f"CLI trunk={args.trunk} != checkpoint trunk={ck_trunk}"
        if args.trunk in ('dcnn', 'tower'):
            assert args.flank == ck_flank, f"CLI flank={args.flank} != checkpoint flank={ck_flank}"

    if args.trunk != 'corigami' and getattr(ck, 'oe_target', False):
        args.oe_target = True                      # auto-detect from checkpoint hparams
    if args.trunk != 'corigami' and getattr(ck, 'balance', False):
        args.balance = True                        # auto-detect ICE training from checkpoint hparams
        if args.matrix_scale is None:
            args.matrix_scale = float(getattr(ck, 'matrix_scale', 1.0))
    if args.matrix_scale is None:
        args.matrix_scale = 1.0
    if args.expected_file is None:
        args.expected_file = "data/expected_log_800_bal.npy" if args.balance else "data/expected_log_800.npy"
    print(f"[eval] balance={args.balance} matrix_scale={args.matrix_scale:g} oe_target={args.oe_target} "
          f"expected={args.expected_file}")

    expected_2d = None
    if args.oe_target:
        prof = np.load(args.expected_file)
        dm = np.abs(np.arange(args.n_bins)[:, None] - np.arange(args.n_bins)[None, :])
        expected_2d = torch.tensor(prof[dm], dtype=torch.float32, device=device)
        print(f"[eval] O/E mode: adding expected back (E[0]={prof[0]:.3f}, E[-1]={prof[-1]:.3f})")

    use_pretrained_backbone = args.trunk in ('borzoi', 'dcnn', 'tower')
    corigami_model = args.trunk == 'corigami'

    overall_mse = []
    overall_pearson = []
    overall_spearman = []
    print('Regions file:', args.regions_file)
    for chrom in args.test_chroms:
        ds = GenomicDataset(
            regions_file_path=args.regions_file,
            cool_file_path=args.cool_file,
            fasta_dir=args.fasta_dir,
            genomic_feature_path=args.genomic_feature_path,
            mode="test",
            test_chroms=[chrom],
            use_pretrained_backbone=use_pretrained_backbone,
            resolution=args.resolution,
            n_bins=args.n_bins,
            flank=None if args.trunk not in ('dcnn', 'tower') else args.flank,
            balance=args.balance,                   # observed map in the same (balanced) space as training
            matrix_scale=args.matrix_scale,         # NOTE: oe_target is NOT passed: prediction gets expected added back
            bad_bins_file=args.bad_bins_file,
        )

        dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True)

        mse_list = []
        insu_pearson_list = []
        insu_spearman_list = []
        dist_strat_pearson_list = []
        dist_strat_spearman_list = []

        xs, ys = {}, {}
        dump_pred, dump_obs, dump_chr, dump_start, dump_end, dump_mask = [], [], [], [], [], []
        dump_tad = []                                            # v7a: head track per window
        for batch in tqdm(dl, total=len(dl)):
            test_input = batch["sequence"]
            test_input = test_input.to(device)
            if "features" in batch:
                genom_feat = batch["features"].to(device)
                test_input = torch.cat((test_input, genom_feat), dim=1)

            with torch.no_grad():
                output = model(test_input)
                if getattr(ck, 'loop_file', None) or args.loop_file or getattr(ck, 'aux_cool', None):
                    loop_logits = output[:, 1]          # keep if want to dump it
                    output = output[:, 0]
                if expected_2d is not None:
                    output = output + expected_2d
                output = torch.clamp(output, min=0)
                tad_out = getattr(getattr(model, 'model', None), 'last_tad', None)   # v7a: (B, R, N) or None

            for k, (out, true) in enumerate(zip(output, batch["matrix"])):
                out = out.cpu()  # Move output to CPU
                true = true.cpu()  # Move true matrix to CPU
                if corigami_model:
                    true = true[52:157, 52:157]
                    out = out[52:157, 52:157]

                out = out.squeeze()
                true = true.squeeze()
                keep = batch["mask"][k].cpu().squeeze().numpy() > 0   # False on bad (unmappable) bins

                if args.dump_matrices:
                    dump_pred.append(out.numpy().astype(np.float16))
                    dump_obs.append(true.numpy().astype(np.float16))
                    dump_mask.append(keep)
                    dump_chr.append(str(batch["chr"][k]))
                    dump_start.append(int(batch["region_start"][k]))
                    dump_end.append(int(batch["region_end"][k]))
                    if tad_out is not None:
                        dump_tad.append(tad_out[k].float().cpu().numpy())

                r_p, r_s = insulation_corr_interior(out, true, res=args.resolution,
                                                    radius=args.insulation_radius)
                l_mse = mse(out.numpy()[keep], true.numpy()[keep])   # masked MSE (identical to before when no bad bins)
                dist_p, dist_s, xs, ys = distance_stratified_correlation(
                    out, true, xs, ys, max_offset=args.max_offset)

                insu_pearson_list.append(r_p)
                insu_spearman_list.append(r_s)
                mse_list.append(l_mse)
                dist_strat_pearson_list.append(dist_p)
                dist_strat_spearman_list.append(dist_s)


        dist_p_mat = np.asarray(dist_strat_pearson_list, dtype=float)
        dist_s_mat = np.asarray(dist_strat_spearman_list, dtype=float)
        xs_flat = {str(d): np.concatenate(v) for d, v in xs.items()}
        ys_flat = {str(d): np.concatenate(v) for d, v in ys.items()}

        tag = args.dump_matrices or f"metrics_{args.trunk}"
        os.makedirs(tag, exist_ok=True)
        np.savez_compressed(
            os.path.join(tag, f"metrics_{chrom}.npz"),
            insu_pearson=np.asarray(insu_pearson_list, float),
            insu_spearman=np.asarray(insu_spearman_list, float),
            mse=np.asarray(mse_list, float),
            dist_strat_pearson=dist_p_mat,
            dist_strat_spearman=dist_s_mat,
            **{f"diag_x_{k}": v for k, v in xs_flat.items()},
            **{f"diag_y_{k}": v for k, v in ys_flat.items()},
        )

        if args.dump_matrices:
            os.makedirs(args.dump_matrices, exist_ok=True)
            P = np.stack(dump_pred)
            O = np.stack(dump_obs)
            mpath = os.path.join(args.dump_matrices, f"matrices_{chrom}.npz")
            np.savez_compressed(
                mpath,
                pred=P, obs=O, mask=np.stack(dump_mask),
                chrom=np.array(dump_chr),
                region_start=np.asarray(dump_start, np.int64),
                region_end=np.asarray(dump_end, np.int64),
                resolution=np.int64(args.resolution),
                n_bins=np.int64(P.shape[-1]),
                **({'tad_pred': np.stack(dump_tad).astype(np.float32),
                    'tad_radii_bp': np.asarray(getattr(ck, 'tad_radii', []), np.int64)} if dump_tad else {}),
            )
            print(f"[eval] wrote {mpath}  pred={P.shape}  obs={O.shape}")

        overall_mse.extend(mse_list)
        overall_pearson.extend(insu_pearson_list)
        overall_spearman.extend(insu_spearman_list)

        mse_arr = np.asarray(mse_list, dtype=float)
        pearson_arr = np.asarray(insu_pearson_list, dtype=float)
        spearman_arr = np.asarray(insu_spearman_list, dtype=float)

        mse_arr = mse_arr[np.isfinite(mse_arr)]
        pearson_arr = pearson_arr[np.isfinite(pearson_arr)]
        spearman_arr = spearman_arr[np.isfinite(spearman_arr)]

        print(f"{chrom} MSE      mean={mse_arr.mean():.4f}  std={mse_arr.std():.4f}")
        print(f"{chrom} Pearson  mean={pearson_arr.mean():.4f}  std={pearson_arr.std():.4f}")
        print(f"{chrom} Spearman mean={spearman_arr.mean():.4f}  std={spearman_arr.std():.4f}")

    overall_mse = np.asarray(overall_mse, dtype=float)
    overall_pearson = np.asarray(overall_pearson, dtype=float)
    overall_spearman = np.asarray(overall_spearman, dtype=float)

    overall_mse = overall_mse[np.isfinite(overall_mse)]
    overall_pearson = overall_pearson[np.isfinite(overall_pearson)]
    overall_spearman = overall_spearman[np.isfinite(overall_spearman)]

    print(f"Overall MSE      mean={overall_mse.mean():.4f}  std={overall_mse.std():.4f}")
    print(f"Overall Pearson  mean={overall_pearson.mean():.4f}  std={overall_pearson.std():.4f}")
    print(f"Overall Spearman mean={overall_spearman.mean():.4f}  std={overall_spearman.std():.4f}")


if __name__ == "__main__":
    main()
