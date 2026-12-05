import torch
from torch import nn
from peft import get_peft_model, LoraConfig
from src.models.model.corigami_model import ConvTransModelSmall
from src.models.model.chiron_model import Chiron3D, Chiron3D_DCNN
from src.models.model.tower_model import Chiron3D_Tower


def replace_bn_with_groupnorm(model):
    """
    Recursively replace all BatchNorm layers with GroupNorm(1, C)
    """
    for name, module in model.named_children():
        if "borzoi" in name:
            continue
        if isinstance(module, nn.BatchNorm1d):
            C = module.num_features
            gn = nn.GroupNorm(num_groups=1, num_channels=C)
            setattr(model, name, gn)
        elif isinstance(module, nn.BatchNorm2d):
            C = module.num_features
            gn = nn.GroupNorm(num_groups=1, num_channels=C)
            setattr(model, name, gn)
        else:
            replace_bn_with_groupnorm(module)


def get_learnable_params(model, weight_decay=1e-5):
    """Head / trunk  x  decayed (weight matrices) / not decayed (biases, norm and GRN gains)."""
    adapter_lr = 5e-4
    head_d, head_n, trunk_d, trunk_n = [], [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_trunk = name.startswith('trunk.') or '.trunk.' in name
        is_gain = ('.grn.' in name) or ('to_logits' in name)
        if param.ndim > 1 and not is_gain:
            (trunk_d if is_trunk else head_d).append(param)
        else:
            (trunk_n if is_trunk else head_n).append(param)
    groups = [
        {'params': head_d, 'weight_decay': weight_decay, 'lr': adapter_lr},
        {'params': head_n, 'weight_decay': 0.0, 'lr': adapter_lr},
    ]
    if trunk_d or trunk_n:
        from_scratch = getattr(model, 'trunk_from_scratch', True)
        trunk_lr = adapter_lr if from_scratch else 1e-4
        print(f"[get_learnable_params] trunk: {len(trunk_d)} decayed + {len(trunk_n)} undecayed tensors, "
              f"lr={trunk_lr}, weight_decay={weight_decay}")
        groups.append({'params': trunk_d, 'weight_decay': weight_decay, 'lr': trunk_lr})
        groups.append({'params': trunk_n, 'weight_decay': 0.0, 'lr': trunk_lr})
    return groups


def convert_bn_to_gn_keep_affine(module):
    """BatchNorm1d -> GroupNorm(1, C), copying weight/bias (zero-initialised residual gains stay zero)."""
    n = 0
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm1d):
            gn = nn.GroupNorm(num_groups=1, num_channels=child.num_features, eps=child.eps)
            with torch.no_grad():
                gn.weight.copy_(child.weight)
                gn.bias.copy_(child.bias)
            setattr(module, name, gn)
            n += 1
        else:
            n += convert_bn_to_gn_keep_affine(child)
    return n


def load_pretrained_trunk(model, path, trunk_norm):
    """v9: copy a trunk pretrained by scripts/pretrain_trunk.py into model.trunk (strict)."""
    import os, sys
    if not hasattr(model, 'trunk'):
        sys.exit('[v9] --trunk-ckpt needs --trunk dcnn')
    if not os.path.exists(path):
        sys.exit(f'[v9] --trunk-ckpt file not found: {path}')
    ck = torch.load(path, map_location='cpu', weights_only=False)
    if 'trunk' not in ck:
        sys.exit(f'[v9] {path} is not a pretrain_trunk.py file (keys: {list(ck)})')
    ck_norm = ck.get('args', {}).get('trunk_norm', 'bn')
    if ck_norm != trunk_norm:
        sys.exit(f'[v9] the pretrained trunk uses {ck_norm} but this run has --trunk-norm {trunk_norm}. '
                 f'Use the trunk pretrained with --trunk-norm {trunk_norm}.')
    model.trunk.load_state_dict(ck['trunk'], strict=True)
    model.trunk_from_scratch = False                     # -> trunk lr 1e-4 in get_learnable_params
    k = next(iter(ck['trunk']))
    same = torch.equal(model.trunk.state_dict()[k].cpu(), ck['trunk'][k])
    assert same, '[v9] trunk weights differ from the file right after loading'
    n = sum(v.numel() for v in ck['trunk'].values())
    test = ck.get('test_auprc', {})
    mean_ap = sum(test.values()) / len(test) if test else float('nan')
    print(f'[v9] pretrained trunk loaded from {path}: {len(ck["trunk"])} tensors, {n:,} values, norm={ck_norm}, '
          f'pretrain epoch {ck.get("epoch")}, tracks {ck.get("tracks")}, chrX AUPRC mean {mean_ap:.3f}')


def set_lora(model):
    lora_config = LoraConfig(
        target_modules=r"^borzoi\.(?!separable\d+).*conv_layer|^borzoi\..*to_q|^borzoi\..*to_v|^borzoi\.transformer\.\d+\.1\.fn\.1|^borzoi\.transformer\.\d+\.1\.fn\.4"
    )
    model = get_peft_model(model, lora_config)
    for name, param in model.named_parameters():
        print(f"Layer: {name} with grads {param.requires_grad}")
        if "borzoi" in name:
            continue
        else:
            param.requires_grad = True # This sets the head params to training.
            print(f"[DEBUG] Setting grad to true for layer: {name}")
    return model


def tad_radii_bins(args):
    """--tad-radii (bp) -> tuple of radii in bins, or None when the TAD head is off."""
    radii = getattr(args, 'tad_radii', None)
    if not radii:
        return None
    assert all(r % args.resolution == 0 and r > 0 for r in radii), \
        f'--tad-radii {radii} must be positive multiples of --resolution {args.resolution}'
    assert getattr(args, 'trunk', None) == 'dcnn', 'the TAD head is implemented for --trunk dcnn only'
    return tuple(int(r // args.resolution) for r in radii)


def get_model(args):
    trunk = getattr(args, 'trunk', 'borzoi' if args.borzoi else 'corigami')
    if trunk == 'borzoi':
        model = Chiron3D(mid_hidden=128, local=args.local,
                         resolution=args.resolution, n_bins=args.n_bins)
        replace_bn_with_groupnorm(model)
        return set_lora(model)
    if trunk == 'tower':
        ch = tuple(int(c) for c in str(getattr(args, 'tower_channels', '256,320,384,448,512')).split(','))
        model = Chiron3D_Tower(mid_hidden=128, resolution=args.resolution, n_bins=args.n_bins,
                               flank=args.flank, tower_channels=ch,
                               tower_blocks=int(getattr(args, 'tower_blocks', 8)),
                               tower_dil_mult=float(getattr(args, 'tower_dil_mult', 2.0)),
                               tower_pool=getattr(args, 'tower_pool', 'attn'),
                               loop_head=bool(getattr(args, 'loop_file', None)))
        replace_bn_with_groupnorm(model.attn)
        replace_bn_with_groupnorm(model.decoder)
        return model
    if trunk == 'dcnn':
        model = Chiron3D_DCNN(mid_hidden=128,
                              resolution=args.resolution, n_bins=args.n_bins,
                              flank=args.flank, asap_ckpt=args.asap_ckpt,
                              loop_head=bool(getattr(args, 'loop_file', None)),
                              pool_mode=getattr(args, 'pool', 'mean'),
                              tad_radii_bins=tad_radii_bins(args),
                              aux_head=bool(getattr(args, 'aux_cool', None)))
        if getattr(args, 'trunk_norm', 'bn') == 'gn':
            n_gn = convert_bn_to_gn_keep_affine(model.trunk)
            print(f'[get_model] trunk BatchNorm -> GroupNorm: {n_gn} layers')
        replace_bn_with_groupnorm(model.attn)        # head only
        replace_bn_with_groupnorm(model.decoder)     # NEVER the root
        return model
    return ConvTransModelSmall(mid_hidden=128, num_genomic_features=args.num_genom_feat)

