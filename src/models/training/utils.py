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
    # Make LoRA LR = head LR = 5e-4
    adapter_lr = 5e-4
    trunk, high_lr, no_decay = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith('trunk.') or '.trunk.' in name:
            trunk.append(param)
        elif len(param.shape) == 1:
            no_decay.append(param)
        else:
            high_lr.append(param)
    groups = [
        {'params': high_lr, 'weight_decay': 1e-5, 'lr': adapter_lr},
        {'params': no_decay, 'weight_decay': 0, 'lr': adapter_lr},
    ]
    if trunk:
        from_scratch = getattr(model, 'trunk_from_scratch', True)
        trunk_lr = adapter_lr if from_scratch else 1e-4
        print(f"[get_learnable_params] trunk group: {len(trunk)} tensors, lr={trunk_lr}")
        groups.append({'params': trunk, 'weight_decay': 1e-5, 'lr': trunk_lr})
    return groups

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
                              tad_radii_bins=tad_radii_bins(args))
        replace_bn_with_groupnorm(model.attn)        # head only
        replace_bn_with_groupnorm(model.decoder)     # NEVER the root
        return model
    return ConvTransModelSmall(mid_hidden=128, num_genomic_features=args.num_genom_feat)

