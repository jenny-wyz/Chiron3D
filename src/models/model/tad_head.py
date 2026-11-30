"""v7a TAD head: a small 1D head that predicts the insulation track of the window.

Two pieces:
  TADHead            (B, C, N) bin embeddings (after attention) -> (B, R, N), one track per radius.
  insulation_target  builds the training target from the window's own contact map, on the fly
                     (so it is automatically consistent with shift / reverse-complement augmentation).

Track convention (identical to scripts/tad_eval.py):
  index x = the edge between bin x-1 and bin x
  IS(x)      = mean of the map over the w x w square  rows [x-w, x)  x  cols [x, x+w)
  IS_norm(x) = IS(x) - running mean of IS over +-smooth bins     (about 0 inside TADs, negative at boundaries)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TADHead(nn.Module):
    def __init__(self, in_ch=128, hidden=64, n_out=1, kernel=5):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel, padding=pad), nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel, padding=pad), nn.GELU(),
            nn.Conv1d(hidden, n_out, 1),
        )

    def forward(self, x):            # x: (B, C, N)
        return self.net(x)           # (B, R, N)


@torch.no_grad()
def insulation_target(matrix, mask, radii_bins, smooth_bins=125, min_frac=0.8):
    """matrix, mask: (B, N, N). Returns target (B, R, N) float32 and valid (B, R, N) bool.

    A position is valid when at least min_frac of its square's pixels are unmasked and the square
    fits inside the window (w <= x <= N - w). Invalid positions get target 0 and valid False.
    """
    with torch.autocast(device_type=matrix.device.type, enabled=False):   # exact float64 maths, also under bf16 training
        return _insulation_target(matrix, mask, radii_bins, smooth_bins, min_frac)


def _insulation_target(matrix, mask, radii_bins, smooth_bins, min_frac):
    M = matrix.detach().double()
    K = (mask.detach() > 0).double()
    B, N, _ = M.shape
    # integral images: P[a, b] = sum over rows < a, cols < b
    P = F.pad((M * K).cumsum(1).cumsum(2), (1, 0, 1, 0))
    C = F.pad(K.cumsum(1).cumsum(2), (1, 0, 1, 0))

    def rect(I, r0, r1, c0, c1):     # sum over rows [r0, r1), cols [c0, c1); index tensors of shape (n,)
        return I[:, r1, c1] - I[:, r0, c1] - I[:, r1, c0] + I[:, r0, c0]

    targets, valids = [], []
    for w in radii_bins:
        x = torch.arange(w, N - w + 1, device=M.device)          # edges whose square fits
        s = rect(P, x - w, x, x, x + w)                           # (B, n)
        n = rect(C, x - w, x, x, x + w)
        ok = n >= min_frac * w * w
        IS = torch.where(ok, s / n.clamp(min=1), torch.zeros_like(s))
        # nan-aware running mean over +-smooth_bins (only valid positions count)
        k = torch.ones(1, 1, 2 * smooth_bins + 1, dtype=M.dtype, device=M.device)
        num = F.conv1d((IS * ok).unsqueeze(1), k, padding=smooth_bins).squeeze(1)
        den = F.conv1d(ok.double().unsqueeze(1), k, padding=smooth_bins).squeeze(1)
        ISn = torch.where(ok, IS - num / den.clamp(min=1), torch.zeros_like(IS))
        t = torch.zeros(B, N, dtype=M.dtype, device=M.device)
        v = torch.zeros(B, N, dtype=torch.bool, device=M.device)
        hi = min(N - w + 1, N)                                    # edge x = N has no slot in an N-long track
        t[:, w:hi] = ISn[:, :hi - w]
        v[:, w:hi] = ok[:, :hi - w]
        targets.append(t)
        valids.append(v)
    return torch.stack(targets, 1).float(), torch.stack(valids, 1)


def masked_pearson(pred, target, valid):
    """Pearson r over valid entries (all windows / radii pooled); nan if fewer than 3."""
    p, t = pred[valid].float(), target[valid].float()
    if p.numel() < 3:
        return torch.tensor(float('nan'), device=pred.device)
    p, t = p - p.mean(), t - t.mean()
    return (p * t).sum() / (p.norm() * t.norm()).clamp(min=1e-8)
