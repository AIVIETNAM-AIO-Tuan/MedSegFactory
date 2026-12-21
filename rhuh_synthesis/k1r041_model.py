"""EXP041 K1r. Four-scale joint clean-residual and label denoising on native 3D tiles.

All image rows precede all label rows, paired by patient and tile. Only the
16 attention sites mix those rows. The condition contains [base, PRE, K0,
alpha] and the requested presence h is a scalar for each patient. Training
targets never enter these conditions. Arrays are [B,C,Z,Y,X] at 1 mm.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .joint_pixel3d import JointPixelUNet, _Block, q_sample

# (stage, resolution level, number of independent attention blocks)
STAGES = (("D0", 0, 2), ("D1", 1, 2), ("D2", 2, 2), ("MID", 3, 1),
          ("U1", 2, 3), ("U2", 1, 3), ("U3", 0, 3))
WINDOW = 4


def _pack(x, shift):
    """Non-cyclic windows in ZYX order. Only real voxels are allowed as keys."""
    rows, d, h, w, c = x.shape
    k = WINDOW
    left = tuple(shift if length > k else 0 for length in (d, h, w))
    right = tuple(-(n + a) % k for n, a in zip((d, h, w), left))
    pad = (0, 0, left[2], right[2], left[1], right[1], left[0], right[0])
    grid = tuple((n + a + b) // k for n, a, b in zip((d, h, w), left, right))
    z, y, xdim = grid

    def partition(t):
        if any(pad):
            t = F.pad(t, pad)
        blocks = t.reshape(t.shape[0], z, k, y, k, xdim, k, t.shape[-1])
        return blocks.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(-1, k ** 3, t.shape[-1])

    keys = None
    if any(pad):
        valid = torch.ones((rows // 2, d, h, w, 1), device=x.device, dtype=torch.bool)
        keys = partition(valid).reshape(-1, 1, 1, k ** 3)

    def unpack(t):
        blocks = t.reshape(rows, z, y, xdim, k, k, k, c)
        padded = blocks.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(rows, z * k, y * k, xdim * k, c)
        a, b, e = left
        return padded[:, a:a + d, b:b + h, e:e + w]

    return partition(x), keys, unpack


class JointSite(nn.Module):
    """Two sequential cross-attentions in MSF code order, with shared output projection."""

    def __init__(self, channels, *, local, shifted):
        super().__init__()
        self.local = local
        self.shift = WINDOW // 2 if local and shifted else 0
        self.norm = nn.LayerNorm(channels)
        self.heads = 2
        self.qi, self.ki, self.vi, self.qm, self.km, self.vm = (
            nn.Linear(channels, channels, bias=False) for _ in range(6))
        for layer in (self.qi, self.ki, self.vi, self.qm, self.km, self.vm):
            nn.init.xavier_uniform_(layer.weight)
        self.out = nn.Linear(channels, channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _attend(self, q, k, v, keys):
        b, length, channels = q.shape

        def heads(t):
            return t.reshape(b, length, self.heads, channels // self.heads).transpose(1, 2)

        result = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), attn_mask=keys)
        return result.transpose(1, 2).reshape(b, length, channels)

    def forward(self, x):
        if x.ndim != 5 or x.shape[0] % 2:
            raise ValueError("Expected paired [2B,C,Z,Y,X] feature rows")
        n = self.norm(x.movedim(1, -1))
        if self.local:
            tokens, keys, unpack = _pack(n, self.shift)
        else:
            tokens, keys, unpack = n.flatten(1, 3), None, None
        image, mask = tokens.chunk(2, dim=0)
        ti = self._attend(self.qi(mask), self.ki(image), self.vi(image), keys)
        tm = self._attend(self.qm(ti), self.km(mask), self.vm(mask), keys)
        messages = self.out(torch.cat((ti, tm), dim=0))
        spatial = unpack(messages) if self.local else messages.reshape_as(n)
        return x + spatial.movedim(-1, 1)


class HybridRefiner(nn.Module):
    """EXP025 row layout with one additional resolution and 10 local plus 6 full-tile sites."""

    def __init__(self, width=16):
        super().__init__()
        if width % 2:
            raise ValueError("Use an even width for two attention heads")
        self.trunk = JointPixelUNet(width, condition_channels=4, presence_channels=1)
        nn.init.zeros_(self.trunk.image_head.weight)
        nn.init.zeros_(self.trunk.image_head.bias)
        c = 4 * width
        self.down3 = nn.Conv3d(c, c, 3, stride=2, padding=1)
        self.mid = _Block(c, c, c)
        self.up3 = nn.Conv3d(c, c, 1)
        self.dec3 = _Block(2 * c, c, c)
        self.stages = nn.ModuleDict({
            name: nn.Sequential(*(JointSite(width * 2 ** min(level, 2), local=level < 2, shifted=i % 2)
                                  for i in range(count)))
            for name, level, count in STAGES
        })

    def forward(self, state, timesteps, condition, presence):
        b = state.shape[0]
        if (state.ndim != 5 or state.shape[1] != 5 or condition.shape != state[:, 1:].shape
                or timesteps.shape != (b,) or presence.shape != (b, 1)):
            raise ValueError("Expected state [B,5,Z,Y,X], t [B], condition [B,4,Z,Y,X] and h [B,1]")
        image = torch.cat((state[:, :1], torch.zeros_like(state[:, 1:]), condition), dim=1)
        mask = torch.cat((torch.zeros_like(state[:, :1]), state[:, 1:], condition), dim=1)
        rows = torch.cat((image, mask), dim=0)
        trunk, stages = self.trunk, self.stages
        emb = trunk._embedding(timesteps, presence, rows.dtype).repeat(2, 1)
        x1 = stages["D0"](trunk.enc1(trunk.stem(rows), emb))
        x2 = stages["D1"](trunk.enc2(trunk.down1(x1), emb))
        x3 = stages["D2"](trunk.middle(trunk.down2(x2), emb))
        h = stages["MID"](self.mid(self.down3(x3), emb))

        def decode(features, skip, up, block, name):
            resized = F.interpolate(features, size=skip.shape[2:], mode="trilinear", align_corners=False)
            return stages[name](block(torch.cat((up(resized), skip), dim=1), emb))

        h = decode(h, x3, self.up3, self.dec3, "U1")
        h = decode(h, x2, trunk.up2, trunk.dec2, "U2")
        h = decode(h, x1, trunk.up1, trunk.dec1, "U3")
        return {"residual": trunk.image_head(h[:b]), "mask_logits": trunk.mask_head(h[b:])}


def build_model(seed=2026, width=16):
    """Construct a fresh CPU model without consuming training or preview RNG state."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(seed))
        return HybridRefiner(width)


def _sum(volume):
    return volume.flatten(1).sum(1)


def _contrast(error, ret, region, radius):
    """Absolute signed-contrast error on the union of ID3 voxels and their Euclidean 3D rim."""
    if not isinstance(radius, int) or radius < 1:
        raise ValueError("rim_mm must be a positive integer on the fixed 1 mm grid")
    d2 = torch.arange(-radius, radius + 1, device=ret.device).square()
    ball = d2[:, None, None] + d2[None, :, None] + d2[None, None, :] <= radius ** 2
    dilation = F.conv3d(ret.float()[:, None], ball.float()[None, None], padding=radius)[:, 0] > 0.5
    rim = dilation & region & ~ret
    n, r = _sum(ret), _sum(rim)
    defined = (n > 0) & (r > 0)
    diff = _sum(error * ret) / n.clamp_min(1) - _sum(error * rim) / r.clamp_min(1)
    count = defined.sum()
    return (diff.abs() * defined).sum() / count.clamp_min(1), count


def training_loss(model, condition, presence, residual, mask, valid, edit, scaffold, *,
                  alphas, timesteps, noise, cfg):
    """Clean-pair objective, one mean per TRAIN person, restricted to valid edit voxels.

    The forward process uses one common draw for the state and outside lock
    (known zero residual and coarse scaffold). No target leaves valid F.
    Contrast uses rows with both ID3 and its valid 2 mm rim. For an empty
    ID3 target the Tversky component penalizes mean false-positive probability.
    """
    share, cap = cfg["ret_share"], cfg["ret_cell_cap"]
    fp, fn = cfg["fp"], cfg["fn"]
    if not (0 < share < 1 and 1 <= cap < math.inf and 0 < fp < 1 and 0 < fn < 1
            and math.isclose(fp + fn, 1.0)):
        raise ValueError("Invalid ID3 weighting or Tversky penalties")
    if (condition.ndim != 5 or condition.shape[1] != 4 or condition.shape != mask.shape
            or mask.shape != scaffold.shape or residual.shape != mask[:, :1].shape
            or valid.shape != mask[:, 0].shape or edit.shape != valid.shape):
        raise ValueError("Expected matching condition, mask, residual, support and scaffold volumes")
    region = valid.bool() & edit.bool()
    n = _sum(region).float()
    if bool((n <= 0).any()):
        raise ValueError("Every patient tile needs at least one valid edit voxel")
    if not bool(((scaffold == 0) | (scaffold == 1)).all() & (scaffold[:, :2].sum(1) == 1).all()
                & (scaffold[:, 2:] == 0).all()):
        raise ValueError("Only a one-hot coarse scaffold of IDs 0 and 1 may enter the lock")
    target = torch.where(region[:, None], mask, scaffold.to(mask))
    if not bool((target >= 0).all() & ((target.sum(1) - 1).abs() < 1e-5).all()
                & ((target[:, 2:] == 0) | (target[:, 2:] == 1)).all()):
        raise ValueError("Targets must be normalized with hard expert ID2/ID3 on valid F")
    r0 = torch.where(region[:, None], residual, 0.0)
    clean = torch.cat((r0, target), dim=1)
    state = q_sample(clean, timesteps, alphas, noise)
    output = model(state, timesteps, condition, presence)
    pred, logits = output["residual"].float(), output["mask_logits"].float()
    if pred.shape != r0.shape or logits.shape != target.shape:
        raise ValueError("Refiner heads must predict one residual and four logits per voxel")
    if not bool(torch.isfinite(pred).all() & torch.isfinite(logits).all()):
        raise FloatingPointError("Non-finite K1r denoising prediction")
    mse = (_sum((pred[:, 0] - r0[:, 0]).square() * region) / n).mean()

    log_p = logits.log_softmax(1)
    ce = -(target * log_p).sum(1)
    ret = (target[:, 3] == 1) & region
    count = _sum(ret).float()
    multiplier = (share * (n - count) / ((1 - share) * count.clamp_min(1))).clamp(1, cap)
    weights = region.float() + (multiplier - 1)[:, None, None, None] * ret
    balanced_ce = (_sum(ce * weights) / _sum(weights)).mean()
    p3 = log_p[:, 3].exp() * region
    tp = _sum(p3 * ret)
    total = _sum(p3)
    penalty = fp * _sum(p3 * ~ret) + fn * (count - tp).clamp_min(0)
    tv = torch.where(count > 0, penalty / (tp + penalty + 1e-6), total / n).mean()
    mass = F.smooth_l1_loss(total.log1p(), count.log1p())

    # (base + alpha * predicted_r0) - (base + target_r0), prior to any clipping.
    error = condition[:, 3] * pred[:, 0] - r0[:, 0]
    contrast, eligible = _contrast(error, ret, region, cfg["rim_mm"])
    loss = (mse + balanced_ce + cfg["tversky_weight"] * tv
            + cfg["contrast_weight"] * contrast + cfg["mass_weight"] * mass)
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Non-finite K1r training loss")
    return {"loss": loss, "residual_mse": mse, "mask_ce": (_sum(ce * region) / n).mean(),
            "balanced_ce": balanced_ce, "tversky": tv, "contrast": contrast,
            "mass": mass, "contrast_count": eligible}
