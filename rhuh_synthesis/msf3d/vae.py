"""AutoencoderKL3D of EXP-2026-029: the SD 1.5 AutoencoderKL with every spatial operation in 3D (card §3.1).

One shared, frozen instance encodes and decodes both streams (image rows and label rows are batched, never mixed:
GroupNorm and the middle attention act per row). State-dict names are the diffusers AutoencoderKL names
(``encoder.conv_in``, ``encoder.down_blocks.i.resnets.j.{norm1,conv1,norm2,conv2,conv_shortcut}``,
``encoder.down_blocks.i.downsamplers.0.conv``, ``encoder.mid_block.resnets.{0,1}``,
``encoder.mid_block.attentions.0.{group_norm,to_q,to_k,to_v,to_out.0}``, ``encoder.conv_norm_out``,
``encoder.conv_out``, ``quant_conv``, ``post_quant_conv``, decoder mirror with 3 ResNets per up block and
``upsamplers.0.conv``).

- Encoder: conv 3^3 3 -> 128; levels 128/256/512/512 x 2 ResNets (GN32 eps 1e-6); three downsamplings = zero pad
  (0, 1) on EACH of Z, Y, X then conv 3^3 stride 2 pad 0 (the diffusers rule in 3D); middle ResNet -> global
  self-attention (GN32 eps 1e-6, 1 head of 512, q/k/v/out with bias, residual) -> ResNet; GN -> SiLU -> conv 3^3 ->
  8; ``quant_conv`` 1^3 8 -> 8; moments split into mean / logvar (logvar clamped to [-30, 20] as diffusers
  DiagonalGaussianDistribution).
- Decoder: ``post_quant_conv`` 1^3 4 -> 4; conv 3^3 -> 512; middle as the encoder; levels 512/512/256/128 x 3
  ResNets; nearest x2 then conv 3^3 after the first three levels; GN -> SiLU -> conv 3^3 -> 3.
- The scale ``s`` is NOT applied here: the caller uses ``Z0 = s*(mean + exp(0.5*logvar)*xi)``, PRE ``s*mean``, and
  passes ``Z/s`` to ``decode`` once.

Memory-safe exact path (``chunk_voxels`` set): every Conv3d is evaluated in Z slabs (output rows per slab =
``max(1, chunk_voxels // (Y_out*X_out))``) with the exact input halo, zero rows where the dense path pads, and the
pointwise pre-ops (GroupNorm with precomputed statistics, SiLU, nearest x2) applied to the slab before padding.
GroupNorm statistics are FULL-volume: two passes over the slabs (sum, then sum of squared deviations), per-slab
partial sums in fp32 (float64 for float64 input) accumulated across slabs in float64. The result equals the dense path
up to floating-point summation order (tested in float64). Attention keeps all keys (query chunks only).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .attention import merge_heads, sdpa_chunked, split_heads
from .unet import ResnetBlock3D

FACTOR = 8
LOGVAR_RANGE = (-30.0, 20.0)
SD15_SCALING_FACTOR = 0.18215
STATUS = "inflated_from_2d (not a volume-pretrained VAE)"


# ------------------------------------------------------------------------------------------ slab arithmetic ----
def _acc_dtype(dtype):
    return torch.float64 if dtype == torch.float64 else torch.float32


def _rows_per_slab(chunk_voxels, plane):
    return max(1, int(chunk_voxels) // max(1, int(plane)))


def group_norm_stats(x, norm, chunk_voxels):
    """Full-volume GroupNorm statistics of ``x`` [B, C, Z, Y, X] in two passes over Z slabs.

    Returns ``(mean, rstd)`` [B, G] float64 (biased variance, as GroupNorm)."""
    b, c, z = x.shape[:3]
    g = norm.num_groups
    plane = x.shape[3] * x.shape[4]
    dz = _rows_per_slab(chunk_voxels, plane)
    acc = _acc_dtype(x.dtype)
    count = (c // g) * z * plane
    total = torch.zeros(b, g, dtype=torch.float64, device=x.device)
    for z0 in range(0, z, dz):
        total += x[:, :, z0:z0 + dz].to(acc).reshape(b, g, -1).sum(-1).double()
    mean = total / count
    centre = mean.to(acc)[:, :, None]
    sq = torch.zeros(b, g, dtype=torch.float64, device=x.device)
    for z0 in range(0, z, dz):
        d = x[:, :, z0:z0 + dz].to(acc).reshape(b, g, -1) - centre
        sq += (d * d).sum(-1).double()
    var = sq / count
    return mean, torch.rsqrt(var + float(norm.eps))


def group_norm_apply(slab, norm, mean, rstd):
    """GroupNorm of one Z slab (any rows) with full-volume ``(mean, rstd)``."""
    b, c = slab.shape[:2]
    g = norm.num_groups
    acc = _acc_dtype(slab.dtype)
    y = slab.to(acc).reshape(b, g, -1)
    y = (y - mean.to(acc)[:, :, None]) * rstd.to(acc)[:, :, None]
    y = y.reshape(slab.shape)
    if norm.affine:
        y = y * norm.weight.to(acc).view(1, c, 1, 1, 1) + norm.bias.to(acc).view(1, c, 1, 1, 1)
    return y.to(slab.dtype)


def norm_act(norm, x, chunk_voxels, act=True):
    """A slab function applying GroupNorm (full-volume statistics of ``x``) then SiLU."""
    mean, rstd = group_norm_stats(x, norm, chunk_voxels)

    def pre(slab):
        y = group_norm_apply(slab, norm, mean, rstd)
        return F.silu(y) if act else y

    return pre


def _out_len(n, k, s, lo, hi):
    return (n + lo + hi - k) // s + 1


def conv3d_slabs(x, conv, chunk_voxels, *, pre=None, pads=None, upsample=False):
    """Exact Z-slab evaluation of ``conv(zero_pad(up(pre(x))))`` for an ``nn.Conv3d`` (dilation 1, groups 1).

    ``pre`` is pointwise (applied to each input slab before padding, as the dense path pads after it); ``pads`` gives
    explicit ((z_lo, z_hi), (y_lo, y_hi), (x_lo, x_hi)) zero pads with conv padding 0 (the VAE downsample);
    ``upsample`` inserts nearest x2 on every axis before the conv (the VAE upsampler)."""
    k, s, p = conv.kernel_size, conv.stride, conv.padding
    if conv.padding_mode != "zeros" or tuple(conv.dilation) != (1, 1, 1) or conv.groups != 1 or isinstance(p, str):
        raise ValueError("conv3d_slabs supports zero padding, dilation 1 and groups 1 only")
    if pads is None:
        pads = tuple((int(pi), int(pi)) for pi in p)
    elif any(p):
        raise ValueError("Explicit pads need a conv with padding 0")
    b = x.shape[0]
    size = [int(n) * (2 if upsample else 1) for n in x.shape[2:]]
    zo, yo, xo = (_out_len(size[i], k[i], s[i], *pads[i]) for i in range(3))
    dz = _rows_per_slab(chunk_voxels, yo * xo)
    out = None
    for o0 in range(0, zo, dz):
        o1 = min(zo, o0 + dz)
        lo = o0 * s[0] - pads[0][0]
        hi = (o1 - 1) * s[0] - pads[0][0] + k[0]
        a, e = max(lo, 0), min(hi, size[0])
        if e <= a:
            raise RuntimeError(f"Output rows {o0}:{o1} see no input row")
        if upsample:
            r0, r1 = a // 2, (e - 1) // 2 + 1
            slab = x[:, :, r0:r1]
            if pre is not None:
                slab = pre(slab)
            slab = F.interpolate(slab, scale_factor=2.0, mode="nearest")
            off = a - 2 * r0
            slab = slab[:, :, off:off + (e - a)]
        else:
            slab = x[:, :, a:e]
            if pre is not None:
                slab = pre(slab)
        slab = F.pad(slab, (pads[2][0], pads[2][1], pads[1][0], pads[1][1], a - lo, hi - e))
        y = F.conv3d(slab, conv.weight, conv.bias, stride=conv.stride, padding=0)
        if out is None:
            out = y.new_empty((b, y.shape[1], zo, yo, xo))
        out[:, :, o0:o1] = y
    return out


def _add(a, b):
    """``a + b`` (in place into ``b`` when no gradient is recorded, to keep one full volume less alive)."""
    if torch.is_grad_enabled():
        return a + b
    return b.add_(a)


# ------------------------------------------------------------------------------------------------- modules ----
class VaeResnetBlock3D(ResnetBlock3D):
    """diffusers ResnetBlock2D of the VAE (no time embedding, GN eps 1e-6) in 3D, with the exact slab path."""

    def __init__(self, in_channels, out_channels, groups, eps):
        super().__init__(in_channels, out_channels, None, groups, eps, dropout=0.0)
        self.chunk_voxels = None

    def forward(self, x, temb=None):
        c = self.chunk_voxels
        if c is None:
            return super().forward(x)
        if self.training and self.dropout.p:
            raise RuntimeError("The slab path supports dropout 0 only")
        h = conv3d_slabs(x, self.conv1, c, pre=norm_act(self.norm1, x, c))
        h = conv3d_slabs(h, self.conv2, c, pre=norm_act(self.norm2, h, c))
        shortcut = x if self.conv_shortcut is None else conv3d_slabs(x, self.conv_shortcut, c)
        return _add(shortcut, h)


class VaeDownsample3D(nn.Module):
    """diffusers Downsample2D(padding=0, name="op") in 3D: zero pad (0, 1) on Z, Y and X, conv 3^3 stride 2 pad 0."""

    PADS = ((0, 1), (0, 1), (0, 1))

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, kernel_size=3, stride=2, padding=0)
        self.chunk_voxels = None

    def forward(self, x):
        if self.chunk_voxels is None:
            return self.conv(F.pad(x, (0, 1, 0, 1, 0, 1), mode="constant", value=0))
        return conv3d_slabs(x, self.conv, self.chunk_voxels, pads=self.PADS)


class VaeUpsample3D(nn.Module):
    """diffusers Upsample2D(use_conv) in 3D: nearest x2 on Z, Y, X, then conv 3^3 pad 1."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, kernel_size=3, padding=1)
        self.chunk_voxels = None

    def forward(self, x):
        if self.chunk_voxels is None:
            return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))
        return conv3d_slabs(x, self.conv, self.chunk_voxels, upsample=True)


class VaeAttention(nn.Module):
    """The VAE middle attention (diffusers Attention, ``_from_deprecated_attn_block``): GN, one head of C, q/k/v/out
    with bias, residual. Global over every voxel of the row (query chunks only)."""

    def __init__(self, channels, groups, eps):
        super().__init__()
        self.heads = 1
        self.group_norm = nn.GroupNorm(num_channels=channels, num_groups=groups, eps=eps, affine=True)
        self.to_q = nn.Linear(channels, channels, bias=True)
        self.to_k = nn.Linear(channels, channels, bias=True)
        self.to_v = nn.Linear(channels, channels, bias=True)
        self.to_out = nn.ModuleList([nn.Linear(channels, channels, bias=True), nn.Dropout(0.0)])
        self.query_chunk = None
        self.chunk_voxels = None

    def forward(self, x):
        residual = x
        b, c, z, y, w = x.shape
        if self.chunk_voxels is None:
            h = self.group_norm(x.reshape(b, c, z * y * w))
        else:
            mean, rstd = group_norm_stats(x, self.group_norm, self.chunk_voxels)
            h = group_norm_apply(x, self.group_norm, mean, rstd).reshape(b, c, z * y * w)
        h = h.transpose(1, 2)
        q = split_heads(self.to_q(h), self.heads)
        k = split_heads(self.to_k(h), self.heads)
        v = split_heads(self.to_v(h), self.heads)
        out = merge_heads(sdpa_chunked(q, k, v, chunk=self.query_chunk)).to(q.dtype)
        out = self.to_out[1](self.to_out[0](out))
        out = out.transpose(-1, -2).reshape(b, c, z, y, w)
        return out + residual


class DownEncoderBlock3D(nn.Module):
    def __init__(self, cin, cout, layers, groups, eps, downsample):
        super().__init__()
        self.resnets = nn.ModuleList(
            [VaeResnetBlock3D(cin if i == 0 else cout, cout, groups, eps) for i in range(layers)])
        self.downsamplers = nn.ModuleList([VaeDownsample3D(cout)]) if downsample else None

    def forward(self, x):
        for resnet in self.resnets:
            x = resnet(x)
        if self.downsamplers is not None:
            x = self.downsamplers[0](x)
        return x


class UpDecoderBlock3D(nn.Module):
    def __init__(self, cin, cout, layers, groups, eps, upsample):
        super().__init__()
        self.resnets = nn.ModuleList(
            [VaeResnetBlock3D(cin if i == 0 else cout, cout, groups, eps) for i in range(layers)])
        self.upsamplers = nn.ModuleList([VaeUpsample3D(cout)]) if upsample else None

    def forward(self, x):
        for resnet in self.resnets:
            x = resnet(x)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x)
        return x


class VaeMidBlock3D(nn.Module):
    def __init__(self, channels, groups, eps):
        super().__init__()
        self.attentions = nn.ModuleList([VaeAttention(channels, groups, eps)])
        self.resnets = nn.ModuleList([VaeResnetBlock3D(channels, channels, groups, eps),
                                      VaeResnetBlock3D(channels, channels, groups, eps)])

    def forward(self, x):
        x = self.resnets[0](x)
        x = self.attentions[0](x)
        return self.resnets[1](x)


def _conv(conv, x, chunk_voxels):
    return conv(x) if chunk_voxels is None else conv3d_slabs(x, conv, chunk_voxels)


def _norm_act_conv(norm, conv, x, chunk_voxels):
    if chunk_voxels is None:
        return conv(F.silu(norm(x)))
    return conv3d_slabs(x, conv, chunk_voxels, pre=norm_act(norm, x, chunk_voxels))


class Encoder3D(nn.Module):
    def __init__(self, in_channels, latent_channels, widths, layers, groups, eps):
        super().__init__()
        self.conv_in = nn.Conv3d(in_channels, widths[0], kernel_size=3, stride=1, padding=1)
        self.down_blocks = nn.ModuleList()
        cout = widths[0]
        for i, width in enumerate(widths):
            cin, cout = cout, width
            self.down_blocks.append(DownEncoderBlock3D(cin, cout, layers, groups, eps, downsample=i < len(widths) - 1))
        self.mid_block = VaeMidBlock3D(widths[-1], groups, eps)
        self.conv_norm_out = nn.GroupNorm(num_channels=widths[-1], num_groups=groups, eps=eps)
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv3d(widths[-1], 2 * latent_channels, kernel_size=3, padding=1)
        self.chunk_voxels = None

    def forward(self, x):
        x = _conv(self.conv_in, x, self.chunk_voxels)
        for block in self.down_blocks:
            x = block(x)
        x = self.mid_block(x)
        return _norm_act_conv(self.conv_norm_out, self.conv_out, x, self.chunk_voxels)


class Decoder3D(nn.Module):
    def __init__(self, out_channels, latent_channels, widths, layers, groups, eps):
        super().__init__()
        self.conv_in = nn.Conv3d(latent_channels, widths[-1], kernel_size=3, stride=1, padding=1)
        self.up_blocks = nn.ModuleList()
        self.mid_block = VaeMidBlock3D(widths[-1], groups, eps)
        rev = list(reversed(widths))
        cout = rev[0]
        for i, width in enumerate(rev):
            cin, cout = cout, width
            self.up_blocks.append(UpDecoderBlock3D(cin, cout, layers + 1, groups, eps, upsample=i < len(rev) - 1))
        self.conv_norm_out = nn.GroupNorm(num_channels=widths[0], num_groups=groups, eps=eps)
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv3d(widths[0], out_channels, kernel_size=3, padding=1)
        self.chunk_voxels = None

    def forward(self, z):
        x = _conv(self.conv_in, z, self.chunk_voxels)
        x = self.mid_block(x)
        for block in self.up_blocks:
            x = block(x)
        return _norm_act_conv(self.conv_norm_out, self.conv_out, x, self.chunk_voxels)


class AutoencoderKL3D(nn.Module):
    """The shared, frozen 3D VAE. ``encode_moments(x) -> (mean, logvar)``, ``decode(z) -> x`` (no scale applied)."""

    def __init__(self, block_out_channels=(128, 256, 512, 512), layers_per_block=2, latent_channels=4, groups=32,
                 eps=1e-6, scaling_factor=SD15_SCALING_FACTOR, chunk_voxels=None, query_chunk=None, in_channels=3,
                 out_channels=3):
        super().__init__()
        widths = tuple(int(w) for w in block_out_channels)
        if any(w % groups for w in widths):
            raise ValueError(f"Widths {widths} must be divisible by groups {groups}")
        self.config = {"block_out_channels": list(widths), "layers_per_block": int(layers_per_block),
                       "latent_channels": int(latent_channels), "groups": int(groups), "eps": float(eps),
                       "scaling_factor": float(scaling_factor), "in_channels": int(in_channels),
                       "out_channels": int(out_channels)}
        self.latent_channels = int(latent_channels)
        self.in_channels = int(in_channels)
        self.scaling_factor = float(scaling_factor)
        self.factor = 2 ** (len(widths) - 1)
        self.encoder = Encoder3D(in_channels, latent_channels, widths, layers_per_block, groups, eps)
        self.decoder = Decoder3D(out_channels, latent_channels, widths, layers_per_block, groups, eps)
        self.quant_conv = nn.Conv3d(2 * latent_channels, 2 * latent_channels, kernel_size=1)
        self.post_quant_conv = nn.Conv3d(latent_channels, latent_channels, kernel_size=1)
        self._chunk_voxels = None
        self._query_chunk = None
        self.chunk_voxels = chunk_voxels
        self.query_chunk = query_chunk

    @property
    def chunk_voxels(self):
        return self._chunk_voxels

    @chunk_voxels.setter
    def chunk_voxels(self, value):
        if value is not None:
            value = int(value)
            if value < 1:
                raise ValueError(f"chunk_voxels must be >= 1, got {value}")
        self._chunk_voxels = value
        for module in self.modules():
            if module is not self and hasattr(module, "chunk_voxels"):
                module.chunk_voxels = value

    @property
    def query_chunk(self):
        return self._query_chunk

    @query_chunk.setter
    def query_chunk(self, value):
        if value is not None:
            value = int(value)
            if value < 1:
                raise ValueError(f"query chunk must be >= 1, got {value}")
        self._query_chunk = value
        for module in self.modules():
            if isinstance(module, VaeAttention):
                module.query_chunk = value

    def freeze(self):
        """Frozen use (card §3.1): eval mode, no parameter requires a gradient."""
        self.eval()
        self.requires_grad_(False)
        return self

    def record(self):
        return {"config": dict(self.config), "chunk_voxels": self._chunk_voxels, "query_chunk": self._query_chunk,
                "factor": self.factor, "status": STATUS}

    def _check(self, x, channels, what):
        if x.ndim != 5 or x.shape[1] != channels:
            raise ValueError(f"{what} must be [B, {channels}, Z, Y, X], got {tuple(x.shape)}")

    def encode_moments(self, x):
        """``(mean, logvar)`` [B, 4, Z/8, Y/8, X/8] of ``x`` [B, 3, Z, Y, X] in [-1, 1] (logvar clamped)."""
        self._check(x, self.in_channels, "VAE input")
        if any(int(s) % self.factor for s in x.shape[2:]):
            raise ValueError(f"VAE input {tuple(x.shape[2:])} is not a multiple of {self.factor} on every axis")
        moments = _conv(self.quant_conv, self.encoder(x), self._chunk_voxels)
        mean, logvar = torch.chunk(moments, 2, dim=1)
        return mean, torch.clamp(logvar, *LOGVAR_RANGE)

    def decode(self, z):
        """``x`` [B, 3, 8d, 8h, 8w] from ``z`` [B, 4, d, h, w] (the caller already divided by the scale once)."""
        self._check(z, self.latent_channels, "VAE latent")
        return self.decoder(_conv(self.post_quant_conv, z, self._chunk_voxels))
