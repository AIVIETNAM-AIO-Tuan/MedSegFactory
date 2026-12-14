"""UNet3D of EXP-2026-029: the SD 1.5 + MSF UNet with every spatial operation in 3D (card §4, spec ``unet``).

Topology (spec ``stages``, ``sites``, ``skip_push``, ``skip_pop``), widths (320, 640, 1280, 1280), 8 heads:

- ``conv_in`` 3^3 -> 320; sinusoidal time 320 (``flip_sin_to_cos=True``, shift 0, the diffusers
  ``get_timestep_embedding`` formula in float32, then cast to the rows' dtype) -> ``time_embedding.linear_1`` 1280 ->
  SiLU -> ``linear_2`` 1280.
- ``down_blocks.0-2``: CrossAttnDown = 2 x (ResNet -> Transformer3D) + ``downsamplers.0.conv`` (3^3, stride 2, pad 1);
  ``down_blocks.3``: 2 ResNets; ``mid_block``: ResNet -> Transformer3D -> ResNet; ``up_blocks.0``: 3 x (concat skip ->
  ResNet) + upsampler; ``up_blocks.1-3``: 3 x (concat skip -> ResNet -> Transformer3D), upsamplers on 1 and 2;
  head GN -> SiLU -> ``conv_out`` 3^3 -> 4. 22 ResNets, 16 Transformer3D, 16 JCA, 12 skips (LIFO, per row,
  ``torch.cat([hidden, skip], dim=1)`` as diffusers).
- ResNet (diffusers ResnetBlock2D in 3D): GN (eps 1e-5) -> SiLU -> conv 3^3 -> + ``time_emb_proj(SiLU(temb))`` -> GN ->
  SiLU -> Dropout(0) -> conv 3^3; ``conv_shortcut`` 1^3 when channels change; output = shortcut + h.
- Transformer3D (MSF Transformer2DModel in 3D): GN (eps 1e-6) -> ``proj_in`` 1^3 -> tokens in Z,Y,X order ->
  BasicTransformerBlock -> back to the volume -> ``proj_out`` 1^3 -> + the volume before the norm.
- BasicTransformerBlock (``Our_AttnBlock.py`` L325-427): ``H1 = X + Self(LN1 X)``; ``H2 = H1 + Text(LN2 H1, ctx)``;
  ``N = LN3 H2``; ``Y = H2 + FF(N + JCA(N))`` with FF = GEGLU (C -> 8C, half gates) -> Dropout(0) -> Linear 4C -> C.
- Upsampling: nearest to the EXACT spatial size of the next skip, then conv 3^3 pad 1.

State-dict names are the diffusers/MSF names of the vendored 2D UNet (same keys, same registration order); 3^3 kernels
replace 3x3 and 1^3 replace 1x1. Rows ``[R, Cin, d, h, w]``: the first R/2 rows are image rows, the last R/2 their label
partners (row k pairs with row k + R/2). Only the 16 JCA sites exchange information between rows.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

from .attention import JCA_MODES, Attention, JointAttention

DOWN_FACTOR = 8  # three stride-2 downsamplings


def timestep_embedding(timesteps, dim, *, flip_sin_to_cos=True, freq_shift=0.0, max_period=10000):
    """The diffusers ``get_timestep_embedding`` (float32, on the timesteps' device): ``[R] -> [R, dim]``."""
    if timesteps.ndim != 1:
        raise ValueError(f"Timesteps must be 1-D, got shape {tuple(timesteps.shape)}")
    half = dim // 2
    exponent = -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device)
    exponent = exponent / (half - freq_shift)
    emb = torch.exp(exponent)
    emb = timesteps[:, None].float() * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
    if flip_sin_to_cos:
        emb = torch.cat([emb[:, half:], emb[:, :half]], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1, 0, 0))
    return emb


class TimestepEmbedding(nn.Module):
    """``linear_1`` -> SiLU -> ``linear_2`` (diffusers TimestepEmbedding, no cond/post act)."""

    def __init__(self, in_channels, dim):
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, dim)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(dim, dim)

    def forward(self, x):
        return self.linear_2(self.act(self.linear_1(x)))


class ResnetBlock3D(nn.Module):
    """diffusers ResnetBlock2D ("default" time norm, pre-norm, output scale 1) with Conv3d."""

    def __init__(self, in_channels, out_channels, temb_channels, groups, eps, dropout=0.0):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.norm1 = nn.GroupNorm(num_groups=groups, num_channels=in_channels, eps=eps, affine=True)
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.time_emb_proj = nn.Linear(temb_channels, out_channels) if temb_channels is not None else None
        self.norm2 = nn.GroupNorm(num_groups=groups, num_channels=out_channels, eps=eps, affine=True)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.nonlinearity = nn.SiLU()
        self.conv_shortcut = (nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)
                              if self.in_channels != self.out_channels else None)

    def forward(self, x, temb=None):
        h = self.conv1(self.nonlinearity(self.norm1(x)))
        if self.time_emb_proj is not None:
            if temb is None:
                raise ValueError("This ResNet needs the time embedding")
            h = h + self.time_emb_proj(self.nonlinearity(temb))[:, :, None, None, None]
        h = self.conv2(self.dropout(self.nonlinearity(self.norm2(h))))
        shortcut = x if self.conv_shortcut is None else self.conv_shortcut(x)
        return shortcut + h


class GEGLU(nn.Module):
    """diffusers GEGLU: ``proj`` C -> 2*inner, value * gelu(gate)."""

    def __init__(self, dim_in, dim_out):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x):
        h, gate = self.proj(x).chunk(2, dim=-1)
        return h * F.gelu(gate)


class FeedForward(nn.Module):
    """diffusers FeedForward("geglu", mult 4): ``net`` = [GEGLU, Dropout(0), Linear(4C, C)]."""

    def __init__(self, dim, mult=4):
        super().__init__()
        inner = int(dim * mult)
        self.net = nn.ModuleList([GEGLU(dim, inner), nn.Dropout(0.0), nn.Linear(inner, dim)])

    def forward(self, x):
        for module in self.net:
            x = module(x)
        return x


class BasicTransformerBlock(nn.Module):
    """MSF BasicTransformerBlock with ``dual_attention=True`` (``Our_AttnBlock.py`` L325-427) on ``[R, N, C]``."""

    def __init__(self, dim, heads, dim_head, cross_dim, ln_eps=1e-5):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=ln_eps, elementwise_affine=True)
        self.attn1 = Attention(dim, heads, dim_head, cross_dim=None, bias=False, out_bias=True)
        self.norm2 = nn.LayerNorm(dim, eps=ln_eps, elementwise_affine=True)
        self.attn2 = Attention(dim, heads, dim_head, cross_dim=cross_dim, bias=False, out_bias=True)
        self.attn3 = JointAttention(dim, heads)
        self.norm3 = nn.LayerNorm(dim, eps=ln_eps, elementwise_affine=True)
        self.ff = FeedForward(dim)

    def forward(self, x, context):
        h = self.attn1(self.norm1(x)) + x
        h = self.attn2(self.norm2(h), context) + h
        n = self.norm3(h)
        n = self.attn3(n) + n
        return self.ff(n) + h


class Transformer3D(nn.Module):
    """MSF Transformer2DModel (continuous input, conv projections, one block) on ``[R, C, Z, Y, X]``."""

    def __init__(self, channels, heads, cross_dim, groups, gn_eps=1e-6, ln_eps=1e-5):
        super().__init__()
        if channels % heads:
            raise ValueError(f"{channels} channels do not split into {heads} heads")
        self.norm = nn.GroupNorm(num_groups=groups, num_channels=channels, eps=gn_eps, affine=True)
        self.proj_in = nn.Conv3d(channels, channels, kernel_size=1, stride=1, padding=0)
        self.transformer_blocks = nn.ModuleList(
            [BasicTransformerBlock(channels, heads, channels // heads, cross_dim, ln_eps)])
        self.proj_out = nn.Conv3d(channels, channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x, context):
        r, _, d, h, w = x.shape
        residual = x
        y = self.proj_in(self.norm(x))
        inner = y.shape[1]
        y = y.permute(0, 2, 3, 4, 1).reshape(r, d * h * w, inner)
        for block in self.transformer_blocks:
            y = block(y, context)
        y = y.reshape(r, d, h, w, inner).permute(0, 4, 1, 2, 3).contiguous()
        return self.proj_out(y) + residual


class Downsample3D(nn.Module):
    """diffusers Downsample2D(use_conv, padding=1, name="op") in 3D: ``conv`` 3^3 stride 2 pad 1."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample3D(nn.Module):
    """diffusers Upsample2D(use_conv) in 3D: nearest to ``size`` (the next skip's exact Z,Y,X), then ``conv`` 3^3."""

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv3d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x, size):
        return self.conv(F.interpolate(x, size=tuple(int(s) for s in size), mode="nearest"))


class CrossAttnDownBlock3D(nn.Module):
    def __init__(self, cin, cout, temb, layers, heads, cross_dim, groups, resnet_eps, gn_eps, ln_eps, downsample):
        super().__init__()
        resnets, attentions = [], []
        for i in range(layers):
            resnets.append(ResnetBlock3D(cin if i == 0 else cout, cout, temb, groups, resnet_eps))
            attentions.append(Transformer3D(cout, heads, cross_dim, groups, gn_eps, ln_eps))
        self.attentions = nn.ModuleList(attentions)
        self.resnets = nn.ModuleList(resnets)
        self.downsamplers = nn.ModuleList([Downsample3D(cout)]) if downsample else None


class DownBlock3D(nn.Module):
    def __init__(self, cin, cout, temb, layers, groups, resnet_eps, downsample):
        super().__init__()
        self.resnets = nn.ModuleList(
            [ResnetBlock3D(cin if i == 0 else cout, cout, temb, groups, resnet_eps) for i in range(layers)])
        self.downsamplers = nn.ModuleList([Downsample3D(cout)]) if downsample else None
        self.attentions = None


class MidBlock3DCrossAttn(nn.Module):
    def __init__(self, channels, temb, heads, cross_dim, groups, resnet_eps, gn_eps, ln_eps):
        super().__init__()
        self.attentions = nn.ModuleList([Transformer3D(channels, heads, cross_dim, groups, gn_eps, ln_eps)])
        self.resnets = nn.ModuleList([ResnetBlock3D(channels, channels, temb, groups, resnet_eps),
                                      ResnetBlock3D(channels, channels, temb, groups, resnet_eps)])


def _up_resnets(cin, prev, cout, temb, layers, groups, resnet_eps):
    out = []
    for i in range(layers):
        skip = cin if i == layers - 1 else cout
        res_in = prev if i == 0 else cout
        out.append(ResnetBlock3D(res_in + skip, cout, temb, groups, resnet_eps))
    return out


class UpBlock3D(nn.Module):
    def __init__(self, cin, prev, cout, temb, layers, groups, resnet_eps, upsample):
        super().__init__()
        self.resnets = nn.ModuleList(_up_resnets(cin, prev, cout, temb, layers, groups, resnet_eps))
        self.upsamplers = nn.ModuleList([Upsample3D(cout)]) if upsample else None
        self.attentions = None


class CrossAttnUpBlock3D(nn.Module):
    def __init__(self, cin, prev, cout, temb, layers, heads, cross_dim, groups, resnet_eps, gn_eps, ln_eps, upsample):
        super().__init__()
        self.attentions = nn.ModuleList(
            [Transformer3D(cout, heads, cross_dim, groups, gn_eps, ln_eps) for _ in range(layers)])
        self.resnets = nn.ModuleList(_up_resnets(cin, prev, cout, temb, layers, groups, resnet_eps))
        self.upsamplers = nn.ModuleList([Upsample3D(cout)]) if upsample else None


class UNet3D(nn.Module):
    """The full SD 1.5 + MSF UNet in 3D. ``jca_mode`` "joint" = FULL16, "self" = SELF16 (same parameters and sites).

    ``query_chunk`` (None = no split) splits only the query axis of every attention (all keys kept); it is recorded
    in ``record()``. ``checkpointing=True`` wraps each ResNet and Transformer3D in ``torch.utils.checkpoint``
    (``use_reentrant=False``, RNG preserved) when gradients are enabled: same algebra, less activation memory.
    """

    def __init__(self, in_channels, out_channels=4, widths=(320, 640, 1280, 1280), layers=2, heads=8, cross_dim=768,
                 groups=32, resnet_eps=1e-5, transformer_gn_eps=1e-6, layer_norm_eps=1e-5, time_dim=320,
                 jca_mode="joint", query_chunk=None, checkpointing=False):
        super().__init__()
        widths = tuple(int(w) for w in widths)
        if len(widths) != 4:
            raise ValueError(f"The SD 1.5 topology has 4 levels, got widths {widths}")
        if any(w % groups for w in widths) or any(w % heads for w in widths):
            raise ValueError(f"Widths {widths} must be divisible by groups {groups} and heads {heads}")
        self.config = {"in_channels": int(in_channels), "out_channels": int(out_channels), "widths": list(widths),
                       "layers": int(layers), "heads": int(heads), "cross_dim": int(cross_dim), "groups": int(groups),
                       "resnet_eps": float(resnet_eps), "transformer_gn_eps": float(transformer_gn_eps),
                       "layer_norm_eps": float(layer_norm_eps), "time_dim": int(time_dim),
                       "temb_dim": 4 * widths[0]}
        self.in_channels = int(in_channels)
        self.cross_dim = int(cross_dim)
        self.time_dim = int(time_dim)
        temb = 4 * widths[0]
        norm = {"groups": groups, "resnet_eps": resnet_eps}
        attn = {"heads": heads, "cross_dim": cross_dim, "gn_eps": transformer_gn_eps, "ln_eps": layer_norm_eps}

        self.conv_in = nn.Conv3d(in_channels, widths[0], kernel_size=3, padding=1)
        self.time_embedding = TimestepEmbedding(time_dim, temb)
        # diffusers registers down_blocks and up_blocks before mid_block: same state-dict order as the 2D model
        self.down_blocks = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        cout = widths[0]
        for i in range(4):
            cin, cout = cout, widths[i]
            last = i == 3
            if last:
                self.down_blocks.append(DownBlock3D(cin, cout, temb, layers, downsample=False, **norm))
            else:
                self.down_blocks.append(CrossAttnDownBlock3D(cin, cout, temb, layers, downsample=True, **norm, **attn))
        self.mid_block = MidBlock3DCrossAttn(widths[-1], temb, **norm, **attn)
        rev = list(reversed(widths))
        cout = rev[0]
        for i in range(4):
            prev, cout = cout, rev[i]
            cin = rev[min(i + 1, 3)]
            upsample = i < 3
            if i == 0:
                self.up_blocks.append(UpBlock3D(cin, prev, cout, temb, layers + 1, upsample=upsample, **norm))
            else:
                self.up_blocks.append(CrossAttnUpBlock3D(cin, prev, cout, temb, layers + 1, upsample=upsample,
                                                         **norm, **attn))
        self.conv_norm_out = nn.GroupNorm(num_channels=widths[0], num_groups=groups, eps=resnet_eps)
        self.conv_act = nn.SiLU()
        self.conv_out = nn.Conv3d(widths[0], out_channels, kernel_size=3, padding=1)

        self._jca_live = []
        self.last_jca_calls = ()
        self.last_skip_trace = {"push": [], "pop": []}
        self.checkpointing = bool(checkpointing)
        self._query_chunk = None
        for name, module in self.jca_sites():
            module.site = name
            module.call_log = self._jca_live
        self.jca_mode = jca_mode
        self.query_chunk = query_chunk

    # ------------------------------------------------------------------------------------------- JCA control ----
    def jca_sites(self):
        """``[(source_key, JointAttention)]`` in forward order 1..16."""
        out = []
        tail = "transformer_blocks.0.attn3"
        for i, block in enumerate(self.down_blocks):
            for j, t in enumerate(block.attentions or []):
                out.append((f"down_blocks.{i}.attentions.{j}.{tail}", t.transformer_blocks[0].attn3))
        for j, t in enumerate(self.mid_block.attentions):
            out.append((f"mid_block.attentions.{j}.{tail}", t.transformer_blocks[0].attn3))
        for i, block in enumerate(self.up_blocks):
            for j, t in enumerate(block.attentions or []):
                out.append((f"up_blocks.{i}.attentions.{j}.{tail}", t.transformer_blocks[0].attn3))
        return out

    @property
    def jca_mode(self):
        modes = {m.mode for _, m in self.jca_sites()}
        if len(modes) != 1:
            raise RuntimeError(f"JCA sites disagree on their mode: {sorted(modes)}")
        return modes.pop()

    @jca_mode.setter
    def jca_mode(self, mode):
        if mode not in JCA_MODES:
            raise ValueError(f"JCA mode must be one of {JCA_MODES}, got {mode!r}")
        for _, module in self.jca_sites():
            module.mode = mode

    @property
    def query_chunk(self):
        return self._query_chunk

    @query_chunk.setter
    def query_chunk(self, chunk):
        if chunk is not None:
            chunk = int(chunk)
            if chunk < 1:
                raise ValueError(f"query chunk must be >= 1, got {chunk}")
        self._query_chunk = chunk
        for module in self.modules():
            if isinstance(module, (Attention, JointAttention)):
                module.query_chunk = chunk

    def record(self):
        """JSON-safe description: config, JCA mode, query chunk, checkpointing, the 16 sites and the last call list."""
        sites = [name for name, _ in self.jca_sites()]
        return {"config": dict(self.config), "jca_mode": self.jca_mode, "query_chunk": self._query_chunk,
                "checkpointing": self.checkpointing, "jca_sites": sites, "last_jca_calls": list(self.last_jca_calls),
                "last_jca_calls_ok": list(self.last_jca_calls) == sites}

    # ---------------------------------------------------------------------------------------------- forward ----
    def _run(self, fn, *args):
        if self.checkpointing and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, rows, t, context):
        if rows.ndim != 5:
            raise ValueError(f"rows must be [R, C, Z, Y, X], got {tuple(rows.shape)}")
        r = rows.shape[0]
        if r == 0 or r % 2:
            raise ValueError(f"rows must hold image rows then their label rows (even R), got R={r}")
        if rows.shape[1] != self.in_channels:
            raise ValueError(f"rows have {rows.shape[1]} channels, the stem takes {self.in_channels}")
        if any(int(s) % DOWN_FACTOR for s in rows.shape[2:]):
            raise ValueError(f"Spatial shape {tuple(rows.shape[2:])} is not a multiple of {DOWN_FACTOR} on every axis")
        if not torch.is_tensor(t) or tuple(t.shape) != (r,):
            raise ValueError(f"t must be a [R]={r} tensor (one timestep per row)")
        if context.ndim != 3 or context.shape[0] != r or context.shape[-1] != self.cross_dim:
            raise ValueError(f"context must be [R, L, {self.cross_dim}], got {tuple(context.shape)}")

        self._jca_live.clear()
        emb = self.time_embedding(timestep_embedding(t, self.time_dim).to(dtype=rows.dtype))
        h = self.conv_in(rows)
        push, pop = [], []
        skips = [("stem", h)]
        push.append(("stem", h.shape[1], tuple(h.shape[2:])))
        for i, block in enumerate(self.down_blocks):
            for j, resnet in enumerate(block.resnets):
                h = self._run(resnet, h, emb)
                if block.attentions is not None:
                    h = self._run(block.attentions[j], h, context)
                skips.append((f"D{i}.{j + 1}", h))
                push.append((f"D{i}.{j + 1}", h.shape[1], tuple(h.shape[2:])))
            if block.downsamplers is not None:
                h = block.downsamplers[0](h)
                skips.append((f"D{i}.down", h))
                push.append((f"D{i}.down", h.shape[1], tuple(h.shape[2:])))
        h = self._run(self.mid_block.resnets[0], h, emb)
        h = self._run(self.mid_block.attentions[0], h, context)
        h = self._run(self.mid_block.resnets[1], h, emb)
        for i, block in enumerate(self.up_blocks):
            for j, resnet in enumerate(block.resnets):
                name, skip = skips.pop()
                if skip.shape[2:] != h.shape[2:]:
                    raise RuntimeError(f"Skip {name} {tuple(skip.shape[2:])} != hidden {tuple(h.shape[2:])}")
                pop.append((f"U{i}.{j + 1}", name, skip.shape[1], tuple(skip.shape[2:])))
                h = torch.cat([h, skip], dim=1)
                h = self._run(resnet, h, emb)
                if block.attentions is not None:
                    h = self._run(block.attentions[j], h, context)
            if block.upsamplers is not None:
                h = block.upsamplers[0](h, skips[-1][1].shape[2:])
        if skips:
            raise RuntimeError(f"{len(skips)} skips left unused")
        h = self.conv_out(self.conv_act(self.conv_norm_out(h)))
        self.last_jca_calls = tuple(self._jca_live)
        self.last_skip_trace = {"push": push, "pop": pop}
        return h


def parameter_count(module, *, contains=None):
    """Number of parameters (optionally only those whose name contains ``contains``)."""
    return int(sum(p.numel() for n, p in module.named_parameters() if contains is None or contains in n))
