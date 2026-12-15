"""Memory-saving training steps of the 3D VAE (EXP-2026-030 card §4.3: slabs with halo, full-volume GroupNorm).

Two differentiable functions that equal the dense modules up to floating-point summation order, without ever holding a
full-volume fp32 copy of an activation (one such tensor is 9 GiB at 256 channels and 192 x 256 x 192 voxels):

- ``norm_act_conv(norm, conv, x, slab_voxels)`` = ``conv(F.silu(norm(x)))``;
- ``upsample_conv(conv, x, slab_voxels)`` = ``conv(F.interpolate(x, scale_factor=2, mode="nearest"))``.

Same network, same receptive field, same volume: the GroupNorm statistics are those of the FULL volume
(``vae.group_norm_stats``), and every Z slab is convolved with its exact one-voxel halo.

Precision follows the dense path under CUDA autocast: GroupNorm and SiLU in fp32 (fp64 for fp64 input), the convolution
in the autocast dtype, and the gradient of ``x`` rounded ONCE to ``x``'s dtype at the end.

Backward of ``s = silu(u)``, ``u = w y + b``, ``y = (x - m) r``, ``r = (var + eps)^(-1/2)`` with ``n`` values per
group: with ``g = dL/du`` (one slab of the transposed convolution times ``silu'(u)``), per channel ``dL/dw = sum(g y)``
and ``dL/db = sum(g)``, per group ``S1 = sum_c(w_c dL/db_c)`` and ``S2 = sum_c(w_c dL/dw_c)``, then
``dL/dx = r (w g - S1 / n - y S2 / n)``. Pass 1 fills one buffer of ``x``'s size and dtype with the gradient of the
convolution's input and sums the statistics; pass 2 turns it into ``dL/dx`` in place, slab by slab.
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from .vae import group_norm_stats


def _acc(dtype):
    return torch.float64 if dtype == torch.float64 else torch.float32


def _no_autocast(device):
    """Every dtype below is explicit: autocast must not cast a second time."""
    if torch.amp.is_autocast_available(device.type):
        return torch.autocast(device_type=device.type, enabled=False)
    return contextlib.nullcontext()


def conv_dtype(x, weight):
    """The dtype the dense convolution would run in here: the autocast dtype when autocast is on (never for fp64)."""
    kind = x.device.type
    if weight.dtype != torch.float64 and torch.amp.is_autocast_available(kind) and torch.is_autocast_enabled(kind):
        return torch.get_autocast_dtype(kind)
    return weight.dtype


def _check_conv(conv):
    if (tuple(conv.kernel_size), tuple(conv.stride), tuple(conv.padding), tuple(conv.dilation)) != (
            (3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1)) or conv.groups != 1 or conv.padding_mode != "zeros" or (
            conv.bias is None):
        raise ValueError("The slab training path supports 3^3 convolutions with stride 1, zero padding 1 and a bias")


def _rows(z, step):
    """``(o0, o1, a, e)``: output rows ``o0:o1`` and the rows ``a:e`` they see (halo 1, cut at the volume's ends)."""
    for o0 in range(0, z, step):
        o1 = min(z, o0 + step)
        yield o0, o1, max(o0 - 1, 0), min(o1 + 1, z)


def _conv_rows(slab, weight, bias, o0, o1, a):
    """Output rows ``o0:o1`` from input rows ``a:e`` (the rows whose halo is missing are computed and cut away)."""
    return F.conv3d(slab, weight, bias, padding=1)[:, :, o0 - a:o1 - a]


def _input_grad(grad, weight, channels, o0, o1, a, e):
    """Gradient of the convolution's input rows ``o0:o1`` from the output gradient rows ``a:e``."""
    g = grad[:, :, a:e].to(weight.dtype)
    size = (g.shape[0], channels, *g.shape[2:])
    return torch.nn.grad.conv3d_input(size, weight, g, padding=1)[:, :, o0 - a:o1 - a]


def _weight_grad(slab, shape, grad, o0, o1, a):
    """Weight gradient of the output rows ``o0:o1`` (the halo rows of ``grad`` are zero: counted by their own slab)."""
    g = grad.new_zeros((grad.shape[0], grad.shape[1], *slab.shape[2:]), dtype=slab.dtype)
    g[:, :, o0 - a:o1 - a] = grad[:, :, o0:o1]
    return torch.nn.grad.conv3d_weight(slab, shape, g, padding=1)


class _NormActConv(Function):
    @staticmethod
    def _normed(x, mean, rstd):
        """``(x - m) r`` of one slab in the accumulation dtype (a new tensor, ``x`` is never written)."""
        b, g = mean.shape
        y = x.to(mean.dtype).reshape(b, g, -1) - mean[:, :, None]
        return y.mul_(rstd[:, :, None]).reshape(x.shape)

    @staticmethod
    def _affine(y, gain, shift):
        return (y * gain.to(y.dtype).view(1, -1, 1, 1, 1)).add_(shift.to(y.dtype).view(1, -1, 1, 1, 1))

    @staticmethod
    def forward(ctx, x, gain, shift, weight, bias, mean, rstd, step, low):
        ctx.save_for_backward(x, gain, shift, weight, bias, mean, rstd)
        ctx.step, ctx.low = step, low
        out = None
        with _no_autocast(x.device):
            w, b = weight.to(low), bias.to(low)
            for o0, o1, a, e in _rows(x.shape[2], step):
                s = F.silu(_NormActConv._affine(_NormActConv._normed(x[:, :, a:e], mean, rstd), gain, shift),
                           inplace=True).to(low)
                y = _conv_rows(s, w, b, o0, o1, a)
                del s
                if out is None:
                    out = y.new_empty((x.shape[0], y.shape[1], *x.shape[2:]))
                out[:, :, o0:o1] = y
                del y
        return out

    @staticmethod
    def _act_grad(g, u):
        """``g * silu'(u)`` with ``silu'(u) = sigmoid(u) (1 + u (1 - sigmoid(u)))``."""
        p = torch.sigmoid(u)
        return (1 - p).mul_(u).add_(1).mul_(p).mul_(g)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, gain, shift, weight, bias, mean, rstd = ctx.saved_tensors
        low, acc = ctx.low, mean.dtype
        batch, channels, depth = x.shape[:3]
        groups = mean.shape[1]
        count = x[0].numel() // groups
        with _no_autocast(x.device):
            w = weight.to(low)
            buffer = torch.empty_like(x)
            dw, d_bias = torch.zeros_like(weight, dtype=acc), torch.zeros_like(bias, dtype=acc)
            d_gain = torch.zeros(batch, channels, dtype=torch.float64, device=x.device)
            d_shift = torch.zeros_like(d_gain)
            for o0, o1, a, e in _rows(depth, ctx.step):
                y = _NormActConv._normed(x[:, :, a:e], mean, rstd)
                u = _NormActConv._affine(y, gain, shift)
                dw += _weight_grad(F.silu(u).to(low), weight.shape, grad, o0, o1, a)
                d_bias += grad[:, :, o0:o1].to(acc).sum((0, 2, 3, 4))
                y, u = y[:, :, o0 - a:o1 - a], u[:, :, o0 - a:o1 - a]
                g = _input_grad(grad, w, channels, o0, o1, a, e)
                buffer[:, :, o0:o1] = g
                g = _NormActConv._act_grad(g.to(acc), u)
                del u
                d_shift += g.sum((2, 3, 4)).double()
                d_gain += g.mul_(y).sum((2, 3, 4)).double()
                del g, y
            scale = gain.double()[None]
            s1 = ((scale * d_shift).reshape(batch, groups, -1).sum(-1) / count).to(acc)[:, :, None]
            s2 = ((scale * d_gain).reshape(batch, groups, -1).sum(-1) / count).to(acc)[:, :, None]
            for z0 in range(0, depth, ctx.step):
                y = _NormActConv._normed(x[:, :, z0:z0 + ctx.step], mean, rstd)
                g = buffer[:, :, z0:z0 + ctx.step].to(acc)
                g = _NormActConv._act_grad(g, _NormActConv._affine(y, gain, shift))
                g.mul_(gain.to(acc).view(1, -1, 1, 1, 1))
                flat = g.reshape(batch, groups, -1)
                flat.sub_(y.reshape(batch, groups, -1).mul_(s2)).sub_(s1).mul_(rstd[:, :, None])
                buffer[:, :, z0:z0 + ctx.step] = flat.reshape(y.shape)
                del y, g, flat
        return (buffer, d_gain.sum(0).to(gain.dtype), d_shift.sum(0).to(shift.dtype), dw.to(weight.dtype),
                d_bias.to(bias.dtype), None, None, None, None)


class _UpsampleConv(Function):
    @staticmethod
    def _up(x, a, e):
        """Rows ``a:e`` of the nearest x2 volume."""
        r0 = a // 2
        up = F.interpolate(x[:, :, r0:(e - 1) // 2 + 1], scale_factor=2.0, mode="nearest")
        return up[:, :, a - 2 * r0:e - 2 * r0]

    @staticmethod
    def forward(ctx, x, weight, bias, step, low):
        ctx.save_for_backward(x, weight, bias)
        ctx.step, ctx.low = step, low
        out = None
        with _no_autocast(x.device):
            w, b = weight.to(low), bias.to(low)
            for o0, o1, a, e in _rows(2 * x.shape[2], step):
                y = _conv_rows(_UpsampleConv._up(x, a, e).to(low), w, b, o0, o1, a)
                if out is None:
                    out = y.new_empty((x.shape[0], y.shape[1], *(2 * s for s in x.shape[2:])))
                out[:, :, o0:o1] = y
                del y
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight, bias = ctx.saved_tensors
        acc = _acc(x.dtype)
        with _no_autocast(x.device):
            w = weight.to(ctx.low)
            out = torch.empty_like(x)
            dw, d_bias = torch.zeros_like(weight, dtype=acc), torch.zeros_like(bias, dtype=acc)
            for o0, o1, a, e in _rows(2 * x.shape[2], ctx.step):
                dw += _weight_grad(_UpsampleConv._up(x, a, e).to(ctx.low), weight.shape, grad, o0, o1, a)
                d_bias += grad[:, :, o0:o1].to(acc).sum((0, 2, 3, 4))
                g = _input_grad(grad, w, x.shape[1], o0, o1, a, e).to(acc)
                out[:, :, o0 // 2:o1 // 2] = F.avg_pool3d(g, 2).mul_(8)  # nearest x2: the eight copies add up
                del g
        return out, dw.to(weight.dtype), d_bias.to(bias.dtype), None, None


def _step(slab_voxels, plane):
    """Output planes per slab, always even (the upsampler needs whole source planes)."""
    return 2 * max(1, int(slab_voxels) // (2 * int(plane)))


def norm_act_conv(norm, conv, x, slab_voxels):
    """``conv(F.silu(norm(x)))`` evaluated in Z slabs, forward and backward (see the module docstring)."""
    _check_conv(conv)
    if not norm.affine:
        raise ValueError("The slab training path needs an affine GroupNorm")
    with torch.no_grad(), _no_autocast(x.device):
        mean, rstd = (t.to(_acc(x.dtype)) for t in group_norm_stats(x, norm, slab_voxels))
    return _NormActConv.apply(x, norm.weight, norm.bias, conv.weight, conv.bias, mean, rstd,
                              _step(slab_voxels, x.shape[3] * x.shape[4]), conv_dtype(x, conv.weight))


def upsample_conv(conv, x, slab_voxels):
    """``conv(nearest x2 of x)`` evaluated in Z slabs, forward and backward (see the module docstring)."""
    _check_conv(conv)
    return _UpsampleConv.apply(x, conv.weight, conv.bias, _step(slab_voxels, 4 * x.shape[3] * x.shape[4]),
                               conv_dtype(x, conv.weight))


def resnet(block, x, slab_voxels):
    """``block(x)`` of a VAE ResNet (no time embedding, no dropout) with both GroupNorm-SiLU-conv steps in slabs."""
    if block.time_emb_proj is not None or (block.training and block.dropout.p):
        raise ValueError("The slab training path supports VAE ResNets only (no time embedding, dropout 0)")
    h = norm_act_conv(block.norm1, block.conv1, x, slab_voxels)
    h = norm_act_conv(block.norm2, block.conv2, h, slab_voxels)
    return (x if block.conv_shortcut is None else block.conv_shortcut(x)) + h
