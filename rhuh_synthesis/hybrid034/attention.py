"""EXP034. Windowed spatial attention in the 16-site EXP029 UNet.

Spatial self and JCA share the same non-cyclic partition at high resolution.
Only valid tokens enter the softmax. Equal-size windows are batched as rows,
preserving [all images, all masks]. The text stage still sees its own 77 keys.
No parameters are added or reinitialised, including the output projections.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import prod

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..msf3d.attention import JointAttention
from ..msf3d.unet import Transformer3D

ARMS = ("SELF16", "LOCAL16", "HYBRID16", "FULL16")
# Forward traversal: D0, D1, D2, MID, U1, U2, U3. Reset shift at each stage.
_STAGES = (("down_blocks.0", 0, 2), ("down_blocks.1", 1, 2), ("down_blocks.2", 2, 2),
           ("mid_block", 3, 1), ("up_blocks.1", 2, 3), ("up_blocks.2", 1, 3), ("up_blocks.3", 0, 3))


def _valid_y(shape, level):
    """P1 only. A partially covered coarse cell remains valid. The model pads at high Y."""
    z, y, x = (s * 2 ** level for s in shape)
    if (y, x) == (88, 64) and z in (192, 48, 24):
        valid = 86
    elif (y, x) == (48, 32) and z in (48, 24):
        valid = 43
    else:
        return shape[1]
    return (valid + 2 ** level - 1) // (2 ** level)


def _intervals(length, width, shifted):
    if length <= width:
        return [slice(0, length)]
    offset = width // 2 if shifted else 0
    start = ([0] if offset else []) + list(range(offset, length, width))
    return [slice(a, b) for a, b in zip(start, start[1:] + [length])]


@lru_cache(maxsize=48)
def _plan(shape, window, shifted, level, chunk):
    """CPU-only permutation, grouped by window volume to avoid padded keys and dense masks."""
    indices = np.arange(prod(shape), dtype=np.int64).reshape(shape)
    valid = (shape[0], _valid_y(shape, level), shape[2])
    axes = [_intervals(n, w, shifted) for n, w in zip(valid, window, strict=True)]
    by_length = defaultdict(list)
    for box in product(*axes):
        patch = indices[box].reshape(-1)
        by_length[patch.size].append(patch)
    order, groups = [], []
    for size, windows in sorted(by_length.items()):
        order.extend(windows)
        for start in range(0, len(windows), chunk):
            groups.append((size, min(chunk, len(windows) - start) * size))
    # A cached gather index must remain usable in training after an inference-only profile.
    with torch.inference_mode(False):
        return torch.from_numpy(np.concatenate(order)), tuple(groups)


def _stream(fn, tokens, groups, use_checkpoint, *args):
    """Chop whole windows, never K or V within a window. Split once for a linear-cost backward."""
    rows, _, channels = tokens.shape
    blocks = tokens.split([length for _, length in groups], dim=1)
    output = []
    for block, (size, _) in zip(blocks, groups, strict=True):
        item = block.reshape(-1, size, channels)
        if use_checkpoint and torch.is_grad_enabled():
            y = checkpoint(fn, item, *args, use_reentrant=False)
        else:
            y = fn(item, *args)
        output.append(y.reshape(rows, -1, channels))
    return torch.cat(output, dim=1)


class _WindowJoint(JointAttention):
    """Same MSF projections and call accounting, with one independent attention per window."""

    def __init__(self, source):
        nn.Module.__init__(self)
        for name, child in source.named_children():
            self.add_module(name, child)
        self.training = source.training
        self.site, self.call_log, self.calls = source.site, source.call_log, source.calls
        self.heads, self.dim_head = source.heads, source.dim_head
        self.mode, self.query_chunk = source.mode, source.query_chunk

    def _window(self, n):
        img, msk = n.chunk(2, dim=0)
        joint = self.mode == "joint"
        ti = self._attend(self.to_q(msk if joint else img), self.to_k(img), self.to_v(img))
        tm = self._attend(self.to_q_mask(ti if joint else msk), self.to_k_mask(msk), self.to_v_mask(msk))
        return self.to_out[1](self.to_out[0](torch.cat([ti, tm], dim=0)))

    def forward(self, n, groups, use_checkpoint):
        if n.ndim != 3 or not n.shape[0] or n.shape[0] % 2:
            raise ValueError("Expected image/label pairs on the row dimension")
        self.calls += 1
        if self.call_log is not None:
            self.call_log.append(self.site)
        return _stream(self._window, n, groups, use_checkpoint)


class _ValidTransformer(Transformer3D):
    """Trim fully padded Y cells before normalisation and attention. Keep the residual at those cells."""

    def __init__(self, source, level):
        nn.Module.__init__(self)
        for name, child in source.named_children():
            self.add_module(name, child)
        self.training = source.training
        self.level = level

    def _valid_forward(self, x, context):
        return super().forward(x, context)

    def forward(self, x, context):
        y = _valid_y(x.shape[-3:], self.level)
        if y == x.size(-2):
            return self._valid_forward(x, context)
        valid = self._valid_forward(x[:, :, :, :y, :], context)
        return torch.cat((valid, x[:, :, :, y:, :]), dim=-2)


class _WindowTransformer(_ValidTransformer):
    """Retain the source modules under the same state-dict names, changing the spatial token domain."""

    def __init__(self, source, level, shifted, window, chunk, use_checkpoint):
        super().__init__(source, level)
        self.shifted, self.window, self.chunk = shifted, window, chunk
        self.use_checkpoint = use_checkpoint
        self.local_self = level < 2
        block = self.transformer_blocks[0]
        block.attn3 = _WindowJoint(block.attn3)

    def _self_text(self, windows, context):
        block = self.transformer_blocks[0]
        h = windows + block.attn1(block.norm1(windows))
        # Flatten only the windows of one row. Never replicate the expensive CLIP projections per window.
        h = h.reshape(context.shape[0], -1, h.shape[-1])
        return h + block.attn2(block.norm2(h), context)

    def _valid_forward(self, x, context):
        rows, channels, *shape = x.shape
        if rows != context.shape[0]:
            raise ValueError("Text and feature rows must agree")
        order, groups = _plan(tuple(shape), self.window, self.shifted, self.level, self.chunk)
        order = order.to(x.device)
        block = self.transformer_blocks[0]
        h = self.proj_in(self.norm(x)).flatten(2).transpose(1, 2)
        if self.local_self:
            h = _stream(self._self_text, h.index_select(1, order), groups, self.use_checkpoint, context)
        else:
            # LOCAL16 still uses global spatial self-attention on D2/MID/U1.
            h = self._self_text(h, context).index_select(1, order)
        n = block.norm3(h)
        n = n + block.attn3(n, groups, self.use_checkpoint)
        h = h + _stream(block.ff, n, groups, self.use_checkpoint)
        full = h.new_zeros(rows, prod(shape), channels).index_copy_(1, order, h)
        full = full.transpose(1, 2).reshape(rows, channels, *shape).contiguous()
        return self.proj_out(full) + x


def install_attention(unet, arm, *, window=(9, 3, 3), chunk=256):
    """Install on one fresh UNet3D instance, before creating the optimizer. Return that same instance.

    chunk limits the number of spatial windows per row and batch of local SDPA.
    The original UNet query_chunk still bounds queries over global keys.
    """
    if arm not in ARMS:
        raise ValueError(f"Unknown EXP034 arm {arm}")
    window = tuple(window)
    if len(window) != 3 or any(type(w) is not int or w < 1 for w in window):
        raise ValueError("window must have three positive integer dimensions in ZYX order")
    if type(chunk) is not int or chunk < 1:
        raise ValueError("chunk must be a positive number of windows")
    sites = [(stage, level, i) for stage, level, count in _STAGES for i in range(count)]
    expected = [f"{s}.attentions.{i}.transformer_blocks.0.attn3" for s, _, i in sites]
    if [name for name, _ in unet.jca_sites()] != expected:
        raise ValueError("Expected the complete EXP029 UNet with 16 JCA sites")
    if hasattr(unet, "exp034_arm"):
        raise ValueError("Install only once on a fresh EXP029 UNet")
    unet.jca_mode = "self" if arm == "SELF16" else "joint"
    for stage, level, i in sites:
        modules = unet.get_submodule(stage).attentions
        if arm == "FULL16" or (level >= 2 and arm != "LOCAL16"):
            modules[i] = _ValidTransformer(modules[i], level)
        else:
            modules[i] = _WindowTransformer(modules[i], level, bool(i % 2), window, chunk, unet.checkpointing)
    unet.exp034_arm = arm
    return unet
