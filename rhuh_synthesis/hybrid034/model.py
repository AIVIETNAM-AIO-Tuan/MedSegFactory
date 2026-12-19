"""Reversible HR layout and full EXP029 UNet3D. Dimensions are always Z,Y,X."""

from __future__ import annotations

from math import prod, sqrt

import torch
from torch import nn
from torch.nn import functional as F

from ..msf3d import weights as WT
from ..msf3d.unet import UNet3D, parameter_count
from .attention import install_attention

GIB = 1 << 30


def grid(shape, factors):
    if len(shape) != 3 or len(factors) != 3 or min(*shape, *factors) < 1:
        raise ValueError("Expected positive 3D shape and packing factors")
    return tuple(
        8 * ((s + 8 * f - 1) // (8 * f)) for s, f in zip(shape, factors, strict=True)
    )


def pack(x, factors):
    """Pad on high faces only, then store every offset in a distinct group of channels."""
    b, c, z, y, w = x.shape
    d, h, k = grid((z, y, w), factors)
    a, u, v = factors
    x = F.pad(x, (0, k * v - w, 0, h * u - y, 0, d * a - z))
    return (
        x.reshape(b, c, d, a, h, u, k, v)
        .permute(0, 3, 5, 7, 1, 2, 4, 6)
        .reshape(b, -1, d, h, k)
    )


def unpack(x, factors, shape):
    b, cf, d, h, k = x.shape
    if (d, h, k) != grid(shape, factors) or cf % prod(factors):
        raise ValueError("Packed prediction and HR grid disagree")
    a, u, v = factors
    z, y, w = shape
    t = x.reshape(b, a, u, v, -1, d, h, k).permute(0, 4, 5, 1, 6, 2, 7, 3)
    return t.reshape(b, -1, d * a, h * u, k * v)[:, :, :z, :y, :w]


def lift(state, factors):
    """Adapt just the IO projections. The offset groups are independently trainable."""
    f = prod(factors)
    result = dict(state)
    if f != 1:
        result["conv_in.weight"] = state["conv_in.weight"].repeat(1, f, 1, 1, 1) / sqrt(
            f
        )
        result["conv_out.weight"] = state["conv_out.weight"].repeat(f, 1, 1, 1, 1)
        result["conv_out.bias"] = state["conv_out.bias"].repeat(f)
    return result


class Packed(nn.Module):
    def __init__(self, net, factors):
        super().__init__()
        self.net = net
        self.factors = tuple(factors)

    def _pair(self, rows, t, context):
        eps = self.net(pack(rows, self.factors), t, context)
        if len(self.net.last_jca_calls) != 16:
            raise RuntimeError("Missing JCA calls")
        return unpack(eps, self.factors, rows.shape[2:])

    def forward(self, rows, t, context):
        if not self.training and rows.shape[0] == 4:
            # CFG is I+,I0,M+,M0. Never let one pair attend to the other.
            out = [self._pair(rows[q::2], t[q::2], context[q::2]) for q in (0, 1)]
            return torch.stack(out, dim=1).flatten(0, 1)
        return self._pair(rows, t, context)


def build(arm, factors, cfg, device, *, random=False, **dimensions):
    """Random init only for synthetic memory probes. Otherwise fill all keys by strict load."""
    f = prod(factors)
    with torch.device(device if random else "meta"):
        net = UNet3D(
            14 * f,
            out_channels=4 * f,
            query_chunk=cfg["query_chunk"],
            checkpointing=True,
            jca_mode="self" if arm == "SELF16" else "joint",
            **dimensions,
        )
    if not random:
        net.to_empty(device=device)
    win = cfg["window"] if f == 1 else cfg["window_packed"]
    install_attention(net, arm, window=win, chunk=cfg["window_chunk"])
    return Packed(net, factors)


def initialize(model, cache_dir, sha):
    source = WT.fetch_sources(cache_dir)["unet"]
    if source.get("blocked") or source.get("transient") or not source.get("path"):
        raise RuntimeError(f"MSF weights unavailable: {source.get('reason')}")
    if sha != WT.MSF_SHA256:
        raise ValueError("Unexpected MSF SHA")
    author = WT.load_author_checkpoint(source["path"], expected_sha256=sha)
    WT.load_strict(model.net, lift(WT.transfer_unet(author, 14), model.factors))


def estimate(cfg, factors, *, bf16=True):
    """Planning estimate, not an allocator guarantee. Uses the actual meta topology."""
    n = parameter_count(build("HYBRID16", factors, cfg, "meta", random=True))
    shape = grid(cfg["shapes"]["P1"], factors)
    feature = prod(shape) * 2 * 320 * (2 if bf16 else 4)
    return {
        "parameters": n,
        "grid": list(shape),
        "factors": list(factors),
        "fp32_state_bytes": n * 16,
        "estimated_bytes": n * (18 if bf16 else 16)
        + feature * cfg["memory"]["feature_buffers"],
        "feature_bytes": feature,
        "tokens": prod(shape),
    }


def guard(cfg, total):
    return max(
        int(cfg["memory"]["guard_gib"] * GIB),
        int(cfg["memory"]["guard_fraction"] * total),
    )


def memory():
    free, total = torch.cuda.mem_get_info()
    return {
        "gpu": torch.cuda.get_device_name(),
        "free_bytes": free,
        "total_bytes": total,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def fits(cfg, before, peak):
    """Check both allocator high water mark and device-wide remaining headroom."""
    margin = guard(cfg, before["total_bytes"])
    return (
        min(peak["free_bytes"], before["free_bytes"] - peak["peak_reserved_bytes"])
        >= margin
    )
