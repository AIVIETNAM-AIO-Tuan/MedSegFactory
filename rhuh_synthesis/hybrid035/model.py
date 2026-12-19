"""EXP035 input/output adaptations around the unchanged 16-site HYBRID16 UNet."""

from __future__ import annotations

from math import isfinite, sqrt

import torch

from ..hybrid034 import model as base
from ..msf3d import weights as wt


def _layout(spec):
    init = spec["init"]
    factors = tuple(spec["factors"])
    expected = (1, 1, 1) if init == "native" else (4, 1, 1)
    if init not in ("repeat", "distinct", "haar", "native") or factors != expected:
        raise ValueError("Inconsistent HYBRID16 layout and projection type")
    gain = spec["gain"]
    valid_gain = 0 < gain < 1 if init in ("distinct", "haar") else gain == 0
    if not valid_gain:
        raise ValueError("Inconsistent perturbation gain")
    return factors


def haar(x, inverse=False):
    """Orthonormal Haar on four consecutive blocks of packed channels.

    DC = (z0+z1+z2+z3)/2. The details are the two normalized adjacent
    differences and the difference between the first and last slice pairs.
    Keep the transform in FP32 when the inner UNet executes under autocast.
    """
    if x.ndim != 5 or x.shape[1] % 4 or not x.is_floating_point():
        raise ValueError("Expected [B,4*C,Z,Y,X] floating point")
    if x.dtype in (torch.bfloat16, torch.float16):
        x = x.float()
    a, b, c, d = x.chunk(4, dim=1)
    if inverse:
        first, second = (a + d) / 2, (a - d) / 2
        u, v = b / sqrt(2), c / sqrt(2)
        return torch.cat((first + u, first - u, second + v, second - v), dim=1)
    return torch.cat(((a + b + c + d) / 2, (a - b) / sqrt(2), (c - d) / sqrt(2), (a + b - c - d) / 2), dim=1)


class HaarPacked(base.Packed):
    """Reuse the EXP034 CFG pairing. Return epsilon on the original HR grid."""

    def _pair(self, rows, t, context):
        eps = self.net(haar(base.pack(rows, self.factors)), t, context)
        if len(self.net.last_jca_calls) != 16:
            raise RuntimeError("Missing JCA calls")
        return base.unpack(haar(eps, inverse=True), self.factors, rows.shape[2:])


def build(spec, cfg, device, *, random=False, **dimensions):
    """Native uses the full ungrouped depth with only the inherited spatial pad."""
    factors = _layout(spec)
    model = base.build("HYBRID16", factors, cfg, device, random=random, **dimensions)
    if spec["init"] == "haar":
        model = HaarPacked(model.net, factors)
    model.projection_init = spec["init"]
    return model


def _projection(w, *, dim, mode, gain, generator):
    """Initialize only the noisy input or epsilon output projection, on CPU."""
    # Offsets have W_in/2 and W_out in EXP034. Their common mode in the
    # orthonormal basis therefore has W_in and 2 W_out, respectively.
    repeated = w / 2 if dim == 1 else w
    if mode == "distinct":
        u = torch.randn((4, *w.shape), dtype=torch.float32, device="cpu", generator=generator)
        u -= u.mean(dim=0)
        u *= gain * repeated.float().norm() * 2 / u.norm()
        return (repeated + u.to(w)).unbind(0)

    dc = 2 * repeated
    details = torch.randn((3, *w.shape), dtype=torch.float32, device="cpu", generator=generator)
    details *= (gain * dc.float().norm() / details.flatten(1).norm(dim=1)).view(3, 1, 1, 1, 1, 1)
    return (dc, *details.to(w).unbind(0))


def lift(state, spec):
    """Convert a transferred *native* 14-channel MSF state without mutating it."""
    factors = _layout(spec)
    mode = spec["init"]
    if mode in ("native", "repeat"):
        return base.lift(state, factors)
    stem, out = state["conv_in.weight"], state["conv_out.weight"]
    if stem.shape[1] != 14 or out.shape[0] != 4 or torch.count_nonzero(stem[:, 4:]):
        raise ValueError("Expected the native MSF stem with ten zero conditioning channels")
    opts = {"mode": mode, "gain": spec["gain"], "generator": torch.Generator(device="cpu").manual_seed(spec["seed"])}
    noisy = _projection(stem[:, :4], dim=1, **opts)
    eps = _projection(out, dim=0, **opts)
    result = dict(state)
    result["conv_in.weight"] = torch.cat([torch.cat((w, stem[:, 4:]), dim=1) for w in noisy], dim=1)
    result["conv_out.weight"] = torch.cat(eps, dim=0)
    bias = state["conv_out.bias"]
    # Preserve the same spatially constant bias on each decoded slice.
    if mode == "haar":
        result["conv_out.bias"] = torch.cat((2 * bias, bias.new_zeros(3 * bias.numel())))
    else:
        result["conv_out.bias"] = bias.repeat(4)
    return result


def _match(model, spec):
    if _layout(spec) != model.factors or model.projection_init != spec["init"]:
        raise ValueError("Different HYBRID16 input/output configuration")


def initialize(model, spec, cache_dir, sha):
    """Strict author transfer. Resume uses the sealed checkpoint loader instead."""
    _match(model, spec)
    if sha != wt.MSF_SHA256:
        raise ValueError("Unexpected MSF SHA")
    source = wt.fetch_sources(cache_dir)["unet"]
    if source.get("blocked") or source.get("transient") or not source.get("path"):
        raise RuntimeError(f"MSF weights unavailable: {source.get('reason')}")
    author = wt.load_author_checkpoint(source["path"], expected_sha256=sha)
    wt.load_strict(model.net, lift(wt.transfer_unet(author, 14), spec))


def optimizer(model, spec, plan):
    """Both weights and biases of conv_in and conv_out use the IO learning rate."""
    _match(model, spec)
    if not all(isfinite(v) and v > 0 for v in (spec["lr"], spec["io_lr"])):
        raise ValueError("Invalid learning rate")
    io = [*model.net.conv_in.parameters(), *model.net.conv_out.parameters()]
    projections = {id(p) for p in io}
    backbone = [p for p in model.parameters() if id(p) not in projections]
    kw = plan["optimizer"]
    return torch.optim.AdamW(
        [{"params": backbone, "lr": spec["lr"]}, {"params": io, "lr": spec["io_lr"]}],
        lr=spec["lr"], eps=kw["eps"], betas=tuple(kw["betas"]), weight_decay=kw["weight_decay"], foreach=False,
    )
