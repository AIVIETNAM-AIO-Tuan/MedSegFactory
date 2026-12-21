"""The R1 network: MSF 2D (strict load) → conv_in 4→34 → HYBRID16 → (training) non-reentrant checkpointing.

One call takes N pair-examples as ``[2N, 34, h, w]`` rows (all image rows, then all label rows; pair i = rows i, N+i),
one timestep per pair repeated on both rows, and the image / label CLIP context of each row; it returns ε [2N, 4, h, w]
in FP32. The UNet runs under BF16 autocast on CUDA (FP32 master weights); everything after it is FP32.
"""
from __future__ import annotations

import contextlib

import torch

from ..r12 import common as CM
from . import msf as M


def autocast(device):
    if str(device).startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


class R1Net:
    def __init__(self, unet, record=None):
        self.unet = unet
        self.hybrid = getattr(unet, "_r043_hybrid", None) or M.Hybrid16(unet)
        self.record = dict(record or {})

    def parameters(self):
        return self.unet.parameters()

    def train(self):
        self.unet.train()
        return self

    def eval(self):
        self.unet.eval()
        return self

    @property
    def training(self):
        return self.unet.training

    def __call__(self, rows, t, contexts, device):
        """rows [2N, 34, h, w]; t [N] int64; contexts [2N, 77, 768]."""
        n = rows.shape[0] // 2
        CM.require(rows.shape[0] == 2 * n and rows.shape[1] == M.CHANNELS and t.shape == (n,)
                   and contexts.shape[0] == 2 * n, "R1 call shapes differ")
        timesteps = torch.cat([t, t]).to(device)
        with autocast(device):
            out = M.run(self.unet, self.hybrid, rows.to(device), timesteps, contexts.to(device))
        out = out.float()
        CM.require(out.shape == (2 * n, 4, *rows.shape[-2:]), "R1 output shape differs")
        return out


def build(hf, device, cfg, *, say=print):
    """Load MSF strictly, widen conv_in, check the counts, run the source check, install HYBRID16 (Colab)."""
    unet, rec = M.load_msf_unet(hf, device, expected_sha256=cfg["parent"]["msf_sha256"])
    rec["source_check"] = source_check(unet, device)
    say(f"MSF nạp nghiêm ngặt · {rec['tensors']} tensor · {rec['attn3_tensors']} attn3 · {rec['parameters']:,} tham số"
        f" · kiểm nguồn SDPA so với mã gốc max |Δ| {rec['source_check']['max_abs']:.3g}")
    M.expand_input(unet, M.CHANNELS)
    counts = M.count_report(unet)
    CM.require(counts["parameters"] == int(cfg["model"]["parameters"]),
               f"R1 has {counts['parameters']} parameters, the card locks {cfg['model']['parameters']}")
    rec["expanded"] = counts
    net = R1Net(unet, rec)
    rec["hybrid"] = net.hybrid.record()
    return net, rec


@torch.no_grad()
def source_check(unet, device, seed=4300):
    """Card §3.1: the vendored attention and this module's SDPA on the SAME receptive field (all JCA whole-slice), before
    HYBRID16 is used. GPU numerical drift is recorded (CROSS_DEVICE policy), never a stop."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    channels = unet.conv_in.in_channels
    sample = torch.randn((2, channels, 64, 64), generator=gen).to(device)
    ctx = torch.randn((2, 77, 768), generator=gen).to(device)
    t = torch.tensor([501, 501], device=device)
    diff = M.equivalence_check(unet, sample, t, ctx)
    return {"max_abs": diff, "fixture": f"seeded N(0,1) rows 2×{channels}×64×64, t=501", "flag": diff > 1e-3}
