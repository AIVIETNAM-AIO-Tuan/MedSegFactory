"""EXP-2026-019 Track C, R-dec: a small learned decoder from K1's mask latents to four-class labels at 512 px.

Locked before the run (card Track C table; details the card leaves open are fixed here and reported):

- Input: R0's mask latents ``[N, 4, 64, 64]`` (VAE posterior mean times the scaling factor of the binary
  class-separated code on K1's 192 mm working grid), exactly what K1 trains on and samples.
- Architecture: 3x3 conv 4 -> 128 at 64 px, then three x2 blocks (3x3 conv to 4 x width, pixel shuffle, GroupNorm,
  SiLU, 3x3 conv, GroupNorm, SiLU; widths 64, 32, 32), then a 1x1 head to 4 logits at 512 px. Pixel shuffle is a
  reshape, so the up-sampling has no non-deterministic backward kernel.
- Loss: cross-entropy over the 4 classes plus the class-balanced soft Dice (each foreground class present in the
  batch weighs the same; ``1 - Dice`` averaged over them).
- Optimisation: AdamW, learning rate 1e-3, weight decay 1e-4, constant, 3,000 steps, batch 16, fp32, seed 2026.
- Slices: K1's own sampler (``training.SliceSampler``: patient, then the rET or non-rET pool with probability 0.5,
  then a slice) over every slice of the 24 accepted TRAIN cases, so the decoder sees K1's training exposure.
- Targets: the expert label (ID 2, ID 3) plus ID 1 where K1's soft cavity ``p >= 0.5`` on the working grid (``p``
  from K1's bundle, as the card says; a weak, rule-derived label; ``p`` is 0 on labelled pixels).
- Inference: the arg-max class (``torch.argmax``: an exact tie goes to the lower class index).
"""

import itertools
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CLASSES = 4


class MaskDecoder(nn.Module):
    """Mask latent ``[B, 4, 64, 64]`` -> class logits ``[B, 4, 512, 512]``."""

    def __init__(self, latent_channels=4, widths=(128, 64, 32, 32), classes=CLASSES, groups=8):
        super().__init__()
        if len(widths) != 4:
            raise ValueError("Three x2 blocks need four widths")
        self.stem = nn.Sequential(nn.Conv2d(latent_channels, widths[0], 3, padding=1),
                                  nn.GroupNorm(groups, widths[0]), nn.SiLU())
        blocks = []
        for cin, cout in itertools.pairwise(widths):
            blocks.append(nn.Sequential(
                nn.Conv2d(cin, 4 * cout, 3, padding=1), nn.PixelShuffle(2), nn.GroupNorm(groups, cout), nn.SiLU(),
                nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(groups, cout), nn.SiLU()))
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Conv2d(widths[-1], classes, 1)

    def forward(self, latents):
        return self.head(self.blocks(self.stem(latents)))


def decoder_loss(logits, target, classes=CLASSES, eps=1e-6):
    """``(loss, parts)``: cross-entropy plus the class-balanced soft Dice over the foreground classes present."""
    ce = F.cross_entropy(logits, target)
    probabilities = logits.softmax(dim=1)
    one_hot = F.one_hot(target, classes).permute(0, 3, 1, 2).to(probabilities.dtype)
    present = one_hot[:, 1:].sum(dim=(0, 2, 3)) > 0
    if bool(present.any()):
        inter = (probabilities[:, 1:] * one_hot[:, 1:]).sum(dim=(0, 2, 3))
        size = probabilities[:, 1:].sum(dim=(0, 2, 3)) + one_hot[:, 1:].sum(dim=(0, 2, 3))
        dice = (2.0 * inter + eps) / (size + eps)
        dice_loss = (1.0 - dice[present]).mean()
    else:
        dice_loss = logits.sum() * 0.0
    return ce + dice_loss, {"ce": float(ce.detach()), "dice": float(dice_loss.detach()),
                            "classes_present": int(present.sum())}


def train_decoder(latents, targets, sampler, *, steps, batch, lr, weight_decay, seed, device, log_every=100,
                  widths=(128, 64, 32, 32), say=print):
    """Train a ``MaskDecoder``; returns ``(model, log)``.

    ``latents``: ``{case: float tensor [Z, 4, 64, 64]}``; ``targets``: ``{case: uint8 array [Z, 512, 512]}`` with
    classes 0-3; ``sampler``: an object whose ``batch(n)`` returns ``[(case, slice, pool), ...]`` (K1's
    ``SliceSampler``). A non-finite loss stops training (the card's stop rule: that unit failed).
    """
    torch.manual_seed(int(seed))
    model = MaskDecoder(widths=tuple(widths)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    log, window = [], []
    for step in range(1, int(steps) + 1):
        draws = sampler.batch(int(batch))
        z = torch.stack([latents[case][index] for case, index, _ in draws]).to(device=device, dtype=torch.float32)
        y = torch.from_numpy(np.stack([np.asarray(targets[case][index]) for case, index, _ in draws])
                             .astype(np.int64)).to(device)
        loss, parts = decoder_loss(model(z), y)
        if not math.isfinite(float(loss.detach())):
            raise FloatingPointError(f"R-dec: non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        window.append({"loss": float(loss.detach()), **parts, "rET_draws": sum(1 for _, _, p in draws if p == "positive")})
        if step % int(log_every) == 0 or step == int(steps):
            entry = {"step": step, "loss": float(np.mean([w["loss"] for w in window])),
                     "ce": float(np.mean([w["ce"] for w in window])), "dice": float(np.mean([w["dice"] for w in window])),
                     "rET_draws": int(sum(w["rET_draws"] for w in window)), "draws": len(window) * int(batch)}
            log.append(entry)
            window = []
            if step % (int(log_every) * 10) == 0 or step == int(steps):
                say(f"R-dec step {step}: loss {entry['loss']:.4f} (CE {entry['ce']:.4f}, Dice {entry['dice']:.4f})")
    return model, log


def decode_latents(model, latents, *, batch=16, device="cpu"):
    """``[N, 4, 64, 64]`` latents -> ``[N, 512, 512]`` uint8 classes (arg-max). Non-finite logits raise."""
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, len(latents), batch):
            z = torch.as_tensor(latents[start : start + batch]).to(device=device, dtype=torch.float32)
            logits = model(z)
            if not bool(torch.isfinite(logits).all()):
                raise FloatingPointError("R-dec: non-finite logits")
            parts.append(logits.argmax(dim=1).to(torch.uint8).cpu().numpy())
    if not parts:
        return np.zeros((0, 512, 512), np.uint8)
    return np.concatenate(parts)


def state_sha256(model):
    """SHA-256 over the state dict's names, dtypes, shapes and bytes (CPU, sorted by name)."""
    import hashlib

    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{name}|{value.dtype}|{tuple(value.shape)}|".encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()
