"""EXP031 slice-wise VAE. One call sees exactly one person and one RGB row.

D2 and HR apply the same 2D VAE independently on axial slices. Z3 adds a
zero-initialized three-slice residual to the posterior mean, before sampling.
The posterior is unscaled. There is no path between the image and mask rows.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .vae031_grid import ids_back, image_back, upsample


def _row_shape(x: torch.Tensor) -> tuple[int, int, int]:
    if (x.ndim != 5 or x.shape[:2] != (1, 3) or not x.is_floating_point()
            or min(x.shape[2:]) < 1):
        raise ValueError("Expected one floating [1,3,Z,Y,X] row")
    return tuple(x.shape[2:])


def _read_rgb(raw: torch.Tensor, is_mask: bool) -> torch.Tensor:
    """On-device equivalent of msf3d.codec, including clipping *before* tie breaking."""
    unit = (raw.double() / 2 + 0.5).clamp_(0, 1)
    if not is_mask:
        return unit.mean(dim=1).float()
    peak, index = unit.flip(1).max(dim=1)
    return torch.where(peak > 0.5, 3 - index, 0).to(torch.uint8)


class SliceVAE(nn.Module):
    """Wrap a diffusers AutoencoderKL with four latent channels, one instance per arm."""

    def __init__(self, vae2d: nn.Module, kind: str):
        super().__init__()
        if kind not in ("D2", "HR", "Z3"):
            raise ValueError(f"Unknown EXP031 kind {kind!r}")
        self.kind = kind
        self.vae = vae2d
        self.zconv = None
        if kind == "Z3":
            # Keep the paired sampling stream unchanged by this zero-initialized module.
            with torch.random.fork_rng(devices=[]):
                self.zconv = nn.Conv3d(4, 4, (3, 1, 1), bias=False, device="cpu")
            nn.init.zeros_(self.zconv.weight)
            ref = next(vae2d.parameters(), None)
            if ref is not None:
                self.zconv.to(ref)

    def moments(self, x: torch.Tensor, start: int, stop: int,
                is_mask: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return [stop-start,4,h,w] moments. Only Z3 uses a halo, replicated at volume edges."""
        depth, _, _ = _row_shape(x)
        if not 0 <= start < stop <= depth:
            raise ValueError(f"Invalid core [{start}, {stop}) for depth {depth}")
        halo = int(self.zconv is not None)
        # Encode each available slice once. Never detach a halo from the encoder graph.
        batch = x[0, :, max(0, start - halo):stop + halo].movedim(0, 1).contiguous()
        if self.kind == "HR":
            batch = upsample(batch, is_mask)
        posterior = self.vae.encode(batch).latent_dist
        mu, logvar = posterior.mean, posterior.logvar
        if (mu.ndim != 4 or mu.shape[:2] != (len(batch), 4) or logvar.shape != mu.shape):
            raise ValueError("Expected [B,4,h,w] mean and log variance")
        if self.zconv is not None:
            offset = int(start > 0)
            core = slice(offset, offset + stop - start)
            # At a chunk boundary use the actual neighbour. Duplicate only at the
            # physical ends, including both ends for a one-slice volume.
            padded = torch.cat((mu[:1] if start == 0 else mu[:0], mu,
                                mu[-1:] if stop == depth else mu[:0]), dim=0)
            residual = self.zconv(padded.movedim(0, 1).unsqueeze(0))
            mu = mu[core] + residual[0].movedim(1, 0)
            logvar = logvar[core]
        return mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Unclipped [B,3,H,W] for the reconstruction loss on the active grid."""
        return self.vae.decode(z).sample

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor, *, is_mask: bool, chunk: int,
                    xi: torch.Tensor | None = None) -> np.ndarray:
        """Native [Z,Y,X]. Use the mean unless caller supplies one complete [Z,4,h,w] noise field."""
        depth, height, width = _row_shape(x)
        if not isinstance(chunk, int) or chunk < 1:
            raise ValueError("Expected a positive slice chunk")
        if xi is not None and (xi.ndim != 4 or xi.shape[:2] != (depth, 4) or not xi.is_floating_point()):
            raise ValueError("Expected floating xi [Z,4,h,w]")
        result = np.empty((depth, height, width), dtype=np.uint8 if is_mask else np.float32)
        for start in range(0, depth, chunk):
            stop = min(start + chunk, depth)
            mu, logvar = self.moments(x, start, stop, is_mask)
            z = mu
            if xi is not None:
                noise = xi[start:stop]
                if noise.shape != mu.shape:
                    raise ValueError(f"xi grid {noise.shape} does not match moments {mu.shape}")
                z = mu.float() + (0.5 * logvar.float()).exp() * noise.to(mu.device, torch.float32)
            raw = self.decode(z)
            if raw.ndim != 4 or raw.shape[:2] != (stop - start, 3):
                raise ValueError("Expected [B,3,H,W] decoder output")
            if not torch.isfinite(raw).all():
                raise FloatingPointError(f"Nonfinite decoder output at Z [{start},{stop})")
            values = _read_rgb(raw, is_mask)
            if self.kind == "HR":
                restore = ids_back if is_mask else image_back
                values = restore(values, (height, width))
            if values.shape != (stop - start, height, width):
                raise ValueError(f"Decoded {values.shape} instead of {(stop - start, height, width)}")
            result[start:stop] = values.cpu().numpy()
        return result
