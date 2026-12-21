"""R2 direct 3D UNet (card EXP044 §3.3), inspired by Çiçek et al. 2016; regresses a real residual r on a tile.

Widths 16/32/64/128. Each level: two Conv3d 3^3 (stride 1, padding 1, bias=False), each followed by GroupNorm(8,
affine) and SiLU. Down: MaxPool3d 2^3 stride 2. Up: trilinear (align_corners=False) to the exact skip size, concat
[upsampled, skip] (order is an implementation choice; it does not change the parameter count), two convs, outputs
64/32/16. Head: Conv3d 1^3 16->1 with bias; head weight and bias start at 0 so r = 0 and B_raw = P at step 0.
Kaiming normal (fan_in, ReLU gain) for every other conv, GroupNorm weight 1 / bias 0. 1,461,585 parameters.
No dropout. Input [N, 4, D, H, W] = [P, K0, A, beta]; output [N, 1, D, H, W] = r.
``checkpointing`` (off by default) recomputes each double-conv block in backward (non-reentrant activation
checkpointing): the last memory fallback of the runtime contract §3.5, numerically the same model.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

PARAMETERS = 1461585


class _Double(nn.Sequential):
    def __init__(self, cin, cout, groups):
        super().__init__(nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(groups, cout), nn.SiLU(),
                         nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(groups, cout), nn.SiLU())


class UNet3D(nn.Module):
    def __init__(self, in_channels=4, widths=(16, 32, 64, 128), groups=8, out_channels=1):
        super().__init__()
        widths = tuple(int(w) for w in widths)
        self.widths = widths
        self.down = nn.ModuleList()
        cin = in_channels
        for w in widths:
            self.down.append(_Double(cin, w, groups))
            cin = w
        self.pool = nn.MaxPool3d(2, stride=2)
        self.up = nn.ModuleList()
        for skip in reversed(widths[:-1]):
            self.up.append(_Double(cin + skip, skip, groups))
            cin = skip
        self.head = nn.Conv3d(cin, out_channels, 1, bias=True)
        self.checkpointing = False
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d) and m is not self.head:
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            elif isinstance(m, nn.GroupNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def _block(self, block, x):
        if self.checkpointing and torch.is_grad_enabled():
            return checkpoint(block, x, use_reentrant=False)
        return block(x)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.down):
            x = self._block(block, x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = self.pool(x)
        for block, skip in zip(self.up, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = self._block(block, torch.cat([x, skip], dim=1))
        return self.head(x)


def build(cfg_unet=None, *, widths=None):
    """The locked UNet (``widths`` is a test-only override; the parameter check applies to the locked widths)."""
    cfg_unet = cfg_unet or {"widths": [16, 32, 64, 128], "groups": 8, "in_channels": 4, "out_channels": 1,
                            "parameters": PARAMETERS}
    w = tuple(widths or cfg_unet["widths"])
    model = UNet3D(cfg_unet["in_channels"], w, cfg_unet["groups"], cfg_unet["out_channels"])
    if widths is None:
        n = count(model)
        if n != int(cfg_unet["parameters"]):
            raise RuntimeError(f"R2 UNet has {n} parameters, locked {cfg_unet['parameters']}")
    return model


def count(model):
    return int(sum(p.numel() for p in model.parameters()))
