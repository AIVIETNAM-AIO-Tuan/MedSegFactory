"""EXP031 §3. Convert axial slices between the native 1 mm and 0.375 mm XY grids.

The Z axis (batch here) is untouched. Each triplet of native voxels covers
eight pixel centres, distributed 3, 2, 3. The centre-nearest pixels have
indices 1, 3, 6 (choose the lower coordinate at equal distance).
"""

import torch
import torch.nn.functional as F


def _geometry(hw):
    h, w = hw
    if min(h, w) < 1:
        raise ValueError(f"Invalid native shape {hw}")
    dy, dx = -h % 3, -w % 3
    pad = (dx // 2, dx - dx // 2, dy // 2, dy - dy // 2)
    return pad, ((h + dy) // 3 * 8, (w + dx) // 3 * 8)


def upsample(x: torch.Tensor, is_mask: bool) -> torch.Tensor:
    """BCHW encoded inputs. Background is -1 for both MRI and class-separated RGB."""
    if x.ndim != 4 or not x.is_floating_point():
        raise ValueError("Expected a floating [B,C,H,W] input")
    pad, size = _geometry(x.shape[-2:])
    src = F.pad(x, pad, value=-1) if any(pad) else x
    if is_mask:
        return F.interpolate(src, size=size, mode="nearest-exact")
    # align_corners=False samples pixel centres, extending the outermost padded
    # centre for the fractional part of the cell that lies beyond it.
    return F.interpolate(src, size=size, mode="bilinear", align_corners=False)


def spread_weights(w: torch.Tensor) -> torch.Tensor:
    """Split each BHW native weight equally over its own 4, 6 or 9 HR pixels."""
    if w.ndim != 3 or not w.is_floating_point():
        raise ValueError("Expected floating [B,H,W] weights")
    pad, size = _geometry(w.shape[-2:])
    src = F.pad(w, pad, value=0) if any(pad) else w

    def counts(n):
        return 3 - (torch.arange(n, device=w.device) % 3 == 1).to(w.dtype)

    mass = src / (counts(src.shape[-2])[:, None] * counts(src.shape[-1]))
    return F.interpolate(mass[:, None], size=size, mode="nearest-exact")[:, 0]


def _check(x, hw):
    pad, expected = _geometry(hw)
    if x.ndim != 3 or tuple(x.shape[-2:]) != expected:
        raise ValueError(f"Expected [B,{expected[0]},{expected[1]}] for native {hw}")
    y, x0 = pad[2], pad[0]
    return (slice(None), slice(y, y + hw[0]), slice(x0, x0 + hw[1]))


def _collapse(x, dim, op):
    # Separable reductions avoid a large index grid and floating atomic adds.
    blocks = x.movedim(dim, -1).unflatten(-1, (-1, 8))
    if op == "nearest":
        parts = [blocks[..., i] for i in (1, 3, 6)]
    else:
        chunks = blocks.split((3, 2, 3), dim=-1)
        if op == "mean":
            parts = [v.mean(-1) for v in chunks]
        else:
            parts = [v.sum(-1, dtype=x.dtype) for v in chunks]
    return torch.stack(parts, -1).flatten(-2).movedim(-1, dim)


def _back(x, op, crop):
    return _collapse(_collapse(x, -1, op), -2, op)[crop]


def image_back(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """Average the decoded BHW MRI pixels belonging to each native voxel."""
    crop = _check(x, hw)
    if not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError("Expected finite floating MRI pixels")
    return _back(x, "mean", crop)


def ids_back(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """Vote over decoded IDs per voxel, matching representation.crop_back ties.

    Prefer the centre-nearest sample when its ID shares the largest count.
    Otherwise pick the smallest ID among those sharing the largest count.
    """
    crop = _check(x, hw)
    if x.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("Expected integer IDs")
    if not ((x >= 0) & (x <= 3)).all():
        raise ValueError("Expected IDs 0..3")
    counts = torch.stack([_back((x == k).to(torch.uint8), "sum", crop) for k in range(4)], -1)
    top, mode = counts.max(-1)
    nearest = _back(x, "nearest", crop).long()
    ties = counts.gather(-1, nearest.unsqueeze(-1)).squeeze(-1) == top
    return torch.where(ties, nearest, mode).to(x.dtype)
