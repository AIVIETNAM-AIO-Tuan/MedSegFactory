"""Named random streams that do not depend on the device (card §5.6, §6.1, §8.3).

Every random draw of EXP-2026-029 (training timesteps, the two epsilon tensors, the two posterior draws, the prompt
dropout, the two initial sampling volumes) comes from a CPU ``torch.Generator`` whose seed is a SHA-256 of a tuple of
names, then moves to the compute device. So:

- the same draw is made on any GPU (A100, RTX PRO 6000) and after any resume: a run that changes GPU changes only the
  arithmetic, never the noise (CROSS_DEVICE is recorded, never blocking);
- two streams with the same numeric seed but different names are independent ("Tách RNG bằng tên luồng");
- FULL16 and SELF16 draw the same training noise because the arm is not part of the training names (card §8.2);
- a resumed run needs no saved RNG state: update ``u`` derives its draws from ``u``.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

ROOT = "EXP-2026-029"


def _key(parts):
    if not parts:
        raise ValueError("A stream needs at least one name")
    text = []
    for part in parts:
        if isinstance(part, bool) or not isinstance(part, (str, int)):
            raise TypeError(f"Stream names are str or int, got {type(part).__name__}")
        text.append(f"{type(part).__name__}:{part}")
    return "|".join([ROOT, *text])


def stream_seed(*parts):
    """A 63-bit seed from the stream's names (SHA-256 of the typed names)."""
    digest = hashlib.sha256(_key(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def generator(*parts):
    """A fresh CPU generator for the named stream."""
    g = torch.Generator(device="cpu")
    g.manual_seed(stream_seed(*parts))
    return g


def normal(shape, *parts, dtype=torch.float32):
    """Standard normal draws of ``shape`` on the CPU (always drawn in float32, then cast)."""
    return torch.randn(tuple(int(s) for s in shape), generator=generator(*parts), dtype=torch.float32).to(dtype)


def randint(low, high, size, *parts):
    """Integers uniform on ``[low, high)`` (int64, CPU)."""
    return torch.randint(int(low), int(high), (int(size),), generator=generator(*parts), dtype=torch.int64)


def uniform(size, *parts):
    """Floats uniform on ``[0, 1)`` (float64, CPU)."""
    return torch.rand((int(size),), generator=generator(*parts), dtype=torch.float64)


def tensor_sha256(tensor):
    """SHA-256 over dtype, shape and the bytes of a CPU contiguous copy (a stable identity for a stored draw)."""
    t = tensor.detach().to("cpu").contiguous()
    h = hashlib.sha256()
    h.update(str(t.dtype).encode())
    h.update(repr(tuple(t.shape)).encode())
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    h.update(t.numpy().tobytes())
    return h.hexdigest()


def array_sha256(array):
    """SHA-256 over dtype, shape and bytes of a numpy array (C order)."""
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(repr(tuple(a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()
