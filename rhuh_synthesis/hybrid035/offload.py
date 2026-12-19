"""Bounded, lossless offload of saved paired feature maps for the native retry."""

from __future__ import annotations

import weakref
from contextlib import contextmanager
from pathlib import Path

import torch

GIB = 1 << 30


def available_ram():
    """Colab Linux. Respect the container limit as well as host availability."""
    info = Path("/proc/meminfo")
    if not info.is_file():
        return 0
    value = next((int(line.split()[1]) * 1024 for line in info.read_text().splitlines()
                  if line.startswith("MemAvailable:")), 0)
    for root, limit, used in (("/sys/fs/cgroup", "memory.max", "memory.current"),
                              ("/sys/fs/cgroup/memory", "memory.limit_in_bytes", "memory.usage_in_bytes")):
        cap, current = Path(root) / limit, Path(root) / used
        if cap.is_file() and current.is_file():
            raw = cap.read_text().strip()
            if raw.isdigit():
                value = min(value, int(raw) - int(current.read_text()))
    return max(0, value)


class Features:
    def __init__(self, cfg):
        self.reserve = cfg["ram_guard_gib"] * GIB
        self.limit = cfg["native_max_offload_gib"] * GIB
        self.minimum = cfg["offload_min_mib"] << 20
        self.live = self.peak = 0

    def release(self, size):
        self.live -= size

    def save(self, tensor):
        x = tensor.detach()
        size = x.numel() * x.element_size()
        if (x.is_cuda and x.ndim == 5 and x.shape[0] == 2 and self.minimum <= size
                and self.live + size <= self.limit and available_ram() >= self.reserve + size):
            cpu = x.to("cpu", memory_format=torch.preserve_format)
            self.live += size
            self.peak = max(self.peak, self.live)
            weakref.finalize(cpu, self.release, size)
            return x.device, cpu
        return x

    @staticmethod
    def restore(saved):
        return saved[1].to(saved[0]) if isinstance(saved, tuple) else saved


@contextmanager
def staging(cfg, enabled):
    features = Features(cfg)
    if enabled:
        print("Native · giữ đủ lưới, chuyển activation lớn sang RAM khi còn chỗ", flush=True)
        with torch.autograd.graph.saved_tensors_hooks(features.save, features.restore):
            yield features
    else:
        yield features
