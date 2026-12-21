"""Run EXP041 with no flags, no JSON report and no implicit fallback to two subjects."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import k1r041_base as frozen
from .k1r041_data import digest, load_cases, log
from .k1r041_eval import background, final, live
from .k1r041_store import Store, sha
from .k1r041_train import train

CONFIG = "configs/experiments/EXP-2026-041.json"


class Bases:
    def __init__(self, repo, drive, store, cfg):
        self.repo, self.drive, self.store = repo, drive, store
        self.parent = frozen.k1_identity(repo, drive)
        self.seed = cfg["sample_seed"]
        self.model = None

    def __call__(self, case, geometry):
        key = digest([self.parent, self.seed, case.sha256, geometry.lock_sha256])
        name = f"background/{case.alias}"
        dest = self.store.find(name, key)
        if dest is not None:
            log(f"{case.alias} · dùng lại nền K1 đã xác minh")
        else:
            if self.model is None:
                self.model = frozen.load_k1(self.repo, self.drive)
            started = time.monotonic()
            base, coverage = frozen.generate(self.model, case, geometry, self.seed)
            log(f"{case.alias} · sinh nền xong sau {(time.monotonic() - started) / 60:.1f} phút")
            with self.store.work() as tmp:
                stage = Path(tmp)
                np.savez_compressed(stage / "base.npz", base=base, coverage=coverage,
                                    lock=geometry.lock_sha256, seed=self.seed,
                                    gpu=torch.cuda.get_device_name(0), weights=self.parent["weights_sha256"])
                dest = self.store.publish(name, key, stage)
        with np.load(dest / "base.npz", allow_pickle=False) as z:
            if (z["lock"].item() != geometry.lock_sha256 or z["seed"].item() != self.seed
                    or z["weights"].item() != self.parent["weights_sha256"]):
                raise ValueError("K1 base mismatch")
            if z["gpu"].item() != torch.cuda.get_device_name(0):
                log(f"{case.alias} · CROSS_DEVICE · nền tạo trên {z['gpu'].item()}")
            return z["base"], z["coverage"]


def run(repo, drive, local):
    if not torch.cuda.is_available():
        raise RuntimeError("Chọn GPU trong Colab trước khi chạy K1r.")
    cfg = json.loads((repo / CONFIG).read_text(encoding="utf-8"))
    if cfg["arm"] != "HYBRID16" or cfg["tag"] != "EXP-2026-041_K1r_HYBRID16_r1":
        raise ValueError("Unexpected experiment config")
    code = {p.name: sha(p) for p in sorted((repo / "rhuh_synthesis").glob("k1r041_*.py"))}
    store = Store(drive / "EXP-2026-041" / cfg["tag"], local, digest([cfg, code]))
    log(f"{cfg['tag']} · {cfg['pin'][:12]} · code {store.identity[:12]} · torch {torch.__version__}"
        f" · {torch.cuda.get_device_name(0)} · {store.remote}")
    log("K1 đóng băng (CFG 7.5 theo EXP017) → refiner HYBRID16 mới · h=0/1 · không CFG ở refiner")
    log("MSE residual + CE cân bằng + Tversky (FP 0.7 / FN 0.3) + tương phản + lượng rET · TRAIN")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    provider = Bases(repo, drive, store, cfg)
    folder = local / "previews"
    folder.mkdir(exist_ok=True)
    cases, targets, source = load_cases(drive, local, cfg, provider,
                                        on_background=lambda x, y: background(x, y, folder))
    del provider
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    log(f"Đã giải phóng K1 · bộ nhớ đang dùng {torch.cuda.memory_allocated()/2**30:.2f} GiB"
        f" · TRAIN {source[:12]}")

    def display_tiles(model, step):
        live(model, cases, targets, cfg, "cuda", step, folder)

    model, weights = train(cases, targets, store, source, cfg, "cuda", display_tiles)
    gc.collect()
    torch.cuda.empty_cache()
    log(f"Trọng số cuối {weights[:12]} · chuyển sang sinh và chấm đủ vùng F")
    final(model, cases, targets, cfg, "cuda", store, source, weights, folder)


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1], Path(sys.argv[1]), Path(sys.argv[2]))
