"""One mixed TRAIN pair per update. Stateless noise and deterministic tile draws support resume."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .joint_pixel3d import cosine_schedule
from .k1_joint_refine_model import mask_target, residual_target, scaffold_onehot
from .k1r041_data import cut, digest, log, schedule
from .k1r041_model import build_model, training_loss
from .k1r041_store import sha


def batch(cases, targets, pair, tile, device):
    rows = []
    for a, index in pair:
        x, y = cases[a], targets[a]
        sl = cut(x.tiles[index], tile)
        valid, edit = y.valid[sl], x.edit[sl]
        r = residual_target(y.post[sl], x.base[sl], edit, valid)
        labels = mask_target(y.label[sl], y.soft[sl], valid)
        background = scaffold_onehot(np.zeros(tile, dtype=np.uint8))
        rows.append((x.channels(sl), np.asarray([y.h], np.float32), r, labels, valid, edit, background))
    return [torch.from_numpy(np.stack(values)).to(device) for values in zip(*rows)]


def _checkpoint(store, run, model, optimizer, step, draws_hash, device, cfg):
    with store.work() as folder:
        root = Path(folder)
        torch.save({"step": step, "run": run, "draws": draws_hash, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "gpu": _hardware(device), "config": cfg,
                        "torch_version": str(torch.__version__)}, root / "weights.pt")
        dest = store.publish(f"checkpoints/{step:06d}", run, root)
        return dest / "weights.pt"


def _hardware(device):
    return torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else "CPU"


def _update(model, optimizer, args, step, cfg, device, table):
    noise_gen = torch.Generator().manual_seed(cfg["seed"] * 100000 + step)
    t = torch.randint(cfg["timesteps"], (len(args[0]),), generator=noise_gen).to(device)
    noise = torch.randn((len(t), 5, *cfg["tile"]), generator=noise_gen).to(device)
    optimizer.zero_grad(set_to_none=True)
    out = training_loss(model, *args, alphas=table, timesteps=t, noise=noise, cfg=cfg["loss"])
    out["loss"].backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    return {k: float(v.detach()) for k, v in out.items()} | {"grad": float(norm)}


def _progress(step, cfg, recent, count, started, device, pair):
    means = {k: np.mean([r[k] for r in recent]) for k in recent[0]}
    n = sum(r["contrast_count"] for r in recent)
    diff = sum(r["contrast"] * r["contrast_count"] for r in recent) / n if n else None
    contrast = f"{diff:.5f}" if diff is not None else "NA"
    sec = (time.monotonic() - started) / count
    mem = ""
    if torch.device(device).type == "cuda":
        mem = (f" · VRAM đỉnh dùng/giữ {torch.cuda.max_memory_allocated(device) / 2**30:.2f}/"
               f"{torch.cuda.max_memory_reserved(device) / 2**30:.2f} GiB")
    log(f"{step}/{cfg['updates']} {pair[0][0]}+{pair[1][0]} · TB {len(recent)} · loss {means['loss']:.5f}"
        f" · MSE r0 {means['residual_mse']:.5f} · CE cân bằng {means['balanced_ce']:.5f}"
        f" · Tversky loss {means['tversky']:.5f} · tương phản {contrast} (n={int(n)})"
        f" · lượng rET {means['mass']:.5f} · |grad| {means['grad']:.2f}"
        f" · {sec:.2f} s/bước · còn ~{(cfg['updates'] - step) * sec / 60:.1f} phút học, chưa tính sinh{mem}")


def train(cases, targets, store, source, cfg, device, on_preview):
    plan = schedule(cases, targets, cfg)
    draws = digest(plan)
    run = digest([store.identity, source, draws])
    totals = {a: 0 for a in cases}
    ret_hits = 0
    for pair in plan:
        for a, idx in pair:
            totals[a] += 1
            ret_hits += int(idx in targets[a].ret_tiles)
    log(f"Lịch {len(totals)} ca · {min(totals.values())}–{max(totals.values())} lượt/người"
        f" · {ret_hits} tile có rET · {draws[:12]}")
    step, path = store.latest(run)
    model = build_model(seed=cfg["seed"], width=cfg["width"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if path:
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if (saved["step"] != step or saved["run"] != run or saved["draws"] != draws
                or saved["config"] != cfg or not 0 < step <= cfg["updates"]):
            raise ValueError("Wrong EXP041 checkpoint")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        if saved["gpu"] != _hardware(device):
            log(f"CROSS_DEVICE · {saved['gpu']} → {_hardware(device)}")
        del saved
        if step in cfg["preview_steps"] and step < len(plan):
            on_preview(model.eval(), step)
        log(f"Đã nạp mô hình và AdamW · {step}/{cfg['updates']} · {sha(path)[:12]}")
    else:
        log(f"Refiner mới · {sum(p.numel() for p in model.parameters()):,} tham số · {len(plan)} bước")
    table = cosine_schedule(cfg["timesteps"], device=device)
    recent = []
    started, count = time.monotonic(), 0
    for i in range(step + 1, len(plan) + 1):
        pair = plan[i - 1]
        model.train()
        args = batch(cases, targets, pair, tuple(cfg["tile"]), device)
        recent.append(_update(model, optimizer, args, i, cfg, device, table))
        count += 1
        if i == step + 1 or i % cfg["log_every"] == 0 or i == len(plan):
            _progress(i, cfg, recent, count, started, device, pair)
            recent.clear()
        if i % cfg["save_every"] == 0 or i in cfg["preview_steps"] or i == len(plan):
            path = _checkpoint(store, run, model, optimizer, i, draws, device, cfg)
            if i in cfg["preview_steps"]:
                on_preview(model.eval(), i)
            started, count = time.monotonic(), 0
    # Always evaluate exactly the sealed final model, including after a resume.
    return model.eval(), sha(path)
