"""EXP034. No VAE/CLIP resident while fitting the denoiser."""

from __future__ import annotations

import math
import shutil
import time

import torch

from ..msf3d import training as TR
from ..msf3d import vae031_run as V
from ..msf3d.schedule import Schedule
from . import model as M
from . import state


def optimizer(model, plan):
    kw = plan["optimizer"]
    return torch.optim.AdamW(
        model.parameters(),
        lr=kw["lr"],
        eps=kw["eps"],
        betas=tuple(kw["betas"]),
        weight_decay=kw["weight_decay"],
        foreach=False,
    )


def dtype(device):
    return (
        torch.bfloat16
        if torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported()
        else None
    )


def examples(shapes, cross_dim=768):
    """Actual two-microbatch shape and noise streams; no patient data."""
    cases = {}
    for a, shape in shapes.items():
        zeros = torch.zeros(4, *shape)
        cases[a] = TR.TrainCase(
            a, zeros, zeros, zeros, zeros, torch.zeros(10, *shape), int(a == "P1")
        )
    texts = {
        k: torch.zeros(77, cross_dim)
        for k in ["empty", ("image", 1), ("label", 1), ("image", 0), ("label", 0)]
    }
    return cases, texts


def profile(cfg, plan, factors, arm, device="cuda"):
    torch.manual_seed(plan["seed"])
    before = M.memory()
    estimate = M.estimate(cfg, factors, bf16=dtype(device) is not None)
    print(
        arm,
        "grid",
        estimate["grid"],
        "estimate GiB",
        round(estimate["estimated_bytes"] / M.GIB, 2),
        "free GiB",
        round(before["free_bytes"] / M.GIB, 2),
        flush=True,
    )
    if estimate["estimated_bytes"] + M.guard(cfg, before["total_bytes"]) > before[
        "free_bytes"
    ] or (arm == "FULL16" and estimate["tokens"] > cfg["memory"]["full_token_limit"]):
        return {
            "ok": False,
            "reason": "planning limit",
            "estimate": estimate,
            "before": before,
        }
    torch.cuda.reset_peak_memory_stats()
    model = M.build(arm, factors, cfg, device, random=True)
    opt = optimizer(model, plan)
    cases, texts = examples(cfg["shapes"])
    n = cfg["profile_updates"]
    rows = TR.train_arm(
        model=model,
        optimizer=opt,
        plan={**plan, "updates": n},
        cases=cases,
        contexts=texts,
        schedule=Schedule(),
        scaling=0.18215,
        start_update=0,
        stop_update=n,
        device=device,
        seed=plan["seed"],
        autocast_dtype=dtype(device),
        synchronize=torch.cuda.synchronize,
    )
    peak = M.memory()
    return {
        "ok": M.fits(cfg, before, peak),
        "estimate": estimate,
        "before": before,
        "peak": peak,
        "seconds": [r["seconds"] for r in rows],
        "projected_train_h": rows[-1]["seconds"] * plan["updates"] / 3600,
    }


def structural(model, arm, device, dim=768):
    """Independent of sample content. Check cross-row gradients on the actual model."""
    model.eval()
    g = torch.Generator().manual_seed(2026)
    shape = [8 * n for n in model.factors]
    rows = torch.randn(2, 14, *shape, generator=g)
    if not torch.equal(
        M.unpack(M.pack(rows, model.factors), model.factors, shape), rows
    ):
        raise RuntimeError("Packing round trip failed")
    result = TR.cross_stream_gradient(
        model,
        rows.to(device),
        torch.tensor([3, 57], device=device),
        torch.randn(2, 77, dim, generator=g).to(device),
    )
    for key, v in result.items():
        cross = key in ("image_output_from_label_rows", "label_output_from_image_rows")
        if not math.isfinite(v) or (v == 0) != (cross and arm == "SELF16"):
            raise RuntimeError(f"Invalid cross stream response {arm}: {result}")
    print(arm, "structural gradients", result, flush=True)
    return result


def fit(
    model,
    arm,
    plan,
    cfg,
    cache,
    folder,
    identity,
    persist,
    device,
    init,
    *,
    cross_dim=768,
):
    """Resume a full step or a final checkpoint. Never run AdamW from final weights."""
    total = plan["updates"]
    opt = optimizer(model, plan)
    previous, final = state.load(folder, identity, model, opt, total)
    print(f"{arm} restored {len(previous)}/{total}, final={final}", flush=True)
    if not previous:
        init(model)
    if final:
        persist()
        return previous
    cases = {a: TR.TrainCase(**c) for a, c in cache["cases"].items()}
    if set(cases) != set(cfg["shapes"]) or any(
        list(c.image_mean.shape[1:]) != cfg["shapes"][a]
        or c.alias != a
        or c.h != int(a == "P1")
        for a, c in cases.items()
    ):
        raise ValueError("Cache grid or role differs from the P1/N1 lock")
    cuda = torch.device(device).type == "cuda"
    if cuda:
        size = sum(p.numel() for p in model.parameters()) * 12
        if shutil.disk_usage(folder).free < size * (1 if previous else 2) + (2 << 30):
            raise OSError("Insufficient local space for next atomic AdamW checkpoint")
    grad = structural(model, arm, device, cross_dim)
    start = time.monotonic()
    gpu = torch.cuda.get_device_name() if cuda else "cpu"
    V.put(
        folder / "sessions" / f"{time.time_ns()}.json",
        {
            "arm": arm,
            "start": len(previous),
            "gpu": gpu,
            "torch": str(torch.__version__),
            "precision": str(dtype(device)),
            "gradient": grad,
        },
    )
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def checkpoint(step, records):
        row = records[-1]
        row["gpu"] = gpu
        if step % cfg["log_every"] == 0 or len(records) == 1 or step == total:
            eta = (total - step) * (time.monotonic() - start) / len(records) / 60
            peak = M.memory()["peak_reserved_bytes"] / M.GIB if cuda else 0
            print(
                f"{arm} {step}/{total} loss {row['loss']:.6f} peak reserved {peak:.2f} GiB ETA {eta:.1f} min",
                flush=True,
            )
        remote = step % plan["checkpoint_every"] == 0 or step == total
        if remote or step % cfg["local_every"] == 0:
            print(arm, "checkpoint", step, "Drive" if remote else "local", flush=True)
            state.save(folder, identity, model, opt, previous + records, total)
            if remote:
                persist()

    rows = TR.train_arm(
        model=model,
        optimizer=opt,
        plan=plan,
        cases=cases,
        contexts=cache["contexts"],
        schedule=Schedule(),
        scaling=cache["scaling"],
        start_update=len(previous),
        stop_update=total,
        device=device,
        seed=plan["seed"],
        autocast_dtype=dtype(device),
        checkpoint=checkpoint,
        synchronize=torch.cuda.synchronize if cuda else None,
    )
    return previous + rows
