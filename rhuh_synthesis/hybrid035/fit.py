"""EXP035. Keep the r1 fit loop and add fixed probes on the native latent grid."""

from __future__ import annotations

import math
import shutil
import time
from contextlib import nullcontext

import torch

from ..diagnostics034 import measure
from ..hybrid034 import model as memory
from ..hybrid034 import state
from ..hybrid034 import train as base
from ..msf3d import training as tr
from ..msf3d import vae031_run as V
from ..msf3d.schedule import Schedule
from . import model as architecture

STREAMS = ("image", "label")


def profile(spec, cfg, plan, device="cuda", **dims):
    """Two full optimizer updates. The first allocates AdamW moments, the next keeps them resident."""
    cuda = torch.device(device).type == "cuda"
    dtype = base.dtype(device)
    torch.manual_seed(plan["seed"])
    estimate = memory.estimate(cfg, spec["factors"], bf16=dtype is not None) if cuda else None
    before = memory.memory() if cuda else None
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        print(
            f"Profile {spec['factors']} grid {estimate['grid']} · estimated "
            f"{estimate['estimated_bytes'] / memory.GIB:.2f} GiB · free "
            f"{before['free_bytes'] / memory.GIB:.2f} GiB · measuring full steps",
            flush=True,
        )
    n = cfg["profile_updates"]
    if n < 2:
        raise ValueError("Need at least two AdamW updates to measure the peak")
    model = architecture.build(spec, cfg, device, random=True, **dims)
    opt = architecture.optimizer(model, spec, plan)
    cases, texts = base.examples(cfg["shapes"], dims.get("cross_dim", 768))
    rows = tr.train_arm(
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
        autocast_dtype=dtype,
        synchronize=torch.cuda.synchronize if cuda else None,
    )
    peak = memory.memory() if cuda else None
    ok = not cuda or memory.fits(cfg, before, peak)
    if cuda:
        print(
            f"Measured · peak reserved {peak['peak_reserved_bytes'] / memory.GIB:.2f} GiB"
            f" · allocated {peak['peak_allocated_bytes'] / memory.GIB:.2f} GiB · headroom ok={ok}",
            flush=True,
        )
    return {
        "ok": ok,
        "reason": None if ok else "insufficient measured VRAM headroom",
        "estimate": estimate,
        "before": before,
        "peak": peak,
        "seconds": [r["seconds"] for r in rows],
        "projected_train_h": rows[-1]["seconds"] * plan["updates"] / 3600,
    }


def _case_probe(model, case, cache, cfg, device, schedule):
    """Match D1 cfg1, with the same posterior sample and epsilon across all timesteps."""
    scaling = cache["scaling"]
    measure._check(case, scaling)
    draw = tr.draws(cfg["probe_seed"], 1, case)
    eps = torch.cat([draw["eps_" + k] for k in STREAMS]).to(device)
    clean = torch.cat([
        tr.latent_sample(
            getattr(case, k + "_mean").to(device),
            getattr(case, k + "_logvar").to(device),
            draw["xi_" + k].to(device),
            scaling,
        )
        for k in STREAMS
    ])
    cond = case.condition.to(device)
    mass = cond[8].sum()
    weights = cond[8] / mass if mass > 0 else None
    context = tr.contexts_of(cache["contexts"], case.h, False, False).to(device)
    if not torch.isfinite(context).all() or not torch.isfinite(clean).all():
        raise FloatingPointError(f"{case.alias} invalid D1 inputs")
    dtype = base.dtype(device)
    # Store unmodified draw metadata for matching the D1 hash. Prompt dropout
    # and the random t field are deliberately unused in a fixed CFG1 probe.
    out = {"draws": tr.draws_record(draw)}
    for t in cfg["probe_t"]:
        ts = torch.full((2,), t, dtype=torch.long, device=device)
        noisy = schedule.add_noise(clean, eps, ts)
        rows = tr.rows_of(noisy[:1], noisy[1:], cond)
        autocast = torch.autocast(torch.device(device).type, dtype=dtype) if dtype else nullcontext()
        with autocast:
            pred = model(rows, ts, context).float()
        if pred.shape != eps.shape:
            raise ValueError("Probe output must match the original latent grid")
        x0 = schedule.x0_of(noisy, pred, t)
        metrics = {}
        for i, stream in enumerate(STREAMS):
            row = measure._errors(pred[i], eps[i], pred[i], measure._components(eps[i]), weights)
            # No spatial ablation in this probe.
            del row["change_rms"], row["F_change_rms"]
            row.update(
                mean_gain=1 - row["mean_rel"],
                delta_gain=1 - row["delta_rel"],
                x0_rms=float(x0[i].square().mean().sqrt()),
                target_rms=float(clean[i].square().mean().sqrt()),
            )
            if any(v is not None and not math.isfinite(v) for v in row.values()):
                raise FloatingPointError(f"{case.alias} non-finite D1 at t={t}")
            metrics[stream] = row
        out[str(t)] = metrics
        print(
            f"  D1 {case.alias} t={t} · " + " | ".join(
                f"{k} common {r['mean_gain']:.2%} delta {r['delta_gain']:.2%}"
                f" x0 RMS {r['x0_rms']:.3f}/{r['target_rms']:.3f}" for k, r in metrics.items()
            ),
            flush=True,
        )
    return out


@torch.inference_mode()
def probe(model, cases, cache, cfg, device):
    training = model.training
    model.eval()
    try:
        schedule = Schedule()
        return {a: _case_probe(model, c, cache, cfg, device, schedule) for a, c in cases.items()}
    finally:
        model.train(training)


def _group_config(opt):
    """AdamW.load_state_dict replaces group settings even if parameter names still match."""
    return [{k: g[k] for k in ("lr", "betas", "eps", "weight_decay")} for g in opt.param_groups]


def fit(model, arm, spec, plan, cfg, cache, folder, identity, persist, device, init, *, cross_dim=768):
    total = plan["updates"]
    opt = architecture.optimizer(model, spec, plan)
    expected = _group_config(opt)
    previous, final = state.load(folder, identity, model, opt, total)
    if expected != _group_config(opt):
        raise V.R.IntegrityError("EXP035 restored AdamW groups differ from the locked LR or settings")
    print(f"{arm} restored {len(previous)}/{total}, final={final}, LR={[g['lr'] for g in expected]}", flush=True)
    if final:
        persist()
        return previous
    cases = {a: tr.TrainCase(**c) for a, c in cache["cases"].items()}
    if set(cases) != {"P1", "N1"} or any(
        list(c.latent_shape) != cfg["shapes"][a] or c.alias != a or c.h != int(a == "P1")
        for a, c in cases.items()
    ):
        raise ValueError("Cache grid or role differs from the P1/N1 lock")
    if not previous:
        init(model)
    cuda = torch.device(device).type == "cuda"
    if cuda:
        size = sum(p.numel() for p in model.parameters()) * 12
        if shutil.disk_usage(folder).free < size * (1 if previous else 2) + (2 << 30):
            raise OSError("Insufficient local space for next atomic AdamW checkpoint")
    offload = bool(cfg.get("offload", False))
    print(f"{arm} · factors {spec['factors']} · init {spec['init']} · offload {offload} · "
          f"D1 every {cfg['probe_every']} steps at t={cfg['probe_t']}", flush=True)
    grad = base.structural(model, "HYBRID16", device, cross_dim)
    start = time.monotonic()
    gpu = torch.cuda.get_device_name() if cuda else "cpu"
    V.put(
        folder / "sessions" / f"{time.time_ns()}.json",
        {"arm": arm, "start": len(previous), "gpu": gpu, "torch": str(torch.__version__),
         "precision": str(base.dtype(device)), "gradient": grad, "groups": expected, "offload": offload},
    )
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def checkpoint(step, records):
        row = records[-1]
        row["gpu"] = gpu
        row["offload"] = offload
        remote = step % plan["checkpoint_every"] == 0 or step == total
        save = remote or step % cfg["local_every"] == 0
        diagnose = step % cfg["probe_every"] == 0 or step == total
        if save or diagnose:
            opt.zero_grad(set_to_none=True)
        if diagnose:
            print(f"{arm} {step}/{total} · D1 on fixed noise", flush=True)
            row["d1"] = probe(model, cases, cache, cfg, device)
        peak = torch.cuda.max_memory_reserved() / memory.GIB if cuda else 0
        row["peak_reserved_gib"] = peak
        if step % cfg["log_every"] == 0 or len(records) == 1 or step == total:
            eta = (total - step) * (time.monotonic() - start) / len(records) / 60
            print(f"{arm} {step}/{total} loss {row['loss']:.6f} peak reserved {peak:.2f} GiB ETA {eta:.1f} min",
                  flush=True)
        if save:
            print(arm, "checkpoint", step, "Drive" if remote else "local", flush=True)
            state.save(folder, identity, model, opt, previous + records, total)
            if remote:
                persist()

    rows = tr.train_arm(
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
        autocast_dtype=base.dtype(device),
        checkpoint=checkpoint,
        synchronize=torch.cuda.synchronize if cuda else None,
    )
    return previous + rows
