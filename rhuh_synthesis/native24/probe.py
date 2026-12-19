"""D1: fixed-noise denoising probe every 200 updates on all 24 TRAIN cases (contract §5.1 "D1").

CFG 1, t = 981 and 501, probe seed 20261218 and the static draw name of B5 (update 1, the history alias for
P1/N1). The common table feeds the full noisy target image to both arms and the g-form label row; B7 adds
``D1_anchored`` with its training-time anchored image row. A gain is 1 - MSE / MSE of the zero predictor on the same
domain (NA for an empty domain). Measured in eval/no_grad; the train mode and RNG states are restored after.
Never used to select a checkpoint. The encoder's receptive field reaches outside F even for in-F targets.
"""
from __future__ import annotations

import math

import torch

from ..msf3d import training as tr
from . import fit, scope
from .policies import q

STREAMS = ("image", "label")


def _rms(x, mask=None):
    v = x if mask is None else x[:, mask] if x.ndim == 4 else x[..., mask]
    return None if v.numel() == 0 else math.sqrt(float(v.double().square().mean()))


def _gain(mse, zero):
    return None if mse is None or zero is None or zero == 0 else 1 - mse / zero


def _components(x):
    """Energy of the four-slice mean and the per-slice remainder on [C, Z, Y, X] (only grouped at measure time)."""
    groups = x.unflatten(1, (-1, 4))
    mean = groups.mean(dim=2, keepdim=True)
    return float(mean.square().mean()), float((groups - mean).square().mean())


def stream_metrics(pred, eps, noisy, clean, t, schedule, domains):
    """All D1 numbers of one stream; pred/eps/noisy/clean are [4, D, H, W] float32."""
    err = (pred - eps) ** 2
    zero = eps ** 2
    row = {"mse": float(err.mean())}
    for name, mask in domains.items():
        if mask.dtype == torch.bool:
            mse, ref = scope.maybe_mse(err, mask), scope.maybe_mse(zero, mask)
        else:
            mass = float(mask.sum())
            mse = None if mass <= 0 else float((err * mask).sum() / (4 * mass))
            ref = None if mass <= 0 else float((zero * mask).sum() / (4 * mass))
        row[f"mse_{name}"], row[f"gain_{name}"] = mse, _gain(mse, ref)
    row["gain_all"] = _gain(row["mse"], float(zero.mean()))
    common, delta = _components(pred - eps)
    ref_common, ref_delta = _components(eps)
    row.update(mean_mse=common, delta_mse=delta, mean_gain=_gain(common, ref_common),
               delta_gain=_gain(delta, ref_delta))
    x0 = schedule.x0_of(noisy, pred, int(t))
    g = domains["g"]
    row.update(target_rms=_rms(clean), x0_rms=_rms(x0), x0_rmse=_rms(x0 - clean),
               target_rms_g=_rms(clean, g), x0_rms_g=_rms(x0, g), x0_rmse_g=_rms(x0 - clean, g))
    row["x0_ratio"] = None if not row["target_rms"] else row["x0_rmse"] / row["target_rms"]
    row["x0_ratio_g"] = None if not row["target_rms_g"] else row["x0_rmse_g"] / row["target_rms_g"]
    for k, v in row.items():
        if v is not None and not math.isfinite(v):
            raise FloatingPointError(f"Non-finite D1 value {k}")
    return row


def case_probe(model, policy, case, contexts, schedule, scaling, probe_cfg, device, dtype, history):
    cond = case["condition"].to(device)
    g, core, band = scope.g_of(cond), scope.core_of(cond), scope.band_of(cond)
    domains = {"g": g, "wF": cond[scope.C_F], "core": core, "band": band}
    draw = fit.draws(probe_cfg["seed"], 1, history, cond.shape[1:])
    s = float(scaling)
    z0_image = tr.latent_sample(case["image_mean"].to(device).unsqueeze(0), case["image_logvar"].to(device).unsqueeze(0),
                                draw["xi_image"].to(device), s)
    z0_label = tr.latent_sample(case["label_mean"].to(device).unsqueeze(0), case["label_logvar"].to(device).unsqueeze(0),
                                draw["xi_label"].to(device), s)
    eps_image, eps_label = draw["eps_image"].to(device), draw["eps_label"].to(device)
    z_pre, z_bg = cond[:4].unsqueeze(0), case["z_bg"].to(device).unsqueeze(0)
    context = tr.contexts_of(contexts, case["h"], False, False).to(device)
    out = {"draws": tr.draws_record(draw), "history_alias": history}
    tables = {"D1": False, "D1_anchored": True} if policy.anchored else {"D1": False}
    for t in probe_cfg["t"]:
        ts = torch.full((2,), int(t), dtype=torch.long, device=device)
        label = scope.where(g, q(schedule, z0_label, t, eps_label), q(schedule, z_bg, t, eps_label))
        full = q(schedule, z0_image, t, eps_image)
        for table, anchored in tables.items():
            image = scope.where(g, full, q(schedule, z_pre, t, eps_image)) if anchored else full
            with fit.autocast(device, dtype):
                pred = model(tr.rows_of(image, label, cond), ts, context).float()
            if pred.shape != (2, 4, *g.shape):
                raise ValueError("D1 output must be on the unpadded latent grid")
            noisy = torch.cat([image, label])
            clean = torch.cat([z0_image, z0_label])
            eps = torch.cat([eps_image, eps_label])
            out.setdefault(table, {})[str(t)] = {
                k: stream_metrics(pred[i], eps[i], noisy[i], clean[i], t, schedule, domains)
                for i, k in enumerate(STREAMS)}
    return out


def run(model, policy, aliases, load_case, contexts, schedule, scaling, probe_cfg, device, dtype, history_of,
        say=print, step=None):
    """D1 on every alias. Keeps the model's train flag and the global RNG states unchanged."""
    training = model.training
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() and str(device).startswith("cuda") else None
    model.eval()
    try:
        with torch.inference_mode():
            results = {}
            for k, alias in enumerate(aliases, 1):
                results[alias] = case_probe(model, policy, load_case(alias), contexts, schedule, scaling, probe_cfg,
                                            device, dtype, history_of(alias))
                r = results[alias]["D1"][str(probe_cfg["t"][0])]
                say(f"[{policy.arm}] D1 {step} | {k}/{len(aliases)} {alias} | t={probe_cfg['t'][0]} "
                    f"I gain_g {_fmt(r['image']['gain_g'])} M gain_g {_fmt(r['label']['gain_g'])}")
            return results
    finally:
        model.train(training)
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _fmt(v):
    return "NA" if v is None else f"{v:.2%}"
