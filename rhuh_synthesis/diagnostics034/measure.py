"""Read-only EXP034 D1 measurements on the cached P1/N1 grid, before decoding."""

from __future__ import annotations

import math
from contextlib import nullcontext

import torch

from ..msf3d import training as tr
from ..msf3d.schedule import Schedule

_STREAMS = ("image", "label")
# bridge._pilot_case: scaled zPRE, three preoperative mask fractions, K, F, alpha.
_ABLATE = {"no_pre": slice(0, 4), "no_mask": slice(4, 7), "no_K": slice(7, 8), "no_spatial": slice(0, 10)}


def _check(case, scaling):
    if case.alias not in ("P1", "N1") or case.h != int(case.alias == "P1"):
        raise ValueError("D1 requires the observed P1/N1 TRAIN roles")
    cond = case.condition
    if cond is None or cond.shape != (10, *case.latent_shape) or case.latent_shape[0] % 4:
        raise ValueError("Expected 10 conditions and complete groups of four slices")
    if not (0 < scaling < math.inf and torch.isfinite(cond).all() and 0 <= cond[4:].min() and cond[4:].max() <= 1):
        raise ValueError("Invalid latent scale or conditions")
    for name in _STREAMS:
        for suffix in ("_mean", "_logvar"):
            if not torch.isfinite(getattr(case, name + suffix)).all():
                raise ValueError(f"Invalid {name}{suffix} in cache")


def _alpha(schedule, t):
    if not 0 <= t < schedule.num_train_timesteps:
        raise ValueError("Timestep outside the training schedule")
    return float(schedule.alphas_cumprod[t])


def _moments(mu, variance, alphas):
    """Population moments over voxels and the Gaussian encoder posterior."""
    energy = float(mu.square().mean())
    extra = 0.0 if variance is None else float(variance.mean())
    if not math.isfinite(energy + extra):
        raise FloatingPointError("Invalid scaled posterior")
    return {
        "mean": float(mu.mean()),
        "std": math.sqrt(float(mu.var(unbiased=False)) + extra),
        "rms": math.sqrt(energy + extra),
        "posterior_mean_rms": math.sqrt(energy),
        "posterior_noise_rms": math.sqrt(extra),
        "snr": {t: a * (energy + extra) / (1 - a) for t, a in alphas.items()},
    }


@torch.inference_mode()
def latent_stats(case: tr.TrainCase, scaling: float, timesteps) -> dict:
    """Expected signal/noise power ratio alpha_bar * E[z0²] / (1-alpha_bar).

    PRE is already scaled and deterministic. Its SNR is a reference only:
    PRE stays clean in the actual forward pass. For POST we integrate over
    the posterior analytically rather than estimating power from one draw.
    """
    _check(case, scaling)
    schedule = Schedule()
    alphas = {str(t): _alpha(schedule, t) for t in timesteps}
    result = {}
    for name in ("pre", *_STREAMS):
        if name == "pre":
            mu, var = case.condition[:4].double(), None
        else:
            mu = scaling * getattr(case, name + "_mean").double()
            var = scaling**2 * getattr(case, name + "_logvar").double().exp()
        result[name] = _moments(mu, var, alphas)
        result[name]["channels"] = [
            _moments(mu[i], None if var is None else var[i], alphas) for i in range(4)
        ]
    return result


def _components(x):
    """Energy of the shared and orthogonal parts of [C,Z,Y,X] on the native latent grid."""
    groups = x.unflatten(1, (-1, 4))
    mean = groups.mean(dim=2, keepdim=True)
    return float(mean.square().mean()), float((groups - mean).square().mean())


def _errors(pred, target, full, reference, weights):
    """MSE terms sum to MSE. Relative terms divide by the matching zero-predictor error."""
    error, change = pred - target, pred - full
    mse = float(error.square().mean())
    common, delta = _components(error)
    change_power = float(change.square().mean())
    if not math.isfinite(mse + change_power):
        raise FloatingPointError("Non-finite epsilon result")
    if not math.isclose(common + delta, mse, rel_tol=5e-6, abs_tol=1e-9):
        raise ArithmeticError("Shared and per-slice errors do not sum to MSE")
    return {
        "mse": mse,
        "mean_mse": common,
        "delta_mse": delta,
        "mean_rel": common / reference[0],
        "delta_rel": delta / reference[1],
        "change_rms": math.sqrt(change_power),
        "F_mse": None if weights is None else float((weights * error.square().mean(0)).sum()),
        "F_change_rms": None if weights is None else math.sqrt(float((weights * change.square().mean(0)).sum())),
    }


@torch.inference_mode()
def probe(model, case: tr.TrainCase, contexts, scaling: float, *, t, seed, device, dtype) -> dict:
    """Fixed posterior and epsilon per case and seed, shared t for the two streams.

    CFG adjusts only text. The empty prompt still sees spatial conditions.
    Each ablation uses CFG=1 and the original fractional F for local metrics.
    A decrease in sensitivity can reflect out-of-distribution inputs.
    """
    _check(case, scaling)
    schedule = Schedule()
    alpha = _alpha(schedule, t)
    draw = tr.draws(seed, 1, case)
    ts = torch.full((2,), t, dtype=torch.long, device=device)
    eps = torch.cat([draw["eps_" + k] for k in _STREAMS]).to(device)
    clean = torch.cat([
        tr.latent_sample(
            getattr(case, k + "_mean").to(device), getattr(case, k + "_logvar").to(device),
            draw["xi_" + k].to(device), scaling,
        )
        for k in _STREAMS
    ])
    noisy = schedule.add_noise(clean, eps, ts)
    cond = case.condition.to(device)
    mass = cond[8].sum()
    weights = cond[8] / mass if mass > 0 else None
    model.eval()

    def predict(c, empty=False):
        rows = tr.rows_of(noisy[:1], noisy[1:], c)
        context = tr.contexts_of(contexts, case.h, empty, empty).to(device)
        if not (torch.isfinite(rows).all() and torch.isfinite(context).all()):
            raise FloatingPointError("Non-finite probe inputs")
        with torch.autocast(torch.device(device).type, dtype=dtype) if dtype is not None else nullcontext():
            out = model(rows, ts, context).float()
        if out.shape != eps.shape:
            raise ValueError("Incorrect shape for predicted epsilon")
        return out

    full = predict(cond)
    empty = predict(cond, empty=True)
    refs = [_components(target) for target in eps]
    results = {"t": int(t), "seed": int(seed), "alpha_bar": alpha, "F_mass": float(mass), "image": {}, "label": {}}

    def record(name, pred):
        for i, stream in enumerate(_STREAMS):
            results[stream][name] = _errors(pred[i], eps[i], full[i], refs[i], weights)

    record("cfg1", full)
    for scale in (3, 7.5):
        record(f"cfg{scale}", empty + scale * (full - empty))
    record("zero", torch.zeros_like(eps))
    means = eps.unflatten(2, (-1, 4)).mean(dim=3)
    record("oracle_mean", means.repeat_interleave(4, dim=2))
    record("naive", noisy / math.sqrt(1 - alpha))
    for name, channels in _ABLATE.items():
        modified = cond.clone()
        modified[channels] = 0
        record(name, predict(modified))
    return results
