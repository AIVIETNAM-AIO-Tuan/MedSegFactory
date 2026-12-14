"""EXP-2026-029 §5: MSF training on whole volumes, one intact pair per microbatch (card §5.1-§5.6).

One update = one microbatch per case in the frozen pair order (P1 then N1), each with weight 1/len(order), then one
AdamW step (MSF ``tutorial_train.py``: AdamW, constant lr, no gradient clipping, no lr schedule). Per microbatch:

- ``Z0 = s * (mean + exp(logvar / 2) * xi)`` for the image row and the label row, ``xi`` drawn per row (card §3.1.3);
  the moments come from the frozen E (cached, keyed by hash); no backprop through E, D or CLIP;
- two independent timesteps (one per row, uniform 0..999) and two independent epsilon tensors (card §5.2: the code's
  per-row timesteps, not one shared t);
- ``z_t = sqrt(abar_t) Z0 + sqrt(1 - abar_t) eps`` per row; rows ``[cat_channel(zI_t, C), cat_channel(zM_t, C)]``
  (C = the clean condition, None for the 4-channel TEXT16 reference); contexts ``[CLIP(prompt_I), CLIP(prompt_M)]``
  after the pair's prompt dropout (exclusive 5 / 5 / 5 / 85 %, the empty string's embedding);
- one UNet call for both rows; loss ``mean((eps_hat.float() - eps.float())**2)`` over 2 x 4 x d x h x w (the only
  loss); image and label MSE reported separately.

Every draw comes from ``rng`` streams named by (seed, update, case, stream) — never by the arm — so FULL16 and SELF16
see the same t, epsilon, xi and dropout, and a resumed or GPU-switched run draws the same values.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from . import rng

STREAMS = ("t", "eps_image", "eps_label", "xi_image", "xi_label", "drop")
DROP_P = {"image_only": 0.05, "label_only": 0.05, "both": 0.05}  # neither: 0.85 (card §3.2)
DROP_EDGES = (0.05, 0.10, 0.15)  # cumulative edges of DROP_P in its order


@dataclass(frozen=True)
class TrainCase:
    """One locked TRAIN pair on the latent grid (CPU float32 tensors)."""

    alias: str
    image_mean: torch.Tensor  # [4, d, h, w] moments of E(POST image)
    image_logvar: torch.Tensor
    label_mean: torch.Tensor  # [4, d, h, w] moments of E(codec(POST ids))
    label_logvar: torch.Tensor
    condition: torch.Tensor | None  # [10, d, h, w] C (observed_train), None for the 4-channel reference
    h: int  # observed rET presence of the case (h_obs), selects the prompt pair

    def __post_init__(self):
        shapes = {tuple(x.shape) for x in (self.image_mean, self.image_logvar, self.label_mean, self.label_logvar)}
        if len(shapes) != 1 or len(next(iter(shapes))) != 4 or next(iter(shapes))[0] != 4:
            raise ValueError(f"{self.alias}: the four moment tensors must share one [4, d, h, w] shape")
        if self.condition is not None and (self.condition.ndim != 4 or tuple(self.condition.shape[1:])
                                           != next(iter(shapes))[1:]):
            raise ValueError(f"{self.alias}: the condition must be [C, d, h, w] on the latent grid")
        if isinstance(self.h, bool) or self.h not in (0, 1):
            raise ValueError(f"{self.alias}: h is 0 or 1")

    @property
    def latent_shape(self):
        return tuple(int(s) for s in self.image_mean.shape[1:])


def drop_choice(u):
    """The pair's prompt dropout from one uniform draw ``u`` in [0, 1): (drop_image, drop_label) (card §3.2)."""
    u = float(u)
    if not 0.0 <= u < 1.0:
        raise ValueError("u lies in [0, 1)")
    a, b, c = DROP_EDGES  # exact decimal edges (summing floats would move 0.15 to 0.15000000000000002)
    if u < a:
        return True, False
    if u < b:
        return False, True
    if u < c:
        return True, True
    return False, False


def draws(seed, update, case):
    """The CPU draws of one microbatch: t (2 rows), the two epsilon and two posterior tensors, and the dropout."""
    shape = (1, 4, *case.latent_shape)
    names = ("train", int(seed), int(update), case.alias)
    out = {
        "t": rng.randint(0, 1000, 2, *names, "t"),
        "eps_image": rng.normal(shape, *names, "eps_image"),
        "eps_label": rng.normal(shape, *names, "eps_label"),
        "xi_image": rng.normal(shape, *names, "xi_image"),
        "xi_label": rng.normal(shape, *names, "xi_label"),
        "u_drop": float(rng.uniform(1, *names, "drop")[0]),
    }
    out["drop_image"], out["drop_label"] = drop_choice(out["u_drop"])
    return out


def draws_record(d):
    """JSON-safe identity of one microbatch's draws (values of t and the dropout, hashes of the tensors)."""
    return {"t": [int(v) for v in d["t"]], "u_drop": d["u_drop"], "drop_image": d["drop_image"],
            "drop_label": d["drop_label"],
            **{f"{k}_sha256": rng.tensor_sha256(d[k]) for k in ("eps_image", "eps_label", "xi_image", "xi_label")}}


def latent_sample(mean, logvar, xi, scaling):
    """``s * (mean + exp(logvar / 2) * xi)`` (card §3.1.3)."""
    return scaling * (mean + torch.exp(0.5 * logvar) * xi)


def rows_of(z_image, z_label, condition):
    """``cat_batch(cat_channel(zI, C), cat_channel(zM, C))``; with C None the noisy latents only (4-channel path)."""
    if condition is None:
        return torch.cat([z_image, z_label], dim=0)
    c = condition.unsqueeze(0) if condition.ndim == 4 else condition
    c = c.expand(z_image.shape[0], *c.shape[1:])
    return torch.cat([torch.cat([z_image, c], dim=1), torch.cat([z_label, c], dim=1)], dim=0)


def contexts_of(contexts, h, drop_image, drop_label):
    """``[2, 77, 768]``: the image row's then the label row's embedding; a dropped prompt is the empty string's."""
    image = contexts["empty"] if drop_image else contexts[("image", int(h))]
    label = contexts["empty"] if drop_label else contexts[("label", int(h))]
    return torch.stack([image, label], dim=0)


def microbatch_loss(*, model, case, d, contexts, schedule, scaling, device, autocast_dtype=None):
    """Forward one pair; returns (loss tensor, mse_image float, mse_label float)."""
    mean_i, logvar_i = case.image_mean.unsqueeze(0).to(device), case.image_logvar.unsqueeze(0).to(device)
    mean_m, logvar_m = case.label_mean.unsqueeze(0).to(device), case.label_logvar.unsqueeze(0).to(device)
    z0_i = latent_sample(mean_i, logvar_i, d["xi_image"].to(device), scaling)
    z0_m = latent_sample(mean_m, logvar_m, d["xi_label"].to(device), scaling)
    t = d["t"].to(device)
    eps_i, eps_m = d["eps_image"].to(device), d["eps_label"].to(device)
    zt_i = schedule.add_noise(z0_i, eps_i, t[:1])
    zt_m = schedule.add_noise(z0_m, eps_m, t[1:])
    condition = None if case.condition is None else case.condition.to(device)
    rows = rows_of(zt_i, zt_m, condition)
    context = contexts_of(contexts, case.h, d["drop_image"], d["drop_label"]).to(device)
    if autocast_dtype is not None:
        with torch.autocast(device_type=torch.device(device).type, dtype=autocast_dtype):
            eps_hat = model(rows, t, context)
    else:
        eps_hat = model(rows, t, context)
    target = torch.cat([eps_i, eps_m], dim=0).float()
    err = (eps_hat.float() - target) ** 2
    loss = err.mean()
    if not torch.isfinite(loss):
        raise FloatingPointError(f"{case.alias}: non-finite loss")
    return loss, float(err[0].mean().detach()), float(err[1].mean().detach())


def train_arm(*, model, optimizer, plan, cases, contexts, schedule, scaling, start_update, stop_update, device,
              seed=2026, autocast_dtype=None, checkpoint=None, say=print, synchronize=None):
    """Updates ``start_update + 1 .. stop_update`` (1-based, inclusive) of ``plan``.

    ``plan["order"]`` is the frozen pair order (e.g. ``["P1", "N1"]``), ``cases`` maps alias -> TrainCase, ``contexts``
    maps ("image", h) / ("label", h) / "empty" -> [77, 768] CPU tensors. ``checkpoint(update, records)`` is called after
    every update (the caller decides when to write). Returns one record per update.
    """
    order = list(plan["order"])
    if sorted(order) != sorted(cases) or len(set(order)) != len(order):
        raise ValueError("The pair order must name every training case exactly once")
    if not 0 <= start_update < stop_update:
        raise ValueError("Need 0 <= start_update < stop_update")
    weight = 1.0 / len(order)
    model.train()
    records = []
    for update in range(start_update + 1, stop_update + 1):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        per_case = {}
        total = 0.0
        for alias in order:
            d = draws(seed, update, cases[alias])
            loss, mse_i, mse_m = microbatch_loss(model=model, case=cases[alias], d=d, contexts=contexts,
                                                 schedule=schedule, scaling=scaling, device=device,
                                                 autocast_dtype=autocast_dtype)
            (loss * weight).backward()
            total += float(loss.detach()) * weight
            per_case[alias] = {"loss": float(loss.detach()), "mse_image": mse_i, "mse_label": mse_m,
                               "draws": draws_record(d)}
        optimizer.step()
        if synchronize is not None:
            synchronize()
        record = {"update": update, "loss": total, "cases": per_case, "seconds": time.perf_counter() - started}
        records.append(record)
        if checkpoint is not None:
            checkpoint(update, records)
        if update == start_update + 1 or update % 50 == 0 or update == stop_update:
            say(f"update {update}/{plan['updates']}: loss {total:.5f} "
                + " ".join(f"{a} I {r['mse_image']:.4f} M {r['mse_label']:.4f}" for a, r in per_case.items())
                + f" ({record['seconds']:.2f} s)")
    return records


def make_optimizer(model, cfg):
    """AdamW as MSF (card §5.6): lr 1e-5, weight decay 1e-2, betas (0.9, 0.999), eps 1e-8 unless the config says."""
    return torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]),
                             betas=tuple(float(b) for b in cfg["betas"]), eps=float(cfg["eps"]))


def cross_stream_gradient(model, rows, t, context):
    """Structural check (card §8.4): |d sum(eps_I) / d rows_M| and |d sum(eps_M) / d rows_I| as floats.

    With no cross-row path (SELF16) autograd gives exactly 0 on any device; FULL16 must give > 0 both ways.
    """
    rows = rows.detach().clone().requires_grad_(True)
    half = rows.shape[0] // 2
    out = model(rows, t, context)
    g_i = torch.autograd.grad(out[:half].float().sum(), rows, retain_graph=True)[0]
    g_m = torch.autograd.grad(out[half:].float().sum(), rows)[0]
    return {"image_output_from_label_rows": float(g_i[half:].abs().sum()),
            "label_output_from_image_rows": float(g_m[:half].abs().sum()),
            "image_output_from_image_rows": float(g_i[:half].abs().sum()),
            "label_output_from_label_rows": float(g_m[half:].abs().sum())}
