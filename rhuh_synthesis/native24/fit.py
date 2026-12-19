"""One B6/B7 update = two intact cases from the fixed schedule, two backward passes, one AdamW step (contract §4).

``msf3d.training.train_arm`` loops over every name of ``plan["order"]`` per update; 24 names there would make
28,800 microbatches. This module takes exactly the scheduled pair. Gradients are zeroed before the first case;
each case loss is multiplied by 0.5 before its backward; AdamW steps once after both. An interruption between the
two cases leaves no trace: the next run restarts that whole update from the last checkpoint with the same draws.
"""
from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from ..msf3d import training as tr
from . import scope


@dataclass(frozen=True)
class DrawKey:
    """What ``training.draws`` reads: the name of the stream owner and the latent shape."""

    alias: str
    latent_shape: tuple


def condition_of(case):
    return case["condition"]


def draws(seed, step, alias, latent_shape):
    return tr.draws(seed, step, DrawKey(alias, tuple(int(s) for s in latent_shape)))


def autocast(device, dtype):
    return torch.autocast(torch.device(device).type, dtype=dtype) if dtype is not None else nullcontext()


def case_forward(model, policy, case, draw, contexts, schedule, scaling, device, dtype):
    """Noisy rows, prediction and squared errors of one case. ``case`` holds CPU (or mmap) tensors."""
    cond = case["condition"].to(device, non_blocking=True)
    g = scope.g_of(cond)
    if not bool(g.any()):
        raise scope.ScopeError(f"{case['alias']}: F/g is empty; real training refuses an empty domain")
    s = float(scaling)
    z0_image = tr.latent_sample(case["image_mean"].to(device).unsqueeze(0), case["image_logvar"].to(device).unsqueeze(0),
                                draw["xi_image"].to(device), s)
    z0_label = tr.latent_sample(case["label_mean"].to(device).unsqueeze(0), case["label_logvar"].to(device).unsqueeze(0),
                                draw["xi_label"].to(device), s)
    t = draw["t"].to(device)
    eps_image, eps_label = draw["eps_image"].to(device), draw["eps_label"].to(device)
    z_pre = cond[:4].unsqueeze(0)
    z_bg = case["z_bg"].to(device).unsqueeze(0)
    image, label = policy.train_inputs(schedule, z0_image=z0_image, z0_label=z0_label, z_pre=z_pre, z_bg=z_bg,
                                       eps_image=eps_image, eps_label=eps_label, t_image=t[0], t_label=t[1], g=g)
    rows = tr.rows_of(image, label, cond)
    context = tr.contexts_of(contexts, case["h"], draw["drop_image"], draw["drop_label"]).to(device)
    with autocast(device, dtype):
        pred = model(rows, t, context)
    if pred.shape != (2, 4, *g.shape):
        raise ValueError(f"{case['alias']}: prediction {tuple(pred.shape)} is not on the unpadded latent grid")
    err = (pred.float() - torch.cat([eps_image, eps_label]).float()) ** 2
    return err[:1], err[1:], g, cond


def _metrics(err_image, err_label, g, cond):
    outside = ~g
    weights = cond[scope.C_F]
    out = {"I": float(err_image.mean().detach()), "M": float(err_label.mean().detach()),
           "I_g": scope.maybe_mse(err_image.detach(), g), "M_g": scope.maybe_mse(err_label.detach(), g),
           "I_out": scope.maybe_mse(err_image.detach(), outside), "M_out": scope.maybe_mse(err_label.detach(), outside),
           "I_wF": float(scope.masked_mse(err_image.detach(), weights)),
           "M_wF": float(scope.masked_mse(err_label.detach(), weights)),
           "g_cells": int(g.sum()), "cells": int(g.numel())}
    return out


def case_step(model, policy, case, draw, contexts, schedule, scaling, device, dtype, weight, step):
    err_image, err_label, g, cond = case_forward(model, policy, case, draw, contexts, schedule, scaling, device,
                                                 dtype)
    name = f"{case['alias']} step {step}"
    loss_image, loss_label = policy.losses(err_image, err_label, g, name=name)
    loss = (loss_image + loss_label) / 2
    if not torch.isfinite(loss):
        raise FloatingPointError(f"{name}: non-finite case loss")
    (loss * weight).backward()
    row = {"loss": float(loss.detach()), "L_I": float(loss_image.detach()), "L_M": float(loss_label.detach()),
           **_metrics(err_image, err_label, g, cond), "draws": tr.draws_record(draw)}
    del err_image, err_label, loss, loss_image, loss_label
    return row


def update(model, optimizer, policy, step, pair, load_case, contexts, schedule, scaling, device, dtype, seed,
           weight=0.5, synchronize=None):
    """One AdamW update on the scheduled pair; returns the record (losses averaged after R, per contract §4.2)."""
    if len(pair) != 2 or pair[0] == pair[1]:
        raise ValueError(f"Step {step}: expected two different people, got {pair}")
    started = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    rows = {}
    for alias in pair:
        case = load_case(alias)
        if case["alias"] != alias:
            raise ValueError(f"Step {step}: cache returned {case['alias']} for {alias}")
        draw = draws(seed, step, alias, case["condition"].shape[1:])
        rows[alias] = case_step(model, policy, case, draw, contexts, schedule, scaling, device, dtype, weight, step)
    optimizer.step()
    if synchronize is not None:
        synchronize()
    loss = sum(r["loss"] for r in rows.values()) / 2
    if not math.isfinite(loss):
        raise FloatingPointError(f"Step {step}: non-finite update loss")
    return {"update": int(step), "pair": list(pair), "loss": loss, "cases": rows,
            "seconds": time.perf_counter() - started}


def group_config(opt):
    return [{k: g[k] for k in ("lr", "betas", "eps", "weight_decay", "foreach")} for g in opt.param_groups]
