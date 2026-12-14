"""EXP-2026-029 §6: joint sampling of an image and a label from two independent Gaussian volumes (card §6.1-§6.4).

- ``zI_T`` and ``zM_T`` come from two named CPU streams (case, stream name, seed): equal numbers in different streams
  are still independent, the scenario and the arm are not part of the names (same noise across scenarios and arms).
- DDIM 50 steps, eta 0, leading spacing, steps_offset 1 (981, 961, ..., 1), one shared clock for both streams.
- CFG 7.5 with rows ``[I+, I0, M+, M0]`` (B rows each): JCA pairs I+ with M+ and I0 with M0 of the same case; the clean
  condition C is repeated in all four groups; ``eps_g = eps_0 + w (eps_+ - eps_0)`` for image and label separately;
  w = 1 runs ``[I+, M+]`` only. Each step updates both streams from the same snapshot (no image-first update).
- x0 predictions are kept at the recorded steps; the decision uses step 50 only (card §8.3).
- Decoding: the same frozen D for both latents, divided by s once. Rows are decoded one at a time: D has no cross-row
  operation (GroupNorm and attention are per sample), so this equals MSF's batched decode while halving the peak memory.
"""
from __future__ import annotations

import torch

from . import rng
from .training import rows_of

RECORD_STEPS = (1, 10, 25, 40, 50)


def initial_noise(alias, seeds, latent_shape):
    """``(zI_T, zM_T)`` [1, 4, d, h, w] CPU float32 from the streams (alias, "image", seed_I) and (alias, "label",
    seed_M)."""
    seed_image, seed_label = (int(s) for s in seeds)
    shape = (1, 4, *(int(s) for s in latent_shape))
    return (rng.normal(shape, "sample", alias, "image", seed_image),
            rng.normal(shape, "sample", alias, "label", seed_label))


def guided(eps, scale):
    """Split a ``[I+, I0, M+, M0]`` prediction into the guided image and label epsilons."""
    e_ip, e_i0, e_mp, e_m0 = eps.chunk(4, dim=0)
    return e_i0 + scale * (e_ip - e_i0), e_m0 + scale * (e_mp - e_m0)


@torch.no_grad()
def generate(*, model, schedule, alias, latent_shape, condition, contexts, h, seeds, device, cfg_scale=7.5, steps=50,
             record_steps=RECORD_STEPS, autocast_dtype=None, noise=None):
    """One joint sample. ``contexts`` maps ("image", h) / ("label", h) / "empty" -> [77, 768]; ``condition`` is
    [10, d, h, w] (None for the 4-channel reference). ``noise`` may pass a verified ``(zI_T, zM_T)`` pair (reuse of a
    stored draw after its hash check); else the named streams are drawn. Returns CPU float32 latents."""
    z_i0, z_m0 = noise if noise is not None else initial_noise(alias, seeds, latent_shape)
    record = {"noise_sha256": {"image": rng.tensor_sha256(z_i0), "label": rng.tensor_sha256(z_m0)},
              "seeds": [int(s) for s in seeds], "cfg_scale": float(cfg_scale), "steps": int(steps)}
    z_i, z_m = z_i0.to(device), z_m0.to(device)
    cond = None if condition is None else condition.to(device)
    timesteps = schedule.ddim_timesteps(steps)
    if cfg_scale == 1.0:
        context = torch.stack([contexts[("image", h)], contexts[("label", h)]]).to(device)
    else:
        context = torch.stack([contexts[("image", h)], contexts["empty"], contexts[("label", h)],
                               contexts["empty"]]).to(device)
    x0 = {}
    model.eval()
    for k, t in enumerate(timesteps, start=1):
        t_prev = timesteps[k] if k < len(timesteps) else None
        if cfg_scale == 1.0:
            rows = rows_of(z_i, z_m, cond)
        else:
            rows = rows_of(torch.cat([z_i, z_i]), torch.cat([z_m, z_m]), cond)
        tt = torch.full((rows.shape[0],), int(t), dtype=torch.int64, device=device)
        if autocast_dtype is not None:
            with torch.autocast(device_type=torch.device(device).type, dtype=autocast_dtype):
                eps = model(rows, tt, context)
        else:
            eps = model(rows, tt, context)
        eps = eps.float()
        if cfg_scale == 1.0:
            e_i, e_m = eps.chunk(2, dim=0)
        else:
            e_i, e_m = guided(eps, float(cfg_scale))
        if not (torch.isfinite(e_i).all() and torch.isfinite(e_m).all()):
            raise FloatingPointError(f"{alias}: non-finite epsilon at step {k} (t={int(t)})")
        if k in record_steps:
            x0[k] = (schedule.x0_of(z_i, e_i, int(t)).cpu(), schedule.x0_of(z_m, e_m, int(t)).cpu())
        z_i, z_m = schedule.ddim_step(z_i, e_i, int(t), t_prev), schedule.ddim_step(z_m, e_m, int(t), t_prev)
    record["timesteps"] = [int(t) for t in timesteps]
    return {"z_image": z_i.float().cpu(), "z_label": z_m.float().cpu(), "x0": x0, "record": record}


@torch.no_grad()
def decode_pair(*, vae, z_image, z_label, device, scaling):
    """Raw three-channel decoder outputs ``[3, Z, Y, X]`` (CPU float32) of both latents, each divided by s once."""
    out = []
    for z in (z_image, z_label):
        x = vae.decode((z.to(device).float()) / scaling)
        if not torch.isfinite(x).all():
            raise FloatingPointError("Non-finite decoder output")
        out.append(x[0].float().cpu())
    return out[0], out[1]


@torch.no_grad()
def encode_moments(*, vae, x, device):
    """``(mean, logvar)`` [4, d, h, w] CPU float32 of one [3, Z, Y, X] input in [-1, 1]."""
    mean, logvar = vae.encode_moments(torch.as_tensor(x, dtype=torch.float32).unsqueeze(0).to(device))
    if not (torch.isfinite(mean).all() and torch.isfinite(logvar).all()):
        raise FloatingPointError("Non-finite encoder moments")
    return mean[0].float().cpu(), logvar[0].float().cpu()
