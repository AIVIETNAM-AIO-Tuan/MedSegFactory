"""PRE-only inference. Same band noise for both scenarios, one DDIM state per scenario."""
from __future__ import annotations

import numpy as np
import torch

from .joint_pixel3d import cosine_schedule
from .k1_joint_refine_model import ddim_x0_step, initial_noise, lock_outside
from .k1_tiled_sampling import hann_window
from .k1r041_data import cut, log


def preview_origin(x, tile):
    # A PRE-only location, even when the observed positive focus is elsewhere.
    return max(x.tiles, key=lambda o: int(x.core[cut(o, tile)].sum()))


def _slices(region):
    return (slice(None), slice(None), *region)


def _merge(model, state, condition, t, hs, slices, weight, norm, batch):
    """Both rows for a given subject see the same tile. Accumulate logits before softmax."""
    summed = torch.zeros_like(state)
    for start in range(0, len(slices), batch):
        chunk = slices[start:start + batch]
        inputs = torch.cat([state[sl] for sl in chunk])
        cond = torch.cat([condition[sl].expand(len(hs), -1, -1, -1, -1) for sl in chunk])
        pred = model(inputs, t.expand(len(inputs)), cond, hs.repeat(len(chunk), 1))
        joined = torch.cat([pred["residual"], pred["mask_logits"]], dim=1).float()
        for sl, value in zip(chunk, joined.split(len(hs))):
            summed[sl].addcmul_(value, weight)
    return summed / norm


@torch.inference_mode()
def sample(model, x, cfg, device, *, preview=False, progress=True):
    """Return (global slice tuple or full frame, [(image, ids) for h=0,1]). No reference input."""
    if model.training:
        raise ValueError("Sampling requires eval mode")
    tile = tuple(cfg["tile"])
    origins = np.array([preview_origin(x, tile)]) if preview else np.asarray(x.tiles)
    low = origins.min(axis=0)
    extent = tuple(map(int, origins.max(axis=0) - low + tile))
    box = cut(low, extent)
    full = (slice(None),) * 3
    if not preview and int(x.edit[box].sum()) != int(x.edit.sum()):
        raise ValueError("F falls outside the inference box")
    slices = [_slices(cut(o - low, tile)) for o in origins]
    cond = torch.from_numpy(x.channels(box)).unsqueeze(0).to(device)
    edit = torch.tensor(x.edit[box], dtype=torch.bool, device=device).unsqueeze(0)
    weight = torch.as_tensor(hann_window(tile), device=device)
    norm = torch.zeros((1, 1, *extent), device=device)
    for sl in slices:
        norm[sl] += weight
    if (edit & (norm[:, 0] <= 0)).any() or not edit.any():
        raise ValueError("Empty or incomplete F")
    norm.masked_fill_(norm == 0, 1)
    eps = initial_noise(cfg["sample_seed"], extent).to(device).expand(2, -1, -1, -1, -1)
    scaffold = torch.zeros_like(eps[:, 1:])
    scaffold[:, 0] = 1
    hs = cond.new_tensor([[0.0], [1.0]])
    schedule = cosine_schedule(cfg["timesteps"], device=device)
    if not 2 <= cfg["steps"] <= len(schedule):
        raise ValueError("Invalid DDIM step count")
    times = torch.linspace(len(schedule) - 1, 0, cfg["steps"]).round().long().tolist()
    state = eps
    batch = max(1, cfg["eval_batch"] // 2)
    for step, t in enumerate(times, 1):
        state = lock_outside(state, schedule[t], edit, scaffold, eps, arm="joint")
        step_t = torch.tensor(t, device=device, dtype=torch.long)
        pred = _merge(model, state, cond, step_t, hs, slices, weight, norm, batch)
        if not torch.isfinite(pred).all():
            raise FloatingPointError(f"{x.alias} nonfinite prediction at t={t}")
        prev = schedule[times[step]] if step < len(times) else schedule.new_tensor(1.)
        state = ddim_x0_step(state, pred[:, :1], pred[:, 1:].softmax(1), alpha=schedule[t], previous_alpha=prev)
        if not torch.isfinite(state).all():
            raise FloatingPointError(f"{x.alias} nonfinite state at t={t}")
        if progress and (step == 1 or step % 10 == 0 or step == len(times)):
            log(f"{x.alias} · h=0/1 · {len(slices)} tile · DDIM {step}/{len(times)}")
    output = []
    residual = state[:, 0].cpu().numpy()
    ids = state[:, 1:].argmax(dim=1).byte().cpu().numpy()
    for h in (0, 1):
        image = np.array(x.base[box if preview else full], copy=True)
        labels = np.zeros(image.shape, np.uint8)
        sl = full if preview else box
        f = x.edit[box]
        image[sl] = np.where(f, x.base[box] + x.alpha[box] * residual[h], x.base[box])
        labels[sl] = np.where(f, ids[h], 0)
        output.append((image, labels))
    return box if preview else full, output
