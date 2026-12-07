"""Role-separated diagnostic sampler of EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2 (card §5.1, §8, §9).

The historical ``sample_image_only`` uses one ``source`` tensor for three roles. Here the four
roles are separate arguments: ``initial`` (forward-noised once at the start timestep), ``anchor``
(re-noised and placed outside the edit cells before every step; None = RELEASE), the conditions
(PRE latent, PRE label fractions, SDF, text) and ``composition`` (the final outside-edit latent of
the old contract). With ``initial = where(E, init, source)`` and ``anchor = composition = source``
this adapter reproduces the historical sampler bit for bit (tested on the CPU); the historical
function is not changed.

Notation (card §5.1): ``zP`` scaled POST posterior mean, ``zF`` scaled PRE-fill mean, ``E`` edit
cells of F, ``V`` cells whose whole 8x8 block is POST-valid, ``O = E & V``.
"""
import copy
import hashlib
import math
import operator

import numpy as np
import torch
from diffusers import DDIMScheduler

from .model import scheduler_mismatches
from .sampling import _extra_step_kwargs, _noised, _start_index
from .text3d_image_only_model import (
    _conditions,
    _embedding,
    _float4,
    _image_tv,
    _prediction,
    _stack,
    _tv_record,
    assert_image_only,
)

INITS = ("FILL", "ORACLE")
ANCHORS = ("PRE", "POST_VALID", "RELEASE")


def tensor_sha(tensor):
    value = np.ascontiguousarray(torch.as_tensor(tensor).detach().cpu().numpy())
    digest = hashlib.sha256(str((value.dtype.str, value.shape)).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _cells(mask, like):
    """``[L,h,w]`` bool (numpy or tensor) -> ``[L,1,h,w]`` bool tensor on ``like``'s device."""
    value = torch.as_tensor(np.asarray(mask, bool) if not torch.is_tensor(mask) else mask, dtype=torch.bool)
    if value.ndim == 3:
        value = value[:, None]
    return value.to(like.device)


def roles(init, anchor, *, zF, zP, V, O):
    """``(initial, anchor_latent)`` of one arm; the anchor latent is used outside E only.

    ORACLE initial = ``where(O, zP, zF)``; FILL initial = ``zF``. Anchor PRE = ``zF``; POST_VALID =
    ``where(V, zP, zF)`` (so outside E only ``(~E) & V`` receives POST); RELEASE = None.
    """
    if init not in INITS or anchor not in ANCHORS:
        raise ValueError(f"Unknown initializer/anchor {init}/{anchor}")
    zF = torch.as_tensor(zF).float()
    zP = torch.as_tensor(zP).float()
    initial = zF.clone() if init == "FILL" else torch.where(_cells(O, zF), zP, zF)
    if anchor == "PRE":
        anchored = zF.clone()
    elif anchor == "POST_VALID":
        anchored = torch.where(_cells(V, zF), zP, zF)
    else:
        anchored = None
    return initial, anchored


def context_inputs(inside, outside, *, zF, zP, E, V, O):
    """P1 factorial bases: inside E PRE-fill (F) or POST at O (O); outside E PRE-fill (P) or POST at V (O).

    Returns ``(initial, anchor)``: the forward-noised start and the outside-E context, as the sampler uses them.
    """
    if inside not in ("F", "O") or outside not in ("P", "O"):
        raise ValueError("Context cells are F/O inside and P/O outside")
    initial, _ = roles("FILL" if inside == "F" else "ORACLE", "PRE", zF=zF, zP=zP, V=V, O=O)
    _, anchored = roles("FILL", "PRE" if outside == "P" else "POST_VALID", zF=zF, zP=zP, V=V, O=O)
    return initial, anchored


def executed(scheduler, steps, t_start):
    """Actual timestep suffix of a schedule; ``t_start`` must exist exactly (no nearest timestep)."""
    probe = copy.deepcopy(scheduler)
    probe.set_timesteps(int(steps))
    values = [int(t) for t in probe.timesteps]
    if int(t_start) not in values:
        raise ValueError(f"Timestep {t_start} is not in the {steps}-step schedule")
    offset = _start_index(probe.timesteps, int(t_start))
    return values[offset:]


def snapshot_steps(count):
    """1-based indices 1, ceil(.25N), ceil(.5N), ceil(.75N), N of the executed suffix (unique)."""
    return sorted({1, math.ceil(.25 * count), math.ceil(.5 * count), math.ceil(.75 * count), count})


class StopAfterFirst(Exception):
    """Raised by a callback to end sampling after the first step (P0 parity); carries the step values."""

    def __init__(self, values):
        super().__init__("stopped after the first step")
        self.values = values


def stop_after_first(index, timestep, latents, epsilon, pred_original_sample):
    raise StopAfterFirst({"index": index, "timestep": timestep, "latents": latents.cpu(),
                          "epsilon": epsilon.cpu(), "pred_original": pred_original_sample.cpu()})


@torch.no_grad()
def sample_roles(unet, scheduler, *, initial, anchor, composition, z_pre, m_pre, sdf, noise, edit_region,
                 embeddings_cond, embeddings_uncond, start_timestep, num_inference_steps, guidance_scale,
                 batch_size, tv=None, step_callback=None):
    """Image-only DDIM with separated roles; returns ``{"final", "old_contract", "metadata"}``.

    ``final`` is the latent after the last scheduler step (no outside replacement); ``old_contract``
    is ``where(edit_region, final, composition)``. ``anchor=None`` (RELEASE) never replaces outside E
    after the start. The step loop, CFG rows, z-TV position and callback are the historical ones.
    """
    assert_image_only(unet)
    length, height, width = _conditions(z_pre, m_pre, sdf)
    for name, value in (("initial", initial), ("composition", composition), ("noise", noise)):
        _float4(name, value, 4, length, (height, width))
    if anchor is not None:
        _float4("anchor", anchor, 4, length, (height, width))
    if step_callback is not None and not callable(step_callback):
        raise TypeError("step_callback must be callable or None")
    if (not torch.is_tensor(edit_region) or edit_region.dtype != torch.bool
            or tuple(edit_region.shape) != (length, 1, height, width)):
        raise ValueError("edit_region must be boolean [L,1,h,w] on the latent grid")
    for name, value in (("embeddings_cond", embeddings_cond), ("embeddings_uncond", embeddings_uncond)):
        _embedding(name, value, length)
    if embeddings_cond.shape != embeddings_uncond.shape:
        raise ValueError("Conditional/unconditional embeddings must have identical shapes")
    if isinstance(batch_size, bool) or isinstance(num_inference_steps, bool) or isinstance(start_timestep, bool):
        raise TypeError("Batch size, step count and start timestep must be integers")
    batch_size, num_inference_steps = operator.index(batch_size), operator.index(num_inference_steps)
    start_timestep = operator.index(start_timestep)
    if batch_size < 1 or num_inference_steps < 1 or not math.isfinite(guidance_scale):
        raise ValueError("Batch/step counts must be positive and guidance must be finite")
    if not isinstance(scheduler, DDIMScheduler) or scheduler_mismatches(scheduler):
        raise ValueError("Image-only editing requires the frozen DDIM scheduler configuration")
    device, dtype = z_pre.device, embeddings_cond.dtype
    initial, composition, noise = [value.to(device=device, dtype=dtype) for value in (initial, composition, noise)]
    anchor = None if anchor is None else anchor.to(device=device, dtype=dtype)
    z_pre, m_pre, sdf = [value.to(device=device, dtype=dtype) for value in (z_pre, m_pre, sdf)]
    conditional, unconditional = [value.to(device=device, dtype=dtype)
                                  for value in (embeddings_cond, embeddings_uncond)]
    region = edit_region.to(device=device)
    tv_step, tv_parameters = _image_tv(tv, region)
    scheduler.set_timesteps(num_inference_steps, device=device)
    offset = _start_index(scheduler.timesteps, start_timestep)
    timesteps = scheduler.timesteps[offset:]
    if int(timesteps[0]) != start_timestep:
        raise ValueError(f"Start timestep {start_timestep} is not in the {num_inference_steps}-step schedule")
    latents = _noised(scheduler, initial, noise, timesteps[0])
    hashes = {"initial_clean": tensor_sha(initial), "z_init_t_before_anchor": tensor_sha(latents)}
    step_kwargs = _extra_step_kwargs(scheduler, None)
    chunks = [slice(start, min(start + batch_size, length)) for start in range(0, length, batch_size)]
    for number, timestep in enumerate(timesteps, start=1):
        if anchor is not None:
            latents = torch.where(region, latents, _noised(scheduler, anchor, noise, timestep))
        if number == 1:
            hashes["step1_input_after_anchor"] = tensor_sha(latents)
        predictions = []
        for rows in chunks:
            current = latents[rows]
            cfg_noisy = scheduler.scale_model_input(torch.cat([current, current]), timestep)
            inputs = _stack(cfg_noisy, *(torch.cat([value[rows], value[rows]]) for value in (z_pre, m_pre, sdf)))
            states = torch.cat([conditional[rows], unconditional[rows]])
            predicted = _prediction(unet, inputs, timestep, states, cfg_noisy.shape)
            cond, uncond = predicted.chunk(2)
            predictions.append(cond if guidance_scale == 1 else uncond + guidance_scale * (cond - uncond))
        epsilon = torch.cat(predictions)
        if tv_step is not None:
            try:
                epsilon, _ = tv_step.step(latents, epsilon, timestep, scheduler)
                if tuple(epsilon.shape) != tuple(latents.shape) or not bool(torch.isfinite(epsilon).all()):
                    raise FloatingPointError("z-TV produced invalid or non-finite epsilon")
            except Exception as error:
                record = _tv_record(tv_step, tv_parameters, error, timestep)
                error.tv_log, error.tv_summary, error.tv_record = record["steps"], record["summary"], record
                raise
        stepped = scheduler.step(epsilon, timestep, latents, **step_kwargs, return_dict=False)
        if step_callback is not None:
            step_callback(index=number, timestep=int(timestep), latents=latents.detach().clone(),
                          epsilon=epsilon.detach().clone(), pred_original_sample=stepped[1].detach().clone())
        latents = stepped[0]
        del stepped
        if not bool(torch.isfinite(latents).all()):
            raise FloatingPointError(f"Diagnostic sampling produced non-finite latents at {int(timestep)}")
    final = latents
    old_contract = torch.where(region, final, composition)
    outside = ~region.expand_as(final)
    metadata = {"roles": "initial/anchor/conditions/composition separated (r2 adapter)",
                "anchor_policy": "RELEASE_NO_REPLACEMENT_AFTER_START" if anchor is None else "OUTSIDE_E_EVERY_STEP",
                "cfg_row_order": ["image_cond", "image_uncond"], "sequence_length": length,
                "batch_size": batch_size, "start_timestep": start_timestep,
                "configured_inference_steps": num_inference_steps, "schedule_prefix_skipped": offset,
                "actual_denoising_steps": len(timesteps), "timesteps": [int(t) for t in timesteps],
                "guidance_scale": float(guidance_scale), "z_tv": tv_step is not None, "hashes": hashes,
                "final_outside_E_change_vs_composition_max_abs":
                    float((final - composition).abs()[outside].max()) if bool(outside.any()) else 0.0}
    if tv_step is not None:
        metadata["tv"] = _tv_record(tv_step, tv_parameters)
    if guidance_scale == 1:
        metadata["cfg1_rule"] = "CONDITIONAL_EPSILON_EXACT"
    return {"final": final, "old_contract": old_contract, "metadata": metadata}
