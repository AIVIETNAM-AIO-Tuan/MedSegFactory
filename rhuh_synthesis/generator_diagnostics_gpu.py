"""GPU phases D1-D3 of EXP-2026-014-A1-GENERATOR-DIAGNOSTICS: inference only.

No optimizer, loss backward or weight update exists here: every model call runs under
``torch.no_grad`` on a UNet in eval mode. Two TRAIN cases, one posterior sample per case and
fixed seeds give descriptive readouts only; no CI, no promotion, no PRE-only claim for
TRAIN_OBSERVED or oracle rows.

``case`` objects (built by ``generator_diagnostics_launch``) carry ``alias``, ``arrays`` (full
frame), ``family``, ``full_regions`` and ``slab_regions``, ``post_valid`` (full frame),
``train_sdf`` [L,1,h,w] or None, ``train_flag``, ``declared_flag``, ``inserted`` [L,h,w],
``inserted_support`` (full frame), ``exposure_rows`` and ``engine``
(``text3d_image_only_run.ImageSampler``).
"""
import copy
import hashlib
import math
import time

import numpy as np
import torch

from . import generator_diagnostics_regions as GR
from . import scaffold_conditioning as SC
from .codec import encode_image
from .pilot import halving_batch
from .sampling import _start_index
from .text3d_gpu_data import _array_sha
from .text3d_image_only_model import _prediction, _stack, sample_image_only
from .working_grid import crop_image, image_back

POSTERIOR_STREAM = "EXP-2026-014-A1-GENERATOR-DIAGNOSTICS/posterior/"
OOM = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
CELL = 8


def named_seed(name):
    """A seed of its own for a named stream (posterior samples), separate from diffusion seeds."""
    return int(hashlib.sha256(name.encode()).hexdigest()[:15], 16)


def _sha(tensor):
    return _array_sha(np.ascontiguousarray(torch.as_tensor(tensor).detach().cpu().numpy()))


def _rms(tensor):
    value = torch.as_tensor(tensor).detach().double()
    return float(torch.sqrt((value ** 2).mean()))


def _error(value):
    return f"{type(value).__name__}: {value}"


# ------------------------------------------------------------------------------------------------ codec ----

def grid_of(volume, family):
    """The cache/sampler VAE input: bilinear crop of the family slab, clipped to [0, 1]."""
    return np.clip(crop_image(np.asarray(volume, np.float32)[family.zs], family.crop), 0, 1)


def to_frame(grid, family):
    """Crop-grid slab -> full frame, NaN outside the slab and the crop coverage (box average)."""
    frame = np.full(family.core.shape, np.nan, np.float32)
    frame[family.zs] = image_back(np.asarray(grid, np.float32), family.crop, family.core.shape[1:])
    return frame


@torch.no_grad()
def encode_posterior(vae, grid, batch):
    """Unscaled posterior mean/logvar of ``[L,H,W]`` in [0,1], as ``training.build_image_only_cache``."""
    reference = next(vae.parameters())
    means, logvars = [], []
    for start in range(0, len(grid), batch):
        x = torch.from_numpy(np.ascontiguousarray(encode_image(grid[start:start + batch])))
        posterior = vae.encode(x.to(device=reference.device, dtype=reference.dtype)).latent_dist
        means.append(posterior.mean.float().cpu())
        logvars.append(posterior.logvar.float().cpu())
    mean, logvar = torch.cat(means), torch.cat(logvars)
    if not (bool(torch.isfinite(mean).all()) and bool(torch.isfinite(logvar).all())):
        raise FloatingPointError("Non-finite VAE posterior")
    return mean, logvar


@torch.no_grad()
def decode(vae, latents, batch, *, region=None):
    """``sampling.decode_images`` (same operations) plus statistics before the clamp.

    ``region`` [L,H,W] bool adds statistics restricted to those grid pixels (e.g. F).
    A non-finite decode raises instead of being clamped away.
    """
    scale = float(vae.config.scaling_factor)
    reference = next(vae.parameters())
    images, totals = [], {"all": [math.inf, -math.inf, 0, 0, 0], "region": [math.inf, -math.inf, 0, 0, 0]}
    for start in range(0, len(latents), batch):
        chunk = torch.as_tensor(latents[start:start + batch])
        decoded = vae.decode(chunk.to(device=reference.device, dtype=reference.dtype) / scale).sample.float()
        if not bool(torch.isfinite(decoded).all()):
            raise FloatingPointError("Non-finite VAE decode")
        values = decoded / 2.0 + 0.5
        parts = {"all": values}
        if region is not None:
            mask = torch.as_tensor(np.asarray(region[start:start + batch], bool), device=values.device)
            parts["region"] = values.permute(1, 0, 2, 3)[:, mask]
        for key, part in parts.items():
            if part.numel():
                entry = totals[key]
                entry[0], entry[1] = min(entry[0], float(part.min())), max(entry[1], float(part.max()))
                entry[2] += int((part < 0).sum())
                entry[3] += int((part > 1).sum())
                entry[4] += part.numel()
        images.append(values.clamp(0.0, 1.0).mean(dim=1).cpu().numpy().astype("float32"))
    stats = {"rule": "decode_images: ((x / 2 + 0.5).clamp(0, 1)).mean(channels); statistics before the clamp"}
    for key, (low, high, below, above, count) in totals.items():
        stats[key] = ({"values": count, "pre_clamp_min": low, "pre_clamp_max": high,
                       "fraction_below_0": below / count, "fraction_above_1": above / count} if count else None)
    return np.concatenate(images), stats


# --------------------------------------------------------------------------------------------------- D1 ----

def _pairs(name_pairs, frames, valid, case, phase):
    zs, rows = case.family.zs, []
    for pred, ref in name_pairs:
        comparison = GR.Comparison(frames[pred][zs], frames[ref][zs], valid, case.family.levels)
        rows += comparison.read_all(case.slab_regions, case=case.alias, phase=phase, pred=pred, ref=ref)
    return rows


def run_d1(case, vae, batch):
    """P1/V0/V1/F1/FV0 (+ VAE(PRE) for D2) of one case; returns ``(frames, latents, record, rows)``.

    Frames are full-frame float32 (NaN outside the slab/crop coverage for grid round trips).
    """
    family, arrays, engine = case.family, case.arrays, case.engine
    zs, scale = family.zs, float(vae.config.scaling_factor)
    post_grid = grid_of(arrays["post_image"], family)
    mean, logvar = encode_posterior(vae, post_grid, batch)
    seed = named_seed(POSTERIOR_STREAM + case.alias)
    eps = torch.randn(mean.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
    latents = {"V0": mean * scale, "V1": (mean + torch.exp(.5 * logvar) * eps) * scale,
               "FV0": engine.source.float(), "PRE_VAE": engine.z_pre.float()}
    field_grid = GR.to_grid(family.field, family)
    grids, decode_stats = {"P1": post_grid, "F1": grid_of(family.source, family)}, {}
    for name, latent in latents.items():
        grids[name], decode_stats[name] = decode(vae, latent, batch, region=field_grid)
    frames = {name: to_frame(grid, family) for name, grid in grids.items()}
    frames.update(P0=np.asarray(arrays["post_image"], np.float32), F0=family.source,
                  PRE=np.asarray(arrays["pre_image"], np.float32))
    post_valid = (case.post_valid & family.coverage)[zs]
    pre_valid = (family.support & family.coverage)[zs]
    rows = _pairs((("P1", "P0"), ("V0", "P1"), ("V1", "P1"), ("V0", "P0"), ("V1", "P0")), frames, post_valid,
                  case, "D1")
    rows += _pairs((("F1", "F0"), ("FV0", "F1"), ("FV0", "F0"), ("FV0", "PRE"), ("PRE_VAE", "PRE")),
                   frames, pre_valid, case, "D1")
    historical = {name: GR.historical_core(frames[name], family.coverage, family, arrays)
                  for name in ("P1", "V0", "V1", "F0", "F1", "FV0", "PRE_VAE")}
    intensity = {}
    for region in ("core", "G", "G_near", "G_far", "fill_ramp"):
        mask = case.slab_regions[region]
        intensity[region] = {
            "fixed_post_valid": {name: GR.intensity(frames[name][zs], mask & post_valid) for name in ("F0", "P0")},
            "region_only": {name: GR.intensity(frames[name][zs], mask) for name in ("F0", "P0")},
            "P0_zero_outside_post_valid": int(((frames["P0"][zs] == 0) & mask & ~post_valid).sum()),
            "denominators": "fixed_post_valid = region & post_valid & U; region_only = region (export zeros kept)"}
    record = {"phase": "D1", "case": case.alias, "status": "COMPLETE",
              "posterior_stream": POSTERIOR_STREAM + case.alias, "posterior_seed": seed,
              "posterior_noise_sha256": _sha(eps), "scaling_factor": scale,
              "latent_sha256": {name: _sha(value) for name, value in latents.items()},
              "decode": decode_stats, "historical_core_vs_POST": historical, "intensity": intensity,
              "references": {"P0": "registered POST on the export grid (not raw native)",
                             "F0": "family source, no grid/VAE", "PRE_VAE": "VAE(PRE) mean decode = D2 copy-PRE"},
              "validity": {"POST pairs": "post_support & post_foreground & finite & U",
                           "fill/PRE pairs": "PRE support & U, no POST validity"}}
    return frames, latents, record, rows


# --------------------------------------------------------------------------------------------------- D2 ----

@torch.no_grad()
def epsilon_pair(unet, z_t, z_pre, m_pre, sdf, cond, uncond, timestep, batch):
    """Conditional and unconditional epsilon ``[L,4,h,w]`` (float32 CPU), the sampler's 2B rows per chunk."""
    reference = next(unet.parameters())
    device, dtype = reference.device, cond.dtype
    t = torch.tensor(int(timestep), dtype=torch.long, device=device)
    outputs_c, outputs_u = [], []
    for start in range(0, len(z_t), batch):
        rows = slice(start, min(start + batch, len(z_t)))
        current = z_t[rows].to(device=device, dtype=dtype)
        noisy = torch.cat([current, current])
        inputs = _stack(noisy, *(torch.cat([value[rows], value[rows]]).to(device=device, dtype=dtype)
                                 for value in (z_pre, m_pre, sdf)))
        states = torch.cat([cond[rows], uncond[rows]]).to(device=device, dtype=dtype)
        c, u = _prediction(unet, inputs, t, states, noisy.shape).float().chunk(2)
        outputs_c.append(c.cpu())
        outputs_u.append(u.cpu())
    return torch.cat(outputs_c), torch.cat(outputs_u)


def noise_terms(alphas_cumprod, timestep):
    """float32 sqrt(alpha_bar), sqrt(1 - alpha_bar) as ``DDPMScheduler.add_noise``, plus float64 records."""
    single = torch.as_tensor(alphas_cumprod, dtype=torch.float32)[int(timestep)]
    double = float(torch.as_tensor(alphas_cumprod, dtype=torch.float64)[int(timestep)])
    return single ** .5, (1 - single) ** .5, {"alpha_bar": double, "snr": double / (1 - double)}


def guided(cond, uncond, scale):
    """CFG; scale 1 is the conditional prediction exactly."""
    return cond if scale == 1 else uncond + scale * (cond - uncond)


def latent_weights(case):
    """Fixed latent-cell weights per full-frame region on POST-valid blocks, plus the sampler's edit cells."""
    family = case.family
    valid = case.post_valid & family.coverage
    weights = {name: GR.latent_weights(mask, valid, family) for name, mask in case.full_regions.items()}
    eligible = GR.blocks(GR.to_grid(valid, family), CELL, "all")
    edit = GR.edit_cells(family, CELL)
    kept = np.where(eligible, edit.astype(float), 0.0)
    weights["edit_cells"] = (kept, {"cells": int((kept > 0).sum()), "weight_sum": float(kept.sum()),
                                    "roi_weight_total": float(edit.sum()),
                                    "excluded_roi_fraction": GR._ratio(edit.sum() - kept.sum(), edit.sum()),
                                    "status": "" if kept.sum() > 0 else "NA_EMPTY_WEIGHT"})
    return weights


def _mse(weights, prediction, target):
    a, b = prediction.numpy(), target.numpy()
    return {name: GR.weighted_mse(a, b, value) for name, (value, _) in weights.items()}


def run_d2(case, unet, vae, alphas_cumprod, d2, batch, *, frames, latents, error=OOM, say=print):
    """One-step predictions (timesteps x noise seeds x CFG) of one case on its fixed V1 target.

    Returns ``(rows, image_rows, slice_rows, gallery, record)``: one row per condition (latent
    metrics), long image readouts, per-slice x0 errors joined with exposure, and decoded
    gallery-seed x0 / epsilon=0 slabs. Copy controls reuse D1's VAE(PRE) and FV0 latents.
    """
    family, engine, zs = case.family, case.engine, case.family.zs
    target = latents["V1"]
    weights = latent_weights(case)
    n = len(target)
    cond = engine.text[SC.global_prompts(case.train_flag)[0]][None].expand(n, -1, -1)
    uncond = engine.text[""][None].expand(n, -1, -1)
    sdf = torch.as_tensor(case.train_sdf)
    copies = {name: _mse(weights, latents[key], target) for name, key in (("copy_PRE", "PRE_VAE"), ("copy_fill", "FV0"))}
    post_valid = (case.post_valid & family.coverage)[zs]
    references = {"V1_decoded": frames["V1"][zs], "P0": frames["P0"][zs], "P1": frames["P1"][zs]}
    rows, image_rows, slice_rows, gallery, failures, first = [], [], [], {}, [], None
    for timestep in d2["timesteps"]:
        s, r, terms = noise_terms(alphas_cumprod, timestep)
        for seed in d2["noise_seeds"]:
            context = {"phase": "D2", "case": case.alias, "timestep": int(timestep), "noise_seed": int(seed),
                       "condition": "TRAIN_OBSERVED"}
            try:
                eps = torch.randn(target.shape, generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float32)
                z_t = s * target + r * eps
                began = time.perf_counter()
                (c, u), used = halving_batch(
                    lambda size, z_t=z_t, timestep=timestep: epsilon_pair(
                        unet, z_t, engine.z_pre, engine.m_pre, sdf, cond, uncond, timestep, size),
                    batch, error=error)
                if first is None:
                    first = time.perf_counter() - began
                    say(f"D2 {case.alias}: first one-step forward over {n} slices took {first:.1f}s")
                known = (z_t - r * eps) / s
                known_rel = float(torch.linalg.vector_norm((known - target).double())
                                  / torch.linalg.vector_norm(target.double()))
                zero = z_t / s
                zero_mse = _mse(weights, zero, target)
                difference = (c - u).numpy()
                norms = {name: GR.weighted_rms(difference, value) for name, (value, _) in weights.items()}
                norms["whole_crop"] = _rms(c - u)
                for scale in d2["guidance"]:
                    eps_hat = guided(c, u, scale)
                    x0 = (z_t - r * eps_hat) / s
                    x0_mse, eps_mse = _mse(weights, x0, target), _mse(weights, eps_hat, eps)
                    row = dict(context, guidance=float(scale), status="COMPLETE", batch=used,
                               known_noise_relative_l2=known_rel,
                               known_noise_pass=known_rel <= d2["known_noise_max_relative_l2"], **terms,
                               epsilon_mse_whole_crop=float(((eps_hat - eps) ** 2).mean()),
                               x0_mse_whole_crop=float(((x0 - target) ** 2).mean()),
                               zero_x0_mse_whole_crop=float(((zero - target) ** 2).mean()),
                               cfg_diff_rms_whole_crop=norms["whole_crop"],
                               cfg_amplified_rms_whole_crop=abs(scale - 1) * norms["whole_crop"],
                               noise_sha256=_sha(eps), label="TRAIN TARGET DENOISING - ORACLE CONDITION")
                    for name in weights:
                        row[f"epsilon_mse_{name}"] = eps_mse[name]
                        row[f"x0_mse_{name}"] = x0_mse[name]
                        row[f"zero_x0_mse_{name}"] = zero_mse[name]
                        row[f"x0_over_zero_{name}"] = (None if x0_mse[name] is None or not zero_mse[name]
                                                       else x0_mse[name] / zero_mse[name])
                        row[f"cfg_diff_rms_{name}"] = norms[name]
                        for copy_name, values in copies.items():
                            row[f"{copy_name}_x0_mse_{name}"] = values[name]
                    for region in ("core", "F"):
                        per = GR.slice_mse(x0.numpy(), target.numpy(), weights[region][0])
                        for index, value in enumerate(per):
                            exposure = case.exposure_rows[zs.start + index]
                            slice_rows.append(dict(context, guidance=float(scale), region=region, z=zs.start + index,
                                                   x0_mse=float(value) if np.isfinite(value) else None,
                                                   **{key: exposure[key] for key in (
                                                       "k1_draws", "i12_draws", "k1_group", "i12_group",
                                                       "real_ret_present")}))
                    image, stats = decode(vae, x0, batch)
                    frame = to_frame(image, family)[zs]
                    row["decode_pre_clamp"] = stats["all"]
                    for reference, array in references.items():
                        comparison = GR.Comparison(frame, array, post_valid, family.levels)
                        image_rows += comparison.read_all(case.slab_regions, guidance=float(scale),
                                                          reference=reference, pred="x0_hat", **context)
                    rows.append(row)
                    if int(seed) == int(d2["gallery_seed"]):
                        gallery[f"x0_t{timestep}_cfg{scale:g}"] = frame
                if int(seed) == int(d2["gallery_seed"]):
                    image, _ = decode(vae, zero, batch)
                    gallery[f"zero_t{timestep}"] = to_frame(image, family)[zs]
            except Exception as value:  # noqa: BLE001 - recorded per condition, never hidden
                failures.append(dict(context, error=_error(value)))
                rows += [dict(context, guidance=float(scale), status="FAILED", error=_error(value))
                         for scale in d2["guidance"]]
    record = {"phase": "D2", "case": case.alias,
              "attempted": len(d2["timesteps"]) * len(d2["noise_seeds"]) * len(d2["guidance"]),
              "complete": sum(row["status"] == "COMPLETE" for row in rows),
              "failed": sum(row["status"] == "FAILED" for row in rows), "failures": failures,
              "first_forward_seconds": first, "copy_controls_x0_mse": copies,
              "weights": {name: info for name, (_, info) in weights.items()},
              "target": "V1: fixed posterior sample (named stream) of the real POST, scaled",
              "condition": "TRAIN_OBSERVED", "prompt": SC.global_prompts(case.train_flag)[0],
              "train_flag": case.train_flag,
              "weights_validity": "block fraction of each region; cells whose whole 8x8 block is post_valid & U",
              "scope": "TRAIN target denoising with a post-operative (oracle) condition; not PRE-only sampling"}
    return rows, image_rows, slice_rows, gallery, record


# --------------------------------------------------------------------------------------------------- D3 ----

def executed_timesteps(scheduler, steps, t_start):
    probe = copy.deepcopy(scheduler)
    probe.set_timesteps(int(steps))
    offset = _start_index(probe.timesteps, t_start)
    return [int(t) for t in probe.timesteps[offset:]]


def snapshot_steps(count):
    """Step 1, ceil(N/2) and N of the executed suffix (1-based), fixed before sampling."""
    return sorted({1, math.ceil(count / 2), count})


@torch.no_grad()
def trajectory(engine, unet, scheduler, *, sdf, flag, seed, rho, t_start, steps, guidance, batch,
               init_source=None, snapshots=()):
    """``ImageSampler.run``'s sampling call with an optional separate initializer and x0 snapshots.

    Returns ``(latents float32 CPU, sampling metadata, {step: snapshot})``; nothing is decoded here.
    """
    kept, wanted = {}, set(snapshots)

    def keep(index, timestep, latents, epsilon, pred_original_sample):
        if index in wanted:
            kept[index] = {"timestep": int(timestep), "pred_original": pred_original_sample.float().cpu(),
                           "latents_rms": _rms(latents), "epsilon_rms": _rms(epsilon),
                           "finite": bool(torch.isfinite(pred_original_sample).all())}

    reference = next(unet.parameters())
    n = len(engine.z_pre)
    expand = lambda text: engine.text[text].to(reference.device, reference.dtype)[None].expand(n, -1, -1)
    latents, metadata = sample_image_only(
        unet, scheduler, source=engine.source, z_pre=engine.z_pre.to(reference.device, reference.dtype),
        m_pre=engine.m_pre, sdf=torch.as_tensor(sdf), noise=engine.noise(seed, rho), edit_region=engine.edit_region,
        embeddings_cond=expand(SC.global_prompts(flag)[0]), embeddings_uncond=expand(""),
        start_timestep=t_start, num_inference_steps=steps, guidance_scale=guidance, batch_size=batch, tv=None,
        init_source=init_source, step_callback=keep if wanted else None)
    return latents.float().cpu(), metadata, kept


def run_pair(run_member, batch, *, error=OOM):
    """FILL and ORACLE_INIT with one batch; an OOM in either reruns both at half the batch."""
    return halving_batch(lambda size: {name: run_member(name, size) for name in ("FILL", "ORACLE_INIT")},
                         batch, error=error)


def oracle_initializer(latents_v0, source, inserted):
    """POST posterior mean in inserted cells, the PRE-fill source latent elsewhere."""
    mask = torch.as_tensor(np.asarray(inserted, bool))[:, None]
    return torch.where(mask, torch.as_tensor(latents_v0, dtype=torch.float32), torch.as_tensor(source).float())


def decode_unit(vae, family, latents, batch, snapshots=None):
    """Raw/composed slabs and decoded x0 snapshots of one trajectory or initializer."""
    image, stats = decode(vae, latents, batch, region=GR.to_grid(family.field, family))
    raw = to_frame(image, family)[family.zs]
    composed = GR.compose_slab(raw, family)
    unit = {"raw": raw, "composed": composed, "raw_grid": image, "decode": stats, "latents": latents,
            "preserve_max": GR.preserve_check(composed, family), "snapshots": {}}
    for step, snap in (snapshots or {}).items():
        decoded, snap_stats = decode(vae, snap["pred_original"], batch)
        unit["snapshots"][step] = {"raw": to_frame(decoded, family)[family.zs], "decode": snap_stats,
                                   "timestep": snap["timestep"], "pred_original": snap["pred_original"],
                                   "latents_rms": snap["latents_rms"], "epsilon_rms": snap["epsilon_rms"]}
    return unit


def d3_regions(case):
    family, zs = case.family, case.family.zs
    regions = dict(case.slab_regions)
    regions["inserted_support"] = (case.inserted_support & family.field & family.coverage & family.support)[zs]
    regions["inserted_support_core"] = regions["inserted_support"] & case.slab_regions["core"]
    return regions


def unit_rows(case, name, unit, references, **context):
    """Raw vs raw and composed vs composed against fixed references on every D3 region."""
    regions, rows = d3_regions(case), []
    for reference, (ref_unit, valid) in references.items():
        for view in ("raw", "composed"):
            ref = ref_unit[view] if isinstance(ref_unit, dict) else ref_unit
            comparison = GR.Comparison(unit[view], ref, valid, case.family.levels)
            rows += comparison.read_all(regions, case=case.alias, phase="D3", unit=name, view=view,
                                        reference=reference, **context)
    return rows


def snapshot_rows(case, name, unit, references, **context):
    """Decoded x0 snapshots (raw) against fixed references on core, G and F only."""
    regions = {key: case.slab_regions[key] for key in ("core", "G", "F")}
    rows = []
    for step, snap in unit["snapshots"].items():
        for reference, (ref_unit, valid) in references.items():
            ref = ref_unit["raw"] if isinstance(ref_unit, dict) else ref_unit
            comparison = GR.Comparison(snap["raw"], ref, valid, case.family.levels)
            rows += comparison.read_all(regions, case=case.alias, phase="D3_snapshot", unit=name, step=step,
                                        timestep=snap["timestep"], reference=reference, **context)
    return rows


def historical_unit(case, unit):
    """The parent's common PRE-core MAE/SSIM vs POST for raw and composed of one unit."""
    family = case.family
    raw, composed = np.full(family.core.shape, np.nan, np.float32), family.source.copy()
    raw[family.zs], composed[family.zs] = unit["raw"], unit["composed"]
    return {view: GR.historical_core(image, family.coverage, family, case.arrays)
            for view, image in (("raw", raw), ("composed", composed))}


def run_d3_case(case, unet, vae, scheduler, d3, *, frames, latents, parent_unit=None, error=OOM, say=print):
    """Q0, the matched FILL/ORACLE_INIT pairs at each CFG and the DEPLOYED_ZERO replay of one case.

    Returns ``(units, records, rows)``; units hold arrays for saving and figures.
    """
    family, engine, zs = case.family, case.engine, case.family.zs
    executed = executed_timesteps(scheduler, d3["num_inference_steps"], d3["t_start"])
    steps = snapshot_steps(len(executed))
    post_valid = (case.post_valid & family.coverage)[zs]
    pre_valid = (family.support & family.coverage)[zs]
    fv0 = {"raw": frames["FV0"][zs], "composed": GR.compose_slab(frames["FV0"][zs], family)}
    v0 = {"raw": frames["V0"][zs], "composed": GR.compose_slab(frames["V0"][zs], family)}
    units, records, rows = {"FV0": fv0, "V0": v0}, {}, []
    init = None
    if case.inserted.any():
        init = oracle_initializer(latents["V0"], engine.source, case.inserted)
        q0 = decode_unit(vae, family, init, d3["batch"])
        units["Q0"] = q0
        records["Q0"] = {"status": "COMPLETE", "latent_sha256": _sha(init), "decode": q0["decode"],
                         "preserve_max": q0["preserve_max"], "historical_core": historical_unit(case, q0),
                         "definition": "decode of the ORACLE_INIT initializer latent, no noise and no UNet"}
    else:
        records["Q0"] = {"status": "NA", "na_reason": "NO_ORACLE_CELLS"}
    references = {"P0": (frames["P0"][zs], post_valid), "V0": (v0, post_valid), "FV0": (fv0, pre_valid),
                  "F0": (family.source[zs], pre_valid)}
    if "Q0" in units:
        references["Q0"] = (units["Q0"], pre_valid)
    rows += unit_rows(case, "Q0", units["Q0"], {k: v for k, v in references.items() if k != "Q0"},
                      guidance=None, condition="none", initializer="ORACLE_INIT") if "Q0" in units else []
    rows += unit_rows(case, "FV0", fv0, {"P0": references["P0"], "V0": references["V0"]},
                      guidance=None, condition="none", initializer="FILL")
    common = {"seed": d3["seed"], "rho": d3["rho"], "t_start": d3["t_start"], "steps": d3["num_inference_steps"]}

    def finish(key, result, used, guidance, condition, initializer, extra=None):
        latents_out, metadata, snaps = result
        unit = decode_unit(vae, family, latents_out, used, snaps)
        units[key] = unit
        records[key] = {"status": "COMPLETE", "batch": used, "guidance": guidance, "condition": condition,
                        "initializer": initializer, "sampling": metadata, "snapshot_steps": steps,
                        "snapshot_timesteps": {str(k): v["timestep"] for k, v in unit["snapshots"].items()},
                        "decode": unit["decode"], "preserve_max": unit["preserve_max"],
                        "preserve_within_1e-6": unit["preserve_max"] is None or unit["preserve_max"] <= 1e-6,
                        "latent_sha256": _sha(latents_out), "historical_core": historical_unit(case, unit),
                        **(extra or {})}
        context = {"guidance": guidance, "condition": condition, "initializer": initializer}
        rows.extend(unit_rows(case, key, unit, references, **context))
        rows.extend(snapshot_rows(case, key, unit, {name: references[name] for name in ("P0", "V0", "FV0")},
                                  **context))

    if case.train_sdf is None:
        for guidance in d3["guidance"]:
            for name in ("FILL", "ORACLE_INIT"):
                records[f"{name}_cfg{guidance:g}"] = {"status": "BLOCKED", "na_reason": case.train_status}
    else:
        for guidance in d3["guidance"]:
            def member(name, size, guidance=guidance):
                if name == "ORACLE_INIT" and init is None:
                    return None
                return trajectory(engine, unet, copy.deepcopy(scheduler), sdf=case.train_sdf, flag=case.train_flag,
                                  guidance=guidance, batch=size, init_source=init if name == "ORACLE_INIT" else None,
                                  snapshots=steps, **common)
            began = time.perf_counter()
            try:
                results, used = run_pair(member, d3["batch"], error=error)
            except Exception as value:  # noqa: BLE001 - the pair is recorded as failed, never replaced
                for name in ("FILL", "ORACLE_INIT"):
                    records[f"{name}_cfg{guidance:g}"] = {"status": "FAILED", "error": _error(value),
                                                          "guidance": guidance}
                continue
            say(f"D3 {case.alias} CFG {guidance:g}: FILL + ORACLE_INIT at batch {used} in "
                f"{time.perf_counter() - began:.0f}s")
            for name, result in results.items():
                key = f"{name}_cfg{guidance:g}"
                if result is None:
                    records[key] = {"status": "NA", "na_reason": "NO_ORACLE_CELLS", "guidance": guidance}
                    continue
                finish(key, result, used, guidance, "TRAIN_OBSERVED", name,
                       {"pair_batch": used, "oracle_cells": case.oracle_record if name == "ORACLE_INIT" else None})
            fill, oracle = units.get(f"FILL_cfg{guidance:g}"), units.get(f"ORACLE_INIT_cfg{guidance:g}")
            if fill is not None and oracle is not None:
                rows.extend(unit_rows(case, f"FILL_vs_ORACLE_cfg{guidance:g}", fill,
                                      {"ORACLE_INIT": (oracle, pre_valid)}, guidance=guidance,
                                      condition="TRAIN_OBSERVED", initializer="FILL_vs_ORACLE"))
    replay_key = f"REPLAY_DEPLOYED_ZERO_cfg{d3['replay_guidance']:g}"
    parent_batch = parent_unit["batch"] if isinstance(parent_unit, dict) and parent_unit.get("batch") else d3["batch"]
    try:
        result, used = halving_batch(
            lambda size: trajectory(engine, unet, copy.deepcopy(scheduler), sdf=family.latent["zero"],
                                    flag=case.declared_flag, guidance=d3["replay_guidance"], batch=size,
                                    snapshots=steps, **common),
            parent_batch, error=error)
        comparison = {"parent_available": isinstance(parent_unit, dict), "parent_batch": parent_batch}
        finish(replay_key, result, used, d3["replay_guidance"], "DEPLOYED_ZERO", "FILL", {"parent": comparison})
        if isinstance(parent_unit, dict):
            unit = units[replay_key]
            grid = np.abs(unit["raw_grid"].astype(np.float64) - parent_unit["raw_grid"])
            composed = np.abs(unit["composed"].astype(np.float64) - parent_unit["image"][zs])
            comparison.update(same_batch=used == parent_batch, raw_grid_max_abs=float(grid.max()),
                              raw_grid_mean_abs=float(grid.mean()), composed_max_abs=float(composed.max()),
                              composed_mean_abs_in_F=float(composed[case.slab_regions["F"]].mean()),
                              parent_historical_core=historical_unit(
                                  case, {"raw": parent_unit["raw_image"][zs], "composed": parent_unit["image"][zs]}),
                              reading="bit identity is not required across runtime/batch; the spread is measured")
    except Exception as value:  # noqa: BLE001
        records[replay_key] = {"status": "FAILED", "error": _error(value)}
    return units, records, rows
