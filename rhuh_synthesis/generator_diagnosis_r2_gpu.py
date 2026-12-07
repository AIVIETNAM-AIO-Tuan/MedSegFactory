"""GPU steps of EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2 (card §7.3, §8, §9, §10, §12): inference only.

Every model call here runs under ``torch.no_grad`` on a UNet in eval mode; bounded training lives in
``generator_diagnosis_r2_learning``. ``case`` objects come from ``generator_diagnostics_launch.build_case``
and carry ``engine`` (``ImageSampler``) and ``r2`` (built by ``case_regions`` then ``case_latents``).

Names follow the card: ``zF`` scaled PRE-fill posterior mean (``engine.source``), ``zP`` scaled POST
posterior mean (r1 V0 latent), ``zS`` the fixed POST posterior sample (r1 V1 latent, stream
``POSTERIOR_STREAM + alias``), ``E`` edit cells, ``V`` whole-block POST-valid cells, ``O = E & V``.
Oracle and TRAIN_OBSERVED rows use post-operative information: TRAIN diagnostics, never PRE-only.
"""
import copy
import math
import time
from types import SimpleNamespace

import numpy as np
import torch

from . import generator_diagnosis_r2_metrics as MT
from . import generator_diagnosis_r2_regions as RR
from . import generator_diagnosis_r2_sampler as SR
from . import generator_diagnostics_gpu as GPU
from . import generator_diagnostics_regions as GR
from . import scaffold_conditioning as SC
from .sampling import _noised
from .working_grid import image_back

OOM = GPU.OOM
P1_CELLS = ("F-P", "O-P", "F-O", "O-O")
INTERVENTIONS = ("C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7")
INTERVENTION_TEXT = {
    "C0": "correct PRE bundle, TRAIN_OBSERVED SDF and prompt (baseline)",
    "C1": "empty prompt (the text-dropout path of training); PRE channels kept",
    "C2": "flipped rET flag in the prompt (contradictory-scenario diagnostic)",
    "C3": "SDF channel all zero: the cache's missing-point sentinel (sensitivity, maybe OOD)",
    "C4": "SDF of the anchor point shifted +10 mm along RAS +X (patient right), same grid/validity",
    "C5": "donor TRAIN PRE image + PRE mask (paired donor), OOD stress test",
    "C6": "donor PRE image only, own PRE mask (contradictory input), OOD stress test",
    "C7": "donor PRE mask only, own PRE image (contradictory input), OOD stress test",
}
FULL_ROIS = ("C", "G_O", "F_O", "C_small", "G_small", "Eband_0-3mm", "Eband_>3-6mm", "Eband_>6-12mm", "Eband_>12mm")


def _pick(rois, *names):
    return {name: rois[name] for name in names if name in rois}


# ------------------------------------------------------------------------------------------- case inputs ----

def case_regions(case, cfg):
    """CPU regions of one built case (card §5.2, §8.1, §10.3); stored on ``case.r2``. No output is read."""
    reg = cfg["regions"]
    cell = reg["cell"]
    family = case.family
    E, V, O = RR.latent_masks(case, cell)
    regions, region_record = RR.restoration_regions(case, O, cell)
    bands, band_rois, band_record = RR.band_regions(case, E, O, reg["band_edges_mm"], cell)
    small, E_small, small_record = RR.field_small(case, margin_mm=reg["f_small_margin_mm"], cell=cell)
    O_small = E_small & V
    support_small = GR.frame_support(O_small, family, cell) & RR.common_valid(case)
    regions.update(core=case.full_regions["core"], F=case.full_regions["F"],
                   C_small=case.full_regions["core"] & support_small, G_small=case.full_regions["G"] & support_small)
    regions.update(band_rois)
    spacing = family.spacing
    small_record.update(
        C_small_voxels=int(regions["C_small"].sum()), G_small_voxels=int(regions["G_small"].sum()),
        O_small_cells=int(O_small.sum()), O_cells=int(O.sum()),
        new_latent_anchor_cells=int((E & ~E_small).sum()),
        new_latent_anchor_ml=RR._ml(GR.frame_support(E & ~E_small, family, cell).sum(), spacing),
        comparison_status=("INVALID_COMPARISON" if min(regions["C_small"].sum(), regions["G_small"].sum())
                           < reg["min_voxels"] else "VALID"),
        not_implemented="'where target POST differs from PRE' readout: no threshold is registered in the card")
    condition = RR.condition_support(case.R_train, small, E_small, family, cell,
                                     threshold=cfg["effects"]["condition_outside_edit"])
    p1 = cfg["p1"]
    slices, slice_record = RR.p1_slices(case, bands, quantiles=p1["quantiles"], limit=p1["slices_per_case"],
                                        band_mm=p1["band_mm"], edges=reg["band_edges_mm"], salt=p1["slice_salt"])
    valid = RR.common_valid(case)
    latent_rois = {name: GR.latent_weights(regions[name], valid, family, cell)[0]
                   for name in ("C", "G_O", "F_O", "outside_F", "C_small", "G_small")}
    for value, name in enumerate(RR.BANDS, start=1):
        latent_rois["Eband_" + name] = ((bands == value) & V).astype(np.float64)
    case.r2 = SimpleNamespace(
        E=E, V=V, O=O, regions=regions, region_record=region_record, bands=bands, band_record=band_record,
        F_small=small, E_small=E_small, O_small=O_small, field_small=small_record, condition_support=condition,
        p1_slices=slices, p1_record=slice_record, latent_rois=latent_rois,
        post_valid_slab=valid[family.zs], pre_valid_slab=(family.support & family.coverage)[family.zs],
        zF=None, zP=None, zS=None, frames=None, d1=None)
    return case.r2


def region_summary(case):
    """Counts, mL and fractions of every r2 ROI (no arrays, no identifiers)."""
    r2, family = case.r2, case.family
    return {"regions": r2.region_record, "bands": r2.band_record, "field_small": r2.field_small,
            "condition_support_R_train": r2.condition_support, "p1_slices": r2.p1_record,
            "latent_cells": {"E": int(r2.E.sum()), "V": int(r2.V.sum()), "O": int(r2.O.sum()),
                             "E_small": int(r2.E_small.sum()), "O_small": int(r2.O_small.sum())},
            "roi_voxels": {name: int(mask.sum()) for name, mask in r2.regions.items()},
            "roi_ml": {name: RR._ml(mask.sum(), family.spacing) for name, mask in r2.regions.items()},
            "latent_roi_weight": {name: float(np.sum(w)) for name, w in r2.latent_rois.items()}}


def case_latents(case, vae, batch):
    """r1 D1 frames/latents (P1, V0, V1, F1, FV0, PRE_VAE, P0, F0, PRE) plus Q0 = decode(where(O, zP, zF))."""
    frames, latents, record, rows = GPU.run_d1(case, vae, batch)
    r2 = case.r2
    q0 = torch.where(torch.as_tensor(r2.O)[:, None], latents["V0"].float(), latents["FV0"].float())
    image, stats = GPU.decode(vae, q0, batch)
    frames["Q0"] = GPU.to_frame(image, case.family)
    r2.zF, r2.zP, r2.zS = latents["FV0"].float(), latents["V0"].float(), latents["V1"].float()
    r2.frames = frames
    r2.d1 = {"record": record, "rows": rows, "q0_decode": stats, "q0_sha256": SR.tensor_sha(q0),
             "latent_sha256": {"zF": SR.tensor_sha(r2.zF), "zP": SR.tensor_sha(r2.zP), "zS": SR.tensor_sha(r2.zS)}}
    return r2


def pairing_record(case):
    """Target-condition pairing of one case: one alias, one slab, one grid; hashes of every tensor."""
    engine, r2, family = case.engine, case.r2, case.family
    length = family.slices
    shapes = {"z_pre": list(engine.z_pre.shape), "m_pre": list(engine.m_pre.shape),
              "train_sdf": list(np.shape(case.train_sdf)) if case.train_sdf is not None else None,
              "zF": list(r2.zF.shape), "zP": list(r2.zP.shape), "zS": list(r2.zS.shape),
              "edit_region": list(engine.edit_region.shape)}
    grid = tuple(engine.z_pre.shape[2:])
    ok = (engine.z_pre.shape[:2] == (length, 4) and engine.m_pre.shape[:2] == (length, 3)
          and tuple(engine.m_pre.shape[2:]) == grid and all(tuple(t.shape) == (length, 4, *grid)
                                                            for t in (r2.zF, r2.zP, r2.zS))
          and (case.train_sdf is None or tuple(np.shape(case.train_sdf)) == (length, 1, *grid))
          and np.array_equal(engine.edit_region[:, 0].numpy(), r2.E)
          and engine.indices == list(range(family.zs.start, family.zs.stop)))
    stats = {name: {"mean": float(t.mean()), "std": float(t.std())} for name, t in
             (("z_pre", engine.z_pre), ("zF", r2.zF), ("zP", r2.zP), ("zS", r2.zS))}
    return {"case": case.alias, "slab": [family.start, family.slices], "shapes": shapes, "pass": bool(ok),
            "sha256": {"z_pre": SR.tensor_sha(engine.z_pre), "m_pre": SR.tensor_sha(engine.m_pre),
                       "train_sdf": None if case.train_sdf is None else SR.tensor_sha(torch.as_tensor(case.train_sdf)),
                       **r2.d1["latent_sha256"]},
            "scaled_latent_statistics": stats,
            "rule": "every tensor from the same case object, family slab and crop; E equals the sampler edit cells"}


# ------------------------------------------------------------------------------------------------ P0 ----

def known_noise(target, alphas, timestep, seed, tolerance):
    """Analytic inversion z_t -> epsilon (fp32); relative L2 must not exceed ``tolerance``."""
    s, r, terms = GPU.noise_terms(alphas, timestep)
    eps = torch.randn(target.shape, generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float32)
    z_t = s * target + r * eps
    back = (z_t - s * target) / r
    relative = float(torch.linalg.vector_norm(back - eps) / torch.linalg.vector_norm(eps))
    return {"timestep": int(timestep), "seed": int(seed), "relative_l2": relative, "pass": relative <= tolerance,
            **terms}


def _expand(engine, text, like):
    return engine.text[text].to(like.device, like.dtype)[None].expand(len(engine.z_pre), -1, -1)


@torch.no_grad()
def first_step(case, unet, scheduler, *, init, anchor, seed, rho, t_start, steps, guidance, batch, sdf, flag):
    """The sampler's first step (input, epsilon, x0) without running the rest of the trajectory."""
    r2, engine = case.r2, case.engine
    initial, anchored = SR.roles(init, anchor, zF=r2.zF, zP=r2.zP, V=r2.V, O=r2.O)
    ref = next(unet.parameters())
    try:
        SR.sample_roles(unet, copy.deepcopy(scheduler), initial=initial, anchor=anchored, composition=r2.zF,
                        z_pre=engine.z_pre.to(ref.device, ref.dtype), m_pre=engine.m_pre, sdf=torch.as_tensor(sdf),
                        noise=engine.noise(seed, rho), edit_region=torch.as_tensor(r2.E)[:, None],
                        embeddings_cond=_expand(engine, SC.global_prompts(flag)[0], ref),
                        embeddings_uncond=_expand(engine, "", ref), start_timestep=t_start, num_inference_steps=steps,
                        guidance_scale=guidance, batch_size=batch, step_callback=SR.stop_after_first)
    except SR.StopAfterFirst as stop:
        return stop.values, initial, anchored
    raise RuntimeError("The sampler did not stop after its first step")


def _compare(a, b):
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    denominator = float(torch.linalg.vector_norm(b))
    return {"max_abs": float((a - b).abs().max()), "relative_l2": float(torch.linalg.vector_norm(a - b)) /
            denominator if denominator > 0 else None, "reference_rms": float(b.pow(2).mean().sqrt()),
            "bitwise_equal": bool(torch.equal(a, b))}


@torch.no_grad()
def parity_checks(case, unet, scheduler, d, tolerances):
    """P0 on the real model (card §7.2-7.3): first-step direct forward vs sampler at CFG 1 and 7.5,
    initial-hash equality across anchors and the anchor masks ``(~E) & V`` (never ``~(E & V)``)."""
    r2, engine = case.r2, case.engine
    sdf, flag = case.train_sdf, case.train_flag
    common = {"seed": d["seed"], "rho": d["rho"], "t_start": d["t_start"], "steps": d["num_inference_steps"],
              "batch": d["batch"], "sdf": sdf, "flag": flag}
    ref = next(unet.parameters())
    checks, inputs = {}, {}
    for guidance in (1.0, 7.5):
        values, initial, _anchored = first_step(case, unet, scheduler, init="FILL", anchor="PRE", guidance=guidance,
                                                **common)
        z_t = values["latents"]
        cond, uncond = GPU.epsilon_pair(unet, z_t, engine.z_pre, engine.m_pre, torch.as_tensor(sdf),
                                        _expand(engine, SC.global_prompts(flag)[0], ref).cpu(),
                                        _expand(engine, "", ref).cpu(), d["t_start"], d["batch"])
        direct = GPU.guided(cond, uncond, guidance)
        result = _compare(values["epsilon"], direct)
        result["pass"] = (result["relative_l2"] is not None and result["relative_l2"] <= tolerances["parity_relative_l2"]
                          and result["max_abs"] <= tolerances["parity_max_abs"])
        if guidance == 1.0:
            result["cfg1_conditional_exact"] = bool(torch.equal(values["epsilon"].float(), cond.float()))
            result["pass"] = result["pass"] and result["cfg1_conditional_exact"]
        checks[f"direct_vs_sampler_cfg{guidance:g}"] = result
    for init in ("FILL", "ORACLE"):
        for anchor in ("PRE", "POST_VALID", "RELEASE"):
            values, initial, _anchored = first_step(case, unet, scheduler, init=init, anchor=anchor, guidance=1.0,
                                                    **common)
            inputs[(init, anchor)] = values["latents"].float()
        noise = engine.noise(d["seed"], d["rho"])
        initial, _ = SR.roles(init, "PRE", zF=r2.zF, zP=r2.zP, V=r2.V, O=r2.O)
        before = _noised(scheduler, initial, noise, d["t_start"])
        E = torch.as_tensor(r2.E)[:, None].expand_as(before)
        V = torch.as_tensor(r2.V)[:, None].expand_as(before)
        pre, post, release = (inputs[(init, a)] for a in ("PRE", "POST_VALID", "RELEASE"))
        post_target = _noised(scheduler, torch.where(torch.as_tensor(r2.V)[:, None], r2.zP, r2.zF), noise,
                              d["t_start"])
        outside_v = ~E & V
        # sampler tensors against each other: exact; against a CPU recomputation: within 1e-6 (device arithmetic)
        entry = {
            "release_equals_pre_at_step1": bool(torch.equal(release, pre)),
            "post_valid_inside_E_equals_pre": bool(torch.equal(post[E], pre[E])),
            "post_valid_outside_E_not_V_equals_pre": bool(torch.equal(post[~E & ~V], pre[~E & ~V])),
            "pre_vs_cpu_z_init_t_max_abs": float((pre - before).abs().max()),
            "post_outside_E_and_V_vs_cpu_post_anchor_max_abs":
                float((post[outside_v] - post_target[outside_v]).abs().max()) if bool(outside_v.any()) else 0.0,
            "outside_E_and_V_cells": int((~torch.as_tensor(r2.E) & torch.as_tensor(r2.V)).sum()),
            "mask_rule": "(~E) & V receives the POST anchor; E keeps the forward-noised initial; never ~(E & V)"}
        entry["pass"] = (entry["release_equals_pre_at_step1"] and entry["post_valid_inside_E_equals_pre"]
                         and entry["post_valid_outside_E_not_V_equals_pre"]
                         and entry["pre_vs_cpu_z_init_t_max_abs"] <= 1e-6
                         and entry["post_outside_E_and_V_vs_cpu_post_anchor_max_abs"] <= 1e-6)
        checks[f"anchors_{init}"] = entry
    return checks


# ------------------------------------------------------------------------------------------------ P1 ----

def _rows_of(case, slices):
    start = case.family.start
    return [int(z) - start for z in slices]


@torch.no_grad()
def one_step(unet, scheduler, *, base, noise, timestep, rows, z_pre, m_pre, sdf, cond, uncond, guidance, batch):
    """Step-1 epsilon and x0 of a clean base at one timestep on slab rows (the sampler's 2B rows per chunk).

    ``z_pre/m_pre/sdf/cond/uncond`` are already the selected rows; ``base`` and ``noise`` the full slab.
    """
    scheduler = copy.deepcopy(scheduler)
    z_t = _noised(scheduler, base, noise, timestep)[rows]
    eps_c, eps_u = GPU.epsilon_pair(unet, z_t, z_pre, m_pre, sdf, cond, uncond, timestep, batch)
    eps = GPU.guided(eps_c, eps_u, guidance)
    s, r, terms = GPU.noise_terms(scheduler.alphas_cumprod, timestep)
    x0 = (z_t - r * eps) / s
    if not (bool(torch.isfinite(eps).all()) and bool(torch.isfinite(x0).all())):
        raise FloatingPointError("Non-finite one-step epsilon/x0")
    return z_t, eps, x0, terms


def p1_inputs(case, spec, *, donor=None, c4_sdf=None):
    """Clean base, noise, conditions and POST-base cells of one P1 condition (card §8.2-8.4).

    ``spec``: cell (F-P/O-P/F-O/O-O), timestep, seed, rho, target (mean/sample), intervention (C0-C7).
    Returns ``(inputs, record)``; ``inputs`` holds full-slab ``base``/``noise`` and row-level conditions.
    """
    r2, engine = case.r2, case.engine
    rows = _rows_of(case, r2.p1_slices)
    target = r2.zP if spec["target"] == "mean" else r2.zS
    inside, outside = spec["cell"].split("-")
    initial, anchored = SR.context_inputs(inside, outside, zF=r2.zF, zP=target, E=r2.E, V=r2.V, O=r2.O)
    E = torch.as_tensor(r2.E)[:, None]
    base = torch.where(E, initial, anchored)
    post_base = np.zeros(r2.E.shape, bool)
    if inside == "O":
        post_base |= r2.O
    if outside == "O":
        post_base |= ~r2.E & r2.V
    flag = case.train_flag
    prompt = SC.global_prompts(flag)[0]
    sdf = torch.as_tensor(case.train_sdf)[rows]
    z_pre, m_pre = engine.z_pre[rows], engine.m_pre[rows]
    intervention = spec.get("intervention", "C0")
    status, reason = "READY", ""
    if intervention == "C1":
        prompt = ""
    elif intervention == "C2":
        prompt = SC.global_prompts(1 - flag)[0]
    elif intervention == "C3":
        sdf = torch.zeros_like(sdf)
    elif intervention == "C4":
        if c4_sdf is None:
            status, reason = "NA", "shifted TRAIN_OBSERVED SDF unavailable"
        else:
            sdf = torch.as_tensor(c4_sdf)[rows]
    elif intervention in ("C5", "C6", "C7"):
        if donor is None or donor.get("status") != "READY":
            status, reason = "NA", (donor or {}).get("na_reason", "donor unavailable")
        else:
            if intervention in ("C5", "C6"):
                z_pre = donor["z_pre"]
            if intervention in ("C5", "C7"):
                m_pre = donor["m_pre"]
    text = lambda name: engine.text[name].float()[None].expand(len(rows), -1, -1)
    inputs = {"base": base, "noise": engine.noise(spec["seed"], spec["rho"]), "rows": rows, "z_pre": z_pre,
              "m_pre": m_pre, "sdf": sdf, "cond": text(prompt), "uncond": text(""), "target": target,
              "post_base": post_base}
    record = {"status": status, "na_reason": reason, "prompt": prompt,
              "initial_sha256": SR.tensor_sha(initial), "anchor_sha256": SR.tensor_sha(anchored),
              "base_after_context_sha256": SR.tensor_sha(base), "post_base_cells": int(post_base.sum()),
              "z_pre_sha256": SR.tensor_sha(z_pre), "m_pre_sha256": SR.tensor_sha(m_pre), "sdf_sha256": SR.tensor_sha(sdf)}
    return inputs, record


def p1_rows(case, vae, inputs, z_t, eps, x0, *, context, batch, keep=False):
    """Latent x0/epsilon errors per ROI and decoded in-plane image errors vs V0 on the P1 slices.

    ``keep=True`` also returns the decoded x0 frames of the P1 slices (``extra["image"]``) for a figure.
    """
    r2, family = case.r2, case.family
    rows_idx = inputs["rows"]
    slices = r2.p1_slices
    noise = inputs["noise"][rows_idx].numpy()
    target = inputs["target"][rows_idx].numpy()
    zP = r2.zP[rows_idx].numpy()
    a, e = x0.numpy(), eps.numpy()
    post_base = inputs["post_base"][rows_idx]
    out = []
    for name, weights in r2.latent_rois.items():
        w = np.asarray(weights)[rows_idx]
        wp = w * post_base
        out.append(dict(context, space="latent", region=name, weight=float(w.sum()),
                        x0_mse=GR.weighted_mse(a, target, w), x0_mse_vs_V0=GR.weighted_mse(a, zP, w),
                        eps_mse_post_base=GR.weighted_mse(e, noise, wp), post_base_weight=float(wp.sum()),
                        eps_na_reason="" if wp.sum() > 0 else
                        "no POST-base cells: the sampled epsilon is not a POST target here"))
    grid, stats = GPU.decode(vae, x0, batch)
    pred = image_back(grid, family.crop, family.core.shape[1:])
    reference = r2.frames["V0"][slices]
    valid = RR.common_valid(case)[slices]
    rois = {name: r2.regions[name][slices] for name in ("C", "G_O", "F_O", "outside_F")}
    rois.update({name: mask[slices] for name, mask in r2.regions.items() if name.startswith(("Eband_", "Fband_"))})
    out.extend(MT.slice_readout(pred, reference, valid, rois, family.spacing[1:], space="image", reference="V0",
                                **context))
    extra = {"decode": stats}
    if keep:
        extra["image"] = pred.astype(np.float32)
    return out, extra


def p1_condition(case, unet, scheduler, vae, spec, *, batch, donor=None, c4_sdf=None, keep=False):
    """One P1 forward condition: ``(rows, record)``; NA conditions return no rows and their reason.

    ``keep=True`` adds the decoded x0 of the P1 slices as ``record["image"]`` (a figure input, never saved
    in the JSON record by the launcher).
    """
    inputs, record = p1_inputs(case, spec, donor=donor, c4_sdf=c4_sdf)
    context = {"stage": "P1", "case": case.alias, "cell": spec["cell"], "timestep": spec["timestep"],
               "seed": spec["seed"], "noise": "AR" if spec["rho"] else "iid", "rho": spec["rho"],
               "target": spec["target"], "intervention": spec.get("intervention", "C0"),
               "family": spec["family"], "replay": spec.get("replay", 0), "condition_id": spec["id"],
               "condition": "TRAIN_OBSERVED_ORACLE"}
    if record["status"] != "READY":
        return [], dict(record, **context)
    began = time.perf_counter()
    z_t, eps, x0, terms = one_step(unet, scheduler, base=inputs["base"], noise=inputs["noise"],
                                   timestep=spec["timestep"], rows=inputs["rows"], z_pre=inputs["z_pre"],
                                   m_pre=inputs["m_pre"], sdf=inputs["sdf"], cond=inputs["cond"],
                                   uncond=inputs["uncond"], guidance=spec["guidance"], batch=batch)
    rows, extra = p1_rows(case, vae, inputs, z_t, eps, x0, context=context, batch=batch, keep=keep)
    record.update(context, status="COMPLETE", z_t_sha256=SR.tensor_sha(z_t), eps_sha256=SR.tensor_sha(eps),
                  x0_sha256=SR.tensor_sha(x0), noise_sha256=SR.tensor_sha(inputs["noise"]), **terms,
                  seconds=time.perf_counter() - began, **extra)
    return rows, record


def shifted_sdf(case, parent_cfg, shift_ras_mm):
    """C4: the TRAIN_OBSERVED SDF of the anchor point shifted in RAS mm, rebuilt on the same grid."""
    anchor = getattr(case, "anchor", None)
    if not anchor or anchor.get("proposed_primary_centre_ras_mm") is None:
        return None, {"status": "NA", "na_reason": "no primary point"}
    moved = dict(anchor, proposed_primary_centre_ras_mm=(np.asarray(anchor["proposed_primary_centre_ras_mm"], float)
                                                         + np.asarray(shift_ras_mm, float)).tolist())
    sdf, _, record = GR.train_condition(case.arrays, moved, case.family, parent_cfg)
    if sdf is None:
        return None, {"status": "NA", "na_reason": record["status"]}
    return sdf, {"status": "READY", "shift_RAS_mm": list(map(float, shift_ras_mm)),
                 "axis_note": "RAS +X is patient right (not screen left)", "train_record_status": record["status"]}


def encode_grid(vae, grid, batch):
    """``ImageSampler``'s PRE encoder on an already cropped ``[N, H, W]`` grid in [0, 1]."""
    from .model import encode_pre_image

    parts = []
    for start in range(0, len(grid), batch):
        value = torch.from_numpy(np.ascontiguousarray(grid[start:start + batch], np.float32))[:, None]
        parts.append(encode_pre_image(vae, value).float().cpu())
    return torch.cat(parts)


def donor_payload(case, donor_alias, donor_arrays, vae, parent_cfg, *, batch, cell, slices=None):
    """C5-C7 donor tensors on the query's P1 slices (or ``slices``, e.g. the whole family slab for P3-C),
    mapped by relative PRE superior extent (card §8.4). Any unmapped plane makes the payload NA."""
    query = case.r2.p1_slices if slices is None else [int(z) for z in slices]
    mapping = RR.map_planes(query, case.arrays, donor_arrays)
    record = {"query": case.alias, "donor": donor_alias, "planes": mapping, "query_planes": len(query)}
    if any(row["status"] != "OK" for row in mapping):
        return dict(record, status="NA", na_reason=next(row["na_reason"] for row in mapping if row["status"] != "OK"))
    planes = [row["donor_z"] for row in mapping]
    z_pre, m_pre, crop = RR.donor_inputs(donor_arrays, planes, parent_cfg["geometry"],
                                         lambda grid: encode_grid(vae, grid, batch), cell=cell)
    record.update(crop)
    return dict(record, status="READY", z_pre=z_pre, m_pre=m_pre, z_pre_sha256=SR.tensor_sha(z_pre),
                m_pre_sha256=SR.tensor_sha(m_pre))


# ------------------------------------------------------------------------------------------ trajectories ----

@torch.no_grad()
def trajectory(case, unet, scheduler, *, init, anchor, seed, t_start, steps, rho, guidance, batch, sdf, flag,
               tv=None, E=None, O=None, prompt=None, snapshots=True, curve_rois=("C", "G_O"), z_pre=None,
               m_pre=None):
    """One full-slab role trajectory; returns latents, metadata, x0 snapshots and per-step latent errors.

    ``z_pre``/``m_pre`` replace the PRE condition tensors only (P3-C donor interventions); the initializer,
    anchor, composition, noise, edit cells and readouts stay the query's own.
    """
    r2, engine = case.r2, case.engine
    E = r2.E if E is None else np.asarray(E, bool)
    O = r2.O if O is None else np.asarray(O, bool)
    z_pre = engine.z_pre if z_pre is None else torch.as_tensor(z_pre).float()
    m_pre = engine.m_pre if m_pre is None else torch.as_tensor(m_pre).float()
    if tuple(z_pre.shape) != tuple(engine.z_pre.shape) or tuple(m_pre.shape) != tuple(engine.m_pre.shape):
        raise ValueError("Replacement PRE condition tensors must keep the query slab shape")
    initial, anchored = SR.roles(init, anchor, zF=r2.zF, zP=r2.zP, V=r2.V, O=O)
    ref = next(unet.parameters())
    executed = SR.executed(scheduler, steps, t_start)
    wanted = set(SR.snapshot_steps(len(executed))) if snapshots else set()
    kept, curve = {}, []
    target = r2.zP.numpy()
    weights = {name: r2.latent_rois[name] for name in curve_rois}

    def keep(index, timestep, latents, epsilon, pred_original_sample):
        x0 = pred_original_sample.float().cpu()
        row = {"step": index, "timestep": int(timestep), "finite": bool(torch.isfinite(x0).all())}
        for name, w in weights.items():
            row[f"x0_mse_{name}"] = GR.weighted_mse(x0.numpy(), target, w)
        curve.append(row)
        if index in wanted:
            kept[index] = {"timestep": int(timestep), "pred_original": x0}

    text = SC.global_prompts(flag)[0] if prompt is None else prompt
    out = SR.sample_roles(unet, copy.deepcopy(scheduler), initial=initial, anchor=anchored, composition=r2.zF,
                          z_pre=z_pre.to(ref.device, ref.dtype), m_pre=m_pre, sdf=torch.as_tensor(sdf),
                          noise=engine.noise(seed, rho), edit_region=torch.as_tensor(E)[:, None],
                          embeddings_cond=_expand(engine, text, ref), embeddings_uncond=_expand(engine, "", ref),
                          start_timestep=t_start, num_inference_steps=steps, guidance_scale=guidance,
                          batch_size=batch, tv=tv, step_callback=keep)
    return {"final": out["final"].float().cpu(), "old_contract": out["old_contract"].float().cpu(),
            "metadata": out["metadata"], "snapshots": kept, "curve": curve,
            "initial_sha256": SR.tensor_sha(initial), "executed": executed, "snapshot_steps": sorted(wanted)}


def decode_unit(case, vae, result, batch, *, before_final=True, snapshots=True):
    """Decoded slabs: ``raw`` (old contract, the r1 "raw"), ``raw_before_final`` and ``composed``."""
    family = case.family
    field = GR.to_grid(family.field, family)
    raw_grid, raw_stats = GPU.decode(vae, result["old_contract"], batch, region=field)
    raw = GPU.to_frame(raw_grid, family)[family.zs]
    unit = {"raw": raw, "raw_grid": raw_grid, "composed": GR.compose_slab(raw, family),
            "decode": {"raw": raw_stats}, "snapshots": {}}
    unit["preserve_max"] = GR.preserve_check(unit["composed"], family)
    if before_final:
        grid, stats = GPU.decode(vae, result["final"], batch, region=field)
        unit["raw_before_final"] = GPU.to_frame(grid, family)[family.zs]
        unit["decode"]["raw_before_final"] = stats
    for step, snap in (result["snapshots"].items() if snapshots else ()):
        grid, stats = GPU.decode(vae, snap["pred_original"], batch)
        unit["snapshots"][step] = {"raw": GPU.to_frame(grid, family)[family.zs], "timestep": snap["timestep"],
                                   "decode": stats}
    return unit


def unit_rows(case, unit, /, **context):
    """Fixed readouts of one decoded unit (card §6.2, §9): raw vs V0 on every ROI (full metrics on the main ROIs),
    raw vs P0/Q0/FV0, raw_before_final vs V0/PRE, composed vs V0/P0. ``case``/``unit`` are positional-only: the
    context carries row fields of the same names (the case alias and the unit name)."""
    r2, family = case.r2, case.family
    zs, frames = family.zs, r2.frames
    rois = {name: mask[zs] for name, mask in r2.regions.items()}
    levels, spacing = family.levels, family.spacing
    post, pre = r2.post_valid_slab, r2.pre_valid_slab
    rows = MT.readout(unit["raw"], frames["V0"][zs], post, rois, levels, spacing,
                      full=[name for name in FULL_ROIS if name in rois], view="raw", reference="V0", **context)
    rows += MT.readout(unit["raw"], frames["P0"][zs], post, _pick(rois, "C", "G_O"), levels, spacing,
                       full=("C", "G_O"), view="raw", reference="P0", **context)
    for name in ("Q0", "FV0"):
        rows += MT.readout(unit["raw"], frames[name][zs], pre, _pick(rois, "C", "G_O", "F_O"), levels, spacing,
                           texture=False, view="raw", reference=name, **context)
    if unit.get("raw_before_final") is not None:
        rows += MT.readout(unit["raw_before_final"], frames["V0"][zs], post,
                           _pick(rois, "C", "G_O", "F_O", "G", "outside_F"), levels, spacing, texture=False,
                           view="raw_before_final", reference="V0", **context)
        rows += MT.readout(unit["raw_before_final"], frames["PRE"][zs], pre, _pick(rois, "G", "outside_F"), levels,
                           spacing, texture=False, view="raw_before_final", reference="PRE", **context)
    for name in ("V0", "P0"):
        rows += MT.readout(unit["composed"], frames[name][zs], post, _pick(rois, "C", "G_O", "G", "F"), levels,
                           spacing, texture=False, view="composed", reference=name, **context)
    return rows


def snapshot_rows(case, unit, /, **context):
    """Decoded x0 snapshots vs V0 (MAE, SSIM3D) and vs Q0 (MAE) on C and G_O."""
    r2, family = case.r2, case.family
    zs = family.zs
    rois = {name: r2.regions[name][zs] for name in ("C", "G_O")}
    rows = []
    for step, snap in sorted(unit["snapshots"].items()):
        for name, valid, full in (("V0", r2.post_valid_slab, ("C", "G_O")), ("Q0", r2.pre_valid_slab, ())):
            rows += MT.readout(snap["raw"], r2.frames[name][zs], valid, rois, family.levels, family.spacing,
                               full=full, texture=False, view="snapshot", reference=name, step=step,
                               snapshot_timestep=snap["timestep"], **context)
    return rows


def run_unit(case, unet, vae, scheduler, spec, *, batch, error=OOM, before_final=True, snapshots=True):
    """Trajectory + decode + readouts of one unit spec, with the paired OOM retry at a halved batch.

    ``spec`` keys: init, anchor, seed, t_start, steps, rho, guidance, sdf, flag, tv, E, O, prompt, context and
    optional z_pre/m_pre (donor PRE conditions). Returns ``(record, rows, {"unit", "result"})``; an exception
    propagates to the caller, which records the failure (never a copy in place of the output).
    """
    began = time.perf_counter()
    used = batch
    while True:
        try:
            result = trajectory(case, unet, scheduler, init=spec["init"], anchor=spec["anchor"], seed=spec["seed"],
                                t_start=spec["t_start"], steps=spec["steps"], rho=spec["rho"],
                                guidance=spec["guidance"], batch=used, sdf=spec["sdf"], flag=spec["flag"],
                                tv=spec.get("tv"), E=spec.get("E"), O=spec.get("O"), prompt=spec.get("prompt"),
                                snapshots=snapshots, z_pre=spec.get("z_pre"), m_pre=spec.get("m_pre"))
            break
        except error:
            if used <= 1:
                raise
            used = max(1, used // 2)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    seconds_sampling = time.perf_counter() - began
    unit = decode_unit(case, vae, result, used, before_final=before_final, snapshots=snapshots)
    context = dict(spec["context"])
    rows = unit_rows(case, unit, **context)
    rows += snapshot_rows(case, unit, **context) if snapshots else []
    record = dict(context, status="COMPLETE", batch=used, seconds_sampling=seconds_sampling,
                  seconds=time.perf_counter() - began, preserve_max=unit["preserve_max"],
                  preserve_within_tolerance=None, decode=unit["decode"], sampling=result["metadata"],
                  initial_sha256=result["initial_sha256"], final_sha256=SR.tensor_sha(result["final"]),
                  old_contract_sha256=SR.tensor_sha(result["old_contract"]), executed_timesteps=result["executed"],
                  snapshot_steps=result["snapshot_steps"], curve=result["curve"],
                  historical_core=GPU.historical_unit(case, unit))
    return record, rows, {"unit": unit, "result": result}


def failed_unit(spec, error):
    return dict(spec["context"], status="FAILED", error=f"{type(error).__name__}: {error}"[:500],
                out_of_memory="OutOfMemory" in type(error).__name__ or "out of memory" in str(error).lower())


TV_SUPPORTS = ("SCENARIO_ZERO_PRE_ONLY", "R_TRAIN_ORACLE")


def tv_settings(case, sigma, tv_cfg, support="SCENARIO_ZERO_PRE_ONLY"):
    """z-TV of the locked recipe (lambda, solver, erosion, cell and the PRE-only sigma of the TV run).

    ``SCENARIO_ZERO_PRE_ONLY`` (default, card §10.2 "support/sigma from the 24 TRAIN PRE-only") is the
    locked recipe's own support: ``make_tv_definition`` on the zero scenario's R_valid (PRE inputs only).
    ``R_TRAIN_ORACLE`` builds the same support from R_train instead (post-op-derived): an oracle-tagged
    variant that is only used when the researcher sets it in the config; no such decision is recorded.
    """
    from .text3d_gpu_data import _array_sha
    from .text3d_image_only_tv import make_tv_definition
    from .z_regularization import tv_cells, tv_edges, tv_region

    if support not in TV_SUPPORTS:
        raise ValueError(f"Unknown z-TV support {support}")
    family, t = case.family, tv_cfg["tv"]
    if support == "SCENARIO_ZERO_PRE_ONLY":
        step, definition, region = make_tv_definition(family, "zero", sigma, tv_cfg)
        record = {"status": definition["status"], "support": support, "oracle": False,
                  "region_voxels": definition["region_voxels"], "cells": definition["cells"],
                  "edges": definition["edges"], "region_sha256": definition["region_sha256"], "lam": t["lam"],
                  "solver": dict(t["solver"]), "sigma": step["sigma"], "erode_mm": t["erode_mm"],
                  "reading": "locked z-TV recipe: zero-scenario R_valid support from PRE inputs, PRE-only sigma"}
        return step, record
    if case.R_train is None:
        return None, {"status": "BLOCKED", "support": support, "na_reason": "R_train unavailable: "
                      + str(case.train_status)}
    region = tv_region(case.R_train, family.support & family.coverage, family.weight, family.spacing,
                       erode_mm=t["erode_mm"])
    cells = tv_cells(region[family.zs], family.crop, cell=t["cell"])
    edges = tv_edges(cells, list(range(family.start, family.start + family.slices)))
    step = {"cells": cells, "edges": edges, "sigma": [float(v) for v in sigma], "lam": t["lam"],
            "solver": dict(t["solver"]), "h0_mm": t["h0_mm"], "dz_mm": t["dz_mm"]}
    record = {"status": "READY" if edges.any() else "NO_TV_EDGES", "support": support, "oracle": True,
              "region_voxels": int(region.sum()), "cells": int(cells.sum()), "edges": int(edges.sum()),
              "region_sha256": _array_sha(region), "lam": t["lam"], "solver": dict(t["solver"]),
              "sigma": step["sigma"], "erode_mm": t["erode_mm"],
              "reading": "TV support from R_train (post-op-derived): oracle-tagged, not a PRE-only recipe"}
    return step, record


def seconds_estimate(records):
    """Median measured seconds per trajectory (sampling + decode + readout) of completed units."""
    values = [r["seconds"] for r in records if r.get("status") == "COMPLETE" and r.get("seconds")]
    return float(np.median(values)) if values else None


def mean_or_none(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.mean(values)) if values else None
