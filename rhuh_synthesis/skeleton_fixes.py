"""EXP-2026-017: fixes of K1's skeleton images and directed co-generation, the CPU part.

Card ``experiments/registry/EXP-2026-017.md`` (APPROVED rev 4, 2026-12-10); settings in
``configs/experiments/EXP-2026-017.json``. Arrays are [Z, Y, X] on the 1 mm frame with a RAS (x, y, z) affine; every
mask is built on the full frame and cut to the slab once. Nothing here reads a post-op image or label: the oedema
rule and the pieces use the pre-op label, the valid voxels, random draws and pooled numbers of the accepted RHUH
training roster that the config freezes.

- Arms (card §4): C, the control (ID 1 on K, fixed; region U_C = dilate(K, 3 mm) & foreground); Z (AR(1) noise along
  z, rho 0.9, both streams); B (region U_B = K & foreground, so the latent cells that touch K); E (ID 2 on a random
  oedema shell); T (ID 3 on rET pieces, and "enhancing tumor" in the prompts of their slices); J (as T, the mask held
  through t = 521, reset once at t = 501 and co-generated from then on: ``sampling.LocalizedEdit.mask_release_t``).
- Phase G (``case_fixes``): U_C, U_B, the footprints, the oedema layer, the pieces, the scored regions and hashes.
- ``calibrate_oedema``: the rule's A on the accepted training roster against the frozen feasible-domain reference.
- ``vae_check``, ``reference_floors``, ``eligibility``: phase V and the input-locked denominators.
- ``unit_metrics``, ``cross_metrics``: one unit's readouts from its saved slab (image and decoded labels).
- ``case_values``, ``decide``, ``flags``: seed-paired case values, joint per-case passes and the labels.

Scenario masks are conditions (provenance ``synthetic``), never labels. J's decoded label is a synthetic label of
mixed origin (generated inside the release region, the clean scenario outside), never ground truth. Records hold
counts, volumes and choices, never a patient ID.
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import skeleton_geometry as G
from . import skeleton_test as T
from .controls import frame_spacing
from .representation import make_crop_map
from .scaffold import core_mask, residual_pieces
from .z_continuity import roughness

CONFIG = "configs/experiments/EXP-2026-017.json"
VERSION = "k1-skeleton-fixes-v2"  # v2: rev 4's phase V ID 1 rule per scenario mask (r1 ran v1)
ARMS = ("C", "Z", "B", "E", "T", "J")
PHASES = ("G", "V", "CTJE", "Z", "B")
PHASE_ARMS = {"CTJE": ("C", "T", "J", "E"), "Z": ("Z",), "B": ("B",)}
SAMPLER_KEYS = ("sampler", "image", "t_start", "mask_stream", "mask", "scenario")
CAVITY_ID, OEDEMA_ID, RET_ID = 1, 2, 3
TAGS = ("INFERENCE_ONLY", "DEVELOPMENT_CASES", "SYNTHETIC_SCENARIO_MASKS", "SYNTHETIC_LABELS_NOT_GROUND_TRUTH",
        "NOT_CLINICALLY_VALIDATED")
CROSS = ndimage.generate_binary_structure(3, 1)
FULL = ndimage.generate_binary_structure(3, 3)
SCENARIO_MASK = {"C": "C", "Z": "C", "B": "C", "E": "E", "T": "T", "J": "T"}
FOOTPRINT_OF = {"C": "C", "Z": "C", "B": "B", "E": "C", "T": "C", "J": "C"}
GUARD_REGION = {"Z": "Kc", "B": "Kc", "E": "Kc", "T": "Kc_T", "J": "Kc_T"}  # C is read on the same region
REGIONS = ("Kc", "Kc_T", "D", "D_in", "D_out", "N5", "N5_T", "O_U", "D_off", "Pi", "Pi_ctrl", "I_C")
COMPARED = {"Z": ("C",), "B": ("C",), "E": ("C",), "T": ("C",), "J": ("C", "T")}  # the arms a label also needs


# ------------------------------------------------------------------------------------------------ config ----

def load_config(repo_root="."):
    cfg = json.loads((Path(repo_root) / CONFIG).read_text(encoding="utf-8"))
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    """Structure checks; the arm table is compared as a set (a stored config sorts its keys)."""
    if cfg.get("experiment") != "EXP-2026-017" or cfg.get("version") != VERSION:
        raise ValueError("Not the EXP-2026-017 configuration of this code version")
    if set(cfg["arms"]) != set(ARMS) or list(cfg["phases"]) != list(PHASES):
        raise ValueError("The arms or phases differ from the card")
    if len(cfg["seeds"]) != 3 or len(set(cfg["seeds"])) != 3:
        raise ValueError("Three distinct seeds")
    for arm, spec in cfg["arms"].items():
        if any(key not in spec for key in SAMPLER_KEYS):
            raise ValueError(f"{arm}: the spec lacks a sampler key")
        if spec["mask"] != SCENARIO_MASK[arm] or spec["region"] != FOOTPRINT_OF[arm]:
            raise ValueError(f"{arm}: mask or region differs from the card")
        released = spec["mask_stream"] == "released"
        if released != (arm == "J") or (not released and spec["mask_stream"] != "fixed"):
            raise ValueError(f"{arm}: mask stream {spec['mask_stream']!r} differs from the card")
        if released and (isinstance(spec.get("mask_release_t"), bool) or not isinstance(spec.get("mask_release_t"), int)):
            raise ValueError("J needs an integer mask_release_t")
        if spec["phase"] not in PHASE_ARMS or arm not in PHASE_ARMS[spec["phase"]]:
            raise ValueError(f"{arm}: phase {spec['phase']!r} differs from the card")
        if float(spec.get("noise_rho", 0.0)) != (0.9 if arm == "Z" else 0.0):
            raise ValueError(f"{arm}: noise_rho differs from the card")
    rule = cfg["oedema"]
    if rule["border_mode"] != "nearest" or len(rule["volume_ml"]) != 2:
        raise ValueError("The oedema rule differs from the card")
    vae = cfg["vae"]
    most = vae.get("id1_failed_cases_max")
    if vae.get("id1_run_gate") != "C" or isinstance(most, bool) or most != 1:
        raise ValueError("The phase V ID 1 rule differs from the card (rev 4)")
    return cfg


def locked_a(cfg):
    """The oedema rule's A, locked in the config by ``--calibrate-oedema``; refuses a config without it."""
    value = cfg["oedema"].get("A_mm")
    if value is None or isinstance(value, bool):
        raise ValueError("The oedema rule's A is not locked: run scripts/run_skeleton_fixes.py --calibrate-oedema")
    return float(value)


def sampler_spec(cfg, arm):
    """The arm's spec for ``SlabSampler.run``."""
    spec = {key: cfg["arms"][arm][key] for key in SAMPLER_KEYS}
    if spec["mask_stream"] == "released":
        spec["mask_release_t"] = int(cfg["arms"][arm]["mask_release_t"])
    return spec


def unit_key(arm, label, seed):
    return f"{arm}|{label}|s{int(seed)}"


def planned_units(cfg, labels):
    """Every unit in run order: per case C, T, J, E (phase CTJE), then Z for every case, then B."""
    out = []
    for phase in ("CTJE", "Z", "B"):
        for label in labels:
            for arm in PHASE_ARMS[phase]:
                out.extend({"key": unit_key(arm, label, s), "arm": arm, "case": label, "seed": int(s), "phase": phase}
                           for s in cfg["seeds"])
    return out


def plan_summary(repo_root="."):
    """What the run will do, from the config alone (no data, model, GPU or Drive): CLI ``--check`` and the notebook."""
    cfg = load_config(repo_root)
    units = planned_units(cfg, [f"V{k}" for k in range(1, 8)])
    return {"experiment": cfg["experiment"], "card": cfg["card"], "seeds": cfg["seeds"], "phases": list(PHASES),
            "units": len(units), "by_phase": {p: sum(u["phase"] == p for u in units) for p in ("CTJE", "Z", "B")},
            "A_mm": cfg["oedema"]["A_mm"], "arms": {arm: sampler_spec(cfg, arm) for arm in ARMS},
            "estimates": cfg["estimates"],
            "output": "/".join(cfg["output"]["drive_base"] + cfg["output"]["drive_run"]) + "/<RUN_TAG>"}


# ------------------------------------------------------------------------------------------- oedema ----

def oedema_draw(shape, seed, volume_range_ml):
    """``(V_O ml, white noise)``, in this order from one ``numpy.random.default_rng(seed)``."""
    rng = np.random.default_rng(int(seed))
    volume = float(rng.uniform(float(volume_range_ml[0]), float(volume_range_ml[1])))
    return volume, rng.standard_normal(tuple(shape), dtype=np.float32)


def oedema_field(white, spacing, sigma_mm, candidates):
    """``(g, ok)``: ``white`` smoothed (sigma in mm, border "nearest"), then mean 0 and SD 1 over ``candidates``;
    g = 0 with ``ok`` False when their SD is under 1e-6 or there is no candidate."""
    candidates = np.asarray(candidates, bool)
    sigma = [float(sigma_mm) / float(s) for s in spacing]
    smooth = ndimage.gaussian_filter(np.asarray(white, np.float32), sigma=sigma, mode="nearest")
    values = smooth[candidates].astype(np.float64)
    spread = float(values.std()) if values.size else 0.0
    if spread < 1e-6:
        return np.zeros(smooth.shape, np.float32), False
    return ((smooth - float(values.mean())) / spread).astype(np.float32), True


def oedema_layer(d_k, candidates, field, a_mm, n_voxels):
    """The ``n_voxels`` candidates with the lowest s = d_K - A g; ties by flat index (a stable sort)."""
    candidates = np.asarray(candidates, bool)
    index = np.flatnonzero(candidates)
    score = (np.asarray(d_k, np.float64).reshape(-1)[index]
             - float(a_mm) * np.asarray(field, np.float64).reshape(-1)[index])
    chosen = index[np.argsort(score, kind="stable")[: max(int(n_voxels), 0)]]
    layer = np.zeros(candidates.shape, bool)
    layer.reshape(-1)[chosen] = True
    return layer


def oedema_shape(core, layer, domain, spacing, d_k, *, near_mm, min_voxels):
    """``(c, d)`` as the feasible-domain reference measures them: c, the share of K's 6-connected outer surface in
    ``domain`` (valid and slab) with a layer voxel within ``near_mm``; d, the median d_K over the layer. Both None
    under ``min_voxels`` layer voxels; c None without surface voxels."""
    layer = np.asarray(layer, bool)
    if int(layer.sum()) < int(min_voxels):
        return None, None
    surface = ndimage.binary_dilation(core, structure=CROSS) & ~core & np.asarray(domain, bool)
    near = G.dilate_mm(layer, near_mm, spacing)
    c = float(near[surface].mean()) if surface.any() else None
    return c, float(np.median(np.asarray(d_k)[layer]))


def oedema_candidates(core, domain, d_k, cap_mm):
    """Rule E's candidates: ``domain`` (valid voxels of the slab, full frame), outside K, within ``cap_mm`` of K."""
    return np.asarray(domain, bool) & ~core & (np.asarray(d_k) <= float(cap_mm) + 1e-9)


def build_oedema(core, domain, spacing, seed, rule, a_mm, d_k):
    """Rule E on the full frame: ``(layer, record)``. One draw per case; fewer candidates than the target: all."""
    candidates = oedema_candidates(core, domain, d_k, rule["cap_mm"])
    volume, white = oedema_draw(core.shape, seed, rule["volume_ml"])
    field, ok = oedema_field(white, spacing, rule["sigma_mm"], candidates)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    wanted = round(volume / voxel_ml)
    layer = oedema_layer(d_k, candidates, field, a_mm, wanted)
    got = int(layer.sum())
    return layer, {"seed": int(seed), "A_mm": float(a_mm), "target_ml": round(volume, 6), "target_voxels": wanted,
                   "candidate_voxels": int(candidates.sum()), "voxels": got, "ml": round(got * voxel_ml, 6),
                   "short_of_target": got < wanted, "field_sd_ok": bool(ok)}


def calibrate_oedema(cases, cfg):
    """A for rule E on the accepted training roster (card §5 step 5); CPU, pre-op labels only.

    ``cases`` are the roster's arrays (``pre_label``, ``pre_foreground``, ``frame_affine``) in name order; rank r draws
    V_O and g once from seed ``seed_base + r`` and every A reuses that draw (common random numbers). The domain is the
    PRE foreground in the slab of ``localized_wiring.choose_slab``, as in the reference; no crop is built. The
    objective is Q(A) = |median c - c*| / s_c + |median d - d*| / s_d with the frozen reference; the lowest Q wins,
    a tie goes to the smaller A. Q is a proxy fit: the rule does not follow anatomy as real oedema does.
    """
    from .localized_wiring import choose_slab

    rule, cal = cfg["oedema"], cfg["oedema"]["calibration"]
    ref = cal["reference"]
    grid = [float(a) for a in cal["A_grid_mm"]]
    rows = []
    for rank, arrays in enumerate(cases):
        pre_label = np.asarray(arrays["pre_label"])
        core = core_mask(pre_label)
        foreground = np.asarray(arrays["pre_foreground"], bool)
        spacing = frame_spacing(arrays["frame_affine"])
        start, _ = choose_slab(pre_label, cal["slab_slices"])
        slab = np.zeros(core.shape, bool)
        slab[start:start + int(cal["slab_slices"])] = True
        domain = foreground & slab
        d_k = ndimage.distance_transform_edt(~core, sampling=spacing)
        candidates = oedema_candidates(core, domain, d_k, rule["cap_mm"])
        volume, white = oedema_draw(core.shape, int(cal["seed_base"]) + rank, rule["volume_ml"])
        field, ok = oedema_field(white, spacing, rule["sigma_mm"], candidates)
        wanted = round(volume / (float(np.prod(spacing)) / 1000.0))
        row = {"rank": rank, "seed": int(cal["seed_base"]) + rank, "target_ml": round(volume, 6),
               "candidate_voxels": int(candidates.sum()), "field_sd_ok": bool(ok), "by_A": {}}
        for a in grid:
            layer = oedema_layer(d_k, candidates, field, a, wanted)
            c, d = oedema_shape(core, layer, domain, spacing, d_k, near_mm=cal["near_mm"], min_voxels=cal["min_voxels"])
            row["by_A"][_a_key(a)] = {"voxels": int(layer.sum()), "c": c, "d_mm": d}
        rows.append(row)
    s_c = max(float(ref["s_c"]), float(ref["s_c_floor"]))
    s_d = max(float(ref["s_d_mm"]), float(ref["s_d_floor_mm"]))
    table = {}
    for a in grid:
        pairs = [(r["by_A"][_a_key(a)]["c"], r["by_A"][_a_key(a)]["d_mm"]) for r in rows]
        cs = [c for c, _ in pairs if c is not None]
        ds = [d for _, d in pairs if d is not None]
        if not cs or not ds:
            table[_a_key(a)] = {"Q": None, "usable_c": len(cs), "usable_d": len(ds)}
            continue
        mc, md = float(np.median(cs)), float(np.median(ds))
        within = sum(1 for c, d in pairs if c is not None and d is not None
                     and ref["c_range"][0] <= c <= ref["c_range"][1] and ref["d_range_mm"][0] <= d <= ref["d_range_mm"][1])
        table[_a_key(a)] = {"Q": abs(mc - ref["c_star"]) / s_c + abs(md - ref["d_star_mm"]) / s_d,
                            "median_c": mc, "median_d_mm": md, "fit_error_c": abs(mc - ref["c_star"]),
                            "fit_error_d_mm": abs(md - ref["d_star_mm"]), "usable_c": len(cs), "usable_d": len(ds),
                            "cases_within_real_p5_p95": within}
    scored = [a for a in grid if table[_a_key(a)]["Q"] is not None]
    if not scored:
        raise ValueError("No A gives a usable c and d on the roster")
    chosen = min(scored, key=lambda a: (table[_a_key(a)]["Q"], a))
    return {"chosen_A_mm": chosen, "table": table, "cases": rows, "cases_n": len(rows),
            "reference": ref, "s_c": s_c, "s_d_mm": s_d,
            "note": "proxy fit of a random shell to pooled oedema numbers; not an anatomical model"}


def _a_key(a):
    return f"{float(a):g}"


def _lf_sha256(path):
    """SHA-256 of a text file with LF line ends (the split checksum convention)."""
    import hashlib

    return hashlib.sha256(Path(path).read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")).hexdigest()


def calibration_from_export(export_v1, split_path, policy_path, cfg):
    """``calibrate_oedema`` on the accepted training roster of ``export_v1/train`` (local, CPU, read only).

    The roster is ``e_series.rhuh_training_members`` (K1's roster) within the export; only the pre-op label, the
    pre-op foreground and the frame affine are loaded. The record holds the split checksum (LF), the policy hash and
    each source file's SHA-256 by rank, never a patient ID.
    """
    from .e_series import rhuh_training_members
    from .manifest import file_sha256

    split = json.loads(Path(split_path).read_text(encoding="utf-8"))
    policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    members = rhuh_training_members(split, policy)
    files = {p.stem: p for p in (Path(export_v1) / "train").glob("*.npz")}
    held_out = set(split["roles"]["val"]["patients"]) | set(split["roles"]["test"]["patients"])
    if set(files) & held_out:
        raise ValueError("A held-out patient is in export_v1/train")
    roster = [name for name in members if name in files]
    if len(roster) != int(cfg["oedema"]["calibration"]["roster_size"]):
        raise ValueError(f"The accepted roster in the export has {len(roster)} cases, not the registered "
                         f"{cfg['oedema']['calibration']['roster_size']}")
    cases, hashes = [], []
    for name in roster:
        hashes.append(file_sha256(files[name]))
        with np.load(files[name]) as data:
            cases.append({key: data[key] for key in ("pre_label", "pre_foreground", "frame_affine")})
    record = calibrate_oedema(cases, cfg)
    record.update(split_sha256_lf=_lf_sha256(split_path), policy_sha256=file_sha256(policy_path),
                  source_sha256_by_rank=hashes, roster_size=len(roster),
                  loaded_keys=["pre_label", "pre_foreground", "frame_affine"])
    return record


# ------------------------------------------------------------------------------------------- phase G ----

def piece_scenario(pre_label, spacing, zs, seed, valid):
    """``scaffold.residual_pieces`` with the seeds in the slab: ``(pieces on the full frame, record)``."""
    region = np.zeros(np.asarray(pre_label).shape, bool)
    region[zs] = True
    pieces, record = residual_pieces(pre_label, spacing, seed=int(seed), seed_region=region)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    total, inside = int(pieces.sum()), int(pieces[zs].sum())
    record.update(in_slab_ml=round(inside * voxel_ml, 6),
                  in_slab_components=int(ndimage.label(pieces[zs], structure=FULL)[1]),
                  in_slab_valid_voxels=int((pieces[zs] & valid).sum()),
                  cut_at_slab_share=None if total == 0 else round(1.0 - inside / total, 6))
    return pieces, record


def _floored(name, region, floor, record):
    voxels = int(np.asarray(region, bool).sum())
    entry = {"voxels": voxels, "sha256": G.arrays_sha256({name: np.asarray(region, bool)})}
    if voxels < floor:
        entry["na_reason"] = f"{voxels} voxels < {floor}"
        region = np.zeros(np.asarray(region).shape, bool)
    record[name] = entry
    return region


def case_fixes(arrays, inputs, *, rank, cfg, crop_mm, out_px):
    """Phase G of one case: ``(masks, record)``, slab arrays and their record.

    ``inputs`` is ``cavity_test.test_inputs``' output (slab, level, prompt classes); ``rank`` the case's place in the
    sorted roster (scenario seeds ``seed_base + rank``). A region under ``min_region_voxels`` is NA (all False).
    """
    geometry, rule, metrics = cfg["geometry"], cfg["oedema"], cfg["metrics"]
    a_mm = locked_a(cfg)
    pre_label = np.asarray(arrays["pre_label"])
    foreground = np.asarray(arrays["pre_foreground"], bool)
    spacing = frame_spacing(arrays["frame_affine"])
    voxel_ml = float(np.prod(spacing)) / 1000.0
    zs = slice(int(inputs["slab_start"]), int(inputs["slab_start"]) + int(inputs["slices"]))
    core = core_mask(pre_label)
    if not core[zs].any():
        raise ValueError("No pre-op core in the slab")
    crop = make_crop_map(foreground, crop_mm=crop_mm, out_px=out_px)
    frame_hw = tuple(pre_label.shape[1:])
    valid = crop["covered_yx"][None] & foreground[zs]
    d_k = ndimage.distance_transform_edt(~core, sampling=spacing)
    within = lambda mm: d_k <= float(mm) + 1e-9  # K dilated by mm, K included

    masks = {"valid": valid, "core": core[zs], "U_C": (within(geometry["u_dilate_mm"]) & foreground)[zs],
             "U_B": (core & foreground)[zs]}
    record = {"slab_start": zs.start, "slices": zs.stop - zs.start, "spacing_zyx_mm": [float(v) for v in spacing],
              "voxel_ml": voxel_ml, "level": {k: float(inputs["level"][k]) for k in ("mu", "brain", "value", "f")
                                              if k in inputs["level"]},
              "scale": float(inputs["level"]["brain"]) - float(inputs["level"]["mu"]),
              "K": {"in_slab_voxels": int(core[zs].sum()), "in_slab_ml": round(float(core[zs].sum()) * voxel_ml, 6)},
              "na": {}}
    for name in ("C", "B"):
        region = masks[f"U_{name}"]
        outside = int((region & ~crop["covered_yx"][None]).sum())
        masks[f"footprint_{name}"] = G.footprint(region, crop, frame_hw)
        record[f"U_{name}"] = {"in_slab_ml": round(float(region.sum()) * voxel_ml, 6), "outside_coverage_voxels": outside,
                               "latent_cells": int(G.latent_cells(region, crop).sum()),
                               "footprint_ml": round(float(masks[f"footprint_{name}"].sum()) * voxel_ml, 6)}
        if outside:
            record["na"]["case"] = f"U_{name} leaves the crop coverage"

    domain = np.zeros(core.shape, bool)
    domain[zs] = valid
    layer, record["oedema"] = build_oedema(core, domain, spacing, rule["seed_base"] + int(rank), rule, a_mm, d_k)
    pieces_full, record["pieces"] = piece_scenario(pre_label, spacing, zs, cfg["pieces"]["seed_base"] + int(rank), valid)
    oedema, pieces = layer[zs], pieces_full[zs]
    masks["oedema"], masks["pieces"] = oedema, pieces
    masks["mask_C"] = core[zs].astype(np.uint8)
    masks["mask_E"] = masks["mask_C"].copy()
    masks["mask_E"][oedema] = OEDEMA_ID
    masks["mask_T"] = masks["mask_C"].copy()
    masks["mask_T"][pieces] = RET_ID

    fp = masks["footprint_C"]
    near_pieces = G.dilate_mm(pieces_full, geometry["pieces_exclude_mm"], spacing)[zs]
    near_k1 = within(geometry["tissue_exclude_mm"])[zs]
    depth = ndimage.distance_transform_edt(core, sampling=spacing)  # inside K: distance to the nearest voxel outside
    kc = G.erode_mm(core, geometry["erode_mm"], spacing)[zs] & valid
    d = fp & valid & (pre_label[zs] == 0) & ~near_k1
    n5 = within(geometry["near_mm"])[zs] & ~core[zs] & valid
    raw = {"Kc": kc, "Kc_T": kc & ~near_pieces, "D": d, "D_in": d & masks["footprint_B"],
           "D_out": d & ~masks["footprint_B"], "N5": n5, "N5_T": n5 & ~near_pieces,
           "O_U": oedema & fp & valid & ~near_k1,
           "D_off": d & ~G.dilate_mm(layer, geometry["oedema_exclude_mm"], spacing)[zs],
           "Pi": pieces & valid,
           "Pi_ctrl": (core & (depth <= float(geometry["rim_mm"]) + 1e-9))[zs] & valid & ~near_pieces,
           "I_C": ndimage.binary_erosion(fp & valid, structure=CROSS, border_value=0)}
    floor = int(geometry["min_region_voxels"])
    record["regions"] = {}
    for name in REGIONS:
        masks[f"region_{name}"] = _floored(name, raw[name], floor, record["regions"])
    away = ~(d_k[zs] < float(geometry["seam_keep_away_mm"]))
    for name in ("C", "B"):
        place = masks[f"footprint_{name}"]
        shell = G.seam_shell(place, valid, metrics["seam_shell_voxels"]) & away
        masks[f"shell_{name}"] = _floored(f"shell_{name}", shell, floor, record["regions"])
        masks[f"far_{name}"] = valid & ~G.dilate_mm(place, metrics["drift_distance_mm"], spacing)
    outside = valid & ~fp
    masks["out_band"] = outside & G.dilate_mm(fp, geometry["out_band_mm"], spacing)
    masks["out_far"] = outside & ~masks["out_band"]
    masks["pi_near"] = near_pieces

    o_u = masks["region_O_U"]
    c, dist = oedema_shape(core, layer, domain, spacing, d_k, near_mm=geometry["near_mm"],
                           min_voxels=geometry["min_region_voxels"])
    record["oedema"].update(in_slab_ml=round(float(oedema.sum()) * voxel_ml, 6),
                            in_footprint_ml=round(float((oedema & fp).sum()) * voxel_ml, 6),
                            O_U_voxels=int(o_u.sum()), O_U_latent_cells=int(G.latent_cells(o_u, crop).sum()),
                            generated_share=None if not oedema.any() else round(float(o_u.sum() / oedema.sum()), 6),
                            c=c, d_mm=dist)
    pi = masks["region_Pi"]
    record["pieces"]["in_footprint_share"] = None if not pieces.any() else round(float((pieces & fp).sum() / pieces.sum()), 6)
    record["pieces"]["Pi_components"] = int(ndimage.label(pi, structure=FULL)[1])
    record["prompt_slices"] = {"cavity": [int(k) for k in np.flatnonzero(core[zs].any(axis=(1, 2)))],
                               "pieces": [int(k) for k in np.flatnonzero(pieces.any(axis=(1, 2)))]}
    record["arrays_sha256"] = G.arrays_sha256(masks)
    return masks, record


def scenario_ids(inputs, record):
    """Prompt classes per slice: ``skeleton`` is r1's rule (the cavity class added on slices with K), ``pieces`` adds
    the enhancing class on slices with a piece (T and J)."""
    cavity, pieces = set(record["prompt_slices"]["cavity"]), set(record["prompt_slices"]["pieces"])
    skeleton = [tuple(sorted(set(v) | {CAVITY_ID})) if k in cavity else tuple(v)
                for k, v in enumerate(inputs["scenario_ids"]["none"])]
    with_pieces = [tuple(sorted(set(ids) | {RET_ID})) if k in pieces else ids for k, ids in enumerate(skeleton)]
    return {"skeleton": skeleton, "pieces": with_pieces}


def sampler_inputs(inputs, masks, record, region):
    """``SlabSampler`` inputs: PRE as the anchor source, the region of C (U_C) or B (U_B), the three scenario masks."""
    place = masks[f"U_{region}"]
    return {"slab_start": inputs["slab_start"], "slices": inputs["slices"],
            "images": {"copy": inputs["images"]["copy"]},
            "masks": {name: masks[f"mask_{name}"] for name in ("C", "E", "T")},
            "image_region": place, "mask_region": place, "scenario_ids": scenario_ids(inputs, record)}


# ------------------------------------------------------------------------------------------- phase V ----

def vae_check(requested, decoded, masks, cfg):
    """The scenario masks through K1's codec (phase V): per-class Dice on the valid slab (ID 2 also on the footprint
    of C), the share each piece and each oedema component in the footprint keeps, and the pass flags."""
    rule = cfg["vae"]
    valid = np.asarray(masks["valid"], bool)
    fp = np.asarray(masks["footprint_C"], bool) & valid
    req = {k: np.asarray(v) for k, v in requested.items()}
    dec = {k: np.asarray(v) for k, v in decoded.items()}
    ok = lambda value: value is not None and value >= rule["dice_min"]
    out = {"dice": {f"ID1_{name}": T.dice((req[name] == CAVITY_ID) & valid, (dec[name] == CAVITY_ID) & valid)
                    for name in ("C", "E", "T")}}
    out["dice"]["ID2_slab"] = T.dice((req["E"] == OEDEMA_ID) & valid, (dec["E"] == OEDEMA_ID) & valid)
    out["dice"]["ID2_footprint"] = T.dice((req["E"] == OEDEMA_ID) & fp, (dec["E"] == OEDEMA_ID) & fp)
    out["dice"]["ID3_slab"] = T.dice((req["T"] == RET_ID) & valid, (dec["T"] == RET_ID) & valid)
    out["id1_ok_by_mask"] = {name: ok(out["dice"][f"ID1_{name}"]) for name in ("C", "E", "T")}
    out["id2_ok"] = ok(out["dice"]["ID2_slab"]) and ok(out["dice"]["ID2_footprint"])
    out["id3_ok"] = ok(out["dice"]["ID3_slab"])
    out["piece_retention"] = _retention((req["T"] == RET_ID) & valid, dec["T"] == RET_ID)
    out["oedema_retention"] = _retention((req["E"] == OEDEMA_ID) & fp, dec["E"] == OEDEMA_ID)
    out["piece_lost_in_vae"] = any(r < rule["piece_retention_flag"] for r in out["piece_retention"])
    return out


def id1_lock(checks, cfg):
    """Phase V's ID 1 rule (card rev 4) over ``{label: vae_check(...)}``.

    ``failed``: the cases where ID 1 of mask C fails; any such case blocks the run (C is every arm's comparator).
    ``failed_by_mask``: the failing cases per scenario mask. ``blocked_arms``: ``{arm: reason}`` for the arms whose
    scenario mask (E for E; T for T and J) fails in more than ``id1_failed_cases_max`` cases. Up to that many failing
    cases only remove those cases from the arms that use the mask (``eligibility``); the threshold is unchanged.
    """
    most = cfg["vae"]["id1_failed_cases_max"]
    by_mask = {name: sorted(label for label, check in checks.items() if not check["id1_ok_by_mask"][name])
               for name in ("C", "E", "T")}
    blocked = {}
    for arm in ARMS:
        mask = SCENARIO_MASK[arm]
        if mask != "C" and len(by_mask[mask]) > most:
            blocked[arm] = (f"ID 1 of mask {mask} did not pass the VAE round trip in {len(by_mask[mask])} cases "
                            f"(at most {most} allowed)")
    return {"failed": by_mask["C"], "failed_by_mask": by_mask, "blocked_arms": blocked}


def _retention(requested, decoded):
    labels, count = ndimage.label(requested, structure=FULL)
    return [round(float(np.asarray(decoded)[labels == k].mean()), 6) for k in range(1, count + 1)]


def reference_floors(round_trip, masks, level, cfg, spacing):
    """Floors read on the PRE round trip before sampling: in-plane roughness on I_C (for Z) and the gradient on each
    seam shell (for B); they lock who enters the denominators."""
    metrics, floor = cfg["metrics"], int(cfg["geometry"]["min_region_voxels"])
    g = T.f_scale(round_trip, level)
    rough = roughness(g, masks["region_I_C"], min_voxels=floor, yx_floor=metrics["yx_floor"])
    out = {"roughness": rough, "zeta_ok": bool(rough is not None and rough["yx"] >= metrics["yx_floor"] and rough["z"] > 0)}
    grad = T.gradient_magnitude(g, spacing)
    for name in ("C", "B"):
        values = T._values(grad, masks[f"shell_{name}"])
        mean = float(values.mean()) if values.size else None
        median = float(np.median(values)) if values.size else None
        out[f"seam_{name}"] = {"voxels": int(values.size), "mean": mean, "median": median,
                               "ok": bool(values.size >= floor and mean >= metrics["seam_floor"]
                                          and median >= metrics["seam_floor"])}
    return out


def eligibility(record, check, floors):
    """Input-locked denominators of one case (card "Mẫu số"): ``{arm: [reasons]}`` (empty: in n) and ``"rET"`` for
    the rET part of T and J (n_Pi). Decided before any sampling; an output NA later never removes a case."""
    na = {name for name, entry in record["regions"].items() if "na_reason" in entry}
    reasons = {arm: [] for arm in ARMS}
    reasons["rET"] = []
    case = record["na"].get("case")
    for arm in ARMS:
        if case:
            reasons[arm].append(case)
        guard = "Kc_T" if arm in ("T", "J") else "Kc"
        if guard in na:
            reasons[arm].append(f"{guard} NA")
        for mask in sorted({SCENARIO_MASK[arm], "C"}):  # rev 4: the arm's own mask, and C (every arm's comparator)
            if not check["id1_ok_by_mask"][mask]:
                reasons[arm].append(f"ID 1 of mask {mask} did not pass the VAE round trip")
    if "I_C" in na or not floors["zeta_ok"]:
        reasons["Z"].append("roughness floor on the PRE round trip")
    if "shell_B" in na or not floors["seam_B"]["ok"]:
        reasons["B"].append("seam floor on the PRE round trip")
    for name in ("O_U", "D_off"):
        if name in na:
            reasons["E"].append(f"{name} NA")
    if not check["id2_ok"]:
        reasons["E"].append("ID 2 did not pass the VAE round trip")
    for name in ("Pi", "Pi_ctrl"):
        if name in na:
            reasons["rET"].append(f"{name} NA")
    if not check["id3_ok"]:
        reasons["rET"].append("ID 3 did not pass the VAE round trip")
    if case:
        reasons["rET"].append(case)
    for name in ("Kc_T",):
        if name in na:
            reasons["rET"].append(f"{name} NA")
    return reasons


def round_trip_parity(new, old, masks, level):
    """P99 of |delta f| between two PRE round trips on the valid slab voxels (the comparison with r1)."""
    valid = np.asarray(masks["valid"], bool)
    delta = np.abs(T.f_scale(new, level) - T.f_scale(old, level))[valid]
    if not np.isfinite(delta).all():
        raise FloatingPointError("A non-finite round-trip value inside the valid voxels")
    return float(np.percentile(delta, 99)) if delta.size else None


# --------------------------------------------------------------------------------------------- units ----

def _windowed(f, window):
    lo, hi = float(window[0]), float(window[1])
    return (np.clip(np.nan_to_num(np.asarray(f, np.float64), nan=lo), lo, hi) - lo) / (hi - lo)


def ssim_region(f, g, region, window, sigma):
    """Mean SSIM map value over ``region``: per axial slice, Gaussian window, both images in the display window."""
    from skimage.metrics import structural_similarity

    region = np.asarray(region, bool)
    if not region.any():
        return None
    a, b = _windowed(f, window), _windowed(g, window)
    values = []
    for z in range(a.shape[0]):
        if region[z].any():
            _, smap = structural_similarity(a[z], b[z], data_range=1.0, gaussian_weights=True, sigma=float(sigma),
                                            use_sample_covariance=False, full=True)
            values.append(smap[region[z]])
    return float(np.concatenate(values).mean())


def _ml(mask, voxel_ml):
    return round(float(np.asarray(mask, bool).sum()) * voxel_ml, 6)


def _median_or_none(f, region, floor):
    return None if region is None else T.region_median(f, region, floor)


def unit_metrics(image, labels, masks, level, arm, cfg, *, spacing, round_trip):
    """One unit's readouts in f units from its saved slab: ``image`` raw, ``labels`` the decoded labels L_X."""
    metrics, floor = cfg["metrics"], int(cfg["geometry"]["min_region_voxels"])
    voxel_ml = float(np.prod(spacing)) / 1000.0
    f, g = T.f_scale(image, level), T.f_scale(round_trip, level)
    labels = np.asarray(labels)
    valid = np.asarray(masks["valid"], bool)
    fp = np.asarray(masks["footprint_C"], bool) & valid
    out = {"medians": {name: _median_or_none(f, masks[f"region_{name}"], floor) for name in REGIONS if name != "I_C"}}

    rough = roughness(f, masks["region_I_C"], min_voxels=floor, yx_floor=metrics["yx_floor"])
    ref = roughness(g, masks["region_I_C"], min_voxels=floor, yx_floor=metrics["yx_floor"])
    zeta = None
    if (rough is not None and ref is not None and rough["yx"] >= metrics["yx_floor"] and ref["yx"] >= metrics["yx_floor"]
            and ref["z"] > 0):
        zeta = (rough["z"] / rough["yx"]) / (ref["z"] / ref["yx"])
    out["roughness"] = {"generated": rough, "reference": ref, "zeta": zeta}

    own = FOOTPRINT_OF[arm]
    shell = np.asarray(masks[f"shell_{own}"], bool)
    generated = T._values(T.gradient_magnitude(f, spacing), shell)
    reference = T._values(T.gradient_magnitude(g, spacing), shell)
    gen_mean = float(generated.mean()) if generated.size else None
    ref_mean = float(reference.mean()) if reference.size else None
    ref_median = float(np.median(reference)) if reference.size else None
    usable = (generated.size >= floor and ref_mean is not None and ref_mean >= metrics["seam_floor"]
              and ref_median >= metrics["seam_floor"])
    out["seam"] = {"shell": own, "voxels": int(generated.size), "generated": gen_mean, "reference": ref_mean,
                   "reference_median": ref_median, "ratio": gen_mean / ref_mean if usable else None}
    far = T._values(np.abs(f - g), masks[f"far_{own}"])
    out["drift_far"] = float(far.mean()) if far.size else None

    bright = (f > metrics["bright_f"]) & (g <= metrics["bright_f"])
    out["v_bright_ml"] = {name: None if not np.asarray(masks[f"region_{name}"]).any()
                          else _ml(bright & masks[f"region_{name}"], voxel_ml) for name in ("N5", "N5_T")}

    f1, f3 = (labels == CAVITY_ID) & fp, (labels == RET_ID) & fp
    scenario = np.asarray(masks[f"mask_{SCENARIO_MASK[arm]}"])
    pi = np.asarray(masks["region_Pi"], bool)
    hit, n_pi, n_f3 = int((pi & f3).sum()), int(pi.sum()), int(f3.sum())
    components, count = ndimage.label(pi, structure=FULL)
    kept = [float(f3[components == k].mean()) for k in range(1, count + 1)]
    off = f3 & ~np.asarray(masks["pi_near"], bool)
    dark = (f < metrics["dark_f"]) & fp
    out["labels"] = {
        "rho1": T.dice(f1, (scenario == CAVITY_ID) & fp),
        "rho3": hit / n_pi if n_pi else None, "p3": hit / n_f3 if n_f3 else None,
        "kappa3": float(np.mean([k >= metrics["piece_half"] for k in kept])) if kept else None,
        "m_pi": _median_or_none(f, pi, floor), "b3": T.region_median(f, pi & f3, floor),
        "a1": T.dice(dark, f1), "f1_voxels": int(f1.sum()), "f3_voxels": n_f3,
        "id2_footprint_ml": _ml((labels == OEDEMA_ID) & fp, voxel_ml),
        "u_bright_ml": _ml(fp & (f > metrics["bright_f"]) & (g <= metrics["bright_f"]) & (labels != RET_ID), voxel_ml),
        "v3_off_ml": _ml(off, voxel_ml), "v3_off_median_f": float(np.median(f[off])) if off.any() else None}

    out["tissue"] = {}
    for name in ("D", "D_in", "D_out"):
        region = np.asarray(masks[f"region_{name}"], bool)
        x, y = T._values(f, region), T._values(g, region)
        out["tissue"][name] = {"voxels": int(x.size), "mae": float(np.abs(x - y).mean()) if x.size else None,
                               "pearson": T.pearson(x, y, metrics["pearson_min_voxels"]),
                               "ssim": ssim_region(f, g, region, metrics["window_f"], metrics["ssim_sigma"])
                               if x.size >= floor else None}
    place = np.asarray(masks[f"footprint_{own}"], bool) & valid
    out["dark_dice_K"] = T.dice((f < metrics["dark_f"]) & place, np.asarray(masks["core"], bool) & valid)
    core = T._values(np.asarray(image, np.float32), np.asarray(masks["core"], bool) & valid)
    out["core_median_raw"] = float(np.median(core)) if core.size else None
    return out


def cross_metrics(image_j, labels_j, image_t, labels_t, masks, level, cfg, *, spacing):
    """J against T of the same seed: the cross-scored a1 (image effect, label effect), drift of the label outside the
    release region, and the image difference in the footprint."""
    metrics = cfg["metrics"]
    voxel_ml = float(np.prod(spacing)) / 1000.0
    valid = np.asarray(masks["valid"], bool)
    fp = np.asarray(masks["footprint_C"], bool) & valid
    fj, ft = T.f_scale(image_j, level), T.f_scale(image_t, level)
    lj, lt = np.asarray(labels_j), np.asarray(labels_t)
    dark_j, dark_t = (fj < metrics["dark_f"]) & fp, (ft < metrics["dark_f"]) & fp
    f1_j, f1_t = (lj == CAVITY_ID) & fp, (lt == CAVITY_ID) & fp
    j_t, t_t, j_j = T.dice(dark_j, f1_t), T.dice(dark_t, f1_t), T.dice(dark_j, f1_j)
    differ = lj != lt
    diff = T._values(np.abs(fj - ft), fp)
    return {"a1_image_J_label_T": j_t, "a1_image_T_label_T": t_t, "a1_image_J_label_J": j_j,
            "image_effect": None if j_t is None or t_t is None else j_t - t_t,
            "label_effect": None if j_j is None or j_t is None else j_j - j_t,
            "drift_out_band_ml": _ml(differ & masks["out_band"], voxel_ml),
            "drift_out_far_ml": _ml(differ & masks["out_far"], voxel_ml),
            "median_abs_f_difference": float(np.median(diff)) if diff.size else None}


# ------------------------------------------------------------------------------------------ the cases ----

def _get(units, arm, seed, *path):
    value = units.get((arm, int(seed)))
    for key in path:
        if value is None:
            return None
        value = value.get(key)
    return value


def _mean(values):
    """The seed mean, or None when a seed lacks the value (an output NA fails the case for that quantity)."""
    if not values or any(v is None for v in values):
        return None
    return float(np.mean(values))


def _diff(a, b):
    return None if a is None or b is None else a - b


def _ratio(a, b):
    return None if a is None or b is None or b == 0 else a / b


def case_values(units, seeds):
    """One case's seed-paired values: ``units`` is ``{(arm, seed): metrics}`` (the stored ``unit_metrics``, with
    ``"cross"`` on J). Differences and ratios are paired by seed, then averaged over the seeds."""
    out = {}
    pick = lambda arm, *path: [_get(units, arm, s, *path) for s in seeds]
    for arm, region in GUARD_REGION.items():
        level = pick(arm, "medians", region)
        control = pick("C", "medians", region)
        out[arm] = {"L": _mean(level), "L_C": _mean(control), "L_minus_C": _mean([_diff(a, b) for a, b in zip(level, control)])}
    out["C"] = {"L": _mean(pick("C", "medians", "Kc")), "L_T_region": _mean(pick("C", "medians", "Kc_T")),
                "zeta": _mean(pick("C", "roughness", "zeta")), "seam": _mean(pick("C", "seam", "ratio")),
                "drift_far": _mean(pick("C", "drift_far")), "v_bright_N5": _mean(pick("C", "v_bright_ml", "N5"))}
    z_c, z_z = pick("C", "roughness", "generated"), pick("Z", "roughness", "generated")
    out["Z"].update(
        zeta_C=out["C"]["zeta"], zeta=_mean(pick("Z", "roughness", "zeta")),
        r_z=_mean([_ratio(None if a is None else a["z"], None if b is None else b["z"]) for a, b in zip(z_z, z_c)]),
        r_yx=_mean([_ratio(None if a is None else a["yx"], None if b is None else b["yx"]) for a, b in zip(z_z, z_c)]),
        q=_mean([_ratio(a, b) for a, b in zip(pick("Z", "roughness", "zeta"), pick("C", "roughness", "zeta"))]))
    out["B"].update(seam=_mean(pick("B", "seam", "ratio")),
                    bright_ml=_mean(pick("B", "v_bright_ml", "N5")), bright_C_ml=out["C"]["v_bright_N5"])
    out["E"].update(d_O=_mean([_diff(c, e) for c, e in zip(pick("C", "medians", "O_U"), pick("E", "medians", "O_U"))]),
                    d_off=_mean([_diff(c, e) for c, e in zip(pick("C", "medians", "D_off"), pick("E", "medians", "D_off"))]),
                    bright_ml=_mean(pick("E", "v_bright_ml", "N5")), bright_C_ml=out["C"]["v_bright_N5"])
    m_t = pick("T", "labels", "m_pi")
    out["T"].update(m_pi=_mean(m_t), delta_pi=_mean([_diff(t, c) for t, c in zip(m_t, pick("C", "labels", "m_pi"))]),
                    delta_ctrl=_mean([_diff(t, c) for t, c in zip(pick("T", "medians", "Pi_ctrl"),
                                                                  pick("C", "medians", "Pi_ctrl"))]))
    out["J"].update(rho1=_mean(pick("J", "labels", "rho1")),
                    a1_gain=_mean([_diff(j, t) for j, t in zip(pick("J", "labels", "a1"), pick("T", "labels", "a1"))]),
                    rho3=_mean(pick("J", "labels", "rho3")), p3=_mean(pick("J", "labels", "p3")),
                    b3=_mean(pick("J", "labels", "b3")), kappa3=_mean(pick("J", "labels", "kappa3")),
                    m_pi=_mean(pick("J", "labels", "m_pi")), m_pi_T=_mean(m_t),
                    v3_off_ml=_mean(pick("J", "labels", "v3_off_ml")),
                    image_effect=_mean(pick("J", "cross", "image_effect")),
                    label_effect=_mean(pick("J", "cross", "label_effect")),
                    drift_out_band_ml=_mean(pick("J", "cross", "drift_out_band_ml")),
                    drift_out_far_ml=_mean(pick("J", "cross", "drift_out_far_ml")),
                    rho1_T=_mean(pick("T", "labels", "rho1")), rho3_T=_mean(pick("T", "labels", "rho3")),
                    p3_T=_mean(pick("T", "labels", "p3")), kappa3_T=_mean(pick("T", "labels", "kappa3")))
    for arm in ARMS:
        out[arm]["seam_own"] = _mean(pick(arm, "seam", "ratio"))
        out[arm]["drift_far_own"] = _mean(pick(arm, "drift_far"))
        out[arm]["u_bright_ml"] = _mean(pick(arm, "labels", "u_bright_ml"))
    return out


def _at_most(value, bound):
    return value is not None and value <= bound


def _at_least(value, bound):
    return value is not None and value >= bound


def keeps_cavity(row, rule):
    """GIỮ KHOANG: L_X <= 0.5 and L_X - L_C <= 0.15 on the same region (an output NA fails)."""
    return _at_most(row.get("L"), rule["guard_level_f"]) and _at_most(row.get("L_minus_C"), rule["guard_delta_f"])


def _count(rows, test):
    return sum(1 for row in rows if test(row))


def decide(values, eligible, status, cfg):
    """Labels per arm (card "Luật quyết định"), read top down in each group; the first that matches.

    ``values`` is ``{label: case_values(...)}``; ``eligible`` is ``{label: eligibility(...)}``; ``status`` is
    ``{arm: "OK" | "BLOCKED" | "INCOMPLETE"}`` after the failure scopes (C blocks all, T blocks T and J); only the arms
    it names are read. For T and J
    the rET part counts over n_Pi (cases eligible for the rET part and the arm's guard); J's cavity part over n.
    """
    rule = cfg["decision"]
    out = {}
    for arm in [a for a in ("Z", "B", "E", "T", "J") if a in status]:
        labels = sorted(label for label in values if not eligible[label][arm])
        rows = [values[label][arm] for label in labels]
        n, k = len(rows), len(rows) - 1
        entry = {"n": n, "k": k, "cases": labels, "excluded": {label: eligible[label][arm] for label in values
                                                               if eligible[label][arm]}}
        out[arm] = entry
        if status.get(arm) in ("BLOCKED", "INCOMPLETE"):
            entry["label"] = status[arm]
            continue
        keep = [keeps_cavity(row, rule) for row in rows]
        entry["keeps_cavity"] = sum(keep)
        if n < rule["min_cases"]:
            entry["label"] = "INCONCLUSIVE"
            entry["why"] = f"n = {n} < {rule['min_cases']}"
            continue
        if _count(rows, lambda r: _at_most(r.get("L_C"), rule["guard_level_f"])) < k:
            entry["label"] = "INCONCLUSIVE"
            entry["why"] = "C has no cavity in enough cases"
            continue
        if sum(keep) < k:
            entry["label"] = "LOSES_CAVITY"
            continue
        if arm == "Z":
            entry["label"] = _z_label(rows, keep, n, k, rule["z"])
        elif arm == "B":
            entry["label"] = _b_label(rows, keep, n, k, rule["b"])
        elif arm == "E":
            entry["label"] = _e_label(rows, keep, n, k, rule["e"])
        elif arm == "T":
            entry.update(_ret_part(arm, values, eligible, rule))
            entry["label"] = entry.pop("ret")
        else:
            entry["label"] = _j_cavity_label(rows, keep, n, k, rule["j"])
            entry.update(_ret_part(arm, values, eligible, rule))
    for arm in [a for a in ("B", "E") if a in out]:
        out[arm]["bright"] = bright_label(values, eligible, arm, rule["bright"])
    return out


def _z_label(rows, keep, n, k, rule):
    excess = [_at_least(r.get("zeta_C"), rule["zeta_min"]) for r in rows]
    lower = [_at_most(r.get("r_z"), rule["r_z_max"]) for r in rows]
    inside = [r.get("r_yx") is not None and rule["r_yx_range"][0] <= r["r_yx"] <= rule["r_yx_range"][1] for r in rows]
    if sum(excess) < k:
        return "INCONCLUSIVE (NO_BASELINE_EXCESS)"
    if sum(a and b and c and d for a, b, c, d in zip(keep, excess, lower, inside)) >= k:
        return "REDUCES_STRIPES"
    if sum(a and b and c for a, b, c in zip(keep, excess, lower)) >= k:
        return "TRADEOFF"
    if sum(lower) <= n / 2:
        return "NO_EFFECT"
    return "INCONCLUSIVE"


def _b_label(rows, keep, n, k, rule):
    ok = [_at_most(r.get("seam"), rule["sigma_max"]) for r in rows]
    if sum(a and b for a, b in zip(keep, ok)) >= k:
        return "BOUNDARY_WITHIN_TOLERANCE"
    if sum(ok) <= n / 2:
        return "SEAM"
    return "INCONCLUSIVE"


def _e_label(rows, keep, n, k, rule):
    darker = [_at_least(r.get("d_O"), rule["d_min_f"]) for r in rows]
    own = [r.get("d_O") is not None and r.get("d_off") is not None
           and r["d_O"] - max(r["d_off"], 0.0) >= rule["d_min_f"] for r in rows]
    if sum(a and b and c for a, b, c in zip(keep, darker, own)) >= k:
        return "FOLLOWS_OEDEMA"
    if sum(a and b for a, b in zip(keep, darker)) >= k:
        return "NONSPECIFIC_DARKENING"
    if sum(darker) <= n / 2:
        return "NO_OEDEMA_RESPONSE"
    return "INCONCLUSIVE"


def _j_cavity_label(rows, keep, n, k, rule):
    drift = [r.get("rho1") is None or r["rho1"] < rule["rho1_min"] for r in rows]
    adapts = [_at_least(r.get("rho1"), rule["rho1_min"]) and _at_least(r.get("a1_gain"), rule["a1_gain_min"])
              for r in rows]
    if sum(drift) > n / 2:
        return "SCENARIO_DRIFT"
    if sum(a and b for a, b in zip(keep, adapts)) >= k:
        return "CAVITY_LABEL_ADAPTS"
    if sum(adapts) <= n / 2:
        return "NO_CAVITY_GAIN"
    return "INCONCLUSIVE"


def _ret_part(arm, values, eligible, rule):
    """T's or J's rET label over n_Pi: cases eligible for the rET part and for the arm's guard."""
    labels = sorted(label for label in values if not eligible[label]["rET"] and not eligible[label][arm])
    rows = [values[label][arm] for label in labels]
    n, k = len(rows), len(rows) - 1
    part = {"n_pi": n, "k_pi": k, "cases_pi": labels}
    keep = [keeps_cavity(row, rule) for row in rows]
    key = "ret"
    if n < rule["min_cases"]:
        part[key] = "INCONCLUSIVE"
        part["why_ret"] = f"n_Pi = {n} < {rule['min_cases']}"
        return part
    if arm == "T":
        t = rule["t"]
        bright = [_at_least(r.get("m_pi"), t["m_min_f"]) for r in rows]
        own = [r.get("delta_pi") is not None and r.get("delta_ctrl") is not None
               and r["delta_pi"] - max(r["delta_ctrl"], 0.0) >= t["delta_min_f"] for r in rows]
        lift = [_at_least(r.get("delta_pi"), t["delta_min_f"]) for r in rows]
        if sum(a and b and c for a, b, c in zip(keep, bright, own)) >= k:
            part[key] = "FOLLOWS_RET"
        elif sum(a and b and c for a, b, c in zip(keep, bright, lift)) >= k:
            part[key] = "NONSPECIFIC_BRIGHTENING"
        elif sum(a and b for a, b in zip(bright, lift)) <= n / 2:
            part[key] = "NO_RET_RESPONSE"
        else:
            part[key] = "INCONCLUSIVE"
        return part
    j = rule["j"]
    kept = [_at_least(r.get("rho3"), j["rho3_min"]) for r in rows]
    precise = [_at_least(r.get("p3"), j["p3_min"]) for r in rows]
    supported = [_at_least(r.get("b3"), j["b3_min_f"]) for r in rows]
    dropped = [r.get("rho3") is None or r["rho3"] < j["rho3_min"] for r in rows]
    off = [a and r.get("p3") is not None and r["p3"] < j["p3_min"] for a, r in zip(kept, rows)]
    unsupported = [a and b and r.get("b3") is not None and r["b3"] < j["b3_min_f"]
                   for a, b, r in zip(kept, precise, rows)]
    if sum(a and b and c and d for a, b, c, d in zip(keep, kept, precise, supported)) >= k:
        part[key] = "RET_COGENERATED"
    elif sum(dropped) > n / 2:
        part[key] = "RET_DROPPED"
    elif sum(off) > n / 2:
        part[key] = "RET_OFF_SCENARIO"
    elif sum(unsupported) > n / 2:
        part[key] = "RET_UNSUPPORTED"
    else:
        part[key] = "INCONCLUSIVE"
    return part


def bright_label(values, eligible, arm, rule):
    """BRIGHT_REDUCED (secondary): over the cases with V_bright,C >= 0.05 ml and all three seeds, at least
    n_bright - 1 cases with V_bright,X <= 0.5 V_bright,C; n_bright >= 5. Every case's V_bright,C is reported."""
    rows = {label: values[label][arm] for label in sorted(values)}
    subset = [label for label, row in rows.items() if row.get("bright_C_ml") is not None and row.get("bright_ml") is not None
              and row["bright_C_ml"] >= rule["c_min_ml"]]
    n = len(subset)
    passed = [label for label in subset if rows[label]["bright_ml"] <= rule["ratio_max"] * rows[label]["bright_C_ml"]]
    label = ("INCONCLUSIVE" if n < rule["min_cases"] else
             "BRIGHT_REDUCED" if len(passed) >= n - 1 else "NOT_REDUCED")
    return {"label": label, "n_bright": n, "passed": len(passed), "subset": subset,
            "C_ml": {key: row.get("bright_C_ml") for key, row in rows.items()}}


def flags(values, cfg, run_flags):
    """The quality flags, case by case (a flag is on when any case exceeds), with C's value on the same case."""
    rule = cfg["flags"]
    out = {}
    for arm in ARMS:
        seam = {label: v[arm].get("seam_own") for label, v in values.items()}
        drift = {label: v[arm].get("drift_far_own") for label, v in values.items()}
        out[arm] = {
            "SEAM": sorted(label for label, s in seam.items() if s is not None and s > rule["seam_ratio"]),
            "ANCHOR_DRIFT": sorted(label for label, d in drift.items() if d is not None and d > rule["anchor_drift_f"]),
            "C_seam": {label: v["C"].get("seam_own") for label, v in values.items()},
            "C_drift": {label: v["C"].get("drift_far_own") for label, v in values.items()}}
    out["run"] = dict(run_flags)
    return out


def proposed(decisions, flag_table):
    """The automatic part of the reading: a positive label with a flag is proposed as EFFECT_WITH_ARTIFACTS; the
    researcher's image review decides the final label."""
    positive = {"REDUCES_STRIPES", "BOUNDARY_WITHIN_TOLERANCE", "FOLLOWS_OEDEMA", "FOLLOWS_RET",
                "CAVITY_LABEL_ADAPTS", "RET_COGENERATED", "BRIGHT_REDUCED"}
    out = {}
    for arm, entry in decisions.items():
        labels = [entry.get("label")] + ([entry["ret"]] if "ret" in entry else [])
        if arm in ("B", "E"):
            labels.append(entry["bright"]["label"])
        flagged = bool(flag_table[arm]["SEAM"] or flag_table[arm]["ANCHOR_DRIFT"])
        out[arm] = {"labels": labels, "flags_on": flagged,
                    "proposed": ["EFFECT_WITH_ARTIFACTS" if flagged and label in positive else label for label in labels]}
    return out


def arm_status(planned, completed, failed, blocked_run=False, blocked_arms=()):
    """``{arm: "OK" | "BLOCKED" | "INCOMPLETE"}`` with the failure scopes: a failed C unit blocks every arm, a failed
    T unit blocks T and J, another arm's failure blocks that arm; the arms in ``blocked_arms`` (phase V's ID 1 rule,
    ``id1_lock``) are BLOCKED; a missing unit of the arm or of an arm it is compared with leaves it INCOMPLETE.
    ``planned``: unit dicts; ``completed`` and ``failed``: sets of unit keys."""
    failed_arms = {u["arm"] for u in planned if u["key"] in failed}
    missing = {u["arm"] for u in planned if u["key"] not in completed and u["key"] not in failed}
    out = {}
    for arm in ARMS:
        scope = {arm, "C"} | ({"T"} if arm == "J" else set())
        if blocked_run or failed_arms & scope or arm in blocked_arms:
            out[arm] = "BLOCKED"
        elif missing & ({arm} | set(COMPARED.get(arm, ()))):
            out[arm] = "INCOMPLETE"
        else:
            out[arm] = "OK"
    return out
