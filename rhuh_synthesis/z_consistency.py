"""EXP-2026-013 A + B: the run, its saved units, its readouts and its readings.

The card's section "Đề xuất A + B, 2026-12-03" holds the design; the frozen settings are
``configs/experiments/EXP-2026-013_ab.json`` over session 0 (EXP-2026-011), r2, D2, EXP-2026-001 and EXP-2026-012.
The notebook ``notebooks/RHUH_GBM_Colab_z_consistency.ipynb`` loads the models and the data and calls this module; it
holds no sampler, solver, metric or rule.

- Scenes. ``full``: arms A08 and B (session 0's fixed masks) on every slice from the first to the last touching E,
  plus 2 halo slices each side where the frame allows. ``rn``: arms R and N on session 0 r2's 12-slice slab at k = 3%.
  ``w4``: E-eval's W4 on its own slices (no halo). Sampler inputs are pre-op and scenario only.
- Arms. Z0, A05, A09, A10 (pilot only), B025, B075, one AB chosen by the rules, and the P-controls (the z-TV applied
  once to Z0's final image latents: ``Pend*`` at lambda_B, ``Pbud*`` at K x lambda_B; no UNet sampling).
- Units. One folder per (scene, patient, mask arm, arm, seed) under ``units/``; every attempt in its own folder with
  its files, the manifest written last, then ``COMPLETE.json`` naming the attempt. A later session trusts a unit
  only when its input hashes match and every file hash verifies; a unit whose inputs differ is refused (new RUN_TAG).
- ``Geometry`` holds a scene's regions from pre-op inputs and the scenario, and reads saved units on the CPU. Every
  decision table is recomputed from saved files (``collect``), never from tensors in memory.
- Readings follow the card's section 9 with the decisions recorded in the config.

Scenario labels are synthetic, never ground truth. Records name patients by V labels (T labels for training).
"""

import copy
import hashlib
import json
import math
import os
import time
import traceback
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import z_continuity as ZC
from . import z_regularization as ZR
from .cavity_level import level_image, primary_scorer
from .codec import CLASS_IDS
from .controls import frame_spacing
from .e_eval import W4, _bootstrap_mean, _sample, _stratified, volume_inputs
from .localized_wiring import floored_ratio, masked_mae
from .manifest import canonical_json, write_once_json
from .pilot import load_stack, save_stack
from .representation import crop_forward, make_crop_map
from .residual_share import share_inputs, split_vae_check
from .residual_test import ARMS as SESSION_ARMS
from .residual_test import (add_soft_sources, bright_excess, gate1_stats, image_readouts, patient_values, post_levels,
                            pre_levels, readout_regions, region_median, session_inputs, to_f)
from .sampling import decode_images, decode_pair, latent_support
from .scaffold import compose_edit, edit_regions
from .working_grid import crop_image, image_back, labels_back

CONFIG = "configs/experiments/EXP-2026-013_ab.json"
MASK_SPECS = {"A08": SESSION_ARMS["A08"], "B": SESSION_ARMS["B"], "R": SESSION_ARMS["R"], "N": SESSION_ARMS["N"],
              "W4": W4}
SCENE_OF = {"A08": "full", "B": "full", "R": "rn", "N": "rn", "W4": "w4"}
SAMPLING_CODE = ("sampling.py", "localized_wiring.py", "z_regularization.py", "z_consistency.py")
READINGS = ("TECHNICAL_FAIL", "HARM", "INCONCLUSIVE", "REDUCED", "Z_ACCEPTABLE_DEV")
LEVEL = {name: k for k, name in enumerate(READINGS)}
PASS, HARM, OPEN, NA, PENDING = "PASS", "HARM", "UNDETERMINED", "NA", "PENDING"
A08_GUARDS = ("ryx", "cavity_iqr", "boundary", "target_mae", "diversity", "oversmooth", "identity")
SAFETY = ("cavity_retention", "ret_retention", "abs_contrast", "far_control")
VALID_IDS = {0, *CLASS_IDS}


class UnitFailure(RuntimeError):
    """A unit could not be completed; its attempt folder holds the traceback."""


# ------------------------------------------------------------------------------------------------ config ----

def load_config(repo="."):
    cfg = json.loads((Path(repo) / CONFIG).read_text(encoding="utf-8"))
    if not cfg["status"].startswith("frozen"):
        raise ValueError("EXP-2026-013_ab is not frozen: stop")
    return cfg


INHERITED = {"s0": ("configs/experiments/EXP-2026-011.json", "session0"),
             "r2": ("configs/experiments/EXP-2026-011_r2.json", None),
             "d2": ("configs/experiments/EXP-2026-008_d2.json", None),
             "exp001": ("configs/experiments/EXP-2026-001.json", None),
             "exp010": ("configs/experiments/EXP-2026-010.json", None),
             "exp012": ("configs/experiments/EXP-2026-012.json", None)}


def load_settings(repo="."):
    """The frozen config and the inherited ones (the config's ``inherits``): ``{"cfg", "s0", "r2", ...}``."""
    out = {"cfg": load_config(repo)}
    for name, (path, block) in INHERITED.items():
        data = json.loads((Path(repo) / path).read_text(encoding="utf-8"))
        out[name] = data if block is None else data[block]
    return out


def run_hashes(repo, checkpoint_sha256):
    """The hashes a unit is keyed by: every config file read (one combined hash), the checkpoint and the code."""
    configs = {path: file_sha256(Path(repo) / path) for path in [CONFIG] + [p for p, _ in INHERITED.values()]}
    return {"config": sha256_json(configs), "configs": configs, "checkpoint": str(checkpoint_sha256),
            "code": code_sha256(repo)}


def extent_slices(arrays, cfg):
    """The full extent's slice count of one patient (the pilot rule's input): pre-op only."""
    image_region, _ = edit_regions(arrays["pre_label"], frame_spacing(arrays["frame_affine"]))
    return full_extent(image_region, cfg["recipes"]["continuity"]["halo_slices"])[1]


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, (np.ndarray, torch.Tensor)):
        return jsonable(value.tolist())
    return value


def sha256_json(obj):
    return hashlib.sha256(canonical_json(jsonable(obj)).encode("utf-8")).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(np.asarray(array))
        digest.update(str((array.dtype.str, array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def code_sha256(repo="."):
    """The sampling code a unit depends on: a change asks for a new RUN_TAG."""
    return {name: file_sha256(Path(repo) / "rhuh_synthesis" / name) for name in SAMPLING_CODE}


def timesteps_run(scheduler, num_inference_steps, t_start):
    """The timesteps a run from ``t_start`` actually takes on the frozen schedule (card section 4)."""
    from .sampling import _start_index

    probe = copy.deepcopy(scheduler)
    probe.set_timesteps(num_inference_steps)
    return [int(t) for t in probe.timesteps[_start_index(probe.timesteps, t_start):]]


def training_labels(members):
    """``{T01: patient, ...}`` in sorted patient order; records use the T labels only."""
    return {f"T{k + 1:02d}": patient for k, patient in enumerate(sorted(members))}


def lock_gpu(store, name):
    """Every unit of a run comes from one GPU type (card 7 and 8.3: no gate across GPUs). The first session writes
    ``gpu.json``; a later session (its copy fetched from Drive first) on another GPU type stops."""
    store.local("gpu.json")
    try:
        write_once_json(store.root / "gpu.json", {"gpu": str(name)})
    except FileExistsError as error:
        raise RuntimeError(f"This run's units come from another GPU than {name!r}: {error}") from error


# ----------------------------------------------------------------------------------------------- arms ----

def p_arm_name(kind, lam):
    return f"P{'end' if kind == 'end' else 'bud'}{int(round(lam * 1000)):03d}"


def p_arms(lam):
    return [p_arm_name("end", lam), p_arm_name("budget", lam)]


def arm_settings(cfg, arm, *, k_steps, ab=None):
    """``{"noise_rho", "lam", "mechanism", "p"}`` of an arm; ``p`` is None or ``{"kind", "lam_b", "strength"}``."""
    if arm in cfg["arms"]:
        entry = cfg["arms"][arm]
        return {"noise_rho": float(entry["noise_rho"]), "lam": float(entry["lam"]), "mechanism": entry["mechanism"],
                "p": None}
    if arm == "AB":
        if ab is None:
            raise ValueError("AB has no settings before the A and B selection")
        return {"noise_rho": float(ab["noise_rho"]), "lam": float(ab["lam"]), "mechanism": "AB", "p": None}
    for lam in cfg["tv"]["lam_grid"]:
        for kind in ("end", "budget"):
            if arm == p_arm_name(kind, lam):
                strength = lam if kind == "end" else k_steps * lam
                return {"noise_rho": 0.0, "lam": 0.0, "mechanism": "P",
                        "p": {"kind": kind, "lam_b": float(lam), "strength": float(strength)}}
    raise ValueError(f"Unknown arm {arm!r}")


def unit_key(scene, label, mask_arm, arm, seed, path="default"):
    return f"{scene}/{label}/{mask_arm}/{arm}{'' if path == 'default' else '_' + path}/seed{int(seed)}"


# ---------------------------------------------------------------------------------------------- scenes ----

def full_extent(image_region, halo):
    """``(start, slices)``: the first to the last slice touching E, plus ``halo`` slices each side inside the frame."""
    touched = np.flatnonzero(np.asarray(image_region, bool).any(axis=(1, 2)))
    if not len(touched):
        raise ValueError("The edit region E is empty")
    start = max(int(touched[0]) - int(halo), 0)
    stop = min(int(touched[-1]) + 1 + int(halo), np.asarray(image_region).shape[0])
    return start, stop - start


def scene_inputs(scene, arrays, settings, rank):
    """Frame inputs of one scene (pre-op and scenario only). ``rank`` sets the scenario seed (2026 + rank)."""
    cfg, s0, r2, d2 = settings["cfg"], settings["s0"], settings["r2"], settings["d2"]
    if scene == "full":
        image_region, _ = edit_regions(arrays["pre_label"], frame_spacing(arrays["frame_affine"]))
        slab = full_extent(image_region, cfg["recipes"]["continuity"]["halo_slices"])
        return session_inputs(arrays, s0, d2, rank, cavity_value=s0["cavity_value"], ring_mm=s0["ring_mm"], slab=slab)
    if scene == "rn":
        return share_inputs(arrays, s0, r2, d2, rank, cfg["recipes"]["rn"]["k"])
    if scene == "w4":
        return volume_inputs(arrays)
    raise ValueError(f"Unknown scene {scene!r}")


class Geometry:
    """One scene of one patient on the CPU: its regions (pre-op inputs and the scenario), its real references and its
    readouts of saved units. The post-op foreground and support enter the scoring ROI only (card 8.1); every arm of a
    patient is read on the same voxels. Needs no model."""

    def __init__(self, scene, label, cohort, arrays, settings, rank, *, export_sha256):
        cfg, s0 = settings["cfg"], settings["s0"]
        m, rep = cfg["metrics"], settings["exp001"]["representation"]
        self.scene, self.label, self.cohort, self.rank = scene, label, cohort, int(rank)
        self.arrays, self.settings, self.export_sha256 = arrays, settings, export_sha256
        self.inputs = inputs = scene_inputs(scene, arrays, settings, rank)
        self.spacing = ZC.check_unit_spacing(inputs["spacing"])
        self.zs = slice(int(inputs["slab_start"]), int(inputs["slab_start"]) + int(inputs["slices"]))
        self.slice_indices = list(range(self.zs.start, self.zs.stop))
        self.crop = make_crop_map(arrays["pre_foreground"], crop_mm=rep["crop_mm"], out_px=rep["out_px"])
        self.frame_hw = tuple(np.asarray(arrays["pre_label"]).shape[1:])
        self.frame_affine = np.asarray(arrays["frame_affine"], float)
        self.support = self.crop["covered_yx"][None] & np.asarray(arrays["pre_foreground"], bool)[self.zs]
        post_valid = (np.asarray(arrays["post_foreground"], bool) & np.asarray(arrays["post_support"], bool))[self.zs]
        self.usable = self.support & post_valid
        self.core = np.asarray(inputs["core"], bool)
        self.common_core = self.core & self.usable
        self.voxels = ZC.interior(self.common_core)
        intended = int(ZC.interior(self.core).sum())
        self.missing_coverage = 1.0 - int(self.voxels.sum()) / intended if intended else 1.0
        self.levels = pre_levels(arrays)
        self.weight = np.asarray(inputs["weight"], np.float32)
        self.image_region = np.asarray(inputs["image_region"], bool)
        self.outside_e = self.support & ~self.image_region
        grid_region = crop_forward(self.image_region.astype(np.uint8), self.crop).astype(bool)
        self.image_support = latent_support(grid_region)[:, 0].numpy()
        self.record = {"scene": scene, "label": label, "cohort": cohort, "slab_start": self.zs.start,
                       "slices": len(self.slice_indices), "core_voxels": int(self.core.sum()),
                       "roi_voxels": int(self.voxels.sum()), "intended_roi_voxels": intended,
                       "missing_coverage": self.missing_coverage}
        if scene in ("full", "w4"):
            self._continuity_regions(settings)
            real = self._references(arrays)
            self.references = {name: ZC.absolute_readout(to_f(image, lv), self.voxels, spacing=self.spacing,
                                                         min_voxels=m["min_voxels"], yx_floor=m["yx_floor"])
                               for name, (image, lv) in real.items()}
            self.band = ZC.reference_band(self.references)
            self.record.update(band=self.band, zone_voxels={k: int(v.sum()) for k, v in self.zones.items()})
        if scene == "full":
            self.cavity = self.core & np.asarray(inputs["mask_region"], bool)
            self.boundary = ZC.boundary_geometry(self.cavity, self.usable, self.spacing, m["boundary"]["band_mm"])
            full_level = level_image(np.asarray(arrays["pre_image"], np.float32), np.asarray(arrays["pre_label"]),
                                     self.spacing, inputs["level"]["value"])
            if not np.array_equal(full_level[self.zs], inputs["images"]["level_start"]):
                raise ValueError("The full-frame level start differs from the scene's")
            self.full_base = full_level
            self.scorer = primary_scorer(arrays, settings["exp001"]["evaluation"])[0]
            self.record["boundary_voxels"] = int(self.boundary["band"].sum())
        if scene in ("full", "rn"):
            self.regions = readout_regions(SimpleNamespace(crop=self.crop), arrays, inputs,
                                           s0["false_bright"]["stable_mm"])
            self.record["pieces_voxels"] = int(self.regions["pieces"].sum())
        if scene == "w4":
            self.full_base = np.asarray(inputs["full"]["scaffold"], np.float32)
        self.record["scenario"] = inputs.get("scenario_record")
        self.record["share"] = inputs.get("share")
        self.sha256 = self._sha256()
        self.record["scene_sha256"] = self.sha256
        self._tv = {}

    def _continuity_regions(self, settings):
        """Section 8.1's split readouts beside the interior core: middle and poles (EXP-2026-012's rule), the
        transition band (0 < edit weight < 1) and the ends of the extent (E's first and last slices); voxels whose
        six neighbours lie inside the slab and the usable region."""
        zones = ZC.zone_slices(self.core, settings["exp012"]["voxels"]["pole_area_fraction"])
        inner = ZC.interior(np.ones(self.core.shape, bool))
        valid = ZC.interior(self.usable) & inner
        touched = np.flatnonzero(self.image_region.any(axis=(1, 2)))
        ends = np.zeros(self.core.shape, bool)
        for z in (touched[0], touched[-1]):
            ends[z] = (self.weight[z] > 0) & valid[z]
        self.zones = {"middle": self.voxels & zones["middle"][:, None, None],
                      "poles": self.voxels & zones["poles"][:, None, None],
                      "transition": (self.weight > 0) & (self.weight < 1) & valid, "ends": ends}

    def _references(self, arrays):
        pre = np.asarray(arrays["pre_image"], np.float32)[self.zs]
        post = np.asarray(arrays["post_image"], np.float32)[self.zs]
        lv_pre, lv_post = pre_levels(arrays), post_levels(arrays)
        return {"pre": (pre, lv_pre), "post": (post, lv_post),
                "pre_grid": (ZC.grid_round_trip(pre, self.crop, self.frame_hw), lv_pre),
                "post_grid": (ZC.grid_round_trip(post, self.crop, self.frame_hw), lv_post)}

    def _sha256(self):
        inputs = self.inputs
        arrays = [np.asarray(inputs[k]) for k in ("core", "weight", "image_region", "mask_region")]
        arrays += [np.asarray(inputs["images"][k]) for k in sorted(inputs["images"])]
        arrays += [np.asarray(inputs["masks"][k]) for k in sorted(inputs["masks"])]
        if "pieces" in inputs:
            arrays.append(np.asarray(inputs["pieces"]))
        if "soft_p" in inputs:
            arrays += [np.asarray(inputs["soft_p"][k]) for k in ("full", "carved")]
        extra = {k: inputs.get(k) for k in ("scenario_record", "level", "share", "scenario_ids")}
        return hashlib.sha256((array_sha256(*arrays) + sha256_json(extra)).encode()).hexdigest()

    # ---- TV support (card 6.2) ----

    def protection(self):
        """The scenario pieces of the R/N scene (one map for R and N); none elsewhere."""
        return np.asarray(self.inputs["pieces"], bool) if self.scene == "rn" else None

    def tv_support(self, tv_cfg):
        """TV cells and edges: the pre-op core eroded by 1 mm, inside the coverage and the pre-op foreground, edit
        weight 1, minus the protection; all-pixel cells; edges on consecutive slices only."""
        if "support" not in self._tv:
            region = ZR.tv_region(self.core, self.support, self.weight, self.spacing, erode_mm=tv_cfg["erode_mm"],
                                  protect=self.protection(), protect_mm=tv_cfg["protect_mm"])
            cells = ZR.tv_cells(region, self.crop, cell=tv_cfg["cell"])
            if (cells & ~self.image_support).any():
                raise ValueError("A TV cell lies outside the image region's latent support")
            edges = ZR.tv_edges(cells, self.slice_indices)
            grid_core = crop_forward(self.core.astype(np.uint8), self.crop).astype(bool)
            core_cells = latent_support(grid_core)[:, 0].numpy()
            self._tv["support"] = {
                "cells": cells, "edges": edges, "frame_voxels": int(region.sum()), "cell_count": int(cells.sum()),
                "edge_count": int(edges.sum()), "core_cells": int(core_cells.sum()),
                "share_of_core_cells": float(cells.sum() / core_cells.sum()) if core_cells.any() else 0.0,
                "status": "SOLVABLE" if edges.any() else ZR.STATUS_NO_EDGES, "sha256": array_sha256(cells, edges)}
        return self._tv["support"]

    # ---- composition and readouts ----

    def base_image(self, mask_arm):
        return np.asarray(self.inputs["images"][MASK_SPECS[mask_arm]["image"]], np.float32)

    def compose(self, mask_arm, raw_images, raw_masks):
        """The decoded slab in the frame blended over the arm's start with the edit weight; fixed masks are the
        decoded source, a free mask (W4) is composed with the empty start inside M as E-eval does."""
        frame = image_back(raw_images, self.crop, self.frame_hw)
        labels = labels_back(raw_masks, self.crop, self.frame_hw)
        base = self.base_image(mask_arm)
        if MASK_SPECS[mask_arm].get("mask_stream") == "fixed":
            image, mask = compose_edit(frame, base, self.weight, labels, labels, np.zeros(frame.shape, bool),
                                       fixed_mask=True)
        else:
            image, mask = compose_edit(frame, base, self.weight, labels, self.inputs["masks"]["start_empty"],
                                       self.inputs["mask_region"])
        return frame, image, mask

    def identity_error(self, mask_arm, image):
        """Largest |composed - start| where the edit weight is 0 (card 8.3: at most 1e-6)."""
        outside = self.weight == 0
        if not outside.any():
            return 0.0
        return float(np.abs(np.asarray(image, np.float32) - self.base_image(mask_arm))[outside].max())

    def spliced(self, image):
        full = np.array(self.full_base, copy=True)
        full[self.zs] = image
        return full

    def readout(self, mask_arm, folder, manifest, *, round_trip=None):
        """Every readout of one saved unit, from its files (card section 8)."""
        cfg, s0 = self.settings["cfg"], self.settings["s0"]
        m = cfg["metrics"]
        image, labels, raw_images, raw_masks = load_unit(folder)
        expected = (len(self.slice_indices),) + self.frame_hw
        if image.shape != expected or labels.shape != expected:
            raise ValueError(f"{folder}: composed shape {image.shape}, expected {expected}")
        meta = manifest["meta"]
        out = {"identity_outside_e_max": self.identity_error(mask_arm, image),
               "label_ids": sorted(int(v) for v in np.unique(labels)), "raw_masks_sha256": array_sha256(raw_masks),
               "fixed_mask_differing_pixels": meta.get("fixed_mask_differing_pixels"), "seconds": meta.get("seconds"),
               "batch": meta.get("batch"), "peak_gib": meta.get("peak_gib"), "gpu": meta.get("gpu"),
               "tv": (meta.get("tv") or {}).get("summary"), "prox": meta.get("prox")}
        if round_trip is not None:
            tol = self.settings["d2"]["tolerances"]
            frame = image_back(raw_images, self.crop, self.frame_hw)
            out["drift"] = floored_ratio(masked_mae(frame, self.base_image(mask_arm), self.outside_e), round_trip,
                                         floor=tol["denominator_floor"], flag_above=tol["ratio_flag"])
        f = to_f(image, self.levels)
        if self.scene in ("full", "w4"):
            read = lambda voxels: ZC.absolute_readout(f, voxels, spacing=self.spacing, min_voxels=m["min_voxels"],
                                                      yx_floor=m["yx_floor"])
            out["continuity"] = read(self.voxels)
            out["zones"] = {name: read(voxels) for name, voxels in self.zones.items()}
        if self.scene == "full":
            out["cavity_iqr"] = ZC.region_iqr(f, self.common_core, min_voxels=m["min_voxels"])
            out["boundary"] = ZC.normal_gradient(f, self.boundary, min_voxels=m["boundary"]["min_voxels"])
            out["core_median"] = region_median(image, self.common_core)
            mae, reason = self.scorer(self.spliced(image))
            out["target_mae"] = None if reason else float(mae)
            out["target_mae_na_reason"] = reason or None
            out["session0"] = {"gate1": gate1_stats(f, self.regions["gate1_core"], self.spacing,
                                                    s0["gate1"]["boundary_band_mm"]),
                               "bright_excess": bright_excess(image, self.regions["core_wall"], self.regions["far"],
                                                              z_min=s0["false_bright"]["z_min"],
                                                              min_far_voxels=s0["false_bright"]["min_far_voxels"])}
        if self.scene == "rn":
            out["rn"] = image_readouts(image, self.levels, self.regions, s0, self.spacing)
        return jsonable(out)

    def f_volume(self, folder):
        image, _, _, _ = load_unit(folder)
        return to_f(image, self.levels)


def load_unit(folder):
    with np.load(Path(folder) / "composed.npz") as data:
        image, labels = data["image"].astype(np.float32), data["labels"]
    raw_images, raw_masks = load_stack(Path(folder) / "raw.npz")
    return image, labels, raw_images, raw_masks


class Scene:
    """A scene's sampler (encoded conditions, sources and the soft fixed masks) over its ``Geometry``; GPU."""

    def __init__(self, geometry, models, text_config, *, batch):
        from .localized_wiring import SlabSampler

        self.geometry = g = geometry
        self.name, self.label = g.scene, g.label
        cfg, s0 = g.settings["cfg"], g.settings["s0"]
        m = models
        self.models = m
        self.sampler = SlabSampler(g.inputs, g.arrays, vae=m["vae"], encode_text=m["encode_text"],
                                   text_config=text_config, codec=m["codec"], crop_mm=m["crop_mm"], out_px=m["out_px"],
                                   device=m["device"], batch=batch)
        if self.sampler.slice_indices != g.slice_indices:
            raise ValueError("The sampler's slices differ from the geometry's")
        self.na, self.vae_check, self._source_labels = {}, {}, {}
        if g.scene in ("full", "rn"):
            if m["codec"] != "class_separated_rgb":
                raise ValueError("The soft cavity channel is defined for the class-separated codec only")
            sources = add_soft_sources(self.sampler, g.inputs, m["vae"], batch=batch)
            parts = ["cavity"] if g.scene == "full" else ["residual"]
            if g.scene == "rn" and g.record["pieces_voxels"] < cfg["recipes"]["rn"]["min_piece_voxels"]:
                self.na["residual"] = f"{g.record['pieces_voxels']} piece voxels inside the slab and the support"
                parts = []
            if parts:
                self.vae_check = split_vae_check(m["vae"], self.sampler, sources, s0["vae_check"], parts, batch=batch)
            if g.scene == "rn" and "residual" in self.vae_check and not self.vae_check["residual"]["pass"]:
                self.na["residual"] = "the VAE check of R and N failed (r2: NA for that share)"
        self.round_trip = {name: masked_mae(self.sampler.round_trip[name], g.inputs["images"][name], g.outside_e)
                           for name in self.sampler.round_trip}

    def source_labels(self, mask_arm, batch):
        """The decoded source mask of a fixed-mask arm (card 8.3: the output must equal it), decoded at ``batch``."""
        key = (mask_arm, int(batch))
        if key not in self._source_labels:
            spec, s = MASK_SPECS[mask_arm], self.sampler
            n, parts = len(s.slice_indices), []
            for start in range(0, n, batch):
                rows = slice(start, min(start + batch, n))
                parts.append(decode_pair(self.models["vae"], s.sources[spec["image"]][rows],
                                         s.mask_sources[spec["mask"]][rows], mask_codec=self.models["codec"])[1])
            self._source_labels[key] = np.concatenate(parts)
        return self._source_labels[key]

    def record(self):
        """The scene record (written once per scene; ``check_scene`` compares a later session's)."""
        return jsonable({**self.geometry.record, "export_sha256": self.geometry.export_sha256,
                         "vae_check": self.vae_check, "na": self.na, "round_trip_outside_e": self.round_trip})


def check_scene(store, scene):
    """Write the scene record once; a later session (its copy fetched from Drive first) must find the same scene
    hash, export, NA set and VAE verdicts."""
    relative = Path("scenes", scene.name, scene.label, "scene.json")
    record = scene.record()
    path = store.local(relative)
    if path is None:
        write_once_json(store.root / relative, record)
        return record
    saved = json.loads(path.read_text(encoding="utf-8"))
    for key in ("scene_sha256", "export_sha256", "slab_start", "slices", "na"):
        if saved.get(key) != record.get(key):
            raise ValueError(f"{scene.name}/{scene.label}: {key} differs from the saved scene record")
    verdicts = lambda r: {k: v.get("pass") for k, v in (r.get("vae_check") or {}).items()}
    if verdicts(saved) != verdicts(record):
        raise ValueError(f"{scene.name}/{scene.label}: the VAE-check verdict differs from the saved scene record")
    return saved


def load_scene_record(store, scene, label):
    path = store.local(Path("scenes", scene, label, "scene.json"))
    return None if path is None else json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------- scale ----

def scale_cells(arrays, *, crop_mm, out_px, cell=8):
    """``(grid images [L, H, W], valid cells [L, h, w])`` of one training patient's pre-op image: slices with at least
    one cell whose pixels all lie in the crop coverage and the pre-op foreground."""
    foreground = np.asarray(arrays["pre_foreground"], bool)
    crop = make_crop_map(foreground, crop_mm=crop_mm, out_px=out_px)
    valid = crop_forward((foreground & crop["covered_yx"][None]).astype(np.uint8), crop).astype(bool)
    cells = ZR.valid_cells(valid, cell)
    keep = cells.any(axis=(1, 2))
    grid = np.clip(crop_image(np.asarray(arrays["pre_image"], np.float32), crop), 0.0, 1.0)
    return grid[keep], cells[keep]


def train_scale(patients, vae, cfg, *, crop_mm, out_px, batch=8):
    """Section 6.3's scale from the training patients' real pre-op images. ``patients``: ``[(T label, arrays)]``.
    Latents are posterior means times the scaling factor. Returns the record (no patient ID) with its SHA-256."""
    from .model import encode_pre_image

    sc = cfg["tv"]["scale"]
    latents, cells = {}, {}
    for label, arrays in patients:
        grid, valid = scale_cells(arrays, crop_mm=crop_mm, out_px=out_px, cell=cfg["tv"]["cell"])
        parts = []
        for start in range(0, len(grid), batch):
            x = torch.from_numpy(np.ascontiguousarray(grid[start : start + batch]))[:, None]
            parts.append(encode_pre_image(vae, x).float().cpu())
        latents[label], cells[label] = torch.cat(parts).numpy(), valid
    out = ZR.channel_scale(latents, cells, max_cells=sc["max_cells"], seed=sc["seed"], floor=sc["floor"])
    record = jsonable({"sigma": out["sigma"], "cells_per_patient": out["cells_per_patient"],
                       "patients": out["patients"], "valid_cells": out["valid_cells"], "settings": sc})
    record["sha256"] = sha256_json(record)
    return record


def check_scale(record):
    body = {k: v for k, v in record.items() if k != "sha256"}
    if sha256_json(body) != record["sha256"]:
        raise ValueError("scale.json does not match its SHA-256")
    return record


# ------------------------------------------------------------------------------------------------- units ----

class UnitStore:
    """Saved units under ``root/units``; ``fetch(relative)`` (optional) pulls a file from Drive on resume."""

    def __init__(self, root, fetch=None):
        self.root, self.fetch = Path(root), fetch

    def _rel(self, key, *parts):
        return Path("units", *key.split("/"), *parts)

    def local(self, relative):
        """The local path of a run file, fetched from Drive when missing here; None if it exists nowhere."""
        path = self.root / relative
        if not path.exists() and self.fetch is not None:
            try:
                self.fetch(Path(relative).as_posix())
            except FileNotFoundError:
                return None
        return path if path.exists() else None

    def completed(self, key, expected):
        """``(attempt folder, manifest)`` of a complete unit with these inputs; None if the unit is not complete.
        A complete unit with other inputs raises (a changed config or code needs a new RUN_TAG)."""
        pointer = self.local(self._rel(key, "COMPLETE.json"))
        if pointer is None:
            return None
        info = json.loads(pointer.read_text(encoding="utf-8"))
        if info["inputs_sha256"] != sha256_json(expected):
            raise ValueError(f"{key}: a complete unit with other inputs exists; start a new RUN_TAG")
        attempt = self._rel(key, info["attempt"])
        manifest_path = self.local(attempt / "manifest.json")
        if manifest_path is None or file_sha256(manifest_path) != info["manifest_sha256"]:
            raise ValueError(f"{key}: the manifest named by COMPLETE.json is missing or changed")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["status"] != "COMPLETE" or manifest["inputs"] != jsonable(expected):
            raise ValueError(f"{key}: the manifest does not match COMPLETE.json")
        for name, digest in manifest["files"].items():
            path = self.local(attempt / name)
            if path is None or file_sha256(path) != digest:
                raise ValueError(f"{key}: {name} is missing or fails its hash")
        return self.root / attempt, manifest

    def begin(self, key, expected, phase):
        if (self.root / self._rel(key, "COMPLETE.json")).exists():
            raise FileExistsError(f"{key} is complete; a complete unit is never overwritten")
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_{os.getpid()}_{uuid.uuid4().hex[:6]}"
        attempt = self.root / self._rel(key, f"attempt_{stamp}")
        attempt.mkdir(parents=True)
        write_once_json(attempt / "attempt.json", jsonable({"status": "ATTEMPTED", "key": key, "phase": phase,
                                                            "inputs": expected, "started_utc": stamp}))
        return attempt

    def finish(self, key, attempt, expected, meta):
        files = {p.name: file_sha256(p) for p in sorted(attempt.iterdir())
                 if p.is_file() and p.name not in ("attempt.json", "manifest.json", "failure.json")}
        manifest = jsonable({"status": "COMPLETE", "key": key, "inputs": expected, "files": files, "meta": meta,
                             "finished_utc": time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())})
        path, _ = write_once_json(attempt / "manifest.json", manifest)
        write_once_json(self.root / self._rel(key, "COMPLETE.json"),  # the file's own bytes (newlines differ by OS)
                        {"attempt": attempt.name, "inputs_sha256": sha256_json(expected),
                         "manifest_sha256": file_sha256(path)})
        return attempt, manifest

    def fail(self, attempt, error):
        text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        write_once_json(attempt / "failure.json", {"status": "FAILED", "error": f"{type(error).__name__}: {error}",
                                                   "traceback": text})

    def failures(self, key):
        """Error lines of the unit's failed attempts (oldest first)."""
        folder = self.root / self._rel(key)
        if not folder.is_dir():
            return []
        return [json.loads((a / "failure.json").read_text(encoding="utf-8"))["error"]
                for a in sorted(folder.glob("attempt_*")) if (a / "failure.json").exists()]


class Context:
    """What reading saved units needs, without a model: settings, the store, hashes, K, the scale and the AB arm."""

    def __init__(self, *, settings, store, hashes, k_steps, scale=None, ab=None):
        self.settings, self.cfg = settings, settings["cfg"]
        self.store, self.hashes, self.k_steps = store, hashes, int(k_steps)
        self.scale, self.ab = scale, ab
        if self.k_steps != self.cfg["model"]["expected_timesteps"]:
            raise ValueError(f"{self.k_steps} timesteps from t = {self.cfg['model']['t_start_value']}, the config "
                             f"expects {self.cfg['model']['expected_timesteps']}")
        if settings["d2"]["starts"][self.cfg["model"]["t_start"]] != self.cfg["model"]["t_start_value"]:
            raise ValueError("The named start differs from the frozen t_start")

    def arm(self, arm):
        return arm_settings(self.cfg, arm, k_steps=self.k_steps, ab=self.ab)

    def unit_inputs(self, geometry, mask_arm, arm, seed, *, path="default"):
        """The input record a unit is keyed by; a P unit also names its Z0 source's manifest."""
        settings = self.arm(arm)
        uses_tv = settings["lam"] > 0 or settings["p"] is not None
        if uses_tv and self.scale is None:
            raise ValueError("The train-only scale is needed before a TV arm")
        model = self.cfg["model"]
        expected = {
            "experiment": "EXP-2026-013", "config_sha256": self.hashes["config"],
            "checkpoint_sha256": self.hashes["checkpoint"], "code_sha256": self.hashes["code"],
            "scene": geometry.scene, "label": geometry.label, "export_sha256": geometry.export_sha256,
            "scene_sha256": geometry.sha256, "slices": [geometry.zs.start, len(geometry.slice_indices)],
            "mask_arm": mask_arm, "arm": arm, "arm_settings": settings, "seed": int(seed), "path": path,
            "num_inference_steps": model["num_inference_steps"], "guidance_scale": model["guidance_scale"],
            "t_start": model["t_start_value"], "scale_sha256": self.scale["sha256"] if uses_tv else None,
            "support_sha256": geometry.tv_support(self.cfg["tv"])["sha256"] if uses_tv else None,
        }
        if settings["p"] is not None:
            source = self.unit(geometry, mask_arm, "Z0", seed)
            if source is None:
                raise UnitFailure(f"{unit_key(geometry.scene, geometry.label, mask_arm, 'Z0', seed)} must be "
                                  f"complete before {arm}")
            expected["source_manifest_sha256"] = file_sha256(source[0] / "manifest.json")
        return expected

    def unit(self, geometry, mask_arm, arm, seed, *, path="default"):
        """The complete unit ``(folder, manifest)`` or None."""
        key = unit_key(geometry.scene, geometry.label, mask_arm, arm, seed, path)
        try:
            expected = self.unit_inputs(geometry, mask_arm, arm, seed, path=path)
        except UnitFailure:
            return None
        return self.store.completed(key, expected)


class Run(Context):
    """A GPU session: ``Context`` plus the models; samples and saves units."""

    def __init__(self, *, settings, models, text_config, store, hashes, scale=None, ab=None, say=None):
        k = len(timesteps_run(models["scheduler"], models["num_inference_steps"],
                              settings["d2"]["starts"][settings["cfg"]["model"]["t_start"]]))
        super().__init__(settings=settings, store=store, hashes=hashes, k_steps=k, scale=scale, ab=ab)
        model = self.cfg["model"]
        if (models["num_inference_steps"], models["guidance_scale"]) != (model["num_inference_steps"],
                                                                          model["guidance_scale"]):
            raise ValueError("The models' sampling settings differ from the frozen config")
        rep = settings["exp001"]["representation"]
        if (models["crop_mm"], models["out_px"]) != (rep["crop_mm"], rep["out_px"]):
            raise ValueError("The models' crop differs from the representation the geometry uses")
        self.models, self.text_config = models, text_config
        self.say = say or (lambda *_: None)
        self.batch = self.cfg["batch"]["pairs"]
        self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        self._scenes = {}

    def scene(self, geometry):
        """The patient's ``Scene`` (one kept at a time: a new patient releases the previous sampler)."""
        key = (geometry.scene, geometry.label)
        if key not in self._scenes:
            self._scenes.clear()
            scene = Scene(geometry, self.models, self.text_config, batch=self.cfg["batch"]["pairs"])
            check_scene(self.store, scene)
            self._scenes[key] = scene
        return self._scenes[key]

    def _save(self, geometry, mask_arm, folder, raw_images, raw_masks, image_latents):
        save_stack(folder / "raw.npz", raw_images, raw_masks)
        _, image, labels = geometry.compose(mask_arm, raw_images, raw_masks)
        if not np.isfinite(image).all():
            raise FloatingPointError("Non-finite composed voxels")
        np.savez_compressed(folder / "composed.npz", image=image.astype(np.float32), labels=labels.astype(np.uint8))
        np.savez_compressed(folder / "latents.npz", image=np.asarray(image_latents, np.float32))
        return {"identity_outside_e_max": geometry.identity_error(mask_arm, image),
                "label_ids": sorted(int(v) for v in np.unique(labels)), "frame_shape": list(image.shape),
                "grid_shape": list(np.asarray(raw_images).shape), "gpu": self.gpu}

    def sample_unit(self, geometry, mask_arm, arm, seed, *, phase, path="default"):
        """Sample, save and close one unit, or return the complete one. ``path="forced_global"`` (the parity check)
        takes the timestep-by-timestep path without TV."""
        settings = self.arm(arm)
        if settings["p"] is not None:
            return self.p_unit(geometry, mask_arm, arm, seed, phase=phase)
        if path not in ("default", "forced_global"):
            raise ValueError(f"Unknown path {path!r}")
        key = unit_key(geometry.scene, geometry.label, mask_arm, arm, seed, path)
        expected = self.unit_inputs(geometry, mask_arm, arm, seed, path=path)
        found = self.store.completed(key, expected)
        if found is not None:
            return key, found
        scene = self.scene(geometry)
        attempt = self.store.begin(key, expected, phase)
        try:
            options = {"noise_rho": settings["noise_rho"]}
            if settings["lam"] > 0:
                support, tv = geometry.tv_support(self.cfg["tv"]), self.cfg["tv"]
                options["tv"] = {"cells": support["cells"], "edges": support["edges"], "sigma": self.scale["sigma"],
                                 "lam": settings["lam"], "solver": tv["solver"], "h0_mm": tv["h0_mm"],
                                 "dz_mm": tv["dz_mm"]}
            if path == "forced_global":
                options["force_global"] = True
            m = self.models
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            began = time.perf_counter()
            result, self.batch = _sample(scene.sampler, MASK_SPECS[mask_arm], seed, unet=m["unet"],
                                         scheduler=m["scheduler"], starts=self.settings["d2"]["starts"],
                                         num_inference_steps=m["num_inference_steps"],
                                         guidance_scale=m["guidance_scale"], batch=self.batch, label=key, **options)
            seconds = time.perf_counter() - began
            meta = self._save(geometry, mask_arm, attempt, result["images"], result["masks"], result["image_latents"])
            if MASK_SPECS[mask_arm].get("mask_stream") == "fixed":
                source = scene.source_labels(mask_arm, self.batch)
                meta["fixed_mask_differing_pixels"] = int((np.asarray(result["masks"]) != source).sum())
            meta.update(phase=phase, seconds=seconds, batch=self.batch, path=result.get("path", "chunked"),
                        slices=len(geometry.slice_indices), k_steps=self.k_steps,
                        peak_gib=torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
                        dtype=str(next(m["unet"].parameters()).dtype), tv=result.get("tv"))
            return key, self.store.finish(key, attempt, expected, meta)
        except Exception as error:  # noqa: BLE001 - recorded, then raised as a unit failure
            self.store.fail(attempt, error)
            raise UnitFailure(f"{key}: {type(error).__name__}: {error}") from error

    def p_unit(self, geometry, mask_arm, arm, seed, *, phase):
        """A P-control unit: the z-TV once on the final image latents of the matching Z0 unit (card section 7),
        decoded and composed; the masks are Z0's."""
        settings = self.arm(arm)
        key = unit_key(geometry.scene, geometry.label, mask_arm, arm, seed)
        expected = self.unit_inputs(geometry, mask_arm, arm, seed)
        found = self.store.completed(key, expected)
        if found is not None:
            return key, found
        source_dir, _ = self.unit(geometry, mask_arm, "Z0", seed)
        attempt = self.store.begin(key, expected, phase)
        try:
            support, tv = geometry.tv_support(self.cfg["tv"]), self.cfg["tv"]
            with np.load(source_dir / "latents.npz") as data:
                latents = torch.from_numpy(data["image"])
            began = time.perf_counter()
            out, record = ZR.final_tv(latents, support["cells"], support["edges"], self.scale["sigma"],
                                      settings["p"]["strength"], solver=tv["p_solver"], h0_mm=tv["h0_mm"],
                                      dz_mm=tv["dz_mm"])
            solver_seconds = time.perf_counter() - began
            if record["status"] == ZR.STATUS_FAILED:
                raise ZR.SolverFailure(f"the P prox reached {tv['p_solver']['max_iterations']} iterations without "
                                       f"the gap (technical nonconvergence, not a safety failure)")
            batch = self.cfg["batch"]["pairs"]
            images = np.concatenate([decode_images(self.models["vae"], out[s : s + batch])
                                     for s in range(0, len(out), batch)])
            if not np.isfinite(images).all():
                raise FloatingPointError("Non-finite decoded P image")
            _, masks = load_stack(source_dir / "raw.npz")
            meta = self._save(geometry, mask_arm, attempt, images, masks, out)
            meta.update(phase=phase, seconds=time.perf_counter() - began, solver_seconds=solver_seconds, prox=record,
                        slices=len(geometry.slice_indices),
                        source=unit_key(geometry.scene, geometry.label, mask_arm, "Z0", seed))
            return key, self.store.finish(key, attempt, expected, meta)
        except Exception as error:  # noqa: BLE001
            self.store.fail(attempt, error)
            raise UnitFailure(f"{key}: {type(error).__name__}: {error}") from error


def plan_units(geometries, mask_arms, arms, seeds):
    """``[(geometry, mask_arm, arm, seed)]`` grouped by patient (one sampler per patient); Z0 first, P arms last."""
    order = sorted(arms, key=lambda a: (a.startswith("P"), a != "Z0"))
    return [(g, mask_arm, arm, seed) for g in geometries for seed in seeds for mask_arm in mask_arms for arm in order]


def run_plan(run, plan, *, phase, path="default", after_patient=None):
    """Run every unit of ``plan`` in order. A failed unit is recorded in its attempt folder and the plan continues
    (the reading shows TECHNICAL_FAIL); R/N units of a patient that cannot carry the share are NA, not sampled.
    ``after_patient(label)`` runs after each patient (the Drive sync). Returns ``{key: status}``."""
    status, last = {}, None
    for geometry, mask_arm, arm, seed in plan:
        if last is not None and geometry.label != last and after_patient is not None:
            after_patient(last)
        last = geometry.label
        key = unit_key(geometry.scene, geometry.label, mask_arm, arm, seed, path)
        if mask_arm in ("R", "N"):
            saved = load_scene_record(run.store, geometry.scene, geometry.label)
            na = saved["na"] if saved is not None else run.scene(geometry).na
            if "residual" in na:
                status[key] = f"NA: {na['residual']}"
                continue
        try:
            run.sample_unit(geometry, mask_arm, arm, seed, phase=phase, path=path)
            status[key] = "COMPLETE"
        except UnitFailure as error:
            status[key] = f"FAILED: {error}"
            run.say(f"FAILED {error}")
    if last is not None and after_patient is not None:
        after_patient(last)
    return status


# ------------------------------------------------------------------------------ pilot, parity and profile ----

def pilot_patients(extents):
    """Card 7, phase 0: from ``{T label: full-extent slice count}`` (T labels in patient order), the patient nearest the
    median (the lower count on a tie, then the earlier label) and the largest (the earlier label on a tie)."""
    labels = sorted(extents)
    median = float(np.median([extents[k] for k in labels]))
    near = min(labels, key=lambda k: (abs(extents[k] - median), extents[k], k))
    large = min(labels, key=lambda k: (-extents[k], k))
    if near == large:
        raise ValueError("The median and the largest patient coincide: the rule does not give two patients")
    return {"median": near, "largest": large, "median_slices": median}


def parity(ctx, geometry, mask_arm, seed):
    """The legacy path against the forced timestep-by-timestep path without TV, from saved units (card 12): raw
    images within 1e-4, labels unchanged (fixed mask) or at most 10 differing pixels (free mask)."""
    a, b = ctx.unit(geometry, mask_arm, "Z0", seed), ctx.unit(geometry, mask_arm, "Z0", seed, path="forced_global")
    if a is None or b is None:
        return {"pass": False, "reason": "a parity unit is missing"}
    ia, ma = load_stack(a[0] / "raw.npz")
    ib, mb = load_stack(b[0] / "raw.npz")
    with np.load(a[0] / "latents.npz") as la, np.load(b[0] / "latents.npz") as lb:
        latent_gap = float(np.abs(la["image"] - lb["image"]).max())
    rp = ctx.cfg["replay"]
    image_gap = float(np.nanmax(np.abs(ia - ib)))
    labels = int((ma != mb).sum())
    fixed = MASK_SPECS[mask_arm].get("mask_stream") == "fixed"
    ok = image_gap <= rp["raw_image"] and (labels == 0 if fixed else labels <= rp["label_voxels"])
    return {"pass": bool(ok), "raw_image_max_abs": image_gap, "label_pixels_differing": labels, "fixed_mask": fixed,
            "latent_max_abs": latent_gap}


def p_check(ctx, geometry, seed, *, vae=None, batch=6):
    """The P prox at both strengths of both lambdas on a saved pilot Z0 unit, nothing saved (card 6.3: verify both P
    strengths on the training patients' longest chains; log iterations, gap and runtime). With ``vae``, the prox
    output is also decoded, for the time only (card 7: the budget includes P's prox and VAE time)."""
    source = ctx.unit(geometry, "A08", "Z0", seed)
    if source is None:
        return {"reason": "the pilot Z0 unit is missing"}
    support, tv = geometry.tv_support(ctx.cfg["tv"]), ctx.cfg["tv"]
    with np.load(source[0] / "latents.npz") as data:
        latents = torch.from_numpy(data["image"])
    out = {"label": geometry.label, "slices": len(geometry.slice_indices), "edges": support["edge_count"],
           "cells": support["cell_count"]}
    for lam in tv["lam_grid"]:
        for arm in p_arms(lam):
            strength = ctx.arm(arm)["p"]["strength"]
            began = time.perf_counter()
            result, record = ZR.final_tv(latents, support["cells"], support["edges"], ctx.scale["sigma"], strength,
                                         solver=tv["p_solver"], h0_mm=tv["h0_mm"], dz_mm=tv["dz_mm"])
            seconds = time.perf_counter() - began
            decode = None
            if vae is not None:
                began = time.perf_counter()
                for start in range(0, len(result), batch):
                    decode_images(vae, result[start : start + batch])
                decode = time.perf_counter() - began
            out[arm] = {"strength": strength, "seconds": seconds, "decode_seconds": decode, "record": record}
    return jsonable(out)


def profile(units):
    """Seconds per (slice x timestep) per arm from pilot units ``{arm: [(folder, manifest), ...]}``, with the solver's
    share, the batch, the peak memory and the bytes per slice of the saved files."""
    out = {}
    for arm, items in units.items():
        rates, solver, peak, batch, size = [], [], [], [], []
        for folder, manifest in items:
            meta = manifest["meta"]
            rates.append(meta["seconds"] / (meta["slices"] * meta["k_steps"]))
            summary = (meta.get("tv") or {}).get("summary") or {}
            solver.append(summary.get("solver_seconds", 0.0) / meta["seconds"])
            peak.append(meta.get("peak_gib") or 0.0)
            batch.append(meta["batch"])
            size.append(sum(p.stat().st_size for p in Path(folder).iterdir() if p.is_file()) / meta["slices"])
        out[arm] = {"seconds_per_slice_step": float(np.median(rates)), "solver_share": float(np.median(solver)),
                    "peak_gib": float(max(peak)), "batch": int(min(batch)), "bytes_per_slice": float(np.median(size))}
    return out


def slice_costs(rates, p_checks, k_steps, cfg):
    """Seconds and bytes per generated slice of every arm the phases may run: UNet arms from the pilot profile (K
    timesteps per slice), P arms from ``p_check`` (prox and decode, the slowest pilot patient), AB as the slower
    of the pilot A and B arms, any finalist as the slowest UNet arm. P files are taken at Z0's size."""
    costs = {arm: {"seconds": r["seconds_per_slice_step"] * k_steps, "bytes": r["bytes_per_slice"]}
             for arm, r in rates.items()}
    unet = [a for a in (*cfg["selection"]["a_order"], *cfg["selection"]["b_order"]) if a in costs]
    costs["AB"] = max((costs[a] for a in unet), key=lambda c: c["seconds"])
    costs["finalist"] = max((costs[a] for a in unet + ["AB"]), key=lambda c: c["seconds"])
    for lam in cfg["tv"]["lam_grid"]:
        for arm in p_arms(lam):
            per = [(c[arm]["seconds"] + (c[arm]["decode_seconds"] or 0.0)) / c["slices"] for c in p_checks
                   if arm in c]
            costs[arm] = {"seconds": max(per), "bytes": costs["Z0"]["bytes"]}
    costs["P"] = max((costs[a] for a in costs if a.startswith("P")), key=lambda c: c["seconds"])
    return costs


def phase_slices(cfg, full_slices, rn_slices, w4_slices):
    """``{phase: [(cost name, generated slices), ...]}`` from the dev slice counts (pre-op and scenario only), by the
    card's phases: 1 Z0 and A, 2 B and the P arms, 3 AB and the safety of two finalists, then W4 (upper bounds for
    scheduling)."""
    seeds = len(cfg["dev"]["seeds"])
    full, rn, w4 = sum(full_slices.values()) * seeds, sum(rn_slices.values()) * seeds, sum(w4_slices.values()) * seeds
    controls = [arm for lam in cfg["tv"]["lam_grid"] for arm in p_arms(lam)]
    a_arms, b_arms = cfg["selection"]["a_order"], cfg["selection"]["b_order"]
    return {"phase1": [("Z0", full)] + [(arm, full) for arm in a_arms],
            "phase2": [(arm, full) for arm in b_arms] + [(arm, full) for arm in controls],
            "phase3": [("AB", full), ("Z0", full + 2 * rn), ("finalist", 2 * (full + 2 * rn)),
                       ("P", 2 * (full + 2 * rn))],
            "w4": [("Z0", w4), ("finalist", w4)]}


def eta(costs, phases):
    """Hours and GiB per phase."""
    return {phase: {"hours": sum(costs[name]["seconds"] * n for name, n in rows) / 3600.0,
                    "gib": sum(costs[name]["bytes"] * n for name, n in rows) / 2**30,
                    "slices": int(sum(n for _, n in rows))} for phase, rows in phases.items()}


# ------------------------------------------------------------------------------------------ reading files ----

def collect(ctx, geometries, mask_arms, arms, seeds):
    """Readouts of every planned unit from saved files: ``{"table": {mask_arm: {arm: {label: {seed: readout}}}},
    "spreads": {mask_arm: {arm: {label: value}}}, "problems": {arm: [...]}, "status": {key: status}}``.

    A planned unit that is missing or failed, a fixed mask that differs from its decoded source, an invalid label ID
    or a non-finite value is a technical problem of the arm (card 8.1), never an NA. R/N units of a patient whose
    scene record says the share cannot be carried are NA."""
    m = ctx.cfg["metrics"]
    table = {ma: {arm: {} for arm in arms} for ma in mask_arms}
    spreads = {ma: {arm: {} for arm in arms} for ma in mask_arms}
    problems, status = {arm: [] for arm in arms}, {}
    for g in geometries:
        record = load_scene_record(ctx.store, g.scene, g.label)
        na = (record or {}).get("na", {})
        for ma in mask_arms:
            if ma in ("R", "N") and "residual" in na:
                for arm in arms:
                    for seed in seeds:
                        status[unit_key(g.scene, g.label, ma, arm, seed)] = f"NA: {na['residual']}"
                continue
            round_trip = None if record is None else record["round_trip_outside_e"].get(MASK_SPECS[ma]["image"])
            for arm in arms:
                rows, volumes = {}, []
                for seed in seeds:
                    key = unit_key(g.scene, g.label, ma, arm, seed)
                    try:
                        found, problem = ctx.unit(g, ma, arm, seed), None
                    except ValueError as error:
                        found, problem = None, str(error)
                    if found is None:
                        failures = ctx.store.failures(key)
                        status[key] = "FAILED" if failures or problem else "MISSING"
                        problems[arm].append(f"{key}: {problem or (failures[-1] if failures else 'missing')}")
                        continue
                    try:
                        readout = g.readout(ma, found[0], found[1], round_trip=round_trip)
                    except (FloatingPointError, ValueError) as error:
                        status[key] = "UNREADABLE"
                        problems[arm].append(f"{key}: {type(error).__name__}: {error}")
                        continue
                    bad_ids = set(readout["label_ids"]) - VALID_IDS
                    if bad_ids:
                        problems[arm].append(f"{key}: label IDs {sorted(bad_ids)} outside the codec")
                    if (readout.get("fixed_mask_differing_pixels") or 0) > 0:
                        problems[arm].append(f"{key}: the fixed mask differs from its decoded source on "
                                             f"{readout['fixed_mask_differing_pixels']} pixels")
                    status[key] = "COMPLETE"
                    rows[str(seed)] = readout
                    if g.scene == "full":
                        volumes.append(g.f_volume(found[0]))
                table[ma][arm][g.label] = rows
                if g.scene == "full" and len(volumes) == len(seeds):
                    spreads[ma][arm][g.label] = ZC.seed_spread(volumes, g.common_core, min_voxels=m["min_voxels"])
    return {"table": table, "spreads": spreads, "problems": problems, "status": status}


# --------------------------------------------------------------------------------------------- statistics ----

def pooled(values, cohort_of, boot, *, min_n, both_cohorts=True):
    """Pooled mean of per-patient values (equal weights), stratified bootstrap by cohort with fixed counts; None below
    the frozen denominator (``min_n`` patients, both cohorts when required): an endpoint without its denominator is
    never read as passing."""
    usable = {label: float(v) for label, v in values.items() if v is not None and math.isfinite(v)}
    cohorts = sorted({cohort_of[label] for label in usable})
    if len(usable) < max(int(min_n), 2) or (both_cohorts and len(cohorts) < 2):
        return None
    by = lambda vals, cohort: [vals[label] for label in sorted(vals) if cohort_of[label] == cohort]
    draws = _stratified(cohorts, by, usable, boot)
    mean, low, high = _bootstrap_mean({c: by(usable, c) for c in cohorts}, draws)
    return {"n": len(usable), "na": sorted(set(values) - set(usable)), "mean": mean, "ci95": [low, high],
            "per_patient": usable}


def judge(pool, *, at_least=None, at_most=None, strict=False):
    """PASS when the CI lies on the safe side of the margin, HARM when it lies wholly on the harmful side, else
    UNDETERMINED; NA without a pool."""
    if pool is None:
        return NA
    low, high = pool["ci95"]
    if at_least is not None:
        safe = low > at_least if strict else low >= at_least
        return PASS if safe else HARM if high < at_least else OPEN
    safe = high < at_most if strict else high <= at_most
    return PASS if safe else HARM if low > at_most else OPEN


def _value(rows, seed, *path):
    value = rows.get(str(seed))
    for part in path:
        if value is None:
            return None
        value = value.get(part)
    return value


def _seed_mean(fn, seeds):
    values = [fn(s) for s in seeds]
    return None if any(v is None for v in values) else float(np.mean(values))


def _log(value):
    return None if value is None or not value > 0 else math.log(value)


def log_ratio(a_rows, b_rows, seeds, *path):
    """Seed mean of log x(a) - log x(b); None if a seed or a value is missing or not positive."""
    def one(seed):
        x, y = _log(_value(a_rows, seed, *path)), _log(_value(b_rows, seed, *path))
        return None if x is None or y is None else x - y
    return _seed_mean(one, seeds)


def denominators(cfg):
    dev = cfg["dev"]
    return {"min_n": dev["min_eligible"], "both_cohorts": dev["both_cohorts"]}


# ------------------------------------------------------------------------------------------- the readings ----

def eligibility(geometries, cfg):
    """Continuity denominator, fixed from pre-op inputs, the scenario and the coverage before generation (card 8.1):
    ``{label: None or the reason it is not eligible}``."""
    m = cfg["metrics"]
    out = {}
    for g in geometries:
        roi = int(g.voxels.sum())
        if roi < m["min_voxels"]:
            out[g.label] = f"{roi} ROI voxels (< {m['min_voxels']})"
        elif g.missing_coverage > m["max_missing_coverage"]:
            out[g.label] = f"NA-coverage: {g.missing_coverage:.3f} of the intended ROI lacks coverage"
        else:
            out[g.label] = None
    return out


def eligible_ok(eligible, cohort_of, cfg):
    d = denominators(cfg)
    return len(eligible) >= d["min_n"] and (not d["both_cohorts"] or len({cohort_of[k] for k in eligible}) >= 2)


def phase1_gate(rows_z0, bands, eligible, cohort_of, cfg):
    """Section 7's gate on Z0 before any A or B sampling: Z0's median z and p95 z over the largest real ones."""
    seeds, t, d = cfg["dev"]["seeds"], math.log(cfg["phase1_gate"]["threshold"]), denominators(cfg)

    def excess(label, key, ref):
        band, rows = bands[label], rows_z0.get(label, {})
        if not band["usable"]:
            return None
        return _seed_mean(lambda s: _log(None if _value(rows, s, "continuity", key) is None
                                         else _value(rows, s, "continuity", key) / band[ref]), seeds)

    pm = pooled({k: excess(k, "z", "max") for k in eligible}, cohort_of, cfg["bootstrap"], **d)
    pt = pooled({k: excess(k, "z_p95", "max_p95") for k in eligible}, cohort_of, cfg["bootstrap"], **d)
    out = {"median": pm, "p95": pt, "threshold": cfg["phase1_gate"]["threshold"]}
    if pm is None or pt is None:
        return dict(out, gate="STOP_REVIEW", run_sweep=False, reason="a pool lacks its frozen denominator")
    if pm["ci95"][1] <= t and pt["ci95"][1] <= t:
        return dict(out, gate="Z_SMOOTHING_NOT_INDICATED", run_sweep=False)
    if pm["ci95"][0] > t:
        return dict(out, gate="EXCESS", run_sweep=True)
    if pm["mean"] > t:
        return dict(out, gate="INCONCLUSIVE_BASELINE", run_sweep=True)
    if pm["ci95"][1] <= t:
        return dict(out, gate="TAIL_ONLY", run_sweep=False, reason="fix and freeze a tail endpoint first")
    return dict(out, gate="STOP_REVIEW", run_sweep=False)


def continuity_endpoints(rows, arm, eligible, bands, spreads, cohort_of, cfg):
    """The A08 endpoints of one arm against Z0 (card 8.2-8.3). ``rows[arm][label]`` are the full A08 readouts and
    ``spreads[arm][label]`` the seed spreads."""
    m, seeds, boot, d = cfg["metrics"], cfg["dev"]["seeds"], cfg["bootstrap"], denominators(cfg)
    a_rows, z_rows = rows.get(arm, {}), rows.get("Z0", {})
    per = {name: {} for name in ("g", "u", "l", "ryx", "iqr", "boundary", "target", "diversity")}
    flags, decreases = {}, {}

    def rz(r, s):
        return _value(r, s, "continuity", "z")

    for label in eligible:
        a, z, band = a_rows.get(label, {}), z_rows.get(label, {}), bands[label]
        per["g"][label] = log_ratio(a, z, seeds, "continuity", "z")
        per["ryx"][label] = log_ratio(a, z, seeds, "continuity", "yx")
        per["iqr"][label] = log_ratio(a, z, seeds, "cavity_iqr")
        per["boundary"][label] = log_ratio(a, z, seeds, "boundary", "median")
        per["target"][label] = _seed_mean(lambda s: (None if _value(a, s, "target_mae") is None
                                                     or _value(z, s, "target_mae") is None
                                                     else _value(a, s, "target_mae") - _value(z, s, "target_mae")),
                                          seeds)

        def flagged(r):  # flat (r_z = 0) or below half the smallest real r_z (card 8.2-8.3)
            values = [rz(r, s) for s in seeds]
            flat = any(v is not None and v <= 0 for v in values)
            low = band["usable"] and any(v is not None and v < m["oversmooth_factor"] * band["min"] for v in values)
            return flat or low

        flags[label] = bool(flagged(a) and not flagged(z))
        if band["usable"]:
            per["u"][label] = _seed_mean(lambda s: _log(None if rz(a, s) is None else rz(a, s) / band["max"]), seeds)
            per["l"][label] = _seed_mean(lambda s: _log(None if rz(a, s) is None else rz(a, s) / band["min"]), seeds)
        else:
            per["u"][label] = per["l"][label] = None
        decreases[label] = per["g"][label] is not None and per["g"][label] < 0 and not flags[label]
        sa, sz = spreads.get(arm, {}).get(label), spreads.get("Z0", {}).get(label)
        per["diversity"][label] = None if not (sa and sz and sa > 0 and sz > 0) else math.log(sa / sz)
    pools = {name: pooled(values, cohort_of, boot, **d) for name, values in per.items()}
    identity = [_value(a_rows.get(label, {}), s, "identity_outside_e_max") for label in eligible for s in seeds]
    ln = math.log
    status = {
        "ryx": judge(pools["ryx"], at_least=ln(m["texture_ratio_lower"])),
        "cavity_iqr": judge(pools["iqr"], at_least=ln(m["texture_ratio_lower"])),
        "boundary": judge(pools["boundary"], at_least=ln(m["boundary"]["ratio_lower"])),
        "target_mae": judge(pools["target"], at_most=m["target_mae_increase_upper"]),
        "diversity": judge(pools["diversity"], at_least=ln(m["diversity_ratio_lower"])),
        "oversmooth": HARM if any(flags.values()) else PASS,
        "identity": (NA if any(v is None for v in identity)
                     else PASS if max(identity, default=0.0) <= m["identity_max"] else HARM),
        "lower_band": judge(pools["l"], at_least=ln(m["band"]["lower"])),
    }
    g = pools["g"]
    expo = lambda p: None if p is None else [math.exp(v) for v in p["ci95"]]
    return {"per_patient": per, "pools": pools, "status": status, "oversmooth_new": flags,
            "identity_max": max((v for v in identity if v is not None), default=None),
            "decreases": int(sum(decreases.values())), "n": len(eligible),
            "G": None if g is None else {"point": math.exp(g["mean"]), "ci95": expo(g), "n": g["n"]},
            "U": expo(pools["u"]), "L": expo(pools["l"]), "band_n": None if pools["u"] is None else pools["u"]["n"]}


def safety_endpoints(full, rn, arm, cavity_labels, rn_labels, levels, cohort_of, cfg):
    """Cavity and rET retention, absolute contrast and far control of one arm against Z0 (card 8.3).
    ``full[mask_arm][arm][label]`` and ``rn[mask_arm][arm][label]`` are readout rows (``collect``'s table)."""
    m, seeds, boot, d = cfg["metrics"], cfg["dev"]["seeds"], cfg["bootstrap"], denominators(cfg)
    rn_d = {"min_n": len(cfg["recipes"]["rn"]["expected_labels"]), "both_cohorts": d["both_cohorts"]}

    def f(label, value):
        mu, brain = levels[label]
        return None if value is None else float((value - mu) / (brain - mu))

    def cavity(a, label):
        b, a08 = full.get("B", {}).get(a, {}).get(label, {}), full.get("A08", {}).get(a, {}).get(label, {})
        return _seed_mean(lambda s: (None if _value(b, s, "core_median") is None or _value(a08, s, "core_median") is None
                                     else f(label, _value(b, s, "core_median")) - f(label, _value(a08, s, "core_median"))),
                          seeds)

    c_values = {}
    for label in cavity_labels:
        cm, cz = cavity(arm, label), cavity("Z0", label)
        c_values[label] = None if cm is None or cz is None else cm - m["cavity_retention"] * cz

    def rn_row(a, label):
        r, n = rn.get("R", {}).get(a, {}).get(label, {}), rn.get("N", {}).get(a, {}).get(label, {})
        entry = {"seeds": {}}
        for s in seeds:
            if _value(r, s, "rn") is None or _value(n, s, "rn") is None:
                return None
            entry["seeds"][str(s)] = {"R": _value(r, s, "rn"), "N": _value(n, s, "rn")}
        mu, brain = levels[label]
        return patient_values(entry, {"mu": mu, "brain": brain}, seeds)

    ret, contrast, control = {}, {}, {}
    for label in rn_labels:
        rm, rz = rn_row(arm, label), rn_row("Z0", label)
        if rm is None or rz is None or rm["rn"] is None or rz["rn"] is None:
            ret[label] = contrast[label] = control[label] = None
            continue
        ret[label] = rm["rn"] - m["ret_retention"] * rz["rn"]
        contrast[label] = (None if rm["abs_contrast"] is None or rz["abs_contrast"] is None
                           else rm["abs_contrast"] - rz["abs_contrast"])
        control[label] = (None if rm["control"] is None or rz["control"] is None
                          else abs(rm["control"]) - abs(rz["control"]))
    pools = {"cavity": pooled(c_values, cohort_of, boot, **d), "ret": pooled(ret, cohort_of, boot, **rn_d),
             "contrast": pooled(contrast, cohort_of, boot, **rn_d), "control": pooled(control, cohort_of, boot, **rn_d)}
    status = {"cavity_retention": judge(pools["cavity"], at_least=0.0, strict=True),
              "ret_retention": judge(pools["ret"], at_least=0.0, strict=True),
              "abs_contrast": judge(pools["contrast"], at_least=m["abs_contrast_change_lower"]),
              "far_control": judge(pools["control"], at_most=m["far_control_increase_upper"])}
    return {"pools": pools, "status": status,
            "per_patient": {"cavity": c_values, "ret": ret, "contrast": contrast, "control": control}}


def reading(endpoints, *, technical, eligible_ok, cfg, safety=None):
    """Section 9's reading of one arm. Without ``safety`` (provisional) cavity retention, R/N and W4 are PENDING.
    W4 compatibility is reported, never a gate (card 7)."""
    m = cfg["metrics"]
    status = dict(endpoints["status"])
    status.update({k: PENDING for k in SAFETY} if safety is None else safety["status"])
    status["w4"] = PENDING if safety is None else "REPORTED"
    out = {"status": status, "G": endpoints["G"], "U": endpoints["U"], "L": endpoints["L"],
           "decreases": endpoints["decreases"], "n": endpoints["n"], "technical": list(technical)}
    if technical:
        return dict(out, reading="TECHNICAL_FAIL", reason="; ".join(technical[:5]))
    harmed = [k for k, v in status.items() if v == HARM]
    if harmed:
        return dict(out, reading="HARM", reason=", ".join(harmed))
    if not eligible_ok:
        return dict(out, reading="INCONCLUSIVE", reason="fewer eligible patients than the frozen denominator")
    open_ = [k for k, v in status.items() if v in (OPEN, NA) and k != "lower_band"]
    if open_:
        return dict(out, reading="INCONCLUSIVE", reason="guardrail not established: " + ", ".join(open_))
    g = endpoints["G"]
    if g is None or not g["ci95"][1] < m["g_reduced_upper"]:
        return dict(out, reading="INCONCLUSIVE", reason="no decrease shown (upper CI95 of G >= 1)")
    if endpoints["U"] is None:
        return dict(out, reading="INCONCLUSIVE", reason="NA-band: the absolute-z band lacks its frozen denominator")
    majority = endpoints["decreases"] >= math.ceil(2 * endpoints["n"] / 3)
    band = endpoints["U"][1] <= m["band"]["upper"] and endpoints["L"][0] >= m["band"]["lower"]
    if g["ci95"][1] <= m["g_target_upper"] and band and majority:
        return dict(out, reading="Z_ACCEPTABLE_DEV", reason="")
    reasons = [r for r, bad in (("G above the 20% target", g["ci95"][1] > m["g_target_upper"]),
                                ("absolute-z band not reached", not band), ("too few patients decrease", not majority))
               if bad]
    return dict(out, reading="REDUCED", reason="; ".join(reasons))


def guards_pass(result, *, full=False):
    """The common A08 guards PASS and the lower band not harmful; with ``full``, also the four safety endpoints."""
    keys = A08_GUARDS + (SAFETY if full else ())
    return (result["reading"] not in ("HARM", "TECHNICAL_FAIL") and all(result["status"].get(k) == PASS for k in keys)
            and result["status"].get("lower_band") != HARM)


def safety_failed(result):
    """A determined safety failure (HARM on some endpoint); a technical failure (P nonconvergence) is not one."""
    return result["reading"] != "TECHNICAL_FAIL" and any(v == HARM for v in result["status"].values())


def select_mechanism(readings, order):
    """Section 9 within A (or B): the first arm in order reading Z_ACCEPTABLE_DEV; else the first REDUCED arm whose
    point G shows a decrease of at least 20%; else None."""
    for arm in order:
        if readings.get(arm, {}).get("reading") == "Z_ACCEPTABLE_DEV":
            return arm
    for arm in order:
        r = readings.get(arm, {})
        if r.get("reading") == "REDUCED" and r["G"] is not None and r["G"]["point"] <= 0.80:
            return arm
    return None


def ratio_pool(rows, a, b, labels, cohort_of, cfg):
    """Paired r_z(a) / r_z(b): the pooled seed-mean log ratio, with its geometric form."""
    seeds = cfg["dev"]["seeds"]
    values = {label: log_ratio(rows.get(a, {}).get(label, {}), rows.get(b, {}).get(label, {}), seeds,
                               "continuity", "z") for label in labels}
    pool = pooled(values, cohort_of, cfg["bootstrap"], **denominators(cfg))
    if pool is None:
        return None
    return dict(pool, point=math.exp(pool["mean"]), ratio_ci95=[math.exp(v) for v in pool["ci95"]])


def b_against_p(b_arm, lam, readings, rows, labels, cohort_of, cfg, *, full=False):
    """Section 9 with decision 6: ``JUSTIFIED``, ``IN_LOOP_NOT_JUSTIFIED``, ``INCONCLUSIVE_P_SAFETY`` (P's safety not
    established, technical nonconvergence included) or ``P_FAILED_B_VS_Z0`` (both P with a determined safety failure).
    The best P is the safe one with the smaller point G, the lower strength on a tie."""
    arms = p_arms(lam)
    safe = [p for p in arms if p in readings and guards_pass(readings[p], full=full)]
    if not safe:
        if all(p in readings and safety_failed(readings[p]) for p in arms):
            return {"result": "P_FAILED_B_VS_Z0", "p_arm": None, "ratio": None}
        return {"result": "INCONCLUSIVE_P_SAFETY", "p_arm": None, "ratio": None}
    best = min(safe, key=lambda p: (readings[p]["G"]["point"] if readings[p]["G"] else math.inf, arms.index(p)))
    ratio = ratio_pool(rows, b_arm, best, labels, cohort_of, cfg)
    ok = ratio is not None and ratio["ratio_ci95"][1] <= cfg["selection"]["b_against_p_upper"]
    return {"result": "JUSTIFIED" if ok else "IN_LOOP_NOT_JUSTIFIED", "p_arm": best, "ratio": ratio}


def _mechanism(cfg, arm):
    return "AB" if arm == "AB" else cfg["arms"][arm]["mechanism"]


def tie_key(arm, candidates, runtime, cfg):
    """Decision 3: the weaker intervention only within one mechanism; then the lower profiled runtime, then the ID."""
    same = len({_mechanism(cfg, a) for a in candidates}) == 1
    entry = cfg["arms"].get(arm, {})
    strength = entry.get("noise_rho", 0.0) + entry.get("lam", 0.0) if same else 0.0
    return (strength, runtime.get(arm, math.inf), arm)


def winner(candidates, readings, runtime, cfg):
    """Decision 7: the higher reading, then the smaller point G, then the tie rule."""
    usable = [a for a in candidates if a is not None]
    if not usable:
        return None
    return min(usable, key=lambda a: (-LEVEL[readings[a]["reading"]], readings[a]["G"]["point"],
                                      *tie_key(a, usable, runtime, cfg)))


def finalists(selected_a, selected_b, ab_kept, readings, runtime, cfg):
    """Decision 3: up to two UNet finalists, frozen before the safety sessions. ``selected_b`` is None when B is
    IN_LOOP_NOT_JUSTIFIED (decision 6)."""
    singles = [a for a in (selected_a, selected_b) if a is not None]
    first = "AB" if ab_kept else winner(singles, readings, runtime, cfg)
    if first is None:
        return []
    if first == "AB":
        second = (min(singles, key=lambda a: (readings[a]["G"]["point"], *tie_key(a, singles, runtime, cfg)))
                  if singles else None)
    else:
        second = selected_b if first == selected_a else selected_a
    eligible = (second is not None and LEVEL[readings[second]["reading"]] >= LEVEL["REDUCED"]
                and guards_pass(readings[second]))
    return [first, second] if eligible else [first]


def provisional_selection(readings, b_vs_p, rows, eligible, cohort_of, runtime, cfg, *, ab_reading=None):
    """Card 7 and 9 before the safety sessions: the A choice, the B choice (and its P comparison), whether AB runs,
    whether it is kept, the winner and the frozen finalists. ``b_vs_p`` maps each B arm to its ``b_against_p``."""
    sel = cfg["selection"]
    a = select_mechanism(readings, sel["a_order"])
    b_rule = select_mechanism(readings, sel["b_order"])
    b_status = None if b_rule is None else b_vs_p[b_rule]["result"]
    b = None if b_status == "IN_LOOP_NOT_JUSTIFIED" else b_rule
    out = {"a": a, "b_rule": b_rule, "b": b, "b_vs_p": b_status,
           "lam_b": None if b_rule is None else cfg["arms"][b_rule]["lam"], "run_ab": a is not None and b is not None,
           "ab_settings": None if a is None or b is None else {"noise_rho": cfg["arms"][a]["noise_rho"],
                                                               "lam": cfg["arms"][b]["lam"], "a": a, "b": b}}
    if not out["run_ab"] or ab_reading is None:
        out.update(ab_kept=False, ab_ratio=None)
    else:
        best_single = winner([a, b], readings, runtime, cfg)
        ratio = ratio_pool(rows, "AB", best_single, eligible, cohort_of, cfg)
        kept = (ab_reading["reading"] == "Z_ACCEPTABLE_DEV" and ratio is not None
                and ratio["ratio_ci95"][1] <= sel["ab_against_single_upper"])
        out.update(ab_kept=bool(kept), ab_ratio=ratio, ab_best_single=best_single)
    all_readings = dict(readings, **({"AB": ab_reading} if ab_reading is not None else {}))
    out["winner"] = "AB" if out["ab_kept"] else winner([a, b], readings, runtime, cfg)
    out["finalists"] = finalists(a, b, out["ab_kept"], all_readings, runtime, cfg) if out["winner"] else []
    return out


def final_decision(finalists_frozen, full_readings, b_full, cfg):
    """Card 7 and 9 after the safety sessions: the first frozen finalist without a determined safety failure or a
    technical failure, skipping a B-containing finalist whose full B-vs-P comparison is IN_LOOP_NOT_JUSTIFIED
    (decision 6). PROMOTE_RESEARCH_SAMPLER only for a final reading Z_ACCEPTABLE_DEV whose B part, if any, has a
    settled comparison with P (JUSTIFIED, or both P failed and B was judged against Z0)."""
    skipped = {}
    for arm in finalists_frozen:
        r = full_readings[arm]
        has_b = arm == "AB" or cfg["arms"].get(arm, {}).get("mechanism") == "B"
        if r["reading"] in ("HARM", "TECHNICAL_FAIL"):
            skipped[arm] = f"{r['reading']}: {r['reason']}"
            continue
        if has_b and b_full and b_full["result"] == "IN_LOOP_NOT_JUSTIFIED":
            skipped[arm] = "IN_LOOP_NOT_JUSTIFIED after full safety"
            continue
        settled = not has_b or (b_full is not None and b_full["result"] in ("JUSTIFIED", "P_FAILED_B_VS_Z0"))
        promote = r["reading"] == "Z_ACCEPTABLE_DEV" and settled
        reason = ("" if promote else f"reading {r['reading']}" if r["reading"] != "Z_ACCEPTABLE_DEV"
                  else f"B against P: {b_full['result'] if b_full else 'not compared'}")
        return {"final": arm, "decision": "PROMOTE_RESEARCH_SAMPLER" if promote else "NOT_PROMOTED",
                "reason": reason, "skipped": skipped}
    return {"final": None, "decision": "NO_FINAL", "reason": "every finalist failed", "skipped": skipped}


# ---------------------------------------------------------------------------------------------- phases ----
# Each phase record holds only what the saved files determine, so a resumed phase rewrites the same record (write
# once); times of the session itself go to ``write_session``.

def preflight_record(geometries, cfg, *, training_extents=None, pilot=None):
    """Phase 0's locked readout manifest, before any dev generation (card 7): every scene's record (ROI, coverage,
    band, zones, scenario, slices), the continuity eligibility, and the pilot choice on the training extents."""
    scenes = {}
    for g in geometries:
        scenes.setdefault(g.scene, {})[g.label] = g.record
    eligible_map = eligibility([g for g in geometries if g.scene == "full"], cfg)
    return jsonable({"metric_version": ZC.METRIC_VERSION, "scenes": scenes, "eligibility": eligible_map,
                     "eligible": sorted(k for k, v in eligible_map.items() if v is None),
                     "training_extents": training_extents, "pilot": pilot})


def check_preflight(saved, geometries):
    """A later session's geometries must equal the locked manifest's (scene hash per scene and label)."""
    for g in geometries:
        entry = saved["scenes"].get(g.scene, {}).get(g.label)
        if entry is None or entry["scene_sha256"] != g.sha256:
            raise ValueError(f"{g.scene}/{g.label}: the geometry differs from the locked preflight manifest")
    return saved["eligible"]


def pilot_plan(cfg, full, w4):
    """Phase 0's units: the pilot arms on A08 at seed 11, then the parity pairs (A08 fixed, W4 free) on the
    timestep-by-timestep path without TV. ``[(plan, path)]``."""
    seed = cfg["pilot"]["seed"]
    return [(plan_units(full, ["A08"], cfg["pilot"]["arms"], [seed]), "default"),
            (plan_units(full, ["A08"], ["Z0"], [seed]), "forced_global"),
            (plan_units(w4, ["W4"], ["Z0"], [seed]), "default"),
            (plan_units(w4, ["W4"], ["Z0"], [seed]), "forced_global")]


def split_timing(value):
    """``(value without the time keys, the time keys)`` of a ``p_check`` row: times differ between sessions."""
    if isinstance(value, dict):
        kept, times = {}, {}
        for k, v in value.items():
            if k in ("seconds", "decode_seconds", "solver_seconds"):
                times[k] = v
                continue
            kept[k], inner = split_timing(v)
            if inner:
                times[k] = inner
        return kept, times
    return value, {}


def pilot_record(ctx, full, w4, p_checks):
    """Phase 0's technical reading from saved units: complete and finite units, identity outside E, label IDs, the
    solver, the parity pairs and P's convergence; the profile. ``pass`` is False on any problem (card 7: fix the
    plan and the config, with a version, before phase 1)."""
    cfg, seed = ctx.cfg, ctx.cfg["pilot"]["seed"]
    arms = cfg["pilot"]["arms"]
    col = collect(ctx, full, ["A08"], arms, [seed])
    problems = [p for arm in arms for p in col["problems"][arm]]
    for arm in arms:
        for label, rows in col["table"]["A08"][arm].items():
            r = rows.get(str(seed))
            if r is not None and r["identity_outside_e_max"] > cfg["metrics"]["identity_max"]:
                problems.append(f"{label} {arm}: composed differs from the start outside E")
    parity_rows = {}
    for g in full:
        parity_rows[f"{g.label}/A08"] = parity(ctx, g, "A08", seed)
    for g in w4:
        parity_rows[f"{g.label}/W4"] = parity(ctx, g, "W4", seed)
    problems += [f"parity {k}: {v}" for k, v in parity_rows.items() if not v["pass"]]
    checks = []
    for row in p_checks:
        kept, _ = split_timing(row)
        checks.append(kept)
        problems += [f"{row['label']} {arm}: P prox did not converge (technical)" for arm in row
                     if isinstance(row[arm], dict) and row[arm].get("record", {}).get("status") == ZR.STATUS_FAILED]
    units = {arm: [u for u in (ctx.unit(g, "A08", arm, seed) for g in full) if u is not None] for arm in arms}
    return {"arms": arms, "seed": seed, "table": col["table"]["A08"], "status": col["status"],
            "counts": counts(col["status"], arms), "parity": parity_rows, "p_check": checks,
            "profile": profile({arm: u for arm, u in units.items() if u}), "problems": problems,
            "pass": not problems}


def _bands(full):
    return {g.label: g.band for g in full}


def _z0_values(table, seeds):
    return {label: {str(s): {k: (rows.get(str(s)) or {}).get("continuity", {}).get(k) if rows.get(str(s)) else None
                              for k in ("z", "yx", "ratio", "z_p95", "z_max")} for s in seeds}
            for label, rows in table.items()}


def gate_record(ctx, full, cohort_of, eligible):
    """Phase 1's gate: Z0 on the 7 dev patients, before any A or B unit (card 7). A technical problem in Z0 stops
    at review."""
    cfg, seeds = ctx.cfg, ctx.cfg["dev"]["seeds"]
    col = collect(ctx, full, ["A08"], ["Z0"], seeds)
    table = col["table"]["A08"]["Z0"]
    gate = phase1_gate(table, _bands(full), eligible, cohort_of, cfg)
    if col["problems"]["Z0"]:
        gate = dict(gate, gate="STOP_REVIEW", run_sweep=False, reason="technical problems in Z0")
    return {"eligible": eligible, "gate": gate, "counts": counts(col["status"], ["Z0"]),
            "problems": col["problems"]["Z0"], "z0": _z0_values(table, seeds),
            "zones": {k: {s: (r or {}).get("zones") for s, r in rows.items()} for k, rows in table.items()}}


def a_record(ctx, full, cohort_of, eligible):
    """Phase 1 after the gate: the provisional readings of A05 and A09 and the A choice (card 7 and 9)."""
    cfg, seeds = ctx.cfg, ctx.cfg["dev"]["seeds"]
    arms = ["Z0", *cfg["selection"]["a_order"]]
    col = collect(ctx, full, ["A08"], arms, seeds)
    endpoints_, readings = arm_readings(ctx, col, arms, eligible, _bands(full), cohort_of)
    return {"eligible": eligible, "arms": arms, "readings": readings, "endpoints": endpoints_,
            "a": select_mechanism(readings, cfg["selection"]["a_order"]), "counts": counts(col["status"], arms),
            "problems": {a: v for a, v in col["problems"].items() if v}}


def read_report(store, name):
    """A phase record written earlier (fetched from Drive when missing here), or None."""
    path = store.local(Path("reports", f"{name}.json"))
    return None if path is None else json.loads(path.read_text(encoding="utf-8"))


def phase2_arms(cfg, *, ab=False):
    arms = ["Z0", *cfg["selection"]["a_order"], *cfg["selection"]["b_order"]]
    arms += [arm for lam in cfg["tv"]["lam_grid"] for arm in p_arms(lam)]
    return arms + (["AB"] if ab else [])


def arm_readings(ctx, col, arms, eligible, bands, cohort_of, *, safety=None, extra_problems=None):
    """Endpoints and readings of ``arms`` against Z0 from one ``collect`` (A08 table); a problem of Z0 is a problem
    of every paired comparison."""
    cfg = ctx.cfg
    ok = eligible_ok(eligible, cohort_of, cfg)
    base = [f"Z0: {p}" for p in col["problems"].get("Z0", [])]
    endpoints_, readings = {}, {}
    for arm in arms:
        if arm == "Z0":
            continue
        ep = continuity_endpoints(col["table"]["A08"], arm, eligible, bands, col["spreads"]["A08"], cohort_of, cfg)
        technical = col["problems"][arm] + base + list((extra_problems or {}).get(arm, []))
        endpoints_[arm] = ep
        readings[arm] = reading(ep, technical=technical, eligible_ok=ok, cfg=cfg,
                                safety=None if safety is None else safety[arm])
    return endpoints_, readings


def phase2_record(ctx, full, cohort_of, eligible, pilot_profile):
    """Phase 2 (card 7 and 9): provisional readings of A05, A09, B025, B075 and the four P arms on A08; each B
    against its own lambda's P arms; the A and B choice; whether AB runs; with AB saved (``ctx.ab`` set), AB's
    reading, whether it is kept, and the finalists to freeze. Ties use the pilot's profiled seconds per slice-step."""
    cfg, seeds = ctx.cfg, ctx.cfg["dev"]["seeds"]
    runtime = {arm: r["seconds_per_slice_step"] for arm, r in pilot_profile.items()}
    arms = phase2_arms(cfg, ab=ctx.ab is not None)
    col = collect(ctx, full, ["A08"], arms, seeds)
    endpoints_, readings = arm_readings(ctx, col, arms, eligible, _bands(full), cohort_of)
    table = col["table"]["A08"]
    b_vs_p = {b: b_against_p(b, cfg["arms"][b]["lam"], readings, table, eligible, cohort_of, cfg)
              for b in cfg["selection"]["b_order"]}
    singles = {k: v for k, v in readings.items() if k != "AB"}
    selection = provisional_selection(singles, b_vs_p, table, eligible, cohort_of, runtime, cfg,
                                      ab_reading=readings.get("AB"))
    if ctx.ab is not None and selection["ab_settings"] != ctx.ab:
        raise ValueError("The AB units were sampled with other settings than the selection gives")
    return {"eligible": eligible, "arms": arms, "readings": readings, "endpoints": endpoints_, "b_vs_p": b_vs_p,
            "selection": selection, "runtime": runtime, "counts": counts(col["status"], arms),
            "problems": {a: v for a, v in col["problems"].items() if v}}


def selection_record(phase2):
    """The frozen finalists (decision 3), written once before any safety unit."""
    sel = phase2["selection"]
    return {"finalists": sel["finalists"], "winner": sel["winner"], "a": sel["a"], "b": sel["b"],
            "b_rule": sel["b_rule"], "b_vs_p": sel["b_vs_p"], "lam_b": sel["lam_b"], "ab_settings": sel["ab_settings"],
            "ab_ran": "AB" in phase2["arms"], "ab_kept": sel["ab_kept"], "readings": {
                arm: {"reading": r["reading"], "reason": r["reason"], "G": r["G"]}
                for arm, r in phase2["readings"].items()}}


def phase3_arms(selection):
    lam = selection["lam_b"]
    return ["Z0", *selection["finalists"], *(p_arms(lam) if lam is not None else [])]


def phase3_record(ctx, full, rn, cohort_of, eligible, selection):
    """Phase 3 (card 7 and 9): full readings of the frozen finalists and the selected lambda's P arms with cavity
    retention (B-background against A08 on the full extent) and R/N on V2-V7 (12-slice slab, k = 3%); B against P
    with full safety; the final decision."""
    cfg, seeds = ctx.cfg, ctx.cfg["dev"]["seeds"]
    arms, b_arm, lam = phase3_arms(selection), selection["b"], selection["lam_b"]
    a08_arms = arms + ([b_arm] if b_arm is not None and b_arm not in arms else [])
    col_a = collect(ctx, full, ["A08"], a08_arms, seeds)
    col_b = collect(ctx, full, ["B"], arms, seeds)
    col_rn = collect(ctx, rn, ["R", "N"], arms, seeds)
    levels = {g.label: g.levels for g in full}
    tables = {"A08": col_a["table"]["A08"], "B": col_b["table"]["B"]}
    labels = [g.label for g in full]
    rn_labels = cfg["recipes"]["rn"]["expected_labels"]
    safety = {arm: safety_endpoints(tables, col_rn["table"], arm, labels, rn_labels, levels, cohort_of, cfg)
              for arm in arms if arm != "Z0"}
    extra = {arm: col_b["problems"][arm] + col_rn["problems"][arm] + [f"Z0: {p}" for p in col_b["problems"]["Z0"]
                                                                      + col_rn["problems"]["Z0"]] for arm in arms}
    endpoints_, readings = arm_readings(ctx, col_a, arms, eligible, _bands(full), cohort_of, safety=safety,
                                        extra_problems=extra)
    b_full = (None if b_arm is None or lam is None else
              b_against_p(b_arm, lam, readings, col_a["table"]["A08"], eligible, cohort_of, cfg, full=True))
    decision = final_decision(selection["finalists"], readings, b_full, cfg)
    rn_na = {g.label: (load_scene_record(ctx.store, "rn", g.label) or {}).get("na") for g in rn}
    status = dict(col_a["status"], **col_b["status"], **col_rn["status"])
    return {"arms": arms, "readings": readings, "safety": safety, "endpoints": endpoints_, "b_full": b_full,
            "decision": decision, "rn_labels": rn_labels, "rn_na": rn_na, "counts": counts(status, arms),
            "problems": {a: extra[a] + col_a["problems"].get(a, []) for a in arms if extra[a] or col_a["problems"][a]}}


def safety_plan(selection, full, rn, seeds):
    """Phase 3's units: B-background on the full extent and R/N on the slab for Z0, the finalists and the P arms."""
    arms = phase3_arms(selection)
    return plan_units(full, ["B"], arms, seeds) + plan_units(rn, ["R", "N"], arms, seeds)


def w4_record(ctx, w4, final):
    """W4 compatibility (card 7): Z0 and the final sampler on E-eval's slices; reported, never a gate."""
    seeds = ctx.cfg["dev"]["seeds"]
    arms = ["Z0", final]
    col = collect(ctx, w4, ["W4"], arms, seeds)
    return {"final": final, "per_patient": {g.label: {arm: w4_readout(ctx, g, arm, seeds) for arm in arms}
                                            for g in w4},
            "continuity": col["table"]["W4"], "counts": counts(col["status"], arms),
            "problems": {a: v for a, v in col["problems"].items() if v}}


def write_session(store, phase, record):
    """A session's own record (GPU, commit, times, P-check times): one write-once file per session."""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_{uuid.uuid4().hex[:6]}"
    return write_once_json(store.root / "sessions" / f"{phase}_{stamp}.json", jsonable(record))


def brief(readings):
    """The readings in short, for the printed summary: reading, reason, G, U, L, decreases and every status."""
    return rounded({arm: {"reading": r["reading"], "reason": r["reason"], "G": r["G"], "U": r["U"], "L": r["L"],
                          "decreases": f"{r['decreases']}/{r['n']}", "status": r["status"]}
                    for arm, r in readings.items()})


REPORT_NAMES = ("preflight", "pilot", "gate", "phase1", "phase2", "phase3_ab", "selection", "phase3", "w4")


def final_report(reports, *, review):
    """The closing record (card 14) from the phase records ``{name: record or None}``: the decision, the selection,
    every arm's provisional and full reading, per-patient effects (seed-mean log r_z ratio to Z0) with the best and
    worst patient, counts, the pilot profile, W4 and the review status."""
    phase3, selection = reports.get("phase3") or {}, reports.get("selection") or {}
    provisional = reports.get("phase3_ab") or reports.get("phase2") or reports.get("phase1") or {}
    effects = {arm: ep["per_patient"]["g"] for arm, ep in (provisional.get("endpoints") or {}).items()}
    extremes = {}
    for arm, values in effects.items():
        valid = {k: v for k, v in values.items() if v is not None}
        if valid:
            extremes[arm] = {"lowest": min(valid, key=valid.get), "highest": max(valid, key=valid.get)}
    w4 = reports.get("w4") or {}
    return {"decision": phase3.get("decision"), "b_full": phase3.get("b_full"), "selection": selection or None,
            "gate": (reports.get("gate") or {}).get("gate"),
            "eligibility": (reports.get("preflight") or {}).get("eligibility"),
            "provisional": brief(provisional.get("readings") or {}), "full": brief(phase3.get("readings") or {}),
            "effects_log_ratio": effects, "extremes": extremes,
            "counts": {name: r["counts"] for name, r in reports.items() if r and "counts" in r},
            "pilot_pass": (reports.get("pilot") or {}).get("pass"),
            "profile": (reports.get("pilot") or {}).get("profile"),
            "w4": {label: {arm: None if r is None else {"q": r["q"], "split": r["split"]} for arm, r in rows.items()}
                   for label, rows in (w4.get("per_patient") or {}).items()},
            "review": review, "missing_records": sorted(k for k, v in reports.items() if v is None)}


def redact(text, names):
    """``text`` with every patient name of ``names`` (``{name: label}``) replaced by its label, longest first."""
    for name in sorted(names, key=len, reverse=True):
        text = text.replace(str(name), str(names[name]))
    return text


# ------------------------------------------------------------------------------------------------ W4 ----

def w4_readout(ctx, geometry, arm, seeds):
    """W4 compatibility of one arm (card 7): EXP-2026-012's historical readouts (``z_continuity.w4_patient``) on the
    saved stacks, and the split q = q_z + q_yx against the real image whose ratio is largest (the card's draft:
    q_z = log(generated z / reference z), q_yx = -log(generated yx / reference yx))."""
    paths = {}
    for seed in seeds:
        found = ctx.unit(geometry, "W4", arm, seed)
        if found is None:
            return None
        paths[seed] = found[0] / "raw.npz"
    rep = ctx.settings["exp001"]["representation"]
    readout, _ = ZC.w4_patient(geometry.arrays, lambda s: paths[s], seeds, crop_mm=rep["crop_mm"],
                               out_px=rep["out_px"], cfg=ctx.settings["exp012"])
    refs = {name: readout["references"][name]["all"] for name in ZC.REAL}
    usable = {k: r for k, r in refs.items() if r is not None and r["ratio"] is not None and r["ratio"] > 0}
    split = {}
    if usable:
        ref = max(usable, key=lambda k: usable[k]["ratio"])
        for key, gen in readout["generated"].items():
            g = gen["all"]
            split[key] = (None if g is None or not g["z"] > 0 or not g["yx"] > 0 else
                          {"reference": ref, "q_z": math.log(g["z"] / usable[ref]["z"]),
                           "q_yx": -math.log(g["yx"] / usable[ref]["yx"])})
    return jsonable({"metric_version": ZC.METRIC_VERSION_012, "q": readout["q"], "q_zones": readout["q_zones"],
                     "pole_excess": readout["pole_excess"], "q_mask": readout["q_mask"], "split": split,
                     "voxels": readout["voxels"], "slices": readout["slices"]})


# ------------------------------------------------------------------------------------------------ viewer ----

def render_views(volumes, *, index, window, overlay=None, difference=False, title=""):
    """PNG bytes: one row per ``(name, f volume)``, axial / coronal / sagittal through ``index`` (z, y, x), one window
    and a 1-mm aspect; ``overlay`` (a boolean volume) outlined; ``difference`` maps each row minus the first."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z, y, x = index
    fig, axes = plt.subplots(len(volumes), 3, figsize=(9.6, 3.2 * len(volumes)), squeeze=False)
    reference = volumes[0][1]
    for r, (name, volume) in enumerate(volumes):
        diff = difference and r > 0
        shown = volume - reference if diff else volume
        vmin, vmax = (-0.5, 0.5) if diff else window
        cuts = ((shown[z], None if overlay is None else overlay[z]),
                (shown[:, y, :], None if overlay is None else overlay[:, y, :]),
                (shown[:, :, x], None if overlay is None else overlay[:, :, x]))
        for c, ((cut, mask), view) in enumerate(zip(cuts, ("axial", "coronal", "sagittal"))):
            ax = axes[r][c]
            ax.imshow(cut, cmap="coolwarm" if diff else "gray", vmin=vmin, vmax=vmax, origin="lower",
                      interpolation="nearest", aspect=1.0)
            if mask is not None and mask.any():
                ax.contour(mask.astype(float), levels=[0.5], colors="tab:orange", linewidths=0.7)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{name} | {view}" + (" (minus first row)" if diff else ""), fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=90)
    plt.close(fig)
    return buffer.getvalue()


def render_profile(volumes, *, y, x, title=""):
    """PNG bytes: f along z at one (y, x) for every row."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9.6, 2.6))
    for name, volume in volumes:
        ax.plot(np.arange(volume.shape[0]), volume[:, y, x], label=name, linewidth=1.0)
    ax.set_xlabel("slice of the generated extent (1 mm)")
    ax.set_ylabel("f")
    ax.legend(fontsize=7, ncol=4)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=90)
    plt.close(fig)
    return buffer.getvalue()


def viewer_loader(ctx, geometries, mask_arm="A08"):
    """``load(label, arm, seed)`` for ``create_viewer``: the saved unit's f volume and the scenario cavity, or None."""
    by_label = {g.label: g for g in geometries}

    def load(label, arm, seed):
        g = by_label[label]
        found = ctx.unit(g, mask_arm, arm, seed)
        if found is None:
            return None
        return g.f_volume(found[0]), getattr(g, "cavity", g.core)
    return load


def create_viewer(load, patients, arms, seeds, *, window=(-0.3, 2.5)):
    """A live viewer: sliders move the cut (z, y, x) and redraw the image widgets directly; every arm shares the cut,
    the window and the 1-mm aspect. Overlay and difference maps switch on and off; a z profile is drawn below."""
    from html import escape

    import ipywidgets as widgets

    patient = widgets.Dropdown(options=list(patients), description="Patient")
    seed = widgets.Dropdown(options=list(seeds), description="Seed")
    chosen = widgets.SelectMultiple(options=list(arms), value=tuple(arms[:3]), description="Arms",
                                    rows=min(8, len(arms)))
    overlay = widgets.Checkbox(value=False, description="Cavity outline")
    difference = widgets.Checkbox(value=False, description="Difference to first arm")
    sliders = [widgets.IntSlider(description=name, min=0, max=1, continuous_update=True) for name in ("z", "y", "x")]
    views, profile_image, status = widgets.Image(format="png"), widgets.Image(format="png"), widgets.HTML()
    cache = {}

    def volumes():
        rows, outline = [], None
        for arm in chosen.value:
            key = (patient.value, arm, seed.value)
            if key not in cache:
                if len(cache) > 12:
                    cache.clear()
                cache[key] = load(*key)
            if cache[key] is None:
                continue
            volume, cavity = cache[key]
            rows.append((arm, volume))
            outline = cavity if outline is None else outline
        return rows, outline

    def refresh(_=None):
        try:
            rows, outline = volumes()
            if not rows:
                status.value = "No saved unit for this choice"
                return
            index = tuple(min(s.value, s.max) for s in sliders)
            views.value = render_views(rows, index=index, window=window, overlay=outline if overlay.value else None,
                                       difference=difference.value, title=f"{patient.value} seed {seed.value}")
            profile_image.value = render_profile(rows, y=index[1], x=index[2],
                                                 title=f"z profile at y={index[1]}, x={index[2]}")
            status.value = escape(f"{patient.value} seed {seed.value}: cut {index}; {len(rows)} arm(s)")
        except Exception as error:  # noqa: BLE001 - shown in the viewer
            status.value = '<span style="color:#b42318">' + escape(f"{type(error).__name__}: {error}") + "</span>"

    def reset(_=None):
        rows, outline = volumes()
        if rows:
            shape = rows[0][1].shape
            centre = (np.argwhere(outline).mean(axis=0).round().astype(int) if outline is not None and outline.any()
                      else np.array(shape) // 2)
            for slider, size, c in zip(sliders, shape, centre):
                slider.unobserve(refresh, names="value")
                slider.max, slider.value = size - 1, int(c)
                slider.observe(refresh, names="value")
        refresh()

    for control in (patient, seed, chosen):
        control.observe(reset, names="value")
    for control in (*sliders, overlay, difference):
        control.observe(refresh, names="value")
    box = widgets.VBox([widgets.HBox([patient, seed, chosen]), widgets.HBox([overlay, difference]), *sliders, status,
                        views, profile_image])
    box.controls = {"patient": patient, "seed": seed, "arms": chosen, "sliders": sliders, "views": views,
                    "profile": profile_image, "status": status, "refresh": refresh}
    reset()
    return box


# ------------------------------------------------------------------------------------------ review export ----

def review_items(ctx, geometries, arms, seed):
    """``[(label, arm, full-frame composed image, frame affine)]`` of the full A08 units, for ``review_export``."""
    items = []
    for g in geometries:
        for arm in arms:
            found = ctx.unit(g, "A08", arm, seed)
            if found is None:
                raise ValueError(f"{g.label} {arm}: the unit for review is missing")
            image, _, _, _ = load_unit(found[0])
            items.append((g.label, arm, g.spliced(image), g.frame_affine))
    return items


def review_export(items, folder, *, seed):
    """The blinded review set (card section 10): volumes ``R01..`` as NIfTI in ``folder/volumes`` in a shuffled order,
    and the key (code to label and arm) in ``folder/key.json``, kept apart from what readers receive."""
    import nibabel as nib

    folder = Path(folder)
    (folder / "volumes").mkdir(parents=True, exist_ok=False)
    order = np.random.default_rng(seed).permutation(len(items))
    key = {}
    for number, index in enumerate(order, start=1):
        label, arm, volume, affine = items[int(index)]
        code = f"R{number:02d}"
        image = nib.Nifti1Image(np.transpose(np.asarray(volume, np.float32), (2, 1, 0)), np.asarray(affine, float))
        nib.save(image, str(folder / "volumes" / f"{code}.nii.gz"))
        key[code] = {"label": label, "arm": arm}
    write_once_json(folder / "key.json", key)
    return key


# ------------------------------------------------------------------------------------------------ report ----

def counts(status, arms):
    """Planned / complete / NA / failed / missing / unreadable units per arm, from ``collect``'s status."""
    out = {}
    for arm in arms:
        rows = [v for k, v in status.items() if k.split("/")[3] == arm]
        out[arm] = {"planned": len(rows), "complete": sum(v == "COMPLETE" for v in rows),
                    "na": sum(v.startswith("NA") for v in rows), "failed": sum(v == "FAILED" for v in rows),
                    "missing": sum(v == "MISSING" for v in rows), "unreadable": sum(v == "UNREADABLE" for v in rows)}
    return out


def rounded(value, digits=4):
    value = jsonable(value)
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v, digits) for v in value]
    return value


def write_report(store, name, record):
    """A write-once phase record under ``reports/`` (a Drive copy fetched first); returns ``(path, sha256)``."""
    relative = Path("reports", f"{name}.json")
    store.local(relative)
    return write_once_json(store.root / relative, jsonable(record))


__all__ = ["REPORT_NAMES", "final_report", "redact", "arm_readings", "brief", "check_preflight", "gate_record", "a_record", "read_report", "load_settings", "run_hashes", "extent_slices", "INHERITED", "phase2_arms", "phase2_record", "phase3_arms", "phase3_record", "pilot_plan", "pilot_record", "preflight_record", "safety_plan", "selection_record", "split_timing", "w4_record", "write_session", "CONFIG", "Context", "Geometry", "MASK_SPECS", "Run", "Scene", "UnitFailure", "UnitStore", "arm_settings",
           "b_against_p", "check_scale", "check_scene", "code_sha256", "collect", "continuity_endpoints", "counts",
           "create_viewer", "eligibility", "eligible_ok", "eta", "phase_slices", "slice_costs", "file_sha256", "final_decision", "finalists",
           "full_extent", "guards_pass", "jsonable", "judge", "load_config", "load_unit", "lock_gpu", "p_arm_name",
           "p_arms", "p_check", "parity", "phase1_gate", "pilot_patients", "plan_units", "pooled", "profile",
           "provisional_selection", "ratio_pool", "reading", "render_profile", "render_views", "review_export",
           "review_items", "rounded", "run_plan", "safety_endpoints", "safety_failed", "scale_cells", "scene_inputs",
           "select_mechanism", "sha256_json", "timesteps_run", "training_labels", "train_scale", "unit_key",
           "viewer_loader", "w4_readout", "winner", "write_report"]
