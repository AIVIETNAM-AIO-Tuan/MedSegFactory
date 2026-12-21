"""Frozen K1 background for EXP041. The sampler only sees EXP022 PRE arrays."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _bind(repo, drive):
    cfg = json.loads((Path(repo) / "configs/experiments/EXP-2026-020.json").read_text(encoding="utf-8"))
    parent = cfg["parent"]["k1"]
    directory = Path(drive) / "synthesis" / Path(*parent["drive_run"])
    raw = (directory / "record.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != parent["record_sha256"]:
        raise ValueError("K1 record.json SHA-256 mismatch")
    record = json.loads(raw)
    entry = record["weights"]
    if (entry["step"] != parent["step"] or entry["sha256"] != parent["weights_sha256"]
            or Path(entry["file"]).name != entry["file"]):
        raise ValueError("Unexpected K1 checkpoint record")
    weights = directory / entry["file"]
    if not weights.is_file() or not weights.stat().st_size:
        raise FileNotFoundError(weights)
    return cfg, weights, record


def k1_identity(repo, drive):
    """Check the small K1 record. load_k1 verifies the actual checkpoint before use."""
    cfg, _, _ = _bind(repo, drive)
    return {k: cfg["parent"]["k1"][k] for k in ("record_sha256", "weights_sha256", "step")}


@dataclass
class _FrozenK1:
    models: dict
    text_config: dict
    frozen: dict
    batch: int


def load_k1(repo, drive):
    """Read the existing EXP010 checkpoint and EXP017 arm C configs without opening a run."""
    import torch

    from . import skeleton_test_run as parent
    from .manifest import file_sha256

    cfg, weights, record = _bind(repo, drive)
    print("K1 · kiểm SHA-256 trọng số trước khi nạp", flush=True)
    if file_sha256(weights) != record["weights"]["sha256"]:
        raise ValueError("K1 weights SHA-256 mismatch")
    frozen = parent.load_frozen(repo, cfg)
    state = SimpleNamespace(cfg=cfg, frozen=frozen, grid=frozen["EXP-2026-001"]["representation"])
    print("K1 · nạp UNet đã học, VAE và CLIP", flush=True)
    models, text_config = parent.load_k1(state, weights, record)
    models["unet"].eval().requires_grad_(False)
    # SlabSampler decodes its round-trip reference for the whole band at once.
    # Slicing bounds that peak even for bands containing over 100 slices.
    models["vae"].enable_slicing()
    ram = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
    sizes = cfg["batch"]
    batch = sizes["large"] if ram >= sizes["large_gpu_gib"] else sizes["small"]
    return _FrozenK1(models, text_config, frozen, int(batch))


def _inputs(case, geometry):
    from . import k1_pre_scenario as pre
    from .scaffold import slice_scenario_ids
    from .skeleton_fixes import scenario_ids

    if type(case) is not pre.PreCase or type(geometry) is not pre.PreGeometry:
        raise TypeError("Expected an EXP022 PreCase and PreGeometry")
    if (case.role != "train" or geometry.role != "train" or case.alias != geometry.alias
            or case.sha256 != geometry.case_sha256 or pre.pre_arrays_sha256(case.arrays()) != case.sha256):
        raise ValueError("K1 requires a matching TRAIN case and PRE geometry")
    pre.verify_lock(geometry)
    band = slice(geometry.band["start"], geometry.band["stop"])
    k, u = (geometry.arrays[key][band] for key in ("K0", "U_K0"))
    # Exactly EXP017 arm C. No piece locations, POST prompt or rET presence.
    ids = slice_scenario_ids(case.pre_label[band], np.zeros_like(k, bool))
    slices = {"cavity": np.flatnonzero(k.any(axis=(1, 2))), "pieces": []}
    prompts = scenario_ids({"scenario_ids": {"none": ids}}, {"prompt_slices": slices})
    return {"slab_start": band.start, "slices": band.stop - band.start,
            "images": {"copy": case.pre_image[band]}, "masks": {"C": k.astype(np.uint8)},
            "image_region": u, "mask_region": u, "scenario_ids": {"skeleton": prompts["skeleton"]}}


def generate(k1, case, geometry, seed):
    """Return full-frame float32 MRI and bool K1 coverage, padding uncovered voxels with PRE."""
    import torch

    from .e_eval import _sample
    from .localized_wiring import SlabSampler
    from .skeleton_fixes import sampler_spec

    inputs = _inputs(case, geometry)
    cfg, m = k1.frozen["EXP-2026-017"], k1.models
    band = slice(geometry.band["start"], geometry.band["stop"])
    print(f"K1 · {case.alias} · {inputs['slices']} lát · seed {seed} · "
          f"{m['num_inference_steps']} DDIM · CFG {m['guidance_scale']} · batch {k1.batch}", flush=True)
    with torch.no_grad():
        sampler = SlabSampler(inputs, case.arrays(), vae=m["vae"], encode_text=m["encode_text"],
                              text_config=k1.text_config, codec=m["codec"], crop_mm=m["crop_mm"],
                              out_px=m["out_px"], device=m["device"], batch=k1.batch)
        coverage = np.zeros(case.pre_image.shape, dtype=bool)
        coverage[band] = sampler.crop["covered_yx"]
        if (geometry.arrays["F"] & ~coverage).any():
            raise ValueError(f"{case.alias}: K1 coverage leaves a hole in F")
        result, batch = _sample(
            sampler, sampler_spec(cfg, "C"), seed, unet=m["unet"], scheduler=m["scheduler"],
            starts=k1.frozen["EXP-2026-008_d2"]["starts"], num_inference_steps=m["num_inference_steps"],
            guidance_scale=m["guidance_scale"], batch=k1.batch, label=case.alias, noise_rho=cfg["arms"]["C"]["noise_rho"],
        )
        if batch != k1.batch:
            print(f"K1 · {case.alias} · sau OOM, dùng batch {batch}", flush=True)
            k1.batch = batch
        if any(not torch.isfinite(result[key]).all() for key in ("image_latents", "mask_latents")):
            raise FloatingPointError(f"{case.alias}: nonfinite K1 latent")
        slab = np.asarray(sampler.to_frame_image(result["images"]), np.float32)
    # image_back returns NaN at uncovered pixels. Never use NaN as a proxy for coverage.
    valid = coverage[band]
    if slab.shape != valid.shape or not np.isfinite(slab[valid]).all():
        raise ValueError(f"{case.alias}: invalid K1 frame within coverage")
    base = case.pre_image.copy()
    np.copyto(base[band], slab, where=valid)
    return base, coverage
