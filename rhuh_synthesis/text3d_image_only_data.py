"""Real-POST image-only cache, with the frozen TEXT3D exposure and SDF rules.

Official POST labels and legacy weak p are read for the unchanged sampler
exposure audit only. Neither is encoded or supplied as a neural target. The
only target posterior is the observed registered POST MRI.
"""
from pathlib import Path

import numpy as np
import torch

from . import scaffold_conditioning as SC
from .cavity_targets import grid_target
from .text3d_gpu_data import (
    _array_sha,
    _digest,
    _json_sha,
    _training_arrays,
    _training_sdf,
    load_bundle,
)
from .text3d_probe import load_config, training_sources
from .training import build_image_only_cache
from .working_grid import to_working_grid

VERSION = "text3d-image-only-v1"
TEACHER = "observed_registered_real_POST_MRI_only_no_mask_target"


def _image_text(encode_text):
    texts = [""] + [SC.global_prompts(flag)[0] for flag in (0, 1)]
    embeddings = encode_text(texts)
    if not torch.is_tensor(embeddings) or embeddings.ndim != 3 or len(embeddings) != len(texts):
        raise ValueError("Image text encoder must return [3,tokens,dimension]")
    text = {name: value.detach().to("cpu", torch.float32).clone()
            for name, value in zip(texts, embeddings)}
    if any(not bool(torch.isfinite(value).all()) for value in text.values()):
        raise ValueError("Non-finite image-only text embeddings")
    return text


def prepare_image_only_cache(dataset_root, bundle_path, vae, encode_text, text_config, cfg, *,
                             repo_root=None, batch=8, say=print):
    """Return ``(cache, report)`` for all frozen TRAIN cases, without mask latents.

    ``text_config`` is accepted for the launcher-compatible interface; only the
    frozen global image templates are encoded. No mask prompt is encoded.
    """
    del text_config
    repo = Path(repo_root or Path(__file__).resolve().parents[1])
    if cfg.get("version") != VERSION or cfg["training"]["arms"] != ["I12"]:
        raise ValueError("Expected the image-only I12 experiment config")
    cpu_cfg = load_config(repo, repo / cfg["cpu_config"])
    sources = training_sources(dataset_root, cpu_cfg)
    bundle = load_bundle(bundle_path)
    if (len(sources) != cfg["dataset"]["expected_train"]
            or set(sources) != set(bundle.metadata["source_exports"])
            or any(bundle.metadata[key + "_sha256"] != cpu_cfg["dataset"][key + "_sha256"]
                   for key in ("split", "policy"))):
        raise ValueError("Image-only sources differ from the frozen TRAIN roster/split/policy")
    records, rows, source_hashes, sidecar_hashes = {}, {}, {}, {}
    reference = next(vae.parameters())
    scale = float(vae.config.scaling_factor)
    for alias, source in sorted(sources.items()):
        expected_hash = bundle.metadata["source_exports"][alias]["npz_sha256"]
        arrays, sidecar_hash = _training_arrays(Path(source), expected_hash)
        p = bundle.p(alias)
        if p.shape != arrays["pre_label"].shape or ((p > 0) & (arrays["label"] != 0)).any():
            raise ValueError(f"{alias}: legacy exposure reference is incompatible with its source")
        g = cfg["geometry"]
        crop, grid = to_working_grid(arrays, crop_mm=g["crop_mm"], out_px=g["out_px"])
        # p is used for an exposure count only; it is never added to the cache.
        cavity_pixels = (grid_target(p, crop, grid["label"]) >= .5).sum(axis=(1, 2))
        ret_pixels = (grid["label"] == SC.RET_ID).sum(axis=(1, 2))
        flag = SC.train_flag(arrays["label"])
        image_arrays = {key: grid[key] for key in ("pre_image", "pre_label", "post_image")}
        one = build_image_only_cache({alias: image_arrays}, vae, encode_text, cohort="RHUH",
                                     batch=batch, device=reference.device)
        record = one["patients"][alias]
        latent, spatial = _training_sdf(arrays, bundle.anchors["cases"][alias], crop, cfg)
        record.update(sdf=torch.from_numpy(np.ascontiguousarray(latent, np.float32)), flag=flag,
                      image_prompt=SC.global_prompts(flag)[0],
                      exposure={"ret": [int(v) for v in ret_pixels],
                                "cavity_ref": [int(v) for v in cavity_pixels]},
                      spatial_provenance=spatial, teacher_scope=TEACHER)
        if any("mask_mean" in key or "mask_logvar" in key for key in record):
            raise ValueError("A mask target posterior entered the image-only cache")
        for key in ("z_pre", "m_pre", "image_mean", "image_logvar", "sdf"):
            if not bool(torch.isfinite(record[key]).all()):
                raise ValueError(f"{alias}: non-finite image-only cache field {key}")
        records[alias] = record
        source_hashes[alias] = {"npz_sha256": expected_hash}
        sidecar_hashes[alias] = sidecar_hash
        rows[alias] = {**spatial, "slices": record["slices"], "ret_flag": flag,
                       "source_npz_sha256": expected_hash, "source_sidecar_sha256": sidecar_hash,
                       "p_array_sha256": bundle.metadata["references"][alias]["array_sha256"],
                       "p_usage": "EXPOSURE_COUNT_ONLY_NOT_NEURAL_TARGET_OR_CONDITION",
                       "all_Z_slices_eligible": True, "mask_target_encoded": False,
                       "teacher_scope": TEACHER}
        say(f"I12 cache {alias}: {record['slices']} slices; real POST MRI target only; {spatial['status']}")
    text = _image_text(encode_text)
    lineage = {"version": VERSION, "bundle_sha256": bundle.sha256, "config_sha256": _json_sha(cfg),
               "split_sha256": bundle.metadata["split_sha256"],
               "policy_sha256": bundle.metadata["policy_sha256"], "sources": source_hashes,
               "sidecars": sidecar_hashes, "teacher_scope": TEACHER,
               "conditions": rows, "text_sha256": {key: _array_sha(value.numpy()) for key, value in text.items()}}
    lineage_sha = _json_sha(lineage)
    cache = {"version": VERSION, "scaling_factor": scale, "patients": records,
             "text": text, "lineage": lineage, "lineage_sha256": lineage_sha,
             "teacher_scope": TEACHER}
    if (_digest(bundle.path) != bundle.sha256
            or any(_digest(Path(path)) != source_hashes[alias]["npz_sha256"] for alias, path in sources.items())):
        raise ValueError("Private bundle or source changed during image-only cache construction")
    available = sum(row["spatial_available"] for row in rows.values())
    report = {"version": VERSION, "status": "PREPARED_NOT_TRAINED", "patient_count": len(records),
              "spatial_available_count": available, "spatial_missing_count": len(rows) - available,
              "source_exports": source_hashes, "cases": rows, "bundle_sha256": bundle.sha256,
              "lineage_sha256": lineage_sha, "teacher_scope": TEACHER,
              "private_source_paths": {alias: str(path) for alias, path in sources.items()},
              "mask_target_encoded": False, "mask_prompts_encoded": False,
              "all_patients_and_Z_slices_retained": True,
              "clinical_validation": False}
    return cache, report
