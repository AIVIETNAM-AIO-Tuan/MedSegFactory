"""Matched OFF/ON z-TV generation from a saved I12 checkpoint; no training.

Scale calibration reads the 24 frozen TRAIN PRE volumes only. TV changes a
predicted-clean image latent within the declared intervention support; it
does not supply a cavity mask or prove postoperative tissue realism.
"""
import copy
import time
from pathlib import Path

import numpy as np
import torch

from . import scaffold_conditioning_experiment as X
from .pilot import halving_batch, release_maps_during_forward
from .text3d_gpu_data import _array_sha
from .text3d_gpu_run import _family, _json_hash, _publish, _release
from .text3d_image_only_run import ImageSampler, _recipe, _save_family, save_generation
from .text3d_probe import _load_pre, digest, write_json
from .z_consistency import check_scale, train_scale
from .z_regularization import tv_cells, tv_edges, tv_region

VERSION = "text3d-image-only-tv-v1"
VARIANTS = ("off", "on")


def _check_recipe(cfg, tv_cfg):
    _recipe(cfg)
    tv = tv_cfg["tv"]
    expected_solver = {"tau": .24, "sigma": .24, "theta": 1.,
                       "max_iterations": 1000, "tolerance": .0001}
    if (tv_cfg.get("version") != VERSION or tv_cfg.get("scope") != "PAIRED_INFERENCE_ONLY_NO_RETRAIN"
            or tv_cfg.get("variants") != list(VARIANTS) or tv_cfg.get("checkpoint_step") != "500"
            or tv["lam"] != .025 or tv["erode_mm"] != 1. or tv["cell"] != 8
            or tv["h0_mm"] != 1. or tv["dz_mm"] != 1. or tv["solver"] != expected_solver
            or tv["scale"]["max_cells"] != 4096 or tv["scale"]["seed"] != 20261203
            or tv["scale"]["floor"] != .001 or tv["scale"]["iqr_to_sd"] != 1.349):
        raise ValueError("Use the frozen inference-only OFF/ON TV recipe")


def calibrate_scale(sources, vae, cfg, tv_cfg, output, *, parent_identity=None, say=print):
    """One equal-patient PRE-only scale fit; return scale and source bindings."""
    if set(sources) != {f"T{i:02d}" for i in range(1, 25)}:
        raise ValueError("TV scale requires all 24 frozen accepted TRAIN aliases")
    seen = {}
    expected = (parent_identity or {}).get("source_exports")
    if expected is not None and set(expected) != set(sources):
        raise ValueError("Parent identity and TV calibration source rosters differ")

    def patients():
        for alias, path in sorted(sources.items()):
            pre, source_hash = _load_pre(Path(path))
            if expected is not None and expected[alias]["npz_sha256"] != source_hash:
                raise ValueError(f"{alias}: calibration PRE source differs from the parent I12 identity")
            seen[alias] = {"npz_sha256": source_hash}
            say(f"TV scale {alias}: frozen TRAIN PRE only")
            yield alias, pre

    g = cfg["geometry"]
    scale = train_scale(patients(), vae, tv_cfg, crop_mm=g["crop_mm"], out_px=g["out_px"],
                        batch=cfg["generation"]["batch"])
    check_scale(scale)
    if scale["patients"] != 24 or set(seen) != set(sources):
        raise ValueError("TV scale did not retain the full frozen TRAIN denominator")
    folder = Path(output) / "calibration"
    folder.mkdir(parents=True)
    write_json(folder / "scale.json", scale)
    provenance = {"source": "24_FROZEN_TRAIN_PRE_ONLY", "post_keys_read": False,
                  "source_exports": seen, "scale_sha256": scale["sha256"],
                  "scale_file_sha256": digest(folder / "scale.json"), "training_updates": 0}
    write_json(folder / "sources.json", provenance)
    return scale, provenance


def make_tv_definition(family, scenario, sigma, tv_cfg):
    """Build physical TV support independently of generated or observed POST MRI."""
    t = tv_cfg["tv"]
    region = tv_region(family.conditions[scenario].R_valid, family.support & family.coverage,
                       family.weight, family.spacing, erode_mm=t["erode_mm"])
    selected = region[family.zs]
    cells = tv_cells(selected, family.crop, cell=t["cell"])
    indices = list(range(family.start, family.start + family.slices))
    edges = tv_edges(cells, indices)
    step = {"cells": cells, "edges": edges, "sigma": [float(v) for v in sigma],
            "lam": t["lam"], "solver": dict(t["solver"]), "h0_mm": t["h0_mm"], "dz_mm": t["dz_mm"]}
    record = {"source": "PRE_ONLY_SCENARIO_R_VALID", "scenario": scenario,
              "family_sha256": family.sha256(), "delta_RAS_mm": family.records[scenario]["delta_RAS_mm"],
              "frame_shape_zyx": list(region.shape), "frame_affine_xyz_to_ras": family.frame_affine.tolist(),
              "slice_indices": indices, "region_voxels": int(region.sum()),
              "cells": int(cells.sum()), "edges": int(edges.sum()), "cell": t["cell"],
              "region_sha256": _array_sha(region), "cells_sha256": _array_sha(cells),
              "edges_sha256": _array_sha(edges), "sigma": step["sigma"], "lam": step["lam"],
              "solver": step["solver"], "h0_mm": step["h0_mm"], "dz_mm": step["dz_mm"],
              "erode_mm": t["erode_mm"], "all_pixels_rule": True,
              "post_derived_protection": False,
              "status": "READY" if edges.any() else "NO_TV_EDGES"}
    return step, record, region


def _write_definition(folder, step, record, region):
    folder.mkdir(parents=True)
    path = folder / "tv_support.npz"
    np.savez_compressed(path, region=region, cells=step["cells"], edges=step["edges"])
    record = dict(record, files={"tv_support.npz": digest(path)})
    write_json(folder / "tvdefinition.json", record)
    return digest(folder / "tvdefinition.json")


def _paired_rows(rows):
    """Pair integrity is independent of whether ON makes an attractive image."""
    pairs = []
    for alias in ("T16", "T15"):
        for scenario in ("zero", "requested"):
            units = {row["variant"]: row for row in rows if row["case"] == alias and row["scenario"] == scenario}
            row = {"case": alias, "scenario": scenario,
                   "both_complete": all(units.get(v, {}).get("status") == "COMPLETE" for v in VARIANTS)}
            if row["both_complete"]:
                off, on = units["off"], units["on"]
                row.update(inputs_equal=off["inputs"] == on["inputs"],
                           checkpoint_equal=off["checkpoint_sha256"] == on["checkpoint_sha256"],
                           family_equal=off["family_sha256"] == on["family_sha256"],
                           batch_equal=off["batch"] == on["batch"],
                           tv_edges=on["tv"]["edges"])
                row["matched_control"] = all(row[key] for key in
                                               ("inputs_equal", "checkpoint_equal", "family_equal", "batch_equal"))
                row["tv_comparison_eligible"] = row["matched_control"] and on["tv_comparison_eligible"]
                if not row["batch_equal"]:
                    row["reason"] = "OOM_BATCH_MISMATCH"
                elif not on["tv_comparison_eligible"]:
                    row["reason"] = "NO_TV_EDGES"
            else:
                row.update(matched_control=False, tv_comparison_eligible=False, reason="MISSING_OR_FAILED_OUTPUT")
            pairs.append(row)
    return pairs


def run_image_only_tv(*, cfg, tv_cfg, parent_training, weight_path, k1, models, make_unet4,
                       sources, output_dir, parent_identity=None, identity=None, publish=None, say=print):
    """Load one saved I12 model and generate eight fresh, matched OFF/ON units.

    The launcher owns fresh output selection and writes its new identity/config.
    Parent cfg/commands are authoritative. No optimizer or training call exists
    in this module, and no completed parent artifact is changed.
    """
    from .text3d_image_only_model import convert_image_only

    _check_recipe(cfg, tv_cfg)
    output, weight = Path(output_dir).resolve(), Path(weight_path).resolve()
    if any((output / name).exists() for name in ("generation", "calibration", "report.json")):
        raise FileExistsError("TV run artifacts exist; choose a new immutable TV_RUN_TAG")
    checkpoint = parent_training["checkpoints"]["500"]
    if (parent_training.get("arm") != "I12" or parent_training.get("status") != "COMPLETE"
            or parent_training.get("updates") != 500 or checkpoint.get("step") != 500
            or digest(weight) != checkpoint["sha256"]):
        raise ValueError("TV requires the unchanged saved I12 step500 checkpoint")
    if digest(k1["path"]) != k1["sha256"]:
        raise ValueError("K1 architecture warm-start file changed")
    if parent_identity is not None and parent_identity.get("k1_sha256") != k1["sha256"]:
        raise ValueError("TV warm start differs from the parent I12 identity")
    identity_sha = identity.get("identity_sha256") if isinstance(identity, dict) else identity
    if identity_sha is None and (output / "identity.json").is_file():
        import json
        identity_sha = json.loads((output / "identity.json").read_text(encoding="utf-8")).get("identity_sha256")
    output.mkdir(parents=True, exist_ok=True)
    report = {"version": VERSION, "status": "RUNNING", "identity_sha256": identity_sha,
              "parent_identity_sha256": (parent_identity or {}).get("identity_sha256"),
              "checkpoint_sha256": checkpoint["sha256"], "tv_config_sha256": _json_hash(tv_cfg),
              "training_updates": 0, "attempted_generations": 8, "generation": [],
              "clinical_validation": False, "quality_decision": "DIAGNOSTIC_ONLY_NOT_PROMOTED"}
    unet = None
    began = time.perf_counter()
    try:
        scale, calibration = calibrate_scale(sources, models["vae"], cfg, tv_cfg, output,
                                             parent_identity=parent_identity, say=say)
        report["calibration"] = calibration
        _publish(publish, [path for path in (output / "identity.json", output / "config.json", output / "tv_config.json")
                           if path.is_file()] + list((output / "calibration").iterdir()))
        device = next(models["vae"].parameters()).device
        unet = X.build_unet(make_unet4, k1["path"], k1["sha256"], 12, device=device)
        report["conversion"] = convert_image_only(unet)
        unet.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
        unet.eval()
        g = cfg["generation"]
        for alias, request in g["patients"].items():
            case_folder = output / "generation" / "I12" / alias
            try:
                pre, source_hash = _load_pre(Path(sources[alias]))
                if source_hash != calibration["source_exports"][alias]["npz_sha256"]:
                    raise ValueError("PRE generation source changed after TV scale calibration")
                family, commands = _family(pre, cfg, request["ret_flag"], g["command_text"][alias])
                _save_family(case_folder, family, g["scenario_ids"])
                sampler = ImageSampler(family, pre, vae=models["vae"], encode_text=models["encode_text"], batch=g["batch"])
                for scenario in g["scenario_ids"]:
                    step, definition, region = make_tv_definition(family, scenario, scale["sigma"], tv_cfg)
                    definition_folder = case_folder / scenario / "tv_support"
                    definition_hash = _write_definition(definition_folder, step, definition, region)
                    sdf = family.latent[scenario]
                    inputs = sampler.input_record(sdf, request["ret_flag"], g["seed"], g["rho"])
                    for variant in VARIANTS:
                        folder = case_folder / scenario / variant / f"seed{g['seed']}"
                        row = {"arm": "I12", "variant": variant, "case": alias, "scenario": scenario,
                               "seed": g["seed"], "ret_flag": request["ret_flag"], "command": commands[scenario],
                               "source_npz_sha256": source_hash, "family_sha256": family.sha256(),
                               "checkpoint_sha256": checkpoint["sha256"], "geometry": family.records[scenario],
                               "inputs": inputs, "tv": definition, "synthetic_mask": "NOT_PRODUCED",
                               "tv_definition": {"file": (definition_folder / "tvdefinition.json").relative_to(output).as_posix(),
                                                 "sha256": definition_hash},
                               "folder": folder.relative_to(output).as_posix(), "technical_output_saved": False}
                        report["generation"].append(row)
                        if not family.records[scenario]["valid"]:
                            folder.mkdir(parents=True)
                            row.update(status="INVALID_SCENARIO", reasons=family.records[scenario]["problems"],
                                       tv_comparison_eligible=False)
                        else:
                            started = time.perf_counter()
                            try:
                                def sample(batch, model=unet, engine=sampler, condition=sdf, flag=request["ret_flag"],
                                           tv=step if variant == "on" else None):
                                    with release_maps_during_forward(model):
                                        return engine.run(model, copy.deepcopy(models["scheduler"]), sdf=condition,
                                                           flag=flag, seed=g["seed"], rho=g["rho"], t_start=g["t_start"],
                                                           num_inference_steps=g["num_inference_steps"],
                                                           guidance_scale=g["guidance_scale"], batch=batch, tv=tv)
                                say(f"I12/{alias}/{scenario}/{variant}: same saved weights, full Z, seed11")
                                out, used = halving_batch(sample, g["batch"])
                                if variant == "on" and not out["sampling"].get("z_tv"):
                                    raise RuntimeError("ON sampler did not report the requested TV execution")
                                saved = save_generation(folder, family, out["images"], out["sampling"])
                                tv_status = "OFF" if variant == "off" else out["sampling"]["tv"]["status"]
                                row.update(status="COMPLETE", batch=used, saved=saved,
                                           seconds=time.perf_counter()-started, technical_output_saved=True,
                                           tv_status=tv_status, tv_comparison_eligible=bool(step["edges"].any()))
                                del out
                            except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError, ArithmeticError) as error:
                                folder.mkdir(parents=True, exist_ok=True)
                                row.update(status="FAILED", error=f"{type(error).__name__}: {error}",
                                           seconds=time.perf_counter()-started, tv_comparison_eligible=False)
                                solver = getattr(error, "tv_record", None)
                                if solver is not None:
                                    write_json(folder / "solver_failure.json", solver)
                                    row["solver_failure"] = {"file": "solver_failure.json",
                                                             "sha256": digest(folder / "solver_failure.json")}
                                _release(unet)
                        write_json(folder / "generation.json", row)
                _publish(publish, [path for path in case_folder.rglob("*") if path.is_file()])
                del sampler, family, pre
                _release(unet)
            except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError, ArithmeticError) as error:
                for scenario in g["scenario_ids"]:
                    for variant in VARIANTS:
                        if not any(row["case"] == alias and row["scenario"] == scenario and row["variant"] == variant
                                   for row in report["generation"]):
                            folder = case_folder / scenario / variant / f"seed{g['seed']}"
                            folder.mkdir(parents=True)
                            row = {"arm": "I12", "case": alias, "scenario": scenario, "variant": variant,
                                   "status": "FAILED", "tv_comparison_eligible": False,
                                   "folder": folder.relative_to(output).as_posix(),
                                   "error": f"{type(error).__name__}: {error}"}
                            report["generation"].append(row)
                            write_json(folder / "generation.json", row)
                _publish(publish, [path for path in case_folder.rglob("*") if path.is_file()])
                say(f"I12/{alias}: TV setup failed: {error}")
        report["pairs"] = _paired_rows(report["generation"])
        completed = sum(row["status"] == "COMPLETE" for row in report["generation"])
        report.update(status="COMPLETE" if completed == 8 else "GENERATION_INCOMPLETE",
                      complete_generations=completed, seconds=time.perf_counter()-began)
        write_json(output / "report.json", report)
        _publish(publish, [output / "report.json"])
        return report
    except Exception as error:
        report.update(status="FAILED", error=f"{type(error).__name__}: {error}", seconds=time.perf_counter()-began)
        write_json(output / "failed.json", report)
        _publish(publish, [output / "failed.json"])
        raise
    finally:
        _release(unet)
        del unet
        _release()
