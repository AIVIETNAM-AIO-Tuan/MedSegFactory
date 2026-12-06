"""Colab launcher of EXP-2026-014-A1-GENERATOR-DIAGNOSTICS (D0-D4); inference only.

D0 binds the parent ``image_only_r2`` run (config, identity, 500-update training record and the
hash of its step-500 checkpoint), the private bundle, the 24 frozen TRAIN sources and K1. D0a then
reads the saved parent outputs on the CPU and shows the G table before any model is loaded. D1-D3
run on the GPU with the I12 weights loaded strictly onto the K1-built image-only UNet (fp32, eval,
no gradients). No optimizer, loss backward or weight update exists in this experiment.

Oracle and TRAIN_OBSERVED rows use post-operative information: TRAIN diagnostics, never PRE-only
results. Parent runs stay read-only. Outputs go to a new run folder
``RHUH-GBM/synthesis/EXP-2026-014/generator_diagnostics/<RUN_TAG>``, uploaded in phase/case groups;
a Drive failure keeps the local files and a pending list, it never reruns the GPU work.
"""
import csv
import json
import os
import platform
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

from . import generator_diagnostics_exposure as EX
from . import generator_diagnostics_parent as PA
from . import generator_diagnostics_regions as GR
from . import generator_diagnostics_report as REP
from . import scaffold_conditioning as SC
from . import text3d_review as R
from .text3d_geometry import PRE_KEYS

CONFIG = "configs/experiments/EXP-2026-014-A1-GENERATOR-DIAGNOSTICS.json"
VERSION = "generator-diagnostics-v1"
SOURCE_KEYS = (*PRE_KEYS, "post_image", "post_foreground", "post_support", "label")
REGION_LABELS = {"core": 1, "fill_ramp": 2, "G_near": 3, "G_far": 4, "preserve": 5}
CODE = ("generator_diagnostics_launch.py", "generator_diagnostics_gpu.py", "generator_diagnostics_regions.py",
        "generator_diagnostics_exposure.py", "generator_diagnostics_parent.py", "generator_diagnostics_report.py",
        "text3d_image_only_model.py", "text3d_image_only_run.py", "text3d_image_only_review.py",
        "text3d_image_only_tv_launch.py", "text3d_gpu_launch.py", "text3d_gpu_data.py", "text3d_review.py",
        "text3d_geometry.py", "text3d_scenarios.py", "scaffold_conditioning.py", "scaffold.py", "cavity_level.py",
        "sampling.py", "model.py", "codec.py", "working_grid.py", "representation.py", "training.py",
        "evaluation.py", "pilot.py", "z_regularization.py", "drive_api.py", "colab_packages.py")


# ----------------------------------------------------------------------------------------------- config ----

def load_diagnostics_config(repo_root="."):
    """The registered diagnostic recipe (card sections 4-12); any other value is refused."""
    cfg = json.loads((Path(repo_root) / CONFIG).read_text(encoding="utf-8"))
    parent, regions, exposure = cfg["parent"], cfg["regions"], cfg["exposure"]
    d1, d2, d3 = cfg["d1"], cfg["d2"], cfg["d3"]
    if (cfg.get("version") != VERSION or cfg.get("experiment") != "EXP-2026-014-A1-GENERATOR-DIAGNOSTICS"
            or cfg.get("scope") != "TRAIN_DIAGNOSTIC_INFERENCE_ONLY_NO_TRAINING" or cfg["cases"] != ["T16", "T15"]
            or parent["run_tag"] != "image_only_r2" or parent["checkpoint_step"] != 500
            or parent["drive_run"] != ["EXP-2026-014", "image_only"]
            or parent["tv_drive_run"] != ["EXP-2026-014", "image_only_ztv"]
            or parent["k1_drive_run"] != ["EXP-2026-010", "train"]
            or cfg["output"]["drive_run"] != ["EXP-2026-014", "generator_diagnostics"]
            or regions["near_mm"] != GR.NEAR_MM or regions["min_voxels"] != GR.MIN_VOXELS or regions["cell"] != 8
            or regions["partial_label"] != GR.PARTIAL
            or exposure["seed"] != EX.SEED or exposure["positive_pool_probability"] != EX.PROBABILITY
            or exposure["k1_draws"] != EX.K1_DRAWS or exposure["i12_draws"] != EX.I12_DRAWS
            or exposure["groups"] != list(EX.GROUPS)
            or d1["posterior_stream"] != "EXP-2026-014-A1-GENERATOR-DIAGNOSTICS/posterior/"
            or d2["timesteps"] != [101, 301, 501] or d2["noise_seeds"] != [11, 22, 33]
            or d2["guidance"] != [1.0, 7.5] or d2["gallery_seed"] != 11
            or d2["known_noise_max_relative_l2"] != 1e-5
            or d3["seed"] != 11 or d3["rho"] != .9 or d3["t_start"] != 501 or d3["num_inference_steps"] != 50
            or d3["guidance"] != [1.0, 7.5] or d3["batch"] != 2 or d3["replay_guidance"] != 7.5
            or d3["z_tv"] != "OFF" or cfg["thresholds"]["preserve_max_abs"] != 1e-6 or cfg["precision"] != "fp32"
            or cfg["claims"] != {"training_updates": 0, "pre_only": False, "clinical_validation": False,
                                 "promotion": False}):
        raise ValueError("Generator-diagnostics config differs from the registered card")
    return cfg


def check_recipe(cfg, parent_cfg, training):
    """D3 and exposure settings must be the parent's own; returns the bound values."""
    g, t, geometry = parent_cfg["generation"], parent_cfg["training"], parent_cfg["geometry"]
    d3 = cfg["d3"]
    checks = {"seed": d3["seed"] == g["seed"], "rho": d3["rho"] == g["rho"], "t_start": d3["t_start"] == g["t_start"],
              "num_inference_steps": d3["num_inference_steps"] == g["num_inference_steps"],
              "batch": d3["batch"] == g["batch"], "replay_guidance": d3["replay_guidance"] == g["guidance_scale"],
              "cell": cfg["regions"]["cell"] == geometry["cell"],
              "cases": set(cfg["cases"]) == set(g["patients"]),
              "scenarios": g["scenario_ids"] == ["zero", "requested"],
              "exposure_seed": cfg["exposure"]["seed"] == t["seed"],
              "exposure_probability": cfg["exposure"]["positive_pool_probability"] == t["positive_probability"],
              "i12_draws": cfg["exposure"]["i12_draws"] == t["steps"] * t["accumulation"] * t["microbatch"]
                           == training.get("draws")}
    if not all(checks.values()):
        raise ValueError("Diagnostic recipe differs from the parent: " + ", ".join(k for k, v in checks.items() if not v))
    return checks


# ------------------------------------------------------------------------------------------------ files ----

def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(R._safe(value), stream, ensure_ascii=False, indent=2, allow_nan=False)
    return path


def _cell(value):
    value = R._safe(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    return "NA" if value is None else value


def _csv(path, rows):
    """Long table, columns in first-seen order; None is written as NA, nested values as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = []
    for row in rows:
        columns += [key for key in row if key not in columns]
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or ["empty"])
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(row.get(key)) for key in columns})
    return path


def _nifti(path, volume, affine, *, kind="float", validity=None):
    """Checked NIfTI of a ZYX frame. Float volumes: non-finite voxels are written as 0 and a uint8
    ``*_validity.nii.gz`` (finite and ``validity``) is written beside them. Returns the paths."""
    from .scaffold_conditioning_io import write_checked_nifti

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "label":
        write_checked_nifti(path, np.asarray(volume).astype(np.uint8), affine, np.uint8)
        return [path]
    volume = np.asarray(volume, np.float32)
    finite = np.isfinite(volume)
    write_checked_nifti(path, np.where(finite, volume, 0).astype(np.float32), affine, np.float32)
    paths = [path]
    if validity is not None or not finite.all():
        valid = finite if validity is None else finite & np.asarray(validity, bool)
        sibling = path.with_name(path.name.replace(".nii.gz", "_validity.nii.gz"))
        write_checked_nifti(sibling, valid.astype(np.uint8), affine, np.uint8)
        paths.append(sibling)
    return paths


def _rel(state, path):
    return Path(path).resolve().relative_to(state.output).as_posix()


# ------------------------------------------------------------------------------------------------ state ----

class Case:
    """One TRAIN case: inputs, the parent family, fixed regions, parent units and phase results."""

    def __init__(self, alias):
        self.alias = alias
        self.units, self.engine, self.results = {}, None, {}

    def __repr__(self):
        return f"Case({self.alias})"


class Diagnostics:
    """Run state shared by the notebook cells; holds no secret and prints no patient identifier."""

    def __init__(self, **values):
        self.__dict__.update(values)
        self.status = {phase: {} for phase in ("D0", "D0a", "D1", "D2", "D3", "D4")}
        self.figures, self.blocked, self.timings = {}, None, {}

    def __repr__(self):
        return f"Diagnostics(run_tag={self.run_tag!r}, cases={list(self.cases)}, blocked={self.blocked!r})"

    def publish(self, paths=None):
        if self.drive is None:
            return {"uploaded": 0, "kept": 0, "failed": {}}
        status = self.drive.sync(paths=paths)
        self.say(f"Drive: {status['uploaded']} uploaded, {status['kept']} kept, {len(status['failed'])} pending")
        return status


def _guard(state, phase, alias, work):
    """Run one phase/case; a failure keeps its traceback and marks the case FAILED, never a fake result."""
    try:
        return work()
    except Exception as error:  # noqa: BLE001 - recorded with traceback, later phases see the status
        name = f"{phase}_{alias}.txt"
        path = state.output / "failures" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        number = 1
        while path.exists():
            number += 1
            path = path.with_name(f"{phase}_{alias}_{number}.txt")
        path.write_text(traceback.format_exc(), encoding="utf-8")
        oom = "OutOfMemoryError" in type(error).__name__ or "out of memory" in str(error).lower()
        state.status[phase][alias] = {"status": "FAILED", "error": f"{type(error).__name__}: {error}"[:500],
                                      "traceback": _rel(state, path), "out_of_memory": oom}
        if oom:
            state.blocked = f"OUT_OF_MEMORY_AT_BATCH_1 in {phase}/{alias}"
        state.say(f"{phase} {alias}: FAILED ({type(error).__name__}); traceback in {_rel(state, path)}")
        state.publish([path])
        return None


def _blocked(state, phase, alias, needs=()):
    """Reason a phase cannot run for a case: an earlier OOM at batch 1 or a missing earlier phase."""
    if state.blocked:
        return state.blocked
    for earlier in needs:
        status = state.status[earlier].get(alias, {}).get("status")
        if status != "COMPLETE":
            return f"{earlier} {status or 'NOT_RUN'}"
    return None


def _already(state, phase, alias):
    """A phase/case that already has a status is kept: a recomputation needs a new RUN_TAG."""
    if alias not in state.status[phase]:
        return False
    state.say(f"{phase} {alias}: already {state.status[phase][alias]['status']}; kept "
              "(a recomputation needs a new RUN_TAG; an upload retry is finish_diagnostics)")
    return True


def _mark_blocked(state, phase, alias, reason):
    state.status[phase][alias] = {"status": "BLOCKED", "reason": reason}
    state.say(f"{phase} {alias}: BLOCKED ({reason})")


# --------------------------------------------------------------------------------------------- D0 parts ----

def load_source(path, alias, expected_sha256, keys=SOURCE_KEYS):
    """One frozen TRAIN export (hash-checked), the PRE, POST, label and validity fields only.

    Messages name the alias only: export paths carry patient identifiers.
    """
    from .text3d_gpu_launch import _sha

    path = Path(path)
    if not path.is_file() or _sha(path) != expected_sha256:
        raise ValueError(f"{alias}: TRAIN source is missing or differs from the parent identity")
    try:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in keys}
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(f"{alias}: TRAIN source could not be read ({type(error).__name__})") from None
    shape, affine = arrays["pre_image"].shape, np.asarray(arrays["frame_affine"], float)
    if (len(shape) != 3 or any(arrays[key].shape != shape for key in keys if key != "frame_affine")
            or not np.isfinite(arrays["pre_image"]).all() or not np.isfinite(arrays["post_image"]).all()
            or affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3])), atol=1e-7)
            or (np.diag(affine[:3, :3]) <= 0).any()):
        raise ValueError(f"{alias}: source does not share the axis-aligned registered RAS frame")
    return arrays


def build_case(alias, arrays, *, source_sha256, parent_cfg, cfg, anchor, family_folder=None):
    """CPU inputs of one case: family, fill check, fixed regions, POST validity, TRAIN_OBSERVED SDF, oracle cells.

    ``family_folder`` holds the parent's saved ``family.json``/``family_geometry.npz``; they must
    equal the rebuilt family. Any geometry/contract difference raises (technical stop).
    """
    g = parent_cfg["generation"]
    case = Case(alias)
    case.arrays, case.source_sha256 = arrays, source_sha256
    case.scenarios = list(g["scenario_ids"])
    case.declared_flag = int(g["patients"][alias]["ret_flag"])
    case.train_flag = SC.train_flag(arrays["label"])
    family, commands = R._family(arrays, parent_cfg, case.declared_flag, g["command_text"][alias])
    case.family, case.commands = family, commands
    case.family_bindings = PA.check_family(family_folder, family, case.scenarios) if family_folder else None
    weight, fill = GR.check_fill_source(family, arrays, parent_cfg["source"]["level_f"])
    if not fill["source_rebuild_exact"]:
        raise ValueError(f"{alias}: the fill weight does not rebuild the family source exactly")
    regions, record = GR.build_regions(family, arrays, weight, near_mm=cfg["regions"]["near_mm"],
                                       scenario_R={name: family.conditions[name].R_valid for name in case.scenarios})
    if not (record["partition_exact"] and record["source_equals_PRE_in_G"] and record["inside_family_slab"]):
        raise ValueError(f"{alias}: region partition, PRE-in-G or slab contract differs")
    case.fill_weight, case.fill_record = weight, fill
    case.full_regions, case.region_record = regions, record
    case.slab_regions = {name: mask[family.zs] for name, mask in regions.items()}
    case.post_valid, parts = GR.post_validity(arrays)
    case.post_validity = {name: GR.validity_record(regions[name], parts, family.spacing)
                          for name in ("core", "fill_ramp", "G", "G_near", "G_far", "F")}
    sdf, region, train = GR.train_condition(arrays, anchor, family, parent_cfg)
    case.train_sdf, case.R_train, case.train_record, case.train_status = sdf, region, train, train["status"]
    case.sdf_difference = (GR.sdf_difference(sdf, family.latent["zero"], family, regions)
                           if sdf is not None else None)
    case.inserted, case.inserted_support, case.oracle_record = GR.oracle_cells(family, arrays, cfg["regions"]["cell"])
    case.centres = [int(v) for v in np.rint(np.argwhere(family.core).mean(0))]
    case.world = REP.world(case.centres, family.frame_affine)
    return case


def exposure_tables(sources, cfg_geometry, k1_record, training):
    """Replay K1/I12 draws once (CPU) and check each stage against its own record.

    Returns ``(statuses, k1_items, i12_items, ret_by_alias)``; export stems are used only to
    read K1's record and never leave this function.
    """
    ret, flags = {}, {}
    for alias, path in sorted(sources.items()):
        try:
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key].copy() for key in ("label", "pre_foreground")}
        except (OSError, KeyError, ValueError) as error:
            raise ValueError(f"{alias}: TRAIN source could not be read ({type(error).__name__})") from None
        ret[alias] = EX.ret_pixels(arrays, crop_mm=cfg_geometry["crop_mm"], out_px=cfg_geometry["out_px"])
        flags[alias] = SC.train_flag(arrays["label"])
    items, digest = EX.replay(EX.pools_of(ret))
    stems = {alias: Path(path).stem for alias, path in sources.items()}
    statuses = {"K1": EX.check_k1(items, k1_record.get("sampler_counts") or {}, stems),
                "I12": EX.check_i12(items[:EX.I12_DRAWS], digest, training, ret, flags)}
    del stems
    return statuses, items, items[:EX.I12_DRAWS], ret


def attach_exposure(case, statuses, k1_items, i12_items, ret_by_alias):
    ret_frame = [int(v) for v in (np.asarray(case.arrays["label"]) == SC.RET_ID).sum(axis=(1, 2))]
    case.exposure_rows = EX.slice_table(case.alias, k1_items, i12_items, statuses,
                                        ret_grid=ret_by_alias[case.alias], ret_frame=ret_frame,
                                        family=case.family, regions=case.full_regions)
    case.exposure_summary = {"in_F": EX.group_summary(case.exposure_rows, where="in_F"),
                             "in_PRE_core": EX.group_summary(case.exposure_rows, where="in_PRE_core"),
                             "in_family_slab": EX.group_summary(case.exposure_rows, where="in_family_slab")}


def bind_tv(read, parent_cfg, parent_identity, training):
    """The optional z-TV run (reference only): same parent identity, checkpoint and no training."""
    cfg, tv_cfg, identity, report = (read(name) for name in
                                     ("config.json", "tv_config.json", "identity.json", "report.json"))
    plain = {key: value for key, value in identity.items() if key != "identity_sha256"}
    if (identity.get("version") != "text3d-image-only-tv-v1" or cfg != parent_cfg or identity.get("config") != cfg
            or identity.get("tv_config") != tv_cfg or R._json_hash(plain) != identity.get("identity_sha256")
            or report.get("identity_sha256") != identity["identity_sha256"]
            or identity.get("parent", {}).get("identity_sha256") != parent_identity["identity_sha256"]
            or identity["parent"].get("checkpoint_sha256") != training["checkpoints"]["500"]["sha256"]
            or report.get("checkpoint_sha256") != identity["parent"]["checkpoint_sha256"]
            or report.get("training_updates") != 0 or tv_cfg.get("variants") != ["off", "on"]):
        raise ValueError("z-TV run binding differs from the parent I12 run")
    return {"identity_sha256": identity["identity_sha256"], "report": report}


def load_parent_units(case, report, fetch, seed, *, source="I12", variant=None):
    """Load saved parent units of one case into ``case.units[(source, scenario)]`` (errors as strings)."""
    rows = {(row.get("case"), row.get("scenario"), row.get("variant")): row
            for row in report.get("generation", []) if row.get("arm") == "I12"}
    for scenario in case.scenarios:
        key = (source, scenario)
        try:
            row = rows.get((case.alias, scenario, variant))
            if row is None:
                raise ValueError("unit is not recorded in the completed report")
            folder = PA.unit_folder(case.alias, scenario, seed, variant)
            local = None
            for name in PA.UNIT_FILES:
                local = fetch(folder / name).parent
            case.units[key] = PA.load_unit(local, case.family, row, source_sha256=case.source_sha256,
                                           command=case.commands[scenario], seed=seed)
        except (OSError, ValueError, KeyError, IndexError) as error:
            case.units[key] = f"{type(error).__name__}: {error}"[:300]


def run_d0a(case):
    """D0a: saved parent outputs against PRE on fixed regions; no model, VAE or POST validity."""
    case.results["D0a"] = {"rows": PA.d0a_rows(case, case.units), "replay": PA.replay_variability(case, case.units)}


def case_record(case):
    """Everything D0 knows about one case, without arrays or identifiers."""
    family = case.family
    units = {f"{source}/{scenario}": (value if isinstance(value, str) else
                                      {"status": "LOADED", "batch": value["batch"], "bindings": value["bindings"]})
             for (source, scenario), value in case.units.items()}
    return {"case": case.alias, "source_npz_sha256": case.source_sha256, "family_sha256": family.sha256(),
            "family_bindings": case.family_bindings, "declared_flag": case.declared_flag,
            "train_flag": case.train_flag, "commands": case.commands, "slab": [family.start, family.slices],
            "spacing_zyx_mm": family.spacing, "fill": case.fill_record, "regions": case.region_record,
            "region_labels_nifti": REGION_LABELS, "post_validity": case.post_validity,
            "train_observed": case.train_record, "sdf_difference_vs_DEPLOYED_ZERO": case.sdf_difference,
            "oracle": case.oracle_record, "exposure": case.exposure_summary, "parent_units": units,
            "replay_variability": case.results.get("D0a", {}).get("replay"),
            "figure_slices_zyx": case.centres, "figure_slices_RAS_mm": case.world,
            "figure_slice_rule": "rounded PRE-core centroid, fixed before any diagnostic output"}


def save_d0(state):
    folder, files = state.output / "d0", []
    rows, replay, slices = [], [], []
    for case in state.cases.values():
        base, affine = folder / case.alias, case.family.frame_affine
        files.append(_json(base / "case.json", case_record(case)))
        labels = np.zeros(case.family.core.shape, np.uint8)
        for name, value in REGION_LABELS.items():
            labels[case.full_regions[name]] = value
        files += _nifti(base / "regions.nii.gz", labels, affine, kind="label")
        files += _nifti(base / "post_valid.nii.gz", case.post_valid, affine, kind="label")
        files += _nifti(base / "oracle_inserted_support.nii.gz", case.inserted_support, affine, kind="label")
        if case.R_train is not None:
            files += _nifti(base / "R_train_observed.nii.gz", case.R_train, affine, kind="label")
        rows += case.results["D0a"]["rows"]
        replay += case.results["D0a"]["replay"]
        slices += case.exposure_rows
    files.append(_csv(folder / "d0a_rows.csv", rows))
    files.append(_csv(folder / "replay_variability.csv", replay))
    files.append(_csv(folder / "exposure_slices.csv", slices))
    files.append(_json(folder / "exposure.json", {"stages": state.exposure, "groups": list(EX.GROUPS),
                                                  "reading": "draws for the loss per stage; not lifetime exposure"}))
    return files


# ----------------------------------------------------------------------------------------- prepare (D0) ----

def _environment():
    import torch

    versions = {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__}
    for name in ("diffusers", "transformers", "scipy", "nibabel"):
        try:
            versions[name] = __import__(name).__version__
        except ImportError:
            versions[name] = None
    versions["matmul_allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
    versions["cudnn_allow_tf32"] = bool(torch.backends.cudnn.allow_tf32)
    versions["float32_matmul_precision"] = torch.get_float32_matmul_precision()
    return versions


def _identity(state, cfg, parent_identity, training, k1, bundle_sha256, tv_status):
    from .text3d_gpu_launch import _sha

    repo = state.repo
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    identity = {"version": VERSION, "config": cfg, "run_tag": state.run_tag,
                "parent": {"run_tag": state.parent_run_tag, "identity_sha256": parent_identity["identity_sha256"],
                           "checkpoint_sha256": training["checkpoints"]["500"]["sha256"],
                           "training_record_sha256": R._json_hash(training),
                           "training_precision": training.get("precision")},
                "k1": {"sha256": k1["sha256"], "lineage_sha256": k1["lineage_sha256"],
                       "role": "architecture dependency of the strict I12 load; not a substitute model"},
                "bundle_sha256": bundle_sha256,
                "source_exports": {alias: parent_identity["source_exports"][alias] for alias in cfg["cases"]},
                "tv_reference": tv_status,
                "code_sha256": {"rhuh_synthesis/" + name: _sha(repo / "rhuh_synthesis" / name) for name in CODE
                                if (repo / "rhuh_synthesis" / name).is_file()},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "hardware": state.hardware, "environment": state.environment,
                "precision": "fp32 inference in eval mode; the parent trained with "
                             f"{training.get('precision')} autocast",
                "training_updates_this_run": 0}
    identity["identity_sha256"] = R._json_hash(identity)
    return identity


def prepare_diagnostics(*, api, dataset_root, bundle_path, run_tag, parent_run_tag=None, tv_run_tag=None,
                        repo_root=".", parent_local_root="/content/text3d_image_only",
                        tv_local_root="/content/text3d_image_only_tv", local_root="/content/generator_diagnostics",
                        load_models=True, say=print):
    """D0: bind every input, run D0a on the CPU and show it, then load the models once.

    ``tv_run_tag=""`` skips the optional z-TV reference. ``load_models=False`` stops after D0a.
    """
    from .drive_api import DriveInventory, DriveRun
    from .text3d_gpu_data import load_bundle
    from .text3d_gpu_launch import _sha, check_k1, gpu_information, validate_run_tag
    from .text3d_image_only_tv_launch import _parent, _parent_file
    from .text3d_probe import load_config, training_sources

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    began = time.perf_counter()
    repo, dataset = Path(repo_root).resolve(), Path(dataset_root).resolve()
    cfg = load_diagnostics_config(repo)
    parent_run_tag = parent_run_tag or cfg["parent"]["run_tag"]
    if parent_run_tag != cfg["parent"]["run_tag"]:
        raise ValueError("PARENT_RUN_TAG differs from the registered diagnostic parent")
    tv_run_tag = cfg["parent"]["tv_run_tag"] if tv_run_tag is None else tv_run_tag
    for tag in (run_tag, parent_run_tag) + ((tv_run_tag,) if tv_run_tag else ()):
        validate_run_tag(tag)
    output = Path(local_root).resolve() / run_tag
    parent_local = Path(parent_local_root).resolve() / parent_run_tag
    k1_local = Path(parent_local_root).resolve() / "K1_read_only"
    tv_local = Path(tv_local_root).resolve() / tv_run_tag if tv_run_tag else None
    for other in (parent_local, k1_local, tv_local):
        if other is not None and (output == other or output.is_relative_to(other) or other.is_relative_to(output)):
            raise ValueError("Diagnostic output must be separate from the parent/K1/z-TV folders")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("RUN_TAG already has results; keep them and choose a new RUN_TAG")
    hardware = gpu_information() if load_models else {"device": "NOT_REQUESTED_CPU_ONLY"}
    inventory = DriveInventory(api)
    drives = {}

    def lazy(key, names, local):
        def get():
            if key not in drives:
                drives[key] = DriveRun.open(api, ("RHUH-GBM", "synthesis"), names, local,
                                            expect_in_base=("EXP-2026-001",), inventory=inventory)
            return drives[key]
        return get

    get_parent = lazy("parent", (*cfg["parent"]["drive_run"], parent_run_tag), parent_local)
    say(f"D0: binding parent {parent_run_tag} (config, identity, 500-update record, step-500 checkpoint hash)")
    parent_cfg, parent_identity, training, weights = _parent(parent_local, get_parent, repo)
    parent_report = json.loads(_parent_file(parent_local, "report.json", get_parent).read_text(encoding="utf-8"))
    if parent_report.get("identity_sha256") != parent_identity["identity_sha256"]:
        raise ValueError("Parent report/identity binding differs")
    recipe = check_recipe(cfg, parent_cfg, training)
    bundle = load_bundle(bundle_path)
    sources = training_sources(dataset, load_config(repo))
    if (len(sources) != 24 or set(sources) != set(bundle.metadata["source_exports"])
            or parent_identity["source_exports"] != bundle.metadata["source_exports"]
            or parent_identity["bundle_sha256"] != bundle.sha256 or not set(cfg["cases"]) <= set(sources)):
        raise ValueError("Parent I12, private bundle and frozen TRAIN cohort differ")
    for alias, path in sources.items():
        if not path.is_file() or _sha(path) != parent_identity["source_exports"][alias]["npz_sha256"]:
            raise ValueError(f"{alias}: TRAIN source differs from the parent I12 run")
    get_k1 = lazy("k1", (*cfg["parent"]["k1_drive_run"], parent_cfg["model"]["k1_tag"]), k1_local)
    k1_record = check_k1(json.loads(_parent_file(k1_local, "record.json", get_k1).read_text(encoding="utf-8")),
                         parent_cfg, bundle.metadata, dataset_root=dataset, repo_root=repo)
    k1_path = _parent_file(k1_local, k1_record["weights"]["file"], get_k1)
    k1 = {"path": k1_path, "sha256": k1_record["weights"]["sha256"], "lineage_sha256": k1_record["lineage_sha256"]}
    if (k1["sha256"] != parent_identity["k1_sha256"] or k1["lineage_sha256"] != parent_identity["k1_lineage_sha256"]
            or _sha(k1_path) != k1["sha256"]):
        raise ValueError("K1 lineage differs from the parent I12 run")
    tv, tv_status, get_tv = None, {"status": "NOT_REQUESTED"}, None
    if tv_run_tag:
        get_tv = lazy("tv", (*cfg["parent"]["tv_drive_run"], tv_run_tag), tv_local)
        try:
            tv = bind_tv(lambda name: json.loads(_parent_file(tv_local, name, get_tv).read_text(encoding="utf-8")),
                         parent_cfg, parent_identity, training)
            tv_status = {"status": "AVAILABLE", "run_tag": tv_run_tag, "identity_sha256": tv["identity_sha256"]}
        except (OSError, ValueError, KeyError) as error:
            tv_status = {"status": "UNAVAILABLE", "run_tag": tv_run_tag, "reason": f"{type(error).__name__}: {error}"}
            say("z-TV reference unavailable; the diagnostic continues without it: " + tv_status["reason"])
    drive = DriveRun.open(api, ("RHUH-GBM", "synthesis"), (*cfg["output"]["drive_run"], run_tag), output,
                          expect_in_base=("EXP-2026-001",), create=True, inventory=inventory)
    output.mkdir(parents=True, exist_ok=True)
    state = Diagnostics(cfg=cfg, parent_cfg=parent_cfg, run_tag=run_tag, parent_run_tag=parent_run_tag,
                        output=output, drive=drive, say=say, repo=repo, dataset=dataset, hardware=hardware,
                        environment=_environment(), training=training, weights=Path(weights), k1=k1,
                        k1_record=k1_record, tv_status=tv_status, recipe=recipe, cases={}, models=None, unet=None)
    state.identity = _identity(state, cfg, parent_identity, training, k1, bundle.sha256, tv_status)
    files = [_json(output / "config.json", cfg), _json(output / "identity.json", state.identity),
             _json(output / "parent_reference.json", {"identity": parent_identity, "training": training,
                                                      "recipe_checks": recipe, "tv": tv_status})]
    state.publish(files)
    say("D0: replaying K1 (20000) and I12 (first 10000) slice draws on the CPU")
    statuses, k1_items, i12_items, ret = exposure_tables(sources, parent_cfg["geometry"], k1_record, training)
    state.exposure = statuses
    say(f"Exposure K1: {statuses['K1']['status']} ({statuses['K1']['patients_matching']}/24 patients); "
        f"I12: {statuses['I12']['status']}")
    seed = parent_cfg["generation"]["seed"]
    fetch_parent = lambda relative: _parent_file(parent_local, relative, get_parent)
    fetch_tv = (lambda relative: _parent_file(tv_local, relative, get_tv)) if tv is not None else None
    for alias in cfg["cases"]:
        def work(alias=alias):
            say(f"D0 {alias}: family, regions, POST validity, TRAIN_OBSERVED SDF, oracle cells")
            arrays = load_source(sources[alias], alias, parent_identity["source_exports"][alias]["npz_sha256"])
            folder = Path("generation/I12") / alias
            for name in PA.FAMILY_FILES:
                fetch_parent(folder / name)
            case = build_case(alias, arrays, source_sha256=parent_identity["source_exports"][alias]["npz_sha256"],
                              parent_cfg=parent_cfg, cfg=cfg, anchor=bundle.anchors["cases"][alias],
                              family_folder=parent_local / folder)
            attach_exposure(case, statuses, k1_items, i12_items, ret)
            load_parent_units(case, parent_report, fetch_parent, seed)
            if fetch_tv is not None:
                for variant in ("off", "on"):
                    load_parent_units(case, tv["report"], fetch_tv, seed, source="TV_" + variant, variant=variant)
            run_d0a(case)
            state.cases[alias] = case
            state.status["D0"][alias] = {"status": "COMPLETE", "train_observed": case.train_status,
                                         "oracle": case.oracle_record["status"]}
            state.status["D0a"][alias] = {"status": "COMPLETE", "units": {
                f"{k[0]}/{k[1]}": "LOADED" if isinstance(v, dict) else "NA" for k, v in case.units.items()}}
        _guard(state, "D0", alias, work)
    if not state.cases:
        raise RuntimeError("No case passed D0; see failures/ for the tracebacks")
    files = save_d0(state)
    state.figures["D0a"] = REP.d0a_figures(state.cases.values(), output / "figures" / "d0a")
    state.publish(files + [Path(figure["path"]) for figure in state.figures["D0a"]])
    REP.show_d0a(state)
    state.timings["D0"] = time.perf_counter() - began
    if load_models:
        load_diagnostic_models(state)
    return state


# ------------------------------------------------------------------------------------------- GPU models ----

def load_diagnostic_models(state):
    """VAE/CLIP/schedulers once, the K1-built image-only UNet with the strict I12 step-500 load (fp32, eval)."""
    import torch

    from . import scaffold_conditioning_experiment as X
    from .text3d_gpu_launch import _sha, load_gpu_models
    from .text3d_image_only_model import convert_image_only
    from .text3d_image_only_run import ImageSampler

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    began = time.perf_counter()
    state.say(f"GPU: {state.hardware['device']}; loading VAE/CLIP and the saved I12 step-500 UNet (no training)")
    make_unet4, models = load_gpu_models(state.parent_cfg, state.k1_record, state.k1["path"], say=state.say)
    device = next(models["vae"].parameters()).device
    unet = X.build_unet(make_unet4, state.k1["path"], state.k1["sha256"], 12, device=device)
    conversion = convert_image_only(unet)
    checkpoint = state.training["checkpoints"]["500"]
    if _sha(state.weights) != checkpoint["sha256"]:
        raise ValueError("I12 step-500 weights differ from their recorded SHA256")
    unet.load_state_dict(torch.load(state.weights, map_location="cpu", weights_only=True), strict=True)
    unet.eval().requires_grad_(False)
    dtypes = sorted({str(parameter.dtype) for parameter in unet.parameters()})
    if dtypes != ["torch.float32"]:
        raise ValueError(f"fp32 inference expected, the UNet holds {dtypes}")
    ddim = torch.as_tensor(models["scheduler"].alphas_cumprod, dtype=torch.float64)
    ddpm = torch.as_tensor(models["noise_scheduler"].alphas_cumprod, dtype=torch.float64)
    batch = state.parent_cfg["generation"]["batch"]
    for case in state.cases.values():
        case.engine = ImageSampler(case.family, case.arrays, vae=models["vae"], encode_text=models["encode_text"],
                                   batch=batch)
        record = case.engine.input_record(case.family.latent["zero"], case.declared_flag,
                                          state.cfg["d3"]["seed"], state.cfg["d3"]["rho"])
        parent = case.units.get(("I12", "zero"))
        if isinstance(parent, dict):
            saved = parent.get("inputs")
            case.replay_inputs = {"this_runtime": record, "parent": saved,
                                  "equal": saved == record if saved is not None else None,
                                  "reading": "VAE encodes on another runtime/GPU need not be bit identical"}
        else:
            case.replay_inputs = {"this_runtime": record, "parent": None, "equal": None}
    state.models, state.unet = models, unet
    state.model_record = {"conversion": conversion, "dtypes": dtypes, "checkpoint_sha256": checkpoint["sha256"],
                          "strict_load": True, "eval": not unet.training,
                          "requires_grad": any(p.requires_grad for p in unet.parameters()),
                          "alphas_cumprod_ddim_equals_ddpm": bool(torch.equal(ddim, ddpm)),
                          "scheduler": type(models["scheduler"]).__name__,
                          "noise_scheduler": type(models["noise_scheduler"]).__name__,
                          "seconds": time.perf_counter() - began}
    state.publish([_json(state.output / "models.json", state.model_record)])
    state.say(f"Models ready in {state.model_record['seconds']:.0f}s; UNet fp32 eval, no gradients")
    return state


def _require_models(state):
    if state.unet is None or state.models is None:
        raise RuntimeError("Models are not loaded: run prepare_diagnostics(..., load_models=True) first")


# --------------------------------------------------------------------------------------------------- D1 ----

def run_representation_diagnostics(state):
    """D1: P1/V0/V1/F1/FV0 (+ VAE(PRE)) per case, and FV0 next to the D0a parent readouts (codec baseline)."""
    from . import generator_diagnostics_gpu as GPU

    _require_models(state)
    began = time.perf_counter()
    vae, batch = state.models["vae"], state.cfg["d1"]["batch"]
    for alias, case in state.cases.items():
        if _already(state, "D1", alias):
            continue
        reason = _blocked(state, "D1", alias, needs=("D0",))
        if reason:
            _mark_blocked(state, "D1", alias, reason)
            continue

        def work(case=case):
            frames, latents, record, rows = GPU.run_d1(case, vae, batch)
            codec = PA.codec_rows(case, frames)
            case.results["D1"] = {"frames": frames, "latents": latents, "record": record, "rows": rows,
                                  "codec_rows": codec}
            base = state.output / "d1" / case.alias
            files = [_json(base / "d1.json", record), _csv(base / "rows.csv", rows),
                     _csv(base / "codec_baseline_rows.csv", codec)]
            for name in ("P1", "V0", "V1", "F1", "FV0", "PRE_VAE"):
                files += _nifti(base / "nifti" / f"{name}.nii.gz", frames[name], case.family.frame_affine)
            figures = REP.d1_figures(case, frames, state.output / "figures" / "d1")
            state.figures.setdefault("D1", []).extend(figures)
            state.status["D1"][case.alias] = {"status": "COMPLETE", "rows": len(rows)}
            state.publish(files + [Path(figure["path"]) for figure in figures])
        _guard(state, "D1", alias, work)
    state.timings["D1"] = time.perf_counter() - began
    REP.show_phase(state, "D1")
    return state.status["D1"]


# --------------------------------------------------------------------------------------------------- D2 ----

def run_denoising_diagnostics(state):
    """D2: 3 timesteps x 3 noise seeds x CFG 1/7.5 one-step predictions per case on the V1 target."""
    import torch

    from . import generator_diagnostics_gpu as GPU
    from .pilot import release_maps_during_forward

    _require_models(state)
    began = time.perf_counter()
    vae, d2 = state.models["vae"], state.cfg["d2"]
    alphas = state.models["noise_scheduler"].alphas_cumprod
    for alias, case in state.cases.items():
        if _already(state, "D2", alias):
            continue
        reason = _blocked(state, "D2", alias, needs=("D0", "D1"))
        if not reason and case.train_sdf is None:
            reason = "TRAIN_OBSERVED SDF unavailable: " + case.train_status
        if reason:
            _mark_blocked(state, "D2", alias, reason)
            continue

        def work(case=case):
            d1 = case.results["D1"]
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            with release_maps_during_forward(state.unet):
                rows, image_rows, slice_rows, gallery, record = GPU.run_d2(
                    case, state.unet, vae, alphas, d2, d2["batch"], frames=d1["frames"], latents=d1["latents"],
                    say=state.say)
            record["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
            case.results["D2"] = {"rows": rows, "image_rows": image_rows, "slice_rows": slice_rows,
                                  "gallery": gallery, "record": record}
            base = state.output / "d2" / case.alias
            files = [_json(base / "d2.json", record), _csv(base / "conditions.csv", rows),
                     _csv(base / "images.csv", image_rows), _csv(base / "slices.csv", slice_rows)]
            for name, slab in gallery.items():
                files += _nifti(base / "nifti" / f"{name}.nii.gz", REP.frame_of(slab, case.family),
                                case.family.frame_affine)
            figures = REP.d2_figures(case, d1["frames"], gallery, d2, state.output / "figures" / "d2")
            state.figures.setdefault("D2", []).extend(figures)
            failed = record["failed"]
            state.status["D2"][case.alias] = {"status": "COMPLETE" if not failed else "COMPLETE_WITH_FAILURES",
                                              "attempted": record["attempted"], "complete": record["complete"],
                                              "failed": failed}
            if any("OutOfMemory" in failure.get("error", "") for failure in record["failures"]):
                state.blocked = f"OUT_OF_MEMORY_AT_BATCH_1 in D2/{case.alias}"
            first = record.get("first_forward_seconds")
            if first:
                steps = len(GPU.executed_timesteps(state.models["scheduler"], state.cfg["d3"]["num_inference_steps"],
                                                   state.cfg["d3"]["t_start"]))
                state.say(f"Rough D3 estimate for {case.alias}: 5 trajectories x {steps} steps x {first:.1f}s "
                          f"~ {5 * steps * first / 60:.0f} min plus decoding (estimate, not a promise)")
            state.publish(files + [Path(figure["path"]) for figure in figures])
        _guard(state, "D2", alias, work)
    state.timings["D2"] = time.perf_counter() - began
    REP.show_phase(state, "D2")
    return state.status["D2"]


# --------------------------------------------------------------------------------------------------- D3 ----

def _save_unit(base, name, unit, case):
    family, files = case.family, []
    folder = base / name
    raw = REP.frame_of(unit["raw"], family)
    composed = family.source.copy()
    composed[family.zs] = unit["composed"]
    files += _nifti(folder / "raw.nii.gz", raw, family.frame_affine)
    files += _nifti(folder / "composed.nii.gz", composed, family.frame_affine)
    arrays = {}
    if unit.get("latents") is not None:
        arrays["final_latents"] = np.asarray(unit["latents"], np.float32)
    for step, snap in unit.get("snapshots", {}).items():
        arrays[f"pred_original_step{step}"] = np.asarray(snap["pred_original"], np.float32)
        files += _nifti(folder / "snapshots" / f"step{step}_x0.nii.gz", REP.frame_of(snap["raw"], family),
                        family.frame_affine)
    if arrays:
        path = folder / "latents.npz"
        np.savez_compressed(path, **arrays)
        files.append(path)
    return files


def run_initialization_diagnostics(state):
    """D3: Q0, FILL vs ORACLE_INIT at CFG 1 and 7.5 (TRAIN_OBSERVED), and the DEPLOYED_ZERO replay."""
    import torch

    from . import generator_diagnostics_gpu as GPU
    from .pilot import release_maps_during_forward

    _require_models(state)
    began = time.perf_counter()
    d3 = state.cfg["d3"]
    for alias, case in state.cases.items():
        if _already(state, "D3", alias):
            continue
        reason = _blocked(state, "D3", alias, needs=("D0", "D1"))
        if reason:
            _mark_blocked(state, "D3", alias, reason)
            continue

        def work(case=case):
            d1 = case.results["D1"]
            parent = case.units.get(("I12", "zero"))
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            with release_maps_during_forward(state.unet):
                units, records, rows = GPU.run_d3_case(case, state.unet, state.models["vae"], state.models["scheduler"],
                                                       d3, frames=d1["frames"], latents=d1["latents"],
                                                       parent_unit=parent if isinstance(parent, dict) else None,
                                                       say=state.say)
            peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
            case.results["D3"] = {"units": units, "records": records, "rows": rows}
            base = state.output / "d3" / case.alias
            document = {"case": case.alias, "records": records, "peak_gib": peak,
                        "executed_timesteps": GPU.executed_timesteps(state.models["scheduler"],
                                                                     d3["num_inference_steps"], d3["t_start"]),
                        "oracle": case.oracle_record, "train_observed": case.train_record,
                        "replay_inputs": getattr(case, "replay_inputs", None),
                        "conditions": {"TRAIN_OBSERVED": "post-operative anchor SDF; TRAIN diagnostic, not PRE-only",
                                       "DEPLOYED_ZERO": "parent zero-displacement SDF from PRE (replay)"}}
            files = [_json(base / "d3.json", document), _csv(base / "rows.csv", rows)]
            for name, unit in units.items():
                if name in ("FV0", "V0"):
                    continue
                files += _save_unit(base, name, unit, case)
            figures = REP.d3_figures(case, units, d1["frames"], d3, state.output / "figures" / "d3")
            state.figures.setdefault("D3", []).extend(figures)
            statuses = {key: value.get("status") for key, value in records.items()}
            failed = [key for key, value in statuses.items() if value == "FAILED"]
            state.status["D3"][case.alias] = {"status": "COMPLETE" if not failed else "COMPLETE_WITH_FAILURES",
                                              "units": statuses}
            if any("OutOfMemory" in str(records[key].get("error", "")) for key in failed):
                state.blocked = f"OUT_OF_MEMORY_AT_BATCH_1 in D3/{case.alias}"
            state.publish(files + [Path(figure["path"]) for figure in figures])
        _guard(state, "D3", alias, work)
    state.timings["D3"] = time.perf_counter() - began
    REP.show_phase(state, "D3")
    return state.status["D3"]


# ------------------------------------------------------------------------------------------------ D4 ----

def summarize_diagnostics(state):
    """D4: fixed summary tables, run statuses and the standalone gallery; no automatic decision.

    A repeated call writes ``summary_2``, ``summary_3``, ...; earlier summaries are kept.
    """
    folder, number = state.output / "summary", 1
    while folder.exists():
        number += 1
        folder = state.output / f"summary_{number}"
    summary = REP.summary(state)
    files = [_json(folder / "summary.json", summary)]
    for name, rows in summary["tables"].items():
        files.append(_csv(folder / f"{name}.csv", rows))
    html_path = folder / "gallery.html"
    with html_path.open("x", encoding="utf-8") as stream:
        stream.write(REP.gallery_html(state, summary))
    files.append(html_path)
    state.summary = summary
    state.status["D4"]["all"] = {"status": "COMPLETE"}
    state.publish(files)
    return summary


def show_diagnostics(state):
    """Every figure and summary table, directly in the notebook (PNG first, HTML only as a copy)."""
    REP.show_all(state)


def finish_diagnostics(state):
    """Sync every remaining file, confirm Drive by MD5 and print where the outputs are."""
    from .text3d_gpu_launch import _sha

    hashes = {}
    for path in sorted(state.output.rglob("*")):
        if path.is_file() and path.name != "files_sha256.json":
            hashes[path.relative_to(state.output).as_posix()] = _sha(path)
    manifest = state.output / "files_sha256.json"
    if manifest.exists():
        manifest = state.output / f"files_sha256_{int(time.time())}.json"
    _json(manifest, hashes)
    state.publish()
    confirmed = state.drive.confirm() if state.drive is not None else False
    drive_path = "RHUH-GBM/synthesis/" + "/".join(state.cfg["output"]["drive_run"]) + "/" + state.run_tag
    state.say(f"Drive: {drive_path} (confirmed by MD5: {confirmed})")
    state.say(f"Local: {state.output}")
    state.say("NIfTI: d0/<ca>/regions.nii.gz, d1/<ca>/nifti/, d2/<ca>/nifti/, d3/<ca>/<unit>/; PNG: figures/; "
              "gallery: summary/gallery.html")
    return {"run_tag": state.run_tag, "drive_path": drive_path, "drive_confirmed": confirmed,
            "local_output": str(state.output), "status": state.status, "blocked": state.blocked,
            "files": len(hashes)}
