"""Generation-only z-TV comparison from a saved I12 checkpoint on Colab."""

import json
import os
import subprocess
import time
import traceback
from pathlib import Path

from .text3d_gpu_launch import (
    _sha,
    apply_command_texts,
    check_k1,
    gpu_information,
    load_gpu_models,
    validate_run_tag,
)
from .text3d_image_only_launch import _write, load_image_only_config
from .text3d_review import _json_hash

CONFIG = "configs/experiments/EXP-2026-014-A1-IMAGE-ONLY-TV.json"
VERSION = "text3d-image-only-tv-v1"


def load_tv_config(repo_root="."):
    """Read the registered single-strength comparison, not a tuning grid."""
    cfg = json.loads((Path(repo_root) / CONFIG).read_text(encoding="utf-8"))
    tv = cfg["tv"]
    if (cfg["version"] != VERSION or cfg["scope"] != "PAIRED_INFERENCE_ONLY_NO_RETRAIN"
            or cfg["variants"] != ["off", "on"] or cfg["checkpoint_step"] != "500"
            or {key: tv[key] for key in ("lam", "h0_mm", "dz_mm", "erode_mm", "cell")} != {
                "lam": .025, "h0_mm": 1., "dz_mm": 1., "erode_mm": 1., "cell": 8}
            or tv["solver"] != {"tau": .24, "sigma": .24, "theta": 1.,
                                 "max_iterations": 1000, "tolerance": .0001}
            or tv["scale"] != {"cohort": "24_frozen_RHUH_TRAIN_PRE_only", "max_cells": 4096,
                                "seed": 20261203, "floor": .001, "iqr_to_sd": 1.349}
            or tv["support"] != "scenario_R_valid_intersect_PRE_support_coverage_and_weight_one"
            or cfg["review"] != {"min_voxels": 500, "max_missing_coverage": .05,
                                  "outside_composed_max": 1e-6, "clinical_promotion": False}):
        raise ValueError("z-TV config differs from the registered OFF/ON comparison")
    return cfg


def _parent_file(local, relative, get_drive):
    """Use an existing local artifact first; open/list Drive only when needed."""
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Parent artifact must stay inside the I12 run")
    path = local / relative
    return path if path.is_file() else get_drive().fetch(relative.as_posix())


def _parent(local, get_drive, repo):
    from .cavity_targets import text_config_for

    read = lambda name: json.loads(_parent_file(local, name, get_drive).read_text(encoding="utf-8"))
    cfg, identity = read("config.json"), read("identity.json")
    if (identity.get("version") != "text3d-image-only-v1" or identity.get("config") != cfg
            or identity.get("identity_sha256") != _json_hash({
                key: value for key, value in identity.items() if key != "identity_sha256"})):
        raise ValueError("Parent I12 config/identity binding differs")
    expected = apply_command_texts(load_image_only_config(repo), cfg["generation"]["command_text"])
    e1 = json.loads((repo / "configs/experiments/EXP-2026-001.json").read_text(encoding="utf-8"))
    e10 = json.loads((repo / "configs/experiments/EXP-2026-010.json").read_text(encoding="utf-8"))
    expected["text_config"] = text_config_for(e1["text"], e10["text_class_names"])
    if cfg != expected:
        raise ValueError("Parent I12 is not the frozen image-only recipe")
    training = read("train/I12/training.json")
    if (training.get("version") != "text3d-image-only-v1" or training.get("status") != "COMPLETE"
            or training.get("arm") != "I12" or training.get("updates") != 500
            or training.get("mask_rows") != 0 or training.get("image_loss_coefficient") != .5
            or training.get("draws") != 10000 or not training.get("frozen_sampler_replay_match")):
        raise ValueError("A completed 500-update image-only I12 training record is required")
    checkpoint = training["checkpoints"]["500"]
    if checkpoint != read("train/I12/weights500.json") or checkpoint.get("step") != 500:
        raise ValueError("Parent I12 step500 manifest differs from training record")
    name = checkpoint["path"]
    if Path(name).name != name or not name.endswith(".pt"):
        raise ValueError("I12 checkpoint must be a filename inside train/I12")
    weights = _parent_file(local, "train/I12/" + name, get_drive)
    if _sha(weights) != checkpoint["sha256"]:
        raise ValueError("Parent I12 weights do not match their saved SHA256")
    return cfg, identity, training, weights


def _identity(repo, cfg, tv_cfg, parent, training, run_tag, hardware):
    names = ("text3d_image_only_tv_launch.py", "text3d_image_only_tv.py",
             "text3d_image_only_tv_review.py", "text3d_image_only_model.py", "text3d_image_only_run.py",
             "text3d_image_only_review.py", "z_regularization.py", "z_consistency.py", "sampling.py",
             "model.py", "text3d_geometry.py", "text3d_scenarios.py", "working_grid.py")
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    identity = {"version": VERSION, "config": cfg, "tv_config": tv_cfg,
                "source_exports": parent["source_exports"], "bundle_sha256": parent["bundle_sha256"],
                "parent": {"run_tag": run_tag, "identity_sha256": parent["identity_sha256"],
                           "checkpoint_sha256": training["checkpoints"]["500"]["sha256"],
                           "training_record_sha256": _json_hash(training)},
                "code_sha256": {"rhuh_synthesis/" + name: _sha(repo / "rhuh_synthesis" / name) for name in names},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "hardware": hardware, "training_updates_this_run": 0}
    identity["identity_sha256"] = _json_hash(identity)
    return identity


def launch_colab_image_only_tv(*, api, dataset_root, bundle_path, parent_run_tag, run_tag,
                               repo_root=".", parent_local_root="/content/text3d_image_only",
                               local_root="/content/text3d_image_only_tv", say=print):
    """Load saved I12 weights, encode TRAIN PRE for scale, sample OFF/ON, then review.

    No optimizer, training loop or POST feature cache is constructed. Existing
    parent artifacts stay read-only; new comparison artifacts use another run.
    """
    from .drive_api import DriveInventory, DriveRun
    from .text3d_gpu_data import load_bundle
    from .text3d_image_only_tv import run_image_only_tv
    from .text3d_probe import load_config, training_sources

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    validate_run_tag(parent_run_tag)
    validate_run_tag(run_tag)
    repo, dataset = Path(repo_root).resolve(), Path(dataset_root).resolve()
    local = Path(parent_local_root).resolve() / parent_run_tag
    output = Path(local_root).resolve() / run_tag
    if output == local or output.is_relative_to(local) or local.is_relative_to(output):
        raise ValueError("Comparison output must be separate from the parent I12 run")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("TV_RUN_TAG already has results; choose a new tag, keep RUN_TAG for the parent")
    tv_cfg, hardware = load_tv_config(repo), gpu_information()
    inventory, parent_drive = DriveInventory(api), None

    def get_parent_drive():
        nonlocal parent_drive
        if parent_drive is None:
            parent_drive = DriveRun.open(api, ("RHUH-GBM", "synthesis"),
                                         ("EXP-2026-014", "image_only", parent_run_tag), local,
                                         expect_in_base=("EXP-2026-001",), inventory=inventory)
        return parent_drive

    cfg, parent, training, weights = _parent(local, get_parent_drive, repo)
    bundle = load_bundle(bundle_path)
    sources = training_sources(dataset, load_config(repo))
    if (len(sources) != 24 or set(sources) != set(bundle.metadata["source_exports"])
            or parent["source_exports"] != bundle.metadata["source_exports"]
            or parent["bundle_sha256"] != bundle.sha256):
        raise ValueError("Parent I12, private bundle and frozen TRAIN cohort differ")
    for alias, path in sources.items():
        if not path.is_file() or _sha(path) != parent["source_exports"][alias]["npz_sha256"]:
            raise ValueError(f"{alias}: TRAIN source differs from the parent I12 run")
    k1_local = Path(parent_local_root).resolve() / "K1_read_only"
    k1_drive = None

    def get_k1_drive():
        nonlocal k1_drive
        if k1_drive is None:
            k1_drive = DriveRun.open(api, ("RHUH-GBM", "synthesis"),
                                     ("EXP-2026-010", "train", cfg["model"]["k1_tag"]), k1_local,
                                     expect_in_base=("EXP-2026-001",), inventory=inventory)
        return k1_drive

    record = check_k1(json.loads(_parent_file(k1_local, "record.json", get_k1_drive).read_text(encoding="utf-8")),
                      cfg, bundle.metadata, dataset_root=dataset, repo_root=repo)
    k1_path = _parent_file(k1_local, record["weights"]["file"], get_k1_drive)
    k1 = {"path": k1_path, "sha256": record["weights"]["sha256"], "lineage_sha256": record["lineage_sha256"]}
    if (k1["sha256"] != parent["k1_sha256"] or k1["lineage_sha256"] != parent["k1_lineage_sha256"]
            or _sha(k1_path) != k1["sha256"]):
        raise ValueError("K1 lineage differs from parent I12")
    drive = DriveRun.open(api, ("RHUH-GBM", "synthesis"), ("EXP-2026-014", "image_only_ztv", run_tag),
                          output, expect_in_base=("EXP-2026-001",), create=True, inventory=inventory)
    output.mkdir(parents=True, exist_ok=True)
    identity = _identity(repo, cfg, tv_cfg, parent, training, parent_run_tag, hardware)
    for name, value in (("config.json", cfg), ("tv_config.json", tv_cfg), ("identity.json", identity),
                        ("parent_reference.json", {"identity": parent, "training": training})):
        _write(output / name, value)

    def publish(paths=None):
        status = drive.sync(paths=paths)
        say(f"Drive: {status['uploaded']} uploaded, {status['kept']} kept, {len(status['failed'])} pending")
        return status

    started = time.perf_counter()
    try:
        import torch

        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        say(f"GPU: {hardware['device']}; saved I12 step500, OFF/ON z-TV; no retraining")
        make_unet4, models = load_gpu_models(cfg, record, k1_path, say=say)
        report = run_image_only_tv(cfg=cfg, tv_cfg=tv_cfg, parent_training=training, weight_path=weights,
                                   k1=k1, models=models, make_unet4=make_unet4, sources=sources,
                                   output_dir=output, parent_identity=parent, publish=publish, say=say)
        report["identity_sha256"] = identity["identity_sha256"]
        _write(output / "report.json", report)
        # POST access is confined to CPU review after all PRE-only generation.
        from .text3d_image_only_tv_review import review_image_only_tv

        review = review_image_only_tv(output, dataset, repo_root=repo, say=say)
        _write(output / "review_summary.json", review)
        publish()
        confirmed = drive.confirm()
        summary = {"run_tag": run_tag, "parent_run_tag": parent_run_tag, "training_updates": 0,
                   "local_output": str(output), "report": report, "review": review,
                   "drive_confirmed": confirmed, "seconds": time.perf_counter() - started}
        say(f"I12 z-TV comparison finished; Drive confirmed={confirmed}")
        return summary
    except Exception:
        (output / "launcher_failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        publish()
        raise
