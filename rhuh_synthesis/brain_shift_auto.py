"""Bounded automatic T12 investigation, separate from all generator code."""

import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from .brain_shift_audit import _checked, _hemisphere_readouts, robust_image
from .brain_shift_controls import (
    crop_control_source,
    focused_hole_anchors,
    make_control,
    score_control,
)
from .brain_shift_matches import analyze_matches
from .brain_shift_source import load_inputs
from .manifest import canonical_json, file_sha256, write_once_json

CONFIG = "configs/experiments/EXP-2026-014-A1-SHIFT-AUTO.json"


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hash(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _identity(repo, cfg, source, parent):
    names = ["brain_shift_auto.py", "brain_shift_controls.py", "brain_shift_features.py",
             "brain_shift_matches.py", "brain_shift_source.py", "brain_shift_audit.py",
             "core_signal.py", "geometry.py", "manifest.py"]
    code = {f"rhuh_synthesis/{name}": hashlib.sha256(
        (repo / "rhuh_synthesis" / name).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            for name in names}
    return {"config_sha256": _hash(cfg), "code_hashes_UTF8_LF": code,
            "parent_config_sha256": _hash(parent),
            "source_sha256": _hash(source), "case": cfg["target"], "experiment": cfg["experiment"]}


def _coverage(record, pre_label):
    distance = ndimage.distance_transform_edt(~np.isin(pre_label, (1, 3)))
    result = {}
    for low, high in ((0, 10), (10, 20), (20, 30), (30, float("inf"))):
        attempts = [a for a in record["attempts"] if low < distance[tuple(a["p_zyx"])] <= high]
        accepted = {tuple(r["p_zyx"]) for r in record["rows"]}
        result[f"({low},{high}]mm"] = {"attempted": len(attempts),
            "accepted": sum(tuple(a["p_zyx"]) in accepted for a in attempts)}
    return result


def _agreement(first, second):
    a = {tuple(r["p_zyx"]): r for r in first["rows"]}
    b = {tuple(r["p_zyx"]): r for r in second["rows"]}
    keys = sorted(a.keys() & b.keys())
    results = {}
    for group in ("all", "near", "far"):
        values = [np.linalg.norm(np.asarray(a[k]["q_ras_mm"]) - b[k]["q_ras_mm"])
                  for k in keys if group == "all" or a[k]["region"] == group]
        results[group] = {"common_accepted": len(values),
                          "median_target_disagreement_mm": float(np.median(values)) if values else None,
                          "p90_target_disagreement_mm": float(np.percentile(values, 90)) if values else None,
                          "fraction_within_2mm": float(np.mean(np.asarray(values) <= 2)) if values else None}
    return results


def run_automatic_shift_check(*, dataset_root, output_dir, repo_root, config_path=CONFIG, say=print):
    """Run controls and a frozen real-data panel on one accepted training case.

    Replays verify identities and saved JSON hashes, never overwrite records.
    Native candidate investigation is a separate unit because its provenance is
    unresolved and its coordinate frame differs from the historical export.
    """
    from .brain_shift_features import match_points_features

    repo, root = Path(repo_root).resolve(), Path(output_dir).resolve()
    config_path = Path(config_path)
    cfg = _json(config_path if config_path.is_absolute() else repo / config_path)
    parent = _json(repo / cfg["parent_config"])
    if cfg["status"] != "frozen_diagnostic" or cfg["target"] != "T12":
        raise ValueError("Only the frozen authorized T12 diagnostic may execute")
    arrays, sequences, source = load_inputs(dataset_root, parent)
    identity = _identity(repo, cfg, source, parent)
    root.mkdir(parents=True, exist_ok=True)
    write_once_json(root / "identity.json", identity)
    write_once_json(root / "config.json", cfg)
    write_once_json(root / "parent_config.json", parent)
    write_once_json(root / "source_private.json", source)
    report_path = root / "automatic_report.json"
    if report_path.exists():
        report = _checked(report_path)
        for name, expected in report["files"].items():
            if file_sha256(root / name) != expected:
                raise ValueError("Saved automatic unit changed")
        return report
    began = time.perf_counter()
    spent, files, controls, variants = 0.0, {"parent_config.json": file_sha256(root / "parent_config.json")}, {}, {}

    def match(name, pre, post, pre_valid, post_valid, pre_label, post_label, affine,
              method, settings, anchors=None):
        nonlocal spent
        path = root / "automatic_units" / f"{name}.json"
        if path.exists():
            unit = _checked(path)
            if unit["identity"] != identity:
                raise ValueError("Completed unit identity changed")
            files[path.relative_to(root).as_posix()] = file_sha256(path)
            spent += unit["elapsed_seconds"]
            return unit
        remaining = cfg["budget_seconds"] - spent
        if remaining <= 0:
            raise TimeoutError("Automatic matching budget exhausted; saved units retained")
        say(f"{name}: {method}, CPU")
        start = time.perf_counter()
        record = match_points_features(pre, post, pre_valid, post_valid, pre_label, post_label,
            affine, dict(settings, budget_seconds=remaining), method=method, anchors_zyx=anchors)
        unit = {"identity": identity, "name": name, "method": method, "record": record,
                "elapsed_seconds": time.perf_counter() - start}
        spent += unit["elapsed_seconds"]
        # The caller adds scoring/analysis before writing the immutable unit.
        return unit

    def save(name, unit):
        path = root / "automatic_units" / f"{name}.json"
        write_once_json(path, unit)
        files[path.relative_to(root).as_posix()] = file_sha256(path)

    pre_raw, pre_fg = sequences["pre"]["t1ce"]
    pre_norm, _ = robust_image(pre_raw, pre_fg)
    crop, valid, labels, affine, low = crop_control_source(pre_norm, pre_fg, arrays["pre_label"],
        arrays["frame_affine"], cfg["controls"]["crop_voxels"])
    controls_meta = {"crop_origin_in_frame_zyx": low.tolist(), "shape_zyx": list(crop.shape),
                     "affine_xyz_to_ras_mm": affine.tolist(), "source": "T12 preoperative only"}
    for name in cfg["controls"]["names"]:
        control = make_control(crop, valid, labels, affine, cfg["controls"], cfg["matching"], name)
        for method in cfg["controls"]["methods"]:
            tag = f"control_{name}_{method}7"
            anchors = None
            if name == "missing_tissue" and cfg["controls"].get("focus_hole_anchors", False):
                baseline = _checked(root / "automatic_units" / f"control_identity_{method}7.json")
                anchors = focused_hole_anchors(crop, valid, labels, control, cfg["matching"],
                                               method, baseline["record"]["attempts"])
            unit = match(tag, crop, control["target"], valid, control["valid"], labels,
                control["label"], affine, method, cfg["matching"], anchors)
            if "score" not in unit:
                halo = cfg["matching"]["descriptor_halo_voxels"] if method == "descriptor" else 0
                radius = cfg["matching"]["patch_voxels"] // 2 + halo
                unit["score"] = score_control(unit["record"], control, affine, cfg["controls"], radius)
                unit["control"] = control["metadata"]
            save(tag, unit)
            controls[tag] = {"score": unit["score"], "counts": unit["record"]["counts"],
                             "status": unit["record"]["status"], "elapsed_seconds": unit["elapsed_seconds"]}
            say(f"{tag}: {unit['score']['engineering_gate']}; error {unit['score']['all']}")
    primary_anchors = None
    for panel in cfg["real_panel"]:
        tag, channel, method = panel["name"], panel["channel"], panel["method"]
        settings = dict(cfg["matching"], patch_voxels=panel["patch_voxels"])
        pre, vpre = sequences["pre"][channel]
        post, vpost = sequences["post"][channel]
        vpost = vpost & arrays["post_support"]
        pre, pre_scale = robust_image(pre, vpre)
        post, post_scale = robust_image(post, vpost)
        unit = match(tag, pre, post, vpre, vpost, arrays["pre_label"], arrays["label"],
            arrays["frame_affine"], method, settings, primary_anchors)
        if primary_anchors is None:
            primary_anchors = [a["p_zyx"] for a in unit["record"]["attempts"]]
        if "analysis" not in unit:
            unit["analysis"] = analyze_matches(unit["record"], parent["fit"])
            _hemisphere_readouts(unit["analysis"], arrays)
            unit["distance_coverage"] = _coverage(unit["record"], arrays["pre_label"])
            unit["normalization"] = {"pre": pre_scale, "post": post_scale}
            unit["calibration"] = "PRIMARY_INSTRUMENT" if panel["patch_voxels"] == 7 else "UNCALIBRATED_SCALE_SENSITIVITY"
        save(tag, unit)
        variants[tag] = unit
        say(f"{tag}: {unit['record']['status']}; {len(unit['record']['rows'])} accepted")
    agreements = {name: _agreement(variants["t1ce_ncc7"]["record"], unit["record"])
                  for name, unit in variants.items() if name != "t1ce_ncc7"}
    instrument_gates = {method: all(unit["score"]["engineering_gate"] == "PASS"
        for name, unit in controls.items() if name.endswith(f"_{method}7")) for method in cfg["controls"]["methods"]}
    summary = {name: {key: unit[key] for key in ("analysis", "distance_coverage", "normalization", "calibration", "elapsed_seconds")}
               for name, unit in variants.items()}
    # Correspondence rows are stored once in units, not duplicated in report.
    for unit in summary.values():
        unit["analysis"] = {k: v for k, v in unit["analysis"].items() if k != "rows"}
    try:
        sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except subprocess.CalledProcessError:
        sha = None
    report = {"experiment": cfg["experiment"], "case": "T12", "patients": 1, "identity": identity,
              "status": "AUTOMATIC_EXPLORATORY_NOT_BRAIN_SHIFT_GROUND_TRUTH", "control_source": controls_meta,
              "controls": controls, "instrument_gates": instrument_gates, "real_variants": summary,
              "same_anchor_agreement": agreements, "matching_seconds": spent,
              "elapsed_including_io_seconds": time.perf_counter() - began, "files": files,
              "environment": {"python": platform.python_version(), "numpy": np.__version__, "git_sha": sha},
              "limitations": ["No expert anatomical landmarks or full cavity ground truth",
                  "Methods share images; their agreement is not independent clinical confirmation",
                  "Accepted peaks are integer voxels; sub-voxel fitted residuals are arithmetic",
                  "Missing/nonmatching tissue and selection bias remain",
                  "Native candidate lineage and MRI distortion need separate evidence",
                  "One patient, no patient-level CI or collapse-distribution estimate"],
              "training_changed": False, "D3_unlocked": False}
    write_once_json(report_path, report)
    return report
