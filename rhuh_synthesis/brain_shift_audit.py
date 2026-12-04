"""Read-only, train-only local correspondence diagnostic for EXP-014-A1-SHIFT."""

import copy
import csv
import hashlib
import io
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

from .manifest import canonical_json, file_sha256, write_once_json
from .scaffold_conditioning_io import write_checked_nifti

CONFIG = "configs/experiments/EXP-2026-014-A1-SHIFT.json"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hash(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _checked(path):
    text = path.read_text(encoding="utf-8")
    actual = hashlib.sha256(text.encode("utf-8")).hexdigest()
    expected = path.with_name(path.name + ".sha256").read_text(encoding="utf-8").split()[0]
    if actual != expected:
        raise ValueError(f"Completed diagnostic JSON differs: {path.name}")
    return json.loads(text)


def robust_image(image, valid):
    """Invertible robust scale for patch texture filtering; values are not clipped."""
    image, valid = np.asarray(image, np.float32), np.asarray(valid, bool)
    if image.shape != valid.shape or not valid.any() or not np.isfinite(image).all():
        raise ValueError("Finite MRI and nonempty same-grid support are required")
    values = image[valid]
    offset = float(np.median(values))
    scale = 1.4826 * float(np.median(np.abs(values - offset)))
    if not scale > 0:
        raise ValueError("MRI foreground has no robust intensity spread")
    result = (image - offset) / scale
    return result, {"offset": offset, "scale": scale, "valid_voxels": int(valid.sum()), "clipped": False}


def _code_identity(repo):
    names = ("brain_shift_audit.py", "brain_shift_source.py", "brain_shift_matches.py", "brain_shift_figures.py",
             "geometry.py", "core_signal.py", "scaffold_conditioning_io.py", "manifest.py")
    paths = [Path("rhuh_synthesis") / name for name in names]
    paths += [Path("rhuh_qc") / name for name in ("nifti.py", "intensity.py")]
    return {p.as_posix(): hashlib.sha256((repo / p).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            for p in paths}


def _export_sources(root, arrays, sequences):
    affine = np.asarray(arrays["frame_affine"], float)
    files = {}
    for role, modalities in sequences.items():
        for name, (image, _) in modalities.items():
            path = root / "source_in_frame" / f"{role}_{name}.nii.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            files[path.relative_to(root).as_posix()] = write_checked_nifti(path, image, affine, np.float32)
    for name in ("pre_label", "label", "pre_foreground", "post_foreground", "post_support"):
        path = root / "source_in_frame" / f"{name}.nii.gz"
        files[path.relative_to(root).as_posix()] = write_checked_nifti(path, arrays[name], affine, np.uint8)
    return files


def _verify_files(root, files):
    for name, expected in files.items():
        if file_sha256(root / name) != expected:
            raise ValueError(f"Completed diagnostic artifact differs: {name}")


def _hemisphere_readouts(analysis, arrays):
    affine = np.asarray(arrays["frame_affine"], float)
    valid = np.asarray(arrays["pre_foreground"], bool)
    right_mm = affine[0, 0] * np.nonzero(valid)[2] + affine[0, 3]
    midline = float(np.median(right_mm))
    groups = {}

    def summary(vectors):
        if not vectors:
            return {"n": 0, "median_mm": None, "p90_mm": None, "median_ras_mm": None}
        vectors = np.asarray(vectors, float)
        lengths = np.linalg.norm(vectors, axis=1)
        return {"n": len(vectors), "median_mm": float(np.median(lengths)),
                "p90_mm": float(np.percentile(lengths, 90)), "median_ras_mm": np.median(vectors, axis=0).tolist()}

    for row in analysis["rows"]:
        row["hemisphere"] = "right" if row["p_ras_mm"][0] >= midline else "left"
    for region in ("near", "far_fit", "far_heldout"):
        groups[region] = {}
        for hemisphere in ("left", "right"):
            rows = [row for row in analysis["rows"] if row["hemisphere"] == hemisphere and
                    (row["region"] == "near" if region == "near" else
                     row["region"] == "far" and row["fit_block"] == (region == "far_fit"))]
            raw = [np.asarray(row["q_ras_mm"]) - row["p_ras_mm"] for row in rows]
            item = {"raw": summary(raw)}
            for kind in ("rigid", "affine"):
                key = f"{kind}_residual_ras_mm"
                vectors = [row[key] for row in rows if key in row]
                item[kind] = summary(vectors)
            groups[region][hemisphere] = item
    analysis["hemispheres"] = {"approximate_midline_R_mm": midline, "groups": groups,
                                "rule": "median R of source pre_foreground; not an expert midsagittal plane"}
    core_index = np.argwhere(np.isin(arrays["pre_label"], (1, 3))).mean(axis=0)
    core_ras = affine[:3, :3] @ core_index[::-1] + affine[:3, 3]
    for kind in ("rigid", "affine"):
        if analysis[kind] is not None:
            matrix = np.asarray(analysis[kind]["matrix_pre_ras_to_post_ras"])
            analysis[kind]["correction_at_pre_core_centroid_ras_mm"] = (
                matrix[:3, :3] @ core_ras + matrix[:3, 3] - core_ras).tolist()
            analysis[kind]["frame_note"] = "Residual mapping between points in the shared PRE frame; not native-post mapping"


def _variant(root, name, arrays, sequences, cfg, overrides, channel, identity, remaining, say):
    from .brain_shift_matches import analyze_matches, match_points

    settings = dict(cfg["matching"], **overrides)
    key = {"identity": identity, "matching": settings, "channel": channel, "fit": cfg["fit"]}
    path = root / "units" / f"{name}.json"
    if path.exists():
        saved = _checked(path)
        if saved["inputs"] != key:
            raise ValueError("Completed diagnostic inputs changed; choose a new run ID")
        return saved
    if remaining <= 0:
        return {"status": "BUDGET_REVIEW", "name": name, "seconds": 0, "channel": channel}
    pre, pre_fg = sequences["pre"][channel]
    post, post_fg = sequences["post"][channel]
    pre, pre_norm = robust_image(pre, pre_fg)
    post, post_norm = robust_image(post, post_fg & arrays["post_support"])
    began = time.perf_counter()
    say(f"{name}: 3D {channel} correspondences on intact support")
    runtime_settings = dict(settings, budget_seconds=remaining)
    matches = match_points(pre, post, pre_fg, post_fg & arrays["post_support"],
                           arrays["pre_label"], arrays["label"], arrays["frame_affine"], runtime_settings)
    analysis = analyze_matches(matches, cfg["fit"])
    _hemisphere_readouts(analysis, arrays)
    status = matches["status"] if matches["status"] == "BUDGET_REVIEW" else analysis["status"]
    result = {"status": status, "name": name, "inputs": key, "channel": channel,
              "normalization": {"pre": pre_norm, "post": post_norm},
              "matching": matches, "analysis": analysis, "seconds": time.perf_counter() - began}
    write_once_json(path, result)
    say(f"{name}: {result['status']}, {len(matches['rows'])} accepted correspondences")
    return result


def _csv(root, variants):
    columns = ("variant", "point", "region", "fit_block", "ncc", "gap", "reverse_mm",
               "p_R_mm", "p_A_mm", "p_S_mm", "q_R_mm", "q_A_mm", "q_S_mm",
               "residual_R_mm", "residual_A_mm", "residual_S_mm")
    path = root / "correspondences.csv"
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for name, variant in variants.items():
        for i, row in enumerate(variant.get("analysis", {}).get("rows", [])):
            flat = {key: row.get(key) for key in ("region", "fit_block", "ncc", "gap", "reverse_mm")}
            flat.update(variant=name, point=i)
            for prefix, key in (("p", "p_ras_mm"), ("q", "q_ras_mm"), ("residual", "residual_rigid_ras_mm")):
                values = row.get(key)
                for axis, value in zip("RAS", values if values is not None else (None, None, None)):
                    flat[f"{prefix}_{axis}_mm"] = value
            writer.writerow(flat)
    payload = stream.getvalue().encode("utf-8")
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Completed diagnostic CSV differs")
    else:
        partial = path.with_name(path.name + ".partial")
        partial.write_bytes(payload)
        partial.replace(path)
    return path


def run_brain_shift_check(*, dataset_root, output_dir, repo_root, config_path=CONFIG, say=print):
    """Investigate one training patient without replacing any registration or labels."""
    from .brain_shift_figures import render_audit
    from .brain_shift_source import load_inputs, surface_summary

    repo, root = Path(repo_root).resolve(), Path(output_dir).resolve()
    config_path = Path(config_path)
    cfg = _read(config_path if config_path.is_absolute() else repo / config_path)
    if cfg["status"] != "frozen_diagnostic":
        raise ValueError("The diagnostic config must be frozen before execution")
    code = _code_identity(repo)
    arrays, sequences, provenance = load_inputs(dataset_root, cfg)
    identity = {"config_sha256": _hash(cfg), "code_hashes_UTF8_LF": code,
                "source_sha256": _hash(provenance), "experiment": cfg["experiment"]}
    root.mkdir(parents=True, exist_ok=True)
    write_once_json(root / "identity.json", identity)
    write_once_json(root / "config.json", cfg)
    write_once_json(root / "source_private.json", provenance)
    completed = root / "report.json"
    if completed.exists():
        report = _checked(completed)
        _verify_files(root, report["files"])
        return report
    source_files = _export_sources(root, arrays, sequences)
    surface = surface_summary(arrays, cfg)
    primary = _variant(root, "primary_t1ce", arrays, sequences, cfg, {}, "t1ce", identity,
                       cfg["budget_seconds"], say)
    variants = {"primary_t1ce": primary}
    spent = primary["seconds"]
    for sensitivity in cfg["sensitivities"]:
        local = copy.deepcopy(sensitivity)
        name = local.pop("name")
        result = _variant(root, name, arrays, sequences, cfg, local, "t1ce", identity,
                          cfg["budget_seconds"] - spent, say)
        variants[name] = result
        spent += result["seconds"]
    if cfg.get("secondary_channel"):
        name = f"secondary_{cfg['secondary_channel']}"
        result = _variant(root, name, arrays, sequences, cfg, {}, cfg["secondary_channel"], identity,
                          cfg["budget_seconds"] - spent, say)
        variants[name] = result
        spent += result["seconds"]
    report = {"experiment": cfg["experiment"], "case": cfg["target"], "patients": 1,
              "status": "EXPLORATORY_NOT_CLINICALLY_VALIDATED", "identity": identity,
              "primary": primary, "sensitivities": {name: row for name, row in variants.items()
                                                     if name != "primary_t1ce"},
              "surface_proxy": surface, "matching_seconds": spent,
              "limitations": ["Correspondences are automatic image matches, not expert anatomical landmarks",
                              "No ground-truth brain shift, cavity or necrosis annotation is available",
                              "Foreground is background-derived support, not an expert cortical segmentation",
                              "Postoperative material loss and contrast change can confound patch matches",
                              "One patient: no patch-based patient confidence interval or generalization claim",
                              "Distributed-to-native preprocessing transformations remain unavailable",
                              "Spatial fit/held-out blocks are distinct but patches may overlap at their boundaries",
                              "Voxel-centre matching has 1 mm nominal quantization on this grid"],
              "training_changed": False, "D3_unlocked": False}
    figures = render_audit(root, arrays, sequences, report, cfg)
    table = _csv(root, variants)
    files = {**source_files, table.relative_to(root).as_posix(): file_sha256(table)}
    for relative in figures:
        files[relative] = file_sha256(root / relative)
    report.update(figures=figures, files=files)
    try:
        git_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except subprocess.CalledProcessError:
        git_sha = None
    report["environment"] = {"python": platform.python_version(), "numpy": np.__version__, "git_sha": git_sha}
    write_once_json(completed, report)
    return report
