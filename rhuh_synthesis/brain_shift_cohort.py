"""Train-only cohort expansion of the frozen automatic correspondence audit.

Each case is suitable for a fresh CPU process to release descriptor memory.
This measures image correspondence, never a biological displacement label.
"""

import argparse
import copy
import csv
import gc
import hashlib
import io
import json
import platform
import time
import traceback
from pathlib import Path

import numpy as np
from nibabel.filebasedimages import ImageFileError

from .brain_shift_audit import _checked, _hemisphere_readouts, robust_image
from .brain_shift_auto import _coverage, _hash
from .brain_shift_controls import crop_control_source, make_control, score_control
from .brain_shift_features import match_points_features
from .brain_shift_matches import analyze_matches
from .brain_shift_source import load_inputs
from .manifest import file_sha256, write_once_json
from .scaffold_conditioning_io import write_checked_nifti

CONFIG = "configs/experiments/EXP-2026-014-A1-SHIFT-COHORT.json"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _code(repo):
    modules = ("brain_shift_cohort.py", "brain_shift_cohort_stats.py", "brain_shift_cohort_figures.py",
               "brain_shift_features.py", "brain_shift_matches.py", "brain_shift_source.py",
               "brain_shift_audit.py", "brain_shift_controls.py", "brain_shift_auto.py",
               "core_signal.py", "geometry.py", "manifest.py", "scaffold_conditioning_io.py",
               "brain_shift_figures.py", "brain_shift_focal.py")
    paths = [Path("rhuh_synthesis") / name for name in modules]
    paths += [Path("rhuh_qc") / name for name in ("nifti.py", "intensity.py")]
    return {p.as_posix(): hashlib.sha256((repo / p).read_text(
        encoding="utf-8").encode()).hexdigest() for p in paths}


def prepare_cohort(*, dataset_root, output_dir, repo_root, config_path=CONFIG):
    """Freeze accepted training aliases and config/code identity before matching."""
    repo, data, out = (Path(p).resolve() for p in (repo_root, dataset_root, output_dir))
    path = Path(config_path)
    cfg = _read(path if path.is_absolute() else repo / path)
    parent = _read(repo / cfg["parent_config"])
    experiment = data / parent["dataset"]["experiment_subdir"]
    split_path = experiment / "split/split.json"
    policy_path = experiment / "registration_policy/acceptance_policy_v1.json"
    split, policy = _read(split_path), _read(policy_path)
    patients = sorted(set(split["roles"]["train"]["patients"]) - set(policy["excluded_training"]))
    aliases = {f"T{i:02d}": p for i, p in enumerate(patients, 1)}
    if cfg["status"] != "frozen_diagnostic" or sorted(aliases) != cfg["aliases"] or len(aliases) != 24:
        raise ValueError("The approved frozen 24-case accepted TRAIN cohort differs")
    identity = {"experiment": cfg["experiment"], "config_sha256": _hash(cfg), "parent_config_sha256": _hash(parent),
                "instrument_config_sha256": file_sha256(repo / cfg["instrument_config"]),
                "split_sha256": file_sha256(split_path), "policy_sha256": file_sha256(policy_path),
                "code_hashes_UTF8_LF": _code(repo), "aliases": list(aliases), "reference_case": "T12"}
    out.mkdir(parents=True, exist_ok=True)
    write_once_json(out / "identity.json", identity)
    write_once_json(out / "config.json", cfg)
    write_once_json(out / "parent_config.json", parent)
    write_once_json(out / "cohort_private.json", {"aliases": aliases, "split": str(split_path), "policy": str(policy_path)})
    return cfg, parent, identity


def _source_exports(out, arrays, sequences):
    files = {}
    folder = out / "source_in_frame"
    folder.mkdir(parents=True, exist_ok=True)
    for role in ("pre", "post"):
        image, foreground = sequences[role]["t1ce"]
        for name, values, dtype in ((f"{role}_t1ce", image, np.float32),
                                     (f"{role}_foreground", foreground, np.uint8)):
            path = folder / f"{name}.nii.gz"
            files[path.relative_to(out).as_posix()] = write_checked_nifti(path, values, arrays["frame_affine"], dtype)
    for name in ("pre_label", "label", "post_support"):
        path = folder / f"{name}.nii.gz"
        files[path.relative_to(out).as_posix()] = write_checked_nifti(path, arrays[name], arrays["frame_affine"], np.uint8)
    return files


def _check_files(root, report):
    for name, digest in report["files"].items():
        if file_sha256(root / name) != digest:
            raise ValueError("Completed cohort case artifact differs")


def _recorded_case_seconds(directory):
    """Count retained partial work too; failed wall time is a conservative charge."""
    seconds = sum(_checked(path).get("elapsed_seconds", 0.0)
                  for path in (directory / "automatic_units").glob("*.json"))
    complete, failure = directory / "case_report.json", directory / "failure.json"
    if complete.exists():
        seconds = max(seconds, _checked(complete).get("matching_seconds", 0.0))
    if failure.exists():
        seconds = max(seconds, _checked(failure).get("elapsed_case_wall_seconds", 0.0))
    return seconds


def run_cohort_case(*, dataset_root, output_dir, repo_root, case, config_path=CONFIG, say=print):
    """Run a fixed real panel plus small case-specific source controls."""
    from .brain_shift_cohort_figures import render_cohort_case
    from .brain_shift_cohort_stats import summarize_case

    repo, data, root = (Path(p).resolve() for p in (repo_root, dataset_root, output_dir))
    cfg, parent, identity = prepare_cohort(dataset_root=data, output_dir=root, repo_root=repo, config_path=config_path)
    if case not in cfg["aliases"]:
        raise ValueError("Case outside frozen training cohort")
    out = root / "cases" / case
    out.mkdir(parents=True, exist_ok=True)
    completed = out / "case_report.json"
    if completed.exists():
        report = _checked(completed)
        if report["cohort_identity"] != identity:
            raise ValueError("Completed case identity differs")
        _check_files(out, report)
        return report
    if (out / "failure.json").exists():
        return _checked(out / "failure.json")
    other_spent = sum(_recorded_case_seconds(p) for p in (root / "cases").iterdir()
                      if p.is_dir() and p.name != case)
    budget = min(cfg["budget_seconds_per_case"], cfg["cohort_matching_budget_seconds"] - other_spent)
    if budget <= 0:
        raise TimeoutError("Cohort matching budget exhausted; records retained")
    parent_case = copy.deepcopy(parent)
    parent_case["target"] = case
    began = time.perf_counter()
    try:
        arrays, sequences, source = load_inputs(data, parent_case)
        if not np.isin(arrays["pre_label"], (1, 3)).any():
            raise ValueError("PREOPERATIVE_CORE_EMPTY")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImageFileError) as exc:
        report = {"case": case, "status": "SOURCE_TECHNICAL_FAILURE", "reason": type(exc).__name__ + ": " + str(exc),
                  "traceback_private": traceback.format_exc(), "cohort_identity": identity, "matching_seconds": 0,
                  "files": {}, "training_changed": False}
        write_once_json(completed, report)
        say(f"{case}: SOURCE_TECHNICAL_FAILURE ({type(exc).__name__})")
        return report
    case_identity = {"cohort_identity_sha256": _hash(identity), "source_sha256": _hash(source), "case": case}
    write_once_json(out / "identity.json", case_identity)
    write_once_json(out / "source_private.json", source)
    files = _source_exports(out, arrays, sequences)
    units, control_reports, spent = {}, {}, 0.0

    def matched(name, pre, post, vp, vq, lp, lq, affine, method, settings, anchors=None):
        nonlocal spent
        path = out / "automatic_units" / f"{name}.json"
        if path.exists():
            unit = _checked(path)
            if unit["identity"] != case_identity:
                raise ValueError("Case unit identity changed")
            spent += unit["elapsed_seconds"]
            return unit
        remaining = budget - spent
        if remaining <= 0:
            raise TimeoutError("Case matching budget exhausted; units retained")
        start = time.perf_counter()
        record = match_points_features(pre, post, vp, vq, lp, lq, affine,
            dict(settings, budget_seconds=remaining), method=method, anchors_zyx=anchors)
        unit = {"name": name, "identity": case_identity, "method": method, "record": record,
                "elapsed_seconds": time.perf_counter() - start}
        spent += unit["elapsed_seconds"]
        return unit

    def save(name, unit):
        path = out / "automatic_units" / f"{name}.json"
        write_once_json(path, unit)
        files[path.relative_to(out).as_posix()] = file_sha256(path)

    pre_raw, pre_fg = sequences["pre"]["t1ce"]
    pre_norm, _ = robust_image(pre_raw, pre_fg)
    crop, valid, labels, affine, low = crop_control_source(pre_norm, pre_fg, arrays["pre_label"],
        arrays["frame_affine"], cfg["controls"]["crop_voxels"])
    control_settings = dict(cfg["matching"], **cfg["calibration_matching_overrides"])
    control = None
    for name in cfg["controls"]["names"]:
        try:
            control = make_control(crop, valid, labels, affine, cfg["controls"], control_settings, name)
        except ValueError as exc:
            for method in cfg["controls"]["methods"]:
                control_reports[f"{name}_{method}"] = {"status": "CONTROL_SOURCE_INSUFFICIENT", "reason": str(exc)}
            continue
        for method in cfg["controls"]["methods"]:
            tag = f"calibration_{name}_{method}7"
            unit = matched(tag, crop, control["target"], valid, control["valid"], labels,
                control["label"], affine, method, control_settings)
            if "score" not in unit:
                radius = 3 + (3 if method == "descriptor" else 0)
                unit["score"] = score_control(unit["record"], control, affine, cfg["controls"], radius)
                unit["control"] = control["metadata"]
                unit["crop_origin_zyx"] = low.tolist()
            save(tag, unit)
            control_reports[f"{name}_{method}"] = {"status": unit["score"]["engineering_gate"],
                "score": unit["score"], "counts": unit["record"]["counts"]}
            reasons = []
            for region in ("near", "far"):
                if unit["score"]["regions"][region]["n"] < cfg["controls"][f"minimum_{region}"]:
                    reasons.append(f"CONTROL_INSUFFICIENT_{region.upper()}")
            if unit["score"]["engineering_gate"] != "PASS" and not reasons:
                reasons.append("CONTROL_VECTOR_ERROR_OR_MATCHING_STATUS")
            control_reports[f"{name}_{method}"]["reasons"] = reasons
    gates = {method: all(control_reports[f"{name}_{method}"]["status"] == "PASS"
        for name in cfg["controls"]["names"]) for method in cfg["controls"]["methods"]}
    del crop, valid, labels, control, pre_norm
    gc.collect()
    anchors = None
    for panel in cfg["real_panel"]:
        name, channel, method = panel["name"], panel["channel"], panel["method"]
        pre, vp = sequences["pre"][channel]
        post, vq = sequences["post"][channel]
        vq = vq & arrays["post_support"]
        pre, pre_scale = robust_image(pre, vp)
        post, post_scale = robust_image(post, vq)
        settings = dict(cfg["matching"], patch_voxels=panel["patch_voxels"])
        unit = matched(name, pre, post, vp, vq, arrays["pre_label"], arrays["label"],
            arrays["frame_affine"], method, settings, anchors)
        if anchors is None:
            anchors = [a["p_zyx"] for a in unit["record"]["attempts"]]
        if "analysis" not in unit:
            unit["analysis"] = analyze_matches(unit["record"], parent["fit"])
            _hemisphere_readouts(unit["analysis"], arrays)
            unit["distance_coverage"] = _coverage(unit["record"], arrays["pre_label"])
            unit["normalization"] = {"pre": pre_scale, "post": post_scale}
        save(name, unit)
        units[name] = unit
        say(f"{case}/{name}: {unit['analysis']['status']}; near/far {unit['record']['counts']['near']['accepted']}/{unit['record']['counts']['far']['accepted']}")
        del pre, post
        gc.collect()
    summary = summarize_case(case, units, gates, np.isin(arrays["pre_label"], (1, 3)),
                             arrays["pre_foreground"], arrays["frame_affine"], cfg_stats=cfg["statistics"])
    figure_report = render_cohort_case(out, arrays, sequences, case_summary=summary)
    files.update(figure_report["files"])
    report = {"case": case, "status": "COMPLETE", "cohort_identity": identity,
              "summary": summary, "calibration": control_reports, "instrument_gates": gates,
              "source_support": source["support"], "source_normalization": source["normalization"],
              "source_headers": source["headers"], "global_qc": source["global_qc"],
              "matching_seconds": spent, "elapsed_case_seconds": time.perf_counter() - began,
              "figures": figure_report, "files": files, "training_changed": False,
              "environment": {"python": platform.python_version(), "numpy": np.__version__}}
    write_once_json(completed, report)
    say(f"{case}: COMPLETE; calibration {gates}; matching {spent:.1f}s")
    return report


def run_cohort_summary(*, dataset_root, output_dir, repo_root, config_path=CONFIG):
    """Aggregate every attempted patient; leave unfinished/failing cases visible."""
    from .brain_shift_cohort_figures import render_cohort_gallery
    from .brain_shift_cohort_stats import summarize_cohort

    root = Path(output_dir).resolve()
    cfg, _, identity = prepare_cohort(dataset_root=dataset_root, output_dir=root, repo_root=repo_root, config_path=config_path)
    cases = []
    for alias in cfg["aliases"]:
        path = root / "cases" / alias / "case_report.json"
        if path.exists():
            report = _checked(path)
            if report["cohort_identity"] != identity:
                raise ValueError("Cohort contains a case from a different frozen run")
            _check_files(path.parent, report)
            cases.append(report.get("summary", {"case": alias, "status": report["status"], "reason": report.get("reason")}))
        else:
            failure = path.parent / "failure.json"
            cases.append(_checked(failure) if failure.exists() else {
                "case": alias, "status": "NOT_COMPLETED", "reason": "No completed case report"})
    result = summarize_cohort(cases, cfg["statistics"])
    result["identity"] = identity
    result["case_reports"] = {p.parent.name: file_sha256(p) for p in (root / "cases").glob("*/case_report.json")}
    write_once_json(root / "cohort_report.json", result)
    fields = ("case", "stratum", "affected_side", "variant", "status", "na_reasons", "calibration_passed",
              "near_n", "far_heldout_n", "near_median_mm", "far_median_mm", "delta_median_mm", "delta_p90_mm")
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for case in cases:
        for name in [p["name"] for p in cfg["real_panel"]]:
            unit = case.get("variants", {}).get(name, {})
            writer.writerow({"case": case["case"], "stratum": case.get("stratum"),
                "affected_side": case.get("side_proxy", {}).get("affected_side"), "variant": name,
                "status": unit.get("status", case["status"]),
                "na_reasons": ";".join(unit.get("na_reasons", [str(case.get("reason", ""))])),
                "calibration_passed": unit.get("calibration_passed"), "near_n": unit.get("near", {}).get("n"),
                "far_heldout_n": unit.get("far_heldout", {}).get("n"),
                "near_median_mm": unit.get("near", {}).get("median_mm"),
                "far_median_mm": unit.get("far_heldout", {}).get("median_mm"),
                "delta_median_mm": unit.get("delta_median_mm"), "delta_p90_mm": unit.get("delta_p90_mm")})
    path = root / "patient_metrics.csv"
    text = stream.getvalue()
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise FileExistsError("Completed cohort CSV differs; use a new report run")
    if not path.exists():
        path.write_text(text, encoding="utf-8", newline="")
    gallery = render_cohort_gallery(root, cases)
    write_once_json(root / "gallery.json", gallery)
    return result


def main():
    import SimpleITK as sitk

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--case")
    args = vars(parser.parse_args())
    if args["case"]:
        began = time.perf_counter()
        try:
            run_cohort_case(**args)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImageFileError) as exc:
            out = Path(args["output_dir"]) / "cases" / args["case"]
            failure = {"case": args["case"], "status": "CASE_TECHNICAL_FAILURE",
                       "reason": type(exc).__name__ + ": " + str(exc), "traceback_private": traceback.format_exc(),
                       "elapsed_case_wall_seconds": time.perf_counter() - began}
            write_once_json(out / "failure.json", failure)
            print(f"{args['case']}: CASE_TECHNICAL_FAILURE ({type(exc).__name__}); private traceback saved", flush=True)
            raise SystemExit(1) from exc
    else:
        args.pop("case")
        result = run_cohort_summary(**args)
        print("COHORT_SUMMARY", result.get("status", "SAVED"), flush=True)


if __name__ == "__main__":
    main()
