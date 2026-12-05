"""P0/P1 Colab entry points for EXP-014-A1 TEXT3D; no training or weight loading.

The real-pair target amendment and VAE gate are unresolved dependencies. This
runner reports them explicitly and cannot authorize a GPU phase from a Boolean.
"""
import csv
import hashlib
import json
import platform
import subprocess
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .centroid_geometry import centroid_ras, translate_template
from .scaffold_conditioning_io import write_checked_nifti
from .text3d_figures import geometry_figure, package_report

CONFIG = "configs/experiments/EXP-2026-014-A1-TEXT3D-PILOT.json"
PRE_KEYS = ("pre_image", "pre_label", "pre_foreground", "frame_affine")
CODE = ("text3d_probe.py", "text3d_scenarios.py", "text3d_geometry.py", "text3d_target_audit.py",
        "text3d_figures.py", "centroid_geometry.py", "scaffold_conditioning.py",
        "scaffold_conditioning_io.py", "scaffold.py", "representation.py", "working_grid.py", "codec.py",
        "cavity_level.py", "controls.py", "evaluation.py", "manifest.py", "drive_api.py")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Immutable run record; a failed run also requires a new RUN_TAG."""
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def load_config(repo_root=None, config_path=None):
    repo = Path(repo_root or Path(__file__).resolve().parents[1])
    cfg = read_json(config_path or repo / CONFIG)
    if cfg.get("version") != "text3d-cpu-v1" or not cfg.get("status", "").startswith("frozen_P0_P1"):
        raise ValueError("Use the frozen TEXT3D CPU config")
    if cfg["geometry"]["fixed_margin_mm"] != 5. or cfg["source"]["level_f"] != .5:
        raise ValueError("The approved pilot fixes margin=5 mm and source f=.5")
    return cfg


def run_fixtures():
    """Packaged P0 tests available in a clean clone; assertions do not depend on pytest."""
    from .text3d_scenarios import compile_scenario, standard_scenarios

    checks = []
    core = np.zeros((35, 37, 39), bool)
    core[12:18, 13:20, 14:22] = True
    matrices = (np.eye(4), np.diag([-1., 2., 3., 1.]),
                np.array([[0., -1., 0., 31.], [1., 0., 0., -12.], [0., 0., 1., 2.], [0., 0., 0., 1.]]))
    for number, affine in enumerate(matrices):
        for axis in range(3):
            for sign in (-1, 1):
                for magnitude in ((3., 6., 10., 15., 20., 25., 30.) if number == 0 else (6.,)):
                    vector = np.zeros(3)
                    vector[axis] = sign * magnitude
                    _, record = translate_template(core, affine, vector)
                    error = np.linalg.norm(np.array(record["c_unclipped"]) - np.array(record["c_desired"]))
                    if error > 1e-6:
                        raise AssertionError("Physical RAS translation failed")
                    checks.append(f"physical_frame{number}_axis{axis}_sign{sign}_mm{magnitude:g}")
        moved, _ = translate_template(core, affine, [0., 0., 0.])
        if not np.array_equal(core, moved):
            raise AssertionError("Zero translation is not identity")
        checks.append(f"zero_identity_frame{number}")
    scenarios = standard_scenarios()
    if len(scenarios) != 19:
        raise AssertionError("Expected zero plus six directions at 3/6/10 mm")
    prompts = [json.dumps(r["canonical_prompts"], sort_keys=True) for r in scenarios.values()]
    if len(set(prompts)) != 1:
        raise AssertionError("Quantitative direction leaked into canonical CLIP prompts")
    checks.append("canonical_prompt_isolation")
    schema = {"direction_RAS_unit": [0, 0, 1], "magnitude_range_mm": [3, 6], "ret_flag": 0}
    a = compile_scenario("", schema=schema)
    if a != compile_scenario("", schema=schema):
        raise AssertionError("Geometry seed does not replay")
    checks.append("range_seed_replay")
    return {"status": "PASS", "checks": checks, "count": len(checks), "scope": "CPU synthetic P0 fixtures"}


def training_sources(dataset_root, cfg):
    """Derive aliases from the whole frozen accepted TRAIN role, before checking files."""
    root = Path(dataset_root).resolve()
    data = cfg["dataset"]
    paths = {name: root / data[name] for name in ("split", "policy")}
    for name, path in paths.items():
        if digest(path) != data[name + "_sha256"]:
            raise ValueError(f"Frozen {name} hash differs; do not guess a new cohort")
    split, policy = read_json(paths["split"]), read_json(paths["policy"])
    patients = sorted(set(split["roles"]["train"]["patients"]) - set(policy["excluded_training"]))
    if len(patients) != data["expected_train"]:
        raise ValueError("Accepted TRAIN denominator differs from the frozen cohort")
    return {f"T{i + 1:02d}": root / data["export"] / (patient + ".npz")
            for i, patient in enumerate(patients)}


def _load_pre(path):
    sidecar = read_json(path.with_suffix(".json"))
    actual = digest(path)
    if sidecar.get("npz_sha256") != actual:
        raise ValueError("Source export SHA256 differs from sidecar")
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in PRE_KEYS}
    shape = arrays["pre_label"].shape
    if (len(shape) != 3 or arrays["pre_image"].shape != shape or arrays["pre_foreground"].shape != shape
            or not np.isfinite(arrays["pre_image"]).all()
            or not np.isin(arrays["pre_label"], (0, 1, 2, 3)).all()
            or not np.isin(arrays["pre_foreground"], (0, 1)).all()):
        raise ValueError("PRE arrays fail shape/finite/ontology/support contract")
    return arrays, actual


def _table(path, rows):
    if not rows:
        return
    keys = sorted(set().union(*(row.keys() for row in rows)))
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                         for k, v in row.items()} for row in rows)


def _export_case(folder, arrays, family, cfg):
    affine = arrays["frame_affine"]
    entries = {"pre_mri": (arrays["pre_image"], np.float32),
               "pre_core": (family.core, np.uint8), "common_F": (family.field, np.uint8),
               "mask_domain_U": (family.coverage, np.uint8), "weight": (family.weight, np.float32),
               "fixed_source_initialization": (family.source, np.float32)}
    for name in cfg["export"]["geometry_nifti_ids"]:
        condition = family.conditions[name]
        entries[name + "_R_raw"] = (condition.R_raw, np.uint8)
        entries[name + "_R_valid"] = (condition.R_valid, np.uint8)
        entries[name + "_sdf"] = (condition.sdf_frame(), np.float32)
    hashes = {}
    for name, (values, dtype) in entries.items():
        filename = name + ".nii.gz"
        hashes[filename] = write_checked_nifti(folder / filename, values, affine, dtype)
    if cfg["export"]["save_latent_sdf"]:
        path = folder / "latent_sdf_conditions.npz"
        np.savez_compressed(path, **family.latent)
        hashes[path.name] = digest(path)
    geometry_figure(folder / "geometry.png", arrays, family, cfg["export"]["geometry_nifti_ids"])
    hashes["geometry.png"] = digest(folder / "geometry.png")
    return hashes


def _target(path, alias, arrays, source_hash, anchors, references_root):
    from .text3d_target_audit import audit_target, validate_anchor

    anchor = anchors.get("cases", {}).get(alias)
    checked = validate_anchor(anchor, source_npz_sha256=source_hash)
    if anchor is not None and not checked.get("valid", False):
        return {"status": "INVALID_TRAIN_ANCHOR", "anchor": checked,
                "reason": "Anchor schema/source binding failed; geometry remains inspectable"}
    delta = None
    if checked["valid"]:
        delta = (np.asarray(checked["centre_ras_mm"]) - centroid_ras(
            np.isin(arrays["pre_label"], (1, 3)), arrays["frame_affine"])).tolist()
    with np.load(path, allow_pickle=False) as data:
        audit_arrays = {**arrays, "label": data["label"]}  # TRAIN supervision only, never build_family input.
    p = None
    reference_hash = None
    if references_root is not None:
        reference = Path(references_root) / "d0" / "cavity_reference" / (alias + ".npz")
        if reference.is_file():
            with np.load(reference, allow_pickle=False) as data:
                p = data["p"]
            reference_hash = digest(reference)
    row = audit_target(audit_arrays, p, delta_ras_mm=delta)
    return {**row, "anchor": checked, "delta_ras_mm": delta, "p_file_sha256": reference_hash,
            "provenance": "TRAIN_POST_SUPERVISION_ONLY_NOT_PRE_ONLY_INFERENCE"}


def run_cpu_probe(dataset_root, output_dir, *, repo_root=None, config_path=None, aliases=None,
                  anchors_path=None, references_root=None, command_text=None, after_case=None, say=print):
    """P0/P1 on frozen TRAIN; save all attempted rows and dependencies for the next decision.

    aliases=None processes all24. A selected subset is explicitly a smoke run,
    never evidence for cohort readiness. A populated RUN_TAG is refused.
    """
    from .text3d_geometry import build_family, feasible_pairs
    from .text3d_scenarios import compile_scenario, standard_scenarios

    began = time.perf_counter()
    repo = Path(repo_root or Path(__file__).resolve().parents[1]).resolve()
    cfg = load_config(repo, config_path)
    sources = training_sources(dataset_root, cfg)
    chosen = sorted(sources) if aliases is None else list(aliases)
    if not chosen or len(chosen) != len(set(chosen)) or set(chosen) - set(sources):
        raise ValueError("Select unique aliases from the frozen TRAIN roster")
    out = Path(output_dir).resolve()
    source_root = Path(dataset_root).resolve()
    if out == source_root or out.is_relative_to(source_root):
        raise ValueError("Output must be outside the immutable EXP-001 source tree")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("RUN_TAG already has files; choose a new RUN_TAG (records are immutable)")
    anchors = {} if anchors_path is None else read_json(anchors_path)
    if anchors and (anchors.get("version") != "text3d-train-anchors-v1"
                    or anchors.get("frame") != "registered_common_RAS_mm"
                    or set(anchors.get("cases", {})) - set(sources)):
        raise ValueError("Anchor schema/frame/role differs; never use legacy or DEV/test anchors implicitly")
    scenarios = standard_scenarios(tuple(cfg["scenarios"]["magnitudes_mm"]),
                                   ret_flag=cfg["scenarios"]["ret_flag"],
                                   geometry_seed=cfg["scenarios"]["geometry_seed"],
                                   image_noise_seed=cfg["scenarios"]["image_noise_seed"])
    if command_text is not None:
        requested = compile_scenario(command_text, geometry_seed=cfg["scenarios"]["geometry_seed"],
                                     image_noise_seed=cfg["scenarios"]["image_noise_seed"])
        if requested["ret_flag"] != cfg["scenarios"]["ret_flag"]:
            raise ValueError("The first position audit fixes the family rET flag; use the configured flag")
        scenarios["requested"] = requested
        cfg["export"]["geometry_nifti_ids"].append("requested")
    fixtures = run_fixtures()
    out.mkdir(parents=True, exist_ok=True)
    code_hashes = {name: hashlib.sha256((repo / "rhuh_synthesis" / name).read_text(
        encoding="utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").encode()).hexdigest() for name in CODE}
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    identity = {"config": cfg, "scenarios": scenarios, "git_sha": sha.stdout.strip(),
                "canonical_code_sha256": code_hashes, "python": platform.python_version(),
                "packages": {name: version(name) for name in ("numpy", "scipy", "nibabel", "matplotlib")},
                "aliases": chosen,
                "sources_private": {alias: str(sources[alias]) for alias in chosen},
                "anchors_sha256": digest(anchors_path) if anchors_path else None,
                "reference_run": str(references_root) if references_root else None}
    write_json(out / "identity_private.json", identity)
    write_json(out / "p0.json", fixtures)
    records, geometry_rows, pair_rows, target_rows, templates = {}, [], [], [], {}
    for number, alias in enumerate(sources, 1):
        if alias not in chosen:
            records[alias] = {"status": "NOT_RUN_SUBSET", "target": {"status": "NOT_RUN_SUBSET"}}
            target_rows.append({"case": alias, "status": "NOT_RUN_SUBSET"})
            continue
        folder = out / "cases" / alias
        folder.mkdir(parents=True)
        say(f"[{number}/{len(sources)}] {alias}: PRE-only geometry and TRAIN target dependency audit")
        try:
            arrays, source_hash = _load_pre(sources[alias])
            templates[alias] = {"source_npz_sha256": source_hash, "centre_ras_mm": None,
                                "provenance": "engineer_approximate", "uncertainty_mm": None,
                                "repeat_placement": {"status": "not_repeated", "n_placements": 1}}
            family = build_family(arrays, scenarios, cfg=cfg)
            pairs = feasible_pairs(family.records, magnitude=10)
            files = _export_case(folder, arrays, family, cfg)
            try:
                target = _target(sources[alias], alias, arrays, source_hash, anchors, references_root)
            except Exception as error:  # noqa: BLE001 - target failure must not erase the PRE geometry audit.
                target = {"status": "TARGET_AUDIT_ERROR", "error_type": type(error).__name__, "reason": str(error)}
                (folder / "target_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
            record = {"status": "GEOMETRY_AUDITED", "source_npz_sha256": source_hash,
                      "conditions": family.records, "pairs": pairs, "target": target,
                      "family": family.record(), "files": files}
            geometry_rows.extend({"case": alias, "scenario": key, **value} for key, value in family.records.items())
            pair_rows.extend({"case": alias, "axis": key, **value} for key, value in pairs.items())
            target_rows.append({"case": alias, **target})
        except Exception as error:  # noqa: BLE001 - preserve every failed attempt with its complete traceback.
            record = {"status": "ERROR", "error_type": type(error).__name__, "reason": str(error),
                      "target": {"status": "NOT_RUN_CASE_ERROR"}}
            target_rows.append({"case": alias, "status": "NOT_RUN_CASE_ERROR", "reason": str(error)})
            (folder / "traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
            say(f"{alias}: ERROR ({type(error).__name__}); traceback saved")
        write_json(folder / "record.json", record)
        records[alias] = record
        if after_case is not None:
            after_case(alias)
    _table(out / "geometry.csv", geometry_rows)
    _table(out / "pairs.csv", pair_rows)
    _table(out / "targets.csv", target_rows)
    write_json(out / "anchors_template_private.json", {
        "version": "text3d-train-anchors-v1", "frame": "registered_common_RAS_mm", "cases": templates,
        "instructions": "Fill only from standardized TRAIN POST engineering placements; null centres are not annotations. "
                        "Save a new private JSON and use a new RUN_TAG. Never infer from weak p or use DEV/test."})
    readiness = {"status": "BLOCKED_PARENT_TARGET_AND_REPRESENTATION", "training_enabled": False,
                 "p0": fixtures["status"], "intended_train": len(sources), "selected": len(chosen),
                 "geometry_completed": sum(r["status"] == "GEOMETRY_AUDITED" for r in records.values()),
                 "errors": sum(r["status"] == "ERROR" for r in records.values()),
                 "geometry_ready_patients": sum(any(v.get("eligible", False) for v in r.get("pairs", {}).values())
                                                for r in records.values()),
                 "target_errors": sum(r.get("target", {}).get("status") == "TARGET_AUDIT_ERROR"
                                      for r in records.values()),
                 "missing_anchors": sum(r.get("target", {}).get("anchor", {}).get("status") == "MISSING_TRAIN_ANCHOR"
                                        for r in records.values()),
                 "parent_state": cfg["parent_state"],
                 "next": "Review geometry/targets; complete standardized TRAIN anchors and approve a target/codec amendment. "
                         "P2 full-sampler and P3-P5 are not implemented/enabled by this CPU notebook."}
    report = {"experiment": cfg["experiment"], "scope": cfg["implementation_scope"], "readiness": readiness,
              "cases": records, "seconds": time.perf_counter() - began, "model_training_or_generation": "NOT_RUN"}
    write_json(out / "report.json", report)
    (out / "README_vi.md").write_text(
        "# TEXT3D — báo cáo CPU\n\nẢnh nền là PRE thật; các viền là điều kiện giả định, không phải MRI sinh.\n"
        "Mở gallery_standalone.html hoặc review_images.zip. NIfTI của từng ca giữ affine/mm để mở Slicer.\n"
        "geometry.csv: từng lệnh; pairs.csv: cặp khả thi; targets.csv: phụ thuộc giám sát TRAIN.\n"
        "Thiếu anchor có nghĩa chưa đo được delta_train, không phải model thất bại. "
        "Parent target/representation vẫn đóng; notebook này chưa train/sinh MRI.\n", encoding="utf-8")
    package_report(out)
    write_json(out / "files_sha256.json", {p.relative_to(out).as_posix(): digest(p)
                                           for p in sorted(out.rglob("*")) if p.is_file()})
    say(f"CPU complete: {readiness['geometry_completed']}/{len(chosen)} selected cases; "
        f"{readiness['missing_anchors']} missing TRAIN anchors. Model phases remain blocked.")
    return report


def open_drive_delivery(api, local_run, run_tag):
    """Create a fresh explicit run folder before CPU work; server checks use Drive API."""
    from .drive_api import DriveRun

    if not run_tag or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in run_tag):
        raise ValueError("RUN_TAG accepts letters, digits, hyphen and underscore only")
    return DriveRun.open(api, ("RHUH-GBM", "synthesis"), ("EXP-2026-014", "text3d", run_tag),
                         local_run, expect_in_base=("EXP-2026-001",), create=True)


def sync_delivery(delivery):
    """Return a folder-ID link only after every file is confirmed by server MD5."""
    if not delivery.confirm():
        raise OSError("Drive confirmation failed: retain the local runtime and inspect reported files")
    return "https://drive.google.com/drive/folders/" + delivery.folder_id
