"""Colab-run, immutable source-support/ROI diagnostic; no neural inference.

All arrays here are XYZ with explicit RAS-mm affines. POST-derived intersections
are retrospective QC only. No model training, thresholds fitted on held-out
patients, or clinical brain-shift estimates are produced by this pilot.
"""
import argparse
import csv
import html
import importlib.metadata
import io
import json
import os
import platform
import subprocess
import time
import traceback
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from .brain_support_figures import render_visit
from .brain_support_roi import (
    derive_brain_support,
    distance_to_outer_envelope,
    outer_envelope,
    remaining_roi,
)
from .brain_support_sources import (
    canonical_sha256,
    file_sha256,
    load_case_sources,
    preflight_sources,
)
from .geometry import resample_to_frame
from .scaffold_conditioning_io import write_checked_nifti

DEFAULT_CONFIG = "configs/experiments/EXP-2026-014-A1-SUPPORT-ROI.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Exact bytes, including LF: completed records cannot be replaced."""
    path = Path(path)
    data = (json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"Immutable record differs: {path}; choose a fresh RUN_TAG")
    else:
        with path.open("xb") as stream:
            stream.write(data)
    return file_sha256(path)


def verify_files(folder, record):
    for name, expected in record.get("files", {}).items():
        path = (Path(folder) / name).resolve()
        if not path.is_relative_to(Path(folder).resolve()) or file_sha256(path) != expected:
            raise ValueError("Saved artifact differs: " + name)


def _save(folder, name, values, affine, dtype):
    path = folder / (name + ".nii.gz")
    return path.name, write_checked_nifti(path, np.asarray(values).transpose(2, 1, 0), affine, dtype)


def _support(visit, config):
    image = visit["image"]
    return derive_brain_support(image.get_fdata(dtype=np.float32), image.affine,
        supplied_mask=visit["supplied_support"],
        mask_affine=image.affine if visit["supplied_support"] is not None else None,
        recorded_background=visit["background"],
        min_border_fraction=config["support"]["minimum_border_fraction"])


def pair_remaining_roi(pre_visit, post_visit, pull, config):
    """Freeze PRE denominator before POST pathology/support/FOV intersections.

    No inference-safe condition is returned. The intersections are disjointly
    accounted in the declared order; additional marginal losses are explicit.
    """
    if pull is None:
        return {"record": {"status": "NOT_AVAILABLE", "reason": "No accepted paired pull transform"}}
    a, b = pre_visit, post_visit
    fixed, moving = a["image"], b["image"]
    pre_raw, post_raw = _support(a, config)["raw_support"], _support(b, config)["raw_support"]
    ids = config["support"]["exclusion_ids"]
    pre = remaining_roi(pre_raw, a["label"], fixed.affine, exclusion_ids=ids, margin_mm=10., coverage=a["fov"])
    post = remaining_roi(post_raw, b["label"], moving.affine, exclusion_ids=ids, margin_mm=10.)

    def sample(values, order=0):
        result, _ = resample_to_frame(np.asarray(values, np.float32), moving.affine, fixed.shape,
                                      fixed.affine, transform=np.asarray(pull), order=order, fill=0.)
        return result > (.999 if order else .5)

    post_support = sample(post_raw)
    post_exclusion = sample(post["exclusion"])
    post_fov = sample(b["fov"], 1)
    intended = pre["roi"]
    requested = intended & ~post_exclusion
    available = requested & post_fov & post_support
    n, r, count = int(intended.sum()), int(requested.sum()), int(available.sum())
    loss_fov = int((requested & ~post_fov).sum())
    loss_support = int((requested & post_fov & ~post_support).sum())
    excluded = None if not r else 1. - count/r
    status = ("NA_EMPTY_PRE_ROI" if not n else "NA_EMPTY_REQUESTED_ROI" if not r else
              "COVERAGE_FAIL" if excluded > config["native_alignment"]["maximum_excluded_fraction"] else "REVIEW_REQUIRED")
    record = {"status": status, "condition_type": "POST_INFORMED_EVALUATION_ONLY",
        "denominator_definition": "PRE raw support AND PRE FOV minus PRE known pathology+10mm; frozen before POST",
        "pre_intended_voxels": n, "post_pathology_removed_voxels": int((intended & post_exclusion).sum()),
        "requested_after_post_pathology_voxels": r, "post_fov_loss_voxels": loss_fov,
        "post_support_loss_after_fov_voxels": loss_support, "available_voxels": count,
        "unavailable_fraction_of_requested": excluded,
        "lost_fraction_of_pre_intended": None if not n else 1. - count/n,
        "post_support_marginal_loss_voxels": int((requested & ~post_support).sum()),
        "pull_ras": np.asarray(pull).tolist(), "mapping": "current_PRE_RAS_to_current_POST_RAS_pull",
        "limitations": ["No trusted full RC label", "Remaining tissue is not proven healthy or voxel-matched"]}
    return {"record": record, "intended": intended, "requested": requested, "available": available}


def _baseline(preflight, alias, dataset_root, image, cfg):
    """Optional saved anatomy: use only a hash-bound matching PRE source."""
    folder = Path(dataset_root) / cfg["source_runs"]["anatomy"]
    identity_path, report_path = folder / "identity_private.json", folder / "cases" / alias / "report.json"
    if not identity_path.is_file() or not report_path.is_file():
        return None, {"status": "NOT_AVAILABLE"}
    try:
        identity, report = read_json(identity_path), read_json(report_path)
        if report["identity_sha256"] != file_sha256(identity_path):
            raise ValueError("Baseline identity changed")
        source = identity["pre_sources_private"][alias]
        manifest = read_json(preflight["metadata"]["manifest"]["path"])
        original = manifest["patients"][preflight["aliases"][alias]]["pre"]["t1ce"]["file_sha256"]
        if source["t1ce"]["sha256"] != original:
            raise ValueError("Baseline PRE source differs")
        name = "anatomy_t1ce_original.nii.gz"
        path = report_path.parent / name
        if file_sha256(path) != report["files"][name]:
            raise ValueError("Baseline anatomy hash differs")
        saved = nib.load(path)
        values, _ = resample_to_frame((np.asarray(saved.dataobj) > 0).astype(np.uint8), saved.affine,
                                      image.shape, image.affine, order=0, fill=0.)
        return values > 0, {"status": "AVAILABLE_DESCRIPTIVE_ONLY", "source_sha256": original,
                            "anatomy_sha256": report["files"][name]}
    except (KeyError, ValueError, OSError, TypeError) as exc:
        return None, {"status": "NOT_AVAILABLE_BINDING_FAILED", "reason": str(exc)}


def process_case(preflight, alias, dataset_root, folder, config, identity_hash):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "record.json"
    if path.exists():
        record = read_json(path)
        if record["identity_sha256"] != identity_hash:
            raise ValueError("Completed source case identity differs")
        verify_files(folder, record)
        return record
    source = preflight["cases"][alias]
    record = {"case": alias, "identity_sha256": identity_hash, "status": source["status"], "files": {}}
    if source["status"] != "READY":
        record["reason"] = source.get("reason")
        write_json(path, record)
        return record
    began = time.perf_counter()
    try:
        loaded = load_case_sources(preflight, alias)
        record.update(status="SUPPORT_REVIEW_REQUIRED", source_mode=loaded["source_mode"], visits={})
        for role, visit in loaded["visits"].items():
            print(f"{alias} {role}: support / envelope / exclusion", flush=True)
            image, label = visit["image"], visit["label"]
            support_record = _support(visit, config)
            raw = support_record.pop("raw_support")
            envelope = outer_envelope(raw)
            distance = distance_to_outer_envelope(envelope, image.affine)
            core = np.isin(label, (1, 3))
            count = int(core.sum())
            coverage = None if not count else float((core & raw).sum()/count)
            role_record = dict(support_record, spatial_frame=visit["spatial_frame"], unit_link=visit["unit_link"],
                supplied_support_provenance=visit["support_provenance"],
                shape_xyz=list(image.shape), affine_xyz_to_ras_mm=image.affine.tolist(),
                core_voxels=count, core_coverage=coverage,
                core_coverage_gate="NA_EMPTY_CORE" if coverage is None else
                    "PASS" if coverage >= config["support"]["minimum_core_coverage"] else "FAIL",
                components_26=int(ndimage.label(raw, structure=np.ones((3, 3, 3), bool))[1]),
                inferred_envelope_only_voxels=int((envelope & ~raw).sum()),
                support_outside_source_fov_voxels=int((raw & ~visit["fov"]).sum()),
                pathology_by_id={str(k): {"voxels": int((label == k).sum()),
                    "outside_raw_support": int(((label == k) & ~raw).sum())} for k in (1, 2, 3)},
                core_envelope_distance_mm=None if not (core & raw).any() else
                    {"median": float(np.median(distance[core & raw])), "minimum": float(distance[core & raw].min()),
                     "status": "PARTIAL_SUPPORT" if coverage < .99 else "LATTICE_CENTRE_PROXY"},
                remaining={})
            output_arrays = [("reference_mri", image.get_fdata(dtype=np.float32), np.float32),
                ("known_pathology", label, np.uint8), ("raw_support", raw, np.uint8),
                ("outer_envelope", envelope, np.uint8), ("source_fov", visit["fov"], np.uint8),
                ("distance_to_source_envelope_mm", distance, np.float32)]
            far = None
            for margin in config["support"]["remaining_margins_mm"]:
                remaining = remaining_roi(raw, label, image.affine, exclusion_ids=config["support"]["exclusion_ids"],
                                          margin_mm=margin, coverage=visit["fov"])
                roi, exclusion = remaining.pop("roi"), remaining.pop("exclusion")
                key = f"{margin:g}mm"
                role_record["remaining"][key] = remaining
                output_arrays.extend([(f"remaining_{key}", roi, np.uint8), (f"exclusion_{key}", exclusion, np.uint8)])
                if margin == 10.:
                    far = roi
            if far is None:
                raise ValueError("The frozen 10mm ROI is missing")
            baseline, baseline_record = (None, {"status": "NOT_APPLICABLE_POST"})
            if role == "pre":
                baseline, baseline_record = _baseline(preflight, alias, dataset_root, image, config)
                if baseline is not None:
                    baseline_record["core_coverage"] = None if not count else float((core & baseline).sum()/count)
                    output_arrays.append(("saved_anatomy_baseline", baseline, np.uint8))
            role_record["saved_anatomy_baseline"] = baseline_record
            for name, values, dtype in output_arrays:
                key, digest = _save(folder, role + "_" + name, values, image.affine, dtype)
                record["files"][key] = digest
            role_record["figure"] = render_visit(folder, alias, role, image, label, raw, envelope, far, baseline=baseline)
            key = role_record["figure"]["path"]
            record["files"][key] = file_sha256(folder / key)
            record["visits"][role] = role_record
        pair = pair_remaining_roi(loaded["visits"]["pre"], loaded["visits"]["post"], loaded["pair_pull_ras"], config)
        record["paired_roi"] = pair.pop("record")
        for key, values in pair.items():
            name, digest = _save(folder, "post_informed_pair_" + key, values, loaded["visits"]["pre"]["image"].affine, np.uint8)
            record["files"][name] = digest
        record["limitations"] = ["No full RC truth", "Core containment is a technical check, not brain-boundary validation",
            "POST-informed pair ROI cannot condition PRE-only inference", "Distances are grid proxies, not biological motion"]
    except (ValueError, OSError, KeyError, RuntimeError, TypeError) as exc:
        record.update(status="FAILED", reason=f"{type(exc).__name__}: {exc}", traceback_private=traceback.format_exc())
    record["seconds"] = time.perf_counter() - began
    write_json(path, record)
    return record


def _code_identity(repo):
    names = [p for p in (repo / "rhuh_synthesis").glob("brain_support*.py")]
    names += [repo / "requirements-support-roi.txt", repo / DEFAULT_CONFIG]
    # Include the frozen legacy helpers actually imported by the native branch.
    names += [repo / p for p in ("rhuh_synthesis/geometry.py", "rhuh_synthesis/manifest.py",
        "rhuh_synthesis/scaffold_conditioning_io.py", "rhuh_synthesis/native_pilot_registration.py",
        "rhuh_synthesis/brain_shift_native.py", "scripts/native_alignment_sensitivity.py", "rhuh_qc/intensity.py")]
    hashes = {str(path.relative_to(repo)).replace("\\", "/"): file_sha256(path) for path in sorted(set(names))}
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        sha = "UNAVAILABLE"
    return {"git_sha": sha, "files": hashes}


def prepare(dataset_root, output, config, repo, source_mode, nifti_root, native_root):
    output = Path(output).resolve()
    if output == Path(dataset_root).resolve() or output in Path(dataset_root).resolve().parents:
        raise ValueError("Output must be a separate new run directory")
    preflight = preflight_sources(dataset_root, config, source_mode=source_mode, nifti_root=nifti_root)
    versions = {name: importlib.metadata.version(name) for name in
                ("numpy", "scipy", "nibabel", "SimpleITK", "matplotlib")}
    identity = {"version": 1, "config": config, "source_mode": source_mode, "preflight": preflight,
                "native_root": None if native_root is None else str(Path(native_root).resolve()),
                "code": _code_identity(repo), "python": platform.python_version(), "packages": versions,
                "execution": ("RESEARCHER_COLAB_CPU_BACKEND" if
                    any(key in os.environ for key in ("COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION"))
                    else "RESEARCHER_AUTHORIZED_LOCAL_CPU_BACKEND"), "clinical_promotion": "NOT_EVALUATED"}
    output.mkdir(parents=True, exist_ok=True)
    target = output / "identity_private.json"
    context_path = output / "notebook_run.json"
    if context_path.exists():
        context = read_json(context_path)
        if context.get("git_commit") != identity["code"]["git_sha"] or context.get("source_mode") != source_mode:
            raise ValueError("Notebook context does not match actual code/source mode")
    if not target.exists() and any(p.name != "notebook_run.json" for p in output.iterdir()):
        raise FileExistsError("Nonempty run without matching identity; choose a new RUN_TAG")
    write_json(target, identity)
    write_json(output / "preflight_private.json", preflight)
    return preflight, file_sha256(target)


def build_report(output, config):
    """Versioned report snapshots: later phases never overwrite prior reports."""
    output = Path(output)
    identity_hash = file_sha256(output / "identity_private.json")
    from .brain_support_verify import verify_saved_case
    records, native, audits = {}, {}, {}
    for alias in config["cases"]:
        path = output / "cases" / alias / "record.json"
        records[alias] = read_json(path) if path.is_file() else {"status": "NOT_RUN"}
        if path.is_file():
            if records[alias]["identity_sha256"] != identity_hash:
                raise ValueError("Support record identity differs")
            verify_files(path.parent, records[alias])
            if records[alias]["status"] == "SUPPORT_REVIEW_REQUIRED":
                audits[alias] = verify_saved_case(path.parent, records[alias], config)
    for alias in config["native_cases"]:
        path = output / "native" / alias / "record.json"
        native[alias] = read_json(path) if path.is_file() else {"status": "NOT_RUN"}
        if path.is_file():
            if native[alias]["identity_sha256"] != identity_hash:
                raise ValueError("Native report identity differs")
            verify_files(path.parent, native[alias])
    snapshot = {"identity_sha256": identity_hash, "cases": records, "native": native, "saved_output_audits": audits,
        "planned_source_patients": len(config["cases"]), "planned_source_volumes": len(config["cases"])*2,
        "planned_native_patients": len(config["native_cases"]), "planned_native_volumes": len(config["native_cases"])*2,
        "native_attempted_volumes": sum(len(r.get("visits", {})) for r in native.values()),
        "native_complete_review_required_volumes": sum(v["status"] == "COMPLETE_REVIEW_REQUIRED"
            for r in native.values() for v in r.get("visits", {}).values()),
        "native_failed_or_partial_volumes": sum(v["status"] != "COMPLETE_REVIEW_REQUIRED"
            for r in native.values() for v in r.get("visits", {}).values()),
        "source_completed_patients": sum(r["status"] == "SUPPORT_REVIEW_REQUIRED" for r in records.values()),
        "decision": "REVIEW_REQUIRED_NO_CLINICAL_PROMOTION", "confidence_intervals": "NOT_COMPUTED_N_LT_8"}
    target = output / "reports" / canonical_sha256(snapshot)[:16]
    target.mkdir(parents=True, exist_ok=True)
    rows, sections = [], []
    for alias, record in records.items():
        visits = record.get("visits", {})
        for role in ("pre", "post"):
            visit = visits.get(role, {})
            rows.append({"case": alias, "visit": role, "status": record["status"],
                "core_coverage": visit.get("core_coverage"), "core_gate": visit.get("core_coverage_gate", "NA"),
                "support_voxels": visit.get("counts", {}).get("support_voxels"),
                "remaining10_voxels": visit.get("remaining", {}).get("10mm", {}).get("counts", {}).get("roi_voxels"),
                "pair_status": record.get("paired_roi", {}).get("status", "NA")})
        figures = [f"../../cases/{alias}/{r}_support.png" for r in ("pre", "post")
                   if f"{r}_support.png" in record.get("files", {})]
        images = "".join(f'<a href="{p}"><img loading="lazy" src="{p}" width="95%"></a>' for p in figures)
        sections.append(f"<h2>{alias}: {html.escape(record['status'])}</h2>{images}")
    for alias, record in native.items():
        images = "".join(f'<a href="../../native/{alias}/{html.escape(p)}">{html.escape(p)}</a><br>'
                         for p in record.get("files", {}) if p.endswith(".png"))
        sections.append(f"<h2>Native {alias}: {html.escape(record['status'])}</h2>{images}")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    text = ("# Báo cáo support/ROI — cần review\n\n"
        f"Hoàn tất support {snapshot['source_completed_patients']}/{snapshot['planned_source_patients']} bệnh nhân; "
        f"dự kiến {snapshot['planned_source_volumes']} volume PRE/POST. Native là nhánh riêng: "
        f"{snapshot['planned_native_patients']} bệnh nhân, {snapshot['planned_native_volumes']} volume.\n\n"
        f"Native đã thử {snapshot['native_attempted_volumes']} volume; "
        f"xuất đủ ứng viên cần review {snapshot['native_complete_review_required_volumes']}; "
        f"fail/thiếu ứng viên {snapshot['native_failed_or_partial_volumes']}. Không đồng nghĩa đúng giải phẫu.\n\n"
        "Màu cyan: support nguồn; cam: envelope chỉ lấp lỗ kín; magenta: nhãn bệnh lý đã có. "
        "Màu xanh lá ở hàng cuối: support trừ nhãn bệnh lý và biên 10 mm.\n\n"
        "Core coverage ≥99% chỉ kiểm tra lõi u còn trong support. Chưa xác nhận biên toàn não, "
        "vùng mô lành, khoang mổ đầy đủ hay brain shift. Không có CI với dưới 8 bệnh nhân. "
        "ROI paired dùng POST là QC hồi cứu, tuyệt đối không phải điều kiện inference PRE-only.\n\n"
        "Trong export mode, cả PRE/POST ở frame PRE đã ghi, MRI đã normalize/clipping; "
        "không dùng zero intensity làm background và không register POST lần hai. "
        "Original mode giữ lưới riêng từng lần chụp.\n\n"
        "Native: xem nguyên bản mapping, rigid và affine; MI tốt hơn không đủ xác nhận đúng giải phẫu. "
        "Giới hạn FOV xét toàn support/nhãn gốc. Thiếu nguồn được ghi NOT_AVAILABLE.\n\n"
        "Xem summary.csv, gallery.html và report.json trong cùng thư mục. Quyết định: REVIEW_REQUIRED, "
        "chưa PROMOTE U2/D3 và chưa huấn luyện mô hình sinh.\n")
    gallery = '<!doctype html><meta charset="utf-8"><title>Support/ROI QC</title><style>body{max-width:1250px;margin:auto;font:17px sans-serif}img{margin:12px 0}h2{margin-top:40px}</style>'
    gallery += '<h1>Source support / pathology-excluded ROI</h1><p>Three planes; R screen-left axial/coronal. Proxies, not clinical truth.</p>' + "".join(sections)
    for name, data in (("summary.csv", buffer.getvalue()), ("REPORT_vi.md", text), ("gallery.html", gallery)):
        path = target / name
        payload = data.encode("utf-8")
        if path.exists() and path.read_bytes() != payload:
            raise FileExistsError("Report snapshot differs")
        if not path.exists():
            path.write_bytes(payload)
    snapshot["files"] = {name: file_sha256(target / name) for name in ("summary.csv", "REPORT_vi.md", "gallery.html")}
    write_json(target / "report.json", snapshot)
    return target


def run_phase(phase, *, dataset_root, output_dir, source_mode="export", nifti_root=None,
              native_root=None, config_path=None, repo_root=None):
    repo = Path(repo_root or Path(__file__).resolve().parents[1])
    cfg = read_json(config_path or repo / DEFAULT_CONFIG)
    output = Path(output_dir)
    preflight, identity_hash = prepare(dataset_root, output, cfg, repo, source_mode, nifti_root, native_root)
    print(f"{preflight['status']}: {sum(c['status'] == 'READY' for c in preflight['cases'].values())}/{len(cfg['cases'])} source patients", flush=True)
    if phase == "support":
        for alias in cfg["cases"]:
            record = process_case(preflight, alias, dataset_root, output / "cases" / alias, cfg, identity_hash)
            print(f"{alias}: {record['status']}", flush=True)
    elif phase == "native":
        from .brain_support_native import run_native_case
        for alias in cfg["native_cases"]:
            folder = output / "native" / alias
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "record.json"
            if path.exists():
                record = read_json(path)
                if record["identity_sha256"] != identity_hash:
                    raise ValueError("Native record identity differs")
                verify_files(folder, record)
            else:
                source = preflight["cases"][alias]
                if source["status"] != "READY":
                    record = {"case": alias, "status": "NOT_AVAILABLE", "visits": {}, "files": {},
                              "reason": "Support source not READY: " + source["status"]}
                else:
                    loaded = load_case_sources(preflight, alias) if native_root is not None else None
                    record = run_native_case(preflight, alias, loaded, native_root, folder, cfg)
                record["identity_sha256"] = identity_hash
                write_json(path, record)
            print(f"{alias} native: {record['status']}", flush=True)
    elif phase not in ("preflight", "report"):
        raise ValueError("Unknown pilot phase")
    report = build_report(output, cfg)
    print("Report snapshot: " + str(report), flush=True)
    failed = any(r["status"] == "INVALID_SOURCE" for r in preflight["cases"].values())
    if phase == "support":
        failed |= any(read_json(output / "cases" / a / "record.json")["status"] == "FAILED" for a in cfg["cases"])
    if phase == "native":
        failed |= any(read_json(output / "native" / a / "record.json")["status"] == "INVALID_SOURCE" for a in cfg["native_cases"])
    if failed:
        raise RuntimeError("One or more inputs/cases failed; saved records preserve reasons. Choose a fresh RUN_TAG after correcting inputs.")
    return {"preflight": preflight["status"], "report_dir": str(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("preflight", "support", "native", "report"))
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-mode", choices=("export", "original"), default="export")
    parser.add_argument("--nifti-root")
    parser.add_argument("--native-root")
    args = parser.parse_args()
    run_phase(args.phase, dataset_root=args.dataset_root, output_dir=args.output, source_mode=args.source_mode,
              nifti_root=args.nifti_root, native_root=args.native_root)


if __name__ == "__main__":
    main()
