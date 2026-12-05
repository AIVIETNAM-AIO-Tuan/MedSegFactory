"""Complete the saved TEXT3D P1 audit without resweeping geometry or training.

This consumes frozen TRAIN exports, source-bound engineer points, the saved
common F/U and existing weak p. A completed audit can conclude incompatibility
or uncertainty. It never changes targets, parent gates or historical records.
"""

import csv
import hashlib
import json
import math
import platform
import subprocess
import time
import traceback
from pathlib import Path

import nibabel as nib
import numpy as np
import scipy
from scipy import ndimage

from .centroid_geometry import centroid_ras
from .text3d_probe import digest, load_config, read_json, training_sources, write_json
from .text3d_target_audit import audit_target, summarize_dependencies, validate_anchor

REPEAT_CASES = frozenset(("T03", "T08", "T10", "T12", "T15", "T16"))


def _array_hash(value):
    """Historical z_consistency.array_sha256, without its model imports."""
    array = np.ascontiguousarray(value)
    result = hashlib.sha256(str((array.dtype.str, array.shape)).encode())
    result.update(array.tobytes())
    return result.hexdigest()


def _text_modes(path):
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    return {"RAW_BYTES": hashlib.sha256(raw).hexdigest(),
            "CANONICAL_UTF8_LF": hashlib.sha256(text.encode()).hexdigest(),
            "CANONICAL_UTF8_CRLF": hashlib.sha256(text.replace("\n", "\r\n").encode()).hexdigest()}


def _match_text(path, expected):
    modes = _text_modes(path)
    matches = [mode for mode, value in modes.items() if value == expected]
    if not matches:
        raise ValueError("Historical text digest differs: " + str(path))
    return {"path": str(path), "declared_sha256": expected,
            "match_mode": matches[0], "actual_raw_sha256": modes["RAW_BYTES"],
            "canonical_lf_sha256": modes["CANONICAL_UTF8_LF"]}


def _sidecar(path):
    checksum = Path(str(path) + ".sha256")
    fields = checksum.read_text(encoding="utf-8-sig").split()
    if not fields or len(fields[0]) != 64:
        raise ValueError("Missing or malformed historical checksum: " + str(checksum))
    return {**_match_text(path, fields[0]), "sidecar_sha256": digest(checksum)}


def _manifest(folder):
    path = folder / "files_sha256.json"
    entries = read_json(path)
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Downloaded CPU artifact manifest is empty")
    for name, expected in entries.items():
        candidate = (folder / name).resolve()
        if not candidate.is_relative_to(folder) or candidate == folder or digest(candidate) != expected:
            raise ValueError("Downloaded CPU artifact differs: " + str(name))
    for name in ("report.json", "identity_private.json"):
        if name not in entries:
            raise ValueError("CPU manifest does not bind " + name)
    return {"manifest_sha256": digest(path), "verified_files": len(entries), "entries": entries}


def _historical_chain(reference_run, repo, sources, cfg):
    """Bind p to the prior array hashes and exact export/split/policy lineage."""
    reference_run = Path(reference_run).resolve()
    old_path = reference_run / "train_cpu_audit.json"
    audit_path = reference_run.parent / "cpu_preflight_20261203_r2" / "train_cpu_audit.json"
    identity_path = reference_run.parent / "cref_probe_20261204_r2" / "identity.json"
    checks = {"reference_run_audit": _sidecar(old_path),
              "reference_hash_audit": _sidecar(audit_path),
              "representation_identity": _sidecar(identity_path)}
    audit, identity = read_json(audit_path), read_json(identity_path)
    checks["identity_to_audit"] = _match_text(audit_path, identity["audit_sha256"])
    checks["historical_config"] = _match_text(
        repo / "configs/experiments/EXP-2026-014-A1.json", audit["config_sha256"])
    checks["historical_code"] = {name: _match_text(repo / "rhuh_synthesis" / name, value)
                                 for name, value in audit["code_hashes"].items()}
    aliases = set(sources)
    rows = audit["margin"]["per_case"]
    if (set(rows) != aliases or set(identity["references"]) != aliases
            or set(identity["exports"]) != aliases):
        raise ValueError("Historical reference aliases differ from the complete frozen TRAIN roster")
    data = cfg["dataset"]
    if (identity["split_sha256"] != data["split_sha256"]
            or identity["policy_sha256"] != data["policy_sha256"]):
        raise ValueError("Historical references use another split or registration policy")
    if any(rows[name]["p_sha256"] != identity["references"][name] for name in aliases):
        raise ValueError("Historical weak-reference array hashes disagree")
    return rows, identity, checks


def _saved_domain(path, shape, affine):
    nii = nib.load(path)
    if (nii.shape != shape[::-1] or nii.header.get_xyzt_units()[0] != "mm"
            or not np.allclose(nii.affine, affine, rtol=0, atol=1e-5)):
        raise ValueError("Saved domain frame differs from bound TRAIN export: " + str(path))
    values = np.asarray(nii.dataobj).transpose(2, 1, 0)
    if not np.isin(values, (0, 1)).all():
        raise ValueError("Saved domain is not binary: " + str(path))
    return values.astype(bool, copy=False)


def _anchor(record, *, expected_source, alias, anchors_path):
    """Check the explicit P1 point disposition and evidence; never infer points."""
    if record is None:
        return {"valid": False, "audit_complete": False, "status": "MISSING_TRAIN_ANCHOR",
                "reasons": ["MISSING_TRAIN_ANCHOR"], "centre_ras_mm": None}
    checked = validate_anchor(record, source_npz_sha256=expected_source)
    reasons = list(checked["reasons"])
    evidence_path = record.get("evidence_png") if isinstance(record, dict) else None
    evidence_hash = record.get("evidence_png_sha256") if isinstance(record, dict) else None
    evidence = None
    evidence_verified = False
    if evidence_path:
        evidence = Path(evidence_path)
        evidence = evidence if evidence.is_absolute() else anchors_path.parent / evidence
        if not evidence.is_file() or digest(evidence) != evidence_hash:
            reasons.append("ANCHOR_EVIDENCE_HASH_MISMATCH")
        else:
            evidence_verified = True
    else:
        reasons.append("MISSING_ANCHOR_EVIDENCE_PATH")
    provided = dict(record) if isinstance(record, dict) else None
    extra_evidence = record.get("evidence", []) if isinstance(record, dict) else []
    if not isinstance(extra_evidence, list):
        reasons.append("INVALID_ADDITIONAL_ANCHOR_EVIDENCE")
    else:
        for item in extra_evidence:
            if not isinstance(item, dict) or not item.get("path") or not item.get("sha256"):
                reasons.append("INVALID_ADDITIONAL_ANCHOR_EVIDENCE")
                continue
            additional = Path(item["path"])
            additional = additional if additional.is_absolute() else anchors_path.parent / additional
            if not additional.is_file() or digest(additional) != item["sha256"]:
                reasons.append("ADDITIONAL_ANCHOR_EVIDENCE_HASH_MISMATCH")
    disposition = str(record.get("status", "PLACED")).upper() if isinstance(record, dict) else "INVALID"
    if disposition in ("UNCERTAIN", "REQUIRES_ANCHOR_REVIEW"):
        # An explicit unresolved visual assessment is a complete audit outcome,
        # but must still be bound to the same source/evidence, not a missing row.
        bound = (record.get("source_npz_sha256") == expected_source
                 and record.get("provenance") == "engineer_approximate"
                 and evidence_verified and not any("ADDITIONAL" in reason for reason in reasons))
        reason = record.get("reason")
        return {"valid": False, "audit_complete": bool(bound and isinstance(reason, str) and reason.strip()),
                "status": disposition, "reasons": [disposition] + ([] if bound else ["UNBOUND_UNCERTAIN_ANCHOR"]),
                "centre_ras_mm": None, "reason": reason, "evidence_png_sha256": evidence_hash,
                "provided_metadata": provided}
    if checked["uncertainty_mm"] is None or checked["uncertainty_mm"] < 4.:
        reasons.append("ANCHOR_UNCERTAINTY_BELOW_P1_PROTOCOL_FLOOR")
    repeat = checked.get("repeat_placement") or {}
    if alias in REPEAT_CASES and repeat.get("status") != "repeated":
        reasons.append("REQUIRED_REPEAT_PLACEMENT_NOT_COMPLETED")
    if repeat.get("status") == "repeated":
        centres = np.asarray(repeat["centres_ras_mm"], float)
        if checked["centre_ras_mm"] is not None and np.min(np.linalg.norm(
                centres - np.asarray(checked["centre_ras_mm"]), axis=1)) > 1e-6:
            reasons.append("PRIMARY_ANCHOR_ABSENT_FROM_REPEAT_RECORD")
        if repeat["max_pairwise_distance_mm"] > 6.:
            reasons.append("REPEAT_DISAGREEMENT_REQUIRES_ANCHOR_REVIEW")
    reasons = sorted(set(reasons))
    incomplete = {"ANCHOR_UNCERTAINTY_BELOW_P1_PROTOCOL_FLOOR", "REQUIRED_REPEAT_PLACEMENT_NOT_COMPLETED"}
    audited = (checked["valid"] and evidence_verified and not (set(reasons) & incomplete)
               and not any("ADDITIONAL" in reason for reason in reasons))
    return {**checked, "valid": not reasons, "audit_complete": bool(audited),
            "status": "VALID_TRAIN_ANCHOR" if not reasons else "REQUIRES_ANCHOR_REVIEW",
            "reasons": reasons, "evidence_png_sha256": evidence_hash,
            "evidence_path": str(evidence) if evidence is not None else None,
            "provided_metadata": provided}


def _fingerprint(arrays, p, parent, threshold):
    """Independent saved-p/core/ID3 statistics, without source intensity input."""
    spacing = np.linalg.norm(arrays["frame_affine"][:3, :3], axis=0)[::-1]
    voxel_ml = float(np.prod(spacing)) / 1000.
    cref = p >= threshold
    labels, count = ndimage.label(cref, structure=np.ones((3, 3, 3), bool))
    sizes = np.sort(np.bincount(labels.ravel())[1:])[::-1]
    measured = {"k_ml": float(np.isin(arrays["pre_label"], (1, 3)).sum()) * voxel_ml,
                "ret_ml": float((arrays["label"] == 3).sum()) * voxel_ml,
                "c_ref_ml": float(cref.sum()) * voxel_ml,
                "c_ref_component_count": int(count), "component_volumes_ml": (sizes * voxel_ml).tolist()}
    for key in ("k_ml", "ret_ml", "c_ref_ml"):
        if not math.isclose(measured[key], parent[key], rel_tol=0, abs_tol=1e-6):
            raise ValueError("Frozen reference/source statistics differ: " + key)
    expected = parent["c_ref_components"]
    if (int(count) != expected["count"] or len(sizes) != len(expected["volumes_ml"])
            or not np.allclose(sizes * voxel_ml, expected["volumes_ml"], rtol=0, atol=1e-6)):
        raise ValueError("Frozen C_ref connected-component fingerprint differs")
    return measured


def _csv(path, rows):
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                         for key, value in row.items()} for row in rows)


def run_p1_audit(run_cpu_path, dataset_root, reference_run, anchors_path, output_dir, *, repo_root=None, say=print):
    """Audit all frozen TRAIN cases using a new explicit engineer-points file.

    Does not regenerate p, source images, the completed geometry family, labels,
    model conditions/cache or weights. No public Boolean can open P2/P3.
    """
    began = time.perf_counter()
    cpu, dataset, reference, output = (Path(value).resolve() for value in
                                       (run_cpu_path, dataset_root, reference_run, output_dir))
    anchors_path = Path(anchors_path).resolve()
    repo = Path(repo_root or Path(__file__).resolve().parents[1]).resolve()
    protected = (cpu, dataset, reference, reference.parent / "cpu_preflight_20261203_r2",
                 reference.parent / "cref_probe_20261204_r2")
    if any(output == root or output.is_relative_to(root) for root in protected):
        raise ValueError("P1 output must be outside immutable source/reference/CPU runs")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("P1 run already has files; choose a fresh output tag")
    cfg = load_config(repo)
    sources = training_sources(dataset, cfg)
    if len(sources) != 24:
        raise ValueError("P1 requires the complete frozen 24-patient TRAIN roster")
    verified = _manifest(cpu)
    cpu_report, cpu_identity = read_json(cpu / "report.json"), read_json(cpu / "identity_private.json")
    if set(cpu_report["cases"]) != set(sources) or set(cpu_identity["aliases"]) != set(sources):
        raise ValueError("Saved CPU run is not the complete frozen TRAIN cohort")
    for key in ("dataset", "geometry", "representation", "source", "scenarios"):
        if cpu_identity["config"][key] != cfg[key]:
            raise ValueError("Saved CPU scientific configuration differs: " + key)
    parent_rows, reference_identity, lineage = _historical_chain(reference, repo, sources, cfg)
    anchor_bytes = anchors_path.read_bytes()
    anchors = json.loads(anchor_bytes.decode("utf-8-sig"))
    if (not isinstance(anchors, dict) or anchors.get("version") != "text3d-train-anchors-v1"
            or anchors.get("frame") != "registered_common_RAS_mm" or not isinstance(anchors.get("cases"), dict)
            or set(anchors["cases"]) - set(sources)):
        raise ValueError("Use an explicit source-bound TRAIN-only anchor document")
    json.dumps(anchors, allow_nan=False)  # Reject non-finite JSON before recording its immutable identity.
    output.mkdir(parents=True, exist_ok=True)
    sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    identity = {"scope": "P1_TRAIN_TARGET_AUDIT_NO_MODEL", "geometry_run": str(cpu),
                "geometry_manifest_sha256": verified["manifest_sha256"],
                "geometry_verified_files": verified["verified_files"], "dataset_root_private": str(dataset),
                "reference_run": str(reference), "reference_chain": lineage,
                "anchor_document_sha256": hashlib.sha256(anchor_bytes).hexdigest(),
                "anchor_document_metadata": {key: value for key, value in anchors.items() if key != "cases"},
                "git_sha": sha.stdout.strip(),
                "code_sha256": digest(Path(__file__)), "config": cfg,
                "code_hashes": {name: _text_modes(Path(__file__).resolve().parent / name) for name in
                                ("text3d_p1.py", "text3d_target_audit.py", "centroid_geometry.py", "text3d_probe.py")},
                "implementation_source_root": str(Path(__file__).resolve().parents[1]),
                "config_file_sha256": digest(repo / "configs/experiments/EXP-2026-014-A1-TEXT3D-PILOT.json"),
                "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                "scipy": scipy.__version__, "nibabel": nib.__version__},
                "protocol": {"minimum_uncertainty_mm": 4., "repeat_disagreement_review_mm": 6.,
                             "repeat_cases": sorted(REPEAT_CASES)},
                "clinical_annotation_claim": "ENGINEER_APPROXIMATE_NOT_EXPERT_GT"}
    write_json(output / "identity_private.json", identity)
    rows, table = {}, []
    for index, (alias, source) in enumerate(sources.items(), 1):
        say(f"P1 [{index}/24] {alias}: source/reference/anchor and unchanged target audit")
        record = {"case": alias, "audit_status": "ERROR", "data_ready": False}
        try:
            source_hash = digest(source)
            sidecar = read_json(source.with_suffix(".json"))
            saved = cpu_report["cases"][alias]
            if (source_hash != sidecar.get("npz_sha256") or source_hash != saved.get("source_npz_sha256")
                    or source_hash != reference_identity["exports"][alias]):
                raise ValueError("TRAIN export differs from sidecar, completed geometry or reference lineage")
            with np.load(source, allow_pickle=False) as archive:
                arrays = {key: archive[key] for key in ("pre_label", "pre_foreground", "frame_affine", "label")}
            shape, affine = arrays["pre_label"].shape, arrays["frame_affine"]
            for name, key in (("common_F", "commonF"), ("mask_domain_U", "mask_domain_U")):
                relative = f"cases/{alias}/{name}.nii.gz"
                if verified["entries"].get(relative) != saved.get("files", {}).get(name + ".nii.gz"):
                    raise ValueError("Saved domain is not bound by both manifest and case record")
                arrays[key] = _saved_domain(cpu / relative, shape, affine)
            p_path = reference / "d0/cavity_reference" / (alias + ".npz")
            with np.load(p_path, allow_pickle=False) as archive:
                p = archive["p"]
            p_hash = _array_hash(p)
            if p_hash != parent_rows[alias]["p_sha256"] or p_hash != reference_identity["references"][alias]:
                raise ValueError("Frozen p array differs from historical reference chain")
            fingerprint = _fingerprint(arrays, p, parent_rows[alias], cfg["geometry"]["c_ref_threshold"])
            anchor = _anchor(anchors["cases"].get(alias), expected_source=source_hash,
                             alias=alias, anchors_path=anchors_path)
            delta = (np.asarray(anchor["centre_ras_mm"]) - np.asarray(centroid_ras(
                np.isin(arrays["pre_label"], (1, 3)), affine))).tolist() if anchor["valid"] else None
            target = audit_target(arrays, p, delta_ras_mm=delta,
                                  margin_mm=cfg["geometry"]["fixed_margin_mm"],
                                  c_ref_threshold=cfg["geometry"]["c_ref_threshold"],
                                  min_coverage=cfg["geometry"]["min_coverage"],
                                  max_clip=cfg["geometry"]["max_clip_fraction"])
            domains = target.get("condition_support")
            additional = []
            if anchor["valid"]:
                if domains is None or domains["R_outside_U_voxels"] is None:
                    additional.append("CONDITION_DOMAIN_AUDIT_UNAVAILABLE")
                else:
                    if domains["R_outside_F_voxels"]:
                        additional.append("SHIFTED_R_EXCEEDS_SAVED_F")
                    if domains["R_outside_U_voxels"]:
                        additional.append("SHIFTED_R_EXCEEDS_SAVED_U")
            record.update(audit_status="AUDITED", anchor=anchor, delta_RAS_mm=delta, target=target,
                          source_npz_sha256=source_hash, source_sidecar_sha256=digest(source.with_suffix(".json")),
                          p_file_sha256=digest(p_path), p_array_sha256=p_hash, reference_fingerprint=fingerprint,
                          additional_reasons=additional,
                          data_ready=bool(anchor["valid"] and target["target_compatible"] and not additional))
        except Exception as error:  # noqa: BLE001 - preserve every TRAIN attempt and its explicit failure record
            record.update(reason=f"{type(error).__name__}: {error}", error_type=type(error).__name__)
            (output / (alias + "_traceback.txt")).write_text(traceback.format_exc(), encoding="utf-8")
        rows[alias] = record
        write_json(output / (alias + ".json"), record)
        target, anchor = record.get("target", {}), record.get("anchor", {})
        table.append({"case": alias, "audit_status": record["audit_status"],
                      "anchor_status": anchor.get("status"), "anchor_valid": anchor.get("valid", False),
                      "target_compatible": target.get("target_compatible", False), "data_ready": record["data_ready"],
                      "delta_RAS_mm": record.get("delta_RAS_mm"), "reasons": target.get("reasons", []),
                      "anchor_reasons": anchor.get("reasons", []),
                      "additional_reasons": record.get("additional_reasons", []), "error": record.get("reason"),
                      "coverage": target.get("coverage", {}), "condition_support": target.get("condition_support")})
    all_audited = len(rows) == 24 and all(row["audit_status"] == "AUDITED" for row in rows.values())
    complete = all_audited and all(row["anchor"]["audit_complete"] for row in rows.values())
    ready = complete and all(row["data_ready"] for row in rows.values())
    readiness = {"audit_attempts_complete": len(rows) == 24, "p1_audit_complete": complete,
                 "data_ready": ready, "training_enabled": False,
                 "status": "P1_AUDIT_COMPLETE_NOT_TRAINING_APPROVAL" if complete else "P1_AUDIT_INCOMPLETE",
                 "attempted": 24, "audited": sum(row["audit_status"] == "AUDITED" for row in rows.values()),
                 "anchors_usable": sum(row.get("anchor", {}).get("valid", False) for row in rows.values()),
                 "target_compatible": sum(row.get("target", {}).get("target_compatible", False)
                                          for row in rows.values()),
                 "data_ready_cases": sum(row["data_ready"] for row in rows.values()),
                 "parent_dependency": summarize_dependencies([row.get("target", {}) for row in rows.values()])}
    report = {"experiment": cfg["experiment"], "scope": "P1_ONLY_TRAIN_NOT_GENERALIZATION",
              "readiness": readiness, "cases": rows, "seconds": time.perf_counter() - began,
              "model_training_or_generation": "NOT_RUN"}
    _csv(output / "targets.csv", table)
    write_json(output / "p1_report.json", report)
    write_json(output / "files_sha256.json", {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()})
    say(f"P1 audit complete={complete}; audited={readiness['audited']}/24; "
        f"data_ready={readiness['data_ready_cases']}/24; neural phases remain blocked")
    return report
