"""Finalize saved cohort units without changing frozen numeric execution.

One legacy plotting return value is an UTF8 universal-newline digest whereas
other case artifact entries are raw-byte SHA256. Only that named manifest gets
the documented, sidecar-verified exception; MRI, PNG and unit JSON stay strict.
"""

import csv
import hashlib
import io
import json
from pathlib import Path

from . import brain_shift_cohort_figures as figures
from . import brain_shift_cohort_stats as statistics
from .brain_shift_audit import _checked
from .manifest import canonical_json, file_sha256, write_once_json

CSV_FIELDS = ("case", "stratum", "affected_side", "variant", "status", "na_reasons", "calibration_passed",
              "near_n", "far_heldout_n", "near_median_mm", "far_median_mm", "delta_median_mm", "delta_p90_mm")


def _text_hash(path):
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _object_hash(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _relative_file(root, relative):
    relative = Path(relative)
    path = (Path(root) / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Artifact path must stay inside its recorded run directory")
    return path


def verify_saved_artifact(root, relative, expected):
    """Verify raw hashes, allowing only legacy figures/manifest.json LF digest."""
    path = _relative_file(root, relative)
    name = path.relative_to(Path(root).resolve()).as_posix()
    raw = file_sha256(path)
    if raw == expected:
        return {"expected": expected, "raw_sha256": raw, "scheme": "raw_sha256"}
    if name == "figures/manifest.json":
        normalized = _text_hash(path)
        if normalized == expected:
            _checked(path)  # Require the original logical-hash sidecar as well.
            return {"expected": expected, "raw_sha256": raw, "UTF8_LF_sha256": normalized,
                    "scheme": "legacy_UTF8_LF_sha256_verified_sidecar"}
    raise ValueError(f"Saved artifact digest differs: {name}")


def _module_guard(repo, identity, module, name):
    relative = f"rhuh_synthesis/{name}.py"
    expected = identity["code_hashes_UTF8_LF"][relative]
    if (_text_hash(Path(repo) / relative) != expected
            or _text_hash(Path(module.__file__)) != expected):
        raise ValueError(f"Frozen execution module changed: {name}")
    return expected


def _load_frozen_cohort(root, repo):
    config, identity = _checked(root / "config.json"), _checked(root / "identity.json")
    parent = _checked(root / "parent_config.json")
    private = _checked(root / "cohort_private.json")
    aliases = [f"T{i:02d}" for i in range(1, 25)]
    if (config.get("status") != "frozen_diagnostic" or config.get("aliases") != aliases
            or identity.get("aliases") != aliases or identity.get("reference_case") != "T12"
            or config.get("reference_case") != "T12" or sorted(private.get("aliases", {})) != aliases):
        raise ValueError("Saved role aliases differ from the approved 24-case training cohort")
    if identity["config_sha256"] != _object_hash(config) or identity["parent_config_sha256"] != _object_hash(parent):
        raise ValueError("Saved config/parent does not match the frozen identity")
    for key, field in (("split", "split_sha256"), ("policy", "policy_sha256")):
        if file_sha256(private[key]) != identity[field]:
            raise ValueError("Frozen training roles or registration policy changed")
    split = json.loads(Path(private["split"]).read_text(encoding="utf-8"))
    policy = json.loads(Path(private["policy"]).read_text(encoding="utf-8"))
    accepted = sorted(set(split["roles"]["train"]["patients"]) - set(policy["excluded_training"]))
    if len(accepted) != 24 or private["aliases"] != dict(zip(aliases, accepted, strict=True)):
        raise ValueError("Private alias membership is not the frozen accepted training cohort")
    panels = [item["name"] for item in config["real_panel"]]
    if len(panels) != 6 or len(set(panels)) != 6:
        raise ValueError("Expected six frozen variants per patient")
    stats_hash = _module_guard(repo, identity, statistics, "brain_shift_cohort_stats")
    return config, identity, aliases, stats_hash


def _case_summary(root, alias, identity):
    folder = root / "cases" / alias
    report_path, failure_path = folder / "case_report.json", folder / "failure.json"
    verification = {"artifacts": {}, "case_report_raw_sha256": None}
    if report_path.exists():
        report = _checked(report_path)
        if report.get("case") != alias or report.get("cohort_identity") != identity:
            raise ValueError("Case report belongs to a different case/frozen cohort")
        verification["case_report_raw_sha256"] = file_sha256(report_path)
        if report.get("status") == "COMPLETE":
            if report.get("summary", {}).get("case") != alias:
                raise ValueError("Completed report has a missing/wrong case summary")
            case_identity = _checked(folder / "identity.json")
            if (case_identity.get("case") != alias
                    or case_identity.get("cohort_identity_sha256") != _object_hash(identity)):
                raise ValueError("Case source identity differs from frozen cohort")
            for name, expected in report["files"].items():
                verification["artifacts"][name] = verify_saved_artifact(folder, name, expected)
                if (name.startswith("automatic_units/") and name.endswith(".json")
                        and _checked(folder / name).get("identity") != case_identity):
                    raise ValueError("Saved numeric unit belongs to a different source identity")
            if failure_path.exists():
                failure = _checked(failure_path)
                if failure.get("case") != alias:
                    raise ValueError("Post-completion failure record has wrong case")
                verification["retained_post_completion_failure"] = {
                    "raw_sha256": file_sha256(failure_path), "status": failure.get("status"),
                    "handling": "verified complete report takes precedence; failure record preserved"}
            return report["summary"], verification
        if report.get("status") not in {"SOURCE_TECHNICAL_FAILURE", "CASE_TECHNICAL_FAILURE", "BUDGET_REVIEW"}:
            raise ValueError("Unexpected existing case status; do not turn it into missing data")
        for name, expected in report.get("files", {}).items():
            verification["artifacts"][name] = verify_saved_artifact(folder, name, expected)
        return {"case": alias, "status": report["status"], "reason": report.get("reason")}, verification
    if failure_path.exists():
        failure = _checked(failure_path)
        if failure.get("case") != alias or failure.get("status") not in {
                "SOURCE_TECHNICAL_FAILURE", "CASE_TECHNICAL_FAILURE", "BUDGET_REVIEW"}:
            raise ValueError("Invalid saved technical failure")
        if "cohort_identity" in failure and failure["cohort_identity"] != identity:
            raise ValueError("Failure record belongs to a different frozen cohort")
        if (folder / "identity.json").exists():
            case_identity = _checked(folder / "identity.json")
            if (case_identity.get("case") != alias
                    or case_identity.get("cohort_identity_sha256") != _object_hash(identity)):
                raise ValueError("Partial failed case has a different source/cohort identity")
            verification["checked_partial_unit_raw_sha256"] = {}
            for path in sorted((folder / "automatic_units").glob("*.json")):
                if _checked(path).get("identity") != case_identity:
                    raise ValueError("Partial failed numeric unit belongs to a different source")
                verification["checked_partial_unit_raw_sha256"][path.name] = file_sha256(path)
        verification["failure_raw_sha256"] = file_sha256(failure_path)
        return {"case": alias, "status": failure["status"], "reason": failure.get("reason")}, verification
    return {"case": alias, "status": "NOT_COMPLETED", "reason": "No completed case report or saved failure"}, verification


def _csv(cases, panels):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for case in cases:
        for name in panels:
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
    return stream.getvalue().encode("utf-8")


def _gallery(root, cases, repo, identity):
    path = root / "gallery/manifest.json"
    if path.exists():
        result = _checked(path)
        result["files"] = {**result["files"], "gallery/manifest.json": _text_hash(path)}
    else:
        directory = root / "gallery"
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError("An incomplete gallery exists; preserve it and use a new reporting directory")
        if directory.exists():
            raise FileExistsError("Existing empty gallery directory is preserved; choose a fresh reporting directory")
        _module_guard(repo, identity, figures, "brain_shift_cohort_figures")
        result = figures.render_cohort_gallery(root, cases)
    schemes = {}
    for relative, expected in result["files"].items():
        if relative == "gallery/manifest.json":
            # Same legacy producer contract, now normalized in a NEW gallery.json.
            raw, normalized = file_sha256(path), _text_hash(path)
            _checked(path)
            if expected not in {raw, normalized}:
                raise ValueError("Gallery manifest does not match its producer digest")
            schemes[relative] = {"expected": expected, "raw_sha256": raw, "UTF8_LF_sha256": normalized,
                "scheme": "raw_sha256" if expected == raw else "legacy_UTF8_LF_sha256_verified_sidecar"}
        else:
            schemes[relative] = verify_saved_artifact(root, relative, expected)
    for relative, expected in result.get("source_hashes", {}).items():
        verify_saved_artifact(root, relative, expected)
    result["files"] = {relative: item["raw_sha256"] for relative, item in schemes.items()}
    result["producer_hash_schemes"] = schemes
    return result, schemes


def finalize_saved_cohort(run_root, repo_root):
    """Verify and aggregate immutable outputs, without matching or editing cases."""
    root, repo = Path(run_root).resolve(), Path(repo_root).resolve()
    config, identity, aliases, stats_hash = _load_frozen_cohort(root, repo)
    case_dirs = root / "cases"
    if case_dirs.exists() and any(p.is_dir() and p.name not in aliases for p in case_dirs.iterdir()):
        raise ValueError("Case directory outside the frozen cohort is present")
    cases, schemes = [], {}
    for alias in aliases:
        summary, verification = _case_summary(root, alias, identity)
        cases.append(summary)
        schemes[alias] = verification
    result = statistics.summarize_cohort(cases, config["statistics"])
    result["identity"] = identity
    result["case_reports"] = {alias: item["case_report_raw_sha256"] for alias, item in schemes.items()
                              if item["case_report_raw_sha256"] is not None}
    reporting_hash = _text_hash(__file__)
    result["reporting_provenance"] = {"module_UTF8_LF_sha256": reporting_hash,
        "frozen_statistics_UTF8_LF_sha256": stats_hash,
        "numeric_case_outputs_changed": False,
        "hash_exception": "only named producer manifests, universal-newline digest plus valid sidecar"}
    gallery, gallery_schemes = _gallery(root, cases, repo, identity)
    csv_path = root / "patient_metrics.csv"
    payload = _csv(cases, [p["name"] for p in config["real_panel"]])
    if len(payload.decode("utf-8").splitlines()) != 145:
        raise ValueError("Patient metrics must retain 24 cases x six variants plus header")
    if csv_path.exists() and csv_path.read_bytes() != payload:
        raise FileExistsError("Existing cohort CSV differs; preserve it and use a new report run")
    if not csv_path.exists():
        with csv_path.open("xb") as stream:
            stream.write(payload)
    evidence = {"status": "VERIFIED_WITH_DOCUMENTED_LEGACY_MANIFEST_HASH_SCHEME", "cases": schemes,
        "gallery": gallery_schemes, "reporting_module_UTF8_LF_sha256": reporting_hash,
        "frozen_statistics_UTF8_LF_sha256": stats_hash,
        "patient_metrics_raw_sha256": file_sha256(csv_path),
        "scope": "integrity and unchanged frozen aggregation; not anatomical/clinical validation"}
    write_once_json(root / "verification/artifact_hash_schemes.json", evidence)
    write_once_json(root / "gallery.json", gallery)
    write_once_json(root / "cohort_report.json", result)
    return result
