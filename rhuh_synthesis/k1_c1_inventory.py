"""EXP-2026-023 C1: TRAIN-only inventory of the donor sequences, their geometry and the subtraction screening.
CPU only; reads accepted TRAIN members only (``joint_pixel_data._roster``); never opens DEV or TEST data.

Per member (pseudonymous alias TRnn, sorted accepted-TRAIN order):

- per visit (manifest ``pre``/``post``): presence of T1, T1ce, T2, FLAIR next to the manifest's T1ce; file SHA-256
  of each (T1ce and label checked against the manifest and the export sidecar; the others recorded as provenance);
  header grid (shape, zooms, affine hash, qform/sform codes) and whether the visit's sequences share one grid;
- native DICOM headers (one header per series, no pixel data) of the first two chronological studies: the T1-family
  series with and without a contrast tag and their slice thickness and spacing. Which native series a processed file
  came from is not recorded anywhere, so the T1/T1ce technical match stays ``unverified``; the card's partial-volume
  note is reported as the native thickness ratio (no threshold: the card gives none);
- on the export frame (PRE copied, POST moved by the export's rigid matrix, as K1's path does): the reproduction of
  the export's T1ce images, then ``k1_subtraction.subtraction_pair`` in modes ``ce`` (R_ce) and ``sub`` (R_sub), the
  VAE-input saturation over the signal-valid support and over the band (0, 16] mm outside H (POST ID 3 left out;
  W is not computed here and not left out), and the PRE-only retrieval key's validity.

R_ce / R_sub membership is reported in two layers: ``quantitative`` (every number of the card's screen passes, the
export and hashes verify, H is present, and for R_ce the four POST sequences needed to recompute W exist) and
``final``, which stays ``pending`` while the overlay checks (human reader), the W recomputation/QC and, for R_sub,
the native provenance of T1/T1ce are open. Per query, eligible donors are counted after the query's own exclusion.

Writes small JSON files to a private folder and refuses to overwrite them; the alias map is the only file with
patient IDs. Nothing printed names a patient.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from rhuh_qc.intensity import normalize_unit

from .core_signal import file_sha256, reproduces_export, sequences_in_frame, visit_files
from .joint_pixel_data import POLICY_SHA256, SPLIT_SHA256_LF, _arrays, _roster
from .k1_donor_bank import MIN_DONORS, retrieval_key
from .k1_subtraction import (
    REFERENCE,
    SCREEN_RULE,
    polarity_self_check,
    saturation_fraction,
    subtraction_pair,
)
from .scaffold import core_mask

EXPECTED_TRAIN = 24
SEQUENCE_NAMES = ("t1", "t1ce", "t2", "flair")
PRIVATE_ROOT = Path("data/RHUH-GBM/synthesis/EXP-2026-001")
NATIVE_ROOT = Path("data/RHUH-GBM/GC_manifest_RHUH-GBM_20260326")
BAND_MM = 16.0
HEADER_TAGS = ["StudyInstanceUID", "StudyDate", "SeriesDescription", "MRAcquisitionType", "SliceThickness",
               "SpacingBetweenSlices", "PixelSpacing", "ContrastBolusAgent", "ImageOrientationPatient"]
ID_PATTERN = re.compile(r"RHUH-\d+")


def _scrub(text):
    return ID_PATTERN.sub("<ID>", str(text))


def _grid(path):
    image = nib.load(str(path))
    header = image.header
    affine = np.asarray(image.affine, float)
    return {"shape": [int(n) for n in image.shape[:3]], "zooms": [round(float(z), 6) for z in header.get_zooms()[:3]],
            "affine_sha256": hashlib.sha256(np.round(affine, 6).tobytes()).hexdigest(),
            "qform_code": int(header["qform_code"]), "sform_code": int(header["sform_code"]),
            "orientation": "".join(nib.aff2axcodes(affine))}, affine


def visit_inventory(t1ce_path, manifest_visit):
    """Presence, SHA-256 and header grids of one visit's sequences and label; T1ce/label checked against the manifest."""
    t1ce_path = Path(t1ce_path)
    paths = visit_files(t1ce_path, SEQUENCE_NAMES)
    label_path = Path(str(t1ce_path)[: -len("_t1ce.nii.gz")] + "_segmentations.nii.gz")
    out = {"sequences": {}, "problems": []}
    grids = {}
    for name in SEQUENCE_NAMES:
        path = paths[name]
        if not path.is_file():
            out["sequences"][name] = {"present": False}
            continue
        grid, affine = _grid(path)
        grids[name] = (tuple(grid["shape"]), affine)
        out["sequences"][name] = {"present": True, "file_sha256": file_sha256(path), "grid": grid}
    entry = out["sequences"].get("t1ce", {})
    out["t1ce_matches_manifest"] = bool(entry.get("present")
                                        and entry["file_sha256"] == manifest_visit["t1ce"]["file_sha256"])
    out["label_matches_manifest"] = bool(label_path.is_file()
                                         and file_sha256(label_path) == manifest_visit["label"]["file_sha256"])
    shapes = {shape for shape, _ in grids.values()}
    reference = next(iter(grids.values()))[1] if grids else None
    out["same_grid"] = bool(grids) and len(shapes) == 1 and all(np.allclose(a, reference, atol=1e-4)
                                                                 for _, a in grids.values())
    if not out["t1ce_matches_manifest"]:
        out["problems"].append("T1CE_HASH_MISMATCH")
    if not out["label_matches_manifest"]:
        out["problems"].append("LABEL_HASH_MISMATCH")
    if not out["same_grid"]:
        out["problems"].append("SEQUENCES_NOT_ON_ONE_GRID")
    return out, paths


def _plane(orientation):
    try:
        values = [float(v) for v in orientation]
    except (TypeError, ValueError):
        return None
    if len(values) != 6:
        return None
    normal = np.cross(values[:3], values[3:])
    return ("sagittal", "coronal", "axial")[int(np.argmax(np.abs(normal)))]


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _header_row(ds):
    return {"study": str(getattr(ds, "StudyInstanceUID", "")), "date": str(getattr(ds, "StudyDate", "")),
            "description": str(getattr(ds, "SeriesDescription", "")),
            "acquisition": str(getattr(ds, "MRAcquisitionType", "")).upper(),
            "thickness_mm": _number(getattr(ds, "SliceThickness", None)),
            "spacing_mm": _number(getattr(ds, "SpacingBetweenSlices", None)),
            "pixel_mm": [_number(v) for v in getattr(ds, "PixelSpacing", [])] or None,
            "contrast_tag": bool(str(getattr(ds, "ContrastBolusAgent", "")).strip()),
            "plane": _plane(getattr(ds, "ImageOrientationPatient", None))}


def native_t1_headers(patient_dir):
    """Per chronological study (0, 1), the T1-family series (description has T1, not T2 or FLAIR) with and without a
    contrast tag. One header per series: the first DICOM member of each series ZIP (the archive TCIA ships), or the
    first ``.dcm`` of each extracted series folder when there is no ZIP; no pixel data is read and no archive hashed."""
    from zipfile import ZipFile

    import pydicom

    from rhuh_qc.dicom import _dicom_members

    patient_dir = Path(patient_dir)
    if not patient_dir.is_dir():
        return {"status": "NO_NATIVE_FOLDER", "visits": {}, "study_hashes": []}
    zips = sorted(patient_dir.rglob("*.zip"))
    folders = {}
    for path in sorted(patient_dir.rglob("*.dcm")):
        folders.setdefault(path.parent, path)
    counts = {"zip_archives": len(zips), "series_folders": len(folders), "source": "zip" if zips else "folders"}
    rows = []
    if zips:
        for path in zips:
            with ZipFile(path) as archive:
                members = _dicom_members(archive)
                if not members:
                    continue
                with archive.open(members[0]) as stream:
                    rows.append(_header_row(pydicom.dcmread(stream, stop_before_pixels=True,
                                                            specific_tags=HEADER_TAGS)))
    else:
        for first in folders.values():
            rows.append(_header_row(pydicom.dcmread(str(first), stop_before_pixels=True, specific_tags=HEADER_TAGS)))
    counts["series_read"] = len(rows)
    if not rows:
        return {"status": "NO_DICOM_HEADERS", "visits": {}, "study_hashes": [], **counts}
    studies = {}
    for row in rows:
        studies.setdefault(row["study"], set()).add(row["date"])
    if any(not uid or "" in dates for uid, dates in studies.items()):
        return {"status": "MISSING_STUDY_FIELDS", "visits": {}, "study_hashes": [], **counts}
    if any(len(dates) != 1 for dates in studies.values()):
        return {"status": "AMBIGUOUS_STUDY_DATES", "visits": {}, "study_hashes": [], **counts}
    ordered = sorted(studies, key=lambda uid: (next(iter(studies[uid])), uid))
    dates = [next(iter(studies[uid])) for uid in ordered]
    status = "OK" if len(dates) == len(set(dates)) else "STUDIES_SHARE_A_DATE"
    visits = {}
    for index, uid in enumerate(ordered[:2]):
        family = [r for r in rows if r["study"] == uid and "T1" in r["description"].upper()
                  and not any(tag in r["description"].upper() for tag in ("T2", "FLAIR"))]
        visits[str(index)] = {"t1ce": _choose([r for r in family if r["contrast_tag"]], prefer="3D"),
                              "t1": _choose([r for r in family if not r["contrast_tag"]], prefer="axial"),
                              "series_in_study": sum(r["study"] == uid for r in rows)}
    return {"status": status, "visits": visits, "studies": len(ordered), **counts,
            "study_hashes": sorted(hashlib.sha256(uid.encode()).hexdigest() for uid in ordered)}


def _choose(candidates, *, prefer):
    """The unique candidate, else the unique preferred one (``3D`` acquisition or ``axial`` plane), else ambiguous."""
    keep = ("description", "acquisition", "thickness_mm", "spacing_mm", "pixel_mm", "plane")
    out = {"candidates": len(candidates)}
    pick = None
    if len(candidates) == 1:
        pick = candidates[0]
    elif candidates:
        preferred = [c for c in candidates if (c["acquisition"] == "3D" if prefer == "3D" else c["plane"] == "axial")]
        if len(preferred) == 1:
            pick = preferred[0]
    out["status"] = "UNIQUE" if pick else ("NONE" if not candidates else "AMBIGUOUS")
    if pick:
        out.update({k: pick[k] for k in keep})
    return out


def _technical_match(native):
    """The T1/T1ce parameters of each visit as found in native headers; never a verified provenance."""
    out = {"provenance": "unverified (native series of the processed files not recorded)", "visits": {}}
    complete = native.get("status") == "OK"
    for visit in ("0", "1"):
        entry = native.get("visits", {}).get(visit)
        if not entry:
            out["visits"][visit] = {"parameters_found": False}
            complete = False
            continue
        t1, t1ce = entry["t1"], entry["t1ce"]
        found = (t1["status"] == "UNIQUE" and t1ce["status"] == "UNIQUE" and t1.get("thickness_mm") is not None
                 and t1ce.get("thickness_mm") is not None)
        complete &= found
        row = {"parameters_found": found}
        if found:
            row.update(t1_thickness_mm=t1["thickness_mm"], t1ce_thickness_mm=t1ce["thickness_mm"],
                       t1_spacing_mm=t1.get("spacing_mm"), t1ce_spacing_mm=t1ce.get("spacing_mm"),
                       t1_acquisition=t1["acquisition"], t1ce_acquisition=t1ce["acquisition"],
                       thickness_ratio_t1_over_t1ce=(t1["thickness_mm"] / t1ce["thickness_mm"]
                                                     if t1ce["thickness_mm"] else None))
        out["visits"][visit] = row
    out["parameters_found_both_visits"] = bool(complete)
    return out


def _summary_of(result):
    """The screening numbers of one ``subtraction_pair`` result, without maps."""
    record = dict(result.get("record") or {})
    keep = {k: record[k] for k in ("support", "N", "normalisation", "ncc_t1ce", "median_abs_d_time",
                                   "d_time_histogram_N", "saturation", "ncc_t1_t1ce", "median_abs_s",
                                   "median_abs_d_enh_exploratory", "checks", "support_overlap") if k in record}
    return {"status": result["status"], "reasons": result["reasons"], **keep}


def member_inventory(main_root, private_root, member, split_hash, manifest_entry, *, native_root):
    """The inventory record of one accepted TRAIN member (no patient ID inside)."""
    arrays, source = _arrays(private_root, member, split_hash)
    sidecar = json.loads((private_root / "export_v1/train" / f"{member}.json").read_text(encoding="utf-8"))
    rec = {"export": {"folder": "export_v1/train", "verified": True,
                      "sidecar_source_t1ce_matches_manifest": {
                          role: sidecar["source_hashes"][role]["t1ce"] == manifest_entry[role]["t1ce"]["file_sha256"]
                          for role in ("pre", "post")}},
           "problems": []}
    visits, paths = {}, {}
    for role in ("pre", "post"):
        t1ce_path = main_root / manifest_entry[role]["t1ce"]["path"]
        visits[role], paths[role] = visit_inventory(t1ce_path, manifest_entry[role])
        visits[role]["visit"] = manifest_entry[role]["visit"]
        rec["problems"] += [f"{role}:{p}" for p in visits[role]["problems"]]
    rec["visits"] = visits
    timing = manifest_entry.get("timing", {})
    rec["timing"] = {k: timing.get(k) for k in ("calendar_day_bin", "hours_stratum", "post_calendar_day_estimate",
                                                "collection_reported_window")}
    scanner = manifest_entry.get("scanner", {})
    rec["protocol"] = {"pre": [_scrub(s) for s in scanner.get("pre", [])],
                       "post": [_scrub(s) for s in scanner.get("post", [])],
                       "pre_differs_from_post": scanner.get("pre_differs_from_post")}
    rec["registration_qc"] = {"after_rigid": sidecar.get("qc_after_rigid"),
                              "displacement_mm_p95": (sidecar.get("displacement_mm") or {}).get("p95"),
                              "coverage": sidecar.get("coverage")}
    native = native_t1_headers(native_root / member)
    rec["native"] = {k: native.get(k) for k in ("status", "studies", "visits", "series_folders", "zip_archives",
                                                 "source", "series_read")}
    rec["technical_match_t1_t1ce"] = _technical_match(native)
    identity = {"study_hashes": native.get("study_hashes", []),
                "content": sorted({manifest_entry[r][k]["voxel_sha256"] for r in ("pre", "post") for k in ("t1ce", "label")}
                                  | {s["file_sha256"] for r in ("pre", "post")
                                     for s in visits[r]["sequences"].values() if s.get("present")})}
    frame = sidecar["frame"]
    have = {role: [n for n in ("t1", "t1ce") if visits[role]["sequences"][n]["present"]] for role in ("pre", "post")}
    volumes = {}
    pre_frame = sequences_in_frame(paths["pre"], {"frame": frame, "registration": {"matrix_ras": np.eye(4).tolist()}},
                                   names=tuple(have["pre"]))
    post_frame = sequences_in_frame(paths["post"], sidecar, names=tuple(have["post"]))
    for role, moved in (("pre", pre_frame), ("post", post_frame)):
        for name, value in moved.items():
            volumes[f"{role}_{name}"] = value
    pre_image = normalize_unit(volumes["pre_t1ce"][0], np.asarray(arrays["pre_foreground"], bool),
                               sidecar["windows"]["pre"])
    post_difference, post_foreground_equal = reproduces_export(post_frame, arrays, sidecar)
    rec["frame_reproduction"] = {
        "pre_t1ce_max_abs_diff": float(np.abs(pre_image - np.asarray(arrays["pre_image"], np.float32)).max()),
        "pre_foreground_equal": bool(np.array_equal(volumes["pre_t1ce"][1], arrays["pre_foreground"])),
        "post_t1ce_max_abs_diff": post_difference, "post_foreground_equal": post_foreground_equal}
    spacing = (1.0, 1.0, 1.0)
    label = np.asarray(arrays["pre_label"])
    h = core_mask(label)
    d_h = ndimage.distance_transform_edt(~h) if h.any() else None
    for mode in ("ce", "sub"):
        result = subtraction_pair(volumes, label, arrays["pre_foreground"], arrays["post_support"], spacing, mode)
        summary = _summary_of(result)
        if result["maps"] is not None and d_h is not None:
            band = (d_h > 0) & (d_h <= BAND_MM) & result["masks"]["signal_valid"] & (np.asarray(arrays["label"]) != 3)
            summary["saturation_band_0_16mm"] = {name: saturation_fraction(result["maps"][name], band)
                                                 for name in ("D_time", "D_enh") if name in result["maps"]}
            summary["band_voxels"] = int(band.sum())
        rec[mode] = summary
        del result
    try:
        key, key_record = retrieval_key(label, arrays["pre_foreground"], arrays["frame_affine"])
        rec["retrieval_key"] = {"valid": True, "values": [float(v) for v in key],
                                "a_touches_frame_edge": key_record["a_touches_frame_edge"]}
    except ValueError as error:
        rec["retrieval_key"] = {"valid": False, "reason": str(error)}
    rec["id3_voxels_post"] = int((np.asarray(arrays["label"]) == 3).sum())
    rec["h_voxels"] = int(h.sum())
    w_ready = all(visits["post"]["sequences"][n]["present"] for n in SEQUENCE_NAMES) and visits["post"]["same_grid"]
    rec["w"] = {"recomputable_from_post_sequences": bool(w_ready), "qc": "pending (not recomputed in the inventory)"}
    rec["overlay_qc"] = "pending (human reader)"
    rec["membership"] = _membership(rec)
    return rec, identity, source["source_sha256"]


def _membership(rec):
    base_ok = (not rec["problems"] and rec["export"]["verified"]
               and all(rec["export"]["sidecar_source_t1ce_matches_manifest"].values())
               and rec["h_voxels"] > 0 and rec["retrieval_key"]["valid"])
    ce_reasons = list(rec["problems"])
    if rec["h_voxels"] == 0:
        ce_reasons.append("NO_PRE_CORE")
    if rec["ce"]["status"] != "PASS_QUANTITATIVE":
        ce_reasons += [f"CE:{r}" for r in rec["ce"]["reasons"]] or [f"CE:{rec['ce']['status']}"]
    if not rec["w"]["recomputable_from_post_sequences"]:
        ce_reasons.append("W_NOT_RECOMPUTABLE")
    ce_ok = base_ok and rec["ce"]["status"] == "PASS_QUANTITATIVE" and rec["w"]["recomputable_from_post_sequences"]
    sub_reasons = list(ce_reasons)
    if rec["sub"]["status"] != "PASS_QUANTITATIVE":
        sub_reasons += [f"SUB:{r}" for r in rec["sub"]["reasons"]] or [f"SUB:{rec['sub']['status']}"]
    sub_ok = ce_ok and rec["sub"]["status"] == "PASS_QUANTITATIVE"
    params = rec["technical_match_t1_t1ce"]["parameters_found_both_visits"]
    return {"r_ce": {"quantitative": bool(ce_ok), "final": "pending", "reasons": ce_reasons},
            "r_sub": {"quantitative": bool(sub_ok), "native_parameters_found": bool(params),
                      "final": "pending", "reasons": sub_reasons + ([] if params else ["NATIVE_T1_T1CE_PARAMETERS_MISSING"])}}


def _duplicates(identities):
    """Identity fragments shared by two members: study hashes and content fingerprints."""
    owner, clashes = {}, []
    for alias, identity in identities.items():
        for kind in ("study_hashes", "content"):
            for value in identity[kind]:
                other = owner.setdefault((kind, value), alias)
                if other != alias:
                    clashes.append({"kind": kind, "members": sorted({other, alias})})
    return clashes


def _write_once(folder, files):
    folder.mkdir(parents=True, exist_ok=True)
    clashes = [name for name in files if (folder / name).exists()]
    if clashes:
        raise FileExistsError(f"Refusing to overwrite {clashes} in the inventory folder")
    for name, text in files.items():
        temporary = folder / (name + ".partial")
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, folder / name)


def run_inventory(main_root, out_dir, *, say=print):
    """Inventory every accepted TRAIN member, then write ``inventory.json``, ``summary.json``, ``alias_map.json``."""
    started = time.perf_counter()
    main_root = Path(main_root).resolve()
    private_root = main_root / PRIVATE_ROOT
    native_root = main_root / NATIVE_ROOT
    ok, phantom = polarity_self_check()
    if not ok:
        raise RuntimeError(f"Polarity phantom failed: {phantom}")
    members, hashes = _roster(private_root, SPLIT_SHA256_LF, POLICY_SHA256)
    if len(members) != EXPECTED_TRAIN:
        raise ValueError(f"Expected {EXPECTED_TRAIN} accepted TRAIN members, found {len(members)}")
    manifest = json.loads((private_root / "manifest/case_manifest.json").read_text(encoding="utf-8"))["patients"]
    aliases = {f"TR{i:02d}": member for i, member in enumerate(members, start=1)}
    records, identities, exports = {}, {}, {}
    for alias, member in aliases.items():
        began = time.perf_counter()
        try:
            records[alias], identities[alias], exports[alias] = member_inventory(
                main_root, private_root, member, hashes["split_sha256_lf"], manifest[member], native_root=native_root)
        except Exception as error:  # noqa: BLE001 - one member's failure is recorded, the others continue
            records[alias] = {"error": _scrub(f"{type(error).__name__}: {error}"),
                              "membership": {"r_ce": {"quantitative": False, "final": "pending",
                                                      "reasons": ["INVENTORY_ERROR"]},
                                             "r_sub": {"quantitative": False, "native_parameters_found": False,
                                                       "final": "pending", "reasons": ["INVENTORY_ERROR"]}}}
        say(f"{alias}: ce={records[alias].get('ce', {}).get('status')} sub={records[alias].get('sub', {}).get('status')}"
            f" ({time.perf_counter() - began:.0f} s)")
    clashes = _duplicates(identities)
    r_ce = sorted(a for a, r in records.items() if r["membership"]["r_ce"]["quantitative"])
    r_sub = sorted(a for a, r in records.items() if r["membership"]["r_sub"]["quantitative"])
    r_sub_params = sorted(a for a in r_sub if records[a]["membership"]["r_sub"]["native_parameters_found"])
    per_query = {alias: {"r_ce_donors_after_excluding_query": len([a for a in r_ce if a != alias]),
                         "r_sub_donors_after_excluding_query": len([a for a in r_sub if a != alias]),
                         "r_sub_with_native_parameters_after_excluding_query":
                             len([a for a in r_sub_params if a != alias]),
                         "final_qc_donors": 0}
                 for alias in aliases}
    summary = {
        "experiment": "EXP-2026-023", "part": "C1 TRAIN inventory", "date": "2026-12-13",
        "members": len(aliases), "split_sha256_lf": hashes["split_sha256_lf"], "policy_sha256": hashes["policy_sha256"],
        "screen_rule": SCREEN_RULE, "reference_region": REFERENCE, "polarity_phantom": phantom,
        "duplicates_across_members": clashes,
        "r_ce_quantitative": {"count": len(r_ce), "members": r_ce},
        "r_sub_quantitative": {"count": len(r_sub), "members": r_sub},
        "r_sub_quantitative_with_native_parameters": {"count": len(r_sub_params), "members": r_sub_params},
        "final_bank": {"count": 0, "why": "overlay QC (human reader), W recomputation/QC and, for R_sub, the native "
                                          "provenance of T1/T1ce are pending"},
        "per_query": per_query, "min_donors": MIN_DONORS,
        "dev_queries": "not opened; a DEV query would see every member of the locked bank (at most 24)",
        "c23_02_note": "C23-02 (proposal, not approved): with R_sub < 7 a TRAIN query cannot keep 6 donors; reported, "
                       "not decided here",
        "export_sha256": exports, "seconds": round(time.perf_counter() - started, 1)}
    _write_once(Path(out_dir), {
        "inventory.json": json.dumps(records, indent=1, sort_keys=True, allow_nan=False) + "\n",
        "summary.json": json.dumps(summary, indent=1, sort_keys=True, allow_nan=False) + "\n",
        "alias_map.json": json.dumps(aliases, indent=1, sort_keys=True) + "\n"})
    return summary, records
