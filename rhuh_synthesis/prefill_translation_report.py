"""Scoring, statistics, decision draft, galleries and report of EXP-2026-015 (card §14-§16, §18).

P5 reads each generated case's target only after its units exist, rebuilds the fixed ROIs (C, G_O, F_O,
outside F) and the deterministic references, and scores every unit from its saved NIfTI read back from
disk (never from memory). Metric version ``raw_unclipped_vs_V0_unclipped``: raw frame output (decoder
not clamped) against ``V0 = decode(Y)`` with the same unclipped decoder, on the 1 mm frame.

Statistics follow card §14: seeds are averaged within each patient first; MAE effects are log ratios
``l_i = log(MAE_X / MAE_Y)`` with the geometric relative estimand ``g = exp(mean l) - 1``; SSIM3D effects
are paired differences; decision bounds are Student-t (df 5), 98.333 % for B-A, C-B, D-B and 95 % for the
utility screen against ``FV0 = decode(S)``; computed in float64 from unrounded values. The patient
bootstrap (10 000, seed 20261208) and leave-one-out are descriptive only. Labels are a DRAFT for the
researcher's memo; the "no visible artifact" criterion stays PENDING until the arm-masked review.
"""
import html
import json
import math
import re
import time
from pathlib import Path

import numpy as np

from . import generator_diagnosis_r2_launch as L
from . import generator_diagnosis_r2_metrics as MET
from . import generator_diagnosis_r2_report as REP2
from . import generator_diagnostics_gpu as GPU
from . import generator_diagnostics_launch as L1
from . import generator_diagnostics_regions as GR
from . import prefill_translation_data as D
from . import prefill_translation_model as M

REGION_LABELS = {"C": 1, "G_O": 2, "F_O": 3, "outside_F": 4}
GUARD_KEYS = ("G_O_mae", "C_grad_err", "outside_F_source_mae")
STACK_IN, STACK_DPI = 1.1, 80
BASELINES = ("PRE_COPY", "PRE_FILL_COPY", "PRE_ROUNDTRIP", "FV0")
METRIC_VERSION = "raw_unclipped_vs_V0_unclipped"


# ---------------------------------------------------------------------------------------------- figures ----

def source_target_figure(path, inputs, post_image, zs, cfg):
    """P1 review figure of one fit pilot (TRAIN): PRE, PRE-fill source and registered POST at fixed slices."""
    rows = [REP2._row("PRE thật (TRAIN)", [inputs.pre["pre_image"][z, :, ::-1] for z in zs]),
            REP2._row("PRE-fill: nguồn sinh S (level_f 0,5)", [inputs.family.source[z, :, ::-1] for z in zs]),
            REP2._row("POST đã đăng ký: chỉ là đích huấn luyện, không vào điều kiện sinh",
                      [np.asarray(post_image)[z, :, ::-1] for z in zs])]
    return REP2.render_grid(path, rows, heads=[f"Axial z={z} · lát monitor" for z in zs], kinds=[0] * len(zs),
                            spacing=[float(v) for v in inputs.family.spacing],
                            title=f"{inputs.alias} — nguồn PRE-fill và đích POST ở các lát monitor cố định (P1)",
                            note="Ca TRAIN; ảnh PRE/POST là ảnh thật. Lát chọn từ lõi PRE trong các lát có ô O.",
                            window=tuple(cfg["review"]["window"]), error_window=tuple(cfg["review"]["error_window"]))


def _geometry(inputs):
    return {"centres": [int(v) for v in inputs.centres], "levels_z": [int(v) for v in inputs.levels_z],
            "spacing": [float(v) for v in inputs.family.spacing]}


# --------------------------------------------------------------------------------------------- scoring ----

def references(state, case):
    """Target, ROIs and deterministic references of one generated case, built after its units are saved."""
    cfg, vae = state.cfg, state.models["vae"]
    cell, batch = cfg["geometry"]["cell"], cfg["generation"]["batch"]
    inputs, latents = state.inputs[case], state.latents[case]
    family = inputs.family
    bundle = D.load_target(state.sources[case], case, state.source_exports[case]["npz_sha256"], inputs)
    Y = latents["Y"] if "Y" in latents else M.encode_mean(vae, GPU.grid_of(bundle.post_image, family), batch)
    _, O, eligible, _ = D.target_fields(inputs, bundle, cell)
    regions, record, common = D.score_regions(inputs, bundle, O, cell)
    frames, decode = {}, {}
    for name, latent in (("V0", Y), ("FV0", latents["S"]), ("PRE_ROUNDTRIP", latents["P"])):
        image, decode[name] = M.decode_unclipped(vae, latent, batch)
        frames[name] = GPU.to_frame(image, family)
    valid = state_frame_validity(family)
    refs = {"V0": frames["V0"], "P0": bundle.post_image, "F0": np.asarray(family.source, np.float32),
            "common_valid": common, "predicted": valid,
            "baselines": {"PRE_COPY": np.asarray(inputs.pre["pre_image"], np.float32),
                          "PRE_FILL_COPY": np.asarray(family.source, np.float32),
                          "PRE_ROUNDTRIP": frames["PRE_ROUNDTRIP"], "FV0": frames["FV0"]}}
    info = {"case": case, "regions": record, "O_cells": int(O.sum()), "eligible_slices": len(eligible),
            "decode_unclipped": decode, "target_flag": bundle.flag,
            "references": {"V0": "decode(Y), Y = s * meanEnc(registered POST), unclipped",
                           "FV0": "decode(S): PRE-fill VAE-mean roundtrip, unclipped (utility comparator)",
                           "P0": "registered POST on the export frame (secondary)"}}
    return refs, regions, info


def state_frame_validity(family):
    from .prefill_translation_run import frame_validity

    return frame_validity(family)


def _region_nifti(state, case, regions, refs, family):
    """Scoring ROI labels (C=1, G_O=2, F_O=3, outside F=4) and the V0/FV0 references; files keyed by role."""
    folder = state.output / "scores" / case
    labels = np.zeros(family.core.shape, np.uint8)
    for name, value in sorted(REGION_LABELS.items(), key=lambda item: -item[1]):
        labels[regions[name]] = value
    affine = np.asarray(family.frame_affine, float)
    roles = {"regions": L1._nifti(L._unique(state, folder / "regions.nii.gz"), labels, affine, kind="label")[0]}
    for name in ("V0", "FV0"):
        source = refs["V0"] if name == "V0" else refs["baselines"]["FV0"]
        written = L1._nifti(L._unique(state, folder / f"{name}_unclipped.nii.gz"), np.nan_to_num(source, nan=0.0),
                            affine, validity=np.isfinite(source))
        roles[name], roles[f"{name}_validity"] = written
    return roles


def zdiff(image, mask, valid):
    """Mean |I[z+1] - I[z]| over voxel pairs inside ``mask`` and ``valid`` in both slices (normalized intensity)."""
    both = mask[1:] & mask[:-1] & valid[1:] & valid[:-1]
    if both.sum() < MET.MIN_VOXELS:
        return None
    return float(np.abs(np.asarray(image[1:], np.float64) - image[:-1])[both].mean())


def _status(status, reason):
    """A metric status that keeps its NA reason (``NA: measured_under_500``)."""
    return status if status not in ("NA", "") else f"NA: {reason or 'unknown'}"


def unit_metrics(volume, volume_valid, refs, regions, spacing, *, composed=None, min_voxels=500):
    """Every metric of one output (or baseline) volume on the fixed ROIs; float64, unrounded, NA keeps its reason."""
    valid = np.asarray(volume_valid, bool) & np.isfinite(volume) & refs["predicted"]
    against_v0 = valid & refs["common_valid"]
    out = {"metric_version": METRIC_VERSION, "valid_voxels": int(valid.sum())}
    comparison = GR.Comparison(volume, refs["V0"], against_v0, (0.0, 1.0), texture=False)
    for name in ("C", "G_O", "F_O"):
        read = comparison.read(regions[name], min_voxels=min_voxels)
        out[f"{name}_mae"] = read["mae"]
        out[f"{name}_mae_status"] = _status(read["status"], read["na_reason"])
        out[f"{name}_ssim_axial_historical"] = read["ssim"]
        ssim = MET.ssim3d(volume, refs["V0"], against_v0, regions[name], spacing, min_voxels=min_voxels)
        out[f"{name}_ssim3d"] = ssim["ssim3d"]
        out[f"{name}_ssim3d_status"] = _status(ssim["ssim3d_status"], ssim["ssim3d_na_reason"])
    gradient = MET.gradient_error(volume, refs["V0"], against_v0, regions["C"], spacing, min_voxels=min_voxels)
    out["C_grad_err"] = gradient["grad_err_total"]
    out["C_grad_status"] = _status(gradient["grad_status"], gradient["grad_na_reason"])
    post = GR.Comparison(volume, refs["P0"], against_v0, (0.0, 1.0), texture=False).read(regions["C"],
                                                                                         min_voxels=min_voxels)
    out["C_mae_vs_P0"] = post["mae"]
    out["C_ssim3d_vs_P0"] = MET.ssim3d(volume, refs["P0"], against_v0, regions["C"], spacing,
                                       min_voxels=min_voxels)["ssim3d"]
    preserve = GR.Comparison(volume, refs["F0"], valid, (0.0, 1.0), texture=False).read(regions["outside_F"],
                                                                                         min_voxels=min_voxels)
    out["outside_F_source_mae"] = preserve["mae"]
    out["outside_F_status"] = _status(preserve["status"], preserve["na_reason"])
    inside = np.asarray(volume, np.float64)[valid]
    out.update(range_min=float(inside.min()) if inside.size else None,
               range_max=float(inside.max()) if inside.size else None,
               fraction_below_0=float((inside < 0).mean()) if inside.size else None,
               fraction_above_1=float((inside > 1).mean()) if inside.size else None,
               zdiff_F_O=zdiff(volume, regions["F_O"], valid), zdiff_F_O_V0=zdiff(refs["V0"], regions["F_O"], against_v0))
    if composed is not None:
        outside = ~refs["field"]
        out["composed_outside_F_max_abs"] = float(np.max(np.abs(np.asarray(composed, np.float64) - refs["F0"])[outside]))
        comp = GR.Comparison(composed, refs["V0"], refs["common_valid"] & np.isfinite(composed), (0.0, 1.0),
                             texture=False).read(regions["C"], min_voxels=min_voxels)
        out["composed_C_mae"] = comp["mae"]
        out["composed_C_ssim3d"] = MET.ssim3d(composed, refs["V0"], refs["common_valid"], regions["C"], spacing,
                                              min_voxels=min_voxels)["ssim3d"]
    return out


def mask_response(state, unit, raw, valid, refs):
    """Mean |control raw - main raw| inside and outside F (card §10: sensitivity only, never tuning)."""
    main = state.units.get(f"{unit['arm']}|{unit['case']}|s{unit['seed']}")
    out = {"mask_response_main": f"{unit['arm']}|{unit['case']}|s{unit['seed']}"}
    if not main or main.get("status") != "COMPLETE":
        return dict(out, mask_response_status="NA: main unit missing")
    main_raw, main_valid, _ = _read_unit(state, main)
    both = valid & main_valid & np.isfinite(raw) & np.isfinite(main_raw)
    difference = np.abs(np.asarray(raw, np.float64) - main_raw)
    for name, mask in (("F", refs["field"]), ("outside_F", ~refs["field"])):
        where = both & mask
        out[f"mask_response_{name}_mean_abs"] = float(difference[where].mean()) if where.any() else None
        out[f"mask_response_{name}_voxels"] = int(where.sum())
    return dict(out, mask_response_status="OK")


def _read_unit(state, record):
    """Raw frame, its validity and the composed frame of one unit, read back from the saved NIfTI files."""
    files = record["files"]
    raw = REP2._read_nifti(L._local_or_fetch(state, files["raw"]))
    valid = REP2._read_nifti(L._local_or_fetch(state, files["raw_validity"])) > 0
    composed = REP2._read_nifti(L._local_or_fetch(state, files["composed"]))
    return raw, valid, composed


def score_run(state):
    """P5: references per case (target read here for dev), unit and baseline metrics, statistics, decisions."""
    began = time.perf_counter()
    cfg = state.cfg
    units = [u for u in _planned(state)]
    files = []
    for case in state.generated:
        case_units = [u for u in units if u["case"] == case]
        pending = [u for u in case_units if u["key"] not in state.scores
                   and state.units.get(u["key"], {}).get("status") == "COMPLETE"]
        if not pending and f"BASELINE|{case}" in state.scores:
            continue
        state.say(f"P5 {case}: target read after generation; ROIs, V0/FV0 references, {len(pending)} units")
        refs, regions, info = references(state, case)
        family = state.inputs[case].family
        refs["field"] = np.asarray(family.field, bool)
        spacing = [float(v) for v in family.spacing]
        if f"BASELINE|{case}" not in state.scores:
            rows = {}
            for name, volume in refs["baselines"].items():
                rows[name] = unit_metrics(volume, np.isfinite(volume), refs, regions, spacing,
                                          min_voxels=cfg["metrics"]["min_voxels"])
            roles = _region_nifti(state, case, regions, refs, family)
            record = {"key": f"BASELINE|{case}", "case": case, "baselines": rows, "info": info,
                      "files": {role: L._rel(state, path) for role, path in roles.items()}}
            files += list(roles.values())
            path = L._write_json(state, f"scores/{case}/baselines.json", record)
            L._done(state, "score", record["key"], path, "COMPLETE")
            state.scores[record["key"]] = record
            files.append(path)
        for unit in pending:
            raw, valid, composed = _read_unit(state, state.units[unit["key"]])
            metrics = unit_metrics(raw, valid, refs, regions, spacing, composed=composed,
                                   min_voxels=cfg["metrics"]["min_voxels"])
            if unit["control"]:
                metrics.update(mask_response(state, unit, raw, valid, refs))
            record = dict(unit, status="COMPLETE", metrics=metrics, finite=state.units[unit["key"]]["finite"])
            path = L._write_json(state, f"scores/units/{unit['key'].replace('|', '_')}.json", record)
            L._done(state, "score", unit["key"], path, "COMPLETE")
            state.scores[unit["key"]] = record
            files.append(path)
        state.publish(files + [state.output / "completed.jsonl"])
        files = []
    analysis = analyze(state)
    files = _write_tables(state, analysis)
    state.analysis = analysis
    state.publish(files + [state.output / "completed.jsonl"])
    from .prefill_translation_run import _phase_done

    status = {"status": "COMPLETE", "pass": True, "decisions": {q: v["label"] for q, v in analysis["questions"].items()},
              "utility_B": analysis["utility"]["B"]["gate"], "seconds": time.perf_counter() - began}
    _phase_done(state, "P5", status)
    state.say(f"P5: decision draft {status['decisions']}; B utility gate {status['utility_B']}")
    return analysis


def _planned(state):
    from .prefill_translation_run import planned_units

    return planned_units(state.cfg)


# ------------------------------------------------------------------------------------------- statistics ----

SD_ZERO = 1e-12  # a sample SD at or below 1e-12 * max(1, |mean|) is float rounding of equal effects, i.e. zero


def t_bounds(values, critical):
    """Mean, sample SD and the two-sided Student-t interval ``mean +- critical sd / sqrt(n)`` (float64).

    A zero (up to float rounding, ``SD_ZERO``) or non-finite SD is DEGENERATE_VARIANCE/CI_NA (card §14).
    """
    values = np.asarray(values, np.float64)
    n = len(values)
    mean = float(values.mean()) if n else None
    sd = float(values.std(ddof=1)) if n > 1 else None
    if (n < 2 or sd is None or not math.isfinite(sd) or not math.isfinite(mean)
            or sd <= SD_ZERO * max(1.0, abs(mean))):
        return {"n": n, "mean": mean, "sd": sd, "lo": None, "hi": None, "status": "DEGENERATE_VARIANCE/CI_NA",
                "sd_zero_rule": f"sd <= {SD_ZERO:g} * max(1, |mean|)"}
    half = critical * sd / math.sqrt(n)
    return {"n": n, "mean": mean, "sd": sd, "lo": mean - half, "hi": mean + half, "status": "OK"}


def bootstrap(l, d, *, resamples, seed):
    """Descriptive patient bootstrap of mean log ratio and mean SSIM difference (percentile; undercovers at n=6)."""
    l, d = np.asarray(l, np.float64), np.asarray(d, np.float64)
    rng = np.random.default_rng(int(seed))
    index = rng.integers(0, len(l), size=(int(resamples), len(l)))
    ml, md = l[index].mean(axis=1), d[index].mean(axis=1)
    out = {"resamples": int(resamples), "seed": int(seed), "reading": "descriptive only; percentile CI undercovers"}
    for name, (low, high) in (("95", (2.5, 97.5)), ("98.333", (100 / 120, 100 - 100 / 120))):
        out[f"g_{name}"] = [float(math.expm1(np.percentile(ml, low))), float(math.expm1(np.percentile(ml, high)))]
        out[f"dssim_{name}"] = [float(np.percentile(md, low)), float(np.percentile(md, high))]
    return out


def patient_means(scores, arm, cases, seeds):
    """Per patient: seed-mean C MAE / SSIM3D; ``None`` when a seed, a unit or a metric is missing."""
    out = {}
    for case in cases:
        values = []
        for seed in seeds:
            record = scores.get(f"{arm}|{case}|s{seed}")
            metrics = (record or {}).get("metrics", {})
            if not record or metrics.get("C_mae") is None or metrics.get("C_ssim3d") is None:
                values = None
                break
            values.append((metrics["C_mae"], metrics["C_ssim3d"]))
        out[case] = None if values is None else {"mae": float(np.mean([v[0] for v in values])),
                                                 "ssim3d": float(np.mean([v[1] for v in values]))}
    return out


def baseline_means(scores, name, cases):
    out = {}
    for case in cases:
        metrics = scores.get(f"BASELINE|{case}", {}).get("baselines", {}).get(name, {})
        ok = metrics.get("C_mae") is not None and metrics.get("C_ssim3d") is not None
        out[case] = {"mae": metrics["C_mae"], "ssim3d": metrics["C_ssim3d"]} if ok else None
    return out


def contrast(candidate, comparator, cases, *, critical, cfg, level):
    """Patient-level paired effect of candidate vs comparator on C (card §14); INCOMPLETE without all patients."""
    floor = cfg["statistics"]["mae_floor"]
    rows, l, d, missing = [], [], [], []
    for case in cases:
        c, r = candidate.get(case), comparator.get(case)
        if c is None or r is None:
            missing.append(case)
            continue
        row = {"case": case, "mae_candidate": c["mae"], "mae_comparator": r["mae"], "ssim_candidate": c["ssim3d"],
               "ssim_comparator": r["ssim3d"], "d_ssim": c["ssim3d"] - r["ssim3d"],
               "mae_absolute_difference": c["mae"] - r["mae"]}
        if c["mae"] <= floor or r["mae"] <= floor:
            row.update(log_ratio=None, relative=None, note="MAE <= 1e-8: log ratio NA, absolute difference only")
            missing.append(case)
        else:
            row.update(log_ratio=math.log(c["mae"] / r["mae"]), relative=c["mae"] / r["mae"] - 1)
            l.append(row["log_ratio"])
            d.append(row["d_ssim"])
        rows.append(row)
    out = {"level": level, "critical": critical, "patients": rows, "n": len(l), "missing": missing,
           "complete": not missing and len(l) == len(cases)}
    if not l:
        return dict(out, status="INCOMPLETE_PRIMARY")
    lt, dt = t_bounds(l, critical), t_bounds(d, critical)
    relatives = [math.expm1(v) for v in l]
    out.update(log=lt, dssim=dt, g=math.expm1(lt["mean"]),
               g_lo=math.expm1(lt["lo"]) if lt["lo"] is not None else None,
               g_hi=math.expm1(lt["hi"]) if lt["hi"] is not None else None,
               mean_dssim=dt["mean"], dssim_lo=dt["lo"], dssim_hi=dt["hi"],
               arithmetic_relative={"mean": float(np.mean(relatives)), "median": float(np.median(relatives)),
                                    "min": float(np.min(relatives)), "max": float(np.max(relatives))},
               same_direction_better=sum(1 for a, b in zip(l, d) if a < 0 and b > 0),
               same_direction_worse=sum(1 for a, b in zip(l, d) if a > 0 and b < 0),
               mae_lower=sum(1 for a in l if a < 0), ssim_higher=sum(1 for b in d if b > 0),
               bootstrap=bootstrap(l, d, resamples=cfg["statistics"]["bootstrap_resamples"],
                                   seed=cfg["statistics"]["bootstrap_seed"]) if len(l) > 1 else None,
               leave_one_out=[{"left_out": row["case"], "g": math.expm1(float(np.mean([v for j, v in enumerate(l) if j != i]))),
                               "mean_dssim": float(np.mean([v for j, v in enumerate(d) if j != i]))}
                              for i, row in enumerate(r for r in rows if r["log_ratio"] is not None)] if len(l) > 1 else [])
    out["status"] = ("INCOMPLETE_PRIMARY" if not out["complete"]
                     else "DEGENERATE_VARIANCE/CI_NA" if "DEGENERATE" in lt["status"] + dt["status"] else "OK")
    return out


def _allowed(comparator, cfg):
    g = cfg["decision"]["guards"]
    return comparator * (1 + g["relative"]) if comparator > g["comparator_floor"] else comparator + g["absolute"]


def guards(scores, candidate, comparator, cases, seeds, cfg):
    """Per case-seed guards (card §15): G_O MAE, C gradient error, raw outside-F/source MAE, composed invariant."""
    g = cfg["decision"]["guards"]
    rows = []
    for case in cases:
        for seed in seeds:
            c = (scores.get(f"{candidate}|{case}|s{seed}") or {}).get("metrics")
            if comparator in D.ARMS:
                r = (scores.get(f"{comparator}|{case}|s{seed}") or {}).get("metrics")
            else:
                r = scores.get(f"BASELINE|{case}", {}).get("baselines", {}).get(comparator)
            row = {"case": case, "seed": seed, "candidate": candidate, "comparator": comparator}
            if c is None or r is None:
                rows.append(dict(row, status="NA", reason="missing unit or comparator"))
                continue
            checks = {}
            for key in ("G_O_mae", "C_grad_err"):
                if c.get(key) is None or r.get(key) is None:
                    checks[key] = None
                else:
                    checks[key] = c[key] <= _allowed(r[key], cfg)
            if c.get("outside_F_source_mae") is None or r.get("outside_F_source_mae") is None:
                checks["outside_F_source_mae"] = None
            else:
                checks["outside_F_source_mae"] = (c["outside_F_source_mae"] - r["outside_F_source_mae"]
                                                  <= max(g["relative"] * r["outside_F_source_mae"], g["absolute"]))
            value = c.get("composed_outside_F_max_abs")
            checks["composed_outside_F"] = None if value is None else value <= g["composed_outside_f_max_abs"]
            status = "NA" if any(v is None for v in checks.values()) else ("PASS" if all(checks.values()) else "FAIL")
            rows.append(dict(row, **{f"guard_{k}": v for k, v in checks.items()}, status=status,
                             values={key: (c.get(key), r.get(key)) for key in GUARD_KEYS}))
    statuses = [row["status"] for row in rows]
    return {"rows": rows, "pass": bool(statuses) and all(s == "PASS" for s in statuses),
            "complete": bool(statuses) and all(s != "NA" for s in statuses),
            "failures": sum(s == "FAIL" for s in statuses), "patient_means": _guard_means(rows, cases, cfg),
            "rule": "every case-seed must pass; seed means never hide a failing seed (card §15)"}


def _guard_means(rows, cases, cfg):
    """Descriptive patient means of the guarded quantities (the decision uses the case-seed rows)."""
    g, out = cfg["decision"]["guards"], []
    for case in cases:
        mine = [row for row in rows if row["case"] == case and "values" in row]
        entry = {"case": case, "seeds": len(mine)}
        for key in GUARD_KEYS:
            pairs = [row["values"][key] for row in mine]
            if not pairs or any(a is None or b is None for a, b in pairs):
                entry[key] = None
                continue
            cand, comp = float(np.mean([a for a, _ in pairs])), float(np.mean([b for _, b in pairs]))
            limit = (comp + max(g["relative"] * comp, g["absolute"]) if key == "outside_F_source_mae"
                     else _allowed(comp, cfg))
            entry[key] = {"candidate": cand, "comparator": comp, "within": cand <= limit}
        out.append(entry)
    return out


def utility_gate(stats, guard, cfg):
    """FV0 utility screen (card §15): quantitative criteria; the visible-artifact criterion is left to review."""
    u = cfg["decision"]["utility"]
    if stats["status"] != "OK" or not guard["complete"]:
        return {"criteria": {}, "gate": "INCOMPLETE" if stats["status"] != "DEGENERATE_VARIANCE/CI_NA" else "CI_NA"}
    criteria = {"g_le_minus_10pct": stats["g"] <= u["g_max"], "dssim_ge_0.03": stats["mean_dssim"] >= u["dssim_min"],
                "g_upper95_lt_0": stats["g_hi"] < 0, "dssim_lower95_gt_0": stats["dssim_lo"] > 0,
                "same_direction_ge_5": stats["same_direction_better"] >= u["same_direction_min"],
                "guards": bool(guard["pass"])}
    gate = "PASS_PENDING_ARTIFACT_REVIEW" if all(criteria.values()) else "FAIL"
    return {"criteria": criteria, "gate": gate}


def _worse_beyond(stats, g_bound, dssim_bound):
    """Descriptive: both intervals lie wholly on the worse side of the bound (the memo, not the draft, rejects)."""
    if stats.get("g_lo") is None or stats.get("dssim_hi") is None:
        return None
    return bool(stats["g_lo"] > g_bound and stats["dssim_hi"] < dssim_bound)


def _q_input(stats, guard, cfg):
    """Q_INPUT (B-A, card §15): 98.333 % bounds, effect, direction count and guards; never an automatic REJECT."""
    q = cfg["decision"]["q_input"]
    if stats["status"] != "OK" or not guard["complete"]:
        return "INCONCLUSIVE", stats["status"] if stats["status"] != "OK" else "GUARD_INCOMPLETE", {}
    criteria = {"g_le_minus_10pct": stats["g"] <= q["g_max"], "dssim_ge_0.03": stats["mean_dssim"] >= q["dssim_min"],
                "g_upper_le_minus_10pct": stats["g_hi"] <= q["g_max"], "dssim_lower_ge_0.03": stats["dssim_lo"] >= q["dssim_min"],
                "same_direction_ge_5": stats["same_direction_better"] >= q["same_direction_min"],
                "guards": bool(guard["pass"])}
    if all(criteria.values()):
        return "ENGINEERING_SIGNAL_FOR_FOLLOWUP", "all criteria met (pending the arm-masked review)", criteria
    if criteria["g_upper_le_minus_10pct"] and criteria["dssim_lower_ge_0.03"]:
        return "ITERATE", "the 98.333 % bounds meet the effect; the direction count or a guard does not", criteria
    return "INCONCLUSIVE", "a 98.333 % bound crosses the meaningful boundary (card §15)", criteria


def _noninferior(stats, guard, utility, cfg, *, adaptation_flag=None):
    """Q_CONDITION / Q_DROP one-sided engineering noninferiority screen (card §15) with the candidate's own
    FV0 utility screen; a Q_DROP without a signal under ``D_STILL_ADAPTING`` is INCONCLUSIVE_ADAPTATION_BUDGET."""
    n = cfg["decision"]["noninferior"]
    ok = stats["status"] == "OK" and guard["complete"]
    criteria = {} if not ok else {
        "g_upper_lt_5pct": stats["g_hi"] < n["g_upper_max"], "dssim_lower_gt_minus_0.01":
            stats["dssim_lo"] > n["dssim_lower_min"], "guards": bool(guard["pass"]),
        "candidate_utility": utility["gate"] == "PASS_PENDING_ARTIFACT_REVIEW"}
    if ok and all(criteria.values()):
        return "ENGINEERING_SIGNAL_FOR_FOLLOWUP", "noninferior within the engineering margin (pending review)", criteria
    if adaptation_flag:
        reason = (f"{adaptation_flag}: D was still adapting at 500 updates; no conclusion that a clean PRE "
                  "condition is required (card §12)")
        return "INCONCLUSIVE_ADAPTATION_BUDGET", reason, criteria
    if not ok:
        return "INCONCLUSIVE", stats["status"] if stats["status"] != "OK" else "GUARD_INCOMPLETE", criteria
    if criteria["g_upper_lt_5pct"] and criteria["dssim_lower_gt_minus_0.01"] and criteria["guards"]:
        return "INCONCLUSIVE_FOR_USEFUL_RECIPE", "noninferior to B but the candidate's own FV0 screen fails", criteria
    failed = ", ".join(key for key, value in criteria.items() if not value)
    return "INCONCLUSIVE", f"noninferiority not shown in this pilot ({failed})", criteria


def analyze(state):
    """Contrasts, utility screens, guards and the three-question decision draft from the saved scores."""
    cfg, scores = state.cfg, state.scores
    dev, seeds = list(cfg["cohort"]["dev"]), list(cfg["generation"]["seeds"])
    st = cfg["statistics"]
    means = {arm: patient_means(scores, arm, dev, seeds) for arm in D.ARMS}
    fv0 = baseline_means(scores, "FV0", dev)
    contrasts = {}
    for cand, ref in st["contrasts"]:
        stats = contrast(means[cand], means[ref], dev, critical=st["t_critical_98333"], cfg=cfg, level="98.333")
        stats["guards"] = guards(scores, cand, ref, dev, seeds, cfg)
        stats["primary"] = [cand, ref] in st["primary_contrasts"]
        contrasts[f"{cand}-{ref}"] = stats
    utility = {}
    for arm in D.ARMS:
        stats = contrast(means[arm], fv0, dev, critical=st["t_critical_95"], cfg=cfg, level="95")
        guard = guards(scores, arm, "FV0", dev, seeds, cfg)
        utility[arm] = dict(stats, guards=guard, **utility_gate(stats, guard, cfg))
    flag = state.status.get("P3", {}).get("adaptation_flag")
    useful = utility["B"]["gate"] == "PASS_PENDING_ARTIFACT_REVIEW"
    q, n = cfg["decision"]["q_input"], cfg["decision"]["noninferior"]
    questions = {}
    for name, key in (("Q_INPUT", "B-A"), ("Q_CONDITION", "C-B"), ("Q_DROP", "D-B")):
        stats = contrasts[key]
        flags = [flag] if name == "Q_DROP" and flag else []
        if not useful:
            label, reason, criteria = ("INCONCLUSIVE_FOR_USEFUL_RECIPE",
                                       f"B utility gate {utility['B']['gate']}: no positive label (card §15)", {})
            if flags:
                reason += f"; {flag}: D was still adapting at 500 updates (no conclusion about a clean PRE condition)"
        elif name == "Q_INPUT":
            label, reason, criteria = _q_input(stats, stats["guards"], cfg)
        else:
            label, reason, criteria = _noninferior(stats, stats["guards"], utility[key[0]], cfg,
                                                   adaptation_flag=flag if name == "Q_DROP" else None)
        bounds = (q["g_max"], q["dssim_min"]) if name == "Q_INPUT" else (n["g_upper_max"], n["dssim_lower_min"])
        questions[name] = {"contrast": key, "label": label, "reason": reason, "criteria": criteria, "flags": flags,
                           "worse_beyond_bound_descriptive": _worse_beyond(stats, *bounds), "draft": True,
                           "reject_rule": "REJECT_THIS_RECIPE_WITHIN_BUDGET is the researcher's memo decision"}
    pilots = {arm: {case: {metric: [((scores.get(f"{arm}|{case}|s{s}") or {}).get("metrics") or {}).get(metric)
                                    for s in seeds] for metric in ("C_mae", "C_ssim3d")}
                    for case in cfg["cohort"]["pilots"]} for arm in D.ARMS}
    controls = {key: (scores.get(key) or {}).get("metrics") for key in
                [u["key"] for u in _planned(state) if u["control"]]}
    return {"metric_version": METRIC_VERSION, "dev": dev, "seeds": seeds, "patient_means": means, "fv0": fv0,
            "contrasts": contrasts, "utility": utility, "questions": questions, "adaptation_flag": flag,
            "pilots_reported_separately": pilots, "mask_controls": controls,
            "denominators": _denominators(state),
            "reading": ("engineering screen on six historical TRAIN cases (seen by K1/I12/R3); not a validation, "
                        "clinical noninferiority or real-data substitution claim")}


def _denominators(state):
    counts = {}
    for unit in _planned(state):
        status = state.units.get(unit["key"], {}).get("status", "NOT_RUN")
        counts[status] = counts.get(status, 0) + 1
    scored = sum(1 for u in _planned(state) if u["key"] in state.scores)
    return {"planned": len(_planned(state)), "by_status": counts, "scored": scored}


def _write_tables(state, analysis):
    files = []
    unit_rows = []
    for key, record in sorted(state.scores.items()):
        if key.startswith("BASELINE|"):
            for name, metrics in record["baselines"].items():
                unit_rows.append(dict(kind="baseline", key=key, case=record["case"], name=name, **metrics))
        else:
            unit_rows.append(dict(kind="unit", key=key, case=record["case"], arm=record["arm"], seed=record["seed"],
                                  control=record.get("control"), **record["metrics"]))
    files.append(L._write_csv(state, "scores/units.csv", unit_rows))
    contrast_rows = []
    for name, stats in list(analysis["contrasts"].items()) + [(f"{a}-FV0", s) for a, s in analysis["utility"].items()]:
        contrast_rows.append({"contrast": name, "level": stats["level"], "status": stats["status"], "n": stats["n"],
                              "g": stats.get("g"), "g_lo": stats.get("g_lo"), "g_hi": stats.get("g_hi"),
                              "mean_dssim": stats.get("mean_dssim"), "dssim_lo": stats.get("dssim_lo"),
                              "dssim_hi": stats.get("dssim_hi"), "same_direction_better": stats.get("same_direction_better"),
                              "guards_pass": stats["guards"]["pass"], "guards_complete": stats["guards"]["complete"],
                              "gate": stats.get("gate")})
    files.append(L._write_csv(state, "scores/contrasts.csv", contrast_rows))
    patient_rows = [dict(contrast=name, level=stats["level"], **row)
                    for name, stats in list(analysis["contrasts"].items()) + [(f"{a}-FV0", s)
                                                                             for a, s in analysis["utility"].items()]
                    for row in stats["patients"]]
    files.append(L._write_csv(state, "scores/patients.csv", patient_rows))
    files.append(L._write_json(state, "scores/analysis.json", analysis))
    return files


def _write_order(path):
    """(session, attempt) of a run file name: ``x.json`` (1, 1), ``x_s2.json`` (2, 1), ``x_s2_attempt3.json`` (2, 3)."""
    session = re.search(r"_s(\d+)(?:_attempt\d+)?$", path.stem)
    attempt = re.search(r"_attempt(\d+)$", path.stem)
    return int(session.group(1)) if session else 1, int(attempt.group(1)) if attempt else 1


def summarize_run(root):
    """Phase statuses (last completion line per phase) and the latest decision draft of a run folder copied
    from Drive: the CLI ``--summarize``. Reads files only; nothing is recomputed."""
    root = Path(root)
    manifest = root / "completed.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"{manifest} is missing: not an EXP-2026-015 run folder")
    phases, kinds = {}, {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            kinds[entry["kind"]] = kinds.get(entry["kind"], 0) + 1
            if entry["kind"] == "phase":
                phases[entry["key"]] = entry
    status = {}
    for phase, entry in sorted(phases.items()):
        record = json.loads((root / entry["path"]).read_text(encoding="utf-8"))["status"]
        status[phase] = {key: record.get(key) for key in ("status", "pass", "decisions", "utility_B", "counts",
                                                           "updates_used", "adaptation_flag", "error") if key in record}
    analyses = sorted((root / "scores").glob("analysis*.json"), key=_write_order)
    out = {"run": root.name, "completion_lines": kinds, "phases": status, "analysis_file": None}
    if analyses:
        analysis = json.loads(analyses[-1].read_text(encoding="utf-8"))
        out.update(analysis_file=analyses[-1].relative_to(root).as_posix(),
                   utility_gates={arm: item.get("gate") for arm, item in analysis["utility"].items()},
                   adaptation_flag=analysis.get("adaptation_flag"),
                   questions={name: {key: item.get(key) for key in ("contrast", "label", "reason", "flags")}
                              for name, item in analysis["questions"].items()},
                   denominators=analysis.get("denominators"),
                   reading="DRAFT labels; the artifact criterion stays PENDING until the arm-masked review")
    return out


def _md_cell(text):
    """One Markdown table cell: pipes escaped, line breaks flattened."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def show_review(state):
    """Notebook view, display only: the draft answers to the three questions, then the review-seed arm-masked
    galleries, axial stacks and worst-case galleries inline; the other seeds' galleries are listed by path."""
    from IPython.display import Image, Markdown, display

    summary = summarize_run(state.output)
    lines = ["| Câu hỏi | Contrast | Nhãn nháp | Lý do |", "|---|---|---|---|"]
    lines += [f"| {name} | {_md_cell(item['contrast'])} | {_md_cell(item['label'])} | {_md_cell(item['reason'])} |"
              for name, item in (summary.get("questions") or {}).items()]
    display(Markdown(f"Cổng tiện ích B so FV0: **{(summary.get('utility_gates') or {}).get('B')}** · cờ thích nghi: "
                     f"{summary.get('adaptation_flag')} · nhãn là bản nháp, quyết định do researcher viết.\n\n"
                     + "\n".join(lines)))
    folder, seed = state.output / "review", state.cfg["review"]["seed"]
    shown = [*sorted(folder.glob(f"gallery_s{seed}_*.png")), *sorted(folder.glob(f"axial_stack_s{seed}_*.png")),
             *sorted(folder.glob("worst_*.png"))]
    for path in shown:
        display(Markdown(f"`{path.relative_to(state.output).as_posix()}`"))
        display(Image(filename=str(path)))
    listed = sorted(p.relative_to(state.output).as_posix() for p in folder.glob("gallery_s*.png") if p not in shown)
    if listed:
        display(Markdown("Gallery các seed khác (trên Drive, không hiện ở đây): " + ", ".join(f"`{p}`" for p in listed)))
    return {"shown": [p.relative_to(state.output).as_posix() for p in shown], "listed": listed,
            "questions": summary.get("questions")}


# ---------------------------------------------------------------------------------------------- review ----

def arm_codes(cfg, case):
    """Arm-masked codes of one case from the review RNG (decoded only after the review)."""
    rng = np.random.default_rng([int(cfg["review"]["arm_code_seed"]), *map(ord, case)])
    order = rng.permutation(len(D.ARMS))
    return {f"X{i + 1}": D.ARMS[j] for i, j in enumerate(order)}


def worst_units(state):
    """Public rule (card §16): per arm, the scored learned unit with the largest C MAE against V0 (ties: case,
    then seed). Added to, never replacing, the planned sets; shown under the case's masked code."""
    out = []
    for arm in D.ARMS:
        rows = sorted((-record["metrics"]["C_mae"], record["case"], record["seed"], key)
                      for key, record in state.scores.items()
                      if not key.startswith("BASELINE|") and record.get("arm") == arm and not record.get("control")
                      and (record.get("metrics") or {}).get("C_mae") is not None)
        if rows:
            value, case, seed, key = rows[0]
            out.append({"arm": arm, "case": case, "seed": int(seed), "key": key, "C_mae": -value})
    return out


def review_run(state):
    """P6 (card §16): arm-masked galleries for every case and seed (seed 11: 8 cases x 4 arms = 32 sets), the full
    axial stack per case at seed 11, worst-case galleries by a public rule, rubric template and memo draft."""
    from .prefill_translation_run import _phase_done

    if getattr(state, "analysis", None) is None:
        raise RuntimeError("Run P5 (score_all) in this session first")
    began = time.perf_counter()
    cfg = state.cfg
    seed11 = cfg["review"]["seed"]
    codes = {case: arm_codes(cfg, case) for case in state.generated}
    galleries, stacks, worst, rubric = [], [], [], []
    for seed in cfg["generation"]["seeds"]:
        for case in state.generated:
            galleries.append(_gallery(state, case, seed, codes[case]))
            if seed == seed11:
                stacks.append(_stack(state, case, seed, codes[case]))
                rubric += [{"case": case, "code": code, "seed": seed, **{item: "" for item in cfg["review"]["rubric"]},
                            "reviewer": "", "notes": ""} for code in codes[case]]
    shown = []
    for entry in worst_units(state):
        code = next(c for c, a in codes[entry["case"]].items() if a == entry["arm"])
        worst.append(_gallery(state, entry["case"], entry["seed"], {code: entry["arm"]}, prefix="worst",
                              extra=f"ca tệ nhất theo quy tắc công khai (C MAE lớn nhất của một nhánh): {code}"))
        shown.append({"case": entry["case"], "seed": entry["seed"], "code": code, "C_mae": entry["C_mae"]})
    files = galleries + stacks + worst
    files.append(L._write_json(state, "review/worst_cases.json", {
        "rule": "per arm, the scored learned unit with the largest C MAE vs V0 (ties: case, then seed); shown "
                "under the case's masked code; added to the planned sets, never replacing them",
        "shown": shown}))
    files.append(L._write_json(state, "review/arm_codes_SEALED.json",
                               {"codes": codes, "worst_by_arm": worst_units(state),
                                "rule": "open only after the arm-masked review is recorded"}))
    files.append(L._write_csv(state, "review/rubric_template.csv", rubric))
    files.append(_memo(state, shown))
    state.publish(files + [state.output / "completed.jsonl"])
    status = {"status": "COMPLETE", "pass": True, "galleries": len(galleries), "axial_stacks": len(stacks),
              "worst_case_galleries": len(worst), "sets_seed11": len(rubric),
              "clinical_review": cfg["review"]["clinical_review"], "seconds": time.perf_counter() - began}
    _phase_done(state, "P6", status)
    state.say(f"P6: {len(galleries)} galleries, {len(stacks)} axial stacks, {len(worst)} worst-case galleries; "
              f"{len(rubric)} arm-masked sets at seed {seed11}; codes sealed in review/arm_codes_SEALED.json")
    return status


def _reference_volumes(state, case, inputs):
    """V0 (saved scoring reference, NaN outside its validity) and the registered POST (read after generation)."""
    files = state.scores.get(f"BASELINE|{case}", {}).get("files", {})
    v0 = None
    if "V0" in files:
        v0 = REP2._read_nifti(L._local_or_fetch(state, files["V0"]), L._local_or_fetch(state, files["V0_validity"]))
    target = D.load_target(state.sources[case], case, state.source_exports[case]["npz_sha256"], inputs)
    return v0, target.post_image


def _gallery(state, case, seed, codes, *, prefix="gallery", extra=""):
    """Fixed planes (PRE-core centre and levels, coronal, sagittal) of the references and each masked arm."""
    inputs = state.inputs[case]
    family = inputs.family
    geometry = _geometry(inputs)
    heads, kinds = REP2._columns(geometry)
    v0, post = _reference_volumes(state, case, inputs)
    rows = [REP2._row("PRE thật (TRAIN)", REP2.planes_of(inputs.pre["pre_image"], geometry)),
            REP2._row("PRE-fill: nguồn sinh S", REP2.planes_of(family.source, geometry)),
            REP2._row("V0 = decode(Y), đích chấm điểm (không phải ảnh thật)", REP2.planes_of(v0, geometry),
                      reason="chưa có (P5 chưa chạy)"),
            REP2._row("POST đã đăng ký: tham chiếu thật (chỉ để xem, đọc sau khi sinh)", REP2.planes_of(post, geometry))]
    del post
    for code, arm in codes.items():
        record = state.units.get(f"{arm}|{case}|s{seed}")
        if not record or record.get("status") != "COMPLETE":
            rows.append(REP2._row(f"Nhánh {code} — raw", None, reason=(record or {}).get("status", "NOT_RUN")))
            continue
        raw, valid, composed = _read_unit(state, record)
        raw[~valid] = np.nan
        rows.append(REP2._row(f"Nhánh {code} — RAW (output decoder, không clamp; hiển thị cửa sổ [0, 1])",
                              REP2.planes_of(raw, geometry)))
        rows.append(REP2._row(f"Nhánh {code} — COMPOSED (ngoài F giữ PRE-fill)", REP2.planes_of(composed, geometry)))
    path = L._unique(state, state.output / "review" / f"{prefix}_s{seed}_{case}.png")
    REP2.render_grid(path, rows, heads=heads, kinds=kinds, spacing=geometry["spacing"],
                     title=f"{case} · seed {seed} — EXP-2026-015, mã nhánh đã che" + (f" · {extra}" if extra else ""),
                     note=("Ca TRAIN lịch sử; PRE/POST là ảnh thật. Mã nhánh ngẫu nhiên theo ca, giải mã sau khi chấm "
                           "rubric. Không phải đánh giá lâm sàng (NOT_CLINICALLY_REVIEWED)."),
                     window=tuple(state.cfg["review"]["window"]), error_window=tuple(state.cfg["review"]["error_window"]))
    return path


def _stack_window(family, margin):
    """Fixed y/x window: F over the slab (else the crop coverage) plus ``margin`` voxels, clipped to the frame."""
    mask = np.asarray(family.field, bool)[family.zs]
    if not mask.any():
        mask = np.asarray(family.coverage, bool)[family.zs]
    ys, xs = np.nonzero(mask.any(axis=0))
    height, width = mask.shape[1:]
    return (slice(max(0, int(ys.min()) - margin), min(height, int(ys.max()) + margin + 1)),
            slice(max(0, int(xs.min()) - margin), min(width, int(xs.max()) + margin + 1)))


def axial_stack(path, columns, family, *, title, note, window, margin=8):
    """Every slab slice (rows) of each named full-frame volume (columns) in one fixed window (card §16)."""
    plt = REP2._pyplot()
    ys, xs = _stack_window(family, margin)
    zs = list(range(family.zs.start, family.zs.stop))
    names = list(columns)
    width, height = STACK_IN * len(names) + .8, STACK_IN * len(zs) + 1.4
    fig, axes = plt.subplots(len(zs), len(names), figsize=(width, height), squeeze=False, facecolor=REP2.SURFACE,
                             gridspec_kw={"left": .6 / width, "right": 1 - .1 / width, "top": 1 - .9 / height,
                                          "bottom": .4 / height, "wspace": .03, "hspace": .03})
    gray = plt.get_cmap("gray").with_extremes(bad=REP2.BAD)
    aspect = float(family.spacing[1]) / float(family.spacing[2])
    try:
        fig.text(.1 / width, 1 - .15 / height, title, ha="left", va="top", fontsize=9, color=REP2.INK, weight="bold")
        fig.text(.1 / width, .1 / height, note, ha="left", va="bottom", fontsize=7, color=REP2.INK2)
        for i, z in enumerate(zs):
            for j, name in enumerate(names):
                ax = axes[i][j]
                ax.set_axis_off()
                if i == 0:
                    ax.set_title(name, fontsize=7, color=REP2.INK)
                if j == 0:
                    ax.text(-.04, .5, f"z={z}", transform=ax.transAxes, ha="right", va="center", fontsize=6,
                            color=REP2.INK2)
                volume = columns[name]
                if volume is None:
                    continue
                plane = np.asarray(volume[z, ys, xs], np.float32)[:, ::-1]
                ax.imshow(np.ma.masked_invalid(plane), origin="lower", cmap=gray, vmin=window[0], vmax=window[1],
                          aspect=aspect, interpolation="nearest")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=STACK_DPI, facecolor=REP2.SURFACE)
    finally:
        plt.close(fig)
    return path


def _stack(state, case, seed, codes):
    """Full axial stack of one case: PRE, PRE-fill, V0 and each masked arm's RAW, every slab slice."""
    inputs = state.inputs[case]
    v0, post = _reference_volumes(state, case, inputs)
    del post
    columns = {"PRE thật": inputs.pre["pre_image"], "PRE-fill S": inputs.family.source, "V0": v0}
    for code, arm in codes.items():
        record = state.units.get(f"{arm}|{case}|s{seed}")
        if record and record.get("status") == "COMPLETE":
            raw, valid, _ = _read_unit(state, record)
            raw[~valid] = np.nan
            columns[f"{code} RAW"] = raw
        else:
            columns[f"{code} RAW ({(record or {}).get('status', 'NOT_RUN')})"] = None
    path = L._unique(state, state.output / "review" / f"axial_stack_s{seed}_{case}.png")
    return axial_stack(path, columns, inputs.family, window=tuple(state.cfg["review"]["window"]),
                       title=f"{case} · seed {seed} — toàn bộ lát trục của slab, cửa sổ cố định quanh F (mã nhánh che)",
                       note="Hàng = lát z của slab sinh; cột = ảnh tham chiếu và RAW của từng mã nhánh. NaN (màu nền) "
                            "= ngoài vùng sinh. Ca TRAIN lịch sử; không phải đánh giá lâm sàng.")


def _memo(state, worst):
    analysis = state.analysis
    lines = ["# EXP-2026-015 — bản nháp quyết định (máy sinh, researcher viết bản cuối)", "",
             "Phạm vi: sáu ca TRAIN lịch sử (đã được K1/I12/R3 thấy); không validation, không kết luận lâm sàng.", ""]
    for name, q in analysis["questions"].items():
        lines.append(f"- {name} ({q['contrast']}): {q['label']} — {q['reason']}"
                     + (f" [cờ: {', '.join(q['flags'])}]" if q["flags"] else ""))
    lines += ["", f"- Cổng tiện ích B so FV0: {analysis['utility']['B']['gate']}",
              f"- Cờ thích nghi: {analysis['adaptation_flag']}",
              "- Tiêu chí 'không có artifact rõ' chờ review che mã nhánh (review/rubric_template.csv).",
              "- REJECT_THIS_RECIPE_WITHIN_BUDGET không được máy gán; researcher quyết định trong memo cuối.",
              f"- Ca tệ nhất đã thêm (quy tắc công khai, mã nhánh che): {len(worst)}", ""]
    path = L._unique(state, state.output / "review" / "memo_draft.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines))
    return path


# --------------------------------------------------------------------------------------------- publish ----

def _fmt(value, digits=4):
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return html.escape(str(value))


def _table(rows, columns):
    head = "".join(f"<th>{html.escape(c)}</th>" for c in columns)
    body = "".join("<tr>" + "".join(f"<td>{_fmt(row.get(c))}</td>" for c in columns) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def _links(state, pattern):
    folder = state.output / "review"
    paths = sorted(folder.glob(pattern)) if folder.is_dir() else []
    return "<ul>" + "".join(f"<li><a href='{html.escape(p.relative_to(state.output).as_posix())}'>{html.escape(p.name)}"
                            "</a></li>" for p in paths) + "</ul>"


def write_report(state):
    """Self-contained HTML report (card §18): phases, arms and costs, three answers, every contrast and baseline,
    the 100-unit denominator, failures, pilots, mask controls, galleries and the limits; numbers from artifacts."""
    analysis = getattr(state, "analysis", None)
    parts = ["<!DOCTYPE html><html><head><meta charset='utf-8'><title>EXP-2026-015 report</title>",
             ("<style>body{font-family:sans-serif;max-width:1200px;margin:2em auto;color:#222}"
              "table{border-collapse:collapse;margin:1em 0;font-size:13px}td,th{border:1px solid #ccc;padding:3px 6px}"
              "th{background:#f3f3f3}</style></head><body>"),
             f"<h1>EXP-2026-015 — PRE-fill one-pass translation · {html.escape(state.run_tag)}</h1>",
             "<p>Engineering pilot on historical TRAIN cases; tags: " + ", ".join(D.TAGS)
             + ". generated_segmentation = NOT_AVAILABLE. Clinical review: "
             + html.escape(str(state.cfg["review"]["clinical_review"])) + ".</p>",
             "<p>Run blocked: " + html.escape(str(state.blocked)) + "</p>",
             "<h2>Phases</h2>" + _table([{"phase": p, **{k: v for k, v in s.items() if not isinstance(v, (dict, list))}}
                                         for p, s in state.status.items()], ["phase", "status", "pass", "error"]),
             "<h2>Arms and costs</h2>" + _table(
                 [{"arm": a, "status": r.get("status"), "updates": r.get("updates_done"),
                   "r": (r.get("adaptation") or {}).get("r"), "L_250": (r.get("adaptation") or {}).get("L_250"),
                   "L_500": (r.get("adaptation") or {}).get("L_500"),
                   "reload_max_abs": (r.get("reload") or {}).get("forward_max_abs"),
                   "minutes": r["seconds"] / 60 if r.get("seconds") is not None else None, "peak_gib": r.get("peak_gib"),
                   "microbatch": r.get("microbatch_end"), "precision": r.get("precision")}
                  for a, r in sorted(state.arms.items())],
                 ["arm", "status", "updates", "r", "L_250", "L_500", "reload_max_abs", "minutes", "peak_gib",
                  "microbatch", "precision"])
             + "<p>Device: " + html.escape(str(state.hardware.get("device"))) + ". Phase seconds: "
             + html.escape(json.dumps({k: round(v, 1) for k, v in state.timings.items()})) + "</p>"]
    if analysis:
        parts.append("<h2>Ba câu hỏi (bản nháp, chờ review che mã nhánh)</h2>" + _table(
            [dict(question=q, flags=", ".join(item["flags"]),
                  worse=item["worse_beyond_bound_descriptive"],
                  **{k: v for k, v in item.items() if k in ("contrast", "label", "reason")})
             for q, item in analysis["questions"].items()], ["question", "contrast", "label", "reason", "flags", "worse"]))
        rows = []
        for name, stats in list(analysis["contrasts"].items()) + [(f"{a}-FV0", s) for a, s in analysis["utility"].items()]:
            rows.append({"contrast": name, "CI": stats["level"], "status": stats["status"], "n": stats["n"],
                         "g": stats.get("g"), "g_lo": stats.get("g_lo"), "g_hi": stats.get("g_hi"),
                         "dSSIM": stats.get("mean_dssim"), "dSSIM_lo": stats.get("dssim_lo"),
                         "dSSIM_hi": stats.get("dssim_hi"), "better_both": stats.get("same_direction_better"),
                         "guards": stats["guards"]["pass"], "guard_failures": stats["guards"]["failures"],
                         "gate": stats.get("gate")})
        parts.append("<h2>Hiệu ứng theo bệnh nhân (n=6 dev, seed gộp trong bệnh nhân; t CI, df 5)</h2>" + _table(
            rows, ["contrast", "CI", "status", "n", "g", "g_lo", "g_hi", "dSSIM", "dSSIM_lo", "dSSIM_hi", "better_both",
                   "guards", "guard_failures", "gate"])
            + "<p>g = exp(mean log ratio) - 1 (geometric relative C MAE); dSSIM = paired SSIM3D_7mm difference. "
              "Bootstrap and leave-one-out are descriptive only (scores/analysis.json).</p>")
        base_rows = []
        for case in state.generated:
            record = state.scores.get(f"BASELINE|{case}")
            for name in BASELINES:
                metrics = ((record or {}).get("baselines") or {}).get(name) or {}
                base_rows.append({"case": case, "baseline": name, "C_mae": metrics.get("C_mae"),
                                  "C_ssim3d": metrics.get("C_ssim3d"), "G_O_mae": metrics.get("G_O_mae"),
                                  "C_mae_vs_P0": metrics.get("C_mae_vs_P0")})
        parts.append("<h2>Baselines (deterministic, once per case)</h2>" + _table(
            base_rows, ["case", "baseline", "C_mae", "C_ssim3d", "G_O_mae", "C_mae_vs_P0"]))
        pilot_rows = [{"arm": arm, "case": case, **{f"{metric}_s{seed}": value
                                                    for metric, values in metrics.items()
                                                    for seed, value in zip(analysis["seeds"], values)}}
                      for arm, cases in analysis["pilots_reported_separately"].items() for case, metrics in cases.items()]
        parts.append("<h2>Hai ca fit pilot (báo riêng, không gộp vào n=6)</h2>" + _table(
            pilot_rows, ["arm", "case"] + [f"{m}_s{seed}" for m in ("C_mae", "C_ssim3d") for seed in analysis["seeds"]]))
        parts.append("<h2>Mask controls (độ nhạy OOD, không dùng chọn tham số)</h2>" + _table(
            [dict(key=key, **(metrics or {})) for key, metrics in analysis["mask_controls"].items()],
            ["key", "C_mae", "C_ssim3d", "mask_response_F_mean_abs", "mask_response_outside_F_mean_abs",
             "mask_response_status"]))
        parts.append("<h2>Mẫu số (100 đơn vị dự kiến)</h2><pre>" + html.escape(json.dumps(analysis["denominators"],
                                                                                       indent=1)) + "</pre>")
    failed = [{"key": key, "status": record.get("status"), "error": record.get("error")}
              for key, record in sorted(state.units.items()) if record.get("status") != "COMPLETE"]
    parts.append("<h2>Đơn vị không hoàn tất</h2>" + (_table(failed, ["key", "status", "error"]) if failed else "<p>0</p>"))
    parts.append("<h2>Gallery (mã nhánh che)</h2>" + _links(state, "gallery_*.png")
                 + "<h3>Toàn bộ lát trục (seed review)</h3>" + _links(state, "axial_stack_*.png")
                 + "<h3>Ca tệ nhất (quy tắc công khai)</h3>" + _links(state, "worst_*.png"))
    parts.append("<h2>Giới hạn</h2><ul><li>Sáu ca TRAIN lịch sử đã được K1/I12/R3 thấy; không validation, không test.</li>"
                 "<li>t CI giả định gần chuẩn ở n=6; bootstrap chỉ mô tả.</li>"
                 "<li>Một lượt dịch có thể cho trung bình có điều kiện; ba seed không phải ba kết cục phẫu thuật.</li>"
                 "<li>Không có output segmentation; chưa có review lâm sàng.</li></ul></body></html>")
    path = L._unique(state, state.output / "report.html")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(parts))
    return path


def publish_run(state):
    """P7: report, SHA256 manifest of local files, grouped sync, Drive MD5 confirmation; pending files listed."""
    from .prefill_translation_run import _phase_done, _sha

    report = write_report(state)
    hashes = {}
    for path in sorted(state.output.rglob("*")):
        if path.is_file() and not path.name.startswith("files_sha256"):
            hashes[path.relative_to(state.output).as_posix()] = _sha(path)
    manifest = L1._json(L._unique(state, state.output / "manifests" / "files_sha256.json"),
                        {"session": state.session, "scope": "files present on this VM", "sha256": hashes})
    status = state.publish()
    confirmed = state.drive.confirm() if state.drive is not None else False
    drive_path = "RHUH-GBM/synthesis/" + "/".join(state.cfg["output"]["drive_run"]) + "/" + state.run_tag
    record = {"status": "COMPLETE", "pass": True, "report": L._rel(state, report), "manifest": L._rel(state, manifest),
              "drive_confirmed": bool(confirmed), "pending": sorted(status.get("failed", {}))}
    _phase_done(state, "P7", record)
    state.publish([state.output / "completed.jsonl"])
    state.say(f"Drive: {drive_path} (confirmed by MD5: {confirmed}); local: {state.output}")
    return {"run_tag": state.run_tag, "drive_path": drive_path, "drive_confirmed": confirmed,
            "local_output": str(state.output), "files": len(hashes), "pending": record["pending"],
            "blocked": state.blocked}
