"""EXP-2026-014: the phases D0 to D5, their saved files and their records.

The card ``experiments/registry/EXP-2026-014.md`` holds the design (with the researcher's answers and the 21 approved
defaults with their 7 corrections in its section 16); the frozen settings are ``configs/experiments/EXP-2026-014.json``
over EXP-2026-001, EXP-2026-010, EXP-2026-008 D2 and EXP-2026-013 A + B. The notebook
``notebooks/RHUH_GBM_Colab_scaffold_conditioning.ipynb`` mounts storage, loads the models and the data and calls this
module; it holds no model, sampler, metric, split or rule.

- D0 (CPU): K1's weak cavity reference ``p`` of the 24 training visits, the train-only margin ladder, ``R_train`` and
  its latent SDF, the train-versus-inference audit, the two D2 fixtures, the dev envelopes, the crop check and the
  endpoint eligibility table, all before any model runs.
- D2 (GPU, train only): the conditioning cache (K1's cache path, its lineage checked), the representation gate, the
  11/12 zero-column parity, forward/backward, the two-case overfit diagnostic with a checkpoint reload, H11's q-parity,
  the AR0 old-path parity and the profile.
- D3 / D5: H11 then H12 from K1, matched (``train_conditioning_pair``); a full-resume checkpoint at 250 and weights at
  500 per arm, each verified locally, on Drive by server MD5 and for readability before its completion manifest; then
  the correct-versus-wrong SDF diagnostic on the training fixtures.
- D4: generation units (``Units`` / ``Generator``), keyed by the weights' content hash and the sampling code; H11's
  S2/S3 are alias units of its S0. Every readout is recomputed from saved files (``evaluate_conditioning``).

Scenario envelopes are hypothetical conditions and generated labels are synthetic, never ground truth. Records name
patients by T and V labels only.
"""

import copy
import json
import math
import os
import random
import time
import uuid
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from . import scaffold_conditioning as SC
from . import scaffold_conditioning_evaluation as EV
from . import scaffold_conditioning_preop as PRE
from .manifest import write_once_json
# UnitStore, rounded, training_labels and write_session are used by the notebook through this module
from .z_consistency import (UnitStore, array_sha256, file_sha256, jsonable, lock_gpu, redact, render_profile, rounded,
                            sha256_json, timesteps_run, training_labels, write_report, write_session)

CONFIG = "configs/experiments/EXP-2026-014.json"
INHERITED = {"exp001": "configs/experiments/EXP-2026-001.json", "exp010": "configs/experiments/EXP-2026-010.json",
             "d2": "configs/experiments/EXP-2026-008_d2.json", "ab": "configs/experiments/EXP-2026-013_ab.json"}
# A generation unit depends on these files; a training run on TRAINING_CODE. A change in either needs a new RUN_TAG. The
# readouts (scaffold_conditioning_evaluation.py) and this module's records are not part of either.
SAMPLING_CODE = ("sampling.py", "localized_wiring.py", "scaffold_conditioning.py", "z_regularization.py",
                 "working_grid.py", "representation.py", "codec.py", "model.py", "cavity_level.py", "scaffold.py",
                 "scaffold_conditioning_experiment.py", "scaffold_conditioning_preop.py", "scaffold_conditioning_io.py")
TRAINING_CODE = ("training.py", "model.py", "codec.py", "scaffold_conditioning_experiment.py",
                 "scaffold_conditioning_preop.py", "scaffold_conditioning.py")
ARMS = {"H11": {"channels": 11, "spatial_key": None}, "H12": {"channels": 12, "spatial_key": "sdf"}}
SPATIAL_KEY = "sdf"
CACHE_FORMAT = "EXP-2026-014-conditioning-v1"
SCENARIOS = EV.SCENARIOS
PHASES = ("d0", "d2", "d3", "d4a", "d4b", "review", "d4c", "report", "d5", "d5_gen")
NOT_RUN = "NOT_RUN_BY_STOP_RULE"
INVALID = "INVALID_SCENARIO"


# ------------------------------------------------------------------------------------------------ config ----

def load_config(repo=".", config=CONFIG):
    cfg = json.loads((Path(repo) / config).read_text(encoding="utf-8"))
    if not str(cfg.get("status", "")).startswith("frozen"):
        raise ValueError("EXP-2026-014 is not frozen: stop")
    source = cfg["geometry"].get("training_source", "weak_cavity_v1")
    if source not in ("weak_cavity_v1", PRE.SOURCE):
        raise ValueError(f"Unknown training geometry source: {source}")
    if PRE.enabled(cfg) and float(cfg["geometry"]["fixed_margin_mm"]) != 5.0:
        raise ValueError("A1 fixes the preoperative margin at 5 mm")
    return cfg


def load_settings(repo=".", config=CONFIG):
    """The frozen config and the configs it inherits: ``{"cfg", "exp001", "exp010", "d2", "ab"}``; refuses a config
    whose inherited values differ from their sources."""
    out = {"cfg": load_config(repo, config)}
    for name, path in INHERITED.items():
        out[name] = json.loads((Path(repo) / path).read_text(encoding="utf-8"))
    problems = inherited_problems(out)
    if problems:
        raise ValueError(f"EXP-2026-014's config differs from what it inherits: {problems}")
    return out


def inherited_problems(settings):
    """Every inherited value of the frozen config against its source (card 7.3 and 8: nothing changes silently)."""
    cfg, e1, e10, d2, ab = (settings[k] for k in ("cfg", "exp001", "exp010", "d2", "ab"))
    t, m, rep = cfg["training"], cfg["model"], cfg["representation"]
    s5 = e1["stage5_pilot"]["training"]
    checks = {
        "representation": (rep["crop_mm"], rep["out_px"], rep["mask_codec"]) == (
            e1["representation"]["crop_mm"], e1["representation"]["out_px"], e1["representation"]["mask_codec"]),
        "learning_rate": t["learning_rate"] == e1["training"]["learning_rate"],
        "weight_decay": t["weight_decay"] == e1["training"]["weight_decay"],
        "positive_pool_probability": t["positive_pool_probability"] == e1["training"]["positive_pool_probability"],
        "microbatch": (t["microbatch_pairs"], t["accumulation"], t["precision"]) == (
            s5["microbatch_pairs"], s5["accumulation"], s5["precision"]),
        "effective_batch": t["microbatch_pairs"] * t["accumulation"] == e1["training"]["effective_batch_slice_pairs"]
        == t["fallback"]["microbatch_pairs"] * t["fallback"]["accumulation"],
        "train_seed": t["train_seed"] == e10["run"]["train_seed"],
        "replication_seed": t["replication_seed"] in e1["training"]["replication_seeds"],
        "k1": (m["k1_tag"], m["k1_step"]) == (ab["model"]["k1_tag"], ab["model"]["step"])
        and m["k1_step"] == e10["run"]["evaluated_checkpoint_step"],
        "c_ref_threshold": cfg["geometry"]["c_ref_threshold"] == e10["cavity_target"]["prompt_threshold"],
        "sampling": (m["num_inference_steps"], m["guidance_scale"]) == (
            e1["sampling"]["num_inference_steps"], e1["sampling"]["guidance_scale"]),
        "t_start": d2["starts"][m["t_start"]] == m["t_start_value"] == ab["model"]["t_start_value"]
        and m["t_start"] == ab["model"]["t_start"],
        "expected_timesteps": m["expected_timesteps"] == ab["model"]["expected_timesteps"],
        "eta": m["eta"] == ab["model"]["eta"],
        "noise_rho": m["noise_rho"] == ab["arms"]["A09"]["noise_rho"],
        "metrics": all(cfg["metrics"][k] == ab["metrics"][k] for k in ("min_voxels", "yx_floor",
                                                                         "max_missing_coverage")),
        "dev": (cfg["dev"]["expected_heldout"], cfg["dev"]["seeds"], cfg["dev"]["min_eligible"]) == (
            ab["dev"]["expected_heldout"], ab["dev"]["seeds"], ab["dev"]["min_eligible"]),
        "batch": cfg["batch"] == {"pairs": ab["batch"]["pairs"], "fallback": ab["batch"]["fallback"]},
        "parity": (cfg["parity"]["raw_image"], cfg["parity"]["label_voxels"]) == (
            ab["replay"]["raw_image"], ab["replay"]["label_voxels"]),
        "zero_column": cfg["parity"]["relative_zero_column"]
        == e1["stage4_overfit"]["preflight_adapter_equivalence"]["relative_difference_max"],
        "gate_mae": cfg["d2"]["gate"]["union_mae_max"] == e10["gate"]["max_mae"],
        "prompts": (cfg["prompts"]["image_template"], cfg["prompts"]["mask_template"]) == (
            SC.IMAGE_TEMPLATE, SC.MASK_TEMPLATE)
        and {int(k): v for k, v in cfg["prompts"]["status"].items()} == SC.STATUS,
        "scenarios": {k: (float(v["q"]), int(v["flag"])) for k, v in cfg["scenarios"]["named"].items()} == SCENARIOS
        and sorted(float(q) for q in cfg["scenarios"]["q_set"]) == sorted({q for q, _ in SCENARIOS.values()}),
    }
    return sorted(name for name, ok in checks.items() if not ok)


def sampling_settings(settings):
    """Every setting a generation unit's output depends on (besides weights, geometry and code)."""
    cfg, e1 = settings["cfg"], settings["exp001"]
    return {"model": {k: v for k, v in cfg["model"].items() if k not in ("k1_tag", "k1_step")},
            "representation": cfg["representation"], "geometry": cfg["geometry"], "source": cfg["source"],
            "scenarios": cfg["scenarios"], "prompts": cfg["prompts"], "text": e1["text"]}


def training_settings(settings):
    """Every setting a training run depends on (besides the cache, K1's weights and the code)."""
    cfg, e1, e10 = settings["cfg"], settings["exp001"], settings["exp010"]
    return {"training": cfg["training"], "model": {"k1_tag": cfg["model"]["k1_tag"], "k1_step": cfg["model"]["k1_step"]},
            "representation": e1["representation"], "cavity_target": e10["cavity_target"],
            "prompts": cfg["prompts"], "geometry": cfg["geometry"]}


def code_hashes(repo, names):
    return {name: file_sha256(Path(repo) / "rhuh_synthesis" / name) for name in names}


def lock_run_identity(store, settings, git_sha):
    """Lock resolved Git SHA and config before D0; a changed branch tip needs a new tag."""
    identity = {"git_sha": str(git_sha), "config_sha256": sha256_json(settings),
                "experiment": settings["cfg"]["experiment"]}
    path = store.local("run_identity.json")
    if path is not None:
        if json.loads(path.read_text(encoding="utf-8")) != identity:
            raise ValueError("This RUN_TAG belongs to another code/config; pin its SHA or use a new tag")
    else:
        write_once_json(store.root / "run_identity.json", identity)
    return identity


def run_hashes(repo, settings, k1_weights_sha256):
    """The hashes training runs and units are keyed by."""
    configs = {path: file_sha256(Path(repo) / path) for path in [settings["cfg"].get("config_path", CONFIG), *INHERITED.values()]}
    return {"configs": configs, "config": sha256_json(configs), "k1_weights": str(k1_weights_sha256),
            "sampling_code": code_hashes(repo, SAMPLING_CODE), "training_code": code_hashes(repo, TRAINING_CODE),
            "sampling_settings": sha256_json(sampling_settings(settings)),
            "training_settings": sha256_json(training_settings(settings))}


def check_timesteps(scheduler, cfg):
    """The frozen DDIM schedule from t_start takes the expected number of timesteps (26 from 501)."""
    m = cfg["model"]
    steps = timesteps_run(scheduler, m["num_inference_steps"], m["t_start_value"])
    if len(steps) != m["expected_timesteps"]:
        raise ValueError(f"{len(steps)} timesteps from t = {m['t_start_value']}, the config expects "
                         f"{m['expected_timesteps']}")
    return steps


def load_arrays(path):
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# ----------------------------------------------------------------------------------- D0: K1's reference ----

def t1ce_source(entry, sidecar):
    """The processed post-op T1ce of one training visit, checked against the case manifest and the export sidecar
    (K1's path). ``entry`` is the manifest's ``patients[patient]``."""
    source = entry["post"]["t1ce"]
    path = Path(source["path"])
    if not path.exists():
        raise SC.StopPipeline("STOP_DATA_REVIEW", "the processed post-op T1ce is not reachable")
    if not file_sha256(path) == source["file_sha256"] == sidecar["source_hashes"]["post"]["t1ce"]:
        raise SC.StopPipeline("STOP_DATA_REVIEW", "the post-op T1ce file differs from the manifest or the export")
    return path


def cavity_reference(arrays, sidecar, t1ce_path, *, settings):
    """K1's soft cavity target ``p`` [Z, Y, X] in the export frame for one training visit, by K1's own path: the
    visit's sequences moved into the frame, the moved T1ce reproducing the export (<= 1e-6, same foreground), then
    ``cavity_targets.frame_target`` with EXP-2026-010's settings. Returns ``(p, stats)``."""
    from .cavity_targets import frame_target
    from .core_signal import reproduces_export, sequences_in_frame, visit_files

    sequences = sequences_in_frame(visit_files(t1ce_path), sidecar)
    difference, same_foreground = reproduces_export(sequences, arrays, sidecar)
    if difference > 1e-6 or not same_foreground:
        raise SC.StopPipeline("STOP_DATA_REVIEW", f"the moved T1ce does not reproduce the export "
                                                  f"({difference:.2e}, same foreground {same_foreground})")
    p, stats, reason = frame_target(sequences, arrays, settings["exp001"]["evaluation"],
                                    settings["exp010"]["cavity_target"])
    if reason:
        raise SC.StopPipeline("STOP_DATA_REVIEW", f"no cavity target ({reason})")
    return np.asarray(p, np.float32), dict(stats, export_difference=difference)


def save_reference(store, label, p):
    """Write a training visit's ``p`` once under ``d0/cavity_reference``; returns its array hash."""
    path = store.root / "d0" / "cavity_reference" / f"{label}.npz"
    digest = array_sha256(np.asarray(p, np.float32))
    if path.exists():
        if load_reference(store, label, digest) is None:
            raise FileExistsError(f"{path} holds another p")
        return digest
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(partial, p=np.asarray(p, np.float32))
    partial.replace(path)
    return digest


def load_reference(store, label, digest):
    """``p`` of a training visit saved by D0, or None when its hash differs from ``digest``."""
    path = store.local(Path("d0", "cavity_reference", f"{label}.npz"))
    if path is None:
        raise FileNotFoundError(f"D0's reference of {label} is missing")
    with np.load(path) as data:
        p = data["p"].astype(np.float32)
    return p if array_sha256(p) == digest else None


def c_ref_of(p, cfg):
    return np.asarray(p) >= float(cfg["geometry"]["c_ref_threshold"])


# ------------------------------------------------------------------------------------------- D0: audit ----

def two_case_selection(rows):
    """Codex default 7: one rET-positive and one rET-negative training case, each the lower median of the pre-op core
    volume in its stratum, ties by T label (sorted patient order). ``rows``: ``{T: {"flag", "k_ml"}}``."""
    out = {}
    for name, flag in (("positive", 1), ("negative", 0)):
        stratum = sorted((rows[t]["k_ml"], t) for t in rows if rows[t]["flag"] == flag)
        if not stratum:
            raise SC.StopPipeline("STOP_DATA_REVIEW", f"no {name} training case for the D2 fixtures")
        out[name] = stratum[(len(stratum) - 1) // 2][1]
    return out


def eligibility_row(env, arrays, cohort, cfg):
    """Card 9.5: one dev patient's prospective endpoint eligibility from pre-op inputs and the locked geometry (no
    output is read). Each endpoint: ``{"eligible", "reason"}``."""
    m = cfg["metrics"]
    zs = env.zs
    row = {}
    one = env.records[1.0]
    row["primary"] = {"eligible": env.valid(1.0), "reason": None if env.valid(1.0) else "; ".join(one["problems"])}
    for name, q in (("S2", 0.65), ("S3", 1.32)):
        rec = env.records[q]
        row[name] = {"eligible": env.valid(q), "reason": None if env.valid(q) else "; ".join(rec["problems"])}
    guard = int(env.guard_roi.sum())
    row["guards"] = {"eligible": guard >= m["min_voxels"], "voxels": guard,
                     "reason": None if guard >= m["min_voxels"] else f"{guard} guard voxels < {m['min_voxels']}"}
    spill = int(env.spill.sum())
    floor = m["spillover"]["min_voxels"]
    row["spillover"] = {"eligible": spill >= floor, "voxels": spill,
                        "reason": None if spill >= floor else f"{spill} spillover voxels < {floor}"}
    support = EV.reference_support(env, arrays, env.coverage[zs], cfg)
    row["reference_image"] = {"eligible": support["na_reason"] is None, "voxels": support["roi_voxels"],
                              "missing_coverage": support["missing_coverage"], "reason": support["na_reason"]}
    if cohort == "RHUH":
        observed = SC.train_flag(arrays["label"])
        if observed:
            ok = EV.ret_dice_supported(arrays, env, env.coverage[zs])
            row["ret_reference"] = {"eligible": ok, "kind": "S1 rET Dice", "observed_flag": 1,
                                    "reason": None if ok else "real rET outside the generated slices or U"}
        else:
            row["ret_reference"] = {"eligible": True, "kind": "S0 rET false-positive volume", "observed_flag": 0,
                                    "reason": None}
    else:
        row["ret_reference"] = {"eligible": False, "kind": None, "observed_flag": None,
                                "reason": "LUMIERE physician labels are not used in round 1 (Codex default 21)"}
    return row


def primary_denominator(rows, cohort_of, cfg):
    """The primary cohort (card 5.2, 9.5): pre-valid patients; needs ``min_eligible`` and both cohorts."""
    eligible = sorted(label for label, row in rows.items() if row["primary"]["eligible"])
    cohorts = sorted({cohort_of[label] for label in eligible})
    ok = len(eligible) >= cfg["dev"]["min_eligible"] and (not cfg["dev"]["both_cohorts"] or len(cohorts) == 2)
    return {"eligible": eligible, "n": len(eligible), "cohorts": cohorts, "ok": ok}


def audit_conditioning_inputs(store, settings, *, train, dev, references, tokenizer, say=print, timing=None):
    """D0 (card 11): the CPU audit before any model runs; writes ``reports/d0.json`` once.

    ``train``: ``{T: (arrays loader, export sha256)}``; ``references``: ``{T: callable(arrays) -> (p, stats)}`` (K1's
    path, ``cavity_reference``), called once per visit and saved; ``dev``: ``{V: (cohort, arrays loader, export
    sha256)}``. Stops are recorded, then raised as ``StopPipeline`` in the frozen order: data, representation, crop,
    then INCONCLUSIVE (fewer than ``min_eligible`` pre-valid dev patients or one cohort missing).
    """
    from .representation import make_crop_map

    cfg = settings["cfg"]
    g = cfg["geometry"]
    record = {"experiment": cfg["experiment"], "phase": "d0", "prompts": SC.prompt_record(tokenizer),
              "geometry_source": g.get("training_source", "weak_cavity_v1"),
              "geometry_settings_sha256": sha256_json(g)}
    if timing is not None:
        record["timing"] = PRE.timing_summary(timing)
    stops = {}
    rows, ladder, p_sha, stats_of = {}, {}, {}, {}
    for t in sorted(train):
        loader, export_sha = train[t]
        arrays = loader()
        spacing = SC.spacing_of(arrays)
        p, stats = references[t](arrays)
        p_sha[t] = save_reference(store, t, p)
        c_ref = c_ref_of(p, cfg)
        ret = np.asarray(arrays["label"]) == SC.RET_ID
        ladder[t] = SC.ladder_row(c_ref, ret, SC.brain_support(arrays), spacing, g["margin_ladder_mm"],
                                  g["min_coverage"])
        if PRE.enabled(cfg):
            ladder[t] = PRE.audit_row(arrays, c_ref, cfg)
            if t in ("T08", "T09", "T12", "T16"):
                PRE.save_overlay(store.root / "d0" / f"{t}_geometry.png", arrays, p, cfg, t)
        rows[t] = {"flag": SC.train_flag(arrays["label"]),
                   "k_ml": float(SC.core_of(arrays).sum()) * float(np.prod(spacing)) / 1000.0, "export_sha256": export_sha}
        stats_of[t] = stats
        say(f"D0 {t}: C_ref {ladder[t]['c_ref_ml']:.2f} ml, rET {ladder[t]['ret_ml']:.3f} ml, flag {rows[t]['flag']}")
    margin = PRE.calibration(ladder, cfg) if PRE.enabled(cfg) else SC.choose_margin(ladder, g["margin_ladder_mm"])
    record.update(train={t: dict(rows[t], p_sha256=p_sha[t], target_stats=stats_of[t]) for t in rows},
                  margin=margin, flags={"positive": sum(r["flag"] for r in rows.values()),
                                        "negative": sum(1 - r["flag"] for r in rows.values())})
    if margin["status"] != "OK":
        stops["data"] = margin["reason"]
    else:
        m_r = margin["margin_mm"]
        audit, negative, outside, r_sha = {}, {}, {}, {}
        for t in sorted(train):
            arrays = train[t][0]()
            spacing, support = SC.spacing_of(arrays), SC.brain_support(arrays)
            p = load_reference(store, t, p_sha[t])
            r_train = PRE.training_region(arrays, c_ref_of(p, cfg), cfg, m_r)
            r_sha[t] = array_sha256(r_train)
            r_infer, infer_record = SC.inference_envelope(arrays, 1.0, m_r, max_clip=g["max_clip_fraction"])
            audit[t] = dict(SC.train_infer_audit(r_train, r_infer, spacing), infer_valid=infer_record["valid"])
            rep = cfg["representation"]
            crop = make_crop_map(support, crop_mm=rep["crop_mm"], out_px=rep["out_px"])
            whole = slice(0, r_train.shape[0])
            latent = SC.latent_sdf(SC.signed_distance(r_train, spacing, g["sdf_clip_mm"]), crop, whole)
            negative[t] = SC.negative_support(r_train, latent, crop, whole)
            outside[t] = int((r_train & ~crop["covered_yx"][None]).sum())
            audit[t].update(negative_cells=sum(c["negative_cells"] for c in negative[t]["components"]),
                            components=len(negative[t]["components"]), outside_crop_voxels=outside[t])
        failed = sorted(t for t in negative if not negative[t]["pass"])
        record.update(margin_mm=m_r, r_train_sha256=r_sha, train_infer_audit=audit,
                      negative_support={t: {"pass": v["pass"], "components": v["components"]} for t, v in negative.items()})
        if failed:
            stops["representation"] = f"a component of R_train has no negative latent SDF cell in {failed}"
        if PRE.enabled(cfg):
            for t, missing in outside.items():
                if missing:
                    stops.setdefault("crop", []).append(t)
        fixtures = two_case_selection(rows)
        record["fixtures"] = fixtures
        fixture_env = {}
        for name, t in fixtures.items():
            env = SC.Envelopes(train[t][0](), cfg, margin_mm=m_r, q_set=cfg["scenarios"]["q_set"])
            fixture_env[t] = env.record()
            if env.crop_check["status"] != "OK":
                stops.setdefault("crop", []).append(t)
        record["fixture_envelopes"] = fixture_env
        dev_rows, dev_env, cohort_of = {}, {}, {}
        for v in sorted(dev):
            cohort, loader, export_sha = dev[v]
            arrays = loader()
            env = SC.Envelopes(arrays, cfg, margin_mm=m_r, q_set=cfg["scenarios"]["q_set"])
            dev_env[v] = dict(env.record(), export_sha256=export_sha, cohort=cohort)
            cohort_of[v] = cohort
            if env.crop_check["status"] != "OK":
                stops.setdefault("crop", []).append(v)
            dev_rows[v] = eligibility_row(env, arrays, cohort, cfg)
            say(f"D0 {v}: {env.slices} slices, R_union {dev_env[v]['r_union_ml']:.1f} ml, "
                f"primary {'eligible' if dev_rows[v]['primary']['eligible'] else 'NA'}")
        record.update(dev_envelopes=dev_env, eligibility=dev_rows, cohort_of=cohort_of,
                      primary=primary_denominator(dev_rows, cohort_of, cfg),
                      slices={v: dev_env[v]["slices"] for v in dev_env})
    record["stops"] = stops
    order = (("data", "STOP_DATA_REVIEW"), ("representation", "STOP_REPRESENTATION_REVIEW"),
             ("crop", "CROP_FIX_REQUIRED"))
    status = next((code for key, code in order if key in stops), None)
    if status is None and not record["primary"]["ok"]:
        status = "INCONCLUSIVE"
        stops["inconclusive"] = (f"{record['primary']['n']} pre-valid dev patients, cohorts "
                                 f"{record['primary']['cohorts']} (needs {cfg['dev']['min_eligible']} and both)")
    record["status"] = status or "OK"
    write_report(store, "d0", record)
    if PRE.enabled(cfg):
        say(render_d0(record))
    if status is not None:
        raise SC.StopPipeline(status, json.dumps(jsonable(stops))[:400], record)
    return record


def read_d0(store, settings=None):
    path = store.local(Path("reports", "d0.json"))
    if path is None:
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if settings is not None:
        check_d0_geometry(record, settings["cfg"])
    return record


def check_d0_geometry(d0, cfg):
    if PRE.enabled(cfg) and (d0.get("geometry_source") != PRE.SOURCE
                             or d0.get("geometry_settings_sha256") != sha256_json(cfg["geometry"])):
        raise ValueError("D0 geometry belongs to another config/version; use a new RUN_TAG")


def render_d0(record):
    """A readable summary before the complete, authoritative JSON."""
    rows = record["margin"]["per_case"]
    text = [f"D0 {record['status']} | geometry {record.get('geometry_source')}",
            "Positive cases: T | old coverage % | pre-op coverage % | equal-volume coverage % | R mL"]
    for t, row in rows.items():
        if row["ret_ml"] > 0:
            m = row["margins"][str(float(record["margin"]["margin_mm"]))]
            text.append(f"{t} | {100 * row['old_coverage_ret']:.2f} | {100 * m['coverage_ret']:.2f}"
                        f" | {100 * row['matched_coverage_ret']:.2f} | {m['r_ml']:.2f}")
    positives = [r for r in rows.values() if r["ret_ml"] > 0]
    passed = sum(r["target_compatible"] for r in positives)
    text.append(f"Positive coverage: {passed}/{len(positives)}; training cases: {len(rows)}")
    if "timing" in record:
        text.append("Timing: " + json.dumps(record["timing"], sort_keys=True))
    for t, row in rows.items():
        if row.get("ret_outside_support_voxels"):
            text.append(f"REVIEW {t}: {row['ret_outside_support_voxels']} rET voxels outside pre-foreground;"
                        " full target denominator retained")
    return "\n".join(text)


def dev_envelopes(d0, settings, dev):
    """The dev patients' Envelopes, rebuilt from pre-op inputs and checked against D0's locked hashes."""
    cfg = settings["cfg"]
    check_d0_geometry(d0, cfg)
    out = {}
    for v in sorted(dev):
        cohort, loader, export_sha = dev[v]
        locked = d0["dev_envelopes"][v]
        if locked["export_sha256"] != export_sha or locked["cohort"] != cohort:
            raise ValueError(f"{v}: the export or cohort differs from D0's")
        env = SC.Envelopes(loader(), cfg, margin_mm=d0["margin_mm"], q_set=cfg["scenarios"]["q_set"])
        if env.sha256() != locked["sha256"]:
            raise ValueError(f"{v}: the rebuilt geometry differs from D0's locked one")
        out[v] = env
    return out


# ------------------------------------------------------------------------------- D2: conditioning cache ----

def conditioning_record(record, *, flag, sdf, cavity_pixels, ret_pixels):
    """One training patient's cache record for EXP-2026-014: K1's encoded fields unchanged, the four-term global
    prompts of its volume-level flag on every slice (one variant), the latent SDF of R_train and the exposure rows."""
    z = len(record["prompts"])
    sdf = torch.as_tensor(np.ascontiguousarray(sdf, dtype=np.float32))
    if tuple(sdf.shape) != (z, 1) + tuple(record["m_pre"].shape[2:]):
        raise ValueError(f"The SDF {tuple(sdf.shape)} does not match the latent grid of {z} slices")
    out = {k: v for k, v in record.items() if k != "prompts"}
    out.update(prompts=[[SC.global_prompts(flag)] for _ in range(z)], sdf=sdf, flag=int(flag),
               exposure={"ret": [int(v) for v in ret_pixels], "cavity_ref": [int(v) for v in cavity_pixels]})
    return out


def conditioning_text(encode_text):
    """The five strings a conditioning run reads: "" and the image and mask prompts of both flags."""
    texts = [""] + [p for flag in (0, 1) for p in SC.global_prompts(flag)]
    embeddings = encode_text(texts)
    return {text: e.detach().to("cpu", torch.float32).clone() for text, e in zip(texts, embeddings)}


def conditioning_summary(cache):
    """The part of the cache the conditioning hash covers: format, K1's lineage, settings, prompts, flags and every
    patient's SDF hash (patients by their position in sorted order, never by name)."""
    patients = sorted(cache["patients"])
    return {"format": cache["conditioning"]["format"], "k1_lineage_sha256": cache["lineage_sha256"],
            "settings": cache["conditioning"]["settings"],
            "prompts": {str(f): list(SC.global_prompts(f)) for f in (0, 1)},
            "text_sha256": {t: array_sha256(cache["text"][t].numpy()) for t in sorted(cache["text"])},
            "flags": [cache["patients"][p]["flag"] for p in patients],
            "sdf_sha256": [array_sha256(cache["patients"][p][SPATIAL_KEY].numpy()) for p in patients]}


def check_conditioning(cache, expected_lineage, conditioning_sha256=None):
    """K1's lineage, the record fields and the conditioning hash of a loaded cache."""
    from .e_series import check_cache

    check_cache(cache, expected_lineage)
    if cache.get("conditioning", {}).get("format") not in (CACHE_FORMAT, PRE.CACHE_FORMAT):
        raise ValueError("Not an EXP-2026-014 conditioning cache")
    for record in cache["patients"].values():
        if SPATIAL_KEY not in record or "flag" not in record or any(len(v) != 1 for v in record["prompts"]):
            raise ValueError("A cache record lacks the SDF, the flag or its one global prompt per slice")
    digest = sha256_json(conditioning_summary(cache))
    if digest != cache["conditioning_sha256"] or (conditioning_sha256 is not None and digest != conditioning_sha256):
        raise ValueError("The conditioning hash differs")
    return digest


def exposure_table(cache):
    return {p: {"flag": r["flag"], **r["exposure"]} for p, r in cache["patients"].items()}


def pools_of(cache):
    """``training.slice_pools`` of every record, from the cached exposure (ID-3 pixels per slice on the grid)."""
    return {p: {"positive": [z for z, v in enumerate(r["exposure"]["ret"]) if v > 0],
                "negative": [z for z, v in enumerate(r["exposure"]["ret"]) if v == 0]}
            for p, r in cache["patients"].items()}


# --------------------------------------------------------------------------------- D2: representation gate ----

def _dice(a, b):
    total = int(a.sum() + b.sum())
    return None if total == 0 else 2.0 * float((a & b).sum()) / total


@torch.no_grad()
def representation_patient(vae, record, grid, p_frame, arrays, crop, *, cfg, codec, gate_stats=None, batch=8,
                           diagnostic_folder=None):
    """Card 10 with Codex default 6 for one training patient, after the full VAE and codec decode of the cached
    posterior means: cavity (decoded ID 1 against C_ref) and rET (decoded ID 3 against the trusted label) volume
    retention and Dice in the 1-mm frame inside the crop coverage; the soft cavity channel's MAE on
    ``(p_target > 0 OR decoded ID 1)`` inside the valid crop pixels (the gate), and on ``p_target > 0`` alone under
    its historical name (K1's readout, added to ``gate_stats`` for K1's pooled gate); the image round trip's MAE."""
    from .codec import MASK_CODECS
    from .sampling import decode_images
    from .working_grid import labels_back

    gate = cfg["d2"]["gate"]
    decode_labels = MASK_CODECS[codec][1]
    reference = next(vae.parameters())
    scale = float(vae.config.scaling_factor)
    p_grid = np.asarray(grid["cavity_soft"], np.float32)
    valid = crop["axes"][0]["valid"][:, None] & crop["axes"][1]["valid"][None, :]
    labels, channel, image_error = [], [], [0.0, 0]
    for start in range(0, len(p_grid), batch):
        part = slice(start, min(start + batch, len(p_grid)))
        decoded = vae.decode(record["mask_mean"][part].to(device=reference.device, dtype=reference.dtype)
                             ).sample.float().cpu().numpy()
        labels.append(decode_labels(decoded))
        channel.append(np.clip(decoded[:, 0] / 2.0 + 0.5, 0.0, 1.0))
        images = decode_images(vae, record["image_mean"][part] * scale)
        post = np.asarray(grid["post_image"], np.float32)[part]
        diff = np.abs(images - post)[:, valid]
        image_error[0] += float(diff.sum())
        image_error[1] += int(diff.size)
    labels, channel = np.concatenate(labels), np.concatenate(channel)
    if gate_stats is not None:
        region = p_grid > 0
        if region.any():
            gate_stats.add(channel[region], p_grid[region])
    historical = p_grid > 0
    union = (historical | (labels == SC.CAVITY_ID)) & valid[None]
    out = {"slices": int(len(p_grid)),
           "union_mae": float(np.abs(channel - p_grid)[union].mean()) if union.any() else None,
           "union_pixels": int(union.sum()),
           "historical_p_mae": float(np.abs(channel - p_grid)[historical].mean()) if historical.any() else None,
           "image_mae": image_error[0] / image_error[1] if image_error[1] else None}
    frame_hw = np.asarray(arrays["pre_label"]).shape[1:]
    frame = labels_back(labels, crop, frame_hw)
    coverage = np.broadcast_to(crop["covered_yx"][None], frame.shape)
    if diagnostic_folder is not None:
        from .scaffold_conditioning_io import write_checked_nifti

        folder = Path(diagnostic_folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name, volume, dtype in (("real_pre", arrays["pre_image"], np.float32),
                                    ("real_post", arrays["post_image"], np.float32),
                                    ("weak_cavity_soft", p_frame, np.float32),
                                    ("decoded_mask", frame, np.uint8),
                                    ("validity", coverage, np.uint8)):
            write_checked_nifti(folder / f"{name}.nii.gz", volume, arrays["frame_affine"], dtype)
        PRE.save_overlay(folder / "real_and_weak.png", arrays, p_frame, cfg, "Train target diagnostic")
    spacing = SC.spacing_of(arrays)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    c_ref = c_ref_of(p_frame, cfg) & coverage
    ret = (np.asarray(arrays["label"]) == SC.RET_ID) & coverage
    problems = []
    for name, target, decoded, rule in (("cavity", c_ref, (frame == SC.CAVITY_ID) & coverage, gate["cavity"]),
                                        ("ret", ret, (frame == SC.RET_ID) & coverage, gate["ret"])):
        target_ml, decoded_ml = float(target.sum()) * voxel_ml, float(decoded.sum()) * voxel_ml
        entry = {"target_ml": target_ml, "decoded_ml": decoded_ml, "target_empty": not target.any(),
                 "decoded_empty": not decoded.any(), "dice": _dice(target, decoded),
                 "ratio": decoded_ml / target_ml if target_ml > 0 else None}
        floor = rule.get("floor_ml", 0.0)
        if target_ml <= 0 or target_ml < floor:
            entry["gated"] = False
            entry["note"] = "empty target" if target_ml <= 0 else f"tiny target below {floor} ml: reported only"
        else:
            entry["gated"] = True
            low, high = rule["ratio"]
            if not (low <= entry["ratio"] <= high):
                problems.append(f"{name} retention {entry['ratio']:.3f} outside [{low}, {high}]")
            if entry["dice"] is None or entry["dice"] < rule["dice_min"]:
                problems.append(f"{name} Dice {entry['dice']} < {rule['dice_min']}")
        out[name] = entry
    if out["union_mae"] is None or out["union_mae"] > gate["union_mae_max"]:
        problems.append(f"union soft-cavity MAE {out['union_mae']} > {gate['union_mae_max']}")
    out["problems"], out["pass"] = problems, not problems
    return out


def representation_decision(per_patient, gate_stats, settings):
    """STOP_REPRESENTATION_REVIEW before any training when one patient fails (card 10); K1's pooled gate is reported."""
    from .cavity_targets import gate_decision

    failed = sorted(t for t, row in per_patient.items() if not row["pass"])
    return {"pass": not failed, "failed": failed, "per_patient": per_patient,
            "k1_pooled_gate": gate_decision(gate_stats.result(), settings["exp010"]["gate"])}


def prepare_conditioning_cache(store, settings, *, d0, train, vae, encode_text, text_config, k1_lineage_sha256,
                               lineage_inputs, say=print, batch=16):
    """D2 part 1 (card 7.3, 10): K1's training cache rebuilt on K1's path (its lineage checked against K1's), the
    representation gate after the full decode, then the conditioning fields; saved once as
    ``cache/conditioning_cache.pt``. ``train``: ``{T: (patient, arrays loader)}``; ``lineage_inputs``: ``{"split",
    "policy", "exports": {patient: sha256}, "sd_repo"}``. Returns ``(cache, record)``; a gate failure raises
    ``StopPipeline`` after the record is written."""
    from .cavity_targets import GateStats, grid_target
    from .e_series import attach_lineage, check_members, make_lineage, settings_of, sha256_of
    from .training import build_feature_cache, merge_caches
    from .working_grid import to_working_grid

    cfg, e1, e10 = settings["cfg"], settings["exp001"], settings["exp010"]
    check_d0_geometry(d0, cfg)
    codec = cfg["representation"]["mask_codec"]
    m_r = d0["margin_mm"]
    gate_stats, per_patient, records, crops = GateStats(), {}, {}, {}
    for t in sorted(train):
        patient, loader = train[t]
        arrays = loader()
        p = load_reference(store, t, d0["train"][t]["p_sha256"])
        if p is None:
            raise ValueError(f"{t}: D0's saved reference fails its hash")
        crop, grid = to_working_grid(arrays)
        grid["cavity_soft"] = grid_target(p, crop, grid["label"])
        one = build_feature_cache({patient: grid}, vae, encode_text, text_config, batch=batch,
                                  device=next(vae.parameters()).device, mask_codec=codec)
        record = one["patients"][patient]
        per_patient[t] = representation_patient(vae, record, grid, p, arrays, crop, cfg=cfg, codec=codec,
                                                gate_stats=gate_stats,
                                                diagnostic_folder=(store.root / "d2" / "targets" / t)
                                                if PRE.enabled(cfg) and t in d0["fixtures"].values() else None)
        spacing, support = SC.spacing_of(arrays), SC.brain_support(arrays)
        r_train = PRE.training_region(arrays, c_ref_of(p, cfg), cfg, m_r)
        if array_sha256(r_train) != d0["r_train_sha256"][t]:
            raise ValueError(f"{t}: R_train differs from D0's")
        latent = SC.latent_sdf(SC.signed_distance(r_train, spacing, cfg["geometry"]["sdf_clip_mm"]), crop,
                               slice(0, r_train.shape[0]))
        cavity_pixels = (grid["cavity_soft"] >= cfg["geometry"]["c_ref_threshold"]).sum(axis=(1, 2))
        ret_pixels = (grid["label"] == SC.RET_ID).sum(axis=(1, 2))
        records[patient] = conditioning_record(record, flag=d0["train"][t]["flag"], sdf=latent,
                                               cavity_pixels=cavity_pixels, ret_pixels=ret_pixels)
        if records[patient]["flag"] != SC.train_flag(arrays["label"]):
            raise ValueError(f"{t}: the flag differs from D0's")
        crops[t] = crop["covered_yx"].sum()
        row = per_patient[t]
        say(f"D2 cache {t}: gate {'pass' if row['pass'] else 'FAIL'}; union MAE {row['union_mae']}")
    gate = representation_decision(per_patient, gate_stats, settings)
    cache = {"format": one["format"], "arm": "EXP-2026-014 global prompts", "scaling_factor": one["scaling_factor"],
             "mask_codec": codec, "mask_codec_max_id": one["mask_codec_max_id"], "text": conditioning_text(encode_text),
             "patients": records}
    cache = merge_caches(cache, None, cohort="RHUH")
    rhuh = {"split_sha256": sha256_of(lineage_inputs["split"]), "policy_sha256": sha256_of(lineage_inputs["policy"]),
            "exports": lineage_inputs["exports"]}
    lineage_settings = dict(settings_of(e1, sd_repo=lineage_inputs["sd_repo"], scaling_factor=vae.config.scaling_factor),
                            text=text_config, cavity_target=e10["cavity_target"])
    lineage = make_lineage(rhuh=rhuh, lumiere=None, settings=lineage_settings)
    members = check_members(lineage, rhuh_split=lineage_inputs["split"], rhuh_policy=lineage_inputs["policy"])
    attach_lineage(cache, lineage)
    if cache["lineage_sha256"] != k1_lineage_sha256:
        raise ValueError("The rebuilt training cache's lineage is not K1's: stop")
    cache["conditioning"] = {"format": PRE.CACHE_FORMAT if PRE.enabled(cfg) else CACHE_FORMAT, "settings": {"margin_mm": m_r, "geometry": cfg["geometry"],
                                                                  "representation": cfg["representation"]}}
    cache["conditioning_sha256"] = sha256_json(conditioning_summary(cache))
    record = {"members": members, "lineage_sha256": cache["lineage_sha256"],
              "conditioning_sha256": cache["conditioning_sha256"], "representation_gate": gate}
    if gate["pass"]:
        from .e_series import save_cache

        path = store.root / "cache" / "conditioning_cache.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            save_cache(cache, path)
        record["cache_file_sha256"] = file_sha256(path)
    return cache, record


def load_conditioning_cache(store, d2, lineage, settings=None):
    """D3/D5: the saved conditioning cache, its file hash, K1's lineage and the conditioning hash checked."""
    from .e_series import load_cache

    path = store.local(Path("cache", "conditioning_cache.pt"))
    if path is None or file_sha256(path) != d2["cache"]["cache_file_sha256"]:
        raise ValueError("The conditioning cache is missing or differs from D2's")
    cache = load_cache(path, lineage)
    check_conditioning(cache, lineage, d2["cache"]["conditioning_sha256"])
    if settings is not None:
        expected = PRE.CACHE_FORMAT if PRE.enabled(settings["cfg"]) else CACHE_FORMAT
        if cache["conditioning"]["format"] != expected:
            raise ValueError("The cache uses another geometry version")
    return cache


# ------------------------------------------------------------------------------------------- D2: models ----

def seed_everything(seed):
    """Every global RNG (Python, NumPy, torch CPU and CUDA) from ``seed``; run after model construction."""
    random.seed(int(seed))
    np.random.seed(int(seed) % 2**32)
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def widen(unet, channels):
    """K1 (11 input channels) widened to ``channels`` with zero columns, without moving any global RNG
    (``expand_conv_in`` builds a new ``nn.Conv2d``, whose default initialisation draws from it)."""
    from .model import expand_conv_in

    if channels == unet.config.in_channels:
        return unet
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
        return expand_conv_in(unet, channels)


def build_unet(make_unet4, k1_weights_path, k1_weights_sha256, channels, *, device):
    """A fresh arm model: the author's 4-channel model widened to 11 and loaded with K1's weights (hash checked),
    then widened to ``channels``."""
    from .overfit import load_trained_unet

    unet, report = load_trained_unet(make_unet4(), k1_weights_path, device=device)
    if report["sha256"] != k1_weights_sha256:
        raise ValueError("K1's weights differ from their record")
    unet = widen(unet, channels)
    if unet.config.in_channels != channels:
        raise ValueError(f"The arm model has {unet.config.in_channels} input channels, expected {channels}")
    return unet


def eps_forward(unet, noisy_image, noisy_mask, z_pre, m_pre, image_text, mask_text, timestep):
    """The UNet's epsilon of both streams ``[2B, 4, h, w]`` (rows ``:B`` image), conditional text, one timestep."""
    from .model import stack_unet_input

    x = stack_unet_input(noisy_image, noisy_mask, z_pre, m_pre)
    t = torch.full((x.shape[0],), int(timestep), dtype=torch.long, device=x.device)
    states = torch.cat([image_text, mask_text], dim=0)
    return unet(x, t, encoder_hidden_states=states, return_dict=False)[0]


def _noised(scheduler, clean, noise, timestep):
    alphas = scheduler.alphas_cumprod.to(dtype=torch.float64)
    a = float(alphas[int(timestep)])
    return (a ** 0.5) * clean + ((1 - a) ** 0.5) * noise


def fixture_batch(cache, patient, slices, *, timestep, seed, device, dtype, scheduler, spatial=None):
    """Posterior-mean targets of ``slices`` noised to ``timestep`` with seeded noise, the pre-op conditions (with the
    spatial channel appended when given), and the slices' true prompts (conditional rows only)."""
    record, scale = cache["patients"][patient], cache["scaling_factor"]
    image = record["image_mean"][slices] * scale
    mask = record["mask_mean"][slices] * scale
    noise = torch.randn((2 * len(slices),) + tuple(image.shape[1:]), generator=torch.Generator().manual_seed(int(seed)))
    noisy = _noised(scheduler, torch.cat([image, mask]), noise, timestep)
    m_pre = record["m_pre"][slices]
    if spatial is not None:
        m_pre = torch.cat([m_pre, torch.as_tensor(spatial, dtype=m_pre.dtype)], dim=1)
    prompts = [record["prompts"][z][0] for z in slices]
    text = lambda k: torch.stack([cache["text"][p[k]] for p in prompts])
    n = len(slices)
    to = lambda x: x.to(device=device, dtype=dtype)
    return {"noisy_image": to(noisy[:n]), "noisy_mask": to(noisy[n:]), "z_pre": to(record["z_pre"][slices]),
            "m_pre": to(m_pre), "image_text": to(text(0)), "mask_text": to(text(1)), "noise": noise}


@torch.no_grad()
def zero_column_parity(h11, h12, cache, patient, slices, *, scheduler, timestep, seed):
    """Card 7.1 / 10: before any training the widened model reproduces K1 whatever the SDF column holds (fp32, TF32
    off). Returns the relative max difference (max |a - b| / max |a|)."""
    from .stage3 import tf32_disabled

    reference = next(h11.parameters())
    sdf = cache["patients"][patient][SPATIAL_KEY][slices]
    a_in = fixture_batch(cache, patient, slices, timestep=timestep, seed=seed, device=reference.device,
                         dtype=torch.float32, scheduler=scheduler)
    b_in = fixture_batch(cache, patient, slices, timestep=timestep, seed=seed, device=reference.device,
                         dtype=torch.float32, scheduler=scheduler, spatial=sdf)
    keys = ("noisy_image", "noisy_mask", "z_pre", "m_pre", "image_text", "mask_text")
    with tf32_disabled():
        a = eps_forward(h11.float().eval(), *(a_in[k] for k in keys), timestep)
        b = eps_forward(h12.float().eval(), *(b_in[k] for k in keys), timestep)
    difference, scale = float((a - b).abs().max()), float(a.abs().max())
    return {"max_abs": difference, "relative": difference / scale if scale > 0 else None,
            "added_column_zero": bool((h12.conv_in.weight[:, h11.conv_in.weight.shape[1]:] == 0).all()),
            "copied_columns_identical": bool(torch.equal(h12.conv_in.weight[:, :h11.conv_in.weight.shape[1]],
                                                         h11.conv_in.weight)),
            "slices": len(slices), "timestep": int(timestep)}


def forward_backward(unet, cache, sampler_items, noise_scheduler, *, precision, spatial_key, seed):
    """One microbatch forward and backward without an optimizer step (card 10): finite loss, finite gradients and
    the gradient reaching the SDF column. Gradients are cleared after."""
    from .training import train_step

    unet.train()
    rng, generator = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    device_type = next(unet.parameters()).device.type
    with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=precision == "bf16"):
        loss = train_step(unet, cache, sampler_items, noise_scheduler, rng=rng, generator=generator,
                          spatial_key=spatial_key)
    loss.backward()
    grads = [p.grad for p in unet.parameters() if p.grad is not None]
    finite = all(bool(torch.isfinite(g).all()) for g in grads)
    column = unet.conv_in.weight.grad
    added = None if column is None or column.shape[1] <= 11 else float(column[:, 11:].abs().sum())
    unet.zero_grad(set_to_none=True)
    return {"loss": float(loss.detach()), "finite_loss": bool(math.isfinite(float(loss.detach()))),
            "finite_gradients": finite, "sdf_column_grad_abs_sum": added,
            "pass": bool(math.isfinite(float(loss.detach())) and finite and (added is None or added > 0))}


def _stamp():
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_{os.getpid()}_{uuid.uuid4().hex[:6]}"


def _optimizer(unet, cfg):
    t = cfg["training"]
    return torch.optim.AdamW(unet.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])


def overfit_diagnostic(make_h12, cache, fixtures, noise_scheduler, *, cfg, recipe, workdir, say=print):
    """Codex default 9 (AGENTS.md's two-case overfit diagnostic): H12 trained on the two D2 fixtures only for
    ``d2.overfit.updates`` updates with the frozen recipe, a full checkpoint at ``checkpoint_step`` in ``workdir``
    (outside the run folder), and a fresh model reloaded from it and continued to the end (resume check). Returns
    ``(model A at the end, record)``; the caller makes the free-mask output, then discards every weight and optimizer
    state before D3 (D3 starts from K1 again)."""
    from .e_series import state_dict_sha256
    from .training import SliceSampler, load_checkpoint, train

    o, t = cfg["d2"]["overfit"], cfg["training"]
    sub = dict(cache, patients={p: cache["patients"][p] for p in fixtures})
    pools = pools_of(sub)
    seed = int(t["train_seed"])
    folder = Path(workdir) / f"overfit_{_stamp()}"
    folder.mkdir(parents=True)

    def fresh():
        unet = make_h12()
        seed_everything(seed)
        return (unet, _optimizer(unet, cfg), SliceSampler(pools, seed=seed,
                                                          positive_pool_probability=t["positive_pool_probability"]),
                np.random.default_rng(seed), torch.Generator().manual_seed(seed))

    common = dict(accumulation=recipe["accumulation"], microbatch=recipe["microbatch_pairs"],
                  precision=recipe["precision"], config_sha256=sha256_json(cfg), spatial_key=SPATIAL_KEY)
    unet, optimizer, sampler, rng, generator = fresh()
    began = time.perf_counter()
    half, total = int(o["checkpoint_step"]), int(o["updates"])
    train(unet, sub, sampler, noise_scheduler, optimizer, steps=half, rng=rng, generator=generator,
          log_path=folder / "log_a.jsonl", checkpoint_dir=folder, checkpoint_every=half, **common)
    train(unet, sub, sampler, noise_scheduler, optimizer, steps=total - half, start_step=half, rng=rng,
          generator=generator, log_path=folder / "log_a.jsonl", **common)
    seconds = time.perf_counter() - began
    hash_a = state_dict_sha256(unet)
    del optimizer
    unet_b, optimizer_b, sampler_b, rng_b, generator_b = fresh()
    checkpoint = folder / f"checkpoint-{half:06d}.pt"
    resumed = load_checkpoint(checkpoint, unet=unet_b, optimizer=optimizer_b, sampler=sampler_b, rng=rng_b,
                              generator=generator_b, expected_config_sha256=sha256_json(cfg))
    train(unet_b, sub, sampler_b, noise_scheduler, optimizer_b, steps=total - half, start_step=resumed, rng=rng_b,
          generator=generator_b, log_path=folder / "log_b.jsonl", **common)
    hash_b = state_dict_sha256(unet_b)
    with torch.no_grad():
        diff = max(float((a - b).abs().max()) for a, b in zip(unet.state_dict().values(), unet_b.state_dict().values())
                   if a.is_floating_point())
    del unet_b, optimizer_b
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    log_a, log_b = jsonl(folder / "log_a.jsonl"), jsonl(folder / "log_b.jsonl")
    losses = [line["loss"] for line in log_a]
    record = {"updates": total, "checkpoint_step": half, "recipe": recipe, "seconds": seconds,
              "seconds_per_update": seconds / total, "loss_first_10": float(np.mean(losses[:10])),
              "loss_last_10": float(np.mean(losses[-10:])), "all_finite": all(l["finite"] for l in log_a + log_b),
              "resume": {"state_equal": hash_a == hash_b, "max_parameter_difference": diff,
                         "resumed_step": resumed,
                         "loss_difference_after_resume": float(max(abs(a["loss"] - b["loss"]) for a, b in
                                                                   zip([l for l in log_a if l["step"] > half], log_b)))},
              "sdf_column_abs_sum": float(unet.conv_in.weight[:, 11:].detach().abs().sum()),
              "checkpoint_bytes": checkpoint.stat().st_size,
              "weights_bytes": int(sum(v.numel() * v.element_size() for v in unet.state_dict().values()))}
    say(f"D2 overfit: loss {record['loss_first_10']:.4f} -> {record['loss_last_10']:.4f}; resume equal "
        f"{record['resume']['state_equal']} (max diff {diff:.2e})")
    return unet, record


def scenario_sampler(env, arrays, models, *, batch):
    from .localized_wiring import ScenarioSampler

    return ScenarioSampler(env, arrays, vae=models["vae"], encode_text=models["encode_text"], codec=models["codec"],
                           batch=batch)


def sample_scenario(sampler, unet, models, cfg, *, arm, scenario, seed, batch, path="sequence", rho=None):
    """One scenario of one arm and seed through ``sampler`` (a ``ScenarioSampler``), with a fresh copy of the frozen
    DDIM scheduler and halving the batch after an out-of-memory error. Returns ``(output, batch used, seconds,
    peak GiB)``."""
    from .pilot import halving_batch, release_maps_during_forward

    q, flag = SCENARIOS[scenario]
    m = cfg["model"]
    sdf = None if ARMS[arm]["spatial_key"] is None else sampler.sdf[q]
    rho = m["noise_rho"] if rho is None else rho
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()

    def run(b):
        with release_maps_during_forward(unet):
            return sampler.run(unet, copy.deepcopy(models["scheduler"]), sdf=sdf, flag=flag, seed=seed, rho=rho,
                               t_start=m["t_start_value"], num_inference_steps=m["num_inference_steps"],
                               guidance_scale=m["guidance_scale"], batch=b, path=path)
    out, used = halving_batch(run, batch)
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    return out, used, time.perf_counter() - began, peak


def _replay(a, b, cfg):
    image = float(np.nanmax(np.abs(np.asarray(a["images"]) - np.asarray(b["images"]))))
    labels = int((np.asarray(a["labels"]) != np.asarray(b["labels"])).sum())
    p = cfg["parity"]
    return {"raw_image_max_abs": image, "label_pixels_differing": labels,
            "pass": bool(image <= p["raw_image"] and labels <= p["label_voxels"])}


@torch.no_grad()
def q_parity(sampler, k1, models, cfg, *, seed, batch):
    """Codex default 8: with K1's weights (H11), S0, S2 and S3 of one fixture take the same inputs and give the same
    output; an S0 repeat gives the run-to-run difference. Hashes of source, crop, F, noise and inputs per run."""
    runs, inputs = {}, {}
    for name, scenario in (("S0", "S0"), ("S0_repeat", "S0"), ("S2", "S2"), ("S3", "S3")):
        q, flag = SCENARIOS[scenario]
        runs[name] = sample_scenario(sampler, k1, models, cfg, arm="H11", scenario=scenario, seed=seed, batch=batch)
        inputs[name] = sampler.input_record(None, flag, seed, cfg["model"]["noise_rho"])
    env = sampler.env
    geometry = {"source_sha256": array_sha256(env.source), "crop_sha256": array_sha256(env.crop["covered_yx"]),
                "f_sha256": array_sha256(env.field), "weight_sha256": array_sha256(env.weight),
                "slices": [env.start, env.slices]}
    out = {"geometry": geometry, "inputs": inputs,
           "inputs_equal": all(inputs[k] == inputs["S0"] for k in inputs),
           "repeat": _replay(runs["S0"][0], runs["S0_repeat"][0], cfg),
           "S2": _replay(runs["S0"][0], runs["S2"][0], cfg), "S3": _replay(runs["S0"][0], runs["S3"][0], cfg),
           "timing": {k: {"seconds": v[2], "batch": v[1], "peak_gib": v[3]} for k, v in runs.items()}}
    out["pass"] = bool(out["inputs_equal"] and out["S2"]["pass"] and out["S3"]["pass"])
    return out


@torch.no_grad()
def ar0_parity(sampler, k1, models, cfg, *, seed, batch):
    """Card 10 (Sampler): with AR(1) off (rho 0), the timestep-by-timestep path equals the earlier chunk-by-chunk
    path (``sample_pairs``) on a training fixture, within the frozen replay tolerances."""
    a = sample_scenario(sampler, k1, models, cfg, arm="H11", scenario="S0", seed=seed, batch=batch, rho=0.0)
    b = sample_scenario(sampler, k1, models, cfg, arm="H11", scenario="S0", seed=seed, batch=batch, rho=0.0,
                        path="chunked")
    return dict(_replay(a[0], b[0], cfg), timing={"sequence": a[2], "chunked": b[2]})


def save_plain_unit(folder, env, out, sampler, *, portable=False):
    """Compose and save one output in ``folder`` (no unit store): raw, composed and soft files, and a meta dict."""
    raw_images, raw_labels = out["images"], out["labels"]
    image, labels, validity, soft = SC.compose_unit(env, raw_images, raw_labels, out["soft"])
    if not np.isfinite(image).all():
        raise FloatingPointError("Non-finite composed voxels")
    SC.save_unit_files(folder, raw_images, raw_labels, image, labels, validity, soft)
    if portable:
        from .scaffold_conditioning_io import save_geometry

        save_geometry(folder, env)
    return {"soft_overlap": EV.soft_overlap(out["soft"], raw_labels, sampler.valid_grid),
            "label_ids": sorted(int(v) for v in np.unique(labels)), "frame_shape": list(image.shape),
            "grid_shape": list(np.asarray(raw_images).shape)}


def export_saved_units(store):
    """Export all completed A1 predictions without a model; failures are retryable export statuses."""
    from .scaffold_conditioning_io import export_unit

    results = {}
    for pointer in sorted((store.root / "units").rglob("COMPLETE.json")):
        info = json.loads(pointer.read_text(encoding="utf-8"))
        relative = pointer.parent.relative_to(store.root / "units")
        key = relative.as_posix()
        manifest_path = store.local(pointer.parent.relative_to(store.root) / info["attempt"] / "manifest.json")
        if manifest_path is None:
            results[key] = {"status": "FAILED", "error": "Missing unit manifest"}
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        try:
            folder, checked = store.completed(key, manifest["inputs"])
            if checked["meta"].get("alias_of"):
                results[key] = {"status": "ALIAS", "alias_of": checked["meta"]["alias_of"]}
            else:
                results[key] = export_unit(folder)
        except (OSError, ValueError, KeyError) as error:
            results[key] = {"status": "FAILED", "error": f"{type(error).__name__}: {error}"}
    return {"complete": sum(r["status"] == "COMPLETE" for r in results.values()),
            "failed": sum(r["status"] == "FAILED" for r in results.values()), "units": results}


def profile_and_forecast(rates, overfit, unit_bytes_per_slice, d0, cfg):
    """D2's cost record (card 13): seconds per (slice x timestep) and peak memory of the D2 runs, the forecast of the
    D4 phases (six unique model-scenarios per seed after H11's reuse) and of D3, and the storage of D3."""
    k = cfg["model"]["expected_timesteps"]
    c = float(np.median([r["seconds"] / (r["slices"] * k) for r in rates]))
    total = sum(d0["slices"][v] for v in d0["primary"]["eligible"])
    hours = lambda units, seeds: c * k * total * units * seeds / 3600.0
    seeds = len(cfg["dev"]["seeds"])
    gib = lambda n: n / 2**30
    return {"seconds_per_slice_step": c, "peak_gib": max(r["peak_gib"] or 0.0 for r in rates),
            "primary_slices": total,
            "hours": {"d4a": hours(4, 1), "d4b": hours(2, 1), "d4c": hours(6, seeds - 1),
                      "d3": 2 * cfg["training"]["updates"] * overfit["seconds_per_update"] / 3600.0},
            "gib": {"d3_checkpoints": gib(2 * (overfit["checkpoint_bytes"] + overfit["weights_bytes"])),
                    "per_seed_units": gib(unit_bytes_per_slice * total * 6)}}


def r_slices(cache, patient):
    """The slices of a cached training patient whose latent SDF has a negative cell (inside R_train)."""
    sdf = cache["patients"][patient][SPATIAL_KEY]
    return [z for z in range(len(sdf)) if bool((sdf[z] < 0).any())]


def fixture_envelopes(d0, settings, train):
    """``{T: (Envelopes, arrays)}`` of the two D2 fixtures, checked against D0's records."""
    cfg = settings["cfg"]
    out = {}
    for name, t in sorted(d0["fixtures"].items()):
        arrays = train[t][1]()
        env = SC.Envelopes(arrays, cfg, margin_mm=d0["margin_mm"], q_set=cfg["scenarios"]["q_set"])
        if env.sha256() != d0["fixture_envelopes"][t]["sha256"]:
            raise ValueError(f"{t}: the fixture geometry differs from D0's")
        out[t] = (env, arrays)
    return out


def read_report(store, name):
    path = store.local(Path("reports", f"{name}.json"))
    return None if path is None else json.loads(path.read_text(encoding="utf-8"))


def existing_or_write(store, name, record, keys):
    """A phase record written once: a saved one is returned when its ``keys`` equal the new record's (a resumed
    session), and refused when they differ."""
    saved = read_report(store, name)
    if saved is not None:
        if any(jsonable(saved.get(k)) != jsonable(record.get(k)) for k in keys):
            raise ValueError(f"reports/{name}.json exists with other {list(keys)}: start a new RUN_TAG")
        return saved
    write_report(store, name, record)
    return read_report(store, name)


def run_d2(store, settings, hashes, *, d0, train, models, make_unet4, k1, text_config, lineage_inputs, workdir,
           say=print):
    """D2 (card 10, 11), train only: the conditioning cache and representation gate, the 11/12 zero-column parity,
    forward/backward of both arms, the H12 two-case overfit diagnostic (micro 4 x accum 5; after an out-of-memory error
    micro 2 x accum 10, which is then the recipe of both arms in D3) with its checkpoint reload and free-mask output,
    H11's q-parity and the AR0 old-path parity on the positive fixture, and the profile. Writes ``reports/d2.json``.

    ``train``: ``{T: (patient, arrays loader)}``; ``models``: ``{"vae", "encode_text", "codec", "scheduler" (DDIM),
    "noise_scheduler" (training)}``; ``k1``: ``{"path", "sha256", "lineage_sha256"}``. A failed check is recorded and
    raises ``StopPipeline`` (``STOP_REPRESENTATION_REVIEW`` for the gate, ``D2_FAILED`` otherwise). Returns
    ``(record, cache)``."""
    from .training import SliceSampler

    cfg = settings["cfg"]
    t, p = cfg["training"], cfg["parity"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    lock_gpu(store, gpu)
    check_timesteps(models["scheduler"], cfg)
    if read_report(store, "d2") is not None:
        raise FileExistsError("reports/d2.json exists: D2 ran in this run folder; read it or start a new RUN_TAG")
    began = time.perf_counter()
    record = {"experiment": cfg["experiment"], "phase": "d2", "gpu": gpu, "hashes": hashes, "fixtures": d0["fixtures"]}
    cache, cache_record = prepare_conditioning_cache(
        store, settings, d0=d0, train=train, vae=models["vae"], encode_text=models["encode_text"],
        text_config=text_config, k1_lineage_sha256=k1["lineage_sha256"], lineage_inputs=lineage_inputs, say=say)
    names = {train[k][0]: k for k in train}
    cache_record["members"] = json.loads(redact(json.dumps(jsonable(cache_record["members"])), names))
    record["cache"] = cache_record
    if not cache_record["representation_gate"]["pass"]:
        record["status"] = "STOP_REPRESENTATION_REVIEW"
        write_report(store, "d2", record)
        raise SC.StopPipeline("STOP_REPRESENTATION_REVIEW",
                              f"gate failed for {cache_record['representation_gate']['failed']}", record)
    positive, negative = d0["fixtures"]["positive"], d0["fixtures"]["negative"]
    pos_patient = train[positive][0]
    fixture_patients = [train[positive][0], train[negative][0]]
    problems = []

    make = lambda channels: build_unet(make_unet4, k1["path"], k1["sha256"], channels, device=device)
    h11, h12 = make(11), make(12)
    slices = r_slices(cache, pos_patient)[: cfg["batch"]["pairs"]]
    z = zero_column_parity(h11, h12, cache, pos_patient, slices, scheduler=models["noise_scheduler"],
                           timestep=cfg["model"]["t_start_value"], seed=t["train_seed"])
    record["zero_column"] = z
    if not (z["relative"] is not None and z["relative"] <= p["relative_zero_column"] and z["added_column_zero"]
            and z["copied_columns_identical"]):
        problems.append("zero-column parity")
    sub = dict(cache, patients={k: cache["patients"][k] for k in fixture_patients})
    record["forward_backward"] = {}
    for arm, unet in (("H11", h11), ("H12", h12)):
        items = SliceSampler(pools_of(sub), seed=t["train_seed"],
                             positive_pool_probability=t["positive_pool_probability"]).batch(t["microbatch_pairs"])
        fb = forward_backward(unet, sub, items, models["noise_scheduler"], precision=t["precision"],
                              spatial_key=ARMS[arm]["spatial_key"], seed=t["train_seed"])
        record["forward_backward"][arm] = fb
        if not fb["pass"]:
            problems.append(f"forward/backward {arm}")
    del h12
    h11.eval()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    recipe = {"microbatch_pairs": t["microbatch_pairs"], "accumulation": t["accumulation"],
              "precision": t["precision"], "fallback": False}
    try:
        model_a, overfit = overfit_diagnostic(lambda: make(12), cache, fixture_patients, models["noise_scheduler"],
                                              cfg=cfg, recipe=recipe, workdir=workdir, say=say)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        fallback = t["fallback"]
        recipe = {"microbatch_pairs": fallback["microbatch_pairs"], "accumulation": fallback["accumulation"],
                  "precision": t["precision"], "fallback": True}
        say("D2: out of memory with the main recipe; both arms take the fallback recipe")
        model_a, overfit = overfit_diagnostic(lambda: make(12), cache, fixture_patients, models["noise_scheduler"],
                                              cfg=cfg, recipe=recipe, workdir=workdir, say=say)
    record["recipe"], record["overfit"] = recipe, overfit
    if not overfit["all_finite"]:
        problems.append("overfit loss not finite")
    if overfit["resume"]["resumed_step"] != cfg["d2"]["overfit"]["checkpoint_step"]:
        problems.append("overfit checkpoint reload")

    fixtures = fixture_envelopes(d0, settings, train)
    env, arrays = fixtures[positive]
    batch = cfg["batch"]["pairs"]
    sampler = scenario_sampler(env, arrays, models, batch=batch)
    seed = cfg["d2"]["parity_seed"]
    model_a.eval()
    out, used, seconds, peak = sample_scenario(sampler, model_a, models, cfg, arm="H12", scenario="S1", seed=seed,
                                               batch=batch)
    folder = store.root / "d2" / "overfit_unit"
    folder.mkdir(parents=True, exist_ok=False)
    meta = save_plain_unit(folder, env, out, sampler, portable=PRE.enabled(cfg))
    meta.update(seconds=seconds, batch=used, peak_gib=peak, slices=env.slices)
    readout = EV.unit_readout(env, arrays, folder, "S1", cfg=cfg, meta=meta)
    record["overfit_unit"] = {"note": "two-case overfit diagnostic on a training fixture; never a result or a "
                                      "selection rule (card 11)", "readout": readout}
    if not readout["technical_ok"]:
        problems.append("overfit free-mask unit export")
    if PRE.enabled(cfg):
        from .scaffold_conditioning_io import export_unit

        export_unit(folder)
        neg_env, neg_arrays = fixtures[negative]
        neg_sampler = scenario_sampler(neg_env, neg_arrays, models, batch=batch)
        neg_out, _, _, _ = sample_scenario(neg_sampler, model_a, models, cfg, arm="H12", scenario="S0",
                                          seed=seed, batch=batch)
        neg_folder = store.root / "d2" / "overfit_negative_unit"
        neg_folder.mkdir(parents=True, exist_ok=False)
        neg_meta = save_plain_unit(neg_folder, neg_env, neg_out, neg_sampler, portable=True)
        neg_readout = EV.unit_readout(neg_env, neg_arrays, neg_folder, "S0", cfg=cfg, meta=neg_meta)
        export_unit(neg_folder)
        record["overfit_negative_unit"] = {"note": "training diagnostic only", "readout": neg_readout}
        if not neg_readout["technical_ok"]:
            problems.append("negative overfit free-mask unit export")
        del neg_out, neg_sampler
    unit_bytes = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
    del model_a, out
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    record["overfit"]["reset"] = "the overfit weights and optimizer are discarded; D3 starts again from K1"

    record["q_parity"] = q_parity(sampler, h11, models, cfg, seed=seed, batch=batch)
    if not record["q_parity"]["pass"]:
        problems.append("H11 q-parity")
    record["ar0_parity"] = ar0_parity(sampler, h11, models, cfg, seed=seed, batch=batch)
    if not record["ar0_parity"]["pass"]:
        problems.append("AR0 old-path parity")
    rates = [{"seconds": v["seconds"], "slices": env.slices, "peak_gib": v["peak_gib"]}
             for v in record["q_parity"]["timing"].values()]
    rates.append({"seconds": seconds, "slices": env.slices, "peak_gib": peak})
    record["profile"] = profile_and_forecast(rates, overfit, unit_bytes / env.slices, d0, cfg)
    record["profile"]["batch_used"] = used
    record["seconds"] = time.perf_counter() - began
    record["problems"] = problems
    record["status"] = "OK" if not problems else "D2_FAILED"
    write_report(store, "d2", record)
    if problems:
        raise SC.StopPipeline("D2_FAILED", "; ".join(problems), record)
    return record, cache


# ------------------------------------------------------------------------------------------- D3 / D5 ----

def arm_identity(arm, seed, recipe, hashes, d2):
    """What a training run's weights depend on; ``train``/``load_checkpoint`` check it as ``config_sha256``."""
    return sha256_json({"arm": arm, **ARMS[arm], "seed": int(seed), "recipe": recipe,
                        "k1_weights": hashes["k1_weights"], "cache_file_sha256": d2["cache"]["cache_file_sha256"],
                        "conditioning_sha256": d2["cache"]["conditioning_sha256"],
                        "training_code": hashes["training_code"], "training_settings": hashes["training_settings"]})


def drive_has(drive, relative):
    """``(True, md5)`` when the run folder on Drive holds ``relative`` with the local file's MD5, asked from the
    server."""
    from .drive_api import children, file_md5

    relative = Path(relative)
    local_md5 = file_md5(Path(drive.local) / relative)
    folder = drive._folder(relative.parent, create=False)
    found = [] if folder is None else [i.get("md5Checksum") for i in children(drive.api, folder, relative.name)]
    return local_md5 in found, local_md5


def read_full_checkpoint(path, *, step, channels):
    """Readability of a saved full checkpoint: its format, step, conv_in width and optimizer state, memory-mapped."""
    from .training import CHECKPOINT_FORMAT

    payload = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
    out = {"format": payload.get("format"), "step": int(payload["step"]),
           "conv_in_channels": int(payload["unet"]["conv_in.weight"].shape[1]),
           "optimizer_states": len(payload["optimizer"]["state"])}
    del payload
    if (out["format"] != CHECKPOINT_FORMAT or out["step"] != step or out["conv_in_channels"] != channels
            or not out["optimizer_states"]):
        raise ValueError(f"{path}: the checkpoint does not read back as step {step} with {channels} channels: {out}")
    return out


def read_weights(path, *, channels, tensors):
    payload = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
    out = {"tensors": len(payload), "conv_in_channels": int(payload["conv_in.weight"].shape[1])}
    del payload
    if out["tensors"] != tensors or out["conv_in_channels"] != channels:
        raise ValueError(f"{path}: the weights do not read back with {channels} channels and {tensors} tensors: {out}")
    return out


def publish(store, drive, files, manifest, record, readers):
    """Codex checkpoint note: each file's local SHA-256 and readability, then the Drive copy confirmed by server MD5,
    and only then the completion manifest (written once, never over a saved one), itself confirmed on Drive.
    ``files``: ``{name: relative path}``; ``readers``: ``{name: callable(path) -> dict}``. Without ``drive`` (a local
    test) the manifest says ``drive_verified: false``."""
    checked = {}
    for name, relative in files.items():
        path = store.root / relative
        checked[name] = {"file": Path(relative).as_posix(), "sha256": file_sha256(path), "bytes": path.stat().st_size}
        if name in readers:
            checked[name]["readback"] = readers[name](path)
    if drive is not None:
        report = drive.sync()
        failed = {k: v for k, v in report["failed"].items() if k in {c["file"] for c in checked.values()}}
        if failed:
            raise OSError(f"Drive upload failed: {failed}; the local files stay, rerun the cell to resume")
        for name, relative in files.items():
            ok, md5 = drive_has(drive, relative)
            if not ok:
                raise OSError(f"{Path(relative).as_posix()}: the server MD5 differs from the local file")
            checked[name]["md5"] = md5
    if store.local(Path(manifest)) is not None:
        raise FileExistsError(f"{Path(manifest).as_posix()} exists: a completed record is never overwritten")
    out = jsonable(dict(record, status="COMPLETE", files=checked, drive_verified=drive is not None,
                        finished_utc=time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())))
    write_once_json(store.root / manifest, out)
    if drive is not None:
        drive.sync()
        if not drive_has(drive, manifest)[0]:
            raise OSError(f"{Path(manifest).as_posix()} is not on Drive yet; rerun the cell (its files are verified)")
    return out


def read_manifest(store, relative):
    path = store.local(Path(relative))
    return None if path is None else json.loads(path.read_text(encoding="utf-8"))


def checked_file(store, entry):
    """The local copy of a manifest's file (fetched from Drive when missing), its SHA-256 checked."""
    path = store.local(Path(entry["file"]))
    if path is None or file_sha256(path) != entry["sha256"]:
        raise ValueError(f"{entry['file']} is missing or fails its hash")
    return path


def train_arm(store, drive, settings, hashes, *, arm, seed, cache, make_unet, noise_scheduler, recipe, d2,
              say=print):
    """One arm from K1 (card 7.3, 11 D3; Codex checkpoint note). A complete ``weights500`` of the same identity is
    reused. Otherwise: a fresh model, every RNG reset after it is built, a fresh optimizer and sampler; 250 updates with
    a full checkpoint, published (``full250.json``); 250 more; the weights published (``weights500.json``). With a
    complete ``full250`` and no ``weights500`` the run resumes from it in a new attempt to exactly 500. Nothing
    completed is overwritten or deleted. Returns the weights500 record."""
    import shutil

    from .e_series import state_dict_sha256
    from .training import ExposureSampler, load_checkpoint, train

    t = settings["cfg"]["training"]
    channels, key = ARMS[arm]["channels"], ARMS[arm]["spatial_key"]
    identity = arm_identity(arm, seed, recipe, hashes, d2)
    base = Path("train", f"t{seed}", arm)
    done = read_manifest(store, base / "weights500.json")
    if done is not None:
        if done["identity"] != identity:
            raise ValueError(f"{arm} t{seed}: weights500 of another identity exist; start a new RUN_TAG")
        checked_file(store, done["files"]["weights"])
        say(f"{arm} t{seed}: complete weights500 reused")
        return done
    full = read_manifest(store, base / "full250.json")
    if full is not None and full["identity"] != identity:
        raise ValueError(f"{arm} t{seed}: full250 of another identity exists; start a new RUN_TAG")
    unet = make_unet(channels)
    seed_everything(seed)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=t["learning_rate"], weight_decay=t["weight_decay"])
    sampler = ExposureSampler(pools_of(cache), seed=seed, positive_pool_probability=t["positive_pool_probability"],
                              exposure=exposure_table(cache))
    rng, generator = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    attempt_rel = base / f"attempt_{_stamp()}"
    attempt = store.root / attempt_rel
    attempt.mkdir(parents=True)
    write_once_json(attempt / "attempt.json", jsonable({
        "status": "ATTEMPTED", "arm": arm, "seed": seed, "identity": identity, "recipe": recipe,
        "resume_from": None if full is None else full["files"]["checkpoint"]["file"]}))
    log = attempt / "train_log.jsonl"
    common = dict(accumulation=recipe["accumulation"], microbatch=recipe["microbatch_pairs"],
                  precision=recipe["precision"], config_sha256=identity, spatial_key=key)
    half, total = int(t["checkpoint_step"]), int(t["updates"])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    if full is None:
        train(unet, cache, sampler, noise_scheduler, optimizer, steps=half, rng=rng, generator=generator, log_path=log,
              checkpoint_dir=attempt, checkpoint_every=half, **common)
        half_log = attempt / f"train_log_{half:06d}.jsonl"
        shutil.copyfile(log, half_log)
        files = {"checkpoint": attempt_rel / f"checkpoint-{half:06d}.pt", "log": attempt_rel / half_log.name}
        full = publish(store, drive, files, base / "full250.json",
                       {"identity": identity, "arm": arm, "seed": seed, "step": half, "recipe": recipe,
                        "exposure_tally": sampler.tally, "seconds": time.perf_counter() - began},
                       {"checkpoint": lambda path: read_full_checkpoint(path, step=half, channels=channels)})
        say(f"{arm} t{seed}: step {half} checkpoint verified and published")
        resumed = False
    else:
        checkpoint = checked_file(store, full["files"]["checkpoint"])
        shutil.copyfile(checked_file(store, full["files"]["log"]), log)
        start = load_checkpoint(checkpoint, unet=unet, optimizer=optimizer, sampler=sampler, rng=rng,
                                generator=generator, expected_config_sha256=identity)
        if start != half:
            raise ValueError(f"{arm} t{seed}: the full checkpoint holds step {start}, not {half}")
        say(f"{arm} t{seed}: resumed from the verified step {half} checkpoint")
        resumed = True
    train(unet, cache, sampler, noise_scheduler, optimizer, steps=total - half, start_step=half, rng=rng,
          generator=generator, log_path=log, **common)
    seconds = time.perf_counter() - began
    lines = jsonl(log)
    if [line["step"] for line in lines] != list(range(1, total + 1)) or not all(line["finite"] for line in lines):
        raise ValueError(f"{arm} t{seed}: the training log is not one finite line per update 1..{total}")
    weights = attempt / f"unet_step{total:06d}.pt"
    partial = weights.with_name(weights.name + ".partial")
    torch.save(unet.state_dict(), partial)
    os.replace(partial, weights)
    tensors = len(unet.state_dict())
    losses = [line["loss"] for line in lines]
    record = {"identity": identity, "arm": arm, "seed": seed, "step": total, "recipe": recipe,
              "resumed_from_full250": resumed,
              "full250_manifest_sha256": file_sha256(store.root / base / "full250.json"),
              "exposure_tally": sampler.tally, "state_sha256": state_dict_sha256(unet),
              "loss": {"first_50": float(np.mean(losses[:50])), "last_50": float(np.mean(losses[-50:]))},
              "sdf_column_abs_sum": float(unet.conv_in.weight[:, 11:].detach().abs().sum()) if channels > 11 else None,
              "seconds": seconds,
              "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None}
    files = {"weights": attempt_rel / weights.name, "log": attempt_rel / log.name}
    del optimizer, unet
    done = publish(store, drive, files, base / "weights500.json", record,
                   {"weights": lambda path: read_weights(path, channels=channels, tensors=tensors)})
    say(f"{arm} t{seed}: step {total} weights verified and published")
    return done


def check_session_hashes(repo, settings, hashes):
    """Card 13, Codex default 20: the code and config a session started with are still the ones on disk."""
    if jsonable(run_hashes(repo, settings, hashes["k1_weights"])) != jsonable(hashes):
        raise ValueError("The code or config changed during this session: stop and start a new session")


def train_conditioning_pair(store, drive, settings, hashes, *, repo, seed, d2, cache, make_unet, noise_scheduler,
                            say=print):
    """D3 (train seed) or D5 (replication seed, after its gate): H11 then H12 in one session (Codex default 20), the
    hashes checked before each arm, the conditioning cache checked, the same exposure required of both arms. Writes
    ``reports/train_t{seed}.json``. ``make_unet(channels)`` builds a fresh model from K1 (``build_unet``)."""
    import shutil

    cfg = settings["cfg"]
    t = cfg["training"]
    if PRE.enabled(cfg) and cache.get("conditioning", {}).get("format") != PRE.CACHE_FORMAT:
        raise ValueError("A1 training requires its preoperative geometry cache")
    if d2.get("status") != "OK":
        raise SC.StopPipeline("D2_FAILED", "D3 needs a passed D2")
    if int(seed) == int(t["replication_seed"]):
        gate = read_report(store, "d5_gate")
        if gate is None or not gate.get("open"):
            raise SC.StopPipeline(NOT_RUN, "D5 needs its gate (reports/d5_gate.json) open")
    elif int(seed) != int(t["train_seed"]):
        raise ValueError(f"seed {seed} is neither the train nor the replication seed")
    store.root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(store.root).free / 2**30
    if free < cfg["storage"]["d3_free_gib"]:
        raise OSError(f"{free:.1f} GiB free on the local disk; training needs {cfg['storage']['d3_free_gib']}")
    if cache.get("lineage_sha256") != d2["cache"]["lineage_sha256"]:
        raise ValueError("The conditioning cache's lineage is not D2's (K1's)")
    records = {}
    for arm in ARMS:
        check_session_hashes(repo, settings, hashes)
        check_conditioning(cache, cache["lineage"], d2["cache"]["conditioning_sha256"])
        records[arm] = train_arm(store, drive, settings, hashes, arm=arm, seed=seed, cache=cache, make_unet=make_unet,
                                 noise_scheduler=noise_scheduler, recipe=d2["recipe"], d2=d2, say=say)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    same = records["H11"]["exposure_tally"] == records["H12"]["exposure_tally"]
    if not same:
        raise ValueError("H11 and H12 saw different training exposure: the matched comparison is broken")
    fields = ("identity", "step", "exposure_tally", "state_sha256", "loss", "sdf_column_abs_sum", "seconds",
              "peak_gib", "resumed_from_full250")
    record = {"experiment": cfg["experiment"], "phase": "d3" if int(seed) == int(t["train_seed"]) else "d5",
              "seed": int(seed), "recipe": d2["recipe"], "same_exposure": same,
              "arms": {arm: dict({k: r[k] for k in fields}, weights=r["files"]["weights"]) for arm, r in records.items()}}
    return existing_or_write(store, f"train_t{seed}", record, ("arms",))


def arm_unet(make_unet4, weights, channels, *, device):
    """A trained arm model from its verified weights file: the author's model widened to ``channels`` (zero
    columns, RNG untouched) and the saved state loaded strictly."""
    from .model import expand_conv_in

    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
        unet = expand_conv_in(make_unet4(), channels)
    unet.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return unet.to(device).eval()


def trained_weights(store, seed):
    """``{arm: verified local weights path}`` and the weights' SHA-256 of train seed ``seed``."""
    trained = read_report(store, f"train_t{seed}")
    if trained is None:
        raise ValueError(f"reports/train_t{seed}.json is missing: train both arms first")
    return {arm: (checked_file(store, trained["arms"][arm]["weights"]), trained["arms"][arm]["weights"]["sha256"])
            for arm in ARMS}


# -------------------------------------------------------------------------------- correct-vs-wrong SDF ----

@torch.no_grad()
def sdf_diagnostic(store, settings, *, seed, d0, cache, train, make_unet4, noise_scheduler, say=print):
    """Card 9.4 with Codex default 15 on the two training fixtures, H12 at step 500 of train seed ``seed``: the same
    posterior-mean targets, seeded noise, conditional prompts and pre-op inputs (eval mode, fp32, TF32 off, no CFG)
    with the correct SDF of R_train and with the wrong SDF (R_train moved 10 mm along world x through the frame affine,
    or +1 everywhere when nothing is left: ABSENT_SDF_FALLBACK), at t = 101, 301 and 501. Inside the latent cells of
    R_train (every slice that has one), per case, stream and t: mean |eps_wrong - eps_right|, mean |eps_right|, the
    repeat MAE (the largest mean |eps_k - eps_right| over three identical repeats) and the eps-MSE against the drawn
    noise for both SDFs and their difference. A cell responds when mean |delta| > max(1e-6, 10 x repeat MAE) and
    mean |delta| / max(mean |eps_right|, 1e-6) >= 1e-3. Writes ``reports/sdf_t{seed}.json``."""
    from .representation import make_crop_map
    from .stage3 import tf32_disabled

    cfg = settings["cfg"]
    check_d0_geometry(d0, cfg)
    s, g, rep = cfg["sdf_diagnostic"], cfg["geometry"], cfg["representation"]
    weights = trained_weights(store, seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h12 = arm_unet(make_unet4, weights["H12"][0], ARMS["H12"]["channels"], device=device).float()
    cases, response_any, wrong_better = {}, False, []
    keys = ("noisy_image", "noisy_mask", "z_pre", "m_pre", "image_text", "mask_text")
    batch = cfg["batch"]["pairs"]
    for name, label in sorted(d0["fixtures"].items()):
        patient, loader = train[label]
        arrays = loader()
        spacing, support = SC.spacing_of(arrays), SC.brain_support(arrays)
        p = load_reference(store, label, d0["train"][label]["p_sha256"])
        r_train = PRE.training_region(arrays, c_ref_of(p, cfg), cfg, d0["margin_mm"])
        if array_sha256(r_train) != d0["r_train_sha256"][label]:
            raise ValueError(f"{label}: R_train differs from D0's")
        crop = make_crop_map(support, crop_mm=rep["crop_mm"], out_px=rep["out_px"])
        whole = slice(0, r_train.shape[0])
        right = cache["patients"][patient][SPATIAL_KEY]
        shifted, shift = SC.shifted_envelope(r_train, support, arrays["frame_affine"], s["shift_mm"])
        if shift["fallback"]:
            wrong = torch.ones_like(right)
        else:
            wrong = torch.from_numpy(SC.latent_sdf(SC.signed_distance(shifted, spacing, g["sdf_clip_mm"]), crop, whole))
        zs = r_slices(cache, patient)
        inside_cells = right[zs, 0] < 0
        cells = inside_cells[:, None].expand(-1, 4, -1, -1)
        case = {"slices": len(zs), "r_cells": int(inside_cells.sum()), "shift": shift, "per_t": {}}

        def run(sdf, timestep):
            full = fixture_batch(cache, patient, zs, timestep=timestep, seed=s["noise_seed"], device="cpu",
                                 dtype=torch.float32, scheduler=noise_scheduler, spatial=sdf[zs])
            image, mask = [], []
            for start in range(0, len(zs), batch):
                rows = slice(start, min(start + batch, len(zs)))
                with tf32_disabled():
                    eps = eps_forward(h12, *(full[k][rows].to(device) for k in keys), timestep).float().cpu()
                b = rows.stop - rows.start
                image.append(eps[:b])
                mask.append(eps[b:])
            n = len(zs)
            return ({"image": torch.cat(image), "mask": torch.cat(mask)},
                    {"image": full["noise"][:n], "mask": full["noise"][n:]})

        for timestep in s["timesteps"]:
            eps_right, noise = run(right, timestep)
            repeats = [run(right, timestep)[0] for _ in range(int(s["repeats"]))]
            eps_wrong, _ = run(wrong, timestep)
            per = {}
            for stream in ("image", "mask"):
                a, b = eps_right[stream], eps_wrong[stream]
                delta = float((b - a).abs()[cells].mean())
                level = float(a.abs()[cells].mean())
                repeat = max(float((r[stream] - a).abs()[cells].mean()) for r in repeats)
                mse_right = float(((a - noise[stream]) ** 2)[cells].mean())
                mse_wrong = float(((b - noise[stream]) ** 2)[cells].mean())
                responds = bool(delta > max(s["abs_floor"], s["repeat_factor"] * repeat)
                                and delta / max(level, s["abs_floor"]) >= s["relative_min"])
                per[stream] = {"mean_abs_delta": delta, "mean_abs_right": level, "repeat_mae": repeat,
                               "mse_right": mse_right, "mse_wrong": mse_wrong,
                               "mse_wrong_minus_right": mse_wrong - mse_right, "response": responds}
                response_any = response_any or responds
                if mse_wrong - mse_right < 0:
                    wrong_better.append(f"{name}/{stream}/t{timestep}")
            case["per_t"][str(timestep)] = per
        cases[name] = case
        say(f"SDF diagnostic {name}: " + ", ".join(
            f"t{tt} {st} {'response' if v[st]['response'] else 'none'}" for tt, v in case["per_t"].items() for st in v))
    h12 = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    record = {"experiment": cfg["experiment"], "phase": f"sdf_t{seed}", "weights_sha256": weights["H12"][1],
              "cases": cases, "response_any": response_any, "wrong_better": wrong_better,
              "note": "engineering sensitivity check on training fixtures, not evidence of image-level correctness; a "
                      "wrong SDF scoring better asks for a shortcut / domain-gap investigation (card 9.4)"}
    return existing_or_write(store, f"sdf_t{seed}", record, ("weights_sha256",))


# ------------------------------------------------------------------------------------------- D4: units ----

def unit_key(train_seed, label, arm, scenario, seed):
    return f"gen/t{int(train_seed)}/{label}/{arm}/{scenario}/seed{int(seed)}"


def phase_plan(cfg, phase):
    """What a generation phase samples (card 11): D4a S0/S1 at seed 11, D4b S2/S3 at seed 11, D4c the four scenarios
    at seeds 22 and 33, D5 the four scenarios at the three seeds with the replication training seed."""
    seeds, primary, t = list(cfg["dev"]["seeds"]), int(cfg["primary"]["seed"]), cfg["training"]
    plans = {"d4a": (("S0", "S1"), [primary], t["train_seed"]), "d4b": (("S2", "S3"), [primary], t["train_seed"]),
             "d4c": (tuple(SCENARIOS), [s for s in seeds if s != primary], t["train_seed"]),
             "d5_gen": (tuple(SCENARIOS), seeds, t["replication_seed"])}
    scenarios, chosen, train_seed = plans[phase]
    return {"scenarios": scenarios, "seeds": chosen, "train_seed": int(train_seed)}


def eval_scope(cfg, phase):
    """What an evaluation after ``phase`` reads (cumulative): D4a S0/S1 at seed 11; D4b the four scenarios at seed 11;
    D4c and D5 the four scenarios at the three seeds."""
    seeds, primary, t = list(cfg["dev"]["seeds"]), int(cfg["primary"]["seed"]), cfg["training"]
    scopes = {"d4a": (("S0", "S1"), [primary], t["train_seed"]), "d4b": (tuple(SCENARIOS), [primary], t["train_seed"]),
              "d4c": (tuple(SCENARIOS), seeds, t["train_seed"]), "d5_gen": (tuple(SCENARIOS), seeds,
                                                                             t["replication_seed"])}
    scenarios, chosen, train_seed = scopes[phase]
    return {"scenarios": scenarios, "seeds": chosen, "train_seed": int(train_seed)}


def phase_started(units, envs, phase):
    """Whether any unit of ``phase``'s plan is complete: the report evaluates only the phases that ran, and a phase
    stopped by its gate stays NOT_RUN_BY_STOP_RULE."""
    plan = phase_plan(units.cfg, phase)
    if plan["train_seed"] != units.train_seed:
        return False
    return any(units.unit(envs[label], label, arm, scenario, seed) is not None
               for label in sorted(envs) for seed in plan["seeds"] for scenario in plan["scenarios"]
               if envs[label].valid(SCENARIOS[scenario][0]) for arm in ARMS)


class Units:
    """The saved generation units of one training seed: their keys and expected inputs, without any model (card 13:
    a unit is complete only with every hash equal). H11's S2/S3 are alias units of its S0 (Codex default 8)."""

    def __init__(self, store, settings, hashes, *, d0, train_seed, weights_sha256):
        self.store, self.settings, self.cfg, self.hashes = store, settings, settings["cfg"], hashes
        check_d0_geometry(d0, self.cfg)
        self.d0, self.train_seed, self.weights = d0, int(train_seed), dict(weights_sha256)

    @classmethod
    def from_store(cls, store, settings, hashes, *, d0, train_seed):
        trained = read_report(store, f"train_t{int(train_seed)}")
        if trained is None:
            raise ValueError(f"reports/train_t{train_seed}.json is missing")
        return cls(store, settings, hashes, d0=d0, train_seed=train_seed,
                   weights_sha256={arm: trained["arms"][arm]["weights"]["sha256"] for arm in ARMS})

    @staticmethod
    def is_alias(arm, scenario):
        return ARMS[arm]["spatial_key"] is None and scenario in ("S2", "S3")

    def key(self, label, arm, scenario, seed):
        return unit_key(self.train_seed, label, arm, scenario, seed)

    def inputs(self, env, label, arm, scenario, seed):
        q, flag = SCENARIOS[scenario]
        m = self.cfg["model"]
        out = {"experiment": self.cfg["experiment"], "arm": arm, "channels": ARMS[arm]["channels"], "train_seed": self.train_seed,
               "weights_sha256": self.weights[arm], "sampling_settings": self.hashes["sampling_settings"],
               "sampling_code": self.hashes["sampling_code"], "envelope_sha256": env.sha256(),
               "export_sha256": self.d0["dev_envelopes"][label]["export_sha256"], "scenario": scenario, "q": q,
               "flag": flag, "seed": int(seed), "slices": [int(env.start), int(env.slices)], "rho": m["noise_rho"],
               "t_start": m["t_start_value"], "steps": m["num_inference_steps"], "guidance_scale": m["guidance_scale"]}
        if self.is_alias(arm, scenario):
            out["alias_of"] = self.key(label, arm, "S0", seed)
            out["alias_inputs_sha256"] = sha256_json(self.inputs(env, label, arm, "S0", seed))
        return out

    def unit(self, env, label, arm, scenario, seed):
        """``(folder holding the files, manifest)`` of a complete unit (an alias gives its S0's folder), or None."""
        found = self.store.completed(self.key(label, arm, scenario, seed), self.inputs(env, label, arm, scenario, seed))
        if found is None or not found[1]["meta"].get("alias_of"):
            return found
        source = self.unit(env, label, arm, "S0", seed)
        if source is None:
            raise ValueError(f"{self.key(label, arm, scenario, seed)}: its S0 unit is missing")
        return source[0], found[1]


class Generator(Units):
    """A GPU session of one training seed: both arm models (fp32) from their verified weights, one
    ``ScenarioSampler`` per patient, units sampled, composed, saved and closed (card 11 D4, 13)."""

    def __init__(self, store, settings, hashes, *, d0, train_seed, models, make_unet4, say=print):
        weights = trained_weights(store, train_seed)
        super().__init__(store, settings, hashes, d0=d0, train_seed=train_seed,
                         weights_sha256={arm: w[1] for arm, w in weights.items()})
        check_timesteps(models["scheduler"], self.cfg)
        self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        lock_gpu(store, self.gpu)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.unets = {arm: arm_unet(make_unet4, weights[arm][0], ARMS[arm]["channels"], device=device).float()
                      for arm in ARMS}
        self.models, self.say = models, say
        self.batch = self.cfg["batch"]["pairs"]
        self._sampler = (None, None)

    def sampler(self, label, env, arrays):
        if self._sampler[0] != label:
            self._sampler = (None, None)
            self._sampler = (label, scenario_sampler(env, arrays, self.models, batch=self.cfg["batch"]["pairs"]))
        return self._sampler[1]

    def sample_unit(self, env, arrays, label, arm, scenario, seed, *, phase):
        """Sample and close one unit, or find it complete. Returns its status: COMPLETE, INVALID_SCENARIO (the
        scenario's envelope is invalid: nothing sampled) or FAILED (recorded in its attempt folder)."""
        q, flag = SCENARIOS[scenario]
        if not env.valid(q):
            return INVALID
        key, expected = self.key(label, arm, scenario, seed), self.inputs(env, label, arm, scenario, seed)
        if self.store.completed(key, expected) is not None:
            return "COMPLETE"
        attempt = self.store.begin(key, expected, phase)
        try:
            if self.is_alias(arm, scenario):
                source = self.unit(env, label, arm, "S0", seed)
                if source is None:
                    raise ValueError("its S0 unit is missing")
                manifest = source[0] / "manifest.json"
                write_once_json(attempt / "alias.json", {"alias_of": expected["alias_of"],
                                                         "manifest_sha256": file_sha256(manifest)})
                meta = {"alias_of": expected["alias_of"], "phase": phase}
            else:
                sampler = self.sampler(label, env, arrays)
                out, used, seconds, peak = sample_scenario(sampler, self.unets[arm], self.models, self.cfg, arm=arm,
                                                           scenario=scenario, seed=seed, batch=self.batch)
                self.batch = used
                sdf = None if ARMS[arm]["spatial_key"] is None else sampler.sdf[q]
                meta = save_plain_unit(attempt, env, out, sampler, portable=PRE.enabled(self.cfg))
                meta.update(phase=phase, seconds=seconds, batch=used, peak_gib=peak, path="sequence",
                            slices=env.slices, k_steps=self.cfg["model"]["expected_timesteps"], gpu=self.gpu,
                            dtype=str(next(self.unets[arm].parameters()).dtype),
                            inputs=sampler.input_record(sdf, flag, seed, self.cfg["model"]["noise_rho"]))
            self.store.finish(key, attempt, expected, meta)
            return "COMPLETE"
        except Exception as error:  # noqa: BLE001 - recorded in the attempt folder; the plan continues
            self.store.fail(attempt, error)
            self.say(f"FAILED {key}: {type(error).__name__}: {error}")
            return f"FAILED: {type(error).__name__}: {error}"


def generate_conditioning_scenarios(gen, envs, arrays_of, *, phase, after_patient=None):
    """One generation phase (card 11) after its gate: every dev patient (pre-op envelopes from D0), every seed,
    scenario and arm of the phase. ``arrays_of(label)`` loads a patient's export; ``after_patient(label)`` runs after
    each patient (the Drive sync). Returns ``{unit key: status}``."""
    cfg = gen.cfg
    plan = phase_plan(cfg, phase)
    if plan["train_seed"] != gen.train_seed:
        raise ValueError(f"{phase} samples the models of train seed {plan['train_seed']}, not {gen.train_seed}")
    gate = {"d4a": None, "d4b": "d4b_gate", "d4c": "d4c_gate", "d5_gen": "d5_gate"}[phase]
    if gate is not None:
        record = read_report(gen.store, gate)
        if record is None or not record.get("open"):
            raise SC.StopPipeline(NOT_RUN, f"{phase} needs reports/{gate}.json open")
    status = {}
    for label in sorted(envs):
        env, arrays = envs[label], arrays_of(label)
        for seed in plan["seeds"]:
            for scenario in plan["scenarios"]:
                for arm in ARMS:
                    status[gen.key(label, arm, scenario, seed)] = gen.sample_unit(env, arrays, label, arm, scenario,
                                                                                  seed, phase=phase)
        if after_patient is not None:
            after_patient(label)
    return status


# ------------------------------------------------------------------------------------------ evaluation ----

def row_key(arm, label, scenario, seed):
    return f"{arm}/{label}/{scenario}/seed{int(seed)}"


def collect(units, envs, arrays_of, *, scenarios, seeds):
    """Every readout recomputed from the saved files: ``rows[(arm, label, scenario, seed)]`` (``unit_readout``),
    ``folders`` of the same keys, and the status of every planned unit (COMPLETE, INVALID_SCENARIO, FAILED,
    MISSING, UNREADABLE)."""
    rows, folders, status = {}, {}, {}
    for label in sorted(envs):
        env, arrays = envs[label], None
        for seed in seeds:
            for scenario in scenarios:
                for arm in ARMS:
                    key = (arm, label, scenario, int(seed))
                    name = row_key(*key)
                    if not env.valid(SCENARIOS[scenario][0]):
                        status[name] = INVALID
                        continue
                    found = units.unit(env, label, arm, scenario, seed)
                    if found is None:
                        status[name] = ("FAILED" if units.store.failures(units.key(label, arm, scenario, seed))
                                        else "MISSING")
                        continue
                    arrays = arrays_of(label) if arrays is None else arrays
                    try:
                        rows[key] = EV.unit_readout(env, arrays, found[0], scenario, cfg=units.cfg,
                                                    meta=found[1]["meta"])
                    except Exception as error:  # noqa: BLE001 - a saved unit that cannot be read is reported
                        status[name] = f"UNREADABLE: {type(error).__name__}: {error}"
                        continue
                    folders[key] = found[0]
                    status[name] = "COMPLETE"
    return rows, folders, status


def counts(status):
    out = {}
    for name, value in status.items():
        arm, _, scenario, _ = name.split("/")
        entry = out.setdefault(arm, {}).setdefault(scenario, {"planned": 0, "complete": 0, "invalid": 0, "failed": 0,
                                                              "missing": 0, "unreadable": 0})
        entry["planned"] += 1
        kind = value.split(":")[0]
        entry[{"COMPLETE": "complete", INVALID: "invalid", "FAILED": "failed", "MISSING": "missing",
               "UNREADABLE": "unreadable"}[kind]] += 1
    return out


def evaluate_conditioning(units, envs, arrays_of, d0, *, phase, say=print):
    """The readouts after ``phase`` (card 9), all from saved files: per-unit readouts and automatic checks, S0-vs-S1
    pair readouts, the minimal reference set at q = 1, diversity over seeds (H12 / H11 ratio, collapse warning below
    0.50; H11 variance 0 gives NA), the guards of S0 and S1 (S2/S3 reported only), the hard fail (a guard FAIL or a
    composed volume differing from the source outside F), D4a's futility and the counts. Written once as
    ``reports/eval_{phase}_{digest}.json``."""
    cfg = units.cfg
    scope = eval_scope(cfg, phase)
    if scope["train_seed"] != units.train_seed:
        raise ValueError(f"{phase} reads the units of train seed {scope['train_seed']}")
    primary_seed = int(cfg["primary"]["seed"])
    cohort_of, eligible = d0["cohort_of"], list(d0["primary"]["eligible"])
    rows, folders, status = collect(units, envs, arrays_of, scenarios=scope["scenarios"], seeds=scope["seeds"])
    pairs, references, diversity = {}, {}, {}
    for label in sorted(envs):
        env, arrays = envs[label], None
        for arm in ARMS:
            for seed in scope["seeds"]:
                k0, k1 = (arm, label, "S0", seed), (arm, label, "S1", seed)
                if k0 in folders and k1 in folders:
                    pairs[f"{arm}/{label}/seed{seed}"] = EV.pair_readout(env, folders[k0], folders[k1], cfg=cfg)
                for scenario in ("S0", "S1"):
                    key = (arm, label, scenario, seed)
                    if key in folders:
                        arrays = arrays_of(label) if arrays is None else arrays
                        observed = int(SC.train_flag(arrays["label"])) if cohort_of[label] == "RHUH" else None
                        references[row_key(*key)] = dict(EV.reference_readout(
                            env, arrays, folders[key], cohort=cohort_of[label], cfg=cfg, observed_flag=observed),
                            matches_observed=None if observed is None else SCENARIOS[scenario][1] == observed)
            if len(scope["seeds"]) >= 2:
                for scenario in scope["scenarios"]:
                    chosen = [folders.get((arm, label, scenario, s)) for s in scope["seeds"]]
                    if all(f is not None for f in chosen):
                        diversity.setdefault(label, {}).setdefault(scenario, {})[arm] = EV.diversity(env, chosen,
                                                                                                    cfg=cfg)
    warning = cfg["guards"]["diversity_ratio_warning"]
    for label, by_scenario in diversity.items():
        for scenario, by_arm in by_scenario.items():
            if "H11" in by_arm and "H12" in by_arm:
                h11, h12 = by_arm["H11"]["composed"], by_arm["H12"]["composed"]
                ratio = None if h11 <= 0 else h12 / h11
                by_arm["ratio_composed"] = ratio
                by_arm["collapse_warning"] = None if ratio is None else bool(ratio < warning)
    guards = EV.guards(rows, eligible, cohort_of, scope["seeds"], cfg)
    reported = (EV.guards(rows, eligible, cohort_of, scope["seeds"], cfg, scenarios=("S2", "S3"))
                if "S2" in scope["scenarios"] else {})
    hard = [f"guard {s} {k} FAIL" for s, g in guards.items() for k in ("z", "yx") if g[k]["status"] == EV.FAIL]
    hard += [f"{row_key(*k)}: composed differs from the source outside F ({r['preserve_max']:.2e})"
             for k, r in sorted(rows.items()) if r.get("technical_ok") and not r["preserve_ok"]]
    futility, auto = None, {}
    if primary_seed in scope["seeds"]:
        failures = {}
        for label in eligible:
            reasons = [EV.futility_failure(rows.get(("H12", label, s, primary_seed))) for s in ("S0", "S1")]
            reasons = [r for r in reasons if r is not None]
            if reasons:
                failures[label] = reasons
        share = len(failures) / len(eligible) if eligible else None
        futility = {"failed": failures, "share": share, "n": len(eligible),
                    "stop": bool(share is not None and share >= cfg["futility"]["max_failed_share"])}
        for arm in ARMS:
            auto[arm] = sum(all((rows.get((arm, label, s, primary_seed)) or {}).get("checks", {}).get("pass", False)
                                for s in ("S0", "S1")) for label in eligible)
    record = {"experiment": cfg["experiment"], "phase": phase, "scope": scope, "eligible": eligible,
              "cohort_of": cohort_of, "counts": counts(status), "status": status,
              "units": {row_key(*k): r for k, r in sorted(rows.items())}, "pairs": pairs, "references": references,
              "diversity": diversity, "guards": guards, "guards_reported_only": reported, "hard_fail": hard,
              "futility": futility, "auto_pass_s0_s1": auto}
    record = jsonable(record)
    digest = sha256_json(record)[:12]
    saved = read_report(units.store, f"eval_{phase}_{digest}")
    if saved is None:
        write_report(units.store, f"eval_{phase}_{digest}", record)
    say(f"{phase}: {sum(v == 'COMPLETE' for v in status.values())}/{len(status)} units complete; hard fail "
        f"{len(hard)}; futility {futility and futility['stop']}")
    return record


# ------------------------------------------------------------------------------------------------ gates ----

def open_gate(store, name, record):
    """An open gate is written once as ``reports/{name}.json``; a closed one as ``{name}_closed_{digest}.json``."""
    record = jsonable(record)
    if record["open"]:
        return existing_or_write(store, name, record, ("open", "mode"))
    write_report_once(store, f"{name}_closed_{sha256_json(record)[:12]}", record)
    return record


def write_report_once(store, name, record):
    if read_report(store, name) is None:
        write_report(store, name, record)


def d4b_gate(store, evaluation):
    """D4b runs when D4a's futility rule did not stop (card 11): fewer than half of the H12 patient pairs lack the
    requested cavity or rET or are invalid, over the primary denominator."""
    if evaluation["phase"] != "d4a":
        raise ValueError("the D4b gate reads the D4a evaluation")
    f = evaluation["futility"]
    record = {"gate": "d4b", "open": not f["stop"], "mode": "futility rule", "futility": f}
    if f["stop"]:
        record["status"] = "STOP_FUTILITY"
    return open_gate(store, "d4b_gate", record)


def d4c_gate(store, evaluation, *, sdf, review=None):
    """Card 11's D4c gate: no safety veto, no hard fail, a correct-vs-wrong SDF response and a plausible signal. With a
    review, H12's PairValid point estimate is not below H11's; without one, D4c runs as engineering robustness only,
    when the automatic S0 + S1 checks pass in at least as many H12 patients as H11 patients. A review that does not
    cover the primary denominator (6 patients, both cohorts) leaves PairValid undefined (card 9.1: P_arm is over
    N_primary), so the gate then reads as without review; the reviewed subset is reported, and its vetoes still
    count."""
    if evaluation["phase"] != "d4b":
        raise ValueError("the D4c gate reads the D4b evaluation")
    reasons = []
    if evaluation["futility"]["stop"]:
        reasons.append("D4a futility")
    if evaluation["hard_fail"]:
        reasons.append(f"hard fail: {evaluation['hard_fail'][:3]}")
    if not (sdf and sdf["response_any"]):
        reasons.append("no correct-vs-wrong SDF response above the repeat tolerance")
    stats = (review or {}).get("stats_primary")
    if review is not None and review.get("safety_veto"):
        reasons.append("a reader's safety veto")
    if stats:
        mode = "reviewed"
        if stats["P_H12"] < stats["P_H11"]:
            reasons.append(f"PairValid H12 {stats['P_H12']:.3f} below H11 {stats['P_H11']:.3f}")
    else:
        mode = "engineering_robustness"
        auto = evaluation["auto_pass_s0_s1"]
        if auto["H12"] < auto["H11"]:
            reasons.append(f"automatic S0+S1 checks pass in {auto['H12']} H12 vs {auto['H11']} H11 patients")
    record = {"gate": "d4c", "open": not reasons, "mode": mode, "reasons": reasons,
              "auto_pass_s0_s1": evaluation["auto_pass_s0_s1"], "pair_valid": stats,
              "pair_valid_reviewed_subset": (review or {}).get("stats_reviewed"),
              "note": None if mode == "reviewed" else "engineering robustness only: no review; no D5 or quality "
                                                        "promotion from this proxy (card 11)"}
    return open_gate(store, "d4c_gate", record)


def d5_gate(store, evaluation, *, review):
    """Card 11's D5 gate: D4c complete (every planned unit complete or invalid), the primary point targets met on the
    primary denominator (DeltaP >= 0.20 and P_H12 >= 0.80 with a review) and every S0/S1 guard PASS."""
    if evaluation["phase"] != "d4c":
        raise ValueError("the D5 gate reads the D4c evaluation")
    reasons = []
    unfinished = sorted(k for k, v in evaluation["status"].items() if v not in ("COMPLETE", INVALID))
    if unfinished:
        reasons.append(f"{len(unfinished)} D4c units not complete")
    stats = (review or {}).get("stats_primary")
    if not stats:
        reasons.append("no review on the primary denominator (NOT_REVIEWED never passes)")
    elif not (stats["targets"]["delta_p"] and stats["targets"]["p_h12"]):
        reasons.append(f"primary point targets not met (DeltaP {stats['delta_p']:.3f}, P_H12 {stats['P_H12']:.3f})")
    failed = [f"{s} {k} {g[k]['status']}" for s, g in evaluation["guards"].items() for k in ("z", "yx")
              if g[k]["status"] != EV.PASS]
    if failed:
        reasons.append(f"guards not PASS: {failed}")
    if review is not None and review.get("safety_veto"):
        reasons.append("a reader's safety veto")
    record = {"gate": "d5", "open": not reasons, "mode": "primary point targets and full guards",
              "reasons": reasons, "pair_valid": stats}
    return open_gate(store, "d5_gate", record)


# ------------------------------------------------------------------------------------------------ review ----

class ReviewItems(Mapping):
    """``items[(label, arm, scenario)]`` for ``export_review``, loaded on access: the pre-op T1ce, the scenario
    envelope, the composed MRI in the full frame (the source outside the generated slices), the generated labels and
    the validity mask (zero outside the generated slices) and the frame affine."""

    def __init__(self, units, envs, arrays_of, cohort_of, records, seed):
        self.units, self.envs, self.arrays_of, self.cohort_of = units, envs, arrays_of, cohort_of
        self.records, self.seed = list(records), int(seed)

    def __getitem__(self, record):
        label, arm, scenario = record
        env = self.envs[label]
        found = self.units.unit(env, label, arm, scenario, self.seed)
        if found is None:
            raise KeyError(f"{row_key(arm, label, scenario, self.seed)}: no complete unit for review")
        image, labels, validity, _, _ = EV.load_unit(found[0])
        arrays = self.arrays_of(label)
        zs = env.zs
        mri = np.asarray(env.source, np.float32).copy()
        mri[zs] = image
        full_labels = np.zeros(env.support.shape, np.uint8)
        full_labels[zs] = labels
        full_validity = np.zeros(env.support.shape, np.uint8)
        full_validity[zs] = validity
        return {"cohort": self.cohort_of[label], "pre": np.asarray(arrays["pre_image"], np.float32),
                "envelope": env.envelopes[SCENARIOS[scenario][0]].astype(np.uint8), "mri": mri,
                "labels": full_labels, "validity": full_validity, "affine": np.asarray(arrays["frame_affine"], float)}

    def __iter__(self):
        return iter(self.records)

    def __len__(self):
        return len(self.records)


def review_folder(store, train_seed):
    return store.root / "review" / f"t{int(train_seed)}"


def export_blinded_review(units, envs, arrays_of, d0, *, include_rhuh=False, rights_basis=None):
    """Card 9.1 and 12 with the Codex review of the deliverable: every valid record (patient, arm, scenario) of the
    primary dev patients at seed 11, codes fixed from the review seed before export (primary set P.., q-extreme set
    X..), the reader package (NIfTI + CSV forms) under ``review/t{seed}/package`` and the key outside it; RHUH only
    with ``include_rhuh`` and a written rights basis. A record whose unit is not complete is not exported and is
    listed in ``failed_records.json`` (card 9.1: a technical failure counts as PairValid 0, never dropped). The
    package is checked for hidden names before it is returned."""
    cfg = units.cfg
    seed = int(cfg["primary"]["seed"])
    eligible = d0["primary"]["eligible"]
    records = [r for r in EV.review_records(eligible) if envs[r[0]].valid(SCENARIOS[r[2]][0])]
    codes = EV.assign_codes(records, cfg["review"]["seed"])
    failed = {c: list(r) for c, r in codes.items() if units.unit(envs[r[0]], r[0], r[1], r[2], seed) is None}
    folder = review_folder(units.store, units.train_seed)
    items = ReviewItems(units, envs, arrays_of, d0["cohort_of"], [r for c, r in codes.items() if c not in failed],
                        seed)
    record = EV.export_review(items, folder, codes={c: r for c, r in codes.items() if c not in failed},
                              rubric_version=cfg["review"]["rubric_version"], include_rhuh=include_rhuh,
                              rights_basis=rights_basis)
    write_once_json(folder / "failed_records.json", {"status": "TECHNICAL_FAILURE: no complete unit", "codes": failed})
    problems = EV.check_package(folder, codes)
    if problems:
        raise ValueError(f"The reader package names hidden fields: {problems[:5]}")
    return dict(record, technical_failures=sorted(failed), package=str(folder / "package"),
                returned=str(folder / "returned"))


def import_reviews(units, d0, *, evaluation):
    """Codex review of the deliverable: every returned CSV in ``review/t{seed}/returned`` read and checked (known
    exported codes, one reader per file, the frozen rubric version, no missing or duplicate code, no filled-in
    score), PairValid per patient and arm with the automatic checks of seed 11, the conservative primary, reader
    agreement and every veto. Written once as ``reports/review_t{seed}_{digest}.json``."""
    cfg = units.cfg
    folder = review_folder(units.store, units.train_seed)
    key_path = units.store.local(Path("review", f"t{units.train_seed}", "key.json"))
    export_path = units.store.local(Path("review", f"t{units.train_seed}", "export.json"))
    if key_path is None or export_path is None:
        raise ValueError("No review export in this run")
    codes = {c: tuple(v) for c, v in json.loads(key_path.read_text(encoding="utf-8")).items()}
    exported = set(json.loads(export_path.read_text(encoding="utf-8"))["exported"])
    forms, files = {}, []
    for path in sorted((folder / "returned").glob("*.csv")):
        reader, rows = EV.read_form(path, codes={c: codes[c] for c in exported},
                                    rubric_version=cfg["review"]["rubric_version"])
        clash = set(forms.get(reader, {})) & set(rows)
        if clash:
            raise ValueError(f"{path.name}: {reader} scored {sorted(clash)[:5]} twice")
        forms.setdefault(reader, {}).update(rows)
        files.append({"file": path.name, "sha256": file_sha256(path), "reader": reader, "rows": len(rows)})
    seed = int(cfg["primary"]["seed"])
    auto = {}
    for code, (label, arm, scenario) in codes.items():
        unit = evaluation["units"].get(row_key(arm, label, scenario, seed))
        auto[(label, arm, scenario)] = (unit or {}).get("checks", {"pass": False})
    eligible = d0["primary"]["eligible"]
    table, per_reader = EV.pair_valid_table(codes, forms, auto, eligible, exported)
    failed_path = units.store.local(Path("review", f"t{units.train_seed}", "failed_records.json"))
    failed = json.loads(failed_path.read_text(encoding="utf-8"))["codes"] if failed_path is not None else {}
    for label, arm, scenario in failed.values():  # card 9.1: a technical failure is PairValid 0, never dropped
        if scenario in EV.PRIMARY_SCENARIOS and label in table:
            table[label][arm] = 0
            for rows in per_reader.values():
                rows.setdefault(label, {})[arm] = 0
    status, reviewed = EV.review_status(forms, table)
    cohort_of = d0["cohort_of"]
    stats = EV.pair_valid_stats({k: table[k] for k in reviewed}, cohort_of, cfg) if reviewed else None
    cohorts = sorted({cohort_of[k] for k in reviewed})
    primary_ok = len(reviewed) >= cfg["dev"]["min_eligible"] and (not cfg["dev"]["both_cohorts"] or len(cohorts) == 2)
    vetoes = [{"code": c, "record": list(codes[c]), "reader": r, "reasons": row["veto_reasons"]}
              for r, rows in sorted(forms.items()) for c, row in sorted(rows.items()) if row["veto"]]
    record = {"experiment": cfg["experiment"], "phase": f"review_t{units.train_seed}", "files": files,
              "readers": sorted(forms), "status": status, "reviewed": reviewed,
              "not_reviewed": sorted(set(eligible) - set(reviewed)), "table": table, "per_reader": per_reader,
              "agreement": EV.agreement(per_reader), "stats_reviewed": stats,
              "stats_primary": stats if primary_ok else None,
              "primary_denominator": {"n": len(reviewed), "cohorts": cohorts, "ok": primary_ok},
              "safety_veto": bool(vetoes) if forms else None, "vetoes": vetoes}
    record = jsonable(record)
    name = f"review_t{units.train_seed}_{sha256_json(record)[:12]}"
    write_report_once(units.store, name, record)
    return record


# ------------------------------------------------------------------------------------------------ viewer ----

def viewer_volumes(units, envs, arrays_of, label, arm, scenario, seed):
    """One unit's rows for the viewer on the generated slices (card 12): source, raw and composed MRI as f (the
    patient's pre-op levels), composed minus source, the composition weight and the scenario SDF, with the envelope
    and the generated labels for the outlines. None when the unit is missing or the scenario is invalid."""
    from .residual_test import to_f
    from .working_grid import image_back

    env = envs[label]
    q = SCENARIOS[scenario][0]
    if not env.valid(q):
        return None
    found = units.unit(env, label, arm, scenario, seed)
    if found is None:
        return None
    image, labels, _, raw_images, _ = EV.load_unit(found[0])
    zs = env.zs
    source = np.asarray(env.source, np.float32)[zs]
    raw = image_back(raw_images, env.crop, env.support.shape[1:])
    f = lambda v: to_f(v, env.levels)
    return {"rows": [("source", f(source), (-0.3, 2.5), "gray"), ("raw", f(raw), (-0.3, 2.5), "gray"),
                     ("composed", f(image), (-0.3, 2.5), "gray"),
                     ("composed - source", f(image) - f(source), (-1.0, 1.0), "coolwarm"),
                     ("weight", np.asarray(env.weight[zs], np.float32), (0.0, 1.0), "viridis"),
                     ("SDF", np.asarray(env.sdf[q][zs], np.float32), (-1.0, 1.0), "coolwarm")],
            "envelope": np.asarray(env.envelopes[q][zs], bool), "labels": labels}


def render_unit(volumes, *, index, rows, envelope, masks, title=""):
    """PNG bytes: the chosen rows, axial / coronal / sagittal through ``index`` (z, y, x) of the generated extent,
    each row with its own window and colour map, a 1-mm aspect; the envelope and the generated labels outlined on
    request."""
    import io

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen = [r for r in volumes["rows"] if r[0] in rows]
    z, y, x = index
    fig, axes = plt.subplots(len(chosen), 3, figsize=(9.6, 3.2 * len(chosen)), squeeze=False)
    outlines = []
    if envelope:
        outlines.append((volumes["envelope"], "tab:orange"))
    if masks:
        outlines += [(volumes["labels"] == k, c) for k, c in ((1, "tab:cyan"), (2, "tab:green"), (3, "tab:red"))]
    cut = lambda v: (v[z], v[:, y, :], v[:, :, x])
    for r, (name, volume, window, cmap) in enumerate(chosen):
        for c, (plane, view) in enumerate(zip(cut(volume), ("axial", "coronal", "sagittal"))):
            ax = axes[r][c]
            ax.imshow(plane, cmap=cmap, vmin=window[0], vmax=window[1], origin="lower", interpolation="nearest",
                      aspect=1.0)
            for mask, color in outlines:
                part = cut(mask)[c]
                if part.any():
                    ax.contour(part.astype(float), levels=[0.5], colors=color, linewidths=0.7)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{name} | {view}", fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=90)
    plt.close(fig)
    return buffer.getvalue()


def create_conditioning_viewer(load, options, *, rows=("source", "raw", "composed", "composed - source", "weight",
                                                       "SDF")):
    """A live viewer (card 12): ``options`` maps each dropdown to its choices (unblinded: patient, arm, scenario,
    seed; blinded: code only) and ``load(**choice)`` returns ``(volumes, title)`` or ``(None, reason)``. Sliders move
    the cut and redraw the images; the envelope and mask outlines start off; a z profile of the shown rows is drawn
    below."""
    from html import escape

    import ipywidgets as widgets

    menus = {name: widgets.Dropdown(options=list(values), description=name) for name, values in options.items()}
    shown = widgets.SelectMultiple(options=list(rows), value=tuple(rows[:3]), description="Rows", rows=len(rows))
    envelope = widgets.Checkbox(value=False, description="Envelope outline")
    masks = widgets.Checkbox(value=False, description="Mask outlines")
    sliders = [widgets.IntSlider(description=name, min=0, max=1, continuous_update=True) for name in ("z", "y", "x")]
    views, profile, status = widgets.Image(format="png"), widgets.Image(format="png"), widgets.HTML()
    state = {"volumes": None, "title": ""}

    def refresh(_=None):
        try:
            volumes = state["volumes"]
            if volumes is None:
                return
            index = tuple(min(s.value, s.max) for s in sliders)
            views.value = render_unit(volumes, index=index, rows=shown.value, envelope=envelope.value,
                                      masks=masks.value, title=state["title"])
            profile.value = render_profile([(n, v) for n, v, _, _ in volumes["rows"] if n in shown.value],
                                           y=index[1], x=index[2], title=f"z profile at y={index[1]}, x={index[2]}")
            status.value = escape(f"{state['title']}: cut {index}")
        except Exception as error:  # noqa: BLE001 - shown in the viewer
            status.value = '<span style="color:#b42318">' + escape(f"{type(error).__name__}: {error}") + "</span>"

    def reset(_=None):
        volumes, title = load(**{name: menu.value for name, menu in menus.items()})
        state["volumes"], state["title"] = volumes, title
        if volumes is None:
            status.value = escape(str(title))
            return
        shape = volumes["rows"][0][1].shape
        envelope_voxels = volumes["envelope"]
        centre = (np.argwhere(envelope_voxels).mean(axis=0).round().astype(int) if envelope_voxels.any()
                  else np.array(shape) // 2)
        for slider, size, c in zip(sliders, shape, centre):
            slider.unobserve(refresh, names="value")
            slider.max, slider.value = size - 1, int(c)
            slider.observe(refresh, names="value")
        refresh()

    for menu in menus.values():
        menu.observe(reset, names="value")
    for control in (*sliders, shown, envelope, masks):
        control.observe(refresh, names="value")
    box = widgets.VBox([widgets.HBox(list(menus.values())), widgets.HBox([shown, envelope, masks]), *sliders, status,
                        views, profile])
    box.controls = {"menus": menus, "rows": shown, "envelope": envelope, "masks": masks, "sliders": sliders,
                    "views": views, "profile": profile, "status": status, "refresh": refresh, "reset": reset}
    reset()
    return box


def unblinded_loader(units, envs, arrays_of):
    def load(patient, arm, scenario, seed):
        volumes = viewer_volumes(units, envs, arrays_of, patient, arm, scenario, seed)
        q, flag = SCENARIOS[scenario]
        title = f"{patient} {arm} {scenario} (q={q:g}, rET {'present' if flag else 'absent'}) seed {seed}"
        return (volumes, title) if volumes is not None else (None, f"No saved unit or invalid scenario: {title}")
    return load


def blinded_loader(units, envs, arrays_of):
    """The blinded mode (card 12): a code shows only its requested scenario; patient, arm and run stay hidden (the
    key is read from the run's private storage)."""
    key_path = units.store.local(Path("review", f"t{units.train_seed}", "key.json"))
    if key_path is None:
        raise ValueError("No review export in this run")
    codes = json.loads(key_path.read_text(encoding="utf-8"))
    seed = int(units.cfg["primary"]["seed"])

    def load(code):
        label, arm, scenario = codes[code]
        volumes = viewer_volumes(units, envs, arrays_of, label, arm, scenario, seed)
        return (volumes, f"{code}: {EV.requested_text(scenario)}") if volumes is not None else (None, f"{code}: missing")
    return load, sorted(codes)


# ------------------------------------------------------------------------------------------------ report ----

def finalize_conditioning_report(store, *, d0, d2=None, evaluations=None, sdf=None, reviews=None):
    """Card 14 with Codex default 19: every criterion with its status and a proposed decision from the saved records;
    NA and NOT_REVIEWED never pass; ITERATE and "only copies labels" are left to the researcher. ``evaluations``:
    ``{"d4a"|"d4b"|"d4c"|"d5_gen": record}`` (the latest of each that ran); ``sdf`` and ``reviews``: ``{train seed:
    record}``. Phases that did not run are NOT_RUN_BY_STOP_RULE. Written once as ``reports/report_{digest}.json``."""
    evaluations, sdf, reviews = evaluations or {}, sdf or {}, reviews or {}
    seeds = sorted(sdf) or sorted(reviews)
    c = {}
    stops = (d0 or {}).get("stops", {})
    if "crop" in stops:
        c["stop_crop"] = stops["crop"]
    if "data" in stops:
        c["stop_data"] = stops["data"]
    if "representation" in stops:
        c["stop_representation"] = stops["representation"]
    if d2 is not None and d2.get("status") == "STOP_REPRESENTATION_REVIEW":
        c["stop_representation"] = d2["cache"]["representation_gate"]["failed"]
    d4a = evaluations.get("d4a")
    if d4a and d4a["futility"] and d4a["futility"]["stop"]:
        c["futility"] = f"{len(d4a['futility']['failed'])}/{d4a['futility']['n']} H12 patient pairs fail"
    first = seeds[0] if seeds else None
    if first is not None and first in sdf:
        c["sdf_response"] = bool(sdf[first]["response_any"])
    latest = next((evaluations[p] for p in ("d4c", "d4b", "d4a") if p in evaluations), None)
    if latest is not None:
        c["hard_fail"] = latest["hard_fail"] or None
        c["guards"] = latest["guards"]
    primary_review = reviews.get(first) if first is not None else None
    c["review_status"] = (primary_review or {}).get("status", "NOT_REVIEWED")
    c["primary"] = [(reviews.get(s) or {}).get("stats_primary") for s in sorted(reviews)] or None
    c["safety_veto"] = (primary_review or {}).get("safety_veto")
    if d0 is not None and d0.get("status") == "INCONCLUSIVE":
        proposal = {"proposed": "INCONCLUSIVE", "criteria": [{"criterion": "d0_denominator", "status": "INCONCLUSIVE",
                                                              "detail": stops.get("inconclusive")}],
                    "needs_human": ["ITERATE", "only copies labels"]}
    else:
        proposal = EV.propose_decision(c)
    ran = {"d4a": "d4a" in evaluations, "d4b": "d4b" in evaluations, "d4c": "d4c" in evaluations,
           "d5": "d5_gen" in evaluations}
    record = {"experiment": (d0 or {}).get("experiment", "EXP-2026-014"), "phase": "report", "proposal": proposal,
              "phases": {k: "RUN" if v else NOT_RUN for k, v in ran.items()},
              "denominators": {"dev": len((d0 or {}).get("eligibility", {})),
                               "primary_eligible": (d0 or {}).get("primary"),
                               "counts": {p: e["counts"] for p, e in evaluations.items()}},
              "criteria_input": c,
              "note": "a proposal for the researcher; synthetic scenario outputs are hypothetical conditions, never "
                      "the patient's actual outcome, and generated labels are not ground truth"}
    record = jsonable(record)
    write_report_once(store, f"report_{sha256_json(record)[:12]}", record)
    return record
