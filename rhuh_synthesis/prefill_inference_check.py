"""Inference-only check of EXP-2026-015 r1 (card EXP-2026-015-INFERENCE-CHECK): is the global RAW blur of r1
the one-step readout, the I12 backbone or the PRE-fill start?

r1's weights, inputs and noise are reused and only the readout changes (card §3-§4):

- ``COMMON`` is I12 step 500 with the edit-mask column zeroed. It is rebuilt here and must hash equal to r1's
  common-init lock.
- ``ONE_PASS_T501`` and ``ONE_PASS_T201``: one conditional forward from ``x = a_t S + b_t eps``, then
  ``Y_hat = (x - b_t h) / a_t``. At t = 501 this is r1's generation formula, checked equal to ``translate``.
- ``DDIM20_T501``: deterministic DDIM (eta 0) from the same ``x_501``. The forward is conditional only, with
  no CFG, no anchoring and no clamp. The last step returns the x0 prediction.
- ``ORACLE_DDIM20_T501``: the same sampler started from the registered POST latent Y (a TRAIN diagnostic
  oracle, not deployable).
- ``B_R1``: r1's saved arm-B latents (one pass after the EXP-015 training), read from Drive and decoded here.

The r1 run folder is opened read only: files are fetched by ID with an MD5 check, and nothing is uploaded
there. Any parity failure stops the run (BLOCKED). For each case:
1. The PRE-only readouts receive P, S, the PRE label fractions and the edit channel only.
2. Then the target is read, and the oracle and r1's latents follow.
3. Then the references ``FV0 = decode(S)`` and ``V0 = decode(Y)``, and the metrics.

Detail and z roughness are the half-second-difference readout of ``generator_diagnostics_regions.Comparison``,
taken on the 1 mm frame. They are reported as ratios to FV0 in TISSUE (G + outside F, where S is the real PRE);
MAE and SSIM against V0 in CORE are descriptive.

Phases: P0 binds, P1 runs the cases, P2 aggregates and drafts the label, P3 publishes.
"""
import json
import math
import operator
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from . import generator_diagnosis_r2_launch as L
from . import generator_diagnosis_r2_report as REP2
from . import generator_diagnostics_gpu as GPU
from . import generator_diagnostics_launch as L1
from . import generator_diagnostics_regions as GR
from . import prefill_translation_data as D
from . import prefill_translation_model as M
from . import prefill_translation_run as PR
from . import text3d_review as R

CONFIG = "configs/experiments/EXP-2026-015-INFERENCE-CHECK.json"
VERSION = "prefill-inference-check-v1"
ONE, DDIM, ORACLE, ONE_T201, TRAINED = "ONE_PASS_T501", "DDIM20_T501", "ORACLE_DDIM20_T501", "ONE_PASS_T201", "B_R1"
READOUTS = (ONE, DDIM, ORACLE, ONE_T201, TRAINED)
GENERATED = (ONE, DDIM, ORACLE, ONE_T201)  # computed here; B_R1 is read from r1
PRE_ONLY = (ONE, DDIM, ONE_T201)  # generated before the target bundle of the case is read
REFERENCES = ("POST", "FV0")  # V0 = decode(Y) and the no-op FV0 = decode(S)
REGIONS = ("TISSUE", "G", "OUTSIDE_F", "CORE")
LABELS = ("ONE_STEP_READOUT", "BACKBONE_BLUR", "INIT_GAP", "MIXED", "BLOCKED")
REQUIRES = {"P1": "P0"}
DECISION_KEYS = frozenset({"post_fraction_readout", "one_vs_ddim_factor", "cases_needed", "blur_fraction",
                           "oracle_fraction", "oversharp_factor", "z_factor", "training_blur_fraction",
                           "cases_required"})
KEYS = ("status", "na_reason", "roi_voxels", "measured_voxels", "texture_voxels", "mae", "ssim", "pred_detail_yx",
        "ref_detail_yx", "detail_yx_ratio", "pred_roughness_z", "ref_roughness_z", "roughness_z_ratio")
CODE = tuple(dict.fromkeys(("prefill_inference_check.py", "generator_diagnosis_r2_report.py") + PR.CODE))
TAGS = ("INFERENCE_ONLY", "TRAIN_DIAGNOSTIC", "NOT_CLINICALLY_VALIDATED")
ORACLE_TAG = "TRAIN_DIAGNOSTIC_ORACLE"


def readout_text(name, spec):
    """Readable caption of one readout from its registered spec."""
    if name == TRAINED:
        return f"nhánh B của r1: một bước từ t = {spec['start']} sau 500 update EXP-015"
    how = "một bước" if spec["steps"] == 1 else f"DDIM {spec['steps']} bước"
    if name == ORACLE:
        return f"ORACLE: {how} từ POST thật thêm nhiễu ở t = {spec['start']} (init chung)"
    return f"{how} từ PRE-fill S ở t = {spec['start']} (init chung)"


# ----------------------------------------------------------------------------------------------- config ----

def load_config(repo_root="."):
    """The registered check config, validated (card §Frozen evaluation)."""
    cfg = json.loads((Path(repo_root) / CONFIG).read_text(encoding="utf-8"))
    return validate_config(cfg)


def validate_config(cfg):
    """Refuse any readout table, case list or decision rule other than the card's."""
    if cfg.get("version") != VERSION or cfg.get("experiment") != "EXP-2026-015-INFERENCE-CHECK":
        raise ValueError("Not the registered EXP-2026-015-INFERENCE-CHECK config")
    readouts = cfg.get("readouts") or {}
    if tuple(readouts) != READOUTS:
        raise ValueError(f"Readouts must be exactly {READOUTS}, in this order")
    for name, spec in readouts.items():
        ddim_timesteps(spec["start"], spec["steps"])
        weights = "R1_ARM_B" if name == TRAINED else "COMMON"
        source = "Y" if name == ORACLE else "S"
        if spec["weights"] != weights or spec["source"] != source:
            raise ValueError(f"{name}: weights {spec['weights']} / source {spec['source']} differ from the card")
    schedule = {name: (readouts[name]["start"], readouts[name]["steps"]) for name in READOUTS}
    if (schedule[ONE] != (501, 1) or schedule[TRAINED] != (501, 1) or schedule[DDIM][0] != 501
            or schedule[DDIM][1] < 2 or schedule[ORACLE] != schedule[DDIM] or schedule[ONE_T201][1] != 1):
        raise ValueError("The primary readouts must share x_501 with r1, and the oracle the DDIM schedule")
    cases, seeds = cfg.get("cases") or [], cfg.get("seeds") or []
    if (not cases or len(set(cases)) != len(cases) or not seeds or len(set(seeds)) != len(seeds)
            or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)):
        raise ValueError("Cases and seeds must be non-empty and unique; seeds are integers")
    if cfg.get("condition") != "P" or cfg["parent"].get("latent_arm") != "B":
        raise ValueError("The image condition is P (I12's own) and B_R1 reads r1's arm B")
    rule = cfg.get("decision") or {}
    if set(rule) != DECISION_KEYS or any(isinstance(value, bool) or not isinstance(value, (int, float))
                                         or not value > 0 for value in rule.values()):
        raise ValueError("Decision thresholds must be the registered positive numbers")
    if rule["cases_required"] != len(cases) or not 1 <= rule["cases_needed"] <= len(cases):
        raise ValueError("Every registered case is required, and cases_needed lies in 1..cases")
    if not rule["blur_fraction"] < min(rule["post_fraction_readout"], rule["oracle_fraction"]):
        raise ValueError("The blur bound must lie below the readout and oracle bounds, so labels cannot overlap")
    metrics = cfg.get("metrics") or {}
    if tuple(metrics.get("regions") or {}) != REGIONS or metrics.get("primary_region") != "TISSUE":
        raise ValueError(f"Regions must be {REGIONS}, TISSUE primary")
    if cfg["figures"]["seed"] not in seeds:
        raise ValueError("The figure seed must be one of the generated seeds")
    return cfg


def planned_units(check):
    """Every (readout, case, seed) unit; keys are stable identifiers."""
    return [{"key": f"{readout}|{case}|s{seed}", "readout": readout, "case": case, "seed": int(seed)}
            for case in check["cases"] for readout in READOUTS for seed in check["seeds"]]


def plan_summary(repo_root="."):
    """What the check will do, from the validated configs alone (no data, model, GPU or Drive): CLI ``--check``."""
    check, cfg = load_config(repo_root), D.load_config(repo_root)
    readouts = {name: dict(spec, timesteps=ddim_timesteps(spec["start"], spec["steps"]))
                for name, spec in check["readouts"].items()}
    units = planned_units(check)
    generated = [u for u in units if u["readout"] != TRAINED]
    return {"experiment": check["experiment"], "card": check["card"], "parent_run": check["parent"]["run_tag"],
            "cases": check["cases"], "seeds": check["seeds"], "readouts": readouts, "planned_units": len(units),
            "generated_units": len(generated), "read_from_r1": len(units) - len(generated),
            "forwards_per_slice": sum(check["readouts"][u["readout"]]["steps"] for u in generated),
            "noise_stream": cfg["generation"]["noise_stream"], "decision": check["decision"],
            "output": "RHUH-GBM/synthesis/" + "/".join(check["output"]["drive_run"]) + "/<RUN_TAG>",
            "estimates": check["estimates"]}


# ---------------------------------------------------------------------------------------------- readout ----

def ddim_timesteps(start, steps):
    """Strictly decreasing ``start - floor(i * start / steps)`` for i = 0..steps-1 (501, 476, ..., 26 for 20)."""
    if isinstance(start, bool) or isinstance(steps, bool):
        raise TypeError("start and steps are integers")
    start, steps = operator.index(start), operator.index(steps)
    if not 1 <= steps <= start <= 999:
        raise ValueError("Need 1 <= steps <= start <= 999")
    return [start - (index * start) // steps for index in range(steps)]


@torch.no_grad()
def ddim_readout(unet, *, source, condition, labels, edit, noise, alphas, start, steps, embedding, batch=2):
    """Deterministic DDIM from ``x = a_t0 Z + b_t0 eps``; returns the last x0 prediction [L,4,h,w] (CPU float32).

    Eta is 0; there is one conditional forward per step, with no CFG, no anchoring and no clamp. Each step is
    ``x0 = (x - b_t h) / a_t`` and then ``x <- a_t' x0 + b_t' h``. With one step this is
    ``prefill_translation_model.translate``: the same operations in the same order.
    """
    times = ddim_timesteps(start, steps)
    pairs = [M.coefficients(alphas, timestep)[:2] for timestep in times]
    reference = next(unet.parameters())
    device = reference.device
    outputs = []
    for first in range(0, len(source), batch):
        rows = slice(first, min(first + batch, len(source)))

        def take(value, rows=rows):
            return torch.as_tensor(value)[rows].to(device=device, dtype=torch.float32)

        a, b = (value.to(device) for value in pairs[0])
        x = a * take(source) + b * take(noise)
        cond, lab, ed = take(condition), take(labels), take(edit)
        states = embedding.to(device=device, dtype=reference.dtype)[None].expand(len(x), -1, -1)
        for index, timestep in enumerate(times):
            a, b = (value.to(device) for value in pairs[index])
            inputs = M.pack_inputs(x, cond, lab, ed).to(reference.dtype)
            h = M.head(unet, inputs, states, timestep=timestep).float()
            x0 = M.reconstruct(x, h, a, b)
            if index + 1 < len(times):
                a_next, b_next = (value.to(device) for value in pairs[index + 1])
                x = a_next * x0 + b_next * h
            else:
                x = x0
        if not bool(torch.isfinite(x).all()):
            raise FloatingPointError(f"Non-finite readout in slices {rows.start}-{rows.stop - 1}")
        outputs.append(x.cpu())
    return torch.cat(outputs)


# ---------------------------------------------------------------------------------------------- metrics ----

def case_regions(inputs, post_valid):
    """Slab ROIs (card §Frozen evaluation) and the slab validity: predicted crop coverage & POST valid."""
    family, regions = inputs.family, inputs.regions
    full = {"TISSUE": regions["G"] | regions["preserve"], "G": regions["G"], "OUTSIDE_F": regions["preserve"],
            "CORE": regions["core"]}
    valid = PR.frame_validity(family) & np.asarray(post_valid, bool)
    zs = family.zs
    return {name: np.asarray(mask, bool)[zs] for name, mask in full.items()}, valid[zs]


def slab_metrics(slab, refs, regions, valid, levels, *, min_voxels):
    """Texture ratios, MAE and SSIM of one slab volume [L,H,W].

    Read against FV0 in TISSUE, G and OUTSIDE_F, and against V0 in CORE and TISSUE. ``refs`` holds the FV0
    and V0 slabs.
    """
    out = {}
    for reference, names in (("FV0", ("TISSUE", "G", "OUTSIDE_F")), ("V0", ("CORE", "TISSUE"))):
        comparison = GR.Comparison(slab, refs[reference], valid, levels)
        for name in names:
            row = comparison.read(regions[name], min_voxels=min_voxels)
            out[f"{name}_vs_{reference}"] = {key: row.get(key) for key in KEYS}
    return out


def _mean(values):
    """Mean of the finite values; None when none is finite."""
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def _median(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.median(values)) if values else None


def _descriptive(rows_vs_fv0, rows_core):
    return {"tissue_mae_vs_FV0": _mean([r["mae"] for r in rows_vs_fv0]),
            "core_detail_vs_V0": _mean([r["detail_yx_ratio"] for r in rows_core]),
            "core_mae_vs_V0": _mean([r["mae"] for r in rows_core]),
            "core_ssim_vs_V0": _mean([r["ssim"] for r in rows_core])}


def aggregate(check, units, cases):
    """Per case, the seed means of the TISSUE ratios of every readout; medians over the complete cases.

    A case is complete when its reference record and every planned unit exist with TISSUE ratios. The rule
    reads only complete cases; ``missing`` names what is lacking, and the decision then says BLOCKED.
    """
    seeds, per_case, missing = check["seeds"], {}, {}
    for case in check["cases"]:
        values, problems = {}, []
        record = cases.get(case)
        if record is None or record.get("status") != "COMPLETE":
            problems.append("reference record missing")
        else:
            references = record["references"]
            post, noop = references["REF_V0"]["TISSUE_vs_FV0"], references["REF_FV0"]
            if post["detail_yx_ratio"] is None or post["roughness_z_ratio"] is None:
                problems.append("POST reference ratio NA")
            else:
                values["POST"] = {"detail": post["detail_yx_ratio"], "z": post["roughness_z_ratio"]}
            values["FV0"] = dict(detail=noop["TISSUE_vs_FV0"]["detail_yx_ratio"],
                                 z=noop["TISSUE_vs_FV0"]["roughness_z_ratio"],
                                 **_descriptive([noop["TISSUE_vs_FV0"]], [noop["CORE_vs_V0"]]))
        for readout in READOUTS:
            rows = [units.get(f"{readout}|{case}|s{seed}") for seed in seeds]
            if any(row is None or row.get("status") != "COMPLETE" for row in rows):
                problems.append(f"{readout}: unit missing or failed")
                continue
            tissue = [row["metrics"]["TISSUE_vs_FV0"] for row in rows]
            detail = [row["detail_yx_ratio"] for row in tissue]
            z = [row["roughness_z_ratio"] for row in tissue]
            if any(value is None for value in detail + z):
                problems.append(f"{readout}: TISSUE ratio NA")
                continue
            values[readout] = dict(detail=float(np.mean(detail)), z=float(np.mean(z)), detail_by_seed=detail,
                                   z_by_seed=z, **_descriptive(tissue, [row["metrics"]["CORE_vs_V0"] for row in rows]))
        per_case[case] = values
        if problems:
            missing[case] = problems
    complete = [case for case in check["cases"] if case not in missing]
    names = READOUTS + REFERENCES
    return {"per_case": per_case, "complete": complete, "missing": missing,
            "medians": {name: _median([per_case[c][name]["detail"] for c in complete]) for name in names},
            "z_medians": {name: _median([per_case[c][name]["z"] for c in complete]) for name in names},
            "denominators": {"cases": len(check["cases"]), "complete_cases": len(complete),
                             "planned_units": len(check["cases"]) * len(READOUTS) * len(seeds),
                             "complete_units": sum(1 for u in units.values() if u.get("status") == "COMPLETE"),
                             "failed_units": sum(1 for u in units.values() if u.get("status") != "COMPLETE")}}


def _ratio(a, b):
    return a / b if a is not None and b else None


def decide(summary, rule, *, blocked=None):
    """Draft label of the card's table; BLOCKED on a parity failure, a blocked run or an incomplete case."""
    if blocked:
        return {"label": "BLOCKED", "flags": [], "reason": str(blocked)}
    complete = summary["complete"]
    if len(complete) < rule["cases_required"]:
        return {"label": "BLOCKED", "flags": [],
                "reason": f"{len(complete)}/{rule['cases_required']} complete cases; missing {summary['missing']}"}
    m, z, per_case = summary["medians"], summary["z_medians"], summary["per_case"]
    post, one, ddim, oracle, trained = m["POST"], m[ONE], m[DDIM], m[ORACLE], m[TRAINED]
    if post is None or not post > 0:
        return {"label": "BLOCKED", "flags": [], "reason": "the POST reference detail ratio is not positive"}
    ceiling = rule["oversharp_factor"] * max(1.0, post)
    doubled = sum(per_case[c][DDIM]["detail"] >= rule["one_vs_ddim_factor"] * per_case[c][ONE]["detail"]
                  for c in complete)
    values = {"R_POST": post, "R_ONE": one, "R_DDIM": ddim, "R_ORACLE": oracle, "R_B_R1": trained,
              "R_ONE_T201": m[ONE_T201], "Z_POST": z["POST"], "Z_ONE": z[ONE], "Z_DDIM": z[DDIM],
              "R_DDIM_over_R_POST": _ratio(ddim, post), "R_ORACLE_over_R_POST": _ratio(oracle, post),
              "R_DDIM_over_R_ONE": _ratio(ddim, one), "cases_DDIM_at_least_factor_x_ONE": doubled,
              "oversharp_ceiling": ceiling}
    if (ddim >= rule["post_fraction_readout"] * post and ddim >= rule["one_vs_ddim_factor"] * one
            and doubled >= rule["cases_needed"] and ddim <= ceiling):
        label = "ONE_STEP_READOUT"
    elif ddim < rule["blur_fraction"] * post and oracle < rule["blur_fraction"] * post:
        label = "BACKBONE_BLUR"
    elif ddim < rule["blur_fraction"] * post and rule["oracle_fraction"] * post <= oracle <= ceiling:
        label = "INIT_GAP"
    else:
        label = "MIXED"
    flags = []
    if ddim > ceiling:
        flags.append("OVERSHARP_OR_NOISY")
    if z[DDIM] > rule["z_factor"] * max(1.0, z["POST"]):
        flags.append("Z_ROUGH")
    if trained < rule["training_blur_fraction"] * one:
        flags.append("TRAINING_BLUR")
    return {"label": label, "flags": flags, "values": values,
            "reading": "DRAFT engineering label on historical TRAIN cases (no CI); the researcher decides after "
                       "viewing the generated galleries"}


# ------------------------------------------------------------------------------------------------- state ----

def _require(state, phase):
    if state.unet is None or state.models is None:
        raise RuntimeError("Models are not loaded: run prepare_check(..., load_models=True) first")
    if state.blocked:
        raise RuntimeError(f"Run blocked: {state.blocked}")
    previous = REQUIRES.get(phase)
    if previous and state.status[previous].get("pass") is not True:
        raise RuntimeError(f"{previous} has not passed in this run: {phase} is blocked")


def _phase_done(state, phase, status):
    """Phase status file and completion line, both published (a resume fetches every listed file)."""
    path = PR._phase_done(state, phase, status)
    state.publish([path, state.output / "completed.jsonl"])
    return path


def run_phase(state, phase, function):
    """Notebook helper: run one phase unless the run is blocked; a failure is recorded and blocks the run."""
    if state.blocked:
        state.say(f"{phase}: not run — the run is blocked ({state.blocked})")
        return None
    try:
        return function(state)
    except Exception as error:  # noqa: BLE001 - recorded with traceback; the label becomes BLOCKED
        trace = L._failure(state, phase, error)
        state.blocked = f"{phase}_FAILED: {type(error).__name__}: {str(error)[:300]}"
        state.publish([trace])
        _phase_done(state, phase, {"status": "FAILED", "pass": False, "error": f"{type(error).__name__}: {error}"[:500],
                                   "traceback": L._rel(state, trace)})
        state.say(f"{phase}: FAILED ({type(error).__name__}: {str(error)[:200]}); traceback {L._rel(state, trace)}")
        return None


def bind_r1(r1, cfg, check):
    """r1's own records, read only.

    Checks that r1's config equals the EXP-2026-015 config at this commit and that its identity matches its own
    hash. Returns the completion index, the common-init and P1 locks, and the arm-B unit record of every
    (case, seed).
    """
    def read(relative):
        return json.loads(r1.fetch(relative).read_text(encoding="utf-8"))

    config, identity = read("config.json"), read("identity.json")
    if config != cfg:
        raise ValueError("r1's config.json differs from the EXP-2026-015 config at this commit")
    if (identity.get("run_tag") != check["parent"]["run_tag"] or identity.get("config") != cfg
            or identity.get("identity_sha256") != R._json_hash({k: v for k, v in identity.items()
                                                                 if k != "identity_sha256"})):
        raise ValueError("r1's identity.json is not the registered run or does not match its own hash")
    index = {}
    for line in r1.fetch("completed.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            index[(entry["kind"], entry["key"])] = entry  # the last line of a key wins, as in r1's own resume

    def completed(kind, key):
        entry = index.get((kind, key))
        if entry is None or entry["status"] not in ("LOCKED", "COMPLETE"):
            raise ValueError(f"r1 has no completed {kind} {key}")
        return read(entry["path"]), entry["path"]

    models, models_path = completed("lock", "common_init")
    p1, p1_path = completed("lock", "P1")
    arm, records = check["parent"]["latent_arm"], {}
    for case in check["cases"]:
        if case not in p1["cases"] or case not in p1["cache_files"]:
            raise ValueError(f"{case} is not in r1's P1 lock")
        for seed in check["seeds"]:
            record, path = completed("unit", f"{arm}|{case}|s{seed}")
            found = (record.get("arm"), record.get("case"), record.get("seed"), record.get("control"))
            if found != (arm, case, seed, None) or record.get("status") != "COMPLETE":
                raise ValueError(f"r1 record {path} is not the complete unit {arm}|{case}|s{seed}")
            records[f"{case}|s{seed}"] = dict(record, record_path=path)
    return {"run_tag": check["parent"]["run_tag"], "identity_sha256": identity["identity_sha256"],
            "config_sha256": R._json_hash(config), "git_sha": identity.get("git_sha"),
            "source_exports": identity["source_exports"], "models": models, "models_path": models_path,
            "p1": p1, "p1_path": p1_path, "records": records, "index_entries": len(index)}


def _identity(state, bundle_sha256):
    repo = state.repo
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    view = state.r1_view
    identity = {"version": VERSION, "check": state.check, "config": state.cfg, "run_tag": state.run_tag,
                "r1": {"run_tag": view["run_tag"], "identity_sha256": view["identity_sha256"],
                       "common_init_sha256": view["models"]["common_init_sha256"],
                       "p1_lock_sha256": R._json_hash(view["p1"])},
                "parent": {"run_tag": state.cfg["parent"]["run_tag"],
                           "identity_sha256": state.parent_identity["identity_sha256"],
                           "checkpoint_sha256": state.training["checkpoints"]["500"]["sha256"]},
                "k1": {"sha256": state.k1["sha256"], "lineage_sha256": state.k1["lineage_sha256"]},
                "bundle_sha256": bundle_sha256,
                "code_sha256": {"rhuh_synthesis/" + name: PR._sha(repo / "rhuh_synthesis" / name) for name in CODE
                                if (repo / "rhuh_synthesis" / name).is_file()},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "scope": "inference-only diagnostic on historical TRAIN cases; no training, not a validation"}
    identity["identity_sha256"] = R._json_hash(identity)
    return identity


def prepare_check(*, api, dataset_root, bundle_path, run_tag, repo_root=".", resume=False,
                  parent_local_root="/content/text3d_image_only",
                  r1_local_root="/content/prefill_translation_r1_read_only",
                  local_root="/content/prefill_inference_check", load_models=True, say=print):
    """P0: bind r1 (read only), the parent I12, the bundle, the TRAIN sources and K1; rebuild the common init.

    r1 and the parent are bound before any output exists, so a mismatch there writes nothing. The rebuilt
    common init must hash equal to r1's lock; if it does not, P0 is FAILED and the run is BLOCKED.
    """
    from .drive_api import DriveInventory, DriveRun
    from .text3d_gpu_data import load_bundle
    from .text3d_gpu_launch import check_k1, gpu_information, validate_run_tag
    from .text3d_image_only_tv_launch import _parent, _parent_file
    from .text3d_probe import load_config as probe_config
    from .text3d_probe import training_sources

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    began = time.perf_counter()
    repo, dataset = Path(repo_root).resolve(), Path(dataset_root).resolve()
    check, cfg = load_config(repo), D.load_config(repo)
    validate_run_tag(run_tag)
    output = Path(local_root).resolve() / run_tag
    parent_tag = cfg["parent"]["run_tag"]
    parent_local = Path(parent_local_root).resolve() / parent_tag
    k1_local = Path(parent_local_root).resolve() / "K1_read_only"
    r1_local = Path(r1_local_root).resolve() / check["parent"]["run_tag"]
    for other in (parent_local, k1_local, r1_local):
        if output == other or output.is_relative_to(other) or other.is_relative_to(output):
            raise ValueError("The check output must be separate from the parent, K1 and r1 folders")
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("RUN_TAG already has results; keep them, choose a new RUN_TAG or pass resume=True")
    hardware = gpu_information() if load_models else {"device": "NOT_REQUESTED_CPU_ONLY"}
    inventory = DriveInventory(api)
    drives = {}

    def get_parent():
        if "parent" not in drives:
            drives["parent"] = DriveRun.open(api, ("RHUH-GBM", "synthesis"), (*cfg["parent"]["drive_run"], parent_tag),
                                             parent_local, expect_in_base=("EXP-2026-001",), inventory=inventory)
        return drives["parent"]

    def get_k1():
        if "k1" not in drives:
            drives["k1"] = DriveRun.open(api, ("RHUH-GBM", "synthesis"),
                                         (*cfg["parent"]["k1_drive_run"], parent_cfg["model"]["k1_tag"]), k1_local,
                                         expect_in_base=("EXP-2026-001",), inventory=inventory)
        return drives["k1"]

    say(f"P0: r1 {check['parent']['run_tag']} read only (config, identity, locks, arm-B records)")
    r1 = DriveRun.open(api, ("RHUH-GBM", "synthesis"), (*check["parent"]["drive_run"], check["parent"]["run_tag"]),
                       r1_local, expect_in_base=("EXP-2026-001",), inventory=inventory)
    view = bind_r1(r1, cfg, check)
    say(f"P0: parent {parent_tag} (config, identity, 500-update record, step-500 checkpoint hash)")
    parent_cfg, parent_identity, training, weights = _parent(parent_local, get_parent, repo)
    D.check_parent_geometry(cfg, parent_cfg)
    bundle = load_bundle(bundle_path)
    if bundle.sha256 != cfg["parent"]["bundle_sha256"] or parent_identity["bundle_sha256"] != bundle.sha256:
        raise ValueError("Private bundle differs from the registered/parent bundle SHA256")
    sources = training_sources(dataset, probe_config(repo))
    if (set(sources) != set(bundle.metadata["source_exports"])
            or parent_identity["source_exports"] != bundle.metadata["source_exports"]
            or view["source_exports"] != parent_identity["source_exports"]):
        raise ValueError("Parent I12, r1, the private bundle and the frozen TRAIN roster differ")
    for alias in check["cases"]:
        path, expected = sources.get(alias), parent_identity["source_exports"][alias]["npz_sha256"]
        if path is None or not path.is_file() or PR._sha(path) != expected:
            raise ValueError(f"{alias}: TRAIN source differs from the parent I12 run")
    k1_record = check_k1(json.loads(_parent_file(k1_local, "record.json", get_k1).read_text(encoding="utf-8")),
                         parent_cfg, bundle.metadata, dataset_root=dataset, repo_root=repo)
    k1_path = _parent_file(k1_local, k1_record["weights"]["file"], get_k1)
    k1 = {"path": k1_path, "sha256": k1_record["weights"]["sha256"], "lineage_sha256": k1_record["lineage_sha256"]}
    if (k1["sha256"] != parent_identity["k1_sha256"] or k1["lineage_sha256"] != parent_identity["k1_lineage_sha256"]
            or PR._sha(k1_path) != k1["sha256"]):
        raise ValueError("K1 lineage differs from the parent I12 run")
    drive = DriveRun.open(api, ("RHUH-GBM", "synthesis"), (*check["output"]["drive_run"], run_tag), output,
                          expect_in_base=("EXP-2026-001",), create=not resume, inventory=inventory)
    output.mkdir(parents=True, exist_ok=True)
    state = PR.PrefillRun(cfg=cfg, check=check, parent_cfg=parent_cfg, run_tag=run_tag, output=output, drive=drive,
                          say=say, repo=repo, dataset=dataset, hardware=hardware, environment=L1._environment(),
                          training=training, weights=Path(weights), k1=k1, k1_record=k1_record, sources=sources,
                          source_exports=parent_identity["source_exports"], resumed=bool(resume),
                          parent_identity=parent_identity, r1=r1, r1_view=view, summary=None)
    state.locks["common_init"] = view["models"]  # load_models_prefill refuses a rebuilt init with another hash
    state.identity = _identity(state, bundle.sha256)
    if resume:
        PR._resume(state, state.identity)
        files = []
    else:
        bindings = {"r1": {key: value for key, value in view.items() if key not in ("p1", "models", "records")},
                    "r1_common_init_sha256": view["models"]["common_init_sha256"],
                    "r1_unit_records": {key: value["record_path"] for key, value in view["records"].items()},
                    "parent": {"identity_sha256": parent_identity["identity_sha256"],
                               "training_record_sha256": R._json_hash(training)},
                    "k1": {"sha256": k1["sha256"], "lineage_sha256": k1["lineage_sha256"]},
                    "bundle_sha256": bundle.sha256}
        files = [L1._json(output / "config.json", {"check": check, "EXP-2026-015": cfg}),
                 L1._json(output / "identity.json", state.identity), L1._json(output / "bindings.json", bindings)]
    files.append(L._session(state))
    state.publish(files)
    say(f"Session {state.session} of {run_tag}" + (" (resumed: completed records kept)" if resume else ""))
    state.timings["P0_cpu"] = time.perf_counter() - began
    if load_models:
        try:
            PR.load_models_prefill(state)
        except Exception as error:  # noqa: BLE001 - a parity failure or a load error blocks the run, on record
            trace = L._failure(state, "P0", error)
            state.blocked = f"P0_FAILED: {type(error).__name__}: {str(error)[:300]}"
            state.publish([trace])
            _phase_done(state, "P0", {"status": "FAILED", "pass": False,
                                      "error": f"{type(error).__name__}: {error}"[:500],
                                      "traceback": L._rel(state, trace)})
            say(f"P0: FAILED ({type(error).__name__}: {str(error)[:200]})")
            return state
        _phase_done(state, "P0", {"status": "COMPLETE", "pass": True, "device": hardware.get("device"),
                                  "common_init_sha256": state.common_sha, "r1_identity_sha256": view["identity_sha256"],
                                  "parity": "r1 config, identity and common init: equal",
                                  "model_record": state.model_record})
    return state


# ----------------------------------------------------------------------------------------------- inputs ----

def _cached_row(state, case):
    """r1's P1 tensors of one case (fetched read only), hash checked against r1's P1 lock."""
    view = state.r1_view
    row = PR._load_cache(state.r1.fetch(view["p1"]["cache_files"][case]))
    PR._check_locked(case, PR._row_hashes(row), view["p1"]["cases"][case])
    return row


def _check_geometry(state, case, inputs):
    """The PRE-only geometry rebuilt here must equal r1's lock (family, edit fraction, edit cells)."""
    locked = state.r1_view["p1"]["cases"][case]
    E, edit = D.edit_fields(inputs.family, state.cfg["geometry"]["cell"])
    rebuilt = {"family_sha256": inputs.family.sha256(), "edit_sha256": PR._tensor_sha(torch.as_tensor(edit)),
               "E_sha256": PR._tensor_sha(torch.as_tensor(E))}
    differ = sorted(key for key, value in rebuilt.items() if value != locked.get(key))
    if differ:
        raise ValueError(f"{case}: the rebuilt PRE-only geometry differs from r1's lock in {differ}")
    return rebuilt


def _noise(state, case, seed, shape):
    """r1's generation noise of (case, seed); its SHA256 must equal r1's arm-B unit record."""
    noise = M.generation_noise(state.cfg["generation"]["noise_stream"], case, seed, shape)
    found, expected = PR._tensor_sha(noise), state.r1_view["records"][f"{case}|s{seed}"]["noise_sha256"]
    if found != expected:
        raise ValueError(f"{case} s{seed}: the generation noise differs from r1's ({found[:12]} vs {expected[:12]})")
    return noise


def _r1_latents(state, case, seed):
    """r1's arm-B latents of (case, seed): file SHA256 and tensor SHA256 equal to r1's unit record."""
    record = state.r1_view["records"][f"{case}|s{seed}"]
    path = state.r1.fetch(record["files"]["latents"])
    if PR._sha(path) != record["sha256"]["latents"]:
        raise ValueError(f"{case} s{seed}: r1's latents file differs from its record")
    with np.load(path, allow_pickle=False) as archive:
        value = torch.from_numpy(archive["Y_hat"].astype(np.float32, copy=True))
    if PR._tensor_sha(value) != record["latent_sha256"]:
        raise ValueError(f"{case} s{seed}: r1's latent tensor differs from its record")
    return value, {"r1_record": record["record_path"], "r1_latents": record["files"]["latents"],
                   "r1_weights_sha256": record.get("weights_sha256")}


def translate_parity(state):
    """Once per run, before the first case: DDIM with one step equals r1's ``translate`` on the first unit."""
    locked = state.locks.get("translate_parity")
    if locked is not None:
        if not locked.get("pass"):
            raise ValueError(f"translate parity failed in an earlier session ({locked.get('max_abs')})")
        return locked
    check, cfg = state.check, state.cfg
    case, seed = check["cases"][0], check["seeds"][0]
    row = _cached_row(state, case)
    noise = _noise(state, case, seed, row["S"].shape)
    common = {"source": row["S"], "condition": row["P"], "labels": row["labels"],
              "edit": torch.as_tensor(row["edit"])[:, None].float(), "noise": noise, "embedding": state.embedding,
              "batch": cfg["generation"]["batch"]}
    via_translate = M.translate(state.unet, a=state.a, b=state.b, **common)
    via_ddim = ddim_readout(state.unet, alphas=state.alphas, start=M.TIMESTEP, steps=1, **common)
    difference = float((via_ddim - via_translate).abs().max())
    tolerance = float(check["tolerances"]["translate_parity_max_abs"])
    record = {"case": case, "seed": seed, "max_abs": difference, "tolerance": tolerance,
              "bitwise_equal": bool(torch.equal(via_ddim, via_translate)), "pass": difference <= tolerance}
    path = L._write_json(state, "p1/translate_parity.json", record)
    L._done(state, "lock", "translate_parity", path, "LOCKED" if record["pass"] else "FAILED")
    state.locks["translate_parity"] = record
    state.publish([path, state.output / "completed.jsonl"])
    if not record["pass"]:
        raise ValueError(f"DDIM with one step differs from translate by {difference:.3g} > {tolerance:g}")
    state.say(f"P1 parity: DDIM 1 step vs translate max |diff| {difference:.3g} (bitwise {record['bitwise_equal']})")
    return record


# ------------------------------------------------------------------------------------------------ cases ----

def _save_latents(state, readout, case, seed, value):
    path = L._unique(state, state.output / "units" / readout / case / f"s{seed}" / "latents.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, Y_hat=value.numpy().astype(np.float32))
    return path


def run_case(state, case):
    """One case: PRE-only readouts, then target, oracle, r1's latents, references, metrics and figures."""
    began = time.perf_counter()
    cfg, check = state.cfg, state.check
    batch, seeds, vae = cfg["generation"]["batch"], check["seeds"], state.models["vae"]
    min_voxels = check["metrics"]["min_voxels"]
    state.say(f"P1 {case}: r1 tensors (hash checked), PRE-only geometry, PRE-only readouts")
    row = _cached_row(state, case)
    inputs = PR._inputs_of(state, case)
    rebuilt = _check_geometry(state, case, inputs)
    family = inputs.family
    noise = {seed: _noise(state, case, seed, row["S"].shape) for seed in seeds}
    pre_only = {"condition": row["P"], "labels": row["labels"], "edit": torch.as_tensor(row["edit"])[:, None].float()}
    latents, records, files = {}, {}, []

    def produce(readout, seed, source):
        key = f"{readout}|{case}|s{seed}"
        spec = check["readouts"][readout]
        started = time.perf_counter()
        try:
            value = ddim_readout(state.unet, source=source, noise=noise[seed], alphas=state.alphas,
                                 start=spec["start"], steps=spec["steps"], embedding=state.embedding, batch=batch,
                                 **pre_only)
            path = _save_latents(state, readout, case, seed, value)
            files.append(path)
            latents[key] = value
            records[key] = {"latent_sha256": PR._tensor_sha(value), "files": {"latents": L._rel(state, path)},
                            "sha256": {"latents": PR._sha(path)}, "generation_seconds": time.perf_counter() - started,
                            "latent_range": {"min": float(value.min()), "max": float(value.max())}}
        except Exception as error:  # noqa: BLE001 - a failed unit stays in the denominator
            trace = L._failure(state, f"P1_{key.replace('|', '_')}", error)
            files.append(trace)
            records[key] = {"status": "FAILED", "error": f"{type(error).__name__}: {error}"[:500],
                            "traceback": L._rel(state, trace)}

    for readout in PRE_ONLY:
        for seed in seeds:
            produce(readout, seed, row["S"])
    state.say(f"P1 {case}: target read after the PRE-only readouts; oracle, r1 arm-B latents, references")
    bundle = D.load_target(state.sources[case], case, state.source_exports[case]["npz_sha256"], inputs)
    Y = row["Y"] if "Y" in row else M.encode_mean(vae, GPU.grid_of(bundle.post_image, family), batch)
    for seed in seeds:
        produce(ORACLE, seed, Y)
    for seed in seeds:
        value, provenance = _r1_latents(state, case, seed)
        key = f"{TRAINED}|{case}|s{seed}"
        latents[key] = value
        records[key] = {"latent_sha256": PR._tensor_sha(value), "files": {}, "sha256": {}, **provenance}
    regions, valid = case_regions(inputs, bundle.post_valid)
    zs, levels, geometry = family.zs, family.levels, REP2.geometry_of(inputs)
    frames, decodes = {}, {}
    for name, latent in (("FV0", row["S"]), ("V0", Y)):
        image, decodes[name] = M.decode_unclipped(vae, latent, batch)
        frames[name] = GPU.to_frame(image, family)
    refs = {name: frame[zs] for name, frame in frames.items()}
    references = {f"REF_{name}": slab_metrics(refs[name], refs, regions, valid, levels, min_voxels=min_voxels)
                  for name in ("FV0", "V0")}
    planes = {"PRE": REP2.planes_of(inputs.pre["pre_image"], geometry), "FV0": REP2.planes_of(frames["FV0"], geometry),
              "V0": REP2.planes_of(frames["V0"], geometry), "POST": REP2.planes_of(bundle.post_image, geometry)}
    flag, y_sha = int(bundle.flag), PR._tensor_sha(Y)
    del frames, bundle
    predicted = PR.frame_validity(family)
    for readout in READOUTS:
        spec = check["readouts"][readout]
        for seed in seeds:
            key = f"{readout}|{case}|s{seed}"
            record = {"key": key, "readout": readout, "case": case, "seed": seed, "weights": spec["weights"],
                      "source": spec["source"], "start": spec["start"], "steps": spec["steps"],
                      "timesteps": ddim_timesteps(spec["start"], spec["steps"]), "condition": check["condition"],
                      "noise_sha256": PR._tensor_sha(noise[seed]),
                      "tags": list(TAGS) + ([ORACLE_TAG] if readout == ORACLE else []),
                      "inputs": ("TRAIN_DIAGNOSTIC_ORACLE: registered POST latent Y at the start" if readout == ORACLE
                                 else "PRE_ONLY: P, S, PRE label fractions, edit-mask fraction, empty prompt, seed"),
                      "run_tag": state.run_tag, "identity_sha256": state.identity["identity_sha256"], **records[key]}
            if record.get("status") != "FAILED":
                try:
                    image, stats = M.decode_unclipped(vae, latents.pop(key), batch)
                    frame = GPU.to_frame(image, family)
                    del image
                    finite = bool(np.isfinite(frame[predicted]).all())
                    record.update(decode=stats, finite=finite, status="COMPLETE" if finite else "FAILED_NONFINITE",
                                  metrics=slab_metrics(frame[zs], refs, regions, valid, levels, min_voxels=min_voxels))
                    if seed == check["figures"]["seed"]:
                        planes[readout] = REP2.planes_of(frame, geometry)
                    del frame
                except Exception as error:  # noqa: BLE001 - a failed unit stays in the denominator
                    trace = L._failure(state, f"P1_{key.replace('|', '_')}_decode", error)
                    files.append(trace)
                    record.update(status="FAILED", error=f"{type(error).__name__}: {error}"[:500],
                                  traceback=L._rel(state, trace))
            path = L._write_json(state, f"units/records/{key.replace('|', '_')}.json", record)
            L._done(state, "unit", key, path, record["status"])
            state.units[key] = record
            files.append(path)
    figures = case_figures(state, case, planes, geometry)
    statuses = [state.units[f"{r}|{case}|s{s}"]["status"] for r in READOUTS for s in seeds]
    case_record = {"key": f"CASE|{case}", "case": case, "status": "COMPLETE", "references": references,
                   "decode": decodes, "rebuilt_geometry": rebuilt, "slab": [int(zs.start), int(family.slices)],
                   "region_voxels": {name: int(mask.sum()) for name, mask in regions.items()},
                   "valid_voxels": int(valid.sum()), "target_flag": flag, "Y_sha256": y_sha,
                   "Y_source": "r1 P1 cache (fit case, hash checked)" if "Y" in row else "encoded here (dev case)",
                   "units": {status: statuses.count(status) for status in sorted(set(statuses))},
                   "figures": [L._rel(state, figure["path"]) for figure in figures],
                   "seconds": time.perf_counter() - began}
    path = L._write_json(state, f"cases/{case}.json", case_record)
    L._done(state, "score", f"CASE|{case}", path, "COMPLETE")
    state.scores[f"CASE|{case}"] = case_record
    state.publish(files + [Path(figure["path"]) for figure in figures] + [path, state.output / "completed.jsonl"])
    state.say(f"P1 {case}: {case_record['units']} in {case_record['seconds']:.0f}s")
    return case_record


def run_cases(state):
    """P1: every case; a case completed in an earlier session of the same identity is kept, never recomputed."""
    _require(state, "P1")
    began = time.perf_counter()
    translate_parity(state)
    for case in state.check["cases"]:
        if f"CASE|{case}" in state.scores:
            state.say(f"P1 {case}: complete in an earlier session (kept)")
            continue
        run_case(state, case)
    units = planned_units(state.check)
    counts = {}
    for unit in units:
        status = state.units.get(unit["key"], {}).get("status", "NOT_RUN")
        counts[status] = counts.get(status, 0) + 1
    status = {"status": "COMPLETE", "pass": True, "planned": len(units), "counts": counts,
              "cases": sum(f"CASE|{c}" in state.scores for c in state.check["cases"]),
              "seconds": time.perf_counter() - began}
    _phase_done(state, "P1", status)
    state.say(f"P1: {counts} of {len(units)} planned units")
    return status


# ------------------------------------------------------------------------------------- figures, report ----

def case_figures(state, case, planes, geometry):
    """Two galleries per case: the generated readouts only (figure seed), and the references (real scans)."""
    heads, kinds = REP2._columns(geometry)
    window, seed = tuple(state.check["figures"]["window"]), state.check["figures"]["seed"]
    folder = state.output / "figures"
    columns = (f"Cột giống gallery r1: 3 mặt cắt qua tâm lõi PRE (ZYX {geometry['centres']}) + axial ở mức lõi PRE "
               f"z {geometry['levels_z']}.")
    note = (columns + f" Cửa sổ [{window[0]:g}, {window[1]:g}] chỉ để hiển thị; số đo không clamp. Init chung = I12 "
            "bước 500, cột kênh mặt nạ sửa = 0; mọi hàng dùng cùng nhiễu của r1. Hàng ORACLE dùng POST thật lúc "
            "sinh: đối chứng chẩn đoán TRAIN, không phải kết quả PRE-only.")
    rows = [REP2._row(f"{readout_text(name, state.check['readouts'][name])} · seed {seed}", planes.get(name),
                      reason="đơn vị lỗi, xem units/records") for name in READOUTS]
    generated = REP2.render_grid(L._unique(state, folder / f"{case}_generated_s{seed}.png"), rows, heads=heads,
                                 kinds=kinds, spacing=geometry["spacing"], window=window, note=note,
                                 title=f"{case} — chỉ ảnh sinh (không có hàng ảnh thật), seed {seed}")
    rows = [REP2._row("PRE thật (ca TRAIN)", planes["PRE"]),
            REP2._row("FV0 = decode(S): PRE-fill qua VAE", planes["FV0"]),
            REP2._row("V0 = decode(Y): POST thật đã đăng ký qua VAE", planes["V0"]),
            REP2._row("POST thật đã đăng ký (ca TRAIN)", planes["POST"])]
    references = REP2.render_grid(L._unique(state, folder / f"{case}_references.png"), rows, heads=heads, kinds=kinds,
                                  spacing=geometry["spacing"], window=window, note=columns,
                                  title=f"{case} — ảnh mốc: ảnh thật của bệnh nhân TRAIN và bản qua VAE")
    return [generated, references]


def detail_chart(path, summary, check):
    """Per-case dots (seed means) and the median of the TISSUE ratios to FV0, one panel per measure."""
    plt = REP2._pyplot()
    names = READOUTS + ("POST",)
    labels = {ONE: "một bước\nt=501", DDIM: f"DDIM {check['readouts'][DDIM]['steps']}\nt=501",
              ORACLE: f"ORACLE DDIM\n{check['readouts'][ORACLE]['steps']} từ POST", ONE_T201: "một bước\nt=201",
              TRAINED: "nhánh B r1\n(một bước)", "POST": "V0\nPOST thật"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), facecolor=REP2.SURFACE)
    try:
        for ax, measure, title in ((axes[0], "detail", "Chi tiết trong lát so với FV0 (detail_yx, vùng TISSUE)"),
                                   (axes[1], "z", "Độ nhám theo z so với FV0 (roughness_z, vùng TISSUE)")):
            REP2._style(ax)
            for x, name in enumerate(names):
                values = [summary["per_case"][case][name][measure] for case in summary["per_case"]
                          if name in summary["per_case"][case]]
                offsets = np.linspace(-0.14, 0.14, len(values)) if len(values) > 1 else np.zeros(len(values))
                ax.scatter(x + offsets, values, s=34, color=REP2.BLUE, edgecolor=REP2.SURFACE, linewidth=0.8,
                           zorder=3)
                median = _median(values)
                if median is not None:
                    ax.hlines(median, x - 0.3, x + 0.3, color=REP2.INK, linewidth=2.0, zorder=4)
                    ax.text(x + 0.33, median, f"{median:.2f}", va="center", fontsize=8, color=REP2.INK)
            ax.axhline(1.0, color=REP2.AXIS, linewidth=1.0, linestyle="--", zorder=1)
            ax.set_xticks(range(len(names)), [labels[name] for name in names], fontsize=8)
            ax.set_xlim(-0.6, len(names) - 0.2)
            ax.set_ylim(bottom=0)
            ax.set_title(title, fontsize=9, color=REP2.INK, loc="left")
        fig.suptitle("Phép kiểm 0 — độ chi tiết của năm cách đọc trên cùng trọng số, đầu vào và nhiễu của r1",
                     x=0.01, ha="left", fontsize=12, color=REP2.INK, weight="bold")
        fig.text(0.01, 0.01, "Mỗi chấm: một ca (trung bình qua seed). Vạch đen: trung vị các ca đủ dữ liệu. Đường "
                             "đứt: FV0 = 1 (PRE-fill qua VAE). Cột V0 là mốc của luật quyết định.",
                 ha="left", va="bottom", fontsize=8, color=REP2.INK2)
        fig.tight_layout(rect=(0, 0.06, 1, 0.93))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=REP2.CHART_DPI, facecolor=REP2.SURFACE)
    finally:
        plt.close(fig)
    return path


def _fmt(value, digits=3):
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _name_text(check, name):
    if name == "POST":
        return "V0 = POST thật qua VAE (mốc)"
    if name == "FV0":
        return "FV0 = PRE-fill qua VAE (không sửa)"
    return f"{name}: {readout_text(name, check['readouts'][name])}"


def write_report(state, summary, decision):
    """Markdown report: draft label, medians, per-case table, parity and denominators."""
    check = state.check
    m, z, per_case, complete = summary["medians"], summary["z_medians"], summary["per_case"], summary["complete"]
    lines = [f"# EXP-2026-015-INFERENCE-CHECK — {state.run_tag}", "",
             f"Nhãn nháp: **{decision['label']}** · cờ: {', '.join(decision.get('flags') or []) or 'không'}",
             "", decision.get("reason") or decision.get("reading", ""), "",
             "## Trung vị trên các ca đủ dữ liệu", "",
             ("| Cách đọc | Chi tiết / FV0 (TISSUE) | Nhám z / FV0 (TISSUE) | MAE so FV0 (TISSUE) "
              "| Chi tiết / V0 (CORE) | MAE so V0 (CORE) | SSIM so V0 (CORE) |"), "|---|---:|---:|---:|---:|---:|---:|"]
    for name in READOUTS + REFERENCES:
        columns = [_median([per_case[c][name].get(key) for c in complete if name in per_case[c]])
                   for key in ("tissue_mae_vs_FV0", "core_detail_vs_V0", "core_mae_vs_V0", "core_ssim_vs_V0")]
        lines.append(f"| {_name_text(check, name)} | {_fmt(m[name])} | {_fmt(z[name])} | "
                     + " | ".join(_fmt(v) for v in columns) + " |")
    lines += ["", "## Theo ca (chi tiết / FV0 trong TISSUE, trung bình qua seed)", "",
              "| Ca | V0 | " + " | ".join(READOUTS) + " |", "|---|" + "---:|" * (len(READOUTS) + 1)]
    for case in check["cases"]:
        values = per_case.get(case, {})
        lines.append(f"| {case} | {_fmt(values.get('POST', {}).get('detail'))} | "
                     + " | ".join(_fmt(values.get(name, {}).get("detail")) for name in READOUTS) + " |")
    parity = state.locks.get("translate_parity") or {}
    lines += ["", "## Kiểm khớp với r1", "",
              ("- config.json, identity.json, init chung, cache P1, hình học PRE-only, nhiễu và latent nhánh B: mọi "
               "kiểm tra chạy trước khi đo; sai một điều thì run dừng (BLOCKED)."),
              (f"- DDIM 1 bước so với translate: max |diff| {_fmt(parity.get('max_abs'), 6)}, "
               f"bằng từng bit: {parity.get('bitwise_equal')}."), "",
              "## Mẫu số", "", f"- {json.dumps(summary['denominators'], ensure_ascii=False)}",
              f"- Ca thiếu: {json.dumps(summary['missing'], ensure_ascii=False) if summary['missing'] else 'không'}",
              "", "## Giới hạn", "",
              "- Ca TRAIN mà K1/I12 đã học; không có khoảng tin cậy; ngưỡng là ngưỡng kỹ thuật khóa trước.",
              "- Thước đo chi tiết không phân biệt giải phẫu với nhiễu: phải xem gallery ảnh sinh.",
              "- ORACLE dùng POST thật lúc sinh: chỉ là đối chứng chẩn đoán, không triển khai được."]
    path = L._unique(state, state.output / "report.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(lines) + "\n")
    return path


def summarize(state):
    """P2: aggregate the unit and case records, draft the label, write tables, chart and report.

    Runs on a blocked run too, so that the label BLOCKED and its reason are on record.
    """
    began = time.perf_counter()
    cases = {key.split("|", 1)[1]: value for key, value in state.scores.items() if key.startswith("CASE|")}
    summary = aggregate(state.check, state.units, cases)
    parity = state.locks.get("translate_parity") or {}
    blocked = state.blocked or (None if parity.get("pass") else "translate parity missing or failed")
    decision = decide(summary, state.check["decision"], blocked=blocked)
    record = {"summary": summary, "decision": decision, "translate_parity": parity, "run_tag": state.run_tag,
              "identity_sha256": state.identity["identity_sha256"], "tags": list(TAGS)}
    files = [L._write_json(state, "summary.json", record)]
    rows = []
    for key, unit in sorted(state.units.items()):
        row = {k: unit.get(k) for k in ("key", "readout", "case", "seed", "status", "start", "steps", "weights",
                                         "source", "latent_sha256", "noise_sha256")}
        for name, values in (unit.get("metrics") or {}).items():
            row.update({f"{name}_{k}": values.get(k) for k in ("detail_yx_ratio", "roughness_z_ratio", "mae", "ssim")})
        rows.append(row)
    files.append(L._write_csv(state, "tables/units.csv", rows))
    case_rows = [{"case": case, "readout": name, **{k: v for k, v in values.items() if not k.endswith("_by_seed")}}
                 for case, by_name in summary["per_case"].items() for name, values in by_name.items()]
    files.append(L._write_csv(state, "tables/cases.csv", case_rows))
    files.append(detail_chart(L._unique(state, state.output / "figures" / "detail_ratios.png"), summary, state.check))
    files.append(write_report(state, summary, decision))
    state.publish(files)
    _phase_done(state, "P2", {"status": "COMPLETE", "pass": True, "label": decision["label"],
                              "flags": decision.get("flags", []), "complete_cases": len(summary["complete"]),
                              "seconds": time.perf_counter() - began})
    state.summary = record
    state.say(f"P2: draft label {decision['label']} {decision.get('flags') or ''}")
    return record


def publish_pending(state):
    """P3: SHA256 manifest of the local files, final sync and Drive MD5 confirmation; pending files listed."""
    hashes = {}
    for path in sorted(state.output.rglob("*")):
        if path.is_file() and not path.name.startswith("files_sha256"):
            hashes[path.relative_to(state.output).as_posix()] = PR._sha(path)
    manifest = L1._json(L._unique(state, state.output / "manifests" / "files_sha256.json"),
                        {"session": state.session, "scope": "files present on this VM", "sha256": hashes})
    status = state.publish()
    confirmed = state.drive.confirm() if state.drive is not None else False
    drive_path = "RHUH-GBM/synthesis/" + "/".join(state.check["output"]["drive_run"]) + "/" + state.run_tag
    _phase_done(state, "P3", {"status": "COMPLETE", "pass": True, "manifest": L._rel(state, manifest),
                              "drive_confirmed": bool(confirmed), "pending": sorted(status.get("failed", {}))})
    state.say(f"Drive: {drive_path} (confirmed by MD5: {confirmed}); local: {state.output}")
    return {"run_tag": state.run_tag, "drive_path": drive_path, "drive_confirmed": confirmed,
            "local_output": str(state.output), "files": len(hashes), "pending": sorted(status.get("failed", {})),
            "blocked": state.blocked}


def show(state):
    """Notebook view, display only: the draft label, the medians, the chart and the generated galleries.

    The reference galleries hold real patient scans; they are listed, not displayed.
    """
    from IPython.display import Image, Markdown, display

    record = state.summary
    if record is None:
        display(Markdown("P2 chưa chạy xong: chưa có bảng tổng hợp."))
        return None
    decision, summary = record["decision"], record["summary"]
    lines = ["| Cách đọc | Chi tiết / FV0 | Nhám z / FV0 |", "|---|---:|---:|"]
    lines += [f"| {_name_text(state.check, name)} | {_fmt(summary['medians'][name])} | "
              f"{_fmt(summary['z_medians'][name])} |" for name in READOUTS + REFERENCES]
    reason = decision.get("reason") or ""
    display(Markdown(f"Nhãn nháp: **{decision['label']}** · cờ: {', '.join(decision.get('flags') or []) or 'không'}"
                     f" · {len(summary['complete'])}/{len(state.check['cases'])} ca đủ dữ liệu. {reason}\n\n"
                     "Nhãn là bản nháp; researcher quyết sau khi xem ảnh.\n\n" + "\n".join(lines)))
    folder = state.output / "figures"
    shown = sorted(folder.glob("detail_ratios*.png")) + sorted(folder.glob("*_generated_s*.png"))
    for path in shown:
        display(Markdown(f"`{path.relative_to(state.output).as_posix()}`"))
        display(Image(filename=str(path)))
    listed = sorted(p.relative_to(state.output).as_posix() for p in folder.glob("*_references*.png"))
    display(Markdown("Ảnh mốc (ảnh thật, xem trên Drive, không hiện ở đây): " + ", ".join(f"`{p}`" for p in listed)))
    return {"shown": [p.relative_to(state.output).as_posix() for p in shown], "listed": listed,
            "label": decision["label"]}


def read_summary(root):
    """Phase statuses and the latest summary of a run folder copied from Drive (CLI ``--summarize``)."""
    from .prefill_translation_report import _write_order

    root = Path(root)
    manifest = root / "completed.jsonl"
    if not manifest.is_file():
        raise FileNotFoundError(f"{manifest} is missing: not an EXP-2026-015-INFERENCE-CHECK run folder")
    phases = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            if entry["kind"] == "phase":
                phases[entry["key"]] = json.loads((root / entry["path"]).read_text(encoding="utf-8"))["status"]
    out = {"run": root.name, "phases": {phase: {key: value.get(key) for key in
                                                ("status", "pass", "label", "flags", "counts", "error") if key in value}
                                        for phase, value in sorted(phases.items())}}
    summaries = sorted(root.glob("summary*.json"), key=_write_order)
    if summaries:
        record = json.loads(summaries[-1].read_text(encoding="utf-8"))
        out.update(summary_file=summaries[-1].name, label=record["decision"]["label"],
                   flags=record["decision"].get("flags"), reason=record["decision"].get("reason"),
                   values=record["decision"].get("values"), medians=record["summary"]["medians"],
                   z_medians=record["summary"]["z_medians"], denominators=record["summary"]["denominators"])
    return out
