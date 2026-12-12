"""EXP-2026-021 on Colab (card ``experiments/registry/EXP-2026-021.md``): package A, the five variants, with resume.

The notebook ``notebooks/RHUH_GBM_Colab_k1_021_r1.ipynb`` only calls ``prepare``, ``run_phase``, ``needs_models``,
``load_models``, ``summarize``, ``show`` and ``publish_pending``. The command line (``scripts/run_k1_021.py``) calls
``load_config``, ``plan``, ``preflight``, ``prepare_local`` with ``run_phase(state, "G")`` and ``rescore_folder``.

Reused from EXP-2026-020 (``k1_joint_refine_run``), unchanged: phase G (the pilot patches, K1's lineage and soft
cavity, the oracle scaffold, S, F, alpha, the guard regions, the reference components, the geometry lock), the K1 base
recipe and its per-unit pipeline when the bases must be regenerated, the zero-residual check, the base cavity check,
the case tensors and every 020 reading. What 021 adds:

- Phase G: the card's expected inputs (A0 table) and the selectors C_b and H (C21-05) are checked and the geometry is
  compared with 020's lock on Drive (read only); a difference is BLOCKED_INPUT_DRIFT before any GPU work. 020's
  identity, config and scores are verified and the scores are copied in (the drift control).
- Phase BASE: the 8 K1 bases and the 2 PRE round trips come from 020's run folder (read only) when every one of them
  verifies (identity, parents, geometry, seed, file SHA-256, schema); otherwise all 8 are regenerated once with 020's
  own function; never mixed. Then the compose check (r* = POST - B restores POST in the core within 1e-6), the
  zero-residual check and the base cavity status, all before training.
- Phase CAPACITY: R0, J0, R1, J1, J2 from the same start and draws (``k1_component_loss``) with 020's compute flags,
  each checkpoint reloaded exactly, 5 (noise, base) pairs per case and variant (the 30 primary ones traced at steps
  1/10/25/40/50), every output validated before its commit, then scoring from the saved files only and the card's
  decision (``k1_021_metrics``).

Unit states (handoff §4.4): STARTED; LOCAL_VERIFIED when the unit's files were written, read back and hashed here;
REMOTE_VERIFIED after the Drive server confirmed their MD5 (``publish_pending``); SYNC_PENDING while an upload waits;
FAILED before a commit; DISPLAY_ERROR for a print that failed after a commit. The declared local mode
(``prepare_local``: phase G on a machine holding the data, no Drive) reaches LOCAL_VERIFIED only. No run file is
overwritten; no patient ID is printed or written (P1 and N1 only; error texts are redacted).
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import k1_021_metrics as KM21
from . import k1_component_loss as CL
from . import k1_joint_refine_geometry as KG
from . import k1_joint_refine_metrics as KM
from . import k1_joint_refine_run as KR
from . import skeleton_test_run as R
from .manifest import file_sha256, write_once_json

CONFIG = "configs/experiments/EXP-2026-021.json"
VERSION = "k1-021-component-loss-v1"
PHASES = ("G", "BASE", "CAPACITY")
ALIASES = KR.ALIASES
VARIANTS = CL.VARIANTS
INDEX = R.INDEX
TAGS = (*KR.TAGS, "ORACLE_DECLARED", "FIVE_VARIANTS_SAME_START_AND_DRAWS")
CODE = (*KR.CODE, "k1_component_loss.py", "k1_021_metrics.py", "k1_021_run.py")
STATES = ("NOT_STARTED", "STARTED", "FAILED", "LOCAL_VERIFIED", "SYNC_PENDING", "REMOTE_VERIFIED")
StopRun, NotReady, redact = KR.StopRun, KR.NotReady, KR.redact
HEX40, HEX64 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")
BASE_NPZ_KEYS = {"frame", "image_latents", "mask_latents", "patch_start_zyx"}
OUTPUT_KEYS = {"residual", "mask_probs", "refiner_labels", "image", "labels", "affine", "alpha", "edit"}
TRACE_KEYS = {"trace_steps", "trace_timesteps", "trace_residual", "trace_mask_probs"}


@dataclass
class Run021(KR.RefineRun):
    """One run's state: 020's fields plus the read-only 020 run, the local-mode flag, the selectors and the files
    that wait for an upload."""

    exp020: object = None
    local: bool = False
    selectors: dict = field(default_factory=dict)
    sync_pending: set = field(default_factory=set)


class LocalStore:
    """The declared local mode (handoff §4.4): no Drive; the run folder stays on this machine (LOCAL_VERIFIED only)."""

    def __init__(self, local):
        self.local = Path(local)

    def sync(self, paths=None):
        return {"uploaded": 0, "kept": 0, "failed": {}}

    def fetch(self, relative):
        path = self.local / relative
        if not path.is_file():
            raise FileNotFoundError(f"{Path(relative).as_posix()} is not in the local run folder")
        return path

    def confirm(self, **_):
        return None

    def preflight(self):
        return {"account": "local", "free_gib": None}


class LocalFolder(LocalStore):
    """Read-only access to a local copy of another run folder (the local stand-in for 020's run)."""

    def sync(self, paths=None):
        raise PermissionError("a parent run folder is read only")


# ------------------------------------------------------------------------------------------------ config ----

def strict_json(text):
    """JSON that refuses duplicate keys and NaN/Infinity (the handoff's strict validator)."""
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError(f"duplicate key {key!r}")
            out[key] = value
        return out

    def constant(name):
        raise ValueError(f"{name} is not allowed in the config")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(float(value))


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _keys(problems, obj, expected, path):
    if not isinstance(obj, dict):
        problems.append(f"{path} must be an object")
        return False
    extra, missing = sorted(set(obj) - set(expected)), sorted(set(expected) - set(obj))
    if extra or missing:
        problems.append(f"{path}: extra keys {extra}, missing keys {missing}")
        return False
    return True


TOP = ("experiment", "version", "card", "card_revision", "approved", "scope", "oracle", "run_prefix", "run_tag",
       "inherit", "parent", "variants", "loss", "inputs_expected", "evaluation_021", "trace", "compute", "output",
       "estimates")
INHERITED = ("models", "frozen_configs", "soft_cavity", "base", "scaffold", "edit", "refiner", "training", "sampling",
             "evaluation", "batch")
EXPECTED_CASE = ("k_patch_voxels", "F_voxels", "alpha_core_voxels", "cavity_roi_voxels", "rim_voxels",
                 "id3_patch_voxels", "id3_in_alpha_core", "F_voxels_outside_U", "component_voxels",
                 "component_complete", "ce_pieces", "contrast_pieces", "contrast_shell_voxels_unordered",
                 "contrast_post")


def validate_raw(raw):
    """The 021 file itself: exact keys and types, the card's variants, coefficients, trace steps and gates. A change
    needs a new version and RUN_TAG."""
    p = []
    if not _keys(p, raw, TOP, "$"):
        raise ValueError(f"The EXP-2026-021 config is malformed: {p}")
    if raw["experiment"] != "EXP-2026-021" or raw["version"] != VERSION or raw["card"] != (
            "experiments/registry/EXP-2026-021.md"):
        p.append("experiment, version or card")
    if raw["run_prefix"] != "EXP-2026-021_" or not str(raw["run_tag"]).startswith(raw["run_prefix"]):
        p.append("run prefix or tag")
    for name in ("card_revision", "approved", "scope"):
        if not isinstance(raw[name], str) or not raw[name]:
            p.append(f"{name} must be a nonempty text")
    o = raw["oracle"]
    if _keys(p, o, ("declared", "role", "pre_only_path", "inputs_with_post_information", "note"), "$.oracle") and (
            o["declared"] is not True or o["pre_only_path"] is not False or o["role"] != "oracle_train_scaffold"):
        p.append("the oracle role must be declared (oracle_train_scaffold, no PRE-only path)")
    i = raw["inherit"]
    if _keys(p, i, ("from", "sha256_lf", "blocks", "parent_blocks", "rule"), "$.inherit"):
        if i["from"] != "configs/experiments/EXP-2026-020.json" or not HEX64.fullmatch(str(i["sha256_lf"])):
            p.append("inherit.from or inherit.sha256_lf")
        if tuple(i["blocks"]) != INHERITED or tuple(i["parent_blocks"]) != ("k1", "pilot", "dataset"):
            p.append("inherited blocks")
    if _keys(p, raw["parent"], ("exp020",), "$.parent"):
        e = raw["parent"]["exp020"]
        if _keys(p, e, ("backend_sha", "drive_run", "run_tag", "version", "scores_file", "scores_sha256", "device",
                        "base_units", "role"), "$.parent.exp020"):
            if not HEX40.fullmatch(str(e["backend_sha"])) or not HEX64.fullmatch(str(e["scores_sha256"])):
                p.append("parent.exp020 hashes")
            if e["drive_run"] != ["EXP-2026-020", e["run_tag"]] or e["version"] != KR.VERSION:
                p.append("parent.exp020 run")
            if not _is_int(e["base_units"]) or e["base_units"] != 8:
                p.append("parent.exp020.base_units must be the integer 8")
    v = raw["variants"]
    if _keys(p, v, ("order", "mode", "mask_loss", "image_loss", "candidates", "controls", "selection_order",
                    "comparators", "start"), "$.variants"):
        if tuple(v["order"]) != VARIANTS or v["mode"] != {k: CL._TABLE[k][0] for k in VARIANTS}:
            p.append("variants order or mode")
        if (tuple(v["candidates"]) != KM21.J_VARIANTS or tuple(v["controls"]) != KM21.R_VARIANTS
                or tuple(v["selection_order"]) != KM21.J_VARIANTS or v["comparators"] != KM21.R_OF):
            p.append("variant roles")
        if v["mask_loss"] != {"R0": "CE0", "J0": "CE0", "R1": "CEbal", "J1": "CEbal", "J2": "CEbal"}:
            p.append("variants mask_loss")
    loss = raw["loss"]
    if _keys(p, loss, ("piece_weight", "contrast_weight", "ce0", "cebal", "mse", "contrast", "ce_pieces",
                       "contrast_pieces", "both_off"), "$.loss") and (
            not (_is_number(loss["piece_weight"]) and _is_number(loss["contrast_weight"]))
            or (float(loss["piece_weight"]), float(loss["contrast_weight"])) != (0.05, 0.1)):
        p.append("the card's coefficients are w = 0.05 and lambda = 0.10 (fixed before the run, no grid)")
    x = raw["inputs_expected"]
    if _keys(p, x, ("P1", "N1", "contrast_post_tolerance", "source"), "$.inputs_expected"):
        if not _is_number(x["contrast_post_tolerance"]) or not 0 < x["contrast_post_tolerance"] < 1e-3:
            p.append("inputs_expected.contrast_post_tolerance")
        for alias in ALIASES:
            case = x[alias]
            if not _keys(p, case, EXPECTED_CASE, f"$.inputs_expected.{alias}"):
                continue
            for name in EXPECTED_CASE[:7]:
                if not _is_int(case[name]) or case[name] < 0:
                    p.append(f"inputs_expected.{alias}.{name} must be a nonnegative integer")
            if case["F_voxels_outside_U"] is not None and not _is_int(case["F_voxels_outside_U"]):
                p.append(f"inputs_expected.{alias}.F_voxels_outside_U")
            for name in ("component_voxels", "ce_pieces", "contrast_pieces", "contrast_shell_voxels_unordered"):
                if not isinstance(case[name], list) or not all(_is_int(n) for n in case[name]):
                    p.append(f"inputs_expected.{alias}.{name} must be a list of integers")
            if not isinstance(case["component_complete"], list) or not all(
                    isinstance(b, bool) for b in case["component_complete"]):
                p.append(f"inputs_expected.{alias}.component_complete must be booleans")
            if not isinstance(case["contrast_post"], list) or not all(_is_number(n) for n in case["contrast_post"]):
                p.append(f"inputs_expected.{alias}.contrast_post must be numbers")
            elif len(case["contrast_post"]) != len(case["contrast_pieces"]):
                p.append(f"inputs_expected.{alias}: one POST contrast per contrast piece")
        if x.get("P1", {}).get("contrast_pieces") is not None and len(x["P1"]["contrast_pieces"]) != 2:
            p.append("P1 must give two contrast pieces (card A1.1)")
    ev = raw["evaluation_021"]
    if _keys(p, ev, ("j0_mae_ratio_max", "absolute_cavity_max_L", "absolute_cavity_min_kappa", "drift_tolerance",
                     "rescore_tolerance", "compose_tolerance", "primary_per_variant", "rules"), "$.evaluation_021"):
        values = (ev["j0_mae_ratio_max"], ev["absolute_cavity_max_L"], ev["absolute_cavity_min_kappa"])
        if not all(_is_number(n) for n in values) or tuple(float(n) for n in values) != (1.05, 0.5, 0.3):
            p.append("the card's new gates are 1.05 x J0, L <= 0.5, kappa >= 0.30")
        if (ev["drift_tolerance"], ev["rescore_tolerance"], ev["compose_tolerance"]) != (1e-9, 1e-9, 1e-6):
            p.append("tolerances (handoff §4.8)")
        if not _is_int(ev["primary_per_variant"]) or ev["primary_per_variant"] != 6:
            p.append("primary_per_variant")
    t = raw["trace"]
    if _keys(p, t, ("steps", "outputs", "stored", "use"), "$.trace") and (
            t["steps"] != [1, 10, 25, 40, 50] or not all(_is_int(s) for s in t["steps"])):
        p.append("trace steps are 1, 10, 25, 40, 50 (card A1.1)")
    c = raw["compute"]
    flags = ("deterministic_algorithms", "deterministic_warn_only", "cudnn_benchmark")
    if _keys(p, c, (*flags, "cublas_workspace_config", "note"), "$.compute") and (
            tuple(c[k] for k in flags) != (True, True, False) or not all(isinstance(c[k], bool) for k in flags)
            or c["cublas_workspace_config"] != ":4096:8"):
        p.append("compute flags must be 020's (deterministic warn-only, no cuDNN benchmark)")
    out = raw["output"]
    if _keys(p, out, ("drive_base", "drive_run", "expect_in_base"), "$.output") and (
            out["drive_run"] != ["EXP-2026-021"] or out["drive_base"] != ["RHUH-GBM", "synthesis"]):
        p.append("output folders")
    if _keys(p, raw["estimates"], ("label", "basis", "minutes_with_cache", "minutes_if_bases_regenerated",
                                   "refiner_minutes_gpu", "outputs"), "$.estimates") and (
            not _is_number(raw["estimates"]["refiner_minutes_gpu"]) or raw["estimates"]["refiner_minutes_gpu"] <= 0):
        p.append("estimates.refiner_minutes_gpu (020's base projection reads it)")
    if p:
        raise ValueError(f"The EXP-2026-021 config differs from the card in: {p}")
    return raw


def effective_config(raw, cfg020):
    """The config the run uses: the 021 file with the inherited 020 blocks copied verbatim."""
    cfg = copy.deepcopy(raw)
    for block in raw["inherit"]["blocks"]:
        cfg[block] = copy.deepcopy(cfg020[block])
    cfg["parent"] = {**{k: copy.deepcopy(cfg020["parent"][k]) for k in raw["inherit"]["parent_blocks"]},
                     **copy.deepcopy(raw["parent"])}
    return cfg


def load_config(repo_root="."):
    """The effective 021 config: the strict 021 file, EXP-2026-020's config checked by its LF SHA-256 and its own
    validator, and the inherited blocks."""
    repo = Path(repo_root)
    raw = validate_raw(strict_json((repo / CONFIG).read_text(encoding="utf-8")))
    parent = repo / raw["inherit"]["from"]
    if KR.lf_sha256(parent) != raw["inherit"]["sha256_lf"]:
        raise ValueError("EXP-2026-020's config differs from the LF SHA-256 the 021 config pins")
    cfg020 = KR.validate_config(strict_json(parent.read_text(encoding="utf-8")))
    return effective_config(raw, cfg020)


def all_seeds(cfg):
    return KR.all_seeds(cfg)


def output_pairs(cfg):
    return KR.output_pairs(cfg)


def output_key(variant, alias, noise, base):
    return KR.output_key(variant, alias, noise, base)


def spec_of(cfg, variant):
    return CL.variant_spec(variant, piece_weight=cfg["loss"]["piece_weight"],
                           contrast_weight=cfg["loss"]["contrast_weight"])


def planned_keys(cfg):
    """Every unit of the run, in order (handoff §4.6: the locked key set)."""
    keys = [("lock", "geometry"), ("lock", "inputs021"), ("parent", "exp020_scores"), ("check", "base_source")]
    keys += [("reference", a) for a in ALIASES]
    keys += [("base", KR.base_key(a, s)) for a in ALIASES for s in all_seeds(cfg)]
    keys += [("check", "compose"), ("check", "zero_residual"), ("check", "base_cavity"), ("lock", "compute")]
    keys += [("train", v) for v in VARIANTS]
    keys += [("output", output_key(v, a, n, b)) for v in VARIANTS for a in ALIASES for n, b in output_pairs(cfg)]
    keys += [("decision", "capacity")]
    return keys


def plan(cfg, identity=None):
    """The plan: planned keys, counts, roles and the rules for branches that may not run."""
    keys = planned_keys(cfg)
    pairs = output_pairs(cfg)
    primary = [pair for pair in pairs if KR.is_primary(cfg, *pair)]
    return {"run_tag": cfg["run_tag"], "version": cfg["version"], "cases": list(ALIASES), "variants": list(VARIANTS),
            "planned": [f"{kind}|{key}" for kind, key in keys], "planned_units": len(keys),
            "base_units": len(ALIASES) * len(all_seeds(cfg)), "trained_variants": len(VARIANTS),
            "updates_per_variant": cfg["training"]["updates"],
            "output_pairs_noise_base": [list(pair) for pair in pairs],
            "outputs": len(VARIANTS) * len(ALIASES) * len(pairs),
            "primary_outputs": len(VARIANTS) * len(ALIASES) * len(primary), "traced_outputs":
                len(VARIANTS) * len(ALIASES) * len(primary), "trace_steps": cfg["trace"]["steps"],
            "rows_with_bases": len(VARIANTS) * len(ALIASES) * len(pairs) + len(ALIASES) * len(all_seeds(cfg)),
            "not_run_rules": [
                ("the 8 bases are copied from EXP-2026-020's run when all verify, else all 8 are regenerated once "
                 "(check|base_source names which); never mixed"),
                "a check or lock that fails stops the run before training (BLOCKED, reason recorded)",
                ("descriptive outputs (noise 44 on base 44, noise 11 on base 44) have their own status and never "
                 "decide")],
            "estimates": cfg["estimates"],
            "fingerprint": None if identity is None else identity["identity_sha256"]}


# ---------------------------------------------------------------------------------------------- identity ----

def build_identity(cfg, frozen, run_tag, repo, parents, *, local=False):
    """What every session of the run must share: config, frozen parents, code, commit, parent hashes and mode."""
    import subprocess

    repo = Path(repo)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=False)
    identity = {"experiment": cfg["experiment"], "version": VERSION, "run_tag": run_tag,
                "config_sha256": R._json_sha(cfg),
                "frozen_sha256": {name: R._json_sha(value) for name, value in sorted(frozen.items())},
                "code_sha256": {f"rhuh_synthesis/{name}": KR.lf_sha256(repo / "rhuh_synthesis" / name) for name in CODE
                                if (repo / "rhuh_synthesis" / name).is_file()},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "git_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
                "parents": dict(sorted(parents.items())), "scope": cfg["scope"], "oracle": cfg["oracle"],
                "tags": list(TAGS), "mode": "local" if local else "drive"}
    identity["identity_sha256"] = R._json_sha(identity)
    return identity


def parent_hashes(cfg):
    parent = cfg["parent"]
    return {"k1_record_sha256": parent["k1"]["record_sha256"], "k1_weights_sha256": parent["k1"]["weights_sha256"],
            "pilot_manifest_sha256": parent["pilot"]["manifest_sha256"],
            "split_sha256_lf": parent["dataset"]["split_sha256_lf"], "policy_sha256": parent["dataset"]["policy_sha256"],
            "exp020_config_sha256_lf": cfg["inherit"]["sha256_lf"], "exp020_run": parent["exp020"]["run_tag"],
            "exp020_backend_sha": parent["exp020"]["backend_sha"],
            "exp020_scores_sha256": parent["exp020"]["scores_sha256"]}


def read_index(path):
    """``completed.jsonl`` read strictly: every line a JSON object with text kind, key and status (a broken journal
    stops a resume instead of being skipped, handoff Q10)."""
    index = {}
    path = Path(path)
    if not path.exists():
        return index
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{INDEX} line {number} is not JSON ({error.msg}): the journal is broken") from None
        if not isinstance(entry, dict) or not all(isinstance(entry.get(k), str) for k in ("kind", "key", "status")):
            raise ValueError(f"{INDEX} line {number} is not a unit record")
        index[(entry["kind"], entry["key"])] = entry
    return index


def new_state(*, cfg, frozen, run_tag, output, drive, repo, data_root, k1_record, k1_drive, exp020, grid,
              resume=False, say=print, hardware=None, local=False):
    """The run state with its identity, plan, index and session file. A new run refuses an output with files; a
    resumed one fetches the identity and index and refuses another identity."""
    KR.validate_run_tag(cfg, run_tag)
    output = Path(output).resolve()
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("RUN_TAG already has local results: keep them, choose a new RUN_TAG or resume")
    output.mkdir(parents=True, exist_ok=True)
    identity = build_identity(cfg, frozen, run_tag, repo, parent_hashes(cfg), local=local)
    state = Run021(cfg=cfg, frozen=frozen, run_tag=run_tag, output=output, drive=drive, repo=Path(repo),
                   identity=identity, data_root=Path(data_root), k1_record=k1_record, k1_drive=k1_drive,
                   grid=dict(grid), say=say, resumed=bool(resume), hardware=dict(hardware or {}), exp020=exp020,
                   local=bool(local))
    files = []
    if resume:
        stored = json.loads(R._local(state, "identity.json").read_text(encoding="utf-8"))
        if stored != identity:
            differ = sorted(k for k in set(stored) | set(identity) if stored.get(k) != identity.get(k))
            raise ValueError(f"A resumed run must keep its identity; it differs in {differ}: use a new RUN_TAG")
        R._local(state, INDEX)
        state.completed = read_index(output / INDEX)
        state.session = 1 + sum(1 for kind, _ in state.completed if kind == "session")
    else:
        files.append(write_once_json(output / "config.json", {"EXP-2026-021": cfg, "frozen": frozen})[0])
        files.append(write_once_json(output / "identity.json", identity)[0])
        files.append(write_once_json(output / "plan.json", plan(cfg, identity))[0])
    session = {"session": state.session, "resumed": state.resumed, "hardware": state.hardware, "mode": identity["mode"],
               "environment": KR.environment(), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    relative = R._unique(state, f"sessions/session_{state.session}.json")
    files.append(R._write_json(state, relative, session))
    R._done(state, "session", state.session, relative, "COMPLETE")
    publish(state, files)
    say(f"Session {state.session} of {run_tag}" + (" (resumed: verified units are kept)" if resume else "")
        + (" — LOCAL mode, no Drive" if local else ""))
    if resume:
        say(resume_text(state))
    return state


UNIT_KINDS = ("lock", "parent", "check", "reference", "base", "train", "output", "decision")


def resume_text(state):
    """Handoff §4.5: the run, its units expected, verified, started, failed and missing, and the extra keys."""
    planned = planned_keys(state.cfg)
    counts = unit_states(planned, state.completed)
    wanted = {(kind, str(key)) for kind, key in planned}
    extra = sorted(f"{kind}|{key}" for kind, key in state.completed if kind in UNIT_KINDS
                   and (kind, key) not in wanted and not str(key).startswith("compute_session"))
    source = state.completed.get(("check", "base_source"), {}).get("source")
    return (f"{state.run_tag}: {counts['planned']} units planned, {counts['technical_complete']} verified, "
            f"{counts['in_progress']} started, {counts['failed']} failed, {counts['not_started']} not started; "
            f"extra keys {extra or 'none'}; base source {source or 'not decided'}")


def _k1_record(path, parent):
    if file_sha256(path) != parent["k1"]["record_sha256"]:
        raise ValueError("K1's record.json differs from the registered SHA-256")
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if record["weights"]["step"] != parent["k1"]["step"] or record["weights"]["sha256"] != parent["k1"]["weights_sha256"]:
        raise ValueError("K1's record names other weights than the registered step-1000 file")
    return record


def prepare(*, api, repo_root, run_tag, resume=False, drive_rhuh="/content/drive/MyDrive/RHUH-GBM",
            local_root="/content/k1_021", say=print):
    """Colab: K1's record and EXP-2026-020's run folder read only, then the new run folder (a real Drive write
    first), config, identity and plan. Nothing is loaded on the GPU here."""
    from .drive_api import DriveInventory, DriveRun

    repo = Path(repo_root).resolve()
    cfg = load_config(repo)
    frozen = R.load_frozen(repo, cfg)
    KR.validate_run_tag(cfg, run_tag)
    local_root = Path(local_root).resolve()
    inventory = DriveInventory(api)
    base, expect, parent = tuple(cfg["output"]["drive_base"]), tuple(cfg["output"]["expect_in_base"]), cfg["parent"]
    say("Parent (read only): K1's record")
    k1 = DriveRun.open(api, base, tuple(parent["k1"]["drive_run"]), local_root / "_k1_read_only",
                       expect_in_base=expect, inventory=inventory)
    k1_record = _k1_record(k1.fetch("record.json"), parent)
    say("Parent (read only): EXP-2026-020's run folder")
    exp020 = DriveRun.open(api, base, tuple(parent["exp020"]["drive_run"]), local_root / "_exp020_read_only",
                           expect_in_base=expect, inventory=inventory)
    data_root = Path(drive_rhuh) / "synthesis" / "EXP-2026-001"
    if not (data_root / "split" / "split.json").is_file():
        raise FileNotFoundError("The RHUH EXP-2026-001 folder is not reachable through the mount")
    drive = DriveRun.open(api, base, (*cfg["output"]["drive_run"], run_tag), local_root / run_tag,
                          expect_in_base=expect, create=not resume, inventory=inventory)
    drive.preflight()  # a real write, update, read and removal on Drive before any GPU time
    representation = frozen["EXP-2026-001"]["representation"]
    return new_state(cfg=cfg, frozen=frozen, run_tag=run_tag, output=local_root / run_tag, drive=drive, repo=repo,
                     data_root=data_root, k1_record=k1_record, k1_drive=k1, exp020=exp020,
                     grid={"crop_mm": representation["crop_mm"], "out_px": representation["out_px"]},
                     resume=resume, say=say, hardware=R.gpu_information())


def prepare_local(*, repo_root, run_tag, data_root, k1_record_path, output_root, resume=False, exp020_root=None,
                  say=print):
    """The declared local mode for phase G on a machine holding the data: no Drive, LOCAL_VERIFIED only. Without
    ``exp020_root`` (a local copy of 020's run folder with its lock) the comparison with 020's geometry lock is
    NOT_CHECKED_LOCAL; the Colab run always makes it."""
    repo = Path(repo_root).resolve()
    cfg = load_config(repo)
    frozen = R.load_frozen(repo, cfg)
    KR.validate_run_tag(cfg, run_tag)
    k1_record = _k1_record(k1_record_path, cfg["parent"])
    data_root = Path(data_root)
    if not (data_root / "split" / "split.json").is_file():
        raise FileNotFoundError("data_root must be the RHUH EXP-2026-001 folder (split/split.json)")
    output = Path(output_root).resolve() / run_tag
    representation = frozen["EXP-2026-001"]["representation"]
    return new_state(cfg=cfg, frozen=frozen, run_tag=run_tag, output=output, drive=LocalStore(output), repo=repo,
                     data_root=data_root, k1_record=k1_record, k1_drive=None,
                     exp020=None if exp020_root is None else LocalFolder(exp020_root),
                     grid={"crop_mm": representation["crop_mm"], "out_px": representation["out_px"]},
                     resume=resume, say=say, hardware={"device": "cpu", "total_gib": None}, local=True)


def publish(state, paths):
    """Send files and the index (never raises); the files still waiting are SYNC_PENDING."""
    report = R._publish(state, paths)
    state.sync_pending = {Path(name).as_posix() for name in report.get("failed", {})}
    return report


def confirm_sync(state):
    """Handoff §4.2: after the first real unit and before the long loop, every run file confirmed by the Drive server
    (MD5). True, False (files still waiting; nothing is lost locally) or None in the local mode."""
    confirmed = state.drive.confirm()
    if confirmed:
        state.sync_pending = set()
    return confirmed


def _say_after_commit(state, kind, key, text):
    """Print a line about a committed unit; a failing print is DISPLAY_ERROR, never a failure of the unit."""
    try:
        state.say(text() if callable(text) else text)
    except Exception as error:  # noqa: BLE001 - the unit is already verified; only the display failed
        R._done(state, "display", f"{kind}|{key}", None, "DISPLAY_ERROR",
                error=redact(f"{type(error).__name__}: {error}")[:200])


def _mark_failed(state, kind, key, relative, error):
    """FAILED for a unit that is not committed; a verified unit is never overwritten with FAILED."""
    if R._complete(state, kind, key):
        raise RuntimeError(f"{kind}|{key} is verified: FAILED is never written over it")
    return R._done(state, kind, key, relative, "FAILED", error=error)


# ------------------------------------------------------------------------------------------------ phases ----

def run_phase(state, phase, **options):
    """Notebook and CLI helper: run one phase unless the run is blocked or stopped; a failure is recorded with its
    (redacted) traceback and blocks the run (a resumed session retries it)."""
    functions = {"G": phase_g, "BASE": phase_base, "CAPACITY": phase_capacity}
    if phase not in functions:
        raise ValueError(f"Unknown phase {phase!r}")
    if state.blocked:
        state.say(f"{phase}: not run, the run is BLOCKED ({state.blocked})")
        return None
    if state.stopped and phase != "G":
        state.say(f"{phase}: not run, INCONCLUSIVE inputs ({state.stopped})")
        return None
    began = time.perf_counter()
    try:
        result = functions[phase](state, **options)
    except NotReady as error:
        state.say(f"{phase}: not run yet: {redact(error)}")
        return None
    except Exception as error:  # noqa: BLE001 - recorded with its traceback; the readings become BLOCKED
        trace = R._failure(state, phase, error)
        trace.write_text(redact(trace.read_text(encoding="utf-8")), encoding="utf-8")
        message = redact(f"{type(error).__name__}: {error}")
        state.blocked = state.blocked or f"{phase} failed: {message[:300]}"
        status = {"phase": phase, "status": "FAILED", "error": message[:600], "traceback": R._rel(state, trace),
                  "seconds": time.perf_counter() - began, "options": options}
        relative = R._unique(state, f"phases/{phase}_session{state.session}.json")
        path = R._write_json(state, relative, status)
        R._done(state, "phase", phase, relative, "FAILED", error=message[:300])
        publish(state, [trace, path])
        state.say(f"{phase}: FAILED ({message[:200]}); traceback {R._rel(state, trace)}")
        return None
    status_name = (result or {}).get("status", "COMPLETE")
    status = {"phase": phase, "status": status_name, "seconds": time.perf_counter() - began, "options": options}
    relative = R._unique(state, f"phases/{phase}_session{state.session}.json")
    path = R._write_json(state, relative, status)
    R._done(state, "phase", phase, relative, status_name)
    publish(state, [path])
    state.timings.setdefault("phases", {}).setdefault(phase, []).append(status["seconds"])
    state.say(f"{phase}: {status_name.lower()} in {status['seconds']:.0f} s")
    return result


def _entry_json(state, kind, key):
    return json.loads(R._local(state, state.completed[(kind, str(key))]["path"]).read_text(encoding="utf-8"))


def _plain(value):
    """``value`` as it reads back from a run's JSON file (tuples become lists, keys become text)."""
    return json.loads(json.dumps(value, allow_nan=False))


def _parent_json(folder, relative):
    return json.loads(Path(folder.fetch(relative)).read_text(encoding="utf-8"))


def check_expected(records, expected, tolerance):
    """Problems of phase G's records against the card's expected inputs (A0 table)."""
    problems = []
    for alias in ALIASES:
        e, record = expected[alias], records[alias]
        regions = record["regions"]
        for name in ("k_patch_voxels", "F_voxels", "alpha_core_voxels", "cavity_roi_voxels", "rim_voxels",
                     "id3_patch_voxels", "id3_in_alpha_core"):
            if regions[name] != e[name]:
                problems.append(f"{alias} {name} {regions[name]} (card {e[name]})")
        if e["F_voxels_outside_U"] is not None and regions["F_voxels_outside_U"] != e["F_voxels_outside_U"]:
            problems.append(f"{alias} F_voxels_outside_U {regions['F_voxels_outside_U']} (card {e['F_voxels_outside_U']})")
        rows = record["components"]
        if [row["voxels"] for row in rows] != e["component_voxels"]:
            problems.append(f"{alias} component sizes {[row['voxels'] for row in rows]} (card {e['component_voxels']})")
        if [bool(row["complete"]) for row in rows] != e["component_complete"]:
            problems.append(f"{alias} complete components differ from the card")
        contrast = {row["component"]: row["post_contrast"] for row in rows}
        for component, value in zip(e["contrast_pieces"], e["contrast_post"]):
            found = contrast.get(component)
            if found is None or abs(float(found) - float(value)) > float(tolerance):
                problems.append(f"{alias} component {component} POST contrast {found} (card {value})")
    return problems


def check_selectors(selector_records, expected):
    """Problems of the selectors C_b and H against the card (P1: two CE pieces and two contrast pieces whose shells
    lie in the valid core, C21-05; N1: none)."""
    problems = []
    for alias in ALIASES:
        e, record = expected[alias], selector_records[alias]
        if record["ce_pieces"] != e["ce_pieces"]:
            problems.append(f"{alias} CE pieces {record['ce_pieces']} (card {e['ce_pieces']})")
        if record["contrast_pieces"] != e["contrast_pieces"]:
            problems.append(f"{alias} contrast pieces {record['contrast_pieces']} (card {e['contrast_pieces']})")
        if sorted(record["contrast_shell_voxels"]) != sorted(e["contrast_shell_voxels_unordered"]):
            problems.append(f"{alias} contrast shells {record['contrast_shell_voxels']} voxels "
                            f"(card {e['contrast_shell_voxels_unordered']}, unordered)")
        if record["h_excluded"]:
            problems.append(f"{alias}: BLOCKED_INPUT (C21-05) eligible pieces whose shell leaves the valid core "
                            f"{record['h_excluded']}")
    return problems


def compare_with_exp020(state, records):
    """020's identity, config, geometry lock and scores (read only), compared before any GPU work. Returns
    ``{"status", "problems", ...}``; NOT_CHECKED_LOCAL only in the declared local mode without a 020 folder."""
    if state.exp020 is None:
        if not state.local:
            return {"status": "MISSING", "problems": ["EXP-2026-020's run folder is not bound"]}
        return {"status": "NOT_CHECKED_LOCAL", "problems": []}
    problems = []
    parent = state.cfg["parent"]["exp020"]
    try:
        identity = _parent_json(state.exp020, "identity.json")
        expected = {"k1_record_sha256": state.cfg["parent"]["k1"]["record_sha256"],
                    "k1_weights_sha256": state.cfg["parent"]["k1"]["weights_sha256"],
                    "pilot_manifest_sha256": state.cfg["parent"]["pilot"]["manifest_sha256"],
                    "split_sha256_lf": state.cfg["parent"]["dataset"]["split_sha256_lf"],
                    "policy_sha256": state.cfg["parent"]["dataset"]["policy_sha256"]}
        if (identity.get("experiment"), identity.get("version"), identity.get("run_tag")) != (
                "EXP-2026-020", parent["version"], parent["run_tag"]):
            problems.append("020 identity: experiment, version or run tag")
        if identity.get("git_sha") != parent["backend_sha"]:
            problems.append("020 identity: another backend commit")
        if identity.get("parents") != expected:
            problems.append("020 identity: other parents")
        stored = _parent_json(state.exp020, "config.json")
        cfg020 = KR.load_config(state.repo)
        if stored.get("EXP-2026-020") != cfg020:
            problems.append("020 run's config differs from the repository's EXP-2026-020 config")
        if stored.get("frozen") != state.frozen:
            problems.append("020 run's frozen parent configs differ from 021's")
        index = read_index(state.exp020.fetch(INDEX))
        entry = index.get(("lock", "geometry"))
        if entry is None or entry["status"] != "LOCKED":
            problems.append("020 has no geometry lock")
        else:
            lock = _parent_json(state.exp020, entry["path"])
            if lock["inputs"]["status"] != "READY":
                problems.append("020's inputs were not READY")
            for alias in ALIASES:
                if lock["cases"][alias]["arrays_sha256"] != records[alias]["arrays_sha256"]:
                    problems.append(f"{alias}: the rebuilt geometry differs from 020's lock")
                record020 = _parent_json(state.exp020, lock["cases"][alias]["record"])
                for name in ("patch_start_zyx", "patch_shape_zyx", "regions", "components", "level", "eligibility",
                             "case_status"):
                    if record020.get(name) != _plain(records[alias].get(name)):
                        problems.append(f"{alias}: {name} differs from 020's record")
        scores = state.exp020.fetch(parent["scores_file"])
        if file_sha256(scores) != parent["scores_sha256"]:
            problems.append("020's scores differ from the SHA-256 the 021 config pins")
        decision = index.get(("decision", "capacity"))
        if decision is None or decision.get("scores") != parent["scores_file"]:
            problems.append("020's index does not name the pinned scores file as its decision's scores")
    except Exception as error:  # noqa: BLE001 - a missing or unreadable parent file blocks with its reason
        problems.append(redact(f"020 parent check failed: {type(error).__name__}: {error}")[:300])
        scores = None
    return {"status": "CHECKED" if not problems else "DIFFERS", "problems": problems, "scores": scores}


def phase_g(state):
    """020's phase G (rebuild, checks, geometry lock), then the 021 input checks, the selectors and the comparison
    with 020; all before any GPU work."""
    result = KR.phase_g(state)
    if state.stopped:
        return result
    records = result["records"]
    cfg = state.cfg
    expected = cfg["inputs_expected"]
    problems = check_expected(records, expected, expected["contrast_post_tolerance"])
    arrays, selector_records = {}, {}
    for alias in ALIASES:
        case = state.cases[alias]
        arrays[alias], selector_records[alias] = CL.case_selectors(case["components"], case["component_masks"],
                                                                   case["shells"], case["alpha"], case["valid"])
        selector_records[alias]["selectors_sha256"] = CL.selectors_sha256(arrays[alias])
    problems += check_selectors(selector_records, expected)
    comparison = compare_with_exp020(state, records)
    problems += comparison["problems"]
    status = "READY" if not problems else "BLOCKED_INPUT_DRIFT"
    record = {"status": status, "problems": problems, "selectors": selector_records,
              "exp020_comparison": {k: v for k, v in comparison.items() if k != "scores"},
              "expected": expected, "geometry_arrays_sha256": {a: records[a]["arrays_sha256"] for a in ALIASES},
              "note": "checked before any GPU work; a difference is BLOCKED_INPUT_DRIFT (card A0.3)"}
    files = []
    if R._complete(state, "lock", "inputs021"):
        lock = _entry_json(state, "lock", "inputs021")
        if (lock["status"], lock["selectors"], lock["geometry_arrays_sha256"]) != (
                status, json.loads(json.dumps(selector_records)), record["geometry_arrays_sha256"]):
            state.cases.clear()
            raise StopRun("G: the 021 inputs rebuilt in this session differ from the lock (BLOCKED_INPUT_DRIFT)")
    else:
        relative = R._unique(state, "checks/inputs021.json")
        files.append(R._write_json(state, relative, record))
        R._done(state, "lock", "inputs021", relative, "LOCKED", inputs_status=status)
        if comparison["status"] == "CHECKED" and not R._complete(state, "parent", "exp020_scores"):
            target = R._unique(state, "parents/exp020_scores_session1.json")
            (state.output / target).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(comparison["scores"], state.output / target)
            digest = file_sha256(state.output / target)
            if digest != cfg["parent"]["exp020"]["scores_sha256"]:
                raise StopRun("the copied 020 scores differ from the pinned SHA-256")
            files.append(state.output / target)
            R._done(state, "parent", "exp020_scores", target, "COMPLETE", sha256=digest)
        publish(state, files)
    if problems:
        state.cases.clear()
        raise StopRun("BLOCKED_INPUT_DRIFT: " + "; ".join(problems))
    state.selectors = arrays
    for alias in ALIASES:
        rec = selector_records[alias]
        state.say(f"G {alias}: CE pieces {rec['ce_pieces']} ({rec['ce_piece_voxels']} voxels), contrast pieces "
                  f"{rec['contrast_pieces']} (shells {rec['contrast_shell_voxels']} voxels, all in the valid core)")
    state.say(f"G: the card's inputs match; 020 comparison {comparison['status']}")
    return {"status": "COMPLETE", "inputs": result["inputs"], "records": records, "selectors": selector_records,
            "exp020": comparison["status"]}


def _require_inputs(state):
    KR._require_geometry(state)
    if not R._complete(state, "lock", "inputs021") or set(state.selectors) != set(ALIASES):
        raise NotReady("the 021 input checks of phase G have not run in this session: run phase G first")


def needs_models(state):
    """True when the bases must be regenerated (020's cache did not verify) and K1 is not loaded yet."""
    entry = state.completed.get(("check", "base_source"))
    pending = not all(R._complete(state, "base", KR.base_key(a, s)) for a in ALIASES for s in all_seeds(state.cfg))
    return bool(entry and entry.get("source") == "REGENERATE" and pending and state.models is None)


def load_models(state):
    """K1 and its parts (020's ``load_models``); only needed when the bases are regenerated."""
    return KR.load_models(state)


def verify_base_cache(state):
    """Card A0.4: verify every one of 020's 8 bases and 2 PRE round trips (parents and identity in phase G; here the
    unit records, seeds, geometry, file SHA-256 and the npz schema). Returns ``(units, references, reasons)``."""
    units, references, reasons = {}, {}, []
    if state.exp020 is None:
        return units, references, ["no EXP-2026-020 run folder is bound"]
    inputs = _entry_json(state, "lock", "inputs021")
    if inputs["exp020_comparison"]["status"] != "CHECKED":
        return units, references, ["020's identity, config or lock did not verify in phase G"]
    try:
        index = read_index(state.exp020.fetch(INDEX))
        geometry = inputs["geometry_arrays_sha256"]
        for alias in ALIASES:
            case = state.cases[alias]
            for seed in all_seeds(state.cfg):
                key = KR.base_key(alias, seed)
                entry = index.get(("base", key))
                if entry is None or entry["status"] != "COMPLETE":
                    reasons.append(f"020 base {key} is not COMPLETE")
                    continue
                unit = _parent_json(state.exp020, entry["path"])
                if (unit.get("key"), unit.get("alias"), unit.get("seed"), unit.get("arm"), unit.get("status")) != (
                        key, alias, int(seed), state.cfg["base"]["arm"], "COMPLETE"):
                    reasons.append(f"020 base {key}: the unit record differs")
                    continue
                if unit.get("geometry_arrays_sha256") != geometry[alias]:
                    reasons.append(f"020 base {key}: another geometry")
                    continue
                path = state.exp020.fetch(unit["file"])
                if file_sha256(path) != unit["file_sha256"]:
                    reasons.append(f"020 base {key}: the file SHA-256 differs from its record")
                    continue
                with np.load(path) as data:
                    if set(data.files) != BASE_NPZ_KEYS:
                        reasons.append(f"020 base {key}: npz keys {sorted(data.files)}")
                        continue
                    frame = data["frame"]
                    start = data["patch_start_zyx"].tolist()
                if frame.dtype != np.float32 or frame.ndim != 3 or start != list(case["start"]):
                    reasons.append(f"020 base {key}: frame dtype, shape or patch start")
                    continue
                patch = KR.patch_of_frame(frame, case["start"], case["shape"])
                if not np.isfinite(patch).all() or KG.array_sha256(patch) != unit["base_patch_sha256"]:
                    reasons.append(f"020 base {key}: the patch differs from its record or is not finite")
                    continue
                units[key] = {"unit": entry["path"], "file": unit["file"], "file_sha256": unit["file_sha256"],
                              "base_patch_sha256": unit["base_patch_sha256"], "seed": int(seed), "alias": alias,
                              "noise_sha256": unit.get("noise_sha256"), "batch": unit.get("batch"),
                              "seconds_in_020": unit.get("seconds")}
            entry = index.get(("reference", alias))
            if entry is None or entry["status"] != "COMPLETE" or not entry.get("sha256"):
                reasons.append(f"020 reference {alias} is missing")
                continue
            path = state.exp020.fetch(entry["path"])
            if file_sha256(path) != entry["sha256"]:
                reasons.append(f"020 reference {alias}: the file SHA-256 differs from 020's index")
                continue
            with np.load(path) as data:
                if set(data.files) != {"frame"}:
                    reasons.append(f"020 reference {alias}: npz keys {sorted(data.files)}")
                    continue
            references[alias] = {"file": entry["path"], "sha256": entry["sha256"]}
    except Exception as error:  # noqa: BLE001 - an unreadable parent file means regenerating, with its reason
        reasons.append(redact(f"{type(error).__name__}: {error}")[:300])
    if len(units) != len(ALIASES) * len(all_seeds(state.cfg)) or len(references) != len(ALIASES):
        reasons = reasons or ["not every 020 base or reference verified"]
    return units, references, reasons


def decide_base_source(state):
    """All 8 bases from 020's cache, or all 8 regenerated: decided once, recorded, never mixed."""
    units, references, reasons = verify_base_cache(state)
    source = "EXP020_CACHE" if not reasons else "REGENERATE"
    record = {"source": source, "reasons": reasons, "units": units if source == "EXP020_CACHE" else {},
              "references": references if source == "EXP020_CACHE" else {},
              "rule": "card A0.4: every base and round trip verifies (parents, identity, geometry, seed, SHA-256, "
                      "schema) or all 8 are regenerated once in this run; never a mix"}
    relative = R._unique(state, "checks/base_source.json")
    path = R._write_json(state, relative, record)
    R._done(state, "check", "base_source", relative, "COMPLETE", source=source)
    publish(state, [path])
    state.say(f"BASE: source {source}" + ("" if not reasons else f" ({'; '.join(reasons)[:300]})"))
    return record


def copy_cached_bases(state, units=None):
    """Copy 020's verified bases one unit at a time (the first one alone when ``units`` = 1), each read back and
    checked, with its NIfTI pair, cavity reading and provenance; then the two round trips."""
    from .joint_pixel_run import _save_nifti

    source = _entry_json(state, "check", "base_source")
    cfg, ran = state.cfg, 0
    for alias in ALIASES:
        case = state.cases[alias]
        affine = np.asarray(case["patch"]["patch_affine"], np.float64)
        for seed in all_seeds(cfg):
            key = KR.base_key(alias, seed)
            if R._complete(state, "base", key):
                continue
            if units is not None and ran >= units:
                return ran
            src = source["units"][key]
            R._done(state, "base", key, None, "STARTED", source="EXP020_CACHE")
            original = state.exp020.fetch(src["file"])
            if file_sha256(original) != src["file_sha256"]:
                raise StopRun(f"020 base {key} changed after its verification")
            stack = R._unique(state, f"base/{alias}_s{int(seed)}_from020.npz")
            stem = stack[: -len(".npz")]
            (state.output / stack).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, state.output / stack)
            digest = file_sha256(state.output / stack)
            with np.load(state.output / stack) as data:  # read back: everything after uses the saved copy
                base = KR.patch_of_frame(data["frame"].astype(np.float32), case["start"], case["shape"])
            if digest != src["file_sha256"] or KG.array_sha256(base) != src["base_patch_sha256"]:
                raise StopRun(f"base {key}: the copy differs from 020's file")
            _save_nifti(state.output / f"{stem}_image.nii.gz", base, affine)
            _save_nifti(state.output / f"{stem}_labels.nii.gz", case["scaffold"], affine, labels=True)
            reading = KM.cavity_reading(base, case["cavity"], case["rim"], case["level"])
            status = KM.cavity_status(reading, cfg["evaluation"], case_status=case["case_status"])
            unit = {"key": key, "alias": alias, "seed": int(seed), "descriptive": seed == cfg["base"]["descriptive_seed"],
                    "status": "COMPLETE", "arm": cfg["base"]["arm"], "file": stack, "file_sha256": digest,
                    "nifti": [f"{stem}_image.nii.gz", f"{stem}_labels.nii.gz"], "base_patch_sha256": src["base_patch_sha256"],
                    "geometry_arrays_sha256": _entry_json(state, "lock", "inputs021")["geometry_arrays_sha256"][alias],
                    "source": {"run": cfg["parent"]["exp020"]["run_tag"], "unit": src["unit"], "file": src["file"],
                               "file_sha256": src["file_sha256"], "noise_sha256": src["noise_sha256"],
                               "verified": "020 identity, parents, config and geometry lock (phase G); the unit record, "
                                           "seed, geometry, file SHA-256, npz schema and patch hash (base_source)"},
                    "cavity": reading, "cavity_status": status, "case_status": case["case_status"],
                    "verification": "LOCAL_VERIFIED", "label_provenance": "the scaffold mask (a condition, not a label)",
                    "session": state.session}
            path = R._write_json(state, f"{stem}.json", unit)
            R._done(state, "base", key, f"{stem}.json", "COMPLETE", source="EXP020_CACHE")
            publish(state, [state.output / stack, state.output / f"{stem}_image.nii.gz",
                            state.output / f"{stem}_labels.nii.gz", path])
            ran += 1
            _say_after_commit(state, "base", key, lambda r=reading, s=status, k=key: (
                f"  base {k}: copied from 020 and checked; cavity L {KR._short(r['L'])}, kappa {KR._short(r['kappa'])}"
                f" (ROI {r['cavity_voxels']}, rim {r['rim_voxels']}): {s}"))
    for alias in ALIASES:
        if R._complete(state, "reference", alias):
            continue
        src = source["references"][alias]
        original = state.exp020.fetch(src["file"])
        relative = R._unique(state, f"references/{alias}_round_trip_from020.npz")
        (state.output / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, state.output / relative)
        digest = file_sha256(state.output / relative)
        if digest != src["sha256"]:
            raise StopRun(f"reference {alias}: the copy differs from 020's file")
        R._done(state, "reference", alias, relative, "COMPLETE", sha256=digest, source="EXP020_CACHE")
        publish(state, [state.output / relative])
    return ran


def compose_check(state):
    """Card A0 ("Dùng phần dư đúng POST−B ..."): with r* = 1_F (POST - B), compose returns POST in the valid alpha = 1
    core within the tolerance and exactly B outside F, for every base. A mathematical control, not a generated
    sample. A failure stops the run before training."""
    from .k1_joint_refine_model import compose, residual_target

    tolerance = float(state.cfg["evaluation_021"]["compose_tolerance"])
    rows, failed = [], []
    for alias in ALIASES:
        case = state.cases[alias]
        post = np.asarray(case["patch"]["post"], np.float32).reshape(case["shape"])
        core = (np.asarray(case["alpha"]) >= 1.0) & np.asarray(case["valid"], bool)
        outside = ~np.asarray(case["edit"], bool)
        for seed in all_seeds(state.cfg):
            base = KR.load_base(state, alias, seed)
            target = residual_target(post, base, case["edit"], case["valid"])
            image, _ = compose(base, target, case["alpha"], case["edit"], case["scaffold"], case["scaffold"])
            error = float(np.abs(image[core].astype(np.float64) - post[core]).max()) if core.any() else None
            exact = bool(np.array_equal(image[outside], base[outside]))
            ok = error is not None and error <= tolerance and exact
            rows.append({"alias": alias, "base_seed": int(seed), "core_voxels": int(core.sum()),
                         "max_abs_error_in_core": error, "outside_F_exact": exact, "pass": ok})
            if not ok:
                failed.append(f"{alias}|s{seed}")
    relative = R._unique(state, "checks/compose.json")
    path = R._write_json(state, relative, {"rows": rows, "tolerance": tolerance, "pass": not failed})
    R._done(state, "check", "compose", relative, "COMPLETE" if not failed else "FAILED")
    publish(state, [path])
    if failed:
        raise StopRun(f"compose does not restore POST in the core: {failed} (stop before training)")
    state.say(f"  compose check: r* = POST - B restores POST in the core (<= {tolerance:g}) for {len(rows)} bases")


def base_figure(state):
    """Generated images only: the K1 base of every case and seed (axial), F and K_oracle outlined."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds, window = all_seeds(state.cfg), state.cfg["evaluation"]["window_f"]
    fig, axes = plt.subplots(len(ALIASES), len(seeds), figsize=(3.2 * len(seeds), 3.4 * len(ALIASES)), squeeze=False)
    for row, alias in enumerate(ALIASES):
        case = state.cases[alias]
        z = KR.figure_point(case)[0]
        for col, seed in enumerate(seeds):
            ax = axes[row, col]
            ax.imshow(KR._f_window(KR.load_base(state, alias, seed)[z], case["level"], window), cmap="gray", vmin=0,
                      vmax=1)
            for mask, colour in ((case["edit"], "white"), (case["k"], "yellow")):
                if np.asarray(mask)[z].any():
                    ax.contour(np.asarray(mask)[z], levels=[0.5], colors=colour, linewidths=0.6)
            ax.set_title(f"{alias} base seed {seed}" + (" (descr.)" if seed == seeds[-1] else ""), fontsize=9)
            ax.set_axis_off()
    fig.suptitle(f"EXP-2026-021: K1 base (generated), f window {window}; white F, yellow K_oracle", fontsize=10)
    fig.tight_layout()
    path = KR._save_figure(state, fig, "base_generated")
    plt.close(fig)
    return path


def phase_base(state, units=None):
    """The 8 K1 bases (020's cache or regenerated, decided once), then the compose, zero-residual and base cavity
    checks and the base figure; ``units`` limits how many bases this call adds (the notebook runs one first)."""
    _require_inputs(state)
    if not R._complete(state, "check", "base_source"):
        decide_base_source(state)
    source = state.completed[("check", "base_source")]["source"]
    if source == "EXP020_CACHE":
        ran = copy_cached_bases(state, units)
    else:
        if state.models is None:
            raise NotReady("020's cache did not verify: load the models (load_models) to regenerate all 8 bases")
        ran = (KR.phase_base(state, units=units) or {}).get("base_units_run", 0)
    done = all(R._complete(state, "base", KR.base_key(a, s)) for a in ALIASES for s in all_seeds(state.cfg))
    done = done and all(R._complete(state, "reference", a) for a in ALIASES)
    if done:
        if not R._complete(state, "check", "compose"):
            compose_check(state)
        if not R._complete(state, "check", "zero_residual"):
            KR.zero_residual_check(state)
        if not R._complete(state, "check", "base_cavity"):
            KR.base_cavity_check(state)
        if not R._complete(state, "figure", "base021"):
            path = base_figure(state)
            R._done(state, "figure", "base021", R._rel(state, path), "COMPLETE")
            publish(state, [path])
    return {"status": "COMPLETE" if done else "PARTIAL", "base_units_run": ran, "source": source}


# --------------------------------------------------------------------------------------------- capacity ----

def compute_flags():
    """The numerical flags of this session (handoff §4.1), each read defensively (None when not readable)."""
    import torch

    def read(function):
        try:
            return function()
        except Exception:  # noqa: BLE001 - an attribute missing in this torch version
            return None

    return {"torch": torch.__version__, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "deterministic_algorithms": read(torch.are_deterministic_algorithms_enabled),
            "deterministic_warn_only": read(torch.is_deterministic_algorithms_warn_only_enabled),
            "cudnn_benchmark": read(lambda: torch.backends.cudnn.benchmark),
            "cudnn_deterministic": read(lambda: torch.backends.cudnn.deterministic),
            "cudnn_allow_tf32": read(lambda: torch.backends.cudnn.allow_tf32),
            "matmul_allow_tf32": read(lambda: torch.backends.cuda.matmul.allow_tf32),
            "float32_matmul_precision": read(torch.get_float32_matmul_precision),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def set_compute_flags(cfg):
    """020's flags (``skeleton_test_run.load_k1`` set them before 020's CAPACITY): deterministic algorithms in
    warn-only mode, no cuDNN benchmark. Returns the flags after setting them."""
    import torch

    c = cfg["compute"]
    torch.use_deterministic_algorithms(bool(c["deterministic_algorithms"]), warn_only=bool(c["deterministic_warn_only"]))
    torch.backends.cudnn.benchmark = bool(c["cudnn_benchmark"])
    return compute_flags()


def case_tensors(state, device):
    """020's case tensors plus the train-only POST [1, Z, Y, X] and selectors of each case."""
    import torch

    tensors = KR.case_tensors(state, device)
    for alias in ALIASES:
        case = state.cases[alias]
        post = np.asarray(case["patch"]["post"], np.float32).reshape(case["shape"])
        tensors[alias]["post"] = torch.from_numpy(np.ascontiguousarray(post))[None].to(device)
        tensors[alias]["selectors"] = CL.selectors_of(state.selectors[alias], device)
    return tensors


def batch_builder(tensors, seeds):
    """``batch_of(choice)``: 020's batch (P1 on base ``seeds[choice[0]]``, N1 on ``seeds[choice[1]]``) plus POST and
    the selectors."""
    import torch

    def batch_of(choice):
        p1, n1 = tensors["P1"], tensors["N1"]
        s1, s2 = seeds[int(choice[0])], seeds[int(choice[1])]
        return {"condition": torch.cat((p1["condition"][s1], n1["condition"][s2])),
                "presence": torch.cat((p1["presence"], n1["presence"])),
                "residual": torch.cat((p1["residual"][s1], n1["residual"][s2])),
                "mask": torch.cat((p1["mask"], n1["mask"])), "valid": torch.cat((p1["valid"], n1["valid"])),
                "edit": torch.cat((p1["edit"], n1["edit"])), "scaffold": torch.cat((p1["scaffold"], n1["scaffold"])),
                "post": torch.cat((p1["post"], n1["post"])),
                "selectors": CL.Selectors.concat(p1["selectors"], n1["selectors"])}

    return batch_of


def lock_compute(state):
    """Set 020's flags and lock them with the device on the first CAPACITY session; a later session records its own
    flags and is marked when they or the device differ (a mixed-device run is flagged in the decision)."""
    flags = set_compute_flags(state.cfg)
    if not R._complete(state, "lock", "compute"):
        record = {"flags": flags, "exp020_device": state.cfg["parent"]["exp020"]["device"],
                  "same_device_as_exp020": flags["device"] == state.cfg["parent"]["exp020"]["device"],
                  "note": "C21-09: 020's flags; C21-03 (a proposal, not approved): a different device is reported as "
                          "CROSS_DEVICE, a possible cause of drift"}
        relative = R._unique(state, "checks/compute.json")
        path = R._write_json(state, relative, record)
        R._done(state, "lock", "compute", relative, "LOCKED", device=flags["device"])
        publish(state, [path])
    else:
        locked = _entry_json(state, "lock", "compute")["flags"]
        if {k: v for k, v in locked.items()} != flags:
            relative = R._unique(state, f"checks/compute_session{state.session}.json")
            path = R._write_json(state, relative, {"flags": flags, "differs_from_lock": True})
            R._done(state, "check", f"compute_session{state.session}", relative, "COMPLETE", differs=True)
            publish(state, [path])
            state.say("  compute flags or device differ from the first CAPACITY session (recorded)")
    return flags


def train_one(state, variant, batch_of, device, flags):
    """Train one variant from the common start, check the start and draw hashes against the variants already trained,
    save and reload the checkpoint exactly, and record everything."""
    from .k1_joint_refine_model import (
        build_refiner,
        load_checkpoint,
        parameter_count,
        same_weights,
        save_checkpoint,
        state_sha256,
    )

    cfg, t = state.cfg, state.cfg["training"]
    spec = spec_of(cfg, variant)
    earlier = [_entry_json(state, "train", v) for v in VARIANTS if R._complete(state, "train", v)]
    R._done(state, "train", variant, None, "STARTED")
    model = build_refiner(cfg["refiner"]["width"], seed=t["seed"]).to(device)
    start = state_sha256(model)
    if earlier and any(e["start_sha256"] != start for e in earlier):
        raise StopRun(f"{variant}: the initial weights differ from the variants already trained")

    def log(row):
        state.say(f"  {variant} update {row['update']}: loss {row['loss']:.4f} (CE0 {row['ce0']:.4f}, CEbal "
                  f"{row['cebal_logged']:.4f}, MSE {KR._short(row['residual_mse'], 4)}, contrast "
                  f"{KR._short(row['contrast'], 5)})")

    optimizer, rows, seconds, draws = CL.train_variant(
        model, batch_of, spec=spec, updates=t["updates"], seed=t["seed"], learning_rate=t["learning_rate"],
        weight_decay=t["weight_decay"], grad_clip=t["grad_clip_norm"], timesteps=cfg["refiner"]["timesteps"],
        shape=state.cases["P1"]["shape"], device=device, n_bases=len(cfg["base"]["seeds"]),
        log_piece_weight=cfg["loss"]["piece_weight"], log=log)
    if earlier and any(e["draw_sha256"] != draws for e in earlier):
        raise StopRun(f"{variant}: the draw stream differs from the variants already trained")
    checkpoint = R._unique(state, f"checkpoints/{variant}_update{int(t['updates']):06d}.pt")
    digest = save_checkpoint(state.output / checkpoint, model, optimizer, step=t["updates"], arm=variant,
                             identity=state.identity["identity_sha256"])
    reloaded, meta = load_checkpoint(state.output / checkpoint, width=cfg["refiner"]["width"], device=device)
    if not same_weights(model, reloaded) or meta["step"] != t["updates"] or meta["arm"] != variant:
        raise StopRun(f"{variant}: the checkpoint reload differs from the trained weights")
    record = {"variant": variant, "mode": spec["mode"], "spec": spec, "updates": int(t["updates"]),
              "seconds": seconds, "parameters": parameter_count(model), "start_sha256": start,
              "final_sha256": state_sha256(model), "draw_sha256": draws, "checkpoint": checkpoint,
              "checkpoint_sha256": digest, "reload_exact": True, "log": rows, "device": device,
              "compute_flags": flags, "draws": t["draws"], "session": state.session,
              "resume_rule": "no mid-training checkpoint: an interrupted variant is replayed from the start (C21-11)"}
    relative = R._unique(state, f"train/{variant}.json")
    path = R._write_json(state, relative, record)
    R._done(state, "train", variant, relative, "COMPLETE")
    publish(state, [state.output / checkpoint, path])
    _say_after_commit(state, "train", variant, lambda: (
        f"{variant}: trained {t['updates']} updates in {seconds:.0f} s; draws {draws[:12]}, start {start[:12]}"))


def validate_output_arrays(arrays, shape, *, traced, trace_steps):
    """Card/handoff checks before an output is committed: keys, dtypes, shapes, finite values, label IDs, class
    probabilities on the class axis (sum within 1e-5, within [0, 1]) and the trace."""
    expected = OUTPUT_KEYS | (TRACE_KEYS if traced else set())
    if set(arrays) != expected:
        raise ValueError(f"output keys {sorted(arrays)} differ from {sorted(expected)}")
    shape = tuple(shape)
    for name in ("residual", "image", "alpha"):
        if arrays[name].dtype != np.float32 or arrays[name].shape != shape or not np.isfinite(arrays[name]).all():
            raise ValueError(f"{name} must be finite float32 {shape}")
    probs = arrays["mask_probs"]
    if probs.dtype != np.float32 or probs.shape != (4, *shape) or not np.isfinite(probs).all():
        raise ValueError("mask_probs must be finite float32 [4, Z, Y, X]")
    if probs.min() < -1e-6 or probs.max() > 1 + 1e-6 or np.abs(probs.sum(axis=0) - 1.0).max() > 1e-5:
        raise ValueError("mask_probs must be probabilities on the class axis")
    for name in ("labels", "refiner_labels"):
        if arrays[name].dtype != np.uint8 or arrays[name].shape != shape or arrays[name].max() > 3:
            raise ValueError(f"{name} must be uint8 IDs 0-3")
    if arrays["edit"].dtype != bool or arrays["edit"].shape != shape or arrays["affine"].shape != (4, 4):
        raise ValueError("edit or affine")
    if traced:
        n = len(trace_steps)
        if arrays["trace_steps"].tolist() != list(trace_steps) or arrays["trace_timesteps"].shape != (n,):
            raise ValueError("trace steps")
        if (arrays["trace_residual"].shape != (n, *shape) or arrays["trace_mask_probs"].shape != (n, 4, *shape)
                or not np.isfinite(arrays["trace_residual"]).all() or not np.isfinite(arrays["trace_mask_probs"]).all()):
            raise ValueError("trace arrays")


def array_summary(arrays):
    """Per array of a saved npz: dtype, shape and (finite) min and max, for the unit record (handoff §5)."""
    out = {}
    for name in sorted(arrays):
        value = np.asarray(arrays[name])
        row = {"dtype": value.dtype.str, "shape": list(value.shape)}
        if value.size and value.dtype.kind in "biuf":
            row.update(min=float(value.min()), max=float(value.max()))
        out[name] = row
    return out


def sample_output(state, model, tensors, alphas, trained, variant, alias, noise, base_seed):
    """One output: refiner noise ``noise`` on the K1 base of ``base_seed``, traced when primary; validated, written to
    a staging file, read back, renamed, then committed (npz + NIfTI pair + JSON) and published."""
    from .joint_pixel_run import _save_nifti
    from .k1_joint_refine_model import compose, initial_noise, refine_sample

    cfg, case, tc = state.cfg, state.cases[alias], tensors[alias]
    key = output_key(variant, alias, noise, base_seed)
    primary = KR.is_primary(cfg, noise, base_seed)
    steps = cfg["trace"]["steps"] if primary else None
    R._done(state, "output", key, None, "STARTED", primary=primary)
    started = time.perf_counter()
    out = refine_sample(model, tc["condition"][base_seed], tc["presence"], tc["edit"], tc["scaffold"], alphas=alphas,
                        steps=cfg["refiner"]["sample_steps"], arm=spec_of(cfg, variant)["mode"], trace_steps=steps,
                        initial_noise=initial_noise(noise, case["shape"]).to(tc["edit"].device))
    residual = out["residual"][0, 0].float().cpu().numpy()
    probabilities = out["mask_probs"][0].float().cpu().numpy()
    refiner_labels = out["labels"][0].cpu().numpy().astype(np.uint8)
    base = tc["base"][base_seed]
    image, labels = compose(base, residual, case["alpha"], case["edit"], case["scaffold"], refiner_labels)
    affine = np.asarray(case["patch"]["patch_affine"], np.float64)
    arrays = {"residual": residual, "mask_probs": probabilities, "refiner_labels": refiner_labels, "image": image,
              "labels": labels, "affine": affine, "alpha": np.asarray(case["alpha"], np.float32),
              "edit": np.asarray(case["edit"], bool)}
    if primary:
        arrays.update(trace_steps=np.asarray([e["step"] for e in out["trace"]], np.int64),
                      trace_timesteps=np.asarray([e["timestep"] for e in out["trace"]], np.int64),
                      trace_residual=np.stack([e["residual"][0, 0].numpy() for e in out["trace"]]).astype(np.float32),
                      trace_mask_probs=np.stack([e["mask_probs"][0].numpy() for e in out["trace"]]).astype(np.float32))
    validate_output_arrays(arrays, case["shape"], traced=primary, trace_steps=steps or [])
    stack = R._unique(state, f"outputs/{variant}/{alias}_n{int(noise)}_b{int(base_seed)}_session{state.session}.npz")
    stem = stack[: -len(".npz")]
    final = state.output / stack
    staging = final.with_name(final.name + ".partial")
    final.parent.mkdir(parents=True, exist_ok=True)
    with open(staging, "wb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(staging) as data:  # read back before the commit
        reread = {name: data[name] for name in data.files}
    validate_output_arrays(reread, case["shape"], traced=primary, trace_steps=steps or [])
    if not all(np.array_equal(reread[name], arrays[name]) for name in arrays):
        raise ValueError(f"{key}: the staged file differs from the arrays")
    os.replace(staging, final)
    _save_nifti(state.output / f"{stem}_image.nii.gz", image, affine)
    _save_nifti(state.output / f"{stem}_labels.nii.gz", labels, affine, labels=True)
    unit = {"key": key, "variant": variant, "mode": spec_of(cfg, variant)["mode"], "alias": alias,
            "noise_seed": int(noise), "base_seed": int(base_seed), "role": "primary" if primary else "descriptive",
            "status": "COMPLETE", "verification": "LOCAL_VERIFIED", "seconds": time.perf_counter() - started,
            "file": stack, "file_sha256": file_sha256(final), "nifti": [f"{stem}_image.nii.gz", f"{stem}_labels.nii.gz"],
            "checkpoint_sha256": trained["checkpoint_sha256"], "base_patch_sha256": KG.array_sha256(base),
            "noise_sha256": R._tensor_sha(initial_noise(noise, case["shape"])),
            "steps_checked_finite": out["steps_checked"], "traced_steps": steps, "arrays": array_summary(reread),
            "out_of_unit_range_fraction": float(((image < 0) | (image > 1)).mean()),
            "label_provenance": "synthetic: refiner prediction inside F, the oracle scaffold outside",
            "session": state.session}
    relative = f"{stem}.json"
    path = R._write_json(state, relative, unit)
    R._done(state, "output", key, relative, "COMPLETE", primary=primary)
    publish(state, [final, path, state.output / f"{stem}_image.nii.gz", state.output / f"{stem}_labels.nii.gz"])
    return unit


def phase_capacity(state):
    """Train R0, J0, R1, J1, J2 (same start, draws, lock and budget), sample every case at every (noise, base) pair,
    then score from the saved files and decide."""
    import torch

    from .joint_pixel3d import cosine_schedule
    from .k1_joint_refine_model import load_checkpoint

    _require_inputs(state)
    cfg = state.cfg
    needed = [("base", KR.base_key(a, s)) for a in ALIASES for s in all_seeds(cfg)]
    needed += [("check", "compose"), ("check", "zero_residual"), ("check", "base_cavity")]
    missing = [f"{k}|{v}" for k, v in needed if not R._complete(state, k, v)]
    if missing:
        raise NotReady(f"phase BASE must finish first (missing {missing[:4]})")
    device = KR._device()
    flags = lock_compute(state)
    tensors = case_tensors(state, device)
    batch_of = batch_builder(tensors, cfg["base"]["seeds"])
    alphas = cosine_schedule(cfg["refiner"]["timesteps"]).to(device)
    for variant in VARIANTS:
        if not R._complete(state, "train", variant):
            try:
                train_one(state, variant, batch_of, device, flags)
            except Exception as error:
                _mark_failed(state, "train", variant, None, redact(f"{type(error).__name__}: {error}")[:300])
                raise
        trained = _entry_json(state, "train", variant)
        model, _ = load_checkpoint(R._local(state, trained["checkpoint"]), width=cfg["refiner"]["width"], device=device)
        for alias in ALIASES:
            for noise, base_seed in output_pairs(cfg):
                key = output_key(variant, alias, noise, base_seed)
                if R._complete(state, "output", key):
                    continue
                if KR.is_primary(cfg, noise, base_seed):
                    try:
                        sample_output(state, model, tensors, alphas, trained, variant, alias, noise, base_seed)
                    except Exception as error:
                        _mark_failed(state, "output", key, None, redact(f"{type(error).__name__}: {error}")[:300])
                        raise
                    continue
                try:  # descriptive outputs have their own status and never block the decision
                    sample_output(state, model, tensors, alphas, trained, variant, alias, noise, base_seed)
                except Exception as error:  # noqa: BLE001 - recorded as this descriptive output's failure
                    message = redact(f"{type(error).__name__}: {error}")[:300]
                    relative = R._unique(state, f"outputs/{variant}/{alias}_n{int(noise)}_b{int(base_seed)}_failed.json")
                    path = R._write_json(state, relative, {"key": key, "role": "descriptive", "status": "FAILED",
                                                           "error": message, "session": state.session})
                    _mark_failed(state, "output", key, relative, message)
                    publish(state, [path])
                    state.say(f"  descriptive {key}: FAILED ({message}); the decision does not use it")
        _say_after_commit(state, "variant", variant, f"{variant}: outputs complete")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    result = score_folder(state.output, fetch=lambda relative: R._local(state, relative))
    names = {"scores": f"scores_session{state.session}.json", "traces": f"traces_session{state.session}.json",
             "descriptive": f"descriptive_session{state.session}.json",
             "decision": f"decision_session{state.session}.json"}
    written = {name: R._unique(state, relative) for name, relative in names.items()}
    paths = [R._write_json(state, written["scores"], result["rows"]),
             R._write_json(state, written["traces"], result["traces"]),
             R._write_json(state, written["descriptive"], result["descriptive"]),
             R._write_json(state, written["decision"], result["decision"])]
    R._done(state, "decision", "capacity", written["decision"], "COMPLETE", decision=result["decision"]["decision"],
            scores=written["scores"], traces=written["traces"], descriptive=written["descriptive"])
    paths += write_output_figures(state, result)
    publish(state, paths)
    state.summary = result
    _say_after_commit(state, "decision", "capacity", lambda: (
        f"Decision: {result['decision']['decision']}; selection {result['decision'].get('selection')}; "
        f"drift {(result['decision'].get('drift') or {}).get('status')}; next: {result['decision'].get('next')}"))
    return {"status": "COMPLETE", "decision": result["decision"]}


# ------------------------------------------------------------------------------------------------ scoring ----

def _json_at(fetch, relative):
    return json.loads(Path(fetch(relative)).read_text(encoding="utf-8"))


def _npz_at(fetch, relative):
    with np.load(fetch(relative)) as data:
        return {key: data[key] for key in data.files}


def swapped_reading(outputs, g, record, rule, seeds):
    """020's swapped-mask check (Q14) for one case and variant: discriminates when every true pair beats every swapped
    pair; NA when the generated masks of the seeds are identical (a swap then changes nothing)."""
    masks = [outputs[s]["labels"] for s in seeds if s in outputs]
    if len(masks) == len(seeds) and all(np.array_equal(masks[0], m) for m in masks[1:]):
        return {"status": "NA", "reason": "IDENTICAL_MASKS"}
    values = {(a, b): KM.pair_values(outputs[a]["image"], outputs[b]["labels"], g["valid"], g["edit"], record["level"],
                                     record["spacing_zyx_mm"], rule)
              for a in seeds for b in seeds if a in outputs and b in outputs}
    if len(values) != len(seeds) ** 2:
        return {"status": "NA", "reason": "MISSING_OUTPUTS"}
    return {"status": "OK", "check": KM.swapped_check(values), "values": {f"{a}->{b}": v for (a, b), v in values.items()}}


def score_folder(root, *, fetch=None):
    """Every reading, trace reading and the decision of a run folder from its saved files only (the phase and the CPU
    rescoring call this same function). Descriptive outputs are scored with their own status and never decide."""
    root = Path(root)
    fetch = fetch or (lambda relative: root / relative)
    cfg = _json_at(fetch, "config.json")["EXP-2026-021"]
    rule, rule021 = cfg["evaluation"], cfg["evaluation_021"]
    index = read_index(fetch(INDEX))

    def complete(kind, key):
        return index.get((kind, str(key)), {}).get("status") in ("COMPLETE", "LOCKED")

    empty = {"rows": [], "traces": {}, "descriptive": {}}
    if not complete("lock", "geometry"):
        return {**empty, "decision": KM21.run_reading([], None, rule, rule021, blocked="phase G has no lock")}
    lock = _json_at(fetch, index[("lock", "geometry")]["path"])
    if lock["inputs"]["status"] != "READY":
        return {**empty, "decision": KM21.run_reading([], None, rule, rule021,
                                                      inconclusive="; ".join(lock["inputs"]["reasons"]))}
    if not complete("lock", "inputs021"):
        return {**empty, "decision": KM21.run_reading([], None, rule, rule021, blocked="the 021 input checks are missing")}
    inputs = _json_at(fetch, index[("lock", "inputs021")]["path"])
    if inputs["status"] != "READY":
        return {**empty, "decision": KM21.run_reading([], None, rule, rule021,
                                                      blocked="BLOCKED_INPUT_DRIFT: " + "; ".join(inputs["problems"]))}
    problems = []
    for kind, key in (("check", "compose"), ("check", "zero_residual"), ("check", "base_cavity"),
                      ("check", "base_source"), *[("train", v) for v in VARIANTS]):
        if not complete(kind, key):
            problems.append(f"{kind} {key} is missing")
    source = index.get(("check", "base_source"), {}).get("source")
    rows020 = None
    if complete("parent", "exp020_scores"):
        entry = index[("parent", "exp020_scores")]
        path = fetch(entry["path"])
        if file_sha256(path) != cfg["parent"]["exp020"]["scores_sha256"]:
            problems.append("the copied 020 scores differ from the pinned SHA-256")
        else:
            rows020 = json.loads(Path(path).read_text(encoding="utf-8"))
    stored_cavity = None
    if complete("check", "base_cavity"):
        stored_cavity = {(row["alias"], row["base_seed"]): row["status"]
                         for row in _json_at(fetch, index[("check", "base_cavity")]["path"])["rows"]}
    trained = {v: _json_at(fetch, index[("train", v)]["path"]) for v in VARIANTS if complete("train", v)}
    starts = {t["start_sha256"] for t in trained.values()}
    draws = {t["draw_sha256"] for t in trained.values()}
    if len(starts) > 1 or len(draws) > 1:
        problems.append("the variants differ in initial weights or draws")
    devices = sorted({t["compute_flags"]["device"] for t in trained.values()})
    rows, traces, descriptive = [], {}, {"outputs": [], "swapped": {}, "base_dependence": {}}
    for alias in ALIASES:
        meta = lock["cases"][alias]
        g = _npz_at(fetch, meta["npz"])
        record = _json_at(fetch, meta["record"])
        if KG.arrays_sha256(g) != meta["arrays_sha256"]:
            problems.append(f"{alias}: the saved geometry differs from the lock")
        start, shape = record["patch_start_zyx"], record["patch_shape_zyx"]
        common = {"alias": alias, "post": g["post"], "reference": g["label"], "valid": g["valid"], "edit": g["edit"],
                  "alpha": g["alpha"], "cavity": g["cavity"], "rim": g["rim"], "level": record["level"],
                  "components": record["components"], "component_masks": list(g["components"]),
                  "shells": list(g["shells"]), "spacing": record["spacing_zyx_mm"], "rule": rule,
                  "case_status": record["case_status"]}
        bases = {}
        for seed in all_seeds(cfg):
            if not complete("base", KR.base_key(alias, seed)):
                problems.append(f"missing base {KR.base_key(alias, seed)}")
                continue
            unit = _json_at(fetch, index[("base", KR.base_key(alias, seed))]["path"])
            if file_sha256(fetch(unit["file"])) != unit["file_sha256"]:
                problems.append(f"base {KR.base_key(alias, seed)}: the file differs from its SHA-256")
            base = KR.patch_of_frame(_npz_at(fetch, unit["file"])["frame"].astype(np.float32), start, shape)
            if KG.array_sha256(base) != unit["base_patch_sha256"]:
                problems.append(f"base {KR.base_key(alias, seed)} differs from its record")
            bases[seed] = (base, KM.mae(base, g["post"], g["valid"]))
            row = KM.score_output(arm="base", noise_seed=None, base_seed=seed, image=base, labels=g["scaffold"],
                                  base=base, base_mae=bases[seed][1], **common)
            rows.append(row)
            if stored_cavity is not None and row.get("finite") and (
                    stored_cavity.get((alias, int(seed))) != row["cavity_guard"]["base_status"]):
                problems.append(f"base {KR.base_key(alias, seed)}: the cavity status differs from the one scored "
                                "before training")
        for variant in VARIANTS:
            outputs = {}
            for noise, base_seed in output_pairs(cfg):
                key = output_key(variant, alias, noise, base_seed)
                primary = KR.is_primary(cfg, noise, base_seed)
                if not complete("output", key) or base_seed not in bases:
                    if primary:
                        problems.append(f"missing output {key}")
                    else:
                        descriptive["outputs"].append({"key": key, "status": index.get(("output", key), {}).get(
                            "status", "MISSING")})
                    continue
                unit = _json_at(fetch, index[("output", key)]["path"])
                if file_sha256(fetch(unit["file"])) != unit["file_sha256"]:
                    problems.append(f"{key}: the file differs from its SHA-256")
                if variant in trained and unit["checkpoint_sha256"] != trained[variant]["checkpoint_sha256"]:
                    problems.append(f"{key}: sampled from another checkpoint than the trained {variant}")
                out = _npz_at(fetch, unit["file"])
                if set(out) != OUTPUT_KEYS | (TRACE_KEYS if primary else set()):
                    problems.append(f"{key}: the npz keys differ from the schema")
                    continue
                base, base_mae = bases[base_seed]
                expected_image = np.where(out["edit"], base + out["alpha"] * out["residual"], base).astype(np.float32)
                if (unit["base_patch_sha256"] != KG.array_sha256(base)
                        or float(np.abs(expected_image.astype(np.float64) - out["image"]).max()) > 1e-6
                        or not np.array_equal(out["labels"][~out["edit"]], g["scaffold"][~out["edit"]])):
                    problems.append(f"{key}: the image or labels do not rebuild from residual + base and the scaffold")
                outputs[(noise, base_seed)] = out
                row = KM21.score_output021(variant=variant, rule021=rule021, noise_seed=noise, base_seed=base_seed,
                                           image=out["image"], labels=out["labels"], base=base, base_mae=base_mae,
                                           **common)
                rows.append(row)
                if primary and TRACE_KEYS <= set(out):
                    traces[key] = KM21.trace_readings(out, base, g["alpha"], g["post"], record["components"],
                                                      list(g["components"]), list(g["shells"]), alias=alias)
                elif primary:
                    problems.append(f"{key}: the primary output has no trace")
                if not primary:
                    descriptive["outputs"].append({"key": key, "status": "COMPLETE", "finite": row["finite"]})
            seeds = cfg["sampling"]["seeds"]
            descriptive["swapped"][f"{variant}|{alias}"] = swapped_reading(
                {s: outputs[(s, s)] for s in seeds if (s, s) in outputs}, g, record, rule, seeds)
            pairs = {"noise 11: base 11 vs base 44": ((11, 11), (11, 44)),
                     "base 44: noise 44 vs noise 11": ((44, 44), (11, 44))}
            descriptive["base_dependence"][f"{variant}|{alias}"] = {
                name: KM.output_agreement(outputs[a], outputs[b], g["edit"], g["valid"])
                if a in outputs and b in outputs else None for name, (a, b) in pairs.items()}
    flags = ["MIXED_DEVICES"] if len(devices) > 1 else []
    if devices and devices != [cfg["parent"]["exp020"]["device"]]:
        flags.append("CROSS_DEVICE")
    if source == "REGENERATE":
        flags.append("BASES_REGENERATED")
    decision = KM21.run_reading(rows, rows020, rule, rule021, blocked="; ".join(problems) if problems else None,
                                cache_reused=source == "EXP020_CACHE", flags=flags)
    decision["devices"] = devices
    decision["base_source"] = source
    return {"rows": rows, "traces": traces, "descriptive": descriptive, "decision": decision}


def nifti_differences(root, index):
    """Every NIfTI pair of a base or output unit against its npz arrays (handoff §4.8): the image exactly as the saved
    float32 patch, the labels exactly as the saved uint8 map, the affine as the patch affine."""
    import nibabel as nib

    root = Path(root)
    out = []
    lock = json.loads((root / index[("lock", "geometry")]["path"]).read_text(encoding="utf-8"))
    for (kind, key), entry in sorted(index.items()):
        if kind not in ("base", "output") or entry["status"] != "COMPLETE" or not entry.get("path"):
            continue
        unit = json.loads((root / entry["path"]).read_text(encoding="utf-8"))
        with np.load(root / unit["file"]) as data:
            arrays = {name: data[name] for name in data.files}
        alias = unit["alias"]
        meta = lock["cases"][alias]
        record = json.loads((root / meta["record"]).read_text(encoding="utf-8"))
        with np.load(root / meta["npz"]) as data:
            affine, scaffold = data["affine"], data["scaffold"]
        if kind == "base":
            image = KR.patch_of_frame(arrays["frame"].astype(np.float32), record["patch_start_zyx"],
                                      record["patch_shape_zyx"])
            labels = scaffold
        else:
            image, labels = arrays["image"], arrays["labels"]
        for path, expected, dtype in zip(unit["nifti"], (image, labels), (np.float32, np.uint8)):
            loaded = nib.load(str(root / path))
            data = np.asarray(loaded.dataobj).transpose(2, 1, 0)
            if data.dtype != dtype or not np.array_equal(data, np.asarray(expected, dtype)):
                out.append(f"{key}: {path} differs from the npz arrays")
            if not np.allclose(loaded.affine, affine, atol=1e-5):
                out.append(f"{key}: {path} has another affine")
    return out


def rescore_folder(root):
    """CPU rescoring of a downloaded run folder: recompute every reading from the saved arrays and compare with the
    stored scores, traces, descriptive readings and decision (handoff §4.8: 1e-9 on the same arrays); every file is
    checked against its SHA-256 by ``score_folder`` and every NIfTI pair against its arrays."""
    root = Path(root)
    result = json.loads(json.dumps(score_folder(root), allow_nan=False))
    index = read_index(root / INDEX)
    tolerance = float(json.loads((root / "config.json").read_text(encoding="utf-8"))["EXP-2026-021"][
        "evaluation_021"]["rescore_tolerance"])
    entry = index.get(("decision", "capacity"))
    if entry is None:
        return {"equal": None, "differences": ["no stored decision"], "decision": result["decision"]["decision"]}
    differences = nifti_differences(root, index)
    for name, stored_name in (("rows", "scores"), ("traces", "traces"), ("descriptive", "descriptive")):
        stored = json.loads((root / entry[stored_name]).read_text(encoding="utf-8"))
        differences += KR.compare_readings(result[name], stored, tolerance=tolerance, path=name)
    stored = json.loads((root / entry["path"]).read_text(encoding="utf-8"))
    differences += KR.compare_readings(result["decision"], stored, tolerance=tolerance, path="decision")
    return {"equal": not differences, "differences": differences, "decision": result["decision"]["decision"]}


# ------------------------------------------------------------------------------------- status and report ----

def unit_states(planned, index, *, sync_pending=(), confirmed=()):
    """The handoff's unit states for every planned key, and the counts that must add up:
    planned = not_started + in_progress + technical_complete + failed."""
    counts = {"not_started": 0, "in_progress": 0, "technical_complete": 0, "failed": 0}
    states = {}
    pending, confirmed = set(sync_pending), set(confirmed)
    for kind, key in planned:
        entry = index.get((kind, str(key)))
        status = None if entry is None else entry["status"]
        if status is None:
            state, bucket = "NOT_STARTED", "not_started"
        elif status == "STARTED":
            state, bucket = "STARTED", "in_progress"
        elif status in ("COMPLETE", "LOCKED"):
            path = entry.get("path")
            state = "SYNC_PENDING" if path in pending else "REMOTE_VERIFIED" if path in confirmed else "LOCAL_VERIFIED"
            bucket = "technical_complete"
        else:
            state, bucket = "FAILED", "failed"
        counts[bucket] += 1
        states[f"{kind}|{key}"] = state
    if sum(counts.values()) != len(planned):
        raise AssertionError("unit counts do not add up to the plan")
    return {"planned": len(planned), **counts, "states": states}


def confirmed_paths(index, fetch):
    """The run files the last Drive confirmation covered (from its manifest)."""
    remote = [entry for (kind, _), entry in index.items() if kind == "remote" and entry["status"] == "CONFIRMED"]
    if not remote:
        return set()
    last = max(remote, key=lambda e: (e.get("session", 0), e["key"]))
    return set(json.loads(Path(fetch(last["path"])).read_text(encoding="utf-8")))


def metric(name, values, attempted, *, reason_na="NOT_EVALUABLE"):
    """The handoff's metric object (§5) from one value per technically complete unit (True, False or None for NA):
    ``technical_complete = evaluable + na``, ``passed <= evaluable``; ``value`` is null when nothing is evaluable or a
    unit is missing or NA, false on any failure, true only when every attempted unit is evaluable and passes."""
    values = list(values)
    evaluable = sum(v is not None for v in values)
    passed = sum(v is True for v in values)
    if any(v is False for v in values):
        value, reason = False, "FAILED"
    elif evaluable == 0:
        value, reason = None, reason_na
    elif evaluable < attempted:
        value, reason = None, "PARTLY_EVALUABLE" if len(values) == attempted else "MISSING_UNITS"
    else:
        value, reason = True, "PASS"
    return {"metric": name, "attempted": int(attempted), "technical_complete": len(values), "evaluable": evaluable,
            "passed": passed, "na": len(values) - evaluable, "value": value, "reason": reason}


def variant_metrics(reading):
    """Per variant: the gates and guards over its primary outputs (3 per case for the case gates, 6 for the guards),
    from the variant reading. A variant without a reading (run-level BLOCKED before scoring) has 0 complete units."""
    guards = reading.get("guards") or {}
    out = {}
    for name, key in (("p1_label_gate", "positive_label_pass"), ("n1_negative_gate", "negative_pass"),
                      ("p1_image_gate", "positive_image_pass")):
        out[name] = metric(name, reading.get(key) or [], 3)
    names = ("base", "j0", "cavity_absolute", "cavity_relative")
    for name in names:
        values = [g.get(name) for g in guards.values()]
        if name == "j0" and reading.get("variant") not in KM21.PREVIOUS:
            out[f"guard_{name}"] = {"metric": f"guard_{name}", "value": None, "reason": "NOT_APPLICABLE"}
            continue
        if name.startswith("cavity") and reading.get("variant") in KM21.R_VARIANTS:
            out[f"guard_{name}"] = {"metric": f"guard_{name}", "value": None, "reason": "NOT_SCORED_FOR_R"}
            continue
        na = "CAVITY_GUARD_UNEVALUATED" if name == "cavity_relative" else "NOT_EVALUABLE"
        out[f"guard_{name}"] = metric(f"guard_{name}", values, 6, reason_na=na)
    return out


def report_record(cfg, index, decision, *, sync_pending=(), confirmed=()):
    """``report.json`` (handoff §5): the unit states with their counts and keys, then per variant its decision, the
    rule's classification and every gate and guard as a metric object with its denominators."""
    states = unit_states(planned_keys(cfg), index, sync_pending=sync_pending, confirmed=confirmed)
    metrics = {}
    for variant, reading in (decision.get("variants") or {}).items():
        metrics[variant] = {"decision": reading.get("decision"), "classification": reading.get("classification"),
                            **variant_metrics(reading)}
    return {"units": states, "decision": decision.get("decision"), "selection": decision.get("selection"),
            "drift": (decision.get("drift") or {}).get("status"), "metrics": metrics}


def _figure_panels(state, alias, noise, base_seed):
    found = [("base", KR.load_base(state, alias, base_seed), state.cases[alias]["scaffold"])]
    for variant in VARIANTS:
        key = output_key(variant, alias, noise, base_seed)
        if not R._complete(state, "output", key):
            found.append((f"{variant} (missing)", None, None))
            continue
        with np.load(R._local(state, _entry_json(state, "output", key)["file"])) as data:
            found.append((variant, data["image"], data["labels"]))
    return found


def write_output_figures(state, result):
    """Per case: generated-only axial panels (base and the five variants, primary seeds) and, separately, the real
    PRE/POST/expert-label reference (``*_references_real``, never shown by ``show`` unless asked)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    window, seeds = state.cfg["evaluation"]["window_f"], state.cfg["sampling"]["seeds"]
    colours = ListedColormap([(0, 0, 0, 0), (1.0, 0.85, 0.1, 0.55), (0.2, 0.6, 1.0, 0.55), (1.0, 0.2, 0.6, 0.8)])
    paths = []
    for alias in ALIASES:
        case = state.cases[alias]
        z = KR.figure_point(case)[0]
        fig, axes = plt.subplots(1 + len(VARIANTS), len(seeds), figsize=(3.0 * len(seeds), 2.9 * (1 + len(VARIANTS))),
                                 squeeze=False)
        for col, seed in enumerate(seeds):
            for row, (name, image, labels) in enumerate(_figure_panels(state, alias, seed, seed)):
                ax = axes[row, col]
                ax.set_axis_off()
                if image is None:
                    ax.set_title(name, fontsize=8)
                    continue
                ax.imshow(KR._f_window(image[z], case["level"], window), cmap="gray", vmin=0, vmax=1)
                ax.imshow(np.asarray(labels[z]), cmap=colours, vmin=0, vmax=3, interpolation="nearest")
                if case["edit"][z].any():
                    ax.contour(case["edit"][z], levels=[0.5], colors="white", linewidths=0.5)
                ax.set_title(f"{name} s{seed}", fontsize=8)
        fig.suptitle(f"EXP-2026-021 {alias}: generated images and labels (yellow ID 1, blue ID 2, pink ID 3), white F; "
                     f"{result['decision']['decision']}", fontsize=9)
        fig.tight_layout()
        paths.append(KR._save_figure(state, fig, f"{alias}_outputs_generated"))
        plt.close(fig)
        patch = case["patch"]
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
        for ax, (name, image, labels) in zip(axes, (("PRE (real)", patch["pre"][0][z], None),
                                                    ("POST (real)", patch["post"][0][z], None),
                                                    ("expert labels on POST (real)", patch["post"][0][z],
                                                     np.asarray(patch["label"])[z]))):
            ax.imshow(KR._f_window(image, case["level"], window), cmap="gray", vmin=0, vmax=1)
            if labels is not None:
                ax.imshow(labels, cmap=colours, vmin=0, vmax=3, interpolation="nearest")
            ax.set_title(name, fontsize=9)
            ax.set_axis_off()
        fig.tight_layout()
        paths.append(KR._save_figure(state, fig, f"{alias}_references_real"))
        plt.close(fig)
    for path in paths:
        R._done(state, "figure", Path(path).stem, R._rel(state, path), "COMPLETE")
    return paths


def report_text(summary, rows):
    """A short markdown report: the decision, the drift check, the selection, then one line per primary output."""
    decision = summary["decision"]
    lines = [f"# {summary['run_tag']}: {decision['decision']}", "",
             ("Capacity only: two TRAIN cases, an oracle scaffold and an oracle support S from the TRAIN post-op scan; "
              "synthetic images and labels (not ground truth). No generalization, no population CI, no PROMOTE."), ""]
    if decision.get("reason"):
        lines += [f"Reason: {decision['reason']}", ""]
    lines += [f"- selection: {decision.get('selection')}", f"- next: {decision.get('next')}",
              f"- drift vs EXP-2026-020: {(decision.get('drift') or {}).get('status')}",
              f"- base source: {decision.get('base_source')}; devices {decision.get('devices')}",
              f"- flags: {decision.get('flags', [])}", ""]
    for variant, reading in (decision.get("variants") or {}).items():
        lines.append(f"- {variant} ({reading.get('role')}): decision {reading.get('decision')}, rule's label "
                     f"{reading.get('classification')}; P1 labels {reading.get('positive_label_pass')}, P1 image "
                     f"{reading.get('positive_image_pass')}, N1 {reading.get('negative_pass')}")
    if rows:
        lines += ["", ("| variant | case | seed | outside F exact | MAE / base | P1 ID3 Dice | P1 image | N1 ID3 voxels |"
                       " abs. cavity |"), "|---|---|---|---|---|---|---|---|---|"]
        for row in rows:
            if row.get("arm") == "base" or not row.get("primary"):
                continue
            if not row.get("finite", True):
                lines.append(f"| {row['arm']} | {row['alias']} | {row['base_seed']} | non-finite | | | | | |")
                continue
            guard = row["base_guard"]
            ratio = None if not guard["base_mae_to_post"] else guard["mae_to_post"] / guard["base_mae_to_post"]
            lines.append(f"| {row['arm']} | {row['alias']} | {row['base_seed']} | {guard['outside_F_exact']} | "
                         f"{KR._short(ratio)} | {KR._short(row.get('labels', {}).get('id3_dice'))} | "
                         f"{row.get('image_at_components', {}).get('pass', '')} | "
                         f"{row.get('negative', {}).get('id3_voxels', '')} | "
                         f"{row.get('cavity_absolute', {}).get('status', '')} |")
    return "\n".join(lines) + "\n"


def summarize(state):
    """The run's status, report and unit states, built in memory first: nothing official is written unless every
    part builds (handoff §4.4: a failing report blocks the summary until it is rebuilt)."""
    rows = []
    try:
        if state.blocked:
            decision = KM21.run_reading([], None, state.cfg["evaluation"], state.cfg["evaluation_021"],
                                        blocked=state.blocked)
        elif state.stopped:
            decision = KM21.run_reading([], None, state.cfg["evaluation"], state.cfg["evaluation_021"],
                                        inconclusive=state.stopped)
        elif state.summary is not None:
            decision, rows = state.summary["decision"], state.summary["rows"]
        elif R._complete(state, "decision", "capacity"):
            entry = state.completed[("decision", "capacity")]
            decision = json.loads(R._local(state, entry["path"]).read_text(encoding="utf-8"))
            rows = json.loads(R._local(state, entry["scores"]).read_text(encoding="utf-8"))
        else:
            decision = {"decision": "INCOMPLETE", "note": "phase CAPACITY has not finished"}
        confirmed = confirmed_paths(state.completed, lambda relative: R._local(state, relative))
        report = report_record(state.cfg, state.completed, decision, sync_pending=state.sync_pending,
                               confirmed=confirmed)
        summary = {"run_tag": state.run_tag, "session": state.session, "decision": decision,
                   "timings": state.timings, "hardware": state.hardware, "mode": state.identity["mode"],
                   "tags": list(TAGS), "units": {k: v for k, v in report["units"].items() if k != "states"}}
        text = report_text(summary, rows)
        json.dumps([summary, report], allow_nan=False)
    except Exception as error:  # no official summary until the report builds; re-raised below
        message = redact(f"{type(error).__name__}: {error}")[:300]
        R._done(state, "report", f"session{state.session}", None, "FAILED", error=message)
        state.say(f"Report not built ({message}): no summary was written; fix and run summarize again")
        raise
    paths = [R._write_json(state, R._unique(state, f"summary_session{state.session}.json"), summary),
             R._write_json(state, R._unique(state, f"status_session{state.session}.json"), report["units"]),
             R._write_json(state, R._unique(state, f"report_session{state.session}.json"), report)]
    markdown = state.output / R._unique(state, f"report_session{state.session}.md")
    markdown.write_text(text, encoding="utf-8")
    publish(state, [*paths, markdown])
    units = report["units"]
    state.say(f"{state.run_tag}: {decision['decision']}" + (f"; selection {decision.get('selection')}"
                                                            if decision.get("selection") else "")
              + f"; units {units['technical_complete']}/{units['planned']} complete, {units['failed']} failed, "
                f"{units['in_progress']} started, {units['not_started']} not started")
    return summary


def show(state, references=False):
    """Show the generated-only figures; the real-scan reference figures only with ``references``."""
    return KR.show(state, references=references)


def publish_pending(state):
    """Write the SHA-256 manifest of every run file, sync and confirm on Drive (server MD5); a confirmed manifest
    makes its units REMOTE_VERIFIED. In the local mode nothing leaves this machine."""
    files = sorted(p for p in state.output.rglob("*") if p.is_file() and ".partial" not in p.name
                   and not p.name.startswith("manifest_"))
    manifest = {R._rel(state, p): file_sha256(p) for p in files}
    relative = R._unique(state, f"manifest_session{state.session}.json")
    path = R._write_json(state, relative, manifest)
    publish(state, [path])
    confirmed = state.drive.confirm()
    if confirmed:
        R._done(state, "remote", f"session{state.session}", relative, "CONFIRMED", files=len(manifest))
        publish(state, [])
        state.sync_pending = set()
    if confirmed is None:
        state.say("LOCAL mode: the run stays on this machine (LOCAL_VERIFIED only)")
    else:
        state.say("Every file confirmed by the Drive server" if confirmed else
                  "Not every file is on Drive yet: run this cell again before closing the session")
    return {"confirmed": confirmed, "files": len(manifest) + 1}
