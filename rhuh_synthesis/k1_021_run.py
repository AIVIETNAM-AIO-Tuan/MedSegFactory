"""EXP-2026-021 on Colab (card ``experiments/registry/EXP-2026-021.md``): package A, the five variants (r1), six
(r2, card A5: J3 = J2 with the shell mean of Lcontrast detached) or seven (r3, card A6: J4 = J2 with half of the
direct gradient through the shell mean), with resume.

A revision is its registered config (``CONFIGS``: r1 is the default everywhere and reads exactly as before; r2 reads
``configs/experiments/EXP-2026-021-r2.json``, version ``k1-021-component-loss-v2``, tag ``EXP-2026-021_capacity_r2``;
r3 reads ``configs/experiments/EXP-2026-021-r3.json``, version ``k1-021-component-loss-v3``, tag
``EXP-2026-021_capacity_r3``); the variants, their roles and the expected counts come from one table
(``k1_021_revisions``). Scoring takes the revision from the run folder's own config snapshot. What a revision adds
besides its variants is read from its features (``k1_021_revisions.features``), never from its name being "not r1".

The notebooks ``notebooks/RHUH_GBM_Colab_k1_021_r1.ipynb``, ``..._r2.ipynb`` and ``..._r3.ipynb`` only call
``prepare``, ``run_phase``, ``needs_models``, ``load_models``, ``summarize``, ``show`` and ``publish_pending`` (r2 also
``show_decision_table`` and ``compare_with_r1``; r3 ``show_decision_table``, ``show_a65`` and ``compare_with_r2``).
The command line (``scripts/run_k1_021.py``) calls ``load_config``, ``plan``, ``preflight``, ``prepare_local`` with
``run_phase(state, "G")``, ``rescore_folder``, ``j2_replication_folders`` and ``history_r2_folders``.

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

Drive order and final publication (Codex review of r2, 13/12/2026):
- The run folder's journal goes up only after every other file of the same sync is on Drive (``DriveRun(last=...)``),
  so Drive never holds a COMPLETE line whose files it lacks. New names also skip names Drive already holds, so a file
  a lost runtime sent before its journal line is never overwritten.
- A unit committed once keeps its files: a later journal line naming other files for it is a conflict
  (``read_index``). A resumed session does not score again once the decision is committed.
- Phase G of every session checks that each file the committed journal lines owe is present, and stops before any
  GPU work otherwise; the copy of 020's scores is verified every time and restored from 020's run folder if missing.
- ``prepare`` verifies r1's scores (r2) and needs a CUDA GPU, printing its type, before the run folder is touched.
  r3 checks r2's config, identity and scores the same way, but a missing or different r2 folder is only recorded as
  a missing comparison (card A6.6): the J2/J3 history table is descriptive and never stops or decides r3.
- ``publish_pending`` lists the files the journal owes (not only what this runtime holds), fetches the missing ones,
  hashes them with an immutable snapshot of the journal (never the live journal), confirms every file by the server's
  MD5, then writes a separate receipt; it reports success only when that last upload went through.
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
from . import k1_021_revisions as RV
from . import k1_component_loss as CL
from . import k1_joint_refine_geometry as KG
from . import k1_joint_refine_metrics as KM
from . import k1_joint_refine_run as KR
from . import skeleton_test_run as R
from .manifest import file_sha256, write_once_json

CONFIG = "configs/experiments/EXP-2026-021.json"  # r1, the default revision of every entry point (never changed)
# Card A5.2: the only configs this runner reads, by revision; no other path is accepted.
CONFIGS = {"r1": CONFIG, "r2": "configs/experiments/EXP-2026-021-r2.json",
           "r3": "configs/experiments/EXP-2026-021-r3.json"}
# Registered exact run tags (card A5.2 item 1, A6.6); r1 keeps its prefix rule but may not take a tag registered here.
RUN_TAGS = {"r2": "EXP-2026-021_capacity_r2", "r3": "EXP-2026-021_capacity_r3"}
VERSION = RV.VERSION_R1
PHASES = ("G", "BASE", "CAPACITY")
ALIASES = KR.ALIASES
VARIANTS = CL.VARIANTS  # r1's; a run reads its own with ``variants_of(cfg)``
INDEX = R.INDEX
TAGS = (*KR.TAGS, "ORACLE_DECLARED", *RV.REVISIONS[RV.VERSION_R1]["tags"])  # r1's; a run reads ``tags_of(cfg)``
CODE = (*KR.CODE, "k1_component_loss.py", "k1_021_metrics.py", "k1_021_run.py", "k1_021_revisions.py")
STATES = ("NOT_STARTED", "STARTED", "FAILED", "LOCAL_VERIFIED", "SYNC_PENDING", "REMOTE_VERIFIED")
UNIT_KINDS = ("lock", "parent", "check", "reference", "base", "train", "output", "decision")
COMMITTED = ("COMPLETE", "LOCKED")
LINE_FILES = ("path", "scores", "traces", "descriptive", "diagnostics", "manifest")  # run files a journal line names
LINE_SAME = (*LINE_FILES, "sha256")  # what a repeated line of a committed unit must repeat exactly
RECORD_FILES = ("file", "checkpoint", "traceback", "manifest", "snapshot")  # run files a JSON record names
FIXED_FILES = tuple(f"{name}{tail}" for name in ("config.json", "identity.json", "plan.json")
                    for tail in ("", ".sha256"))  # written once by every new run
StopRun, NotReady, redact = KR.StopRun, KR.NotReady, KR.redact
HEX40, HEX64 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")
BASE_NPZ_KEYS = {"frame", "image_latents", "mask_latents", "patch_start_zyx"}
OUTPUT_KEYS = {"residual", "mask_probs", "refiner_labels", "image", "labels", "affine", "alpha", "edit"}
TRACE_KEYS = {"trace_steps", "trace_timesteps", "trace_residual", "trace_mask_probs"}
OUTPUT_TAILS = (".npz", ".npz.partial", ".json", "_image.nii.gz", "_labels.nii.gz")  # the files of one base or output
EXPERIMENT = "EXP-2026-021"
# Another experiment that reuses this runner's phases, journal, publication and scoring registers an adapter here
# (EXP-2026-025: ``k1_025_run``); a config's ``experiment`` picks it. EXP-2026-021 itself has no adapter and takes the
# code paths below exactly as before. An adapter provides: ``roles(cfg)``, ``spec_of(cfg, variant)``,
# ``code_files(cfg)``, ``validate_run_tag(cfg, run_tag)``, ``build_model(cfg, variant)``,
# ``start_record(cfg, variant, model)``, ``check_starts(cfg, records)``, ``save_checkpoint(path, model, optimizer, *,
# cfg, variant, step, identity)``, ``load_checkpoint(path, *, cfg, variant, device, identity)``,
# ``verify_reload(model, reloaded, meta, *, cfg, variant, step, identity)`` and ``decision_extras(*, cfg, roles, rows,
# decision, rule, rule021)``.
EXPERIMENTS = {}


@dataclass
class Run021(KR.RefineRun):
    """One run's state: 020's fields plus the read-only 020 run, the local-mode flag, the selectors and the files
    that wait for an upload; r2 the read-only r1 run, r3 the read-only r2 run (or why its history is missing)."""

    exp020: object = None
    r1_folder: object = None
    r2_folder: object = None
    r2_missing: object = None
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

    def has(self, relative):
        return (self.local / relative).is_file()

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


R1_PARENT_KEYS = ("backend_sha", "drive_run", "run_tag", "version", "scores_file", "scores_sha256", "device", "role")
R2_PARENT_KEYS = R1_PARENT_KEYS
# Card A6.1 and A6.6: the r2 run whose scores r3's descriptive J2/J3 table reads (read only, never a control); r3's
# config must name exactly this run.
R2_PARENT = {"backend_sha": "6aaab7292f110e1cde5663bfcf89dc0dd891974f",
             "drive_run": ["EXP-2026-021", "EXP-2026-021_capacity_r2"], "run_tag": "EXP-2026-021_capacity_r2",
             "version": RV.VERSION_R2, "scores_file": "scores_session1.json",
             "scores_sha256": "b5baf1ce6e7b0f15c570cce7986fc258e9a7689a6d0272d7bc5d4c785c1b474c",
             "device": "NVIDIA RTX PRO 6000 Blackwell Server Edition"}
# What each revision's config holds besides the shared keys (the runner used to lump every revision after r1 into
# r2's path): its parent runs (r2 reads r1's scores, r3 reads r2's) and its extra variant keys.
PARENTS = {"r1": ("exp020",), "r2": ("exp020", "r1"), "r3": ("exp020", "r2")}
VARIANT_EXTRA = {"r1": (), "r2": ("shell_gradient", "also_against"),
                 "r3": ("shell_gradient", "also_against", "shell_gradient_factor")}


def register_experiment(name, adapter, version=None):
    """Register another experiment's adapter (see ``EXPERIMENTS``); EXP-2026-021 itself is never registered. With
    ``version`` the adapter serves only that config version of the experiment (EXP-2026-025 r2 beside r1's adapter,
    which keeps serving its own version)."""
    if not isinstance(name, str) or not name.startswith("EXP-") or name == EXPERIMENT:
        raise ValueError(f"cannot register {name!r}: another experiment's name only")
    if version is not None and (not isinstance(version, str) or not version):
        raise ValueError("a versioned adapter needs a nonempty version text")
    slot = name if version is None else (name, version)
    if EXPERIMENTS.get(slot, adapter) is not adapter:
        raise ValueError(f"{slot} is already registered with another adapter")
    EXPERIMENTS[slot] = adapter


def adapter_of(cfg):
    """None for EXP-2026-021; the adapter registered for the config's experiment and version, else for its experiment;
    an unknown experiment is refused."""
    name = cfg.get("experiment") if isinstance(cfg, dict) else None
    if name == EXPERIMENT:
        return None
    versioned = (name, cfg.get("version")) if isinstance(cfg, dict) and isinstance(cfg.get("version"), str) else None
    if versioned in EXPERIMENTS:
        return EXPERIMENTS[versioned]
    if name in EXPERIMENTS:
        return EXPERIMENTS[name]
    raise ValueError(f"no runner adapter for experiment {name!r} (import its module first)")


def snapshot_config(snapshot):
    """The experiment config inside a run folder's ``config.json``: its one key besides ``frozen``, named as the
    config's own ``experiment``."""
    keys = [key for key in snapshot if key != "frozen"]
    if len(keys) != 1 or not isinstance(snapshot[keys[0]], dict) or snapshot[keys[0]].get("experiment") != keys[0]:
        raise ValueError("config.json must hold one experiment's config, under its own name, and the frozen parents")
    return snapshot[keys[0]]


def revision_roles(cfg):
    """The revision table of a config (``k1_021_revisions``), read from its version only; another experiment's role
    table comes from its adapter."""
    adapter = adapter_of(cfg)
    return RV.revision_spec(cfg["version"]) if adapter is None else adapter.roles(cfg)


def variants_of(cfg):
    """The variants a run trains, in order: r1's five, r2's six."""
    return revision_roles(cfg)["order"]


def tags_of(cfg):
    """The run's tags: 020's, the oracle declaration and the revision's own."""
    return (*KR.TAGS, "ORACLE_DECLARED", *revision_roles(cfg)["tags"])


def validate_run_tag(cfg, run_tag):
    """020's pattern and prefix rule, then the revision's: r2 takes exactly its registered tag; r1 keeps the prefix
    rule but may not take a tag registered to another revision (card A5.2: no tag matched by its prefix only).
    Another experiment's adapter checks its own tags."""
    adapter = adapter_of(cfg)
    if adapter is not None:
        adapter.validate_run_tag(cfg, run_tag)
        return run_tag
    KR.validate_run_tag(cfg, run_tag)
    revision = revision_roles(cfg)["revision"]
    exact = RUN_TAGS.get(revision)
    if exact is not None and run_tag != exact:
        raise ValueError(f"RUN_TAG of {revision} must be exactly {exact}")
    if exact is None and run_tag in RUN_TAGS.values():
        raise ValueError(f"RUN_TAG {run_tag} is registered to another revision")
    return run_tag


def validate_raw(raw):
    """The 021 file itself: exact keys and types, the revision's variants (one table, ``k1_021_revisions``),
    coefficients, trace steps and gates. A change needs a new version and RUN_TAG."""
    p = []
    if not _keys(p, raw, TOP, "$"):
        raise ValueError(f"The EXP-2026-021 config is malformed: {p}")
    if raw["experiment"] != "EXP-2026-021" or not isinstance(raw["version"], str) or (
            raw["version"] not in RV.REVISIONS) or raw["card"] != "experiments/registry/EXP-2026-021.md":
        raise ValueError(f"The EXP-2026-021 config differs from the card in: experiment, version or card "
                         f"(known versions {sorted(RV.REVISIONS)})")
    roles = RV.revision_spec(raw["version"])
    revision = roles["revision"]
    parents = PARENTS[revision]
    tag, exact = str(raw["run_tag"]), RUN_TAGS.get(roles["revision"])
    if raw["run_prefix"] != "EXP-2026-021_" or not isinstance(raw["run_tag"], str) or not tag.startswith(
            raw["run_prefix"]):
        p.append("run prefix or tag")
    elif exact is not None and tag != exact:
        p.append(f"the run tag of {roles['revision']} is exactly {exact}")
    elif exact is None and tag in RUN_TAGS.values():
        p.append("the run tag is registered to another revision")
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
    if _keys(p, raw["parent"], parents, "$.parent"):
        if "r1" in parents and _keys(p, raw["parent"]["r1"], R1_PARENT_KEYS, "$.parent.r1"):
            r1 = raw["parent"]["r1"]
            if not HEX40.fullmatch(str(r1["backend_sha"])) or not HEX64.fullmatch(str(r1["scores_sha256"])):
                p.append("parent.r1 hashes")
            if (r1["version"] != RV.VERSION_R1 or not isinstance(r1["run_tag"], str)
                    or not r1["run_tag"].startswith(raw["run_prefix"]) or r1["run_tag"] in RUN_TAGS.values()
                    or r1["drive_run"] != ["EXP-2026-021", r1["run_tag"]]):
                p.append("parent.r1 run (an r1 run folder, read only)")
            if not all(isinstance(r1[k], str) and r1[k] for k in ("scores_file", "device", "role")):
                p.append("parent.r1 scores_file, device and role must be nonempty texts")
        if "r2" in parents and _keys(p, raw["parent"]["r2"], R2_PARENT_KEYS, "$.parent.r2"):
            r2 = raw["parent"]["r2"]
            if {k: r2[k] for k in R2_PARENT} != R2_PARENT:
                p.append("parent.r2 must be card A6.1's r2 run (backend, Drive run, tag, version, scores file and "
                         "SHA-256, device), read only")
            if not isinstance(r2["role"], str) or not r2["role"]:
                p.append("parent.r2 role must be a nonempty text")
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
    variant_keys = ("order", "mode", "mask_loss", "image_loss", "candidates", "controls", "selection_order",
                    "comparators", "start") + VARIANT_EXTRA[revision]
    if _keys(p, v, variant_keys, "$.variants"):
        if not isinstance(v["order"], list) or tuple(v["order"]) != roles["order"] or v["mode"] != RV.modes(
                raw["version"]):
            p.append("variants order or mode")
        if (not all(isinstance(v[k], list) for k in ("candidates", "controls", "selection_order"))
                or tuple(v["candidates"]) != roles["candidates"] or tuple(v["controls"]) != roles["controls"]
                or tuple(v["selection_order"]) != roles["candidates"] or v["comparators"] != roles["comparators"]):
            p.append("variant roles")
        if v["mask_loss"] != RV.mask_losses(raw["version"]):
            p.append("variants mask_loss")
        if not isinstance(v["image_loss"], dict) or tuple(v["image_loss"]) != roles["order"] or not all(
                isinstance(text, str) and text for text in v["image_loss"].values()):
            p.append("variants image_loss (one text per variant, in order)")
        elif v["image_loss"] != RV.image_losses(raw["version"]):  # word for word (Codex review of r2)
            p.append("variants image_loss: each variant's text must be the revision table's")
        if revision == "r2" and v["shell_gradient"] != roles["shell_gradient"]:
            p.append("variants shell_gradient: J2 kept and J3 detached, nothing else (card A5.1)")
        if revision == "r2" and v["also_against"] != roles["also_against"]:
            p.append("variants also_against (card A5.2 item 2: J3 against J1 reported)")
        if revision == "r3":
            if v["shell_gradient"] != roles["shell_gradient"]:
                p.append("variants shell_gradient: J2 kept, J3 detached and J4 half, nothing else (card A6.3)")
            if v["also_against"] != roles["also_against"]:
                p.append("variants also_against (card A6.3: J3 against J1 and J4 against J2 reported)")
            p += factor_problems(v["shell_gradient_factor"], roles)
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


def factor_problems(factors, roles):
    """r3 on (card A6.3): the number g of each variant with Lcontrast, exactly the revision table's; each a finite
    number in [0, 1] (never a bool, NaN or Inf) that agrees with the variant's detach flag; no free, extra or missing
    g."""
    expected = roles["shell_gradient_factor"]
    if not isinstance(factors, dict) or set(factors) != set(expected):
        return [f"variants shell_gradient_factor: one g for each of {sorted(expected)}, nothing else"]
    out = []
    for variant in expected:
        g = factors[variant]
        if not _is_number(g):
            out.append(f"variants shell_gradient_factor.{variant} must be a finite number (not a bool)")
            continue
        try:
            CL.shell_factor(RV.VARIANT_TABLE[variant]["detach_shell"], g)
        except (TypeError, ValueError) as error:
            out.append(f"variants shell_gradient_factor.{variant}: {error}")
            continue
        if float(g) != float(expected[variant]):
            out.append(f"variants shell_gradient_factor.{variant} must be {expected[variant]} (card A6.3: no free g)")
    return out


def effective_config(raw, cfg020):
    """The config the run uses: the 021 file with the inherited 020 blocks copied verbatim."""
    cfg = copy.deepcopy(raw)
    for block in raw["inherit"]["blocks"]:
        cfg[block] = copy.deepcopy(cfg020[block])
    cfg["parent"] = {**{k: copy.deepcopy(cfg020["parent"][k]) for k in raw["inherit"]["parent_blocks"]},
                     **copy.deepcopy(raw["parent"])}
    return cfg


def config_path(revision="r1"):
    """The registered config of a revision (``r1``, ``r2`` or ``r3``); any other name is refused (card A5.2: no free
    path)."""
    if not isinstance(revision, str) or revision not in CONFIGS:
        raise ValueError(f"unknown EXP-2026-021 revision {revision!r}: one of {sorted(CONFIGS)}")
    return CONFIGS[revision]


def revision_of_path(repo_root, path):
    """The revision whose registered config ``path`` is (resolved against ``repo_root``); None for any other path."""
    repo, wanted = Path(repo_root).resolve(), Path(path)
    wanted = (wanted if wanted.is_absolute() else Path.cwd() / wanted).resolve()
    return next((revision for revision, relative in CONFIGS.items() if (repo / relative).resolve() == wanted), None)


def load_config(repo_root=".", revision="r1"):
    """The effective 021 config of a revision (r1 by default): the strict file, its version checked against the
    revision, EXP-2026-020's config checked by its LF SHA-256 and its own validator, and the inherited blocks."""
    repo = Path(repo_root)
    relative = config_path(revision)
    raw = validate_raw(strict_json((repo / relative).read_text(encoding="utf-8")))
    if raw["version"] != RV.version_of(revision):
        raise ValueError(f"{relative} states version {raw['version']}, not {revision}'s {RV.version_of(revision)}")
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
    adapter = adapter_of(cfg)
    if adapter is not None:
        return adapter.spec_of(cfg, variant)
    spec = CL.variant_spec(variant, piece_weight=cfg["loss"]["piece_weight"],
                           contrast_weight=cfg["loss"]["contrast_weight"], version=cfg["version"])
    roles = revision_roles(cfg)
    if "shell_gradient_factor" in roles:  # r3 on: the config's g of each variant must be the spec's (card A6.3)
        stated = cfg["variants"].get("shell_gradient_factor")
        problems = ["the config states no shell_gradient_factor"] if stated is None else factor_problems(stated, roles)
        if not problems and spec["shell_gradient"] is not None and float(stated[variant]) != spec["shell_gradient"]:
            problems.append(f"{variant}: the config's g differs from the spec's")
        if problems:
            raise ValueError(f"{variant}: the config and the revision table disagree on the shell gradient: {problems}")
    return spec


def code_files(cfg):
    """The ``rhuh_synthesis`` files a run's identity hashes: ``CODE`` plus the revision's own (r3: the A6.5 module);
    another experiment names its own."""
    adapter = adapter_of(cfg)
    if adapter is not None:
        return tuple(adapter.code_files(cfg))
    return (*CODE, *revision_roles(cfg).get("code", ()))


def planned_keys(cfg):
    """Every unit of the run, in order (handoff §4.6: the locked key set); the variants are the revision's."""
    variants = variants_of(cfg)
    keys = [("lock", "geometry"), ("lock", "inputs021"), ("parent", "exp020_scores"), ("check", "base_source")]
    keys += [("reference", a) for a in ALIASES]
    keys += [("base", KR.base_key(a, s)) for a in ALIASES for s in all_seeds(cfg)]
    keys += [("check", "compose"), ("check", "zero_residual"), ("check", "base_cavity"), ("lock", "compute")]
    keys += [("train", v) for v in variants]
    keys += [("output", output_key(v, a, n, b)) for v in variants for a in ALIASES for n, b in output_pairs(cfg)]
    keys += [("decision", "capacity")]
    return keys


def plan_counts(cfg):
    """The counts derived from the key list (card A5.2 item 3), never typed in."""
    keys, pairs, variants = planned_keys(cfg), output_pairs(cfg), variants_of(cfg)
    if len(set(keys)) != len(keys):
        raise ValueError("the planned keys are not unique")
    primary = [pair for pair in pairs if KR.is_primary(cfg, *pair)]
    outputs = [key for kind, key in keys if kind == "output"]
    return {"planned_units": len(keys), "outputs": len(outputs),
            "primary_outputs": len(variants) * len(ALIASES) * len(primary),
            "traced_outputs": len(variants) * len(ALIASES) * len(primary),
            "rows_with_bases": len(outputs) + sum(kind == "base" for kind, _ in keys),
            "trained_variants": sum(kind == "train" for kind, _ in keys)}


def check_plan_counts(cfg):
    """The derived counts against the revision's expected ones (r1 74/50/30/58/5, r2 85/60/36/68/6, r3
    96/70/42/78/7), only for the card's own pairs and seeds; a toy config with other pairs is not checked."""
    counts, expected = plan_counts(cfg), revision_roles(cfg)["counts"]
    standard = (output_pairs(cfg) == [(11, 11), (22, 22), (33, 33), (44, 44), (11, 44)]
                and all_seeds(cfg) == [11, 22, 33, 44])
    if standard and counts != expected:
        raise ValueError(f"the plan's counts {counts} differ from {revision_roles(cfg)['revision']}'s {expected}")
    return counts


def plan(cfg, identity=None):
    """The plan: planned keys, counts (derived from the keys and checked against the revision), roles and the rules
    for branches that may not run."""
    keys = planned_keys(cfg)
    pairs = output_pairs(cfg)
    variants = variants_of(cfg)
    counts = check_plan_counts(cfg)
    return {"run_tag": cfg["run_tag"], "version": cfg["version"], "cases": list(ALIASES), "variants": list(variants),
            "planned": [f"{kind}|{key}" for kind, key in keys], "planned_units": counts["planned_units"],
            "base_units": len(ALIASES) * len(all_seeds(cfg)), "trained_variants": counts["trained_variants"],
            "updates_per_variant": cfg["training"]["updates"],
            "output_pairs_noise_base": [list(pair) for pair in pairs],
            "outputs": counts["outputs"], "primary_outputs": counts["primary_outputs"],
            "traced_outputs": counts["traced_outputs"], "trace_steps": cfg["trace"]["steps"],
            "rows_with_bases": counts["rows_with_bases"],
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
    identity = {"experiment": cfg["experiment"], "version": cfg["version"], "run_tag": run_tag,
                "config_sha256": R._json_sha(cfg),
                "frozen_sha256": {name: R._json_sha(value) for name, value in sorted(frozen.items())},
                "code_sha256": {f"rhuh_synthesis/{name}": KR.lf_sha256(repo / "rhuh_synthesis" / name)
                                for name in code_files(cfg) if (repo / "rhuh_synthesis" / name).is_file()},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "git_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
                "parents": dict(sorted(parents.items())), "scope": cfg["scope"], "oracle": cfg["oracle"],
                "tags": list(tags_of(cfg)), "mode": "local" if local else "drive"}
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


def journal_lines(path):
    """``[(line number, entry)]`` of a ``completed.jsonl``, read strictly: every line a JSON object with text kind, key
    and status (a broken journal stops a resume instead of being skipped, handoff Q10)."""
    lines = []
    path = Path(path)
    if not path.exists():
        return lines
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{INDEX} line {number} is not JSON ({error.msg}): the journal is broken") from None
        if not isinstance(entry, dict) or not all(isinstance(entry.get(k), str) for k in ("kind", "key", "status")):
            raise ValueError(f"{INDEX} line {number} is not a unit record")
        lines.append((number, entry))
    return lines


def read_index(path, *, units=UNIT_KINDS):
    """``{(kind, key): last line}`` of a ``completed.jsonl`` (``journal_lines``). For the kinds in ``units`` (this
    run's own journal; a parent run's journal is read with ``units=()``) a committed unit stays committed (Codex review
    of r2): a later line of it must repeat that commit exactly (status and the files it names, ``LINE_SAME``); a
    commit naming other files, or a STARTED or FAILED line after the commit, is a conflict and stops the reading.
    Before its commit a unit may be retried freely (STARTED, FAILED, STARTED, COMPLETE)."""
    index, committed = {}, {}
    for number, entry in journal_lines(path):
        key = (entry["kind"], entry["key"])
        if entry["kind"] in units and key in committed:
            first, line = committed[key]
            if entry["status"] != first["status"] or any(entry.get(f) != first.get(f) for f in LINE_SAME):
                raise ValueError(f"{INDEX} line {number}: {entry['kind']}|{entry['key']} was committed on line {line} "
                                 f"and is recorded again ({entry['status']}) with other files or status: the journal "
                                 "conflicts")
            continue
        if entry["kind"] in units and entry["status"] in COMMITTED:
            committed[key] = (entry, number)
        index[key] = entry
    return index


def _run_relative(name):
    """A plain run-relative POSIX path (no root, drive, backslash or ``..``)."""
    if not isinstance(name, str) or not name or "\\" in name or name.startswith("/") or ":" in name:
        return False
    return ".." not in Path(name).parts


def line_files(entry):
    """The run files one journal line names itself (a file is always written before its line)."""
    return [entry[f] for f in LINE_FILES if _run_relative(entry.get(f))]


def record_files(record):
    """The run files a unit's JSON record names: an output's or a base's arrays and NIfTI pair, a variant's
    checkpoint, a failed phase's traceback, a receipt's manifest and snapshot, the geometry lock's per-case files."""
    if not isinstance(record, dict):
        return []
    names = [record[f] for f in RECORD_FILES if _run_relative(record.get(f))]
    if isinstance(record.get("nifti"), list):
        names += [n for n in record["nifti"] if _run_relative(n)]
    if isinstance(record.get("cases"), dict):
        for case in record["cases"].values():
            if isinstance(case, dict):
                names += [case[f] for f in ("npz", "record") if _run_relative(case.get(f))]
    return names


def owed_files(state, *, committed_only=False):
    """``(owed, unreadable)`` (Codex review of r2: the list comes from the journal, not from what this runtime holds).
    ``owed`` maps every run file the journal owes to the line that owes it: the run's config, identity and plan with
    their SHA-256 sidecars; the files each journal line names; the files each line's JSON record names. A record this
    runtime lacks is fetched (from Drive, MD5 checked). ``unreadable`` maps a record that is present but cannot be
    read to the reason. ``committed_only`` keeps the committed lines (COMPLETE, LOCKED, CONFIRMED) only."""
    owed = {name: "run" for name in FIXED_FILES}
    unreadable = {}
    for _, entry in journal_lines(state.output / INDEX):
        if committed_only and entry["status"] not in (*COMMITTED, "CONFIRMED"):
            continue
        owner = f"{entry['kind']}|{entry['key']}"
        for name in line_files(entry):
            owed.setdefault(name, owner)
        record = entry.get("path")
        if not _run_relative(record) or not record.endswith(".json") or entry["kind"] == "parent":
            continue
        try:
            text = Path(R._local(state, record)).read_text(encoding="utf-8")
        except FileNotFoundError:
            continue  # the record itself is owed and missing: the caller finds it absent
        try:
            names = record_files(json.loads(text))
        except ValueError as error:
            unreadable[record] = redact(f"{type(error).__name__}: {error}")[:200]
            continue
        for name in names:
            owed.setdefault(name, owner)
    return owed, unreadable


def _present(state, name):
    """Is a run file here or on Drive (the local mode: here only)?"""
    if (state.output / name).is_file():
        return True
    has = getattr(state.drive, "has", None)
    return bool(has and has(name))


def verify_committed(state):
    """Phase G of every session, before any GPU work (Codex review of r2): every file the journal's committed lines
    owe is here or on Drive. A resumed runtime starts empty and trusts the journal it fetched, so a missing file stops
    the run (BLOCKED) instead of failing later on the GPU. The run's copy of 020's scores is left to
    ``ensure_exp020_scores``, which can restore it."""
    owed, unreadable = owed_files(state, committed_only=True)
    missing = sorted(name for name, owner in owed.items() if owner != "parent|exp020_scores"
                     and not _present(state, name))
    if missing or unreadable:
        first = (missing + sorted(unreadable))[:3]
        raise StopRun(f"G: {len(missing)} file(s) the journal records as committed are missing and {len(unreadable)} "
                      f"record(s) cannot be read (first {first}): the journal cannot be trusted; keep this run folder "
                      "as it is and report it (no GPU work ran): another run needs a new RUN_TAG, for r2 a newly "
                      "registered one (the researcher's decision)")
    return len(owed)


def _unique(state, relative):
    """``R._unique`` (``relative``, else ``_2``, ``_3``... before the suffix) that also skips the names Drive already
    holds (Codex review of r2): a file a lost runtime sent before its journal line is never overwritten."""
    path = Path(relative)
    candidate, number = path, 1
    while (state.output / candidate).exists() or _on_drive(state, candidate.as_posix()):
        number += 1
        candidate = path.with_name(f"{path.stem}_{number}{path.suffix}")
    return candidate.as_posix()


def _free_stem(state, stem, tails):
    """The first of ``stem``, ``stem_2``, ``stem_3``... for which no ``stem + tail`` exists here or on Drive."""
    candidate, number = stem, 1
    while any((state.output / f"{candidate}{tail}").exists() or _on_drive(state, f"{candidate}{tail}")
              for tail in tails):
        number += 1
        candidate = f"{stem}_{number}"
    return candidate


def _failure(state, phase, error):
    """``R._failure`` (the traceback of a failed phase) under a name ``_unique`` picks, so a traceback a lost runtime
    of the same session number sent never gets overwritten on Drive."""
    import traceback

    path = state.output / _unique(state, f"failures/{phase}_session{state.session}.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(traceback.format_exception(type(error), error, error.__traceback__)), encoding="utf-8")
    return path


def _on_drive(state, name):
    """Does Drive hold ``name`` (the local mode: no Drive)? A Drive error reads as absent: naming never fails a unit."""
    has = getattr(state.drive, "has", None)
    if has is None or isinstance(state.drive, LocalStore):
        return False
    try:
        return bool(has(name))
    except Exception:  # noqa: BLE001 - only the protection of an orphan name is lost, never a committed file
        return False


def new_state(*, cfg, frozen, run_tag, output, drive, repo, data_root, k1_record, k1_drive, exp020, grid,
              resume=False, say=print, hardware=None, local=False, r1_folder=None, r2_folder=None, r2_missing=None):
    """The run state with its identity, plan, index and session file. A new run refuses an output with files; a
    resumed one fetches the identity and index and refuses another identity (another revision, config, tag or code)."""
    validate_run_tag(cfg, run_tag)
    output = Path(output).resolve()
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("RUN_TAG already has local results: keep them, choose a new RUN_TAG or resume")
    output.mkdir(parents=True, exist_ok=True)
    identity = build_identity(cfg, frozen, run_tag, repo, parent_hashes(cfg), local=local)
    state = Run021(cfg=cfg, frozen=frozen, run_tag=run_tag, output=output, drive=drive, repo=Path(repo),
                   identity=identity, data_root=Path(data_root), k1_record=k1_record, k1_drive=k1_drive,
                   grid=dict(grid), say=say, resumed=bool(resume), hardware=dict(hardware or {}), exp020=exp020,
                   local=bool(local), r1_folder=r1_folder, r2_folder=r2_folder, r2_missing=r2_missing)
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
        # The SHA-256 sidecars go out with their files (FIXED_FILES owes them): a runtime lost before the first full
        # sync would otherwise leave them nowhere, and publish_pending could never confirm the run.
        for name, value in (("config.json", {cfg["experiment"]: cfg, "frozen": frozen}), ("identity.json", identity),
                            ("plan.json", plan(cfg, identity))):
            path = write_once_json(output / name, value)[0]
            files += [path, path.with_name(f"{path.name}.sha256")]
    session = {"session": state.session, "resumed": state.resumed, "hardware": state.hardware, "mode": identity["mode"],
               "environment": KR.environment(), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    relative = _unique(state, f"sessions/session_{state.session}.json")
    files.append(R._write_json(state, relative, session))
    R._done(state, "session", state.session, relative, "COMPLETE")
    publish(state, files)
    say(f"Session {state.session} of {run_tag}" + (" (resumed: verified units are kept)" if resume else "")
        + (" — LOCAL mode, no Drive" if local else ""))
    if resume:
        say(resume_text(state))
    return state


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


def config_for(repo_root, revision="r1", config=None):
    """The run's effective config: a registered EXP-2026-021 revision's (``load_config``), or another experiment's
    config already loaded and checked by its own module (``config``; its adapter must be registered). An
    EXP-2026-021 config is never passed in: it is always read from its registered revision file."""
    if config is None:
        return load_config(repo_root, revision)
    if revision != "r1":
        raise ValueError("give a revision of EXP-2026-021 or another experiment's loaded config, not both")
    if not isinstance(config, dict) or adapter_of(config) is None:
        raise ValueError("an EXP-2026-021 config is read from its registered revision, never passed in")
    return config


def prepare(*, api, repo_root, run_tag, resume=False, drive_rhuh="/content/drive/MyDrive/RHUH-GBM",
            local_root="/content/k1_021", say=print, revision="r1", config=None):
    """Colab: K1's record and EXP-2026-020's run folder read only (r2 also r1's run folder, for the descriptive J2
    table), then the new run folder (a real Drive write first), config, identity and plan. Nothing is loaded on the
    GPU here. ``revision`` picks the registered config (r1 by default); another experiment passes its own loaded
    ``config`` instead (``config_for``)."""
    from .drive_api import DriveInventory, DriveRun

    repo = Path(repo_root).resolve()
    cfg = config_for(repo, revision, config)
    frozen = R.load_frozen(repo, cfg)
    validate_run_tag(cfg, run_tag)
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
    r1_folder = None
    if "r1" in parent:
        say("Parent (read only): EXP-2026-021 r1's run folder (its scores, for the descriptive J2 table only)")
        r1_folder = DriveRun.open(api, base, tuple(parent["r1"]["drive_run"]), local_root / "_r1_read_only",
                                  expect_in_base=expect, inventory=inventory)
        r1_scores(cfg, r1_folder.fetch)  # Codex review of r2: checked before the run folder is touched
        say("  r1's scores match the SHA-256 the r2 config pins")
    r2_folder, r2_missing = None, None
    if "r2" in parent:  # card A6.6: a missing or wrong r2 history never blocks r3; the table is then not made
        say("Parent (read only): EXP-2026-021 r2's run folder (its scores, for the descriptive J2/J3 table only)")
        try:
            r2_folder = DriveRun.open(api, base, tuple(parent["r2"]["drive_run"]), local_root / "_r2_read_only",
                                      expect_in_base=expect, inventory=inventory)
            r2_scores(cfg, r2_folder.fetch)
            say("  r2's scores match the SHA-256, tag, version and backend the r3 config pins")
        except Exception as error:  # noqa: BLE001 - descriptive only: recorded as a missing comparison
            r2_folder, r2_missing = None, redact(f"{type(error).__name__}: {error}")[:300]
            say(f"  MISSING_COMPARISON: r2's scores cannot be used ({r2_missing}); the run goes on without the "
                "J2/J3 history table (never part of the decision)")
    hardware = check_gpu(cfg, say)  # Codex review of r2: a CUDA GPU and its type, before the run folder
    data_root = Path(drive_rhuh) / "synthesis" / "EXP-2026-001"
    if not (data_root / "split" / "split.json").is_file():
        raise FileNotFoundError("The RHUH EXP-2026-001 folder is not reachable through the mount")
    drive = DriveRun.open(api, base, (*cfg["output"]["drive_run"], run_tag), local_root / run_tag,
                          expect_in_base=expect, create=not resume, inventory=inventory, last=(INDEX,))
    drive.preflight()  # a real write, update, read and removal on Drive before any GPU time
    representation = frozen["EXP-2026-001"]["representation"]
    return new_state(cfg=cfg, frozen=frozen, run_tag=run_tag, output=local_root / run_tag, drive=drive, repo=repo,
                     data_root=data_root, k1_record=k1_record, k1_drive=k1, exp020=exp020,
                     grid={"crop_mm": representation["crop_mm"], "out_px": representation["out_px"]},
                     resume=resume, say=say, hardware=hardware, r1_folder=r1_folder, r2_folder=r2_folder,
                     r2_missing=r2_missing)


def check_gpu(cfg, say=print):
    """Before a Colab run folder is created or resumed (Codex review of r2): a CUDA GPU must be present; its type is
    printed next to the type the parent runs used (the nearest parent's: r2's for r3, r1's for r2, 020's for r1 and
    for another experiment without those parents). Another type is allowed and recorded (r1's drift rule, kept): the
    compute lock marks it and the decision reads CROSS_DEVICE."""
    hardware = R.gpu_information()
    if not hardware.get("cuda") or hardware.get("device") in (None, "cpu"):
        raise RuntimeError("No CUDA GPU in this runtime: the run folder is not created or resumed (choose a GPU)")
    expected = next(cfg["parent"][name] for name in ("r2", "r1", "exp020") if name in cfg["parent"])["device"]
    same = hardware["device"] == expected
    say(f"GPU: {hardware['device']}; the parent runs used {expected}" + (
        " (same type)" if same else " — another type: recorded, the decision will read CROSS_DEVICE"))
    return {**hardware, "same_device_as_parent": same}


def prepare_local(*, repo_root, run_tag, data_root, k1_record_path, output_root, resume=False, exp020_root=None,
                  say=print, revision="r1", r1_root=None, config=None, r2_root=None):
    """The declared local mode for phase G on a machine holding the data: no Drive, LOCAL_VERIFIED only. Without
    ``exp020_root`` (a local copy of 020's run folder with its lock) the comparison with 020's geometry lock is
    NOT_CHECKED_LOCAL; the Colab run always makes it. ``config``: another experiment's loaded config
    (``config_for``). r3: ``r2_root``, a local copy of r2's run folder for the history table (checked; never
    blocking)."""
    repo = Path(repo_root).resolve()
    cfg = config_for(repo, revision, config)
    frozen = R.load_frozen(repo, cfg)
    validate_run_tag(cfg, run_tag)
    k1_record = _k1_record(k1_record_path, cfg["parent"])
    data_root = Path(data_root)
    if not (data_root / "split" / "split.json").is_file():
        raise FileNotFoundError("data_root must be the RHUH EXP-2026-001 folder (split/split.json)")
    output = Path(output_root).resolve() / run_tag
    representation = frozen["EXP-2026-001"]["representation"]
    r2_folder, r2_missing = None, None
    if "r2" in cfg["parent"]:
        r2_folder, r2_missing = _open_r2_local(cfg, r2_root)
    return new_state(cfg=cfg, frozen=frozen, run_tag=run_tag, output=output, drive=LocalStore(output), repo=repo,
                     data_root=data_root, k1_record=k1_record, k1_drive=None,
                     exp020=None if exp020_root is None else LocalFolder(exp020_root),
                     grid={"crop_mm": representation["crop_mm"], "out_px": representation["out_px"]},
                     resume=resume, say=say, hardware={"device": "cpu", "total_gib": None}, local=True,
                     r1_folder=None if r1_root is None else LocalFolder(r1_root), r2_folder=r2_folder,
                     r2_missing=r2_missing)


def _open_r2_local(cfg, r2_root):
    """``(folder, None)`` for a local copy of r2's run folder whose scores ``r2_scores`` accepts, else ``(None,
    why)``: the history table is then missing (card A6.6), never a stop."""
    if r2_root is None:
        return None, "no local copy of r2's run folder was given"
    folder = LocalFolder(r2_root)
    try:
        r2_scores(cfg, folder.fetch)
    except Exception as error:  # noqa: BLE001 - descriptive only: recorded as a missing comparison
        return None, redact(f"{type(error).__name__}: {error}")[:300]
    return folder, None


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
        trace = _failure(state, phase, error)
        trace.write_text(redact(trace.read_text(encoding="utf-8")), encoding="utf-8")
        message = redact(f"{type(error).__name__}: {error}")
        state.blocked = state.blocked or f"{phase} failed: {message[:300]}"
        status = {"phase": phase, "status": "FAILED", "error": message[:600], "traceback": R._rel(state, trace),
                  "seconds": time.perf_counter() - began, "options": options}
        relative = _unique(state, f"phases/{phase}_session{state.session}.json")
        path = R._write_json(state, relative, status)
        R._done(state, "phase", phase, relative, "FAILED", error=message[:300])
        publish(state, [trace, path])
        state.say(f"{phase}: FAILED ({message[:200]}); traceback {R._rel(state, trace)}")
        return None
    status_name = (result or {}).get("status", "COMPLETE")
    status = {"phase": phase, "status": status_name, "seconds": time.perf_counter() - began, "options": options}
    relative = _unique(state, f"phases/{phase}_session{state.session}.json")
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
        index = read_index(state.exp020.fetch(INDEX), units=())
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
    with 020; all before any GPU work. Every session first checks that the committed units' files are present
    (``verify_committed``) and, once the inputs check, that the copy of 020's scores is (``ensure_exp020_scores``)."""
    verify_committed(state)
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
    if R._complete(state, "lock", "inputs021"):
        lock = _entry_json(state, "lock", "inputs021")
        if (lock["status"], lock["selectors"], lock["geometry_arrays_sha256"]) != (
                status, json.loads(json.dumps(selector_records)), record["geometry_arrays_sha256"]):
            state.cases.clear()
            raise StopRun("G: the 021 inputs rebuilt in this session differ from the lock (BLOCKED_INPUT_DRIFT)")
    else:
        relative = _unique(state, "checks/inputs021.json")
        path = R._write_json(state, relative, record)
        R._done(state, "lock", "inputs021", relative, "LOCKED", inputs_status=status)
        publish(state, [path])
    if problems:
        state.cases.clear()
        raise StopRun("BLOCKED_INPUT_DRIFT: " + "; ".join(problems))
    ensure_exp020_scores(state, comparison)  # every session, whatever the input lock (Codex review of r2)
    state.selectors = arrays
    for alias in ALIASES:
        rec = selector_records[alias]
        state.say(f"G {alias}: CE pieces {rec['ce_pieces']} ({rec['ce_piece_voxels']} voxels), contrast pieces "
                  f"{rec['contrast_pieces']} (shells {rec['contrast_shell_voxels']} voxels, all in the valid core)")
    state.say(f"G: the card's inputs match; 020 comparison {comparison['status']}")
    return {"status": "COMPLETE", "inputs": result["inputs"], "records": records, "selectors": selector_records,
            "exp020": comparison["status"]}


def ensure_exp020_scores(state, comparison):
    """Phase G of every session (Codex review of r2): the run's copy of 020's scores (the drift control) is present
    with the pinned SHA-256, independently of the input lock. A copy the journal records but neither this runtime nor
    Drive holds is copied again from 020's run folder under its recorded name (the same bytes, checked) and the
    restoration is recorded; a copy with other bytes stops the run; no recorded copy gets a new one. Without a checked
    020 folder to copy from the run stops before any GPU work, except in the declared local mode without one
    (NOT_CHECKED_LOCAL, no copy, as before)."""
    pinned = state.cfg["parent"]["exp020"]["scores_sha256"]
    entry = state.completed.get(("parent", "exp020_scores"))

    def source():
        if comparison.get("status") != "CHECKED" or comparison.get("scores") is None:
            raise StopRun(f"G: the copy of 020's scores cannot be made: 020's run folder is {comparison.get('status')}")
        return comparison["scores"]

    def copy_to(relative):
        target = state.output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source(), target)
        if file_sha256(target) != pinned:
            target.unlink()
            raise StopRun("G: 020's scores differ from the pinned SHA-256")
        return target

    if entry is not None and entry["status"] in COMMITTED:
        if entry.get("sha256") != pinned:
            raise StopRun("G: the journal's copy of 020's scores names another SHA-256 than the config pins")
        try:
            present = Path(R._local(state, entry["path"]))
        except FileNotFoundError:
            present = None
        if present is not None:
            if file_sha256(present) != pinned:
                raise StopRun("G: the run's copy of 020's scores differs from the pinned SHA-256")
            return {"status": "VERIFIED", "path": entry["path"]}
        target = copy_to(entry["path"])
        relative = _unique(state, f"checks/exp020_scores_restored_session{state.session}.json")
        note = R._write_json(state, relative, {"restored": entry["path"], "sha256": pinned, "session": state.session,
                                               "source": state.cfg["parent"]["exp020"]["scores_file"]})
        R._done(state, "check", f"exp020_scores_restored_session{state.session}", relative, "COMPLETE", sha256=pinned)
        publish(state, [target, note])
        state.say("G: the copy of 020's scores was missing and was restored from 020's run folder (same SHA-256)")
        return {"status": "RESTORED", "path": entry["path"]}
    if comparison.get("status") == "NOT_CHECKED_LOCAL":
        return {"status": "NOT_CHECKED_LOCAL"}
    relative = _unique(state, f"parents/exp020_scores_session{state.session}.json")
    target = copy_to(relative)
    R._done(state, "parent", "exp020_scores", relative, "COMPLETE", sha256=pinned)
    publish(state, [target])
    return {"status": "COPIED", "path": relative}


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
        index = read_index(state.exp020.fetch(INDEX), units=())  # 020's journal: its own runner's rules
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
    relative = _unique(state, "checks/base_source.json")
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
            stem = _free_stem(state, f"base/{alias}_s{int(seed)}_from020", OUTPUT_TAILS)
            stack = f"{stem}.npz"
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
        relative = _unique(state, f"references/{alias}_round_trip_from020.npz")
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
    relative = _unique(state, "checks/compose.json")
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
    fig.suptitle(f"{state.cfg['experiment']}: K1 base (generated), f window {window}; white F, yellow K_oracle",
                 fontsize=10)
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
        relative = _unique(state, "checks/compute.json")
        path = R._write_json(state, relative, record)
        R._done(state, "lock", "compute", relative, "LOCKED", device=flags["device"])
        publish(state, [path])
    else:
        locked = _entry_json(state, "lock", "compute")["flags"]
        if {k: v for k, v in locked.items()} != flags:
            relative = _unique(state, f"checks/compute_session{state.session}.json")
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
    adapter = adapter_of(cfg)
    spec = spec_of(cfg, variant)
    earlier = [_entry_json(state, "train", v) for v in variants_of(cfg) if R._complete(state, "train", v)]
    R._done(state, "train", variant, None, "STARTED")
    if adapter is None:
        model = build_refiner(cfg["refiner"]["width"], seed=t["seed"]).to(device)
        start = state_sha256(model)
        if earlier and any(e["start_sha256"] != start for e in earlier):
            raise StopRun(f"{variant}: the initial weights differ from the variants already trained")
        start_record = {}
    else:  # another experiment: its own model families and start rules (EXP-2026-025: a hash per family)
        model = adapter.build_model(cfg, variant).to(device)
        start_record = dict(adapter.start_record(cfg, variant, model))
        start = start_record.pop("start_sha256")
        problems = adapter.check_starts(cfg, [*earlier, {"variant": variant, "start_sha256": start, **start_record}])
        if problems:
            raise StopRun(f"{variant}: " + "; ".join(problems))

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
    checkpoint = _unique(state, f"checkpoints/{variant}_update{int(t['updates']):06d}.pt")
    if adapter is None:
        digest = save_checkpoint(state.output / checkpoint, model, optimizer, step=t["updates"], arm=variant,
                                 identity=state.identity["identity_sha256"])
        reloaded, meta = load_checkpoint(state.output / checkpoint, width=cfg["refiner"]["width"], device=device)
        if (not same_weights(model, reloaded) or meta["step"] != t["updates"] or meta["arm"] != variant
                or meta["identity"] != state.identity["identity_sha256"]):
            raise StopRun(f"{variant}: the checkpoint reload differs from the trained weights or the run's identity")
    else:
        digest = adapter.save_checkpoint(state.output / checkpoint, model, optimizer, cfg=cfg, variant=variant,
                                         step=t["updates"], identity=state.identity["identity_sha256"])
        reloaded, meta = adapter.load_checkpoint(state.output / checkpoint, cfg=cfg, variant=variant, device=device,
                                                 identity=state.identity["identity_sha256"])
        problems = adapter.verify_reload(model, reloaded, meta, cfg=cfg, variant=variant, step=t["updates"],
                                         identity=state.identity["identity_sha256"])
        if problems or not same_weights(model, reloaded):
            raise StopRun(f"{variant}: the checkpoint reload differs from the trained model: {problems or 'weights'}")
    record = {"variant": variant, "mode": spec["mode"], "spec": spec, "updates": int(t["updates"]),
              "seconds": seconds, "parameters": parameter_count(model), "start_sha256": start, **start_record,
              "final_sha256": state_sha256(model), "draw_sha256": draws, "checkpoint": checkpoint,
              "checkpoint_sha256": digest, "reload_exact": True, "log": rows, "device": device,
              "compute_flags": flags, "draws": t["draws"], "session": state.session,
              "resume_rule": "no mid-training checkpoint: an interrupted variant is replayed from the start (C21-11)"}
    relative = _unique(state, f"train/{variant}.json")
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
    stem = _free_stem(state, f"outputs/{variant}/{alias}_n{int(noise)}_b{int(base_seed)}_session{state.session}",
                      OUTPUT_TAILS)
    stack = f"{stem}.npz"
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


def load_trained(state, variant, device):
    """A trained variant's checkpoint for sampling, after checking it is this run's (card A5.2 item 4: never a
    checkpoint of another revision or run): the file's SHA-256 is the recorded one and the checkpoint names this
    variant, its update count and this run's identity."""
    from .k1_joint_refine_model import load_checkpoint

    trained = _entry_json(state, "train", variant)
    path = R._local(state, trained["checkpoint"])
    if file_sha256(path) != trained["checkpoint_sha256"]:
        raise StopRun(f"{variant}: the checkpoint file differs from its recorded SHA-256")
    adapter = adapter_of(state.cfg)
    if adapter is not None:  # its metadata (architecture, query, version, arm, identity...) is checked before loading
        model, meta = adapter.load_checkpoint(path, cfg=state.cfg, variant=variant, device=device,
                                              identity=state.identity["identity_sha256"])
    else:
        model, meta = load_checkpoint(path, width=state.cfg["refiner"]["width"], device=device)
    if (meta["arm"] != variant or meta["step"] != state.cfg["training"]["updates"]
            or meta["identity"] != state.identity["identity_sha256"]):
        raise StopRun(f"{variant}: the checkpoint belongs to another variant, budget or run identity")
    return trained, model


def phase_capacity(state):
    """Train the revision's variants (r1: R0, J0, R1, J1, J2; r2: and J3) from the same start, draws, lock and budget,
    sample every case at every (noise, base) pair, then score from the saved files and decide."""
    import torch

    from .joint_pixel3d import cosine_schedule

    _require_inputs(state)
    cfg = state.cfg
    if R._complete(state, "decision", "capacity"):  # a unit committed once keeps its files (Codex review of r2)
        decision = _entry_json(state, "decision", "capacity")
        session = state.completed[("decision", "capacity")]["session"]
        state.say(f"CAPACITY: the decision was committed in session {session} ({decision.get('decision')}); a later "
                  "session does not score again (CPU: --rescore)")
        return {"status": "COMPLETE", "decision": decision}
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
    early_last = (revision_roles(cfg).get("early_drift") or (None,))[-1]
    stopped = None
    for variant in variants_of(cfg):
        if not R._complete(state, "train", variant):
            try:
                train_one(state, variant, batch_of, device, flags)
            except Exception as error:
                _mark_failed(state, "train", variant, None, redact(f"{type(error).__name__}: {error}")[:300])
                raise
        trained, model = load_trained(state, variant, device)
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
                    relative = _unique(state, f"outputs/{variant}/{alias}_n{int(noise)}_b{int(base_seed)}_failed.json")
                    path = R._write_json(state, relative, {"key": key, "role": "descriptive", "status": "FAILED",
                                                           "error": message, "session": state.session})
                    _mark_failed(state, "output", key, relative, message)
                    publish(state, [path])
                    state.say(f"  descriptive {key}: FAILED ({message}); the decision does not use it")
        _say_after_commit(state, "variant", variant, f"{variant}: outputs complete")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        if variant == early_last:  # card 025 §9.3 item 2: before the next arm, also on every resume
            stopped = _early_check(state)
            if stopped is not None:
                break
    result = score_folder(state.output, fetch=lambda relative: R._local(state, relative))
    names = {"scores": f"scores_session{state.session}.json", "traces": f"traces_session{state.session}.json",
             "descriptive": f"descriptive_session{state.session}.json",
             "decision": f"decision_session{state.session}.json"}
    if "diagnostics" in result:  # r2 (card A5.3)
        names["diagnostics"] = f"diagnostics_session{state.session}.json"
    written = {name: _unique(state, relative) for name, relative in names.items()}
    paths = [R._write_json(state, written["scores"], result["rows"]),
             R._write_json(state, written["traces"], result["traces"]),
             R._write_json(state, written["descriptive"], result["descriptive"]),
             R._write_json(state, written["decision"], result["decision"])]
    extra = {}
    if "diagnostics" in result:
        paths.append(R._write_json(state, written["diagnostics"], result["diagnostics"]))
        extra["diagnostics"] = written["diagnostics"]
    R._done(state, "decision", "capacity", written["decision"], "COMPLETE", decision=result["decision"]["decision"],
            scores=written["scores"], traces=written["traces"], descriptive=written["descriptive"], **extra)
    paths += write_output_figures(state, result)
    publish(state, paths)
    state.summary = result
    _say_after_commit(state, "decision", "capacity", lambda: (
        f"Decision: {result['decision']['decision']}; selection {result['decision'].get('selection')}; "
        f"drift {(result['decision'].get('drift') or {}).get('status')}; next: {result['decision'].get('next')}"
        + ("" if stopped is None else f"; stopped early ({stopped['cause']}): "
           f"{stopped['keys']['done']}/{stopped['keys']['planned']} keys done, {stopped['keys']['not_run']} not run")))
    return {"status": "COMPLETE", "decision": result["decision"], "stopped_early": stopped is not None}


def _early_check(state):
    """Card 025 §9.3 item 2 inside phase CAPACITY: run ``early_drift`` on the run's local files, record it once per
    session (an unplanned ``check`` unit, published) and return it when it blocks (the phase then scores and commits
    the BLOCKED decision and stops), else None. A second call in the same session must give the same status."""
    early = early_drift(state.output, fetch=lambda relative: R._local(state, relative))
    early["keys"] = early_keys(state.cfg, state.completed)
    key = f"early_drift_session{state.session}"
    if R._complete(state, "check", key):
        stored = _entry_json(state, "check", key)
        if stored.get("status") != early["status"] or stored.get("cause") != early["cause"]:
            raise StopRun(f"CAPACITY: the early drift check changed within session {state.session} "
                          f"({stored.get('status')} -> {early['status']})")
    else:
        relative = _unique(state, f"checks/{key}.json")
        path = R._write_json(state, relative, {**early, "session": state.session})
        R._done(state, "check", key, relative, "COMPLETE", early_status=early["status"], cause=early["cause"])
        publish(state, [path])
    if early["status"] == "PASS":
        state.say(f"CAPACITY: early drift check after {'/'.join(early['variants'])}: PASS (A0.5 NO_DRIFT against "
                  "EXP-2026-020); training goes on")
        return None
    if early["status"] == "DIAGNOSTIC_ONLY":
        state.say("CAPACITY: J0 differs from EXP-2026-020. Completing all arms for diagnostics only. "
                  "Architecture selection stays BLOCKED.")
        for flip in early["drift"]["flips"]:
            state.say(f"  {flip}")
        return None
    state.say(f"CAPACITY: early drift check after {'/'.join(early['variants'])}: {early['cause']} - "
              f"{early_reason(early)[:300]}; the run stops here: the decision is committed BLOCKED, nothing more is "
              "trained (card §9.3 item 2)")
    return early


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


def score_folder(root, *, fetch=None, only=None):
    """Every reading, trace reading and the decision of a run folder from its saved files only (the phase and the CPU
    rescoring call this same function). Descriptive outputs are scored with their own status and never decide.

    ``only`` (a tuple of variants; ``early_drift`` uses it) scores those variants' trains and outputs with the same
    code and returns ``{"rows", "problems", "rows020", "cache_reused", "devices", "source"}`` without a decision (no
    A6.5 tables). A role table with ``early_drift`` (EXP-2026-025 r2, card §9.3 item 2) adds that check to the
    decision: a failed early check blocks the decision with its cause first."""
    root = Path(root)
    fetch = fetch or (lambda relative: root / relative)
    cfg = snapshot_config(_json_at(fetch, "config.json"))
    roles = revision_roles(cfg)  # the run's own revision, from its snapshot (card A5.2 item 4)
    adapter = adapter_of(cfg)
    variants, features, diagnosed = roles["order"], RV.features(roles), RV.diagnostics_of(roles)
    if only is not None:
        unknown = sorted(set(only) - set(variants))
        if unknown:
            raise ValueError(f"score_folder(only=...): {unknown} are not variants of this run")
        variants = tuple(v for v in variants if v in only)
    rule, rule021 = cfg["evaluation"], cfg["evaluation_021"]
    index = read_index(fetch(INDEX))

    def complete(kind, key):
        return index.get((kind, str(key)), {}).get("status") in ("COMPLETE", "LOCKED")

    def stop(**reason):
        out = {"rows": [], "traces": {}, "descriptive": {},
               "decision": KM21.run_reading([], None, rule, rule021, roles=roles, **reason)}
        if "diagnostics" in features:
            out["diagnostics"] = {"status": "NOT_SCORED", "reason": next(iter(reason.values()))}
        return out

    if not complete("lock", "geometry"):
        return stop(blocked="phase G has no lock")
    lock = _json_at(fetch, index[("lock", "geometry")]["path"])
    if lock["inputs"]["status"] != "READY":
        return stop(inconclusive="; ".join(lock["inputs"]["reasons"]))
    if not complete("lock", "inputs021"):
        return stop(blocked="the 021 input checks are missing")
    inputs = _json_at(fetch, index[("lock", "inputs021")]["path"])
    if inputs["status"] != "READY":
        return stop(blocked="BLOCKED_INPUT_DRIFT: " + "; ".join(inputs["problems"]))
    problems = []
    for kind, key in (("check", "compose"), ("check", "zero_residual"), ("check", "base_cavity"),
                      ("check", "base_source"), *[("train", v) for v in variants]):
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
    trained = {v: _json_at(fetch, index[("train", v)]["path"]) for v in variants if complete("train", v)}
    starts = {t["start_sha256"] for t in trained.values()}
    draws = {t["draw_sha256"] for t in trained.values()}
    if adapter is None and (len(starts) > 1 or len(draws) > 1):
        problems.append("the variants differ in initial weights or draws")
    if adapter is not None:  # one draw stream for every arm; the starts by the experiment's own rule
        if len(draws) > 1:
            problems.append("the variants differ in draws")
        problems += list(adapter.check_starts(cfg, list(trained.values())))
    if "spec_check" in features:  # card A5.2 item 4 and A5.4.3: each variant trained with its revision's spec
        for variant, record in trained.items():
            if record.get("spec") != _plain(spec_of(cfg, variant)):
                problems.append(f"train {variant}: trained with another spec than {roles['revision']}'s (mode, "
                                "weights or shell gradient)")
            if not record.get("log"):
                problems.append(f"train {variant}: its training log is missing")
    devices = sorted({t["compute_flags"]["device"] for t in trained.values()})
    rows, traces, descriptive = [], {}, {"outputs": [], "swapped": {}, "base_dependence": {}}
    if "final_vs_r2" in features:  # descriptive only (Codex review of 14/12/2026): never a gate
        descriptive["final_weights_vs_r2"] = RV.final_vs_r2(trained)
    images, cases = {}, {}  # the A5.3 diagnostics: the diagnosed variants' primary images and each case's masks
    a65 = {}  # card A6.5 (r3, EXP-2026-025): the tables of each variant and case, from the saved arrays
    records = {}  # each case's record (r3: the J4 reading names P1's pieces from it, card A6.4 item 5)
    for alias in ALIASES:
        meta = lock["cases"][alias]
        g = _npz_at(fetch, meta["npz"])
        record = _json_at(fetch, meta["record"])
        records[alias] = record
        if KG.arrays_sha256(g) != meta["arrays_sha256"]:
            problems.append(f"{alias}: the saved geometry differs from the lock")
        start, shape = record["patch_start_zyx"], record["patch_shape_zyx"]
        common = {"alias": alias, "post": g["post"], "reference": g["label"], "valid": g["valid"], "edit": g["edit"],
                  "alpha": g["alpha"], "cavity": g["cavity"], "rim": g["rim"], "level": record["level"],
                  "components": record["components"], "component_masks": list(g["components"]),
                  "shells": list(g["shells"]), "spacing": record["spacing_zyx_mm"], "rule": rule,
                  "case_status": record["case_status"]}
        if "diagnostics" in features:
            loss_shells = CL.case_selectors(record["components"], list(g["components"]), list(g["shells"]),
                                            g["alpha"], g["valid"])[0]["contrast_shells"]
            cases[alias] = {"post": g["post"], "valid": g["valid"], "edit": g["edit"], "rim": g["rim"],
                            "level": record["level"], "pieces": list(g["components"]), "shells": loss_shells}
        bases = {}
        verified = {}  # card A6.5c: only a base whose file and patch match their SHA-256 gives a base part
        for seed in all_seeds(cfg):
            if not complete("base", KR.base_key(alias, seed)):
                problems.append(f"missing base {KR.base_key(alias, seed)}")
                continue
            unit = _json_at(fetch, index[("base", KR.base_key(alias, seed))]["path"])
            same_file = file_sha256(fetch(unit["file"])) == unit["file_sha256"]
            if not same_file:
                problems.append(f"base {KR.base_key(alias, seed)}: the file differs from its SHA-256")
            base = KR.patch_of_frame(_npz_at(fetch, unit["file"])["frame"].astype(np.float32), start, shape)
            if KG.array_sha256(base) != unit["base_patch_sha256"]:
                problems.append(f"base {KR.base_key(alias, seed)} differs from its record")
            elif same_file:
                verified[int(seed)] = base
            bases[seed] = (base, KM.mae(base, g["post"], g["valid"]))
            row = KM.score_output(arm="base", noise_seed=None, base_seed=seed, image=base, labels=g["scaffold"],
                                  base=base, base_mae=bases[seed][1], **common)
            rows.append(row)
            if stored_cavity is not None and row.get("finite") and (
                    stored_cavity.get((alias, int(seed))) != row["cavity_guard"]["base_status"]):
                problems.append(f"base {KR.base_key(alias, seed)}: the cavity status differs from the one scored "
                                "before training")
        for variant in variants:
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
                row = KM21.score_output021(variant=variant, rule021=rule021, roles=roles, noise_seed=noise,
                                           base_seed=base_seed, image=out["image"], labels=out["labels"], base=base,
                                           base_mae=base_mae, **common)
                rows.append(row)
                if "diagnostics" in features and primary and variant in diagnosed["variants"]:
                    images[(variant, alias, int(base_seed))] = out["image"]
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
            if "a65" in features and only is None:
                from . import k1_021_a65 as KA65

                a65[f"{variant}|{alias}"] = KA65.case_tables(outputs, g, record, alias=alias, variant=variant,
                                                             rule=rule, rule021=rule021, roles=roles, bases=verified)
    if only is not None:  # the early check's part: the same rows and problems, no decision
        return {"rows": rows, "problems": problems, "rows020": rows020, "cache_reused": source == "EXP020_CACHE",
                "devices": devices, "source": source}
    flags = ["MIXED_DEVICES"] if len(devices) > 1 else []
    if devices and devices != [cfg["parent"]["exp020"]["device"]]:
        flags.append("CROSS_DEVICE")
    if source == "REGENERATE":
        flags.append("BASES_REGENERATED")
    pieces = None
    if "j4_reading" in features:  # the 41- and 3-voxel P1 pieces, from the record checked against the config
        pieces = KM21.j4_pieces(records["P1"], cfg["inputs_expected"]["P1"])
    early = None
    if roles.get("early_drift"):  # card 025 §9.3 item 2: the same check as after R0 and J0, on the same files
        early = early_drift(root, fetch=fetch)
        early["keys"] = early_keys(cfg, index)
        if early["status"] == "BLOCKED":
            problems.insert(0, early_reason(early))
        elif early["status"] == "DIAGNOSTIC_ONLY":
            flags.append("DIAGNOSTIC_ONLY")
        elif early["status"] != "PASS":
            raise StopRun("Unexpected early drift status")
        if early["status"] != "DIAGNOSTIC_ONLY" and any(
                kind == "check" and key.startswith("early_drift_session") and entry.get("early_status") == "DIAGNOSTIC_ONLY"
                for (kind, key), entry in index.items()):
            problems.insert(0, "The previously recorded diagnostic drift changed on rescoring")
    decision = KM21.run_reading(rows, rows020, rule, rule021, blocked="; ".join(problems) if problems else None,
                                cache_reused=source == "EXP020_CACHE", flags=flags, roles=roles, pieces=pieces)
    decision["devices"] = devices
    decision["base_source"] = source
    if early is not None:
        final = decision.get("drift")
        early["agrees_with_final_drift"] = (None if final is None or early["drift"] is None else
                                            (final["status"], final["flips"], final["r0_image_not_exact"]) == (
                                                early["drift"]["status"], early["drift"]["flips"],
                                                early["drift"]["r0_image_not_exact"]))
        decision["early_drift"] = early
        if early["status"] == "DIAGNOSTIC_ONLY" and (
                decision["decision"] != "BLOCKED" or decision["selection"] is not None):
            raise StopRun("J0 drift must block architecture selection")
    if "final_vs_r2" in features:  # descriptive, for the report: which arms repeat r2's final weights bit for bit
        decision["final_weights_vs_r2"] = {arm: entry["same_as_r2"]
                                           for arm, entry in descriptive["final_weights_vs_r2"].items()}
    if adapter is not None:  # the experiment's own readings (EXP-2026-025: its card's decision table)
        extras = adapter.decision_extras(cfg=cfg, roles=roles, rows=rows, decision=decision, rule=rule,
                                         rule021=rule021, descriptive=descriptive)
        if set(extras) & set(decision):
            raise ValueError(f"an adapter may not replace the decision's keys {sorted(set(extras) & set(decision))}")
        decision.update(extras)
    result = {"rows": rows, "traces": traces, "descriptive": descriptive, "decision": decision}
    if "diagnostics" in features:
        result["diagnostics"] = {**KM21.r2_diagnostics(rows, images, cases, rule021, roles=roles),
                                 "decision_table": KM21.decision_table(rows, decision, rule, rule021, roles)}
        if "a65" in features:
            from . import k1_021_a65 as KA65

            result["diagnostics"]["a65"] = KA65.run_tables(a65, roles=roles, rule021=rule021)
    return result


EARLY_DRIFT_RULE = (
    "EXP-2026-025 §9.3 amended 2026-12-14. Check R0 and J0 against verified EXP-020 scores using A0.5 before R1, "
    "on resume and at final scoring. Only J0 flips with matching eligible pieces and stable R0 allow diagnostic "
    "continuation. Any drift blocks architecture selection. Missing controls, technical errors or other drift stop.")


LEGACY_EARLY_DRIFT_RULE = (
    "card EXP-2026-025 §9.3 item 2: after the outputs of the early arms (R0, J0) and before the third arm is trained, "
    "score_folder scores those arms' saved trains and outputs with the same code (their SHA-256 included) and "
    "k1_021_metrics.baseline_drift (A0.5) compares them with the verified EXP-2026-020 scores; PASS only on NO_DRIFT "
    "with no problem; a missing anchor (NOT_COMPARABLE), a hash or file problem (TECHNICAL) or BASELINE_DRIFT blocks "
    "the run: the decision is committed BLOCKED with the cause, every flip and the counts of keys done and not run, "
    "published, and nothing more is trained; re-run on every resume and in every final scoring; no threshold, seed or "
    "baseline changes")


def early_drift(root, *, fetch=None):
    """Card EXP-2026-025 §9.3 item 2 for a role table with ``early_drift`` (its variants, e.g. ``("R0", "J0")``):
    the A0.5 check of those arms from the saved files, before any later arm. ``None`` for a table without it."""
    root = Path(root)
    fetch = fetch or (lambda relative: root / relative)
    cfg = snapshot_config(_json_at(fetch, "config.json"))
    roles = revision_roles(cfg)
    early = tuple(roles.get("early_drift") or ())
    if not early:
        return None
    if set(early) != set(KM21.EXP020_ARM):
        raise ValueError(f"early_drift must name the A0.5 arms {sorted(KM21.EXP020_ARM)}, not {list(early)}")
    policy = cfg.get("early_drift") or {}
    diagnostic = (policy.get("j0_only") == "DIAGNOSTIC_ONLY" and policy.get("check") == EARLY_DRIFT_RULE)
    head = {"variants": list(early), "rule": EARLY_DRIFT_RULE if diagnostic else LEGACY_EARLY_DRIFT_RULE}
    part = score_folder(root, fetch=fetch, only=early)
    if "decision" in part:  # score_folder stopped before scoring (no lock, inputs not READY)
        return {**head, "status": "BLOCKED", "cause": "TECHNICAL", "problems": [str(part["decision"]["reason"])],
                "drift": None, "devices": None}
    if part["problems"]:
        return {**head, "status": "BLOCKED", "cause": "TECHNICAL", "problems": list(part["problems"]), "drift": None,
                "devices": part["devices"]}
    drift = KM21.baseline_drift(part["rows"], part["rows020"], cfg["evaluation"],
                                cache_reused=part["cache_reused"], record_scope=diagnostic)
    cause = {"NO_DRIFT": None, "BASELINE_DRIFT": "BASELINE_DRIFT"}.get(drift["status"], "NOT_COMPARABLE")
    status = "PASS" if cause is None else "BLOCKED"
    if (diagnostic and cause == "BASELINE_DRIFT" and drift["flipped_arms"] == ["J0"]
            and drift["same_eligible_pieces"] and not drift["r0_image_not_exact"]):
        status = "DIAGNOSTIC_ONLY"
    return {**head, "status": status, "cause": cause, "problems": [], "drift": drift,
            "devices": part["devices"]}


def early_keys(cfg, index):
    """The planned keys (the decision's own left out) done and not run, for the early stop's record."""
    keys = [k for k in planned_keys(cfg) if k != ("decision", "capacity")]
    done = [k for k in keys if index.get((k[0], str(k[1])), {}).get("status") in ("COMPLETE", "LOCKED")]
    missing = [f"{kind}|{key}" for kind, key in keys if (kind, key) not in set(done)]
    return {"planned": len(keys), "done": len(done), "not_run": len(missing), "not_run_keys": missing}


def early_reason(early):
    """The early check's cause, first in a blocked decision's reason."""
    if early["cause"] == "BASELINE_DRIFT":
        detail = (early["drift"]["flips"] + early["drift"]["r0_image_not_exact"])[:12]
    elif early["cause"] == "NOT_COMPARABLE":
        detail = [early["drift"]["reason"]]
    else:
        detail = early["problems"][:6]
    return f"EARLY_STOP {early['cause']} after {'/'.join(early['variants'])}: " + "; ".join(detail)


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
    tolerance = float(snapshot_config(json.loads((root / "config.json").read_text(encoding="utf-8")))[
        "evaluation_021"]["rescore_tolerance"])
    entry = index.get(("decision", "capacity"))
    if entry is None:
        return {"equal": None, "differences": ["no stored decision"], "decision": result["decision"]["decision"]}
    problems, checked = manifest_problems(root)  # Codex review of r2: every manifest against the downloaded files
    differences = [*problems, *nifti_differences(root, index)]
    parts = [("rows", "scores"), ("traces", "traces"), ("descriptive", "descriptive")]
    if "diagnostics" in result or "diagnostics" in entry:  # r2: the stored diagnostics must exist and agree
        if "diagnostics" not in entry or "diagnostics" not in result:
            differences.append("diagnostics: stored and recomputed runs disagree on having them")
        else:
            parts.append(("diagnostics", "diagnostics"))
    for name, stored_name in parts:
        stored = json.loads((root / entry[stored_name]).read_text(encoding="utf-8"))
        differences += KR.compare_readings(result[name], stored, tolerance=tolerance, path=name)
    stored = json.loads((root / entry["path"]).read_text(encoding="utf-8"))
    differences += KR.compare_readings(result["decision"], stored, tolerance=tolerance, path="decision")
    return {"equal": not differences, "differences": differences, "decision": result["decision"]["decision"],
            "manifest_entries_checked": checked}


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
    manifest = last.get("manifest") or last["path"]  # r2: a receipt names its manifest; r1: the line names it
    return set(json.loads(Path(fetch(manifest)).read_text(encoding="utf-8")))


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


def variant_metrics(reading, roles=None):
    """Per variant: the gates and guards over its primary outputs (3 per case for the case gates, 6 for the guards),
    from the variant reading. A variant without a reading (run-level BLOCKED before scoring) has 0 complete units.
    ``roles`` is the run's revision table (r1's by default)."""
    roles = RV.revision_spec(RV.VERSION_R1) if roles is None else roles
    guards = reading.get("guards") or {}
    out = {}
    for name, key in (("p1_label_gate", "positive_label_pass"), ("n1_negative_gate", "negative_pass"),
                      ("p1_image_gate", "positive_image_pass")):
        out[name] = metric(name, reading.get(key) or [], 3)
    names = ("base", "j0", "cavity_absolute", "cavity_relative")
    for name in names:
        values = [g.get(name) for g in guards.values()]
        if name == "j0" and reading.get("variant") not in roles["previous"]:
            out[f"guard_{name}"] = {"metric": f"guard_{name}", "value": None, "reason": "NOT_APPLICABLE"}
            continue
        if name.startswith("cavity") and reading.get("variant") in roles["controls"]:
            out[f"guard_{name}"] = {"metric": f"guard_{name}", "value": None, "reason": "NOT_SCORED_FOR_R"}
            continue
        na = "CAVITY_GUARD_UNEVALUATED" if name == "cavity_relative" else "NOT_EVALUABLE"
        out[f"guard_{name}"] = metric(f"guard_{name}", values, 6, reason_na=na)
    return out


def report_record(cfg, index, decision, *, sync_pending=(), confirmed=()):
    """``report.json`` (handoff §5): the unit states with their counts and keys, then per variant its decision, the
    rule's classification and every gate and guard as a metric object with its denominators."""
    states = unit_states(planned_keys(cfg), index, sync_pending=sync_pending, confirmed=confirmed)
    roles = revision_roles(cfg)
    metrics = {}
    for variant, reading in (decision.get("variants") or {}).items():
        metrics[variant] = {"decision": reading.get("decision"), "classification": reading.get("classification"),
                            **variant_metrics(reading, roles)}
    out = {"units": states, "decision": decision.get("decision"), "selection": decision.get("selection"),
           "drift": (decision.get("drift") or {}).get("status"), "metrics": metrics}
    if RV.features(roles):
        out.update(revision=roles["revision"], recovery=(decision.get("recovery") or {}).get("status"))
    if "j4_reading" in RV.features(roles):  # r3: card A6.4 item 5, apart from the A2 selection
        out["j4_reading"] = (decision.get("j4_reading") or {}).get("status")
    return out


def _figure_panels(state, alias, noise, base_seed):
    found = [("base", KR.load_base(state, alias, base_seed), state.cases[alias]["scaffold"])]
    for variant in variants_of(state.cfg):
        key = output_key(variant, alias, noise, base_seed)
        if not R._complete(state, "output", key):
            found.append((f"{variant} (missing)", None, None))
            continue
        with np.load(R._local(state, _entry_json(state, "output", key)["file"])) as data:
            found.append((variant, data["image"], data["labels"]))
    return found


def write_output_figures(state, result):
    """Per case: generated-only axial panels (base and the revision's variants, primary seeds) and, separately, the
    real PRE/POST/expert-label reference (``*_references_real``, never shown by ``show`` unless asked); r2 adds the
    slice figures of card A5.3 (``write_slice_figures``)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    window, seeds = state.cfg["evaluation"]["window_f"], state.cfg["sampling"]["seeds"]
    colours = ListedColormap([(0, 0, 0, 0), (1.0, 0.85, 0.1, 0.55), (0.2, 0.6, 1.0, 0.55), (1.0, 0.2, 0.6, 0.8)])
    paths = []
    rows_n = 1 + len(variants_of(state.cfg))
    for alias in ALIASES:
        case = state.cases[alias]
        z = KR.figure_point(case)[0]
        fig, axes = plt.subplots(rows_n, len(seeds), figsize=(3.0 * len(seeds), 2.9 * rows_n), squeeze=False)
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
        fig.suptitle(f"{state.cfg['experiment']} {alias}: generated images and labels (yellow ID 1, blue ID 2, pink ID 3), white F; "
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
    features = RV.features(revision_roles(state.cfg))
    if "diagnostics" in features:
        paths += write_slice_figures(state, result)
    if "a65" in features:  # r3: the A6.5a trace figures; display only, the decision is already committed
        try:
            paths += write_trace_figures(state)
        except Exception as error:  # noqa: BLE001 - a failing figure never fails the committed decision
            R._done(state, "display", "trace_figures", None, "DISPLAY_ERROR",
                    error=redact(f"{type(error).__name__}: {error}")[:200])
            state.say(f"Trace figures not drawn ({redact(error)[:200]}); the decision and scores are not affected")
    for path in paths:
        R._done(state, "figure", Path(path).stem, R._rel(state, path), "COMPLETE")
    return paths


def slice_points(record, geometry):
    """Card A5.3: the axial slices of a case's figures: through each eligible reference piece (its largest section)
    and the slice with the largest cavity ROI. ``(tag, z)`` in that order, duplicates kept apart by their tag."""
    points = []
    for meta, mask in zip(record["components"], geometry["components"]):
        if meta["eligible"]:
            points.append((f"piece{meta['component']}", int(np.argmax(np.asarray(mask, bool).sum(axis=(1, 2))))))
    cavity = np.asarray(geometry["cavity"], bool)
    if cavity.any():
        points.append(("cavity_max", int(np.argmax(cavity.sum(axis=(1, 2))))))
    return points


def write_slice_figures(state, result):
    """r2, card A5.3: per case and slice (``slice_points``), one grey figure and one separate overlay figure, rows
    base + every variant, columns the three primary seeds, the same window and coordinates for every arm. Generated
    images only (the base is K1's); every seed is shown, failing ones too."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    window, seeds = state.cfg["evaluation"]["window_f"], state.cfg["sampling"]["seeds"]
    colours = ListedColormap([(0, 0, 0, 0), (1.0, 0.85, 0.1, 0.55), (0.2, 0.6, 1.0, 0.55), (1.0, 0.2, 0.6, 0.8)])
    kappa = {(row["arm"], row["alias"], row["base_seed"]): row["cavity"]["kappa"] for row in result["rows"]
             if row.get("primary") and row.get("finite") and row.get("cavity")}
    lock = _entry_json(state, "lock", "geometry")
    paths = []
    for alias in ALIASES:
        meta = lock["cases"][alias]
        with np.load(R._local(state, meta["npz"])) as data:
            geometry = {name: data[name] for name in ("components", "cavity", "edit")}
        record = json.loads(R._local(state, meta["record"]).read_text(encoding="utf-8"))
        level = record["level"]
        panels = {seed: _figure_panels(state, alias, seed, seed) for seed in seeds}
        for tag, z in slice_points(record, geometry):
            for kind in ("grey", "overlay"):
                rows_n = len(panels[seeds[0]])
                fig, axes = plt.subplots(rows_n, len(seeds), figsize=(2.8 * len(seeds), 2.7 * rows_n), squeeze=False)
                for col, seed in enumerate(seeds):
                    for row, (name, image, labels) in enumerate(panels[seed]):
                        ax = axes[row, col]
                        ax.set_axis_off()
                        if image is None:
                            ax.set_title(name, fontsize=8)
                            continue
                        ax.imshow(KR._f_window(image[z], level, window), cmap="gray", vmin=0, vmax=1)
                        if kind == "overlay":
                            ax.imshow(np.asarray(labels[z]), cmap=colours, vmin=0, vmax=3, interpolation="nearest")
                            if geometry["edit"][z].any():
                                ax.contour(geometry["edit"][z], levels=[0.5], colors="white", linewidths=0.5)
                        value = kappa.get((name, alias, seed))
                        ax.set_title(f"{name} s{seed}" + ("" if value is None else f" kappa {value:.3f}"), fontsize=8)
                fig.suptitle(f"{state.cfg['experiment']} {revision_roles(state.cfg).get('revision', '')} {alias} {tag} "
                             f"z={z} ({kind}; window f {window}, same for every arm); generated images only",
                             fontsize=9)
                fig.tight_layout()
                paths.append(KR._save_figure(state, fig, f"{alias}_{tag}_z{z:02d}_{kind}"))
                plt.close(fig)
    return paths


def write_trace_figures(state):
    """r3, card A6.5a: the trace of P1's primary outputs at steps 25, 40 and 50 for each diagnosed variant, on the
    slices through the eligible pieces (``slice_points``): one grey figure (X_t = B + alpha r0_t in F, B outside) and
    one separate overlay figure (the argmax of the traced class probabilities in F, the scaffold outside), rows the
    steps, columns the primary seeds, the same window and slice for every panel. Generated images only; saved in the
    run folder's figures (display only, never read by a decision)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    from . import k1_021_a65 as KA65

    roles = revision_roles(state.cfg)
    window, seeds = state.cfg["evaluation"]["window_f"], state.cfg["sampling"]["seeds"]
    colours = ListedColormap([(0, 0, 0, 0), (1.0, 0.85, 0.1, 0.55), (0.2, 0.6, 1.0, 0.55), (1.0, 0.2, 0.6, 0.8)])
    meta = _entry_json(state, "lock", "geometry")["cases"]["P1"]
    with np.load(R._local(state, meta["npz"])) as data:
        geometry = {name: data[name] for name in ("components", "cavity", "edit", "alpha", "scaffold")}
    record = json.loads(R._local(state, meta["record"]).read_text(encoding="utf-8"))
    edit = np.asarray(geometry["edit"], bool)
    points = [(tag, z) for tag, z in slice_points(record, geometry) if tag.startswith("piece")]
    paths = []
    for variant in RV.diagnostics_of(roles)["variants"]:
        panels = {}
        for seed in seeds:
            key = output_key(variant, "P1", seed, seed)
            if not R._complete(state, "output", key):
                continue
            base = KR.load_base(state, "P1", seed)
            with np.load(R._local(state, _entry_json(state, "output", key)["file"])) as data:
                steps = [int(s) for s in data["trace_steps"].ravel().tolist()]
                for step in KA65.TRACE_STEPS:
                    i = steps.index(step)
                    image = np.where(edit, base + geometry["alpha"] * data["trace_residual"][i], base)
                    labels = np.where(edit, np.argmax(data["trace_mask_probs"][i], axis=0), geometry["scaffold"])
                    panels[(seed, step)] = (image, labels)
        for tag, z in points:
            for kind in ("grey", "overlay"):
                fig, axes = plt.subplots(len(KA65.TRACE_STEPS), len(seeds),
                                         figsize=(2.8 * len(seeds), 2.7 * len(KA65.TRACE_STEPS)), squeeze=False)
                for col, seed in enumerate(seeds):
                    for row, step in enumerate(KA65.TRACE_STEPS):
                        ax = axes[row, col]
                        ax.set_axis_off()
                        if (seed, step) not in panels:
                            ax.set_title(f"{variant} s{seed} step {step} (missing)", fontsize=8)
                            continue
                        image, labels = panels[(seed, step)]
                        ax.imshow(KR._f_window(image[z], record["level"], window), cmap="gray", vmin=0, vmax=1)
                        if kind == "overlay":
                            ax.imshow(np.asarray(labels[z]), cmap=colours, vmin=0, vmax=3, interpolation="nearest")
                            if edit[z].any():
                                ax.contour(edit[z], levels=[0.5], colors="white", linewidths=0.5)
                        ax.set_title(f"{variant} s{seed} step {step}", fontsize=8)
                fig.suptitle(f"{state.cfg['experiment']} {roles.get('revision', '')} P1 trace {variant} {tag} z={z} "
                             f"({kind}; window f {window}, same for every panel); step 50 decides; generated only",
                             fontsize=9)
                fig.tight_layout()
                paths.append(KR._save_figure(state, fig, f"P1_trace_{variant}_{tag}_z{z:02d}_{kind}"))
                plt.close(fig)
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
    if "final_weights_vs_r2" in decision:  # r3 and EXP-2026-025: descriptive only, never a gate
        lines[-1:] = [(f"- final weights the same as r2 (descriptive only; None = not trained in r2): "
                       f"{decision['final_weights_vs_r2']}"), ""]
    for variant, reading in (decision.get("variants") or {}).items():
        lines.append(f"- {variant} ({reading.get('role')}): decision {reading.get('decision')}, rule's label "
                     f"{reading.get('classification')}; P1 labels {reading.get('positive_label_pass')}, P1 image "
                     f"{reading.get('positive_image_pass')}, N1 {reading.get('negative_pass')}")
    if "j4_reading" in decision:  # r3: the two separate readings after A2 (card A6.4 items 4 and 5)
        j4, recovery = decision["j4_reading"] or {}, decision.get("recovery") or {}
        lines += ["", (f"- J4 reading (card A6.4 item 5, apart from the A2 selection): {j4.get('status')}: "
                       f"{j4.get('reason')}"),
                  (f"- recovery reading of J3 (card A5.3, kept as it is): {recovery.get('status')}: "
                   f"{recovery.get('reason')}")]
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
        roles = revision_roles(state.cfg)
        if state.blocked:
            decision = KM21.run_reading([], None, state.cfg["evaluation"], state.cfg["evaluation_021"],
                                        blocked=state.blocked, roles=roles)
        elif state.stopped:
            decision = KM21.run_reading([], None, state.cfg["evaluation"], state.cfg["evaluation_021"],
                                        inconclusive=state.stopped, roles=roles)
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
                   "tags": list(tags_of(state.cfg)),
                   "units": {k: v for k, v in report["units"].items() if k != "states"}}
        text = report_text(summary, rows)
        json.dumps([summary, report], allow_nan=False)
    except Exception as error:  # no official summary until the report builds; re-raised below
        message = redact(f"{type(error).__name__}: {error}")[:300]
        R._done(state, "report", f"session{state.session}", None, "FAILED", error=message)
        state.say(f"Report not built ({message}): no summary was written; fix and run summarize again")
        raise
    paths = [R._write_json(state, _unique(state, f"summary_session{state.session}.json"), summary),
             R._write_json(state, _unique(state, f"status_session{state.session}.json"), report["units"]),
             R._write_json(state, _unique(state, f"report_session{state.session}.json"), report)]
    markdown = state.output / _unique(state, f"report_session{state.session}.md")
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


TABLE_COLUMNS = ("variant", "alias", "seed", "decision", "classification", "L", "L_margin", "kappa", "kappa_margin",
                 "cavity_absolute", "cavity_relative", "mae_over_base", "mae_over_j0", "p1_id3_dice", "p1_label_pass",
                 "p1_image_pass", "n1_id3_voxels", "failures")


def decision_table_rows(state):
    """The stored decision as the per-image table of card A5.3 (r2 stores it with the diagnostics; for r1 it is built
    from the stored scores and decision). Empty before the decision exists."""
    entry = state.completed.get(("decision", "capacity"))
    if entry is None or entry.get("status") != "COMPLETE":
        return []
    if entry.get("diagnostics"):
        return json.loads(R._local(state, entry["diagnostics"]).read_text(encoding="utf-8"))["decision_table"]
    rows = json.loads(R._local(state, entry["scores"]).read_text(encoding="utf-8"))
    decision = json.loads(R._local(state, entry["path"]).read_text(encoding="utf-8"))
    return KM21.decision_table(rows, decision, state.cfg["evaluation"], state.cfg["evaluation_021"],
                               revision_roles(state.cfg))


def show_decision_table(state):
    """Notebook: the per-image decision table (L, kappa, their distances to the gate, the guards and the reasons an
    image fails) and, for r2, the recovery reading. Display only; nothing is written."""
    lines = decision_table_rows(state)
    if not lines:
        state.say("No decision yet: run phase CAPACITY first")
        return lines
    flat = [{name: ("; ".join(line.get(name) or []) if name == "failures" else line.get(name))
             for name in TABLE_COLUMNS} for line in lines]
    try:
        import pandas as pd
        from IPython.display import display

        display(pd.DataFrame(flat).round(4))
    except ImportError:
        for line in flat:
            state.say(" | ".join(f"{name} {KR._short(v, 4) if isinstance(v, float) else v}" for name, v in
                                 line.items()))
    entry = state.completed[("decision", "capacity")]
    decision = json.loads(R._local(state, entry["path"]).read_text(encoding="utf-8"))
    recovery = decision.get("recovery")
    if recovery is not None:
        state.say(f"Recovery (card A5.3): {recovery['status']} - {recovery.get('reason')}")
    j4 = decision.get("j4_reading")
    if j4 is not None:
        state.say(f"J4 reading (card A6.4 item 5, apart from the A2 selection): {j4['status']} - {j4.get('reason')}")
    state.say(f"Decision {decision['decision']}; selection {decision.get('selection')}; next: {decision.get('next')}")
    return lines


def a65_view(state):
    """r3 (card A6.5, A6.4 item 5): the stored A6.5 tables, scores and decision as display tables
    (``k1_021_a65.display_tables``) with the A2 decision, the J4 reading and J3's recovery reading. ``{}`` before the
    decision exists; None for a revision without A6.5. Reads the committed files only; writes nothing."""
    from . import k1_021_a65 as KA65

    roles = revision_roles(state.cfg)
    if "a65" not in RV.features(roles):
        return None
    entry = state.completed.get(("decision", "capacity"))
    if entry is None or entry.get("status") != "COMPLETE":
        return {}
    decision = json.loads(R._local(state, entry["path"]).read_text(encoding="utf-8"))
    rows = json.loads(R._local(state, entry["scores"]).read_text(encoding="utf-8"))
    diagnostics = (json.loads(R._local(state, entry["diagnostics"]).read_text(encoding="utf-8"))
                   if entry.get("diagnostics") else {})
    view = KA65.display_tables(diagnostics.get("a65"), rows, decision, rule=state.cfg["evaluation"],
                               rule021=state.cfg["evaluation_021"], roles=roles)
    view.update(decision={k: decision.get(k) for k in ("decision", "selection", "next", "reason")},
                j4_reading=decision.get("j4_reading"), recovery=decision.get("recovery"))
    return view


def show_a65(state):
    """Notebook: ``a65_view`` as tables (pandas when present): per case and seed kappa, L, D and their gates, the
    denominators, the false positives by band and class, the swaps, U/V and NA; then the A6.5 technical errors, the A2
    decision, the separate J4 reading and J3's recovery reading. Display only; nothing is written."""
    view = a65_view(state)
    if view is None:
        state.say("This revision has no A6.5 tables")
        return None
    if not view:
        state.say("No decision yet: run phase CAPACITY first")
        return view
    try:
        import pandas as pd
        from IPython.display import display

        for name in ("images", "swaps", "uv"):
            if view[name]:
                display(pd.DataFrame(view[name]))
    except ImportError:
        for name in ("images", "swaps", "uv"):
            for line in view[name]:
                state.say(" | ".join(f"{k} {KR._short(v, 4) if isinstance(v, float) else v}" for k, v in
                                     line.items()))
    state.say(f"Denominators: {view['denominators']}")
    state.say(f"A6.5 tables: {view['status']}" + (f"; technical errors {view['problems'][:5]}" if view["problems"]
                                                  else "; no technical error"))
    decision, j4, recovery = view["decision"], view.get("j4_reading") or {}, view.get("recovery") or {}
    state.say(f"A2 decision {decision['decision']}; selection {decision['selection']}; next: {decision['next']}")
    state.say(f"J4 reading (card A6.4 item 5, apart from the A2 selection): {j4.get('status')} - {j4.get('reason')}")
    state.say(f"Recovery reading of J3 (card A5.3): {recovery.get('status')} - {recovery.get('reason')}")
    return view


def r1_scores(cfg, fetch):
    """r1's stored scores (card A4) for the descriptive J2 table, read through ``fetch`` and checked against the SHA-256
    the r2 config pins; never a control, never part of the decision."""
    parent = cfg["parent"].get("r1")
    if parent is None:
        raise ValueError("only r2 compares its J2 with r1's")
    path = fetch(parent["scores_file"])
    if file_sha256(path) != parent["scores_sha256"]:
        raise ValueError("r1's scores differ from the SHA-256 the r2 config pins")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_with_r1(state):
    """r2 (card A5.3 and C21-R2-03): J2 of r1 and r2 side by side, written once as a comparison record (not a planned
    unit; descriptive only). Needs r2's decision and r1's run folder (read only, opened by ``prepare``)."""
    if "r1" not in state.cfg["parent"]:
        raise ValueError("only r2 compares its J2 with r1's")
    entry = state.completed.get(("decision", "capacity"))
    if entry is None or entry.get("status") != "COMPLETE":
        state.say("No r2 decision yet: run phase CAPACITY first")
        return None
    if state.r1_folder is None:
        state.say("r1's run folder is not open in this session: the J2 table is not built")
        return {"status": "NOT_AVAILABLE"}
    try:
        rows_r1 = r1_scores(state.cfg, state.r1_folder.fetch)
        rows_r2 = json.loads(R._local(state, entry["scores"]).read_text(encoding="utf-8"))
        table = {**KM21.j2_replication(rows_r1, rows_r2), "r1_run": state.cfg["parent"]["r1"]["run_tag"],
                 "r1_scores_sha256": state.cfg["parent"]["r1"]["scores_sha256"], "r2_scores": entry["scores"]}
    except Exception as error:  # noqa: BLE001 - descriptive only: never in the way of the run's own publication
        message = redact(f"{type(error).__name__}: {error}")[:300]
        relative = _unique(state, f"comparisons/j2_r1_vs_r2_session{state.session}_failed.json")
        path = R._write_json(state, relative, {"status": "FAILED", "error": message, "session": state.session})
        R._done(state, "comparison", f"j2_r1_r2_session{state.session}", relative, "FAILED", error=message)
        publish(state, [path])
        state.say(f"J2 table not built ({message}); the run's own files are not affected: run publish_pending")
        return {"status": "FAILED", "error": message}
    relative = _unique(state, f"comparisons/j2_r1_vs_r2_session{state.session}.json")
    path = R._write_json(state, relative, table)
    R._done(state, "comparison", f"j2_r1_r2_session{state.session}", relative, "COMPLETE")
    publish(state, [path])
    for image in table["images"]:
        if image.get("status") == "OK":
            state.say(f"  J2 {image['alias']} s{image['seed']}: kappa r1 {KR._short(image['kappa']['r1'], 4)} -> r2 "
                      f"{KR._short(image['kappa']['r2'], 4)}; L r1 {KR._short(image['L']['r1'], 4)} -> r2 "
                      f"{KR._short(image['L']['r2'], 4)}; cavity {image['cavity_absolute']['r1']} -> "
                      f"{image['cavity_absolute']['r2']}")
    return table


def j2_replication_folders(r1_root, r2_root):
    """CPU: the J2 table from a downloaded r1 folder and a downloaded r2 folder (r1's scores checked against the SHA-256
    pinned in r2's config snapshot). Writes nothing."""
    r1_root, r2_root = Path(r1_root), Path(r2_root)
    cfg = json.loads((r2_root / "config.json").read_text(encoding="utf-8"))["EXP-2026-021"]
    rows_r1 = r1_scores(cfg, lambda relative: r1_root / relative)
    entry = read_index(r2_root / INDEX).get(("decision", "capacity"))
    if entry is None:
        raise ValueError("the r2 folder has no decision")
    rows_r2 = json.loads((r2_root / entry["scores"]).read_text(encoding="utf-8"))
    return KM21.j2_replication(rows_r1, rows_r2)


def r2_scores(cfg, fetch):
    """r3 (card A6.1, A6.6): r2's stored scores for the descriptive J2/J3 table, read through ``fetch`` (read only)
    after checking the r2 folder's own config snapshot (tag, version), its identity (tag, version, backend commit) and
    the scores' SHA-256 against the r3 config's parent (``R2_PARENT``). Never a control, never part of the decision;
    any difference raises, and the caller records a missing comparison instead of a table."""
    parent = cfg["parent"].get("r2")
    if parent is None:
        raise ValueError("only r3 compares its J2 and J3 with r2's")
    snapshot = snapshot_config(json.loads(Path(fetch("config.json")).read_text(encoding="utf-8")))
    if (snapshot.get("run_tag"), snapshot.get("version")) != (parent["run_tag"], parent["version"]):
        raise ValueError("the r2 folder's config names another run tag or version than the r3 config pins")
    identity = json.loads(Path(fetch("identity.json")).read_text(encoding="utf-8"))
    if (identity.get("run_tag"), identity.get("version"), identity.get("git_sha")) != (
            parent["run_tag"], parent["version"], parent["backend_sha"]):
        raise ValueError("the r2 folder's identity names another run tag, version or backend than the r3 config pins")
    path = fetch(parent["scores_file"])
    if file_sha256(path) != parent["scores_sha256"]:
        raise ValueError("r2's scores differ from the SHA-256 the r3 config pins")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def compare_with_r2(state):
    """r3 (card A6.4 item 4, A6.6): J2 and J3 of r2 and r3 side by side, written once as a comparison record (not a
    planned unit; descriptive only, never part of A2). Needs r3's decision and r2's run folder (read only, opened and
    checked by ``prepare``). Without a usable r2 folder the record says MISSING_COMPARISON with the reason and no
    table exists (the run's own files and decision are not affected)."""
    if "r2" not in state.cfg["parent"]:
        raise ValueError("only r3 compares its J2 and J3 with r2's")
    entry = state.completed.get(("decision", "capacity"))
    if entry is None or entry.get("status") != "COMPLETE":
        state.say("No r3 decision yet: run phase CAPACITY first")
        return None
    key = f"history_r2_session{state.session}"
    try:
        if state.r2_folder is None:
            raise LookupError(state.r2_missing or "r2's run folder is not open in this session")
        rows_r2 = r2_scores(state.cfg, state.r2_folder.fetch)
        rows_r3 = json.loads(R._local(state, entry["scores"]).read_text(encoding="utf-8"))
        table = {**KM21.history_replication(rows_r2, rows_r3), "r2_run": state.cfg["parent"]["r2"]["run_tag"],
                 "r2_scores_sha256": state.cfg["parent"]["r2"]["scores_sha256"], "r3_scores": entry["scores"]}
    except Exception as error:  # noqa: BLE001 - descriptive only: never in the way of the run's own publication
        message = "MISSING_COMPARISON: " + redact(f"{type(error).__name__}: {error}")[:300]
        relative = _unique(state, f"comparisons/history_r2_vs_r3_session{state.session}_missing.json")
        path = R._write_json(state, relative, {
            "status": "MISSING_COMPARISON", "error": message, "session": state.session,
            "note": "card A6.6: the J2/J3 history table is not made and not used; the decision is not affected"})
        R._done(state, "comparison", key, relative, "FAILED", error=message[:300])
        publish(state, [path])
        state.say(f"J2/J3 history table not built ({message}); the run's own files are not affected: run "
                  "publish_pending")
        return {"status": "MISSING_COMPARISON", "error": message}
    relative = _unique(state, f"comparisons/history_r2_vs_r3_session{state.session}.json")
    path = R._write_json(state, relative, table)
    R._done(state, "comparison", key, relative, "COMPLETE")
    publish(state, [path])
    for variant, part in table["variants"].items():
        for image in part["images"]:
            if image.get("status") == "OK":
                state.say(f"  {variant} {image['alias']} s{image['seed']}: kappa r2 "
                          f"{KR._short(image['kappa']['r2'], 4)} -> r3 {KR._short(image['kappa']['r3'], 4)}; cavity "
                          f"{image['cavity_absolute']['r2']} -> {image['cavity_absolute']['r3']}")
    return table


def history_r2_folders(r2_root, r3_root):
    """CPU: the J2/J3 history table from a downloaded r2 folder and a downloaded r3 folder (r2's scores checked by
    ``r2_scores`` against the parent pinned in r3's config snapshot). Writes nothing. An r2 folder that does not verify
    gives ``{"status": "MISSING_COMPARISON", "reason"}`` (card A6.6), never an error of r3."""
    r2_root, r3_root = Path(r2_root), Path(r3_root)
    cfg = snapshot_config(json.loads((r3_root / "config.json").read_text(encoding="utf-8")))
    if cfg.get("version") != RV.VERSION_R3 or "r2" not in cfg.get("parent", {}):
        raise ValueError("the second folder is not an r3 run (its config is not version 3 with an r2 parent)")
    entry = read_index(r3_root / INDEX).get(("decision", "capacity"))
    if entry is None:
        raise ValueError("the r3 folder has no decision")
    rows_r3 = json.loads((r3_root / entry["scores"]).read_text(encoding="utf-8"))
    try:
        rows_r2 = r2_scores(cfg, lambda relative: r2_root / relative)
    except (OSError, ValueError, KeyError) as error:
        return {"status": "MISSING_COMPARISON", "reason": redact(f"{type(error).__name__}: {error}")[:300]}
    return KM21.history_replication(rows_r2, rows_r3)


def publish_pending(state):
    """The session's final publication (Codex review of r2, 13/12/2026).

    1. The files the journal owes (``owed_files``: config, identity, plan, every line's files and every record's
       files), the ones this runtime lacks fetched from Drive (MD5 checked); a missing or unreadable one, or a file
       whose recorded SHA-256 differs, stops here: nothing is confirmed.
    2. An immutable snapshot of the journal (``journal/completed_session<N>.jsonl``) and the SHA-256 manifest of the
       owed files, the snapshot and every other file of this runtime; the live journal is never in a manifest (it
       keeps growing), so no hashed file changes afterwards.
    3. Every file confirmed by the Drive server's MD5 (``confirm``), then a separate receipt
       (``receipts/remote_session<N>.json``) and its journal line, sent last.

    Returns ``{"confirmed", ...}``: True only when the owed set is complete, the confirmation passed and the last upload
    (receipt and journal) went through; False otherwise (run the cell again: nothing is lost locally); None in the
    local mode, where nothing leaves this machine."""
    owed, unreadable = owed_files(state)
    missing, differs = [], []
    for name in sorted(owed):
        try:
            R._local(state, name)
        except (FileNotFoundError, OSError):
            missing.append(name)
    for _, entry in journal_lines(state.output / INDEX):
        record = entry.get("path")
        if entry["status"] not in COMMITTED or not _run_relative(record) or not (state.output / record).is_file():
            continue
        if entry.get("sha256") and file_sha256(state.output / record) != entry["sha256"]:
            differs.append(record)
        if record.endswith(".json") and entry["kind"] != "parent":
            unit = json.loads((state.output / record).read_text(encoding="utf-8"))
            for name, digest in (("file", "file_sha256"), ("checkpoint", "checkpoint_sha256")):
                target = unit.get(name) if isinstance(unit, dict) else None
                if _run_relative(target) and (state.output / target).is_file() and unit.get(digest) and (
                        file_sha256(state.output / target) != unit[digest]):
                    differs.append(target)
    result = {"confirmed": False, "owed": len(owed), "missing": missing, "unreadable": sorted(unreadable),
              "differs": sorted(set(differs)), "manifest": None, "receipt": None}
    if missing or unreadable or differs:
        state.say(f"Not published: {len(missing)} owed file(s) missing, {len(unreadable)} unreadable, "
                  f"{len(set(differs))} with another SHA-256 (first {(missing + sorted(unreadable) + differs)[:3]})")
        return result
    snapshot = _unique(state, f"journal/completed_session{state.session}.jsonl")
    (state.output / snapshot).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(state.output / INDEX, state.output / snapshot)
    local = {R._rel(state, p) for p in state.output.rglob("*") if p.is_file() and ".partial" not in p.name}
    names = sorted((set(owed) | local) - {INDEX})
    manifest = {name: file_sha256(state.output / name) for name in names}
    relative = _unique(state, f"manifest_session{state.session}.json")
    path = R._write_json(state, relative, manifest)
    publish(state, [state.output / snapshot, path])
    result.update(files=len(manifest) + 1, manifest=relative, snapshot=snapshot)
    confirmed = state.drive.confirm()
    if confirmed is None:
        state.say("LOCAL mode: the run stays on this machine (LOCAL_VERIFIED only)")
        return {**result, "confirmed": None}
    if not confirmed:
        state.say("Not every file is on Drive yet: run this cell again before closing the session")
        return result
    receipt = {"session": state.session, "manifest": relative, "manifest_sha256": file_sha256(path),
               "snapshot": snapshot, "snapshot_sha256": manifest[snapshot], "files": len(manifest) + 1,
               "owed": len(owed), "confirmed_by": "Drive server MD5 of every file of this runtime",
               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    receipt_relative = _unique(state, f"receipts/remote_session{state.session}.json")
    receipt_path = R._write_json(state, receipt_relative, receipt)
    R._done(state, "remote", f"session{state.session}", receipt_relative, "CONFIRMED", manifest=relative,
            files=len(manifest) + 1)
    final = publish(state, [receipt_path])  # the receipt, then the journal last
    result["receipt"] = receipt_relative
    if final.get("failed"):
        state.say("The receipt or the journal did not reach Drive: run this cell again before closing the session")
        return result
    state.sync_pending = set()
    state.say("Every file confirmed by the Drive server, receipt written")
    return {**result, "confirmed": True}


def manifest_problems(root):
    """CPU (Codex review of r2): every SHA-256 manifest of a downloaded run folder against the files. A manifest of
    r1's code hashed the live journal just before its CONFIRMED line was appended: that entry matches when some
    line prefix of today's journal has its SHA-256 (the journal only grows). Returns ``(problems, checked)``."""
    import hashlib

    root, problems, checked = Path(root), [], 0
    journal = (root / INDEX).read_bytes() if (root / INDEX).is_file() else b""
    prefixes = set()
    if journal:
        cut = 0
        for line in journal.splitlines(keepends=True):
            cut += len(line)
            prefixes.add(hashlib.sha256(journal[:cut]).hexdigest())
    for manifest in sorted(root.glob("manifest_session*.json")):
        for name, digest in json.loads(manifest.read_text(encoding="utf-8")).items():
            checked += 1
            if name == INDEX:
                if digest not in prefixes:
                    problems.append(f"{manifest.name}: {name} matches no line prefix of the journal")
            elif not (root / name).is_file():
                problems.append(f"{manifest.name}: {name} is missing")
            elif file_sha256(root / name) != digest:
                problems.append(f"{manifest.name}: {name} has another SHA-256")
    return problems, checked
