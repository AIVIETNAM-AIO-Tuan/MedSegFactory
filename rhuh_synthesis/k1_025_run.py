"""EXP-2026-025 (card ``experiments/registry/EXP-2026-025.md``): the adapter through which EXP-2026-021's runner
(``k1_021_run``) runs package A with the seven arms R0, J0, R1, J1, J2, S2, X2 of card §3.

Nothing of the runner is copied or changed: its phases G, BASE and CAPACITY, journal, publication, resume, scoring and
rescoring run as they are, and read what is EXP-2026-025's own through the adapter registered at import
(``k1_021_run.register_experiment``). What this module adds:

- One table of the arms (``ARMS``): mode, mask and image loss, the loss each borrows, family, routing and role; S2 and
  X2 take J2's r2 loss (CEbal w = 0.05 + MSE + 0.10 Lcontrast, shell gradient g = 1) under their own names, checked by
  ``k1_component_loss.check_spec`` (never passed to 021's ``variant_spec`` validator, never named J2). The role table
  (``ROLES``, the keys of a ``k1_021_revisions`` entry): selection J0 -> J1 -> J2 -> S2 -> X2, every candidate against
  R1 except J0 (R0), the J0 guard for J1, J2, S2 and X2, the step comparisons S2-J2 and X2-S2 and X2-J2 reported too.
- The strict config ``configs/experiments/EXP-2026-025.json`` with its own validator. EXP-2026-020's blocks are
  inherited through ``k1_021_run.effective_config`` after the same LF SHA-256 check as 021's ``load_config``; the A2
  block keeps its name ``evaluation_021`` and its values; the A0 table must be EXP-2026-021 r2's word for word (its
  config checked by the LF SHA-256 the card pins in §1).
- The initial weights per family (card §6): the old family (R0, J0, R1, J1, J2: ``build_refiner(16, seed=2026)``)
  shares one start hash, S2 and X2 share one whole-model start hash, and the trunk with its two heads hashes the same
  in both families; one draw stream for all seven arms (checked by the runner).
- Checkpoints whose metadata (architecture id, family, query sources and order, neighbourhood, heads, version, arm,
  loss, seed, identity, model-code hashes, parent-source hash, config hash) is checked before any tensor is loaded;
  the model is then built from the arm's own spec and loaded strictly; after a reload the forward is compared on a
  probe, also with W_out opened, so an S2/X2 swap is caught even when the tensors are identical.
- The card's §5.4 reading and the X2-S2, X2-J2 and S2-J2 comparisons in the decision (``decision_extras``); they never
  change the runner's selection. The pairing conclusion (Q14) and the mechanism wait for the §5.3 cross-check
  (``k1_025_crosscheck``), a separate package run after CAPACITY is locked.
- Thin wrappers ``prepare`` and ``prepare_local`` (local root ``/content/k1_025``, Drive folder
  ``EXP-2026-025/EXP-2026-025_jca_capacity_r1``) and notebook displays.

Two TRAIN patches, oracle scaffold, capacity only; synthetic images and labels are not ground truth. No patient ID is
printed or written here.
"""
from __future__ import annotations

import copy
import io
import json
import sys
from pathlib import Path

import numpy as np

from . import k1_021_revisions as RV
from . import k1_021_run as K21
from . import k1_component_loss as CL
from . import k1_joint_refine_metrics as KM
from . import k1_joint_refine_run as KR
from . import skeleton_test_run as R

EXPERIMENT = "EXP-2026-025"
VERSION = "k1-025-jca-v1"
REVISION = "EXP-2026-025-r1"
CARD = "experiments/registry/EXP-2026-025.md"
CONFIG = "configs/experiments/EXP-2026-025.json"
RUN_PREFIX = "EXP-2026-025_"
RUN_TAG = "EXP-2026-025_jca_capacity_r1"
DRIVE_RUN = ["EXP-2026-025"]
LOCAL_ROOT = "/content/k1_025"
PARENT_VERSION = RV.VERSION_R2  # the r2 loss specs of R0, J0, R1, J1, J2 (card §3: the old arms keep their formulas)
OLD_FAMILY, NEW_FAMILY = "joint_refiner_020", "two_stream_local_attention"
OLD_ARCHITECTURE_ID = "k1-020-joint-refiner"  # == k1_025_model.OLD_ARCHITECTURE_ID (no torch import here)
NEW_ARCHITECTURE_ID = "k1-025-two-stream-local-attention-v1"  # == k1_025_model.ARCHITECTURE_ID
MODEL_CODE = ("k1_025_model.py", "k1_joint_refine_model.py", "joint_pixel3d.py")  # hashed into every checkpoint
RELOAD_TOLERANCE = 1e-6  # the forward of a reloaded model on the probe (same device, same weights: 0 expected)
PROBE_SHAPE = (4, 8, 8)
ALIASES = KR.ALIASES
SEEDS = KM.DECISION_SEEDS
# Card §1 (the baseline the card reads EXP-2026-025 against; reference only, no file of that run is read).
BASELINE = {"experiment": "EXP-2026-021", "run_tag": "EXP-2026-021_capacity_r2",
            "backend_sha": "6aaab7292f110e1cde5663bfcf89dc0dd891974f",
            "config": "configs/experiments/EXP-2026-021-r2.json",
            "config_sha256_lf": "2354027d2cbae196226c733f225f78c6fdad5ca04cbfd7afb11d0e25432d30e9"}

ARMS = {
    "R0": {"family": OLD_FAMILY, "mode": "read", "mask_loss": "CE0", "loss_of": "R0", "routing": None,
           "role": "control"},
    "J0": {"family": OLD_FAMILY, "mode": "joint", "mask_loss": "CE0", "loss_of": "J0", "routing": None,
           "role": "candidate"},
    "R1": {"family": OLD_FAMILY, "mode": "read", "mask_loss": "CEbal", "loss_of": "R1", "routing": None,
           "role": "control"},
    "J1": {"family": OLD_FAMILY, "mode": "joint", "mask_loss": "CEbal", "loss_of": "J1", "routing": None,
           "role": "candidate"},
    "J2": {"family": OLD_FAMILY, "mode": "joint", "mask_loss": "CEbal", "loss_of": "J2", "routing": None,
           "role": "candidate"},
    "S2": {"family": NEW_FAMILY, "mode": "joint", "mask_loss": "CEbal", "loss_of": "J2", "routing": "self",
           "role": "candidate"},
    "X2": {"family": NEW_FAMILY, "mode": "joint", "mask_loss": "CEbal", "loss_of": "J2", "routing": "joint",
           "role": "candidate"},
}
for _arm_name, _arm in ARMS.items():  # the image-loss text is the borrowed variant's, word for word
    _arm["image_loss"] = RV.VARIANT_TABLE[_arm["loss_of"]]["image_loss"]
    if (_arm["mode"], _arm["mask_loss"]) != (RV.VARIANT_TABLE[_arm["loss_of"]]["mode"],
                                             RV.VARIANT_TABLE[_arm["loss_of"]]["mask_loss"]):
        raise RuntimeError(f"{_arm_name}: the arm table disagrees with {_arm['loss_of']}'s 021 row")
ORDER = tuple(ARMS)
CANDIDATES = tuple(v for v in ORDER if ARMS[v]["role"] == "candidate")
CONTROLS = tuple(v for v in ORDER if ARMS[v]["role"] == "control")
ROLES = {
    "revision": REVISION, "version": VERSION, "order": ORDER, "candidates": CANDIDATES, "controls": CONTROLS,
    "comparators": {"J0": "R0", "J1": "R1", "J2": "R1", "S2": "R1", "X2": "R1"},
    # card §5.1 item 3: J1, J2, S2 and X2 also need MAE <= 1.05 x J0 (the runner applies it to the arms named here);
    # the step comparisons: S2 against J2, X2 against S2 (the main one, card §3) and X2 against J2 reported too
    "previous": {"J1": "J0", "J2": "J1", "S2": "J2", "X2": "S2"},
    "also_against": {"X2": "J2"},
    "shell_gradient": {"J2": "kept", "S2": "kept", "X2": "kept"},
    "shell_gradient_factor": {"J2": 1.0, "S2": 1.0, "X2": 1.0},
    "tags": ("SEVEN_ARMS_TWO_FAMILIES_SAME_DRAWS", "S2_X2_TWO_STREAMS_LOCAL_ATTENTION_AFTER_DEC1",
             "X2_MSF_JCA_ORDER_CONCEPTUAL_ADAPTATION", "S2_X2_J2_LOSS"),
    "features": ("spec_check", "diagnostics", "a65", "jca_reading", "final_vs_r2"),
    "diagnostic_variants": ("J1", "J2", "S2", "X2"),
    "diagnostic_pairs": (("X2", "S2"), ("X2", "J2"), ("S2", "J2")),
    "cavity_pairs": (("X2", "S2"), ("X2", "J2"), ("S2", "J2")),
    "code": ("k1_021_a65.py", "k1_025_model.py", "k1_025_run.py"),
    "counts": {"planned_units": 96, "outputs": 70, "primary_outputs": 42, "traced_outputs": 42,
               "rows_with_bases": 78, "trained_variants": 7}}
JCA_ARMS = ("J2", "S2", "X2")
JCA_PAIRS = (("X2", "S2"), ("X2", "J2"), ("S2", "J2"))
# Card §5.4, one row per outcome (when every technical check holds); the reading never changes the selection.
TABLE_54 = {
    "X2_PASSES_S2_AND_J2_FAIL": (
        "supports that JCA helps pass the gate on this pilot; report each failure fixed and each new one; check J0/J1, "
        "R1, the pairing diagnostics and the worst image before considering any next step"),
    "X2_AND_S2_PASS_J2_FAILS": (
        "not shown that the cross exchange is needed to pass A2: two streams with self-attention sufficed for this "
        "test"),
    "X2_AND_J2_PASS": (
        "no gate benefit over the current baseline J2; if S2 fails, only the difference with S2 is recorded"),
    "S2_OR_J2_PASS_X2_FAILS": (
        "X2 is not chosen; check the cavity, the loss of signal, swollen labels and the propagation of errors"),
    "ALL_THREE_FAIL": (
        "the failure is recorded as it is: no window sweep, no new loss, no mixing with J4 to rescue the result"),
}
SCOPE_54 = ("card §5.4: one training run per arm on two TRAIN patches, one of them with rET; no voxel, slice, seed or "
            "swapped image is an independent patient; no population CI; the per-piece, per-direction and per-seed "
            "analyses are descriptive; no secondary test rescues A2")


# ------------------------------------------------------------------------------------------------ config ----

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


def _text(value):
    return isinstance(value, str) and bool(value.strip())


TOP = ("experiment", "version", "card", "card_revision", "approved", "scope", "oracle", "run_prefix", "run_tag",
       "inherit", "parent", "baseline", "variants", "architecture", "loss", "inputs_expected", "evaluation_021",
       "trace", "compute", "crosscheck", "output", "estimates")
VARIANT_KEYS = ("order", "mode", "mask_loss", "image_loss", "loss_of", "family", "routing", "candidates", "controls",
                "selection_order", "comparators", "previous", "also_against", "shell_gradient", "start")
ARCHITECTURE_KEYS = ("id", "arms", "rows", "block_after", "neighbourhood", "heads", "head_dim", "layernorm_eps",
                     "query_chunk_voxels", "block_seed", "query_sources", "order", "init", "parameters", "source")
ANCHOR_MAX_ABS = 1e-4  # card §5.3 anchors, locked by the researcher on 14/12/2026 (labels identical, each array)
ANCHOR_ARRAYS = ("image", "residual", "mask_probs")
ANCHOR_TOLERANCE_STATUS = (
    "locked by the researcher on 14/12/2026 (Codex review of 14/12/2026): labels and refiner_labels identical, the "
    "largest |difference| of image, residual and mask_probs each <= 1e-4, the same SHA-256 of noise, base and "
    "checkpoint; run on the same GPU type as CAPACITY, best in its runtime; never a substitute for S2's repeat error")
CROSSCHECK_KEYS = ("version", "run_tag", "drive_run", "arms", "aliases", "base_seed", "noise_seeds", "repeat",
                   "runs", "anchors", "anchor_tolerance", "direction", "border_mm", "noise", "requires", "controls")
EXP020_KEYS = ("backend_sha", "drive_run", "run_tag", "version", "scores_file", "scores_sha256", "device",
               "base_units", "role")


def variants_block():
    """The ``variants`` block the config must state, derived from ``ARMS`` and ``ROLES``."""
    return {"order": list(ORDER), "mode": {v: ARMS[v]["mode"] for v in ORDER},
            "mask_loss": {v: ARMS[v]["mask_loss"] for v in ORDER},
            "image_loss": {v: ARMS[v]["image_loss"] for v in ORDER},
            "loss_of": {v: ARMS[v]["loss_of"] for v in ORDER}, "family": {v: ARMS[v]["family"] for v in ORDER},
            "routing": {v: ARMS[v]["routing"] for v in ORDER if ARMS[v]["routing"]},
            "candidates": list(CANDIDATES), "controls": list(CONTROLS), "selection_order": list(CANDIDATES),
            "comparators": dict(ROLES["comparators"]), "previous": dict(ROLES["previous"]),
            "also_against": dict(ROLES["also_against"]), "shell_gradient": dict(ROLES["shell_gradient"])}


def validate_raw(raw):
    """The 025 file itself: exact keys and types, the arms (one table, ``ARMS``), the block of card §4, the loss of
    card §3, A2 unchanged and the §5.3 plan. A change needs a new version and RUN_TAG."""
    from . import k1_025_model as M25

    p = []
    if not _keys(p, raw, TOP, "$"):
        raise ValueError(f"The EXP-2026-025 config is malformed: {p}")
    if raw["experiment"] != EXPERIMENT or raw["version"] != VERSION or raw["card"] != CARD:
        raise ValueError("The EXP-2026-025 config differs from the card in: experiment, version or card")
    if raw["run_prefix"] != RUN_PREFIX or raw["run_tag"] != RUN_TAG:
        p.append(f"run prefix or tag (exactly {RUN_TAG})")
    for name in ("card_revision", "approved", "scope"):
        if not _text(raw[name]):
            p.append(f"{name} must be a nonempty text")
    o = raw["oracle"]
    if _keys(p, o, ("declared", "role", "pre_only_path", "inputs_with_post_information", "note"), "$.oracle") and (
            o["declared"] is not True or o["pre_only_path"] is not False or o["role"] != "oracle_train_scaffold"):
        p.append("the oracle role must be declared (oracle_train_scaffold, no PRE-only path)")
    i = raw["inherit"]
    if _keys(p, i, ("from", "sha256_lf", "blocks", "parent_blocks", "rule"), "$.inherit"):
        if i["from"] != "configs/experiments/EXP-2026-020.json" or not K21.HEX64.fullmatch(str(i["sha256_lf"])):
            p.append("inherit.from or inherit.sha256_lf")
        if tuple(i["blocks"]) != K21.INHERITED or tuple(i["parent_blocks"]) != ("k1", "pilot", "dataset"):
            p.append("inherited blocks (the same as EXP-2026-021's)")
    if _keys(p, raw["parent"], ("exp020",), "$.parent"):
        e = raw["parent"]["exp020"]
        if _keys(p, e, EXP020_KEYS, "$.parent.exp020"):
            if not K21.HEX40.fullmatch(str(e["backend_sha"])) or not K21.HEX64.fullmatch(str(e["scores_sha256"])):
                p.append("parent.exp020 hashes")
            if e["drive_run"] != ["EXP-2026-020", e["run_tag"]] or e["version"] != KR.VERSION:
                p.append("parent.exp020 run")
            if not _is_int(e["base_units"]) or e["base_units"] != 8:
                p.append("parent.exp020.base_units must be the integer 8")
    b = raw["baseline"]
    if _keys(p, b, (*BASELINE, "role"), "$.baseline") and (
            {k: b[k] for k in BASELINE} != BASELINE or not _text(b["role"])):
        p.append("baseline: EXP-2026-021 r2 as the card's §1 pins it (run, backend, config and its LF SHA-256)")
    v = raw["variants"]
    if _keys(p, v, VARIANT_KEYS, "$.variants"):
        expected = variants_block()
        wrong = sorted(k for k in expected if v[k] != expected[k])
        if wrong:
            p.append(f"variants: {wrong} differ from the arm table (card §3; S2/X2 keep J2's loss under their names)")
        if not _text(v["start"]):
            p.append("variants.start must be a nonempty text")
    a = raw["architecture"]
    if _keys(p, a, ARCHITECTURE_KEYS, "$.architecture"):
        if a["id"] != M25.ARCHITECTURE_ID or a["arms"] != ["S2", "X2"] or a["block_after"] != "dec1":
            p.append("architecture id, arms or block position (card §4.1: one block after dec1)")
        if a["neighbourhood"] != list(M25.NEIGHBOURHOOD) or a["heads"] != M25.HEADS or a["head_dim"] != 8 or (
                not _is_number(a["layernorm_eps"]) or float(a["layernorm_eps"]) != M25.LAYERNORM_EPS):
            p.append("the block of card §4.2: 3x3x3 neighbourhood, 2 heads of 8, LayerNorm eps 1e-5")
        if not _is_int(a["query_chunk_voxels"]) or a["query_chunk_voxels"] < 1:
            p.append("architecture.query_chunk_voxels must be a positive integer (locked before the run)")
        if not _is_int(a["block_seed"]) or a["block_seed"] != M25.BLOCK_SEED:
            p.append("architecture.block_seed must be 2026 (card §4.2)")
        if a["query_sources"] != {arm: M25.QUERY_SOURCES[M25.ROUTING_OF_ARM[arm]] for arm in ("S2", "X2")} or a[
                "order"] != {arm: M25.ORDER[M25.ROUTING_OF_ARM[arm]] for arm in ("S2", "X2")}:
            p.append("architecture query_sources or order (S2 self, X2 MSF's order with T_I before W_out)")
        if a["parameters"] != {"old_family": 492213, "two_stream": 494053, "block": 1840}:
            p.append("architecture.parameters (card §4.2: 492,213 -> 494,053, +1,840)")
        if not all(_text(a[k]) for k in ("rows", "init", "source")):
            p.append("architecture rows, init and source must be nonempty texts")
    loss = raw["loss"]
    if _keys(p, loss, ("piece_weight", "contrast_weight", "ce0", "cebal", "mse", "contrast", "ce_pieces",
                       "contrast_pieces", "both_off"), "$.loss") and (
            not (_is_number(loss["piece_weight"]) and _is_number(loss["contrast_weight"]))
            or (float(loss["piece_weight"]), float(loss["contrast_weight"])) != (0.05, 0.1)):
        p.append("the card's coefficients are w = 0.05 and lambda = 0.10 (J2's, fixed before the run)")
    x = raw["inputs_expected"]
    if _keys(p, x, ("P1", "N1", "contrast_post_tolerance", "source"), "$.inputs_expected"):
        for alias in ALIASES:
            _keys(p, x[alias], K21.EXPECTED_CASE, f"$.inputs_expected.{alias}")
    ev = raw["evaluation_021"]
    if _keys(p, ev, ("j0_mae_ratio_max", "absolute_cavity_max_L", "absolute_cavity_min_kappa", "drift_tolerance",
                     "rescore_tolerance", "compose_tolerance", "primary_per_variant", "rules"), "$.evaluation_021"):
        values = (ev["j0_mae_ratio_max"], ev["absolute_cavity_max_L"], ev["absolute_cavity_min_kappa"])
        if not all(_is_number(n) for n in values) or tuple(float(n) for n in values) != (1.05, 0.5, 0.3):
            p.append("A2 unchanged (card §5.1): 1.05 x J0, L <= 0.5, kappa >= 0.30")
        if (ev["drift_tolerance"], ev["rescore_tolerance"], ev["compose_tolerance"]) != (1e-9, 1e-9, 1e-6):
            p.append("tolerances (handoff §4.8)")
        if not _is_int(ev["primary_per_variant"]) or ev["primary_per_variant"] != 6:
            p.append("primary_per_variant")
    t = raw["trace"]
    if _keys(p, t, ("steps", "outputs", "stored", "use"), "$.trace") and (
            t["steps"] != [1, 10, 25, 40, 50] or not all(_is_int(s) for s in t["steps"])):
        p.append("trace steps are 1, 10, 25, 40, 50")
    c = raw["compute"]
    flags = ("deterministic_algorithms", "deterministic_warn_only", "cudnn_benchmark")
    if _keys(p, c, (*flags, "cublas_workspace_config", "note"), "$.compute") and (
            tuple(c[k] for k in flags) != (True, True, False) or not all(isinstance(c[k], bool) for k in flags)
            or c["cublas_workspace_config"] != ":4096:8"):
        p.append("compute flags must be 020's (deterministic warn-only, no cuDNN benchmark)")
    p += crosscheck_problems(raw["crosscheck"])
    out = raw["output"]
    if _keys(p, out, ("drive_base", "drive_run", "expect_in_base"), "$.output") and (
            out["drive_run"] != DRIVE_RUN or out["drive_base"] != ["RHUH-GBM", "synthesis"]
            or out["expect_in_base"] != ["EXP-2026-001"]):
        p.append("output folders (EXP-2026-025 under RHUH-GBM/synthesis)")
    est = raw["estimates"]
    if _keys(p, est, ("label", "basis", "minutes_with_cache", "minutes_if_bases_regenerated", "refiner_minutes_gpu",
                      "crosscheck_minutes_gpu", "outputs"), "$.estimates"):
        if est["label"] != "estimate, not a measurement":
            p.append("estimates.label must say they are estimates")
        if not _is_number(est["refiner_minutes_gpu"]) or est["refiner_minutes_gpu"] <= 0:
            p.append("estimates.refiner_minutes_gpu (020's base projection reads it)")
    if p:
        raise ValueError(f"The EXP-2026-025 config differs from the card in: {p}")
    return raw


def crosscheck_problems(x):
    """The §5.3 block: 4 arms x 2 cases x 4 noise combinations on base 44 plus one repeat of (11, 11) = 40 runs, the two
    diagonal anchors against CAPACITY's (noise 11, base 44) and (noise 44, base 44), the anchor tolerance."""
    p = []
    if not _keys(p, x, CROSSCHECK_KEYS, "$.crosscheck"):
        return p
    tag = f"{RUN_TAG}_crosscheck"
    if x["version"] != "k1-025-jca-crosscheck-v1" or x["run_tag"] != tag or x["drive_run"] != [*DRIVE_RUN, tag]:
        p.append(f"crosscheck version, tag ({tag}) or Drive folder")
    if x["arms"] != ["R1", "J2", "S2", "X2"] or x["aliases"] != list(ALIASES):
        p.append("crosscheck arms R1, J2, S2, X2 on P1 and N1 (card §5.3)")
    if x["base_seed"] != 44 or x["noise_seeds"] != [11, 44] or x["repeat"] != [11, 11]:
        p.append("crosscheck base 44, noise seeds 11 and 44, the repeat (11, 11)")
    if not _is_int(x["runs"]) or x["runs"] != len(x["arms"]) * len(x["aliases"]) * (len(x["noise_seeds"]) ** 2 + 1):
        p.append("crosscheck runs must be 4 x 2 x (4 + 1) = 40")
    if x["anchors"] != [{"noise_r": 11, "noise_m": 11, "capacity_noise": 11, "capacity_base": 44},
                        {"noise_r": 44, "noise_m": 44, "capacity_noise": 44, "capacity_base": 44}]:
        p.append("crosscheck anchors: (11, 11) against CAPACITY (noise 11, base 44), (44, 44) against (44, 44)")
    tol = x["anchor_tolerance"]
    if _keys(p, tol, ("labels_identical", "max_abs_difference", "arrays", "status"), "$.crosscheck.anchor_tolerance"):
        if tol["labels_identical"] is not True:
            p.append("crosscheck anchor tolerance: labels_identical must be true (locked on 14/12/2026)")
        if not _is_number(tol["max_abs_difference"]) or float(tol["max_abs_difference"]) != ANCHOR_MAX_ABS:
            p.append(f"crosscheck anchor tolerance: max_abs_difference must be {ANCHOR_MAX_ABS} (locked on 14/12/2026)")
        if tol["arrays"] != list(ANCHOR_ARRAYS) or tol["status"] != ANCHOR_TOLERANCE_STATUS:
            p.append("crosscheck anchor tolerance arrays (image, residual, mask_probs) and its locked status text")
    if x["direction"] != "44 minus 11" or not _is_number(x["border_mm"]) or float(x["border_mm"]) != 1.0:
        p.append("crosscheck direction (44 minus 11) and the 1 mm border")
    if not all(_text(x[k]) for k in ("noise", "requires", "controls")):
        p.append("crosscheck noise, requires and controls must be nonempty texts")
    return p


def check_effective(cfg):
    """The inherited blocks against what card §3 states: the trunk width the block needs, the budget, the schedule,
    the sampled pairs and the bases (020's values; a change of 020 that moved them is refused here)."""
    r, t, s, a = cfg["refiner"], cfg["training"], cfg["sampling"], cfg["architecture"]
    p = []
    if r["width"] != a["heads"] * a["head_dim"] or r["condition_channels"] != 4:
        p.append("the trunk width must be 2 heads x 8 (16) and the condition 4 channels")
    if (t["seed"], t["updates"], t["batch"], t["learning_rate"], t["weight_decay"], t["grad_clip_norm"]) != (
            2026, 1200, 2, 0.0003, 0.01, 1.0) or t["optimizer"] != "AdamW":
        p.append("training budget (card §3: seed 2026, 1200 updates, batch [P1, N1], AdamW 3e-4, wd 0.01, clip 1.0)")
    if (r["timesteps"], r["sample_steps"]) != (100, 50):
        p.append("cosine schedule of 100 steps and 50 DDIM steps (card §3)")
    if s["seeds"] != [11, 22, 33] or s["descriptive_seed"] != 44 or s["descriptive_pairs"] != [[44, 44], [11, 44]]:
        p.append("the (noise, base) pairs: (11, 11), (22, 22), (33, 33), descriptive (44, 44) and (11, 44)")
    if list(cfg["base"]["seeds"]) != [11, 22, 33] or cfg["base"]["descriptive_seed"] != 44:
        p.append("the K1 base seeds 11, 22, 33 and 44")
    if r["presence"] != {"P1": 1.0, "N1": 0.0}:
        p.append("the presence flag h of P1/N1 is 1/0 (card §2)")
    if p:
        raise ValueError(f"The effective EXP-2026-025 config differs from card §3 in: {p}")
    return cfg


def load_config(repo_root="."):
    """The effective 025 config: the strict file, EXP-2026-020's config checked by its LF SHA-256 and its own
    validator, EXP-2026-021 r2's config checked by the LF SHA-256 of card §1 (the A0 table and 020's run must be its
    own, word for word), and the inherited blocks."""
    repo = Path(repo_root)
    raw = validate_raw(K21.strict_json((repo / CONFIG).read_text(encoding="utf-8")))
    parent = repo / raw["inherit"]["from"]
    if KR.lf_sha256(parent) != raw["inherit"]["sha256_lf"]:
        raise ValueError("EXP-2026-020's config differs from the LF SHA-256 the 025 config pins")
    cfg020 = KR.validate_config(K21.strict_json(parent.read_text(encoding="utf-8")))
    baseline = repo / raw["baseline"]["config"]
    if KR.lf_sha256(baseline) != raw["baseline"]["config_sha256_lf"]:
        raise ValueError("EXP-2026-021 r2's config differs from the LF SHA-256 card §1 pins")
    r2 = K21.strict_json(baseline.read_text(encoding="utf-8"))
    if raw["inputs_expected"] != r2["inputs_expected"]:
        raise ValueError("inputs_expected must be EXP-2026-021 r2's A0 table word for word")
    if raw["parent"]["exp020"] != r2["parent"]["exp020"] or raw["inherit"]["sha256_lf"] != r2["inherit"]["sha256_lf"]:
        raise ValueError("the 020 parent and its config hash must be EXP-2026-021 r2's")
    if raw["compute"] != r2["compute"] or raw["trace"]["steps"] != r2["trace"]["steps"]:
        raise ValueError("the compute flags and the trace steps must be EXP-2026-021 r2's")
    cfg = K21.effective_config(raw, cfg020)
    return check_effective(cfg)


# ------------------------------------------------------------------------------------------------ adapter ----

def _own(cfg):
    if not isinstance(cfg, dict) or cfg.get("experiment") != EXPERIMENT or cfg.get("version") != VERSION:
        raise ValueError(f"not an {EXPERIMENT} {VERSION} config")
    return cfg


def _arm(variant):
    if variant not in ARMS:
        raise ValueError(f"{variant!r} is not an arm of {EXPERIMENT} ({list(ARMS)})")
    return ARMS[variant]


def roles(cfg):
    """The role table (the keys of a ``k1_021_revisions`` entry), for this experiment's version only."""
    _own(cfg)
    return copy.deepcopy(ROLES)


def spec_of(cfg, variant):
    """An arm's loss spec. R0..J2: their r2 specs from 021's validator. S2/X2: J2's r2 loss fields under their own
    name, checked by ``check_spec`` (021's ``variant_spec`` never sees S2 or X2)."""
    _own(cfg)
    arm = _arm(variant)
    weights = {"piece_weight": cfg["loss"]["piece_weight"], "contrast_weight": cfg["loss"]["contrast_weight"]}
    borrowed = CL.variant_spec(arm["loss_of"], **weights, version=PARENT_VERSION)
    if arm["family"] == OLD_FAMILY:
        return borrowed
    spec = {**borrowed, "variant": variant}
    if spec["mode"] != arm["mode"]:
        raise ValueError(f"{variant}: the borrowed loss has mode {spec['mode']}, the arm {arm['mode']}")
    CL.check_spec(spec)
    return spec


def code_files(cfg):
    """The run identity's code: the 021 runner's files plus A6.5 and this experiment's two modules."""
    _own(cfg)
    return tuple(dict.fromkeys((*K21.CODE, *ROLES["code"])))


def validate_run_tag(cfg, run_tag):
    """020's pattern, this experiment's prefix and exactly its registered tag."""
    _own(cfg)
    R.validate_run_tag(run_tag)
    if cfg["run_prefix"] != RUN_PREFIX or not run_tag.startswith(RUN_PREFIX):
        raise ValueError(f"RUN_TAG must start with {RUN_PREFIX}")
    if run_tag != RUN_TAG:
        raise ValueError(f"RUN_TAG of {EXPERIMENT} r1 must be exactly {RUN_TAG}")
    return run_tag


def build_model(cfg, variant):
    """The arm's model on the CPU: the 020 refiner for the old family, S2/X2 from ``k1_025_model``."""
    from . import k1_025_model as M25
    from . import k1_joint_refine_model as M

    _own(cfg)
    arm = _arm(variant)
    width, seed = int(cfg["refiner"]["width"]), int(cfg["training"]["seed"])
    if arm["family"] == OLD_FAMILY:
        return M.build_refiner(width, seed=seed)
    a = cfg["architecture"]
    return M25.build_two_stream(variant, width, seed=seed, block_seed=int(a["block_seed"]),
                                chunk=int(a["query_chunk_voxels"]))


def _architecture_id(arm):
    return NEW_ARCHITECTURE_ID if arm["family"] == NEW_FAMILY else OLD_ARCHITECTURE_ID


def start_record(cfg, variant, model):
    """The start of an arm (card §6): the whole-model hash, the family, the hash of the shared trunk with its two
    heads, the block's hash (S2/X2) and whether the image head starts at zero."""
    from . import k1_025_model as M25
    from . import k1_joint_refine_model as M

    _own(cfg)
    arm = _arm(variant)
    head = model.trunk.image_head
    two = arm["family"] == NEW_FAMILY
    return {"start_sha256": M.state_sha256(model), "family": arm["family"], "architecture_id": _architecture_id(arm),
            "routing": arm["routing"], "shared_start_sha256": M25.shared_sha256(model),
            "block_start_sha256": M25.block_sha256(model) if two else None,
            "zero_image_head": bool(not head.weight.detach().any() and not head.bias.detach().any()),
            "start_parameters": M.parameter_count(model)}


def check_starts(cfg, records):
    """Problems of the arms' starts (train, resume and rescore): one start hash per family, one block hash for S2/X2,
    the same trunk-and-heads hash in both families, the zero image head; a missing field is a problem, never a pass.
    The draw stream (one for all seven arms) is the runner's check."""
    _own(cfg)
    problems, starts, shared, blocks = [], {}, set(), set()
    for record in records:
        variant = record.get("variant")
        if variant not in ARMS:
            problems.append(f"{variant!r} is not an arm of {EXPERIMENT}")
            continue
        arm = ARMS[variant]
        absent = [k for k in ("start_sha256", "family", "shared_start_sha256", "architecture_id")
                  if not record.get(k)]
        if absent:
            problems.append(f"{variant}: the start record lacks {absent}")
            continue
        if record["family"] != arm["family"] or record["architecture_id"] != _architecture_id(arm):
            problems.append(f"{variant}: family or architecture {record['family']}/{record['architecture_id']} is "
                            f"not {arm['family']}/{_architecture_id(arm)}")
        if record.get("routing") != arm["routing"]:
            problems.append(f"{variant}: routing {record.get('routing')!r} is not {arm['routing']!r}")
        if record.get("zero_image_head") is not True:
            problems.append(f"{variant}: the image head does not start at zero")
        starts.setdefault(arm["family"], set()).add(record["start_sha256"])
        shared.add(record["shared_start_sha256"])
        if arm["family"] == OLD_FAMILY and record["shared_start_sha256"] != record["start_sha256"]:
            problems.append(f"{variant}: the 020 refiner's trunk hash must be its whole-model hash")
        if arm["family"] == NEW_FAMILY:
            if not record.get("block_start_sha256"):
                problems.append(f"{variant}: the start record lacks block_start_sha256")
            else:
                blocks.add(record["block_start_sha256"])
    for family, hashes in sorted(starts.items()):
        if len(hashes) > 1:
            problems.append(f"the {family} arms start from different weights")
    if len(shared) > 1:
        problems.append("the shared trunk and heads start differently across the arms (one hash in both families)")
    if len(blocks) > 1:
        problems.append("S2 and X2 start from different block tensors")
    return problems


def model_code_sha256():
    """LF SHA-256 of the model code this process runs (the files beside this module)."""
    here = Path(__file__).resolve().parent
    return {f"rhuh_synthesis/{name}": KR.lf_sha256(here / name) for name in MODEL_CODE}


def checkpoint_meta(cfg, variant, *, identity):
    """The metadata a checkpoint of ``variant`` must carry in this run (card §6), JSON-plain; ``step`` and
    ``model_config`` are added when it is saved."""
    from . import k1_025_model as M25

    _own(cfg)
    arm = _arm(variant)
    two, a = arm["family"] == NEW_FAMILY, cfg["architecture"]
    routing = arm["routing"]
    meta = {"experiment": EXPERIMENT, "version": cfg["version"], "arm": variant, "family": arm["family"],
            "architecture_id": _architecture_id(arm), "routing": routing,
            "query_sources": M25.QUERY_SOURCES[routing] if two else None,
            "order": M25.ORDER[routing] if two else None, "block_after": "dec1" if two else None,
            "neighbourhood": list(M25.NEIGHBOURHOOD) if two else None, "heads": a["heads"] if two else None,
            "head_dim": a["head_dim"] if two else None,
            "query_chunk_voxels": a["query_chunk_voxels"] if two else None,
            "block_seed": a["block_seed"] if two else None, "width": cfg["refiner"]["width"],
            "loss": spec_of(cfg, variant), "seed": cfg["training"]["seed"], "updates": cfg["training"]["updates"],
            "identity": identity, "code_sha256": model_code_sha256(),
            "source_sha256": R._json_sha(K21.parent_hashes(cfg)), "config_sha256": R._json_sha(cfg)}
    return K21._plain(meta)


def save_checkpoint(path, model, optimizer, *, cfg, variant, step, identity):
    """Write a new checkpoint (never replaces one) with the arm's metadata; returns its SHA-256."""
    import hashlib

    import torch

    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path.name}: a checkpoint is never rewritten")
    meta = {**checkpoint_meta(cfg, variant, identity=identity), "step": int(step),
            "model_config": K21._plain(model.config)}
    buffer = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": None if optimizer is None else optimizer.state_dict(),
                "meta": meta}, buffer)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buffer.getvalue())
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def read_checkpoint_meta(path, *, device="cpu"):
    """The metadata of a checkpoint (no model is built); ValueError when it has none."""
    import torch

    payload = torch.load(Path(path), map_location=device, weights_only=True)
    meta = payload.get("meta") if isinstance(payload, dict) else None
    if not isinstance(meta, dict) or "model" not in payload:
        raise ValueError(f"{Path(path).name} has no {EXPERIMENT} metadata: refused before loading")
    return payload, meta


def load_checkpoint(path, *, cfg, variant, device, identity):
    """``(model, meta)``: the metadata is compared with this run's before any tensor is loaded; then the arm's model is
    built from its own spec and loaded strictly (an S2 file never loads as X2, nor a 020 refiner as S2)."""
    payload, meta = read_checkpoint_meta(path, device=device)
    expected = checkpoint_meta(cfg, variant, identity=identity)
    differ = sorted(k for k in set(expected) | (set(meta) - {"step", "model_config"})
                    if meta.get(k, "<missing>") != expected.get(k, "<missing>"))
    if differ or not _is_int(meta.get("step")):
        raise ValueError(f"{Path(path).name} belongs to another arm, architecture, loss, code, config or run: it "
                         f"differs in {differ or ['step']}")
    model = build_model(cfg, variant)
    if K21._plain(model.config) != meta.get("model_config"):
        raise ValueError(f"{Path(path).name}: the stored model config differs from {variant}'s")
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval(), meta


def _probe(model, *, open_projection):
    """The model's outputs on a fixed CPU-drawn input (W_out set to a fixed matrix first when ``open_projection``)."""
    import torch

    parameter = next(model.parameters())
    device, dtype = parameter.device, parameter.dtype
    generator = torch.Generator().manual_seed(2025)
    state = torch.randn((1, 5, *PROBE_SHAPE), generator=generator).to(device=device, dtype=dtype)
    condition = torch.rand((1, int(model.condition_channels), *PROBE_SHAPE), generator=generator).to(device, dtype)
    probe = model
    if open_projection:
        probe = copy.deepcopy(model)
        width = probe.block.out.weight.shape[0]
        with torch.no_grad():
            probe.block.out.weight.copy_(torch.randn((width, width), generator=generator).to(device, dtype) * 0.5)
            probe.block.out.bias.copy_(torch.randn((width,), generator=generator).to(device, dtype) * 0.1)
    probe.eval()
    with torch.no_grad():
        out = probe(state, torch.tensor([37], device=device), condition,
                    torch.ones((1, 1), device=device, dtype=dtype))
    return {name: value.detach().float().cpu() for name, value in out.items()}


def verify_reload(model, reloaded, meta, *, cfg, variant, step, identity):
    """Problems of a reload: the metadata (arm, step, identity, routing), the model type and config, the weights and
    the forward on a probe; for S2/X2 also with W_out opened in both copies, so that a routing swap is caught when
    the stored tensors are the same (W_out = 0 makes S2 and X2 equal)."""
    from .k1_joint_refine_model import same_weights

    _own(cfg)
    arm = _arm(variant)
    problems = []
    if meta.get("arm") != variant or meta.get("step") != int(step) or meta.get("identity") != identity:
        problems.append("the checkpoint's arm, step or identity is not this run's")
    if type(model) is not type(reloaded) or K21._plain(model.config) != K21._plain(reloaded.config):
        problems.append("the reloaded model has another type or config (architecture or routing)")
    if arm["family"] == NEW_FAMILY and (getattr(reloaded, "block", None) is None
                                        or reloaded.block.routing != arm["routing"]
                                        or model.block.routing != arm["routing"]):
        problems.append(f"{variant}: the block's routing is not {arm['routing']}")
    if reloaded.training:
        problems.append("the reloaded model is not in eval mode")
    if problems:
        return problems
    if not same_weights(model, reloaded):
        problems.append("the reloaded weights differ")
    opened = (False, True) if arm["family"] == NEW_FAMILY else (False,)
    for open_projection in opened:
        a, b = _probe(model, open_projection=open_projection), _probe(reloaded, open_projection=open_projection)
        worst = max(float((a[k] - b[k]).abs().max()) for k in a)
        if worst > RELOAD_TOLERANCE:
            problems.append(f"the forward after reload differs by {worst:.3g}"
                            + (" with W_out opened (routing)" if open_projection else ""))
    return problems


# ---------------------------------------------------------------------------------------- card §5.4 ----

def jca_reading(decision):
    """Card §5.4: the row of the decision table from the A2 readings of J2, S2 and X2 (the runner's, unchanged), with
    what it allows. Not readable when the run is BLOCKED or one of the three has no complete A2 reading (BLOCKED or
    INCONCLUSIVE). The architecture choice waits for the S2 negative control and the mechanism for the §5.3
    cross-check; the pairing conclusion (Q14) is read there too. Never changes the selection."""
    variants = decision.get("variants") or {}
    head = {"rule": "card §5.4", "arms": list(JCA_ARMS), "selection_order": list(CANDIDATES),
            "selection": decision.get("selection"),
            "classifications": {v: (variants.get(v) or {}).get("classification") for v in JCA_ARMS},
            "decisions": {v: (variants.get(v) or {}).get("decision") for v in JCA_ARMS},
            "target_fit": "the A2 gates of the seven arms (variants, comparisons, selection)",
            "pairing": ("not read here: Q14 (descriptive.swapped) only when it passes its own rule, with the §5.3 "
                        "cross-check (k1_025_crosscheck); sensitivity there is not pairing evidence"),
            "architecture_choice": ("PENDING_S2_NEGATIVE_CONTROL: the §5.3 cross-check must show S2's control before "
                                    "this reading may choose an architecture"),
            "mechanism": "BLOCKED_UNTIL_CROSSCHECK: no mechanism is read from the A2 table alone",
            "scope": SCOPE_54}
    if decision.get("decision") == "BLOCKED":
        return {**head, "status": "NOT_READABLE", "row": None, "reading": None,
                "reason": f"the run is BLOCKED ({str(decision.get('reason'))[:200]})"}
    missing = sorted(v for v, label in head["classifications"].items() if label in (None, "BLOCKED", "INCONCLUSIVE"))
    if missing:
        return {**head, "status": "NOT_READABLE", "row": None, "reading": None,
                "reason": f"no complete A2 reading for {missing}"}
    passed = {v: head["classifications"][v] == "JOINT_CAPACITY_ONLY" for v in JCA_ARMS}
    if passed["X2"]:
        row = ("X2_AND_J2_PASS" if passed["J2"] else
               "X2_AND_S2_PASS_J2_FAILS" if passed["S2"] else "X2_PASSES_S2_AND_J2_FAIL")
    else:
        row = "S2_OR_J2_PASS_X2_FAILS" if passed["S2"] or passed["J2"] else "ALL_THREE_FAIL"
    out = {**head, "status": "READ", "row": row, "reading": TABLE_54[row], "passed": passed, "reason": None}
    if row == "X2_AND_J2_PASS" and not passed["S2"]:
        out["note"] = "S2 fails: only the difference with S2 is recorded"
    return out


def _arm_values(row, alias):
    """The numbers the X2-S2, X2-J2 and S2-J2 comparisons read from one primary output's stored readings."""
    if row is None or not row.get("finite"):
        return None
    out = {"mae_to_post": row["base_guard"]["mae_to_post"], "L": row["cavity"]["L"], "kappa": row["cavity"]["kappa"]}
    if alias == "P1":
        out.update(id3_dice=row["labels"]["id3_dice"], id3_fp_voxels=row["labels"]["id3_fp_voxels"],
                   predicted_id3_voxels=row["labels"]["predicted_id3_voxels"])
        for c in row["labels"]["components"]:
            if c["eligible"]:
                n = c["component"]
                out.update({f"piece{n}_recall": c["recall"], f"piece{n}_dice": c["component_dice"],
                            f"piece{n}_generated_voxels": c["generated_voxels"]})
        for c in row["image_at_components"]["components"]:
            if c["status"] != "NA":
                n = c["component"]
                out.update({f"piece{n}_contrast": c["output_contrast"], f"piece{n}_ratio": c["magnitude_ratio"],
                            f"piece{n}_same_sign": c["same_sign"]})
    else:
        out["n1_id3_voxels"] = row["negative"]["id3_voxels"]
    return out


def jca_comparisons(rows):
    """Card §3 and §5.2: X2-S2 (the main comparison), X2-J2 and S2-J2 per case and primary seed, signed new minus
    old on the stored readings; None where a value is missing. Descriptive; X2-J2 alone never credits JCA."""
    keyed = {v: KM._rows(rows, v)[0] for v in JCA_ARMS}
    out = []
    for alias in ALIASES:
        for seed in SEEDS:
            values = {v: _arm_values(keyed[v].get((alias, seed)), alias) for v in JCA_ARMS}
            differences = {}
            for new, old in JCA_PAIRS:
                a, b = values[new], values[old]
                if a is None or b is None:
                    differences[f"{new}-{old}"] = None
                    continue
                differences[f"{new}-{old}"] = {
                    k: (None if a[k] is None or b[k] is None else
                        (int(a[k]) - int(b[k]) if isinstance(a[k], bool) else a[k] - b[k]))
                    for k in sorted(set(a) & set(b))}
            out.append({"alias": alias, "seed": int(seed), "values": values, "differences": differences})
    return {"pairs": [f"{a}-{b}" for a, b in JCA_PAIRS], "rows": out,
            "note": ("descriptive, same case and seed, new minus old; booleans as 1/0; the main comparison is X2-S2 "
                     "(card §3)")}


def decision_extras(*, cfg, roles, rows, decision, rule, rule021, **_):
    """The adapter's part of the decision: the §5.4 reading and the three comparisons (keys the decision lacks)."""
    _own(cfg)
    del roles, rule, rule021
    return {"jca_reading": jca_reading(decision), "jca_comparisons": jca_comparisons(rows)}


# ------------------------------------------------------------------------------------------- run helpers ----

def plan(cfg=None, repo_root="."):
    """The CAPACITY plan (the runner's, with this experiment's arms and counts)."""
    return K21.plan(cfg if cfg is not None else load_config(repo_root))


def prepare(*, api, repo_root, resume=False, drive_rhuh="/content/drive/MyDrive/RHUH-GBM", local_root=LOCAL_ROOT,
            say=print, run_tag=RUN_TAG):
    """Colab: the runner's ``prepare`` with this experiment's loaded config (its own WORK, local root, tag, journal
    and Drive folder ``EXP-2026-025/EXP-2026-025_jca_capacity_r1``)."""
    cfg = load_config(repo_root)
    return K21.prepare(api=api, repo_root=repo_root, run_tag=run_tag, resume=resume, drive_rhuh=drive_rhuh,
                       local_root=local_root, say=say, config=cfg)


def prepare_local(*, repo_root, data_root, k1_record_path, output_root, resume=False, exp020_root=None, say=print,
                  run_tag=RUN_TAG):
    """The declared local mode (phase G on a machine holding the data; no Drive; LOCAL_VERIFIED only)."""
    cfg = load_config(repo_root)
    return K21.prepare_local(repo_root=repo_root, run_tag=run_tag, data_root=data_root,
                             k1_record_path=k1_record_path, output_root=output_root, resume=resume,
                             exp020_root=exp020_root, say=say, config=cfg)


run_phase, needs_models, load_models = K21.run_phase, K21.needs_models, K21.load_models
summarize, show, publish_pending = K21.summarize, K21.show, K21.publish_pending
show_decision_table, rescore_folder, score_folder = K21.show_decision_table, K21.rescore_folder, K21.score_folder


def _committed(state):
    """The committed CAPACITY files of a run state: decision, scores, descriptive and diagnostics (or None)."""
    entry = state.completed.get(("decision", "capacity"))
    if entry is None or entry.get("status") != "COMPLETE":
        return None

    def read(name):
        return json.loads(R._local(state, entry[name]).read_text(encoding="utf-8")) if entry.get(name) else None

    return {"decision": read("path"), "rows": read("scores"), "descriptive": read("descriptive"),
            "diagnostics": read("diagnostics")}


def _table(state, lines, digits=4):
    if not lines:
        return
    try:
        import pandas as pd
        from IPython.display import display

        display(pd.DataFrame(lines).round(digits))
    except ImportError:
        for line in lines:
            state.say(" | ".join(f"{k} {KR._short(v, digits) if isinstance(v, float) else v}" for k, v in line.items()))


def piece_signal_lines(rows):
    """Per arm and primary P1 seed and eligible piece: generated size, recall, Dice and the signed contrast ratio."""
    lines = []
    for variant in ORDER:
        keyed = KM._rows(rows, variant)[0]
        for seed in SEEDS:
            row = keyed.get(("P1", seed))
            if row is None or not row.get("finite"):
                lines.append({"variant": variant, "seed": seed, "piece": None, "note": "missing or not finite"})
                continue
            image = {c["component"]: c for c in row["image_at_components"]["components"] if c["status"] != "NA"}
            for c in row["labels"]["components"]:
                if not c["eligible"]:
                    continue
                d = image.get(c["component"], {})
                lines.append({"variant": variant, "seed": seed, "piece": c["component"],
                              "generated_voxels": c["generated_voxels"], "recall": c["recall"],
                              "dice": c["component_dice"], "contrast_out": d.get("output_contrast"),
                              "contrast_post": d.get("post_contrast"), "ratio": d.get("magnitude_ratio"),
                              "same_sign": d.get("same_sign")})
    return lines


def swap_lines(descriptive, diagnostics):
    """Q14 (the 3 x 3 of 020, stored in ``descriptive.swapped``) and A6.5b's two 2 x 2 tables per arm and case."""
    lines = []
    a65 = ((diagnostics or {}).get("a65") or {}).get("summary") or {}
    for variant in ORDER:
        for alias in ALIASES:
            q14 = ((descriptive or {}).get("swapped") or {}).get(f"{variant}|{alias}") or {}
            check = (q14.get("check") or {}).get("id3_shell_contrast") or {}
            line = {"variant": variant, "alias": alias, "q14_status": q14.get("status"),
                    "q14_reason": q14.get("reason"), "q14_id3_status": check.get("status"),
                    "q14_id3_discriminates": check.get("discriminates")}
            for name, swap in (((a65.get(variant) or {}).get(alias) or {}).get("swaps") or {}).items():
                metric = (swap.get("id3_shell_contrast") or {}) if swap.get("status") == "OK" else {}
                line[f"{name}_status"] = swap.get("status")
                line[f"{name}_id3_wins_losses_ties"] = (
                    None if not metric else f"{metric.get('wins')}/{metric.get('losses')}/{metric.get('ties')}")
            lines.append(line)
    return lines


def boundary_lines(diagnostics):
    """A6.5a: per arm, P1 seed and eligible piece the false positives by distance band and reference label."""
    lines = []
    a65 = ((diagnostics or {}).get("a65") or {}).get("summary") or {}
    for variant in ORDER:
        for row in ((a65.get(variant) or {}).get("P1") or {}).get("boundary") or []:
            lines.append({"variant": variant, **row})
    return lines


def show_capacity(state):
    """Notebook: A2 per arm and seed (L, kappa, guards, P1 Dice, N1 ID 3), the §5.4 reading, X2-S2/X2-J2/S2-J2, the
    piece signal, A6.5a's boundary false positives and the swaps (Q14 and A6.5b). Display only."""
    files = _committed(state)
    if files is None:
        state.say("No CAPACITY decision yet: run phase CAPACITY first")
        return None
    K21.show_decision_table(state)
    decision = files["decision"]
    reading = decision.get("jca_reading") or {}
    state.say(f"Card §5.4: {reading.get('status')} {reading.get('row')} - {reading.get('reading') or reading.get('reason')}")
    state.say(f"  {reading.get('architecture_choice')}; {reading.get('mechanism')}")
    lines = []
    for entry in (decision.get("jca_comparisons") or {}).get("rows", []):
        for pair, values in (entry.get("differences") or {}).items():
            lines.append({"alias": entry["alias"], "seed": entry["seed"], "pair": pair,
                          **({} if values is None else values)})
    state.say("X2-S2, X2-J2, S2-J2 (new minus old, same case and seed):")
    _table(state, lines)
    state.say("Piece signal (P1, step 50):")
    _table(state, piece_signal_lines(files["rows"]))
    state.say("Boundary false positives (A6.5a, P1):")
    _table(state, boundary_lines(files["diagnostics"]))
    state.say("Swaps (Q14 and A6.5b):")
    _table(state, swap_lines(files["descriptive"], files["diagnostics"]))
    a65 = (files["diagnostics"] or {}).get("a65") or {}
    if a65.get("status") != "OK":
        state.say(f"A6.5: {a65.get('status')} (first problems {(a65.get('problems') or [])[:3]})")
    return files


K21.register_experiment(EXPERIMENT, sys.modules[__name__])
