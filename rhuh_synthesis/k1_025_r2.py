"""EXP-2026-025 r2 (card ``experiments/registry/EXP-2026-025.md`` §9): the adapter through which EXP-2026-021's runner
(``k1_021_run``) runs the eight arms R0, J0, R1, J1, J2, SSS, SSJ, JJJ, registered for the config version
``k1-025-jca-v2`` only. r1 (``k1_025_run``, version ``k1-025-jca-v1``) is not changed: its config, tag, checkpoints,
adapter, CLI and rescoring stay as they are; this module reuses its generic helpers and nothing of its tables.

What r2 changes (card §9, nothing else):

- The new family ``three_block_local_attention`` (``k1_025_r2_model``): the same trunk and heads, three
  ``LocalJointAttention`` blocks after enc2 (2 mm), middle (4 mm) and dec1 (1 mm), routed per arm: SSS (self at all
  three, the mandatory negative control), SSJ (joint at dec1 only, the main control), JJJ (joint at all three). The
  three arms take J2's r2 loss (CEbal w = 0.05 + MSE + 0.10 Lcontrast, shell gradient g = 1) under their own names.
- The role table: selection J0 -> J1 -> J2 -> SSS -> SSJ -> JJJ, every candidate against R1 except J0 (R0), the J0
  guard for J1, J2, SSS, SSJ, JJJ, the step comparisons SSS-J2, SSJ-SSS, JJJ-SSJ (the main one) and JJJ-J2; the
  early drift check after R0 and J0 (``early_drift``, run by the runner, card §9.3 item 2).
- Checkpoints carry every block's position, routing, shape, heads and chunk; a reload is compared on a probe with
  each block's output projection opened, so a routing swap is caught when the stored tensors are identical.
- The card §9.4 reading (``jca_reading``) in two parts: the A2 part (JJJ against SSJ, with J2 and SSS named) and the
  Q14 pairing part, read only when JJJ and SSJ both pass A2; the six comparisons JJJ-SSJ, SSJ-SSS, JJJ-SSS, SSS-J2,
  SSJ-J2, JJJ-J2 (descriptive). Neither changes the runner's selection.

Two TRAIN patches, oracle scaffold, capacity only; synthetic images and labels are not ground truth. No patient ID is
printed or written here.
"""
from __future__ import annotations

import copy
import io
import sys
from pathlib import Path

from . import k1_021_revisions as RV
from . import k1_021_run as K21
from . import k1_025_run as K25
from . import k1_component_loss as CL
from . import k1_joint_refine_metrics as KM
from . import k1_joint_refine_run as KR
from . import skeleton_test_run as R

EXPERIMENT = K25.EXPERIMENT
VERSION = "k1-025-jca-v2"
REVISION = "EXP-2026-025-r2"
CARD = K25.CARD
CONFIG = "configs/experiments/EXP-2026-025-r2.json"
RUN_PREFIX = K25.RUN_PREFIX
RUN_TAG = "EXP-2026-025_jca_capacity_r2"
CROSSCHECK_TAG = f"{RUN_TAG}_crosscheck"
DRIVE_RUN = list(K25.DRIVE_RUN)
LOCAL_ROOT = "/content/k1_025_r2"
PARENT_VERSION = K25.PARENT_VERSION
OLD_FAMILY, NEW_FAMILY = K25.OLD_FAMILY, "three_block_local_attention"
OLD_ARCHITECTURE_ID = K25.OLD_ARCHITECTURE_ID
NEW_ARCHITECTURE_ID = "k1-025-r2-three-block-local-attention-v1"  # == k1_025_r2_model.ARCHITECTURE_ID
MODEL_CODE = ("k1_025_r2_model.py", "k1_025_model.py", "k1_joint_refine_model.py", "joint_pixel3d.py")
RELOAD_TOLERANCE = K25.RELOAD_TOLERANCE
PROBE_SHAPE = (8, 8, 8)  # grids 8x8x8, 4x4x4 and 2x2x2 at the three positions
ALIASES = KR.ALIASES
SEEDS = KM.DECISION_SEEDS
BASELINE = dict(K25.BASELINE)
POSITIONS = ("enc2", "middle", "dec1")  # == k1_025_r2_model.POSITIONS (no torch import here)
NEW_ARMS = ("SSS", "SSJ", "JJJ")
_LETTER = {"S": "self", "J": "joint"}
ROUTING = {arm: {position: _LETTER[letter] for position, letter in zip(POSITIONS, arm)} for arm in NEW_ARMS}
BLOCK_PARAMETERS = {"enc2": 7264, "middle": 28864, "dec1": 1840}  # 7C^2 + 3C for C = 32, 64, 16 (card §9.2)
PARAMETERS = {"old_family": 492213, "three_block": 530181, "blocks": BLOCK_PARAMETERS}
WIDTH_FACTOR = {"enc2": 2, "middle": 4, "dec1": 1}
GRID_STEP_MM = {"enc2": 2, "middle": 4, "dec1": 1}
PATCH_ZYX = (16, 48, 48)

ARMS = {name: dict(K25.ARMS[name]) for name in ("R0", "J0", "R1", "J1", "J2")}
for _name in NEW_ARMS:
    ARMS[_name] = {"family": NEW_FAMILY, "mode": "joint", "mask_loss": "CEbal", "loss_of": "J2",
                   "routing": ROUTING[_name], "role": "candidate"}
for _arm_name, _arm in ARMS.items():  # the image-loss text is the borrowed variant's, word for word
    _arm["image_loss"] = RV.VARIANT_TABLE[_arm["loss_of"]]["image_loss"]
    if (_arm["mode"], _arm["mask_loss"]) != (RV.VARIANT_TABLE[_arm["loss_of"]]["mode"],
                                             RV.VARIANT_TABLE[_arm["loss_of"]]["mask_loss"]):
        raise RuntimeError(f"{_arm_name}: the arm table disagrees with {_arm['loss_of']}'s 021 row")
ORDER = tuple(ARMS)
CANDIDATES = tuple(v for v in ORDER if ARMS[v]["role"] == "candidate")
CONTROLS = tuple(v for v in ORDER if ARMS[v]["role"] == "control")
JCA_ARMS = ("J2", "SSS", "SSJ", "JJJ")
JCA_PAIRS = (("JJJ", "SSJ"), ("SSJ", "SSS"), ("JJJ", "SSS"), ("SSS", "J2"), ("SSJ", "J2"), ("JJJ", "J2"))
EARLY_DRIFT = ("R0", "J0")
ROLES = {
    "revision": REVISION, "version": VERSION, "order": ORDER, "candidates": CANDIDATES, "controls": CONTROLS,
    "comparators": {"J0": "R0", "J1": "R1", "J2": "R1", "SSS": "R1", "SSJ": "R1", "JJJ": "R1"},
    # card §9.3 item 3: J1, J2 and the three new arms also need MAE <= 1.05 x J0 (the arms named here); the step
    # comparisons SSS-J2, SSJ-SSS, JJJ-SSJ (the main one, card §9.1) and JJJ-J2 reported too
    "previous": {"J1": "J0", "J2": "J1", "SSS": "J2", "SSJ": "SSS", "JJJ": "SSJ"},
    "also_against": {"JJJ": "J2"},
    "shell_gradient": {"J2": "kept", "SSS": "kept", "SSJ": "kept", "JJJ": "kept"},
    "shell_gradient_factor": {"J2": 1.0, "SSS": 1.0, "SSJ": 1.0, "JJJ": 1.0},
    "tags": ("EIGHT_ARMS_TWO_FAMILIES_SAME_DRAWS", "SSS_SSJ_JJJ_THREE_LOCAL_ATTENTION_BLOCKS",
             "JJJ_MSF_JCA_ORDER_AT_THREE_LEVELS_CONCEPTUAL_ADAPTATION", "SSS_SSJ_JJJ_J2_LOSS",
             "J0_ONLY_DRIFT_CONTINUES_FOR_DIAGNOSTICS"),
    "features": ("spec_check", "diagnostics", "a65", "jca_reading", "final_vs_r2"),
    "diagnostic_variants": ("J1", "J2", "SSS", "SSJ", "JJJ"),
    "diagnostic_pairs": JCA_PAIRS,
    "cavity_pairs": JCA_PAIRS,
    "code": ("k1_021_a65.py", "k1_025_model.py", "k1_025_r2_model.py", "k1_025_run.py", "k1_025_r2.py"),
    "early_drift": EARLY_DRIFT,
    "counts": {"planned_units": 107, "outputs": 80, "primary_outputs": 48, "traced_outputs": 48,
               "rows_with_bases": 88, "trained_variants": 8}}

# Card §9.4, A2 part: one row per outcome of JJJ and SSJ (when every technical check holds).
TABLE_94_A2 = {
    "JJJ_PASSES_SSJ_FAILS": (
        "a difference across the gate on this pilot; compare J2 and SSS before saying that early exchange is needed; "
        "no pairing conclusion is drawn from it"),
    "JJJ_AND_SSJ_PASS": "no advantage across the gate; Q14 is read separately (the pairing part)",
    "JJJ_FAILS": (
        "JJJ is not proposed, even when its sensitivity or Q14 rises; its failures and those of the controls are "
        "stated"),
}
# Card §9.4, pairing part: read only when JJJ and SSJ both pass A2.
TABLE_94_PAIRING = {
    "JJJ_PAIRING_SIGNAL": (
        "an exploratory pairing signal for JJJ on P1 (JJJ passes A2 and Q14, SSJ passes A2 and fails Q14 with "
        "enough data); report every trade-off (FP, swelling, contrast, U/V)"),
    "NO_JJJ_PAIRING_ADVANTAGE": (
        "no evidence of a JJJ pairing advantage (Q14 gives JJJ no advantage of its own, or one arm cannot be "
        "evaluated); nothing is chosen by |dp|, MAE or U-V"),
}
SCOPE_94 = ("card §9.4: one training run per arm on two TRAIN patches with the oracle scaffold, one of them with rET; "
            "no voxel, slice, seed or swapped image is an independent patient; no patient-level CI; the per-piece, "
            "per-direction and per-seed analyses are descriptive; the ceiling is JOINT_CAPACITY_ONLY")


# ------------------------------------------------------------------------------------------------ config ----

_keys, _text, _is_number, _is_int = K25._keys, K25._text, K25._is_number, K25._is_int

TOP = (*K25.TOP, "early_drift")
VARIANT_KEYS = K25.VARIANT_KEYS
ARCHITECTURE_KEYS = ("id", "arms", "rows", "positions", "neighbourhood", "heads", "layernorm_eps",
                     "query_chunk_voxels", "block_seed", "routing", "query_sources", "order", "init", "parameters",
                     "source")
POSITION_KEYS = ("position", "channels", "shape_czyx", "grid_step_mm", "head_dim", "used_by")
CROSSCHECK_ARMS = ("R1", "J2", "SSS", "SSJ", "JJJ")
CROSSCHECK_KEYS = (*K25.CROSSCHECK_KEYS, "negative_control", "localisation")
NEGATIVE_CONTROL = {"arm": "SSS", "rows": 12, "identity_arm": "R1", "identity_runs": 10}
LOCALISATION_REGIONS = ["F", "piece_41", "piece_3", "cut_id3", "border_1mm"]
EARLY_DRIFT_KEYS = ("variants", "after", "check", "j0_only", "on_failure", "resume", "final")


def positions_block(width=16):
    """The ``architecture.positions`` list the config must state (card §9.2's table)."""
    from .k1_025_r2_model import USED_BY

    out = []
    for position in POSITIONS:
        channels, step = int(width) * WIDTH_FACTOR[position], GRID_STEP_MM[position]
        out.append({"position": position, "channels": channels,
                    "shape_czyx": [channels, *(n // step for n in PATCH_ZYX)], "grid_step_mm": step,
                    "head_dim": channels // 2, "used_by": USED_BY[position]})
    return out


def variants_block():
    """The ``variants`` block the config must state, derived from ``ARMS`` and ``ROLES``."""
    return {"order": list(ORDER), "mode": {v: ARMS[v]["mode"] for v in ORDER},
            "mask_loss": {v: ARMS[v]["mask_loss"] for v in ORDER},
            "image_loss": {v: ARMS[v]["image_loss"] for v in ORDER},
            "loss_of": {v: ARMS[v]["loss_of"] for v in ORDER}, "family": {v: ARMS[v]["family"] for v in ORDER},
            "routing": {v: dict(ARMS[v]["routing"]) for v in ORDER if ARMS[v]["routing"]},
            "candidates": list(CANDIDATES), "controls": list(CONTROLS), "selection_order": list(CANDIDATES),
            "comparators": dict(ROLES["comparators"]), "previous": dict(ROLES["previous"]),
            "also_against": dict(ROLES["also_against"]), "shell_gradient": dict(ROLES["shell_gradient"])}


def validate_raw(raw):
    """The r2 file itself: exact keys and types, the arms (one table, ``ARMS``), the three blocks of card §9.2, J2's
    loss, A2 unchanged, the early drift block and the r2 cross-check. A change needs a new version and RUN_TAG."""
    from . import k1_025_model as M25
    from . import k1_025_r2_model as M2

    p = []
    if not _keys(p, raw, TOP, "$"):
        raise ValueError(f"The EXP-2026-025 r2 config is malformed: {p}")
    if raw["experiment"] != EXPERIMENT or raw["version"] != VERSION or raw["card"] != CARD:
        raise ValueError("The EXP-2026-025 r2 config differs from the card in: experiment, version or card")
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
        if _keys(p, e, K25.EXP020_KEYS, "$.parent.exp020"):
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
            p.append(f"variants: {wrong} differ from the arm table (card §9.1; SSS/SSJ/JJJ keep J2's loss)")
        if not _text(v["start"]):
            p.append("variants.start must be a nonempty text")
    a = raw["architecture"]
    if _keys(p, a, ARCHITECTURE_KEYS, "$.architecture"):
        if a["id"] != M2.ARCHITECTURE_ID or a["arms"] != list(NEW_ARMS) or tuple(M2.POSITIONS) != POSITIONS:
            p.append("architecture id or arms (card §9.1: SSS, SSJ, JJJ)")
        if not isinstance(a["positions"], list) or len(a["positions"]) != len(POSITIONS) or not all(
                _keys(p, item, POSITION_KEYS, f"$.architecture.positions[{n}]")
                for n, item in enumerate(a["positions"])) or a["positions"] != positions_block():
            p.append("architecture.positions (card §9.2: enc2 32x8x24x24 2 mm dim 16, middle 64x4x12x12 4 mm dim 32, "
                     "dec1 16x16x48x48 1 mm dim 8)")
        if a["routing"] != {arm: dict(M2.ROUTING_OF_ARM[arm]) for arm in NEW_ARMS} or a["routing"] != ROUTING:
            p.append("architecture.routing (SSS self/self/self, SSJ self/self/joint, JJJ joint/joint/joint)")
        if a["neighbourhood"] != list(M25.NEIGHBOURHOOD) or a["heads"] != M25.HEADS or (
                not _is_number(a["layernorm_eps"]) or float(a["layernorm_eps"]) != M25.LAYERNORM_EPS):
            p.append("the blocks of card §9.2: 3x3x3 cells of each grid, 2 heads, LayerNorm eps 1e-5")
        if not _is_int(a["query_chunk_voxels"]) or a["query_chunk_voxels"] != M25.QUERY_CHUNK:
            p.append("architecture.query_chunk_voxels must be 4096 (card §9.2)")
        if not _is_int(a["block_seed"]) or a["block_seed"] != M25.BLOCK_SEED:
            p.append("architecture.block_seed must be 2026 (card §9.2)")
        if a["query_sources"] != {name: dict(M25.QUERY_SOURCES[name]) for name in ("self", "joint")} or a[
                "order"] != {name: M25.ORDER[name] for name in ("self", "joint")}:
            p.append("architecture query_sources or order (self per stream; joint in MSF's order, T_I before W_out)")
        if a["parameters"] != PARAMETERS:
            p.append("architecture.parameters (card §9.2: 492,213 + 7,264 + 28,864 + 1,840 = 530,181)")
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
            p.append("A2 unchanged (card §9.4): 1.05 x J0, L <= 0.5, kappa >= 0.30")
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
    d = raw["early_drift"]
    if _keys(p, d, EARLY_DRIFT_KEYS, "$.early_drift"):
        if d["j0_only"] != "DIAGNOSTIC_ONLY":
            p.append("early_drift.j0_only must be DIAGNOSTIC_ONLY")
        if d["variants"] != list(EARLY_DRIFT) or d["after"] != "J0" or d["check"] != K21.EARLY_DRIFT_RULE:
            p.append("early_drift: variants R0, J0, checked after J0 with the runner's rule text (card §9.3 item 2)")
        if not all(_text(d[k]) for k in ("on_failure", "resume", "final")):
            p.append("early_drift on_failure, resume and final must be nonempty texts")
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
        raise ValueError(f"The EXP-2026-025 r2 config differs from the card in: {p}")
    return raw


def crosscheck_problems(x):
    """The r2 cross-check block (card §9.3 item 4): R1, J2, SSS, SSJ, JJJ x P1, N1 x (4 noise combinations on base 44
    + the repeat (11, 11)) = 50 runs, r1's anchors and locked tolerance, SSS as the negative control (12/12 rows)
    with R1's identity (10/10 runs), the localisation regions of §9.4."""
    p = []
    if not _keys(p, x, CROSSCHECK_KEYS, "$.crosscheck"):
        return p
    if x["version"] != "k1-025-jca-crosscheck-v2" or x["run_tag"] != CROSSCHECK_TAG or x["drive_run"] != [
            *DRIVE_RUN, CROSSCHECK_TAG]:
        p.append(f"crosscheck version (k1-025-jca-crosscheck-v2), tag ({CROSSCHECK_TAG}) or Drive folder")
    if x["arms"] != list(CROSSCHECK_ARMS) or x["aliases"] != list(ALIASES):
        p.append("crosscheck arms R1, J2, SSS, SSJ, JJJ on P1 and N1 (card §9.3 item 4)")
    if x["base_seed"] != 44 or x["noise_seeds"] != [11, 44] or x["repeat"] != [11, 11]:
        p.append("crosscheck base 44, noise seeds 11 and 44, the repeat (11, 11)")
    if not _is_int(x["runs"]) or x["runs"] != len(x["arms"]) * len(x["aliases"]) * (len(x["noise_seeds"]) ** 2 + 1):
        p.append("crosscheck runs must be 5 x 2 x (4 + 1) = 50")
    if x["anchors"] != [{"noise_r": 11, "noise_m": 11, "capacity_noise": 11, "capacity_base": 44},
                        {"noise_r": 44, "noise_m": 44, "capacity_noise": 44, "capacity_base": 44}]:
        p.append("crosscheck anchors: (11, 11) against CAPACITY (noise 11, base 44), (44, 44) against (44, 44)")
    tol = x["anchor_tolerance"]
    if _keys(p, tol, ("labels_identical", "max_abs_difference", "arrays", "status"), "$.crosscheck.anchor_tolerance"):
        if tol["labels_identical"] is not True:
            p.append("crosscheck anchor tolerance: labels_identical must be true (locked on 14/12/2026)")
        if not _is_number(tol["max_abs_difference"]) or float(tol["max_abs_difference"]) != K25.ANCHOR_MAX_ABS:
            p.append(f"crosscheck anchor tolerance: max_abs_difference must be {K25.ANCHOR_MAX_ABS}")
        if tol["arrays"] != list(K25.ANCHOR_ARRAYS) or not _text(tol["status"]):
            p.append("crosscheck anchor tolerance arrays (image, residual, mask_probs) and its status text")
    if x["direction"] != "44 minus 11" or not _is_number(x["border_mm"]) or float(x["border_mm"]) != 1.0:
        p.append("crosscheck direction (44 minus 11) and the 1 mm border")
    n = x["negative_control"]
    if _keys(p, n, (*NEGATIVE_CONTROL, "rule"), "$.crosscheck.negative_control") and (
            {k: n[k] for k in NEGATIVE_CONTROL} != NEGATIVE_CONTROL or not _text(n["rule"])):
        p.append("crosscheck negative control: SSS with 12/12 rows PASS, R1's identity on 10/10 runs (card §9.3)")
    loc = x["localisation"]
    if _keys(p, loc, ("regions", "pieces_voxels", "rule"), "$.crosscheck.localisation") and (
            loc["regions"] != LOCALISATION_REGIONS or loc["pieces_voxels"] != [41, 3] or not _text(loc["rule"])):
        p.append("crosscheck localisation regions (F, the 41- and 3-voxel pieces, the cut ID 3 region, the 1 mm "
                 "border)")
    if not all(_text(x[k]) for k in ("noise", "requires", "controls")):
        p.append("crosscheck noise, requires and controls must be nonempty texts")
    return p


def check_effective(cfg):
    """The inherited blocks against what card §9.1 keeps (020's values; a change of 020 that moved them is
    refused): the trunk width 16 the block channels are derived from, the budget, the schedule, the pairs, the
    bases and the presence flags."""
    r, t, s = cfg["refiner"], cfg["training"], cfg["sampling"]
    p = []
    if r["width"] != 16 or r["condition_channels"] != 4:
        p.append("the trunk width must be 16 (blocks of 32, 64, 16 channels) and the condition 4 channels")
    if (t["seed"], t["updates"], t["batch"], t["learning_rate"], t["weight_decay"], t["grad_clip_norm"]) != (
            2026, 1200, 2, 0.0003, 0.01, 1.0) or t["optimizer"] != "AdamW":
        p.append("training budget (seed 2026, 1200 updates, batch [P1, N1], AdamW 3e-4, wd 0.01, clip 1.0)")
    if (r["timesteps"], r["sample_steps"]) != (100, 50):
        p.append("cosine schedule of 100 steps and 50 DDIM steps")
    if s["seeds"] != [11, 22, 33] or s["descriptive_seed"] != 44 or s["descriptive_pairs"] != [[44, 44], [11, 44]]:
        p.append("the (noise, base) pairs: (11, 11), (22, 22), (33, 33), descriptive (44, 44) and (11, 44)")
    if list(cfg["base"]["seeds"]) != [11, 22, 33] or cfg["base"]["descriptive_seed"] != 44:
        p.append("the K1 base seeds 11, 22, 33 and 44")
    if r["presence"] != {"P1": 1.0, "N1": 0.0}:
        p.append("the presence flag h of P1/N1 is 1/0 (card §2)")
    if p:
        raise ValueError(f"The effective EXP-2026-025 r2 config differs from card §9 in: {p}")
    return cfg


def load_config(repo_root="."):
    """The effective r2 config: the strict file, EXP-2026-020's config checked by its LF SHA-256 and its own
    validator, EXP-2026-021 r2's config checked by the LF SHA-256 of card §1 (the A0 table, 020's run, the compute
    flags and the trace steps its own), and the inherited blocks."""
    repo = Path(repo_root)
    raw = validate_raw(K21.strict_json((repo / CONFIG).read_text(encoding="utf-8")))
    parent = repo / raw["inherit"]["from"]
    if KR.lf_sha256(parent) != raw["inherit"]["sha256_lf"]:
        raise ValueError("EXP-2026-020's config differs from the LF SHA-256 the r2 config pins")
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
    return check_effective(K21.effective_config(raw, cfg020))


# ------------------------------------------------------------------------------------------------ adapter ----

def _own(cfg):
    if not isinstance(cfg, dict) or cfg.get("experiment") != EXPERIMENT or cfg.get("version") != VERSION:
        raise ValueError(f"not an {EXPERIMENT} {VERSION} config")
    return cfg


def _arm(variant):
    if variant not in ARMS:
        raise ValueError(f"{variant!r} is not an arm of {EXPERIMENT} r2 ({list(ARMS)})")
    return ARMS[variant]


def roles(cfg):
    """The role table (the keys of a ``k1_021_revisions`` entry plus ``early_drift``), for r2's version only."""
    _own(cfg)
    return copy.deepcopy(ROLES)


def spec_of(cfg, variant):
    """An arm's loss spec. R0..J2: their r2 specs from 021's validator. SSS/SSJ/JJJ: J2's r2 loss fields under their
    own name, checked by ``check_spec`` (021's ``variant_spec`` never sees them)."""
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
    """The run identity's code: the 021 runner's files plus A6.5 and this experiment's four modules."""
    _own(cfg)
    return tuple(dict.fromkeys((*K21.CODE, *ROLES["code"])))


def validate_run_tag(cfg, run_tag):
    """020's pattern, this experiment's prefix and exactly r2's registered tag (r1's tag is refused)."""
    _own(cfg)
    R.validate_run_tag(run_tag)
    if cfg["run_prefix"] != RUN_PREFIX or not run_tag.startswith(RUN_PREFIX):
        raise ValueError(f"RUN_TAG must start with {RUN_PREFIX}")
    if run_tag != RUN_TAG:
        raise ValueError(f"RUN_TAG of {EXPERIMENT} r2 must be exactly {RUN_TAG}")
    return run_tag


def build_model(cfg, variant):
    """The arm's model on the CPU: the 020 refiner for the old family, SSS/SSJ/JJJ from ``k1_025_r2_model``."""
    from . import k1_025_r2_model as M2
    from . import k1_joint_refine_model as M

    _own(cfg)
    arm = _arm(variant)
    width, seed = int(cfg["refiner"]["width"]), int(cfg["training"]["seed"])
    if arm["family"] == OLD_FAMILY:
        return M.build_refiner(width, seed=seed)
    a = cfg["architecture"]
    return M2.build_three_block(variant, width, seed=seed, block_seed=int(a["block_seed"]),
                                chunk=int(a["query_chunk_voxels"]))


def _architecture_id(arm):
    return NEW_ARCHITECTURE_ID if arm["family"] == NEW_FAMILY else OLD_ARCHITECTURE_ID


def start_record(cfg, variant, model):
    """The start of an arm (card §9.2): the whole-model hash, the family, the trunk-and-heads hash, each block's hash
    (new family) and whether the image head starts at zero."""
    from . import k1_025_model as M25
    from . import k1_025_r2_model as M2
    from . import k1_joint_refine_model as M

    _own(cfg)
    arm = _arm(variant)
    head = model.trunk.image_head
    new = arm["family"] == NEW_FAMILY
    return {"start_sha256": M.state_sha256(model), "family": arm["family"], "architecture_id": _architecture_id(arm),
            "routing": dict(arm["routing"]) if new else None, "shared_start_sha256": M25.shared_sha256(model),
            "block_start_sha256": M2.blocks_sha256(model) if new else None,
            "zero_image_head": bool(not head.weight.detach().any() and not head.bias.detach().any()),
            "start_parameters": M.parameter_count(model)}


def check_starts(cfg, records):
    """Problems of the arms' starts (train, resume and rescore): one start hash per family, the same hash of each
    block in the three new arms, the same trunk-and-heads hash in both families, the zero image head, each record's
    routing; a missing field is a problem, never a pass. The draw stream is the runner's check."""
    _own(cfg)
    problems, starts, shared, blocks = [], {}, set(), {}
    for record in records:
        variant = record.get("variant")
        if variant not in ARMS:
            problems.append(f"{variant!r} is not an arm of {EXPERIMENT} r2")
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
            hashes = record.get("block_start_sha256")
            if not isinstance(hashes, dict) or sorted(hashes) != sorted(POSITIONS) or not all(hashes.values()):
                problems.append(f"{variant}: the start record lacks a hash of each block ({list(POSITIONS)})")
            else:
                for position in POSITIONS:
                    blocks.setdefault(position, set()).add(hashes[position])
    for family, hashes in sorted(starts.items()):
        if len(hashes) > 1:
            problems.append(f"the {family} arms start from different weights")
    if len(shared) > 1:
        problems.append("the shared trunk and heads start differently across the arms (one hash in both families)")
    for position, hashes in blocks.items():
        if len(hashes) > 1:
            problems.append(f"SSS, SSJ and JJJ start from different {position} block tensors")
    return problems


def model_code_sha256():
    """LF SHA-256 of the model code this process runs (the files beside this module)."""
    here = Path(__file__).resolve().parent
    return {f"rhuh_synthesis/{name}": KR.lf_sha256(here / name) for name in MODEL_CODE}


def checkpoint_meta(cfg, variant, *, identity):
    """The metadata a checkpoint of ``variant`` must carry in this run (card §9.3 item 1), JSON-plain; ``step`` and
    ``model_config`` are added when it is saved."""
    from . import k1_025_model as M25

    _own(cfg)
    arm = _arm(variant)
    new, a = arm["family"] == NEW_FAMILY, cfg["architecture"]
    meta = {"experiment": EXPERIMENT, "version": cfg["version"], "revision": REVISION, "arm": variant,
            "family": arm["family"], "architecture_id": _architecture_id(arm),
            "routing": dict(arm["routing"]) if new else None, "positions": list(POSITIONS) if new else None,
            "blocks": copy.deepcopy(a["positions"]) if new else None,
            "query_sources": {p: M25.QUERY_SOURCES[r] for p, r in arm["routing"].items()} if new else None,
            "order": {p: M25.ORDER[r] for p, r in arm["routing"].items()} if new else None,
            "neighbourhood": list(M25.NEIGHBOURHOOD) if new else None, "heads": a["heads"] if new else None,
            "query_chunk_voxels": a["query_chunk_voxels"] if new else None,
            "block_seed": a["block_seed"] if new else None, "width": cfg["refiner"]["width"],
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


read_checkpoint_meta = K25.read_checkpoint_meta


def load_checkpoint(path, *, cfg, variant, device, identity):
    """``(model, meta)``: the metadata is compared with this run's before any tensor is loaded (an r1 S2/X2 file, a
    file of another routing or another run is refused even when the shapes match); then the arm's model is built from
    its own spec and loaded strictly."""
    payload, meta = read_checkpoint_meta(path, device=device)
    expected = checkpoint_meta(cfg, variant, identity=identity)
    differ = sorted(k for k in set(expected) | (set(meta) - {"step", "model_config"})
                    if meta.get(k, "<missing>") != expected.get(k, "<missing>"))
    if differ or not _is_int(meta.get("step")):
        raise ValueError(f"{Path(path).name} belongs to another arm, routing, architecture, loss, code, config or "
                         f"run: it differs in {differ or ['step']}")
    model = build_model(cfg, variant)
    if K21._plain(model.config) != meta.get("model_config"):
        raise ValueError(f"{Path(path).name}: the stored model config differs from {variant}'s")
    model.load_state_dict(payload["model"], strict=True)
    return model.to(device).eval(), meta


def _probe(model, *, open_projection):
    """The model's outputs on a fixed CPU-drawn input; with ``open_projection`` every block's W_out (weight and bias)
    is first set to a fixed matrix drawn per position, so the routing of each block shows in the forward."""
    import torch

    parameter = next(model.parameters())
    device, dtype = parameter.device, parameter.dtype
    generator = torch.Generator().manual_seed(2025)
    state = torch.randn((1, 5, *PROBE_SHAPE), generator=generator).to(device=device, dtype=dtype)
    condition = torch.rand((1, int(model.condition_channels), *PROBE_SHAPE), generator=generator).to(device, dtype)
    probe = model
    if open_projection:
        probe = copy.deepcopy(model)
        with torch.no_grad():
            for position in POSITIONS:
                out = probe.blocks[position].out
                width = out.weight.shape[0]
                out.weight.copy_(torch.randn((width, width), generator=generator).to(device, dtype) * 0.5)
                out.bias.copy_(torch.randn((width,), generator=generator).to(device, dtype) * 0.1)
    probe.eval()
    with torch.no_grad():
        result = probe(state, torch.tensor([37], device=device), condition,
                       torch.ones((1, 1), device=device, dtype=dtype))
    return {name: value.detach().float().cpu() for name, value in result.items()}


def verify_reload(model, reloaded, meta, *, cfg, variant, step, identity):
    """Problems of a reload: the metadata (arm, step, identity, routing), the model type and config, each block's
    routing, the weights and the forward on a probe; for the new family also with every W_out opened in both copies
    (W_out = 0 makes SSS, SSJ and JJJ equal)."""
    from .k1_joint_refine_model import same_weights

    _own(cfg)
    arm = _arm(variant)
    problems = []
    if meta.get("arm") != variant or meta.get("step") != int(step) or meta.get("identity") != identity:
        problems.append("the checkpoint's arm, step or identity is not this run's")
    if type(model) is not type(reloaded) or K21._plain(model.config) != K21._plain(reloaded.config):
        problems.append("the reloaded model has another type or config (architecture or routing)")
    if arm["family"] == NEW_FAMILY:
        for copy_name, candidate in (("trained", model), ("reloaded", reloaded)):
            blocks = getattr(candidate, "blocks", None)
            routing = None if blocks is None else {p: blocks[p].routing for p in POSITIONS if p in blocks}
            if routing != arm["routing"]:
                problems.append(f"{variant}: the {copy_name} model's routing {routing} is not {arm['routing']}")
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
                            + (" with every W_out opened (routing)" if open_projection else ""))
    return problems


# ---------------------------------------------------------------------------------------- card §9.4 ----

def q14_reading(descriptive, variant, alias="P1"):
    """Q14 of one arm (020's swapped check, ``descriptive.swapped``) with the row margins recomputed from the stored
    values: per image seed a, the true pair's ``id3_shell_contrast`` minus the highest swapped one. PASS only when the
    check is OK and every margin is > 0 (a tie fails); NA when the masks are identical, outputs are missing or a value
    is None (the data cannot discriminate); FAIL otherwise."""
    entry = ((descriptive or {}).get("swapped") or {}).get(f"{variant}|{alias}")
    if not isinstance(entry, dict):
        return {"status": "NA", "reason": "NOT_SCORED", "margins": None, "ties": None}
    if entry.get("status") != "OK":
        return {"status": "NA", "reason": entry.get("reason") or entry.get("status"), "margins": None, "ties": None}
    values = entry.get("values") or {}
    seeds = sorted({int(key.split("->")[0]) for key in values})
    margins, ties = {}, []
    for a in seeds:
        true = (values.get(f"{a}->{a}") or {}).get("id3_shell_contrast")
        swapped = [(values.get(f"{a}->{b}") or {}).get("id3_shell_contrast") for b in seeds if b != a]
        if true is None or not swapped or any(v is None for v in swapped):
            margins[str(a)] = None
            continue
        margins[str(a)] = float(true) - float(max(swapped))
        if margins[str(a)] == 0.0:
            ties.append(a)
    check = ((entry.get("check") or {}).get("id3_shell_contrast") or {})
    if check.get("status") != "OK" or any(m is None for m in margins.values()) or len(margins) != len(SEEDS):
        return {"status": "NA", "reason": "VALUE_MISSING", "margins": margins, "ties": ties}
    passed = all(m > 0 for m in margins.values())
    if passed != bool(check.get("discriminates")):
        raise ValueError(f"{variant}|{alias}: the recomputed Q14 margins disagree with the stored check")
    return {"status": "PASS" if passed else "FAIL", "reason": None, "margins": margins, "ties": ties}


def jca_reading(decision, descriptive=None):
    """Card §9.4: the A2 part (JJJ against SSJ, J2 and SSS named) and the Q14 pairing part, read only when JJJ and
    SSJ both pass A2 (otherwise Q14 is described per arm). Not readable when the run is BLOCKED or one of the four
    arms has no complete A2 reading. The architecture choice waits for the §5.3 r2 cross-check's controls (R1 and
    SSS); the mechanism for the cross-check too. Never changes the selection."""
    variants = decision.get("variants") or {}
    q14 = {v: q14_reading(descriptive, v) for v in JCA_ARMS}
    head = {"rule": "card §9.4", "arms": list(JCA_ARMS), "selection_order": list(CANDIDATES),
            "selection": decision.get("selection"),
            "classifications": {v: (variants.get(v) or {}).get("classification") for v in JCA_ARMS},
            "decisions": {v: (variants.get(v) or {}).get("decision") for v in JCA_ARMS},
            "q14": q14, "q14_rule": ("P1, id3_shell_contrast: PASS when every image seed's true pair beats its "
                                     "highest swapped pair (margin > 0, a tie fails) with enough data; NA when the "
                                     "data cannot discriminate (identical masks, missing outputs or values)"),
            "architecture_choice": ("PENDING_CROSSCHECK_CONTROLS: the r2 cross-check must show R1's identity (10/10) "
                                    "and SSS's negative control (12/12) before this reading may choose an "
                                    "architecture"),
            "mechanism": "BLOCKED_UNTIL_CROSSCHECK: no mechanism is read from the A2 table alone",
            "scope": SCOPE_94}
    if decision.get("decision") == "BLOCKED":
        return {**head, "status": "NOT_READABLE", "row": None, "reading": None, "pairing": None,
                "reason": f"the run is BLOCKED ({str(decision.get('reason'))[:200]})"}
    missing = sorted(v for v, label in head["classifications"].items() if label in (None, "BLOCKED", "INCONCLUSIVE"))
    if missing:
        return {**head, "status": "NOT_READABLE", "row": None, "reading": None, "pairing": None,
                "reason": f"no complete A2 reading for {missing}"}
    passed = {v: head["classifications"][v] == "JOINT_CAPACITY_ONLY" for v in JCA_ARMS}
    if not passed["JJJ"]:
        row = "JJJ_FAILS"
    elif passed["SSJ"]:
        row = "JJJ_AND_SSJ_PASS"
    else:
        row = "JJJ_PASSES_SSJ_FAILS"
    notes = []
    if row == "JJJ_FAILS":
        failed_controls = [v for v in ("SSJ", "SSS", "J2") if not passed[v]]
        notes.append(f"JJJ fails A2; the controls that fail too: {failed_controls or 'none'}")
    if row == "JJJ_PASSES_SSJ_FAILS":
        notes.append(f"J2 {'passes' if passed['J2'] else 'fails'} and SSS {'passes' if passed['SSS'] else 'fails'} "
                     "A2: compare them before any claim about early exchange")
    if row == "JJJ_AND_SSJ_PASS":
        jjj, ssj, sss = q14["JJJ"]["status"], q14["SSJ"]["status"], q14["SSS"]["status"]
        if jjj == "PASS" and ssj == "FAIL":
            prow = "JJJ_PAIRING_SIGNAL"
            note = ("SSS also passes A2 and Q14: not shown that JCA is needed" if passed["SSS"] and sss == "PASS"
                    else None)
        else:
            prow = "NO_JJJ_PAIRING_ADVANTAGE"
            note = (f"Q14 not evaluable for {[v for v in ('JJJ', 'SSJ') if q14[v]['status'] == 'NA']}"
                    if "NA" in (jjj, ssj) else None)
        pairing = {"status": "READ", "row": prow, "reading": TABLE_94_PAIRING[prow], "note": note}
    else:
        pairing = {"status": "DESCRIPTIVE_ONLY", "row": None, "reading": None,
                   "note": "JJJ and SSJ do not both pass A2: Q14 is described per arm only"}
    return {**head, "status": "READ", "row": row, "reading": TABLE_94_A2[row], "passed": passed, "notes": notes,
            "pairing": pairing, "reason": None}


def jca_comparisons(rows):
    """Card §9.1: JJJ-SSJ (the main one), SSJ-SSS, JJJ-SSS, SSS-J2, SSJ-J2 and JJJ-J2 per case and primary seed,
    signed new minus old on the stored readings (r1's ``_arm_values``); None where a value is missing. Descriptive."""
    keyed = {v: KM._rows(rows, v)[0] for v in JCA_ARMS}
    out = []
    for alias in ALIASES:
        for seed in SEEDS:
            values = {v: K25._arm_values(keyed[v].get((alias, seed)), alias) for v in JCA_ARMS}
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
            "note": ("descriptive, same case and seed, new minus old; booleans as 1/0; the main comparison is JJJ-SSJ "
                     "(card §9.1); SSJ is not r1's X2 and nothing is compared with r1")}


def decision_extras(*, cfg, roles, rows, decision, rule, rule021, descriptive=None, **_):
    """The adapter's part of the decision: the §9.4 reading and the six comparisons (keys the decision lacks)."""
    _own(cfg)
    del roles, rule, rule021
    return {"jca_reading": jca_reading(decision, descriptive), "jca_comparisons": jca_comparisons(rows)}


# ------------------------------------------------------------------------------------------- run helpers ----

def plan(cfg=None, repo_root="."):
    """The CAPACITY plan (the runner's, with r2's arms and counts)."""
    return K21.plan(cfg if cfg is not None else load_config(repo_root))


def prepare(*, api, repo_root, resume=False, drive_rhuh="/content/drive/MyDrive/RHUH-GBM", local_root=LOCAL_ROOT,
            say=print, run_tag=RUN_TAG):
    """Colab: the runner's ``prepare`` with r2's loaded config (its own local root, tag, journal and Drive folder
    ``EXP-2026-025/EXP-2026-025_jca_capacity_r2``)."""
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
early_drift = K21.early_drift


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


def q14_lines(decision):
    """Per arm of §9.4: the Q14 status, the three row margins and the ties."""
    q14 = (decision.get("jca_reading") or {}).get("q14") or {}
    return [{"variant": v, "q14": (q14.get(v) or {}).get("status"), "reason": (q14.get(v) or {}).get("reason"),
             **{f"margin_s{s}": ((q14.get(v) or {}).get("margins") or {}).get(str(s)) for s in SEEDS},
             "ties": (q14.get(v) or {}).get("ties")} for v in JCA_ARMS]


def early_lines(decision):
    """The early drift check of the decision: status, cause, keys done and not run, and every flip."""
    early = decision.get("early_drift")
    if not early:
        return []
    keys = early.get("keys") or {}
    lines = [{"status": early.get("status"), "cause": early.get("cause"), "keys_done": keys.get("done"),
              "keys_planned": keys.get("planned"), "keys_not_run": keys.get("not_run"),
              "agrees_with_final_drift": early.get("agrees_with_final_drift")}]
    drift = early.get("drift") or {}
    lines += [{"flip": flip} for flip in (drift.get("flips") or []) + (drift.get("r0_image_not_exact") or [])]
    lines += [{"problem": problem} for problem in early.get("problems") or []]
    return lines


def show_capacity(state):
    """Notebook: the early drift check, A2 per arm and seed, the §9.4 reading (A2 part, pairing part, Q14 margins),
    the six comparisons, the piece signal, A6.5a's boundary false positives and the swaps. Display only."""
    files = K25._committed(state)
    if files is None:
        state.say("No CAPACITY decision yet: run phase CAPACITY first")
        return None
    decision = files["decision"]
    state.say("Early drift check (card §9.3 item 2):")
    K25._table(state, early_lines(decision))
    K21.show_decision_table(state)
    reading = decision.get("jca_reading") or {}
    state.say(f"Card §9.4 A2: {reading.get('status')} {reading.get('row')} - "
              f"{reading.get('reading') or reading.get('reason')}")
    for note in reading.get("notes") or []:
        state.say(f"  {note}")
    pairing = reading.get("pairing") or {}
    state.say(f"Card §9.4 pairing (Q14): {pairing.get('status')} {pairing.get('row')} - "
              f"{pairing.get('reading') or ''} {pairing.get('note') or ''}")
    state.say(f"  {reading.get('architecture_choice')}; {reading.get('mechanism')}")
    K25._table(state, q14_lines(decision), digits=6)
    lines = []
    for entry in (decision.get("jca_comparisons") or {}).get("rows", []):
        for pair, values in (entry.get("differences") or {}).items():
            lines.append({"alias": entry["alias"], "seed": entry["seed"], "pair": pair,
                          **({} if values is None else values)})
    state.say("JJJ-SSJ, SSJ-SSS, JJJ-SSS, SSS-J2, SSJ-J2, JJJ-J2 (new minus old, same case and seed):")
    K25._table(state, lines)
    state.say("Piece signal (P1, step 50):")
    K25._table(state, piece_signal_lines(files["rows"]))
    a65 = (files["diagnostics"] or {}).get("a65") or {}
    if a65.get("status") != "OK":
        state.say(f"A6.5: {a65.get('status')} (first problems {(a65.get('problems') or [])[:3]})")
    return files


K21.register_experiment(EXPERIMENT, sys.modules[__name__], version=VERSION)
