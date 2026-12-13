"""EXP-2026-021 revisions (card ``experiments/registry/EXP-2026-021.md``, A1, A5.2 item 4 and A6): the one table of
the refiner variants of each revision, their roles and the expected unit counts.

The loss (``k1_component_loss``), the evaluator (``k1_021_metrics``) and the runner (``k1_021_run``) all read this
table; none keeps its own list of variants (the implementation note of card A5.3). A revision is named by its config
version, never inferred from file counts. No torch here: the CPU rescoring reads it too.

======== ====== ========= ======== ============== =========
variant  mode   mask loss contrast shell gradient revisions
======== ====== ========= ======== ============== =========
R0       read   CE0       no       -              r1, r2
J0       joint  CE0       no       -              r1, r2
R1       read   CEbal     no       -              r1, r2
J1       joint  CEbal     no       -              r1, r2
J2       joint  CEbal     yes      kept (g = 1)   r1, r2, r3
J3       joint  CEbal     yes      detached (0)   r2, r3
J4       joint  CEbal     yes      half (g = 0.5) r3
======== ====== ========= ======== ============== =========

R0 to J3 belong to r3 too. The shell gradient g is the factor of the direct gradient of Lcontrast through the shell
mean (card A6.3): ``m_eff = m.detach() + g (m - m.detach())``. A bool cannot hold 0.5, so from r3 on a variant's spec
carries the number ``shell_gradient`` next to ``detach_shell``; r1's and r2's specs keep their stored form (no new
key), so their rescoring is unchanged.

What each revision adds to the run (``features``): r1 nothing; r2 the spec check, the diagnostics of card A5.3, the
recovery reading and the descriptive J2 table against r1; r3 those (the J2/J3 table against r2 instead of r1), the J4
reading of card A6.4 item 5 and the tables of card A6.5. r1's and r2's features are read from their revision name
(``LEGACY_FEATURES``), so their tables stay as stored. r3 and EXP-2026-025 also report each trained arm's final weights
against r2's (``final_vs_r2``, ``R2_FINAL_SHA256``; descriptive only, never a gate: Codex review of 14/12/2026).

The image-loss text a config states for each variant is fixed here too (Codex review of r2, 13/12/2026): a config
that describes a variant's image loss otherwise (J3 as ``locked at 0``, say) is refused.
"""
from __future__ import annotations

import copy

VERSION_R1 = "k1-021-component-loss-v1"
VERSION_R2 = "k1-021-component-loss-v2"
VERSION_R3 = "k1-021-component-loss-v3"
VARIANT_TABLE = {
    "R0": {"mode": "read", "mask_loss": "CE0", "contrast": False, "detach_shell": False, "image_loss": "locked at 0"},
    "J0": {"mode": "joint", "mask_loss": "CE0", "contrast": False, "detach_shell": False, "image_loss": "MSE"},
    "R1": {"mode": "read", "mask_loss": "CEbal", "contrast": False, "detach_shell": False, "image_loss": "locked at 0"},
    "J1": {"mode": "joint", "mask_loss": "CEbal", "contrast": False, "detach_shell": False, "image_loss": "MSE"},
    "J2": {"mode": "joint", "mask_loss": "CEbal", "contrast": True, "detach_shell": False,
           "image_loss": "MSE + contrast"},
    "J3": {"mode": "joint", "mask_loss": "CEbal", "contrast": True, "detach_shell": True,
           "image_loss": "MSE + contrast with the shell mean detached"},
    "J4": {"mode": "joint", "mask_loss": "CEbal", "contrast": True, "detach_shell": False,
           "image_loss": "MSE + contrast with half of the shell-mean gradient"},
}
# The factor g of the direct gradient through the shell mean (card A6.3), for the variants with Lcontrast.
SHELL_GRADIENT = {"J2": 1.0, "J3": 0.0, "J4": 0.5}
REVISIONS = {
    VERSION_R1: {
        "revision": "r1", "version": VERSION_R1, "order": ("R0", "J0", "R1", "J1", "J2"),
        "candidates": ("J0", "J1", "J2"), "controls": ("R0", "R1"),
        "comparators": {"J0": "R0", "J1": "R1", "J2": "R1"},
        # the J0 guard (MAE <= 1.05 x J0) and the step effects; r1's PREVIOUS
        "previous": {"J1": "J0", "J2": "J1"},
        "also_against": {},
        "shell_gradient": {"J2": "kept"},
        "tags": ("FIVE_VARIANTS_SAME_START_AND_DRAWS",),
        "counts": {"planned_units": 74, "outputs": 50, "primary_outputs": 30, "traced_outputs": 30,
                   "rows_with_bases": 58, "trained_variants": 5}},
    VERSION_R2: {
        "revision": "r2", "version": VERSION_R2, "order": ("R0", "J0", "R1", "J1", "J2", "J3"),
        "candidates": ("J0", "J1", "J2", "J3"), "controls": ("R0", "R1"),
        "comparators": {"J0": "R0", "J1": "R1", "J2": "R1", "J3": "R1"},
        "previous": {"J1": "J0", "J2": "J1", "J3": "J2"},
        # card A5.2 item 2: J3 against R1 (A2), against J2 step by step, and its change against J1 reported too
        "also_against": {"J3": "J1"},
        "shell_gradient": {"J2": "kept", "J3": "detached"},
        "tags": ("SIX_VARIANTS_SAME_START_AND_DRAWS", "J3_SHELL_MEAN_DETACHED"),
        "counts": {"planned_units": 85, "outputs": 60, "primary_outputs": 36, "traced_outputs": 36,
                   "rows_with_bases": 68, "trained_variants": 6}},
    VERSION_R3: {
        "revision": "r3", "version": VERSION_R3, "order": ("R0", "J0", "R1", "J1", "J2", "J3", "J4"),
        "candidates": ("J0", "J1", "J2", "J3", "J4"), "controls": ("R0", "R1"),
        "comparators": {"J0": "R0", "J1": "R1", "J2": "R1", "J3": "R1", "J4": "R1"},
        "previous": {"J1": "J0", "J2": "J1", "J3": "J2", "J4": "J3"},
        # card A6 and the r3 handoff: J4 against R1 (A2), J3 step by step, J2 reported; J3 keeps J2 and J1
        "also_against": {"J3": "J1", "J4": "J2"},
        "shell_gradient": {"J2": "kept", "J3": "detached", "J4": "half"},
        "shell_gradient_factor": {"J2": 1.0, "J3": 0.0, "J4": 0.5},
        "tags": ("SEVEN_VARIANTS_SAME_START_AND_DRAWS", "J3_SHELL_MEAN_DETACHED", "J4_HALF_SHELL_GRADIENT"),
        "features": ("spec_check", "diagnostics", "recovery", "j4_reading", "a65", "history_r2", "final_vs_r2"),
        "diagnostic_variants": ("J1", "J2", "J3", "J4"),
        "diagnostic_pairs": (("J3", "J2"), ("J3", "J1"), ("J2", "J1"), ("J4", "J2"), ("J4", "J3"), ("J4", "J1")),
        "cavity_pairs": (("J3", "J2"), ("J3", "J1"), ("J4", "J2"), ("J4", "J3"), ("J4", "J1")),
        "code": ("k1_021_a65.py",),  # the card A6.5 tables (r3's identity hashes it too)
        "counts": {"planned_units": 96, "outputs": 70, "primary_outputs": 42, "traced_outputs": 42,
                   "rows_with_bases": 78, "trained_variants": 7}},
}
# What r1 and r2 add to a run, read from their names (their tables keep the form their runs were planned with).
LEGACY_FEATURES = {"r1": (), "r2": ("spec_check", "diagnostics", "recovery", "history_r1")}
# r2's final weights (``final_sha256`` of train/<arm>.json in the r2 run folder, read on 14/12/2026; r1's R0 to J2 are
# the same five values). Descriptive only (``final_vs_r2``): whether an arm trained again repeats r2 bit for bit; a
# different hash is reported, never a gate, and the same hash is no proof of anything beyond this repetition.
R2_FINAL_SHA256 = {
    "R0": "86a60594b66b0375c8e031e0e227e6a279d1caa23a32003a899f96f289ef026b",
    "J0": "42c7e39ea0c9dc44a0f205c5388d83c835be297f6d108478b80233b57c01adb9",
    "R1": "f71d246623fa9e4c966afb298f2d1a7f5edac5cc0cf9ca104b3764930175e600",
    "J1": "b7f8a09d8e9553511fb63b0d07dcc3043cea68e59ea49674ad245c92a5a70bea",
    "J2": "bdea68df66764a330ef44175d53803288ab62272422f49243d42dfc0e0675f7f",
    "J3": "9c90d2902f0412b9786b2adc24aa4cffdbc286903052bfca5cb6d3cf042f08ad",
}


def final_vs_r2(trained):
    """Per trained arm (``trained``: arm -> its train record): its final weights' SHA-256, r2's and whether they are
    the same (None for an arm r2 did not train). Descriptive only."""
    out = {}
    for arm in sorted(trained):
        own, r2 = trained[arm].get("final_sha256"), R2_FINAL_SHA256.get(arm)
        out[arm] = {"final_sha256": own, "r2_final_sha256": r2, "same_as_r2": None if r2 is None else own == r2}
    return out
# r2's diagnostics (card A5.3), for the tables that do not name their own: the variants, the image-change pairs and
# the cavity-change pairs.
LEGACY_DIAGNOSTICS = {"r2": {"variants": ("J1", "J2", "J3"), "pairs": (("J3", "J2"), ("J3", "J1"), ("J2", "J1")),
                             "cavity_pairs": (("J3", "J2"), ("J3", "J1"))}}
REVISION_OF = {spec["revision"]: version for version, spec in REVISIONS.items()}


def revision_spec(version):
    """A copy of the revision table of a config version; an unknown version (or a non-text) is refused."""
    if not isinstance(version, str) or version not in REVISIONS:
        raise ValueError(f"unknown EXP-2026-021 version {version!r}: one of {sorted(REVISIONS)}")
    return copy.deepcopy(REVISIONS[version])


def version_of(revision):
    """The config version of a revision name (``r1``, ``r2`` or ``r3``); anything else is refused."""
    if not isinstance(revision, str) or revision not in REVISION_OF:
        raise ValueError(f"unknown EXP-2026-021 revision {revision!r}: one of {sorted(REVISION_OF)}")
    return REVISION_OF[revision]


def mask_losses(version):
    """``{variant: "CE0" | "CEbal"}`` of a revision, in its order (what its config must state)."""
    return {v: VARIANT_TABLE[v]["mask_loss"] for v in revision_spec(version)["order"]}


def image_losses(version):
    """``{variant: image-loss text}`` of a revision, in its order (what its config must state, word for word)."""
    return {v: VARIANT_TABLE[v]["image_loss"] for v in revision_spec(version)["order"]}


def modes(version):
    """``{variant: "read" | "joint"}`` of a revision, in its order."""
    return {v: VARIANT_TABLE[v]["mode"] for v in revision_spec(version)["order"]}


def features(roles):
    """What a run of this role table adds (see the module text): the table's own ``features``, else its revision's
    legacy ones (r1, r2), else nothing. Another experiment reusing the runner (EXP-2026-025) names its own."""
    if "features" in roles:
        return tuple(roles["features"])
    return LEGACY_FEATURES.get(roles.get("revision"), ())


def diagnostics_of(roles):
    """``{"variants", "pairs", "cavity_pairs"}`` of the card A5.3 diagnostics of a role table: its own, else r2's;
    empty lists when the table has no diagnostics."""
    if "diagnostics" not in features(roles):
        return {"variants": (), "pairs": (), "cavity_pairs": ()}
    if "diagnostic_variants" in roles:
        return {"variants": tuple(roles["diagnostic_variants"]),
                "pairs": tuple(tuple(pair) for pair in roles["diagnostic_pairs"]),
                "cavity_pairs": tuple(tuple(pair) for pair in roles["cavity_pairs"])}
    return copy.deepcopy(LEGACY_DIAGNOSTICS["r2"])


def shell_gradient_factor(roles, variant):
    """The number g of a variant in a role table that states it (r3 on, EXP-2026-025); None when the table keeps the
    bool only (r1, r2) or the variant has no Lcontrast."""
    return (roles.get("shell_gradient_factor") or {}).get(variant)
