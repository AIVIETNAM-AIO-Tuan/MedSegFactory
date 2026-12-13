"""EXP-2026-021 revisions (card ``experiments/registry/EXP-2026-021.md``, A1 and A5.2 item 4): the one table of the
refiner variants of each revision, their roles and the expected unit counts.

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
J2       joint  CEbal     yes      kept           r1, r2
J3       joint  CEbal     yes      detached       r2
======== ====== ========= ======== ============== =========

The image-loss text a config states for each variant is fixed here too (Codex review of r2, 13/12/2026): a config
that describes a variant's image loss otherwise (J3 as ``locked at 0``, say) is refused.
"""
from __future__ import annotations

import copy

VERSION_R1 = "k1-021-component-loss-v1"
VERSION_R2 = "k1-021-component-loss-v2"
VARIANT_TABLE = {
    "R0": {"mode": "read", "mask_loss": "CE0", "contrast": False, "detach_shell": False, "image_loss": "locked at 0"},
    "J0": {"mode": "joint", "mask_loss": "CE0", "contrast": False, "detach_shell": False, "image_loss": "MSE"},
    "R1": {"mode": "read", "mask_loss": "CEbal", "contrast": False, "detach_shell": False, "image_loss": "locked at 0"},
    "J1": {"mode": "joint", "mask_loss": "CEbal", "contrast": False, "detach_shell": False, "image_loss": "MSE"},
    "J2": {"mode": "joint", "mask_loss": "CEbal", "contrast": True, "detach_shell": False,
           "image_loss": "MSE + contrast"},
    "J3": {"mode": "joint", "mask_loss": "CEbal", "contrast": True, "detach_shell": True,
           "image_loss": "MSE + contrast with the shell mean detached"},
}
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
}
REVISION_OF = {spec["revision"]: version for version, spec in REVISIONS.items()}


def revision_spec(version):
    """A copy of the revision table of a config version; an unknown version (or a non-text) is refused."""
    if not isinstance(version, str) or version not in REVISIONS:
        raise ValueError(f"unknown EXP-2026-021 version {version!r}: one of {sorted(REVISIONS)}")
    return copy.deepcopy(REVISIONS[version])


def version_of(revision):
    """The config version of a revision name (``r1`` or ``r2``); anything else is refused."""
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
