"""EXP-2026-025 card §5.3: the two-way noise check on the locked CAPACITY checkpoints, a separate package.

After CAPACITY is committed, the four arms R1, J2, S2 and X2 are sampled again in eval mode, without any update, on
K1 base 44 of P1 and N1 with a combined initial noise: channel 0 (the residual) from the standard draw of seed i and
channels 1-4 (the classes) from the standard draw of seed j (``k1_joint_refine_model.initial_noise``, the function
CAPACITY used), i, j in {11, 44}; the conditions, the lock outside F and the 50 DDIM steps are CAPACITY's.

Order (the card's, with the researcher's decisions of 14/12/2026): CAPACITY must be READY before anything of the
package exists (``capacity_gate``: its decision committed and published, every file the package reads verified by its
SHA-256, a valid decision - SELECTED or NO_VARIANT_PASSED, never BLOCKED - and the §5.4 reading READ with its row,
ALL_THREE_FAIL included); otherwise the package stops by default, before its Drive folder, in the notebook, on every
resume and in every scoring. A diagnostic package (``diagnostic=True``, kept in its identity) may run on intact data
when CAPACITY is BLOCKED or its §5.4 reading is not readable; it never allows an architecture choice. Then the lock of
CAPACITY (the CAPACITY folder is only read); the two standard noise draws of seeds 11 and 44 (``initial_noise``,
5 channels, float32), made once on this runtime right after the lock, each equal (SHA-256) to the noise CAPACITY
recorded for its anchor outputs, saved and committed as ``noise|s11`` and ``noise|s44``: every run, resume and CPU
rescoring combines these saved tensors and never draws again (a reading machine's RNG may differ from the sampling
machine's); the two diagonal anchors (11, 11) and (44, 44) and one repeat of (11, 11) for every arm and case; the
anchor check against CAPACITY's outputs (noise 11, base 44) and (noise 44, base 44): noise hash, base, checkpoint,
``labels`` and ``refiner_labels`` identical, the largest difference of image, residual and class probabilities each
<= 1e-4 (``crosscheck.anchor_tolerance``, locked by the researcher on 14/12/2026; never a substitute for S2's repeat
error); only when every anchor reproduces, the two off-diagonal combinations (11, 44) and (44, 11) in the order (image
noise, mask noise); then the readings. 4 arms x 2 cases x 4 combinations + 8 repeats = 40 runs, keyed
``arm|alias|b44|r<i>|m<j>|rep<k>`` (never CAPACITY's ``arm|alias|n<noise>|b<base>``), in this package's own folder,
manifest and journal (45 units: the lock, the two noise draws, the 40 runs, the anchor check and the reading); nothing
is added to CAPACITY's 96 keys or 78 rows.

Readings (signed differences always 44 minus 11 of the variable that changes):

- labels -> image (keep i, change j), for i = 11 and i = 44: the image MAE on F ∩ valid, per eligible P1 piece the
  change of D (piece minus shell, the fixed reference voxels), of the piece and shell levels, the change of kappa on
  both cases, and on the changed stream the mean |Δp(ID 3)| and the labels that change;
- image -> labels (keep j, change i), for j = 11 and j = 44: the mean |Δp(ID 3)| on F ∩ valid, the voxels that change
  label and ID 3 state, the changes on each real piece and on the 1 mm border of the reference ID 3, N1's ID 3, and on
  the changed stream the image MAE;
- on P1 the U/V reading of each pair (U = ID 3 only in the 44 output, V = only in the 11 output, delta = X_44 - X_11,
  NA for an empty set, the expected direction U > 0 and V < 0 together);
- every measure next to the same measure between the repeat and its anchor (``exceeds_repeat``).

Mandatory negative controls: R1 returns B exactly (image and residual); S2 keeps the image when only the mask noise
changes and the class probabilities when only the image noise changes (on a deterministic CPU fixture: equality; on
the run's backend: within the repeat error of the same inputs; a failure is re-checked on the deterministic path). A
failed control blocks the interpretation. An architecture may be chosen from CAPACITY's §5.4 row only when CAPACITY is
READY and both controls pass (never with a missing decision, a hash error, an unreadable reading or a failed control). Missing or wrong hashes, missing anchors or runs are reported, never filled
with 0. A response in both directions shows sensitivity only, not pairing; the pairing conclusion is Q14 of CAPACITY,
read only when it passes its own rule. Descriptive: one training run per arm, two TRAIN patches, voxels are not
independent samples, no statistic is computed. No patient ID is printed or written.

Revisions (card §9.3 item 4, §9.4; ``profile``): the CAPACITY config's ``version`` names the revision the package
reads. r1 (``k1_025_run``, ``k1-025-jca-v1``) is unchanged: its module-level names (``VERSION``, ``RUN_TAG``,
``LOCAL_ROOT``, ``CODE``, ``S2_STREAMS``), keys, results and rescoring are the ones above. r2 (``k1_025_r2``,
``k1-025-jca-v2``, imported only when an r2 config is met) samples R1, J2, SSS, SSJ, JJJ (50 runs, 55 units) in
``EXP-2026-025_jca_capacity_r2_crosscheck`` (version ``k1-025-jca-crosscheck-v2``; on Colab under r2's local root
``/content/k1_025_r2``, the package beside its CAPACITY run, as r1's package sits beside r1's); CAPACITY is READY on
the §9.4 A2 row; the negative control is strict (Codex note after §9.3): R1 returns B on exactly 10/10 runs and SSS
passes 12/12 rows (2 cases x 2 held levels x 3 arrays: image and residual when only the mask noise changes, class
probabilities when only the image noise changes), within the repeat error; a missing arm or row, NA, NOT_EVALUATED or
an error blocks the interpretation (``BLOCKED_R1_CONTROL``, ``BLOCKED_SSS_CONTROL``), and r2 has no NOT_APPLICABLE.
r2 adds the §9.4 localisation (``localisation``, descriptive, never a gate): per arm, case, direction and held level,
the regions F, the 41- and 3-voxel pieces, the cut ID 3 region and the 1 mm border, shown by ``localisation_lines``.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import k1_021_run as K21
from . import k1_025_run as K25
from . import k1_joint_refine_geometry as KG
from . import k1_joint_refine_metrics as KM
from . import k1_joint_refine_run as KR
from . import skeleton_test_run as R
from .manifest import file_sha256, write_once_json

VERSION = "k1-025-jca-crosscheck-v1"
RUN_TAG = f"{K25.RUN_TAG}_crosscheck"
LOCAL_ROOT = K25.LOCAL_ROOT
INDEX = R.INDEX
UNITS = ("lock", "noise", "check", "crosscheck", "decision")
CODE = ("k1_025_crosscheck.py", "k1_025_run.py", "k1_025_model.py", "k1_joint_refine_model.py", "joint_pixel3d.py",
        "k1_021_run.py", "k1_joint_refine_run.py", "k1_joint_refine_metrics.py", "k1_joint_refine_geometry.py",
        "skeleton_test_run.py", "manifest.py", "drive_api.py")
FIXED = ("config.json", "identity.json", "plan.json")
ARRAYS = ("image", "residual", "mask_probs")
RET = 3
VALID_DECISIONS = ("SELECTED", "NO_VARIANT_PASSED")  # CAPACITY's run decisions the cross-check may read (not BLOCKED)
LOCK_EXTRA = ("flags", "same_device_as_capacity", "gate", "diagnostic_mode")  # the lock's own fields, not CAPACITY's
NOISE_DTYPE = "float32"

# The CAPACITY revisions this package reads, by CAPACITY config version. r1's module is imported above; r2's
# (``k1_025_r2``, which imports ``k1_025_run``) is imported only when an r2 config is met (``revision_module``).
VERSION_R2 = "k1-025-jca-crosscheck-v2"  # the r2 package's version (card §9.3 item 4; k1_025_r2.crosscheck_problems)
CAPACITY_VERSION_R2 = "k1-025-jca-v2"  # == k1_025_r2.VERSION
_REVISIONS = {K25.VERSION: K25}
_LAZY_REVISIONS = {CAPACITY_VERSION_R2: "k1_025_r2"}
REVISION_NAMES = {"r1": K25.VERSION, "r2": CAPACITY_VERSION_R2}
R2_CODE = ("k1_025_r2.py", "k1_025_r2_model.py")  # added to CODE in an r2 package's identity


def revision_module(revision="r1"):
    """The CAPACITY revision module of ``revision`` ("r1", "r2" or a CAPACITY config version): ``k1_025_run`` for
    r1, ``k1_025_r2`` for r2 (imported here, never at module import). Anything else is refused."""
    version = REVISION_NAMES.get(revision, revision) if isinstance(revision, str) else None
    if version in _REVISIONS:
        return _REVISIONS[version]
    if version in _LAZY_REVISIONS:
        from importlib import import_module

        module = import_module(f".{_LAZY_REVISIONS[version]}", __package__)
        if module.VERSION != version:
            raise RuntimeError(f"{module.__name__} serves {module.VERSION}, not {version}")
        return module
    raise ValueError(f"no cross-check revision {revision!r} (known: {sorted(REVISION_NAMES)} or "
                     f"{sorted(REVISION_NAMES.values())})")


def _rev(cfg):
    """The CAPACITY revision module of a config, from its ``version`` only; an unknown version is refused."""
    version = cfg.get("version") if isinstance(cfg, dict) else None
    if not isinstance(version, str) or version not in REVISION_NAMES.values():
        raise ValueError(f"no cross-check revision for the CAPACITY config version {version!r}")
    return revision_module(version)


def profile(cfg):
    """The package's constants for the config's revision: the CAPACITY revision and version, the package version,
    tag, Colab local root (the package folder is ``<local_root>/<run_tag>``, beside its CAPACITY run), the code of its
    identity, the negative-control arm, whether the control is strict (r2) and the CAPACITY reading table that makes
    the gate READY. r1's values are this module's r1 names."""
    module = _rev(cfg)
    if module is K25:
        return {"revision": K25.REVISION, "capacity_version": K25.VERSION, "version": VERSION, "run_tag": RUN_TAG,
                "local_root": LOCAL_ROOT, "code": CODE, "control_arm": "S2", "strict": False, "table": "TABLE_54",
                "table_label": "§5.4", "negative_control": None, "regions": None}
    return {"revision": module.REVISION, "capacity_version": module.VERSION, "version": VERSION_R2,
            "run_tag": module.CROSSCHECK_TAG, "local_root": module.LOCAL_ROOT, "code": (*CODE, *R2_CODE),
            "control_arm": module.NEGATIVE_CONTROL["arm"], "strict": True, "table": "TABLE_94_A2",
            "table_label": "§9.4 A2", "negative_control": dict(module.NEGATIVE_CONTROL),
            "regions": list(module.LOCALISATION_REGIONS)}


def _check_package_config(cfg):
    """An r2 package's crosscheck block must be r2's (``k1_025_r2.crosscheck_problems``: arms, runs, version, tag, the
    strict negative control, the localisation regions); r1's is left as it is (its loader validated it)."""
    if profile(cfg)["strict"]:
        problems = _rev(cfg).crosscheck_problems(cfg["crosscheck"])
        if problems:
            raise ValueError(f"the r2 cross-check block differs from card §9.3 item 4: {problems}")
    return cfg


def capacity_rows(cfg=None):
    """The rows of the CAPACITY reading that make the gate READY: r1's §5.4 table, r2's §9.4 A2 part."""
    return K25.TABLE_54 if cfg is None else getattr(_rev(cfg), profile(cfg)["table"])


class CapacityReader:
    """Read-only access to the CAPACITY run folder: a local copy first (``root``), else the Drive run (MD5 checked by
    its ``fetch``); nothing is ever written to it."""

    def __init__(self, root=None, drive=None):
        self.root = None if root is None else Path(root)
        self.drive = drive

    def fetch(self, relative):
        if self.root is not None and (self.root / relative).is_file():
            return self.root / relative
        if self.drive is not None:
            return self.drive.fetch(relative)
        raise FileNotFoundError(f"{Path(relative).as_posix()} is not in the CAPACITY folder")

    def has(self, relative):
        if self.root is not None and (self.root / relative).is_file():
            return True
        return bool(self.drive is not None and self.drive.has(relative))

    def sync(self, paths=None):
        raise PermissionError("the CAPACITY run folder is read only")


@dataclass
class CrossRun:
    """The cross-check's state (the fields ``k1_021_run.publish_pending`` and the journal helpers read)."""

    cfg: dict
    run_tag: str
    output: Path
    drive: object
    capacity: object
    repo: Path
    identity: dict
    say: object = print
    session: int = 1
    completed: dict = field(default_factory=dict)
    sync_pending: set = field(default_factory=set)
    hardware: dict = field(default_factory=dict)
    local: bool = False
    blocked: str = None
    diagnostic: bool = False


# ------------------------------------------------------------------------------------------------- plan ----

def run_key(arm, alias, noise_r, noise_m, repeat, base=44):
    """The key of one run: ``arm|alias|b<base>|r<noise_r>|m<noise_m>|rep<repeat>`` (card §5.3)."""
    return f"{arm}|{alias}|b{int(base)}|r{int(noise_r)}|m{int(noise_m)}|rep{int(repeat)}"


def parse_run_key(key):
    """``(arm, alias, base, noise_r, noise_m, repeat)`` of a run key; a CAPACITY output key is refused."""
    parts = str(key).split("|")
    if len(parts) != 6 or not (parts[2].startswith("b") and parts[3].startswith("r") and parts[4].startswith("m")
                               and parts[5].startswith("rep")):
        raise ValueError(f"{key!r} is not a cross-check run key (arm|alias|b<base>|r<i>|m<j>|rep<k>)")
    try:
        base, noise_r, noise_m, repeat = int(parts[2][1:]), int(parts[3][1:]), int(parts[4][1:]), int(parts[5][3:])
    except ValueError:
        raise ValueError(f"{key!r} is not a cross-check run key") from None
    return parts[0], parts[1], base, noise_r, noise_m, repeat


def anchor_runs(x):
    """``(noise_r, noise_m, repeat)`` of the anchors and the repeat, in run order."""
    return [(a["noise_r"], a["noise_m"], 0) for a in x["anchors"]] + [(*x["repeat"], 1)]


def off_diagonal_runs(x):
    i, j = x["noise_seeds"]
    return [(i, j, 0), (j, i, 0)]


def noise_key(seed):
    """The unit of one saved standard draw: ``s<seed>``."""
    return f"s{int(seed)}"


def shape_name(shape):
    """The npz name of a draw on one case grid: ``ZxYxX``."""
    return "x".join(str(int(v)) for v in shape)


def planned_keys(cfg):
    """Every unit of the package in order: the lock, the two saved noise draws, the anchors with the repeat, the anchor
    check, the two off-diagonal combinations, the decision (5 + 40 units)."""
    x = cfg["crosscheck"]
    base = x["base_seed"]
    keys = [("lock", "capacity")]
    keys += [("noise", noise_key(seed)) for seed in x["noise_seeds"]]
    keys += [("crosscheck", run_key(a, alias, i, j, k, base)) for a in x["arms"] for alias in x["aliases"]
             for i, j, k in anchor_runs(x)]
    keys += [("check", "anchors")]
    keys += [("crosscheck", run_key(a, alias, i, j, k, base)) for a in x["arms"] for alias in x["aliases"]
             for i, j, k in off_diagonal_runs(x)]
    keys += [("decision", "crosscheck")]
    runs = [k for kind, k in keys if kind == "crosscheck"]
    if len(set(keys)) != len(keys) or len(runs) != int(x["runs"]):
        raise ValueError(f"the cross-check plan has {len(runs)} runs, not the config's {x['runs']}")
    return keys


def plan(cfg, identity=None):
    """The package's plan (``plan.json``): r1's as it was; r2's also names its revision, the strict negative control
    and the localisation regions."""
    keys = planned_keys(cfg)
    prof = profile(cfg)
    out = {"run_tag": cfg["crosscheck"]["run_tag"], "version": prof["version"], "capacity_run": cfg["run_tag"],
           "planned": [f"{kind}|{key}" for kind, key in keys], "planned_units": len(keys),
           "runs": sum(kind == "crosscheck" for kind, _ in keys), "arms": cfg["crosscheck"]["arms"],
           "cases": cfg["crosscheck"]["aliases"], "base_seed": cfg["crosscheck"]["base_seed"],
           "noise_units": [noise_key(seed) for seed in cfg["crosscheck"]["noise_seeds"]],
           "rules": [("CAPACITY READY (a valid decision, the §5.4 row read, every file verified) before anything is "
                      "written; a diagnostic package runs on intact data only and never chooses an architecture"),
                     ("the standard draws of seeds 11 and 44 are made once right after the lock, equal (SHA-256) to "
                      "CAPACITY's anchor noise, saved and combined for every run, resume and rescoring (never drawn "
                      "again)"),
                     ("the anchors and the repeat run first; the off-diagonal combinations only after every anchor "
                      "reproduces CAPACITY's output within the tolerance; otherwise the package stops there"),
                     "nothing here enters CAPACITY's keys, rows, decision or selection"],
           "anchor_tolerance": cfg["crosscheck"]["anchor_tolerance"],
           "fingerprint": None if identity is None else identity["identity_sha256"]}
    if prof["strict"]:
        x = cfg["crosscheck"]
        out.update(revision=prof["revision"], negative_control=x["negative_control"],
                   localisation=x["localisation"]["regions"])
        out["rules"] = [out["rules"][0].replace("the §5.4 row read", "the §9.4 A2 row read"), *out["rules"][1:], (
            f"R1 returns B on {x['negative_control']['identity_runs']}/{x['negative_control']['identity_runs']} runs "
            f"and {x['negative_control']['arm']} passes {x['negative_control']['rows']}/"
            f"{x['negative_control']['rows']} rows within the repeat error; anything else blocks the interpretation "
            "(no NOT_APPLICABLE in r2)")]
    return out


def combined_noise(noise_r, noise_m, shape):
    """[1, 5, Z, Y, X]: channel 0 of the standard draw of ``noise_r``, channels 1-4 of the draw of ``noise_m`` (fresh
    draws: the card's recipe; the package itself combines its saved draws with ``combine``)."""
    import torch

    from .k1_joint_refine_model import initial_noise

    return torch.cat((initial_noise(noise_r, shape)[:, :1], initial_noise(noise_m, shape)[:, 1:]), dim=1)


def combine(draws, noise_r, noise_m):
    """[1, 5, Z, Y, X]: channel 0 of the saved draw of ``noise_r``, channels 1-4 of the saved draw of ``noise_m``
    (``draws``: seed -> one case's saved draw, ``load_noise``)."""
    import torch

    return torch.cat((draws[int(noise_r)][:, :1], draws[int(noise_m)][:, 1:]), dim=1)


# --------------------------------------------------------------------------------------------- CAPACITY ----

def _json(fetch, relative):
    return json.loads(Path(fetch(relative)).read_text(encoding="utf-8"))


def _npz(fetch, relative):
    with np.load(fetch(relative)) as data:
        return {key: data[key] for key in data.files}


def capacity_snapshot(fetch):
    """The CAPACITY run's config snapshot, identity and journal (read only)."""
    cfg = K21.snapshot_config(_json(fetch, "config.json"))
    _rev(cfg)._own(cfg)  # the revision of the CAPACITY config's version (r1 or r2); another version is refused
    return cfg, _json(fetch, "identity.json"), K21.read_index(fetch(INDEX))


def verify_capacity(fetch, cfg_repo=None):
    """``(record, problems)``: what the package locks from CAPACITY. Problems: the decision not committed, an arm's
    checkpoint, base 44, the geometry or an anchor output missing, unreadable or with another SHA-256, the snapshot
    config or the model code not this checkout's (``cfg_repo``: this checkout's config, None in a CPU rescoring).
    Nothing missing is ever filled in: each one is a problem."""
    return _verify_capacity(fetch, cfg_repo)[1:]


def _verify_capacity(fetch, cfg_repo=None):
    """``verify_capacity`` with CAPACITY's snapshot config first (None when it cannot be read): ``(cfg, record,
    problems)``; the model code is the revision's of that config."""
    problems = []
    try:
        cfg, identity, index = capacity_snapshot(fetch)
    except (OSError, ValueError, KeyError) as error:
        return None, None, [f"CAPACITY's config, identity or journal: {type(error).__name__}: {error}"]
    x = cfg["crosscheck"]

    def committed(kind, key):
        return index.get((kind, str(key)), {}).get("status") in K21.COMMITTED

    def checked(label, function):
        """``function()``, or None with the problem named (a missing or unreadable file is never a pass)."""
        try:
            return function()
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"{label}: missing or unreadable ({type(error).__name__}: {str(error)[:120]})")
            return None

    if not committed("decision", "capacity"):
        problems.append("CAPACITY's decision is not committed: the cross-check waits for it")
    if identity.get("config_sha256") != R._json_sha(cfg):
        problems.append("CAPACITY's identity names another config than its snapshot")
    if cfg_repo is not None and R._json_sha(cfg_repo) != R._json_sha(cfg):
        problems.append("CAPACITY ran another EXP-2026-025 config than this checkout's")
    code = identity.get("code_sha256") or {}
    for name, digest in _rev(cfg).model_code_sha256().items():
        if code.get(name) != digest:
            problems.append(f"{name}: this checkout's model code differs from CAPACITY's")
    record = {"run_tag": cfg["run_tag"], "identity_sha256": identity.get("identity_sha256"),
              "config_sha256": identity.get("config_sha256"), "git_sha": identity.get("git_sha"),
              "arms": {}, "bases": {}, "geometry": {}, "anchors": {}, "decision": None, "devices": None}
    if committed("decision", "capacity"):
        entry = index[("decision", "capacity")]
        record["decision"] = checked("CAPACITY's decision", lambda: {
            "path": entry["path"], "sha256": file_sha256(fetch(entry["path"])), "descriptive": entry.get("descriptive"),
            "descriptive_sha256": file_sha256(fetch(entry["descriptive"])) if entry.get("descriptive") else None})
        problems += _published(fetch, index, entry)
    for arm in x["arms"]:
        if not committed("train", arm):
            problems.append(f"train {arm} is not committed")
            continue
        train = checked(f"train {arm}", lambda arm=arm: _json(fetch, index[("train", arm)]["path"]))
        digest = None if train is None else checked(f"{arm}'s checkpoint",
                                                    lambda train=train: file_sha256(fetch(train["checkpoint"])))
        if digest is None:
            continue
        if digest != train["checkpoint_sha256"]:
            problems.append(f"{arm}: the checkpoint differs from its recorded SHA-256")
        record["arms"][arm] = {"checkpoint": train["checkpoint"], "checkpoint_sha256": train["checkpoint_sha256"],
                               "start_sha256": train["start_sha256"], "draw_sha256": train["draw_sha256"],
                               "final_sha256": train["final_sha256"], "device": train.get("device")}
    if not committed("lock", "geometry"):
        problems.append("CAPACITY has no geometry lock")
        return cfg, record, problems
    lock = checked("CAPACITY's geometry lock", lambda: _json(fetch, index[("lock", "geometry")]["path"]))
    if lock is None:
        return cfg, record, problems
    base_seed = x["base_seed"]
    for alias in x["aliases"]:
        meta = (lock.get("cases") or {}).get(alias)
        g = None if meta is None else checked(f"{alias}'s geometry", lambda meta=meta: _npz(fetch, meta["npz"]))
        if g is None:
            if meta is None:
                problems.append(f"{alias}: not in CAPACITY's geometry lock")
            continue
        if KG.arrays_sha256(g) != meta["arrays_sha256"]:
            problems.append(f"{alias}: the geometry differs from CAPACITY's lock")
        record["geometry"][alias] = {"npz": meta["npz"], "record": meta["record"],
                                     "arrays_sha256": meta["arrays_sha256"]}
        key = KR.base_key(alias, base_seed)
        if not committed("base", key):
            problems.append(f"base {key} is not committed")
            continue
        unit = checked(f"base {key}", lambda key=key: _json(fetch, index[("base", key)]["path"]))
        digest = None if unit is None else checked(f"base {key}'s file",
                                                   lambda unit=unit: file_sha256(fetch(unit["file"])))
        if digest is None:
            continue
        if digest != unit["file_sha256"]:
            problems.append(f"base {key}: the file differs from its SHA-256")
        record["bases"][alias] = {"file": unit["file"], "file_sha256": unit["file_sha256"],
                                  "base_patch_sha256": unit["base_patch_sha256"]}
        for anchor in x["anchors"]:
            for arm in x["arms"]:
                out_key = K21.output_key(arm, alias, anchor["capacity_noise"], anchor["capacity_base"])
                if not committed("output", out_key):
                    problems.append(f"the anchor output {out_key} is not committed")
                    continue
                path = index[("output", out_key)]["path"]
                unit = checked(f"the anchor output {out_key}", lambda path=path: _json(fetch, path))
                digest = None if unit is None else checked(
                    f"the anchor output {out_key}'s file", lambda unit=unit: file_sha256(fetch(unit["file"])))
                if digest is None:
                    continue
                if digest != unit["file_sha256"]:
                    problems.append(f"the anchor output {out_key} differs from its SHA-256")
                record["anchors"][out_key] = {"path": path, "file": unit["file"], "file_sha256": unit["file_sha256"],
                                              "noise_sha256": unit["noise_sha256"],
                                              "base_patch_sha256": unit["base_patch_sha256"],
                                              "checkpoint_sha256": unit["checkpoint_sha256"]}
    if committed("lock", "compute"):
        flags = checked("CAPACITY's compute lock", lambda: _json(fetch, index[("lock", "compute")]["path"])["flags"])
        record["devices"] = None if flags is None else {"compute_lock": flags.get("device")}
    return cfg, record, problems


def _published(fetch, index, entry):
    """CAPACITY's decision files (each file its journal line names) against its latest confirmed publication manifest
    (the run's own SHA-256 list, written when Drive confirmed it): a decision not yet published, missing from the
    manifest or with another SHA-256 is a problem (card §5.3, Codex review of 14/12/2026)."""
    confirmed = [e for (kind, _), e in index.items() if kind == "remote" and e.get("status") == "CONFIRMED"]
    if not confirmed:
        return ["CAPACITY's publication is not confirmed: the cross-check waits for its manifest"]
    latest = max(confirmed, key=lambda e: int(e.get("session") or 0))
    try:
        manifest = _json(fetch, latest["manifest"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        return [f"CAPACITY's confirmed manifest: missing or unreadable ({type(error).__name__})"]
    problems = []
    for name in K21.line_files(entry):
        if name not in manifest:
            problems.append(f"CAPACITY's {name} is not in its confirmed manifest")
            continue
        try:
            digest = file_sha256(fetch(name))
        except OSError as error:
            problems.append(f"CAPACITY's {name}: missing or unreadable ({type(error).__name__})")
            continue
        if digest != manifest[name]:
            problems.append(f"CAPACITY's {name} differs from its confirmed manifest")
    return problems


def capacity_gate(reading, problems=(), *, cfg=None):
    """Card §5.3 with the researcher's decision of 14/12/2026: may the cross-check read CAPACITY? ``reading`` is
    ``capacity_reading``'s, ``problems`` ``verify_capacity``'s. READY: every file verified, a valid decision
    (``VALID_DECISIONS``) and the §5.4 reading READ with a row of the card's table (ALL_THREE_FAIL included).
    CAPACITY_BLOCKED (decision BLOCKED) and NOT_READABLE (no §5.4 row) on intact data stop the package by default
    (a diagnostic package may run, never choosing an architecture); DATA_NOT_INTACT (a missing or changed file, a
    missing or invalid decision) always stops it. ``cfg`` names the revision (None: r1); for r2 the row must be one of
    card §9.4's A2 part (``k1_025_r2.TABLE_94_A2``, JJJ_FAILS included; r1's row names are refused)."""
    rows = capacity_rows(cfg)
    label = "§5.4" if cfg is None else profile(cfg)["table_label"]
    head = {"decision": reading.get("decision"), "jca_status": reading.get("jca_status"),
            "jca_row": reading.get("jca_row")}
    if problems or reading.get("status") != "OK":
        reasons = list(problems) or [f"CAPACITY's decision: {reading.get('status')} ({reading.get('reason')})"]
        return {**head, "status": "DATA_NOT_INTACT", "data_intact": False, "reasons": reasons}
    if head["decision"] == "BLOCKED":
        if reading.get("j0_diagnostic") and cfg is not None and profile(cfg)["strict"]:
            head["auto_diagnostic"] = True
        return {**head, "status": "CAPACITY_BLOCKED", "data_intact": True,
                "reasons": [f"CAPACITY's decision is BLOCKED ({label} {head['jca_status']})"]}
    if head["decision"] not in VALID_DECISIONS:
        return {**head, "status": "DATA_NOT_INTACT", "data_intact": False,
                "reasons": [f"CAPACITY's decision {head['decision']!r} is not one of {list(VALID_DECISIONS)}"]}
    if head["jca_status"] != "READ" or head["jca_row"] not in rows:
        return {**head, "status": "NOT_READABLE", "data_intact": True,
                "reasons": [f"the {label} reading is {head['jca_status']} (row {head['jca_row']})"]}
    return {**head, "status": "READY", "data_intact": True, "reasons": []}


def allowed_by(gate, diagnostic):
    """Does the gate let the package run (READY; or a diagnostic package on intact data)?"""
    return gate["status"] == "READY" or (bool(diagnostic) and bool(gate.get("data_intact")))


def capacity_check(fetch, cfg_repo=None):
    """``(record, problems, gate)`` of CAPACITY, read only (``verify_capacity`` then ``capacity_gate``), read with the
    revision of CAPACITY's own config (else ``cfg_repo``'s)."""
    cfg, record, problems = _verify_capacity(fetch, cfg_repo)
    cfg = cfg if cfg is not None else cfg_repo
    reading = (capacity_reading(record, fetch, cfg=cfg) if record is not None
               else {"status": "MISSING", "reason": "CAPACITY cannot be read"})
    return record, problems, capacity_gate(reading, problems, cfg=cfg)


def capacity_check_of_run(state):
    """The notebook's check before §5.3: ``capacity_check`` on the CAPACITY run of this runtime (its local files,
    else Drive with MD5), its gate with the problems."""
    _, problems, gate = capacity_check(lambda relative: R._local(state, relative), state.cfg)
    return {**gate, "problems": list(problems)}


def _stop_unless_ready(fetch, cfg, diagnostic):
    """``(record, gate)`` when the package may run, else ``StopRun`` (before anything of the package is written)."""
    record, problems, gate = capacity_check(fetch, cfg)
    if problems:
        raise K21.StopRun("CAPACITY is not ready for the cross-check: " + "; ".join(problems[:6]))
    if not allowed_by(gate, diagnostic):
        raise K21.StopRun(f"CAPACITY is not ready for the cross-check: {gate['status']} ({'; '.join(gate['reasons'])})"
                          + ("" if not gate["data_intact"] else "; the cross-check stops by default (a diagnostic "
                             "package on intact data needs diagnostic=True and never chooses an architecture)"))
    return record, gate


def _case_shapes(fetch, lock, aliases):
    """Each case's grid [Z, Y, X] from CAPACITY's locked case record."""
    return {alias: tuple(int(v) for v in _json(fetch, lock["geometry"][alias]["record"])["patch_shape_zyx"])
            for alias in aliases}


def load_noise(fetch, index, cfg, shapes):
    """``(draws, problems)``: case alias -> seed -> the saved standard draw (torch float32 [1, 5, Z, Y, X]) of the
    committed ``noise|s<seed>`` units, checked before any use: the record against its journal line, the file against
    the record, dtype float32, the shape of each case grid and each array's tensor SHA-256 against the journal line
    and the record. A missing or changed draw is a problem, never drawn again (``shapes``: the cases to load)."""
    import torch

    from .k1_joint_refine_model import JOINT_CHANNELS

    x = cfg["crosscheck"]
    draws, problems = {alias: {} for alias in shapes}, []
    for seed in x["noise_seeds"]:
        key = noise_key(seed)
        entry = index.get(("noise", key))
        if entry is None or entry.get("status") != "LOCKED":
            problems.append(f"noise {key}: not locked (the saved draw is missing; it is never drawn again)")
            continue
        try:
            path = fetch(entry["path"])
            if file_sha256(path) != entry.get("sha256"):
                problems.append(f"noise {key}: the record differs from its journal line")
                continue
            record = json.loads(Path(path).read_text(encoding="utf-8"))
            file = fetch(record["file"])
            if file_sha256(file) != record["file_sha256"]:
                problems.append(f"noise {key}: the file differs from its SHA-256")
                continue
            with np.load(file) as data:
                stored = {name: data[name] for name in data.files}
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"noise {key}: the record or its file is missing or unreadable ({type(error).__name__})")
            continue
        locked = entry.get("tensor_sha256") or {}
        for alias, shape in shapes.items():
            name = shape_name(shape)
            array = stored.get(name)
            if array is None or array.dtype != np.float32 or tuple(array.shape) != (1, JOINT_CHANNELS, *shape):
                problems.append(f"noise {key}: no float32 [1, {JOINT_CHANNELS}, {name}] draw for {alias}")
                continue
            digest = R._tensor_sha(array)
            if digest != locked.get(name) or digest != ((record.get("arrays") or {}).get(name) or {}).get(
                    "tensor_sha256"):
                problems.append(f"noise {key}: the {name} draw differs from its locked SHA-256")
                continue
            draws[alias][int(seed)] = torch.from_numpy(np.array(array, copy=True))
    return draws, problems


def case_inputs(fetch, cfg, lock_record, alias):
    """The arrays of one case on base 44, rebuilt from CAPACITY's locked files (hashes checked again)."""
    from .k1_joint_refine_model import condition_stack, scaffold_onehot

    meta, base_unit = lock_record["geometry"][alias], lock_record["bases"][alias]
    g = _npz(fetch, meta["npz"])
    if KG.arrays_sha256(g) != meta["arrays_sha256"]:
        raise ValueError(f"{alias}: the geometry differs from the lock")
    record = _json(fetch, meta["record"])
    if file_sha256(fetch(base_unit["file"])) != base_unit["file_sha256"]:
        raise ValueError(f"{alias}: base 44 differs from its SHA-256")
    base = KR.patch_of_frame(_npz(fetch, base_unit["file"])["frame"].astype(np.float32), record["patch_start_zyx"],
                             record["patch_shape_zyx"])
    if KG.array_sha256(base) != base_unit["base_patch_sha256"]:
        raise ValueError(f"{alias}: base 44 differs from its record")
    return {"g": g, "record": record, "base": base, "shape": tuple(int(v) for v in record["patch_shape_zyx"]),
            "condition": condition_stack(base, g["pre"], g["k"], g["alpha"]),
            "scaffold_onehot": scaffold_onehot(g["scaffold"]),
            "presence": float(cfg["refiner"]["presence"][alias])}


def case_tensors(inputs, device):
    import torch

    return {"condition": torch.from_numpy(inputs["condition"])[None].to(device),
            "presence": torch.tensor([[inputs["presence"]]], device=device),
            "edit": torch.from_numpy(np.asarray(inputs["g"]["edit"], bool))[None].to(device),
            "scaffold": torch.from_numpy(inputs["scaffold_onehot"])[None].to(device)}


# ---------------------------------------------------------------------------------------------- the run ----

def build_identity(cfg, capacity_record, repo, *, local=False, diagnostic=False):
    """The package's identity: r1's fields as they were; an r2 package's also carry its revision and CAPACITY's
    config version (and r2's two model modules in its code); ``diagnostic_mode`` in both."""
    import subprocess

    prof = profile(cfg)
    repo = Path(repo)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=False)
    identity = {"experiment": _rev(cfg).EXPERIMENT, "package": "crosscheck (card §5.3)", "version": prof["version"],
                "run_tag": cfg["crosscheck"]["run_tag"], "capacity_run_tag": cfg["run_tag"],
                "capacity_identity_sha256": capacity_record["identity_sha256"],
                "capacity_decision_sha256": (capacity_record["decision"] or {}).get("sha256"),
                "config_sha256": R._json_sha(cfg), "crosscheck_sha256": R._json_sha(cfg["crosscheck"]),
                "code_sha256": {f"rhuh_synthesis/{name}": KR.lf_sha256(repo / "rhuh_synthesis" / name)
                                for name in prof["code"] if (repo / "rhuh_synthesis" / name).is_file()},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "git_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
                "mode": "local" if local else "drive", "diagnostic_mode": bool(diagnostic)}
    if prof["strict"]:
        identity.update(package="crosscheck r2 (card §9.3 item 4, §5.3)", revision=prof["revision"],
                        capacity_version=cfg["version"])
    identity["identity_sha256"] = R._json_sha(identity)
    return identity


def new_state(*, cfg, output, drive, capacity, repo, resume=False, say=print, hardware=None, local=False,
              diagnostic=False):
    """The package's state: a new folder refuses existing files; a resumed one must keep its identity (its diagnostic
    mode included). CAPACITY is checked first (``capacity_check``: files and hashes, then READY, or intact data for a
    diagnostic package); a problem stops here, before any file of the package is written. An r2 package's crosscheck
    block is checked first (``_check_package_config``)."""
    _check_package_config(cfg)
    output = Path(output).resolve()
    record, gate = _stop_unless_ready(capacity.fetch, cfg, diagnostic)
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("the cross-check folder already has files: keep them, or resume this exact package")
    output.mkdir(parents=True, exist_ok=True)
    identity = build_identity(cfg, record, repo, local=local, diagnostic=diagnostic)
    state = CrossRun(cfg=cfg, run_tag=cfg["crosscheck"]["run_tag"], output=output, drive=drive, capacity=capacity,
                     repo=Path(repo), identity=identity, say=say, hardware=dict(hardware or {}), local=bool(local),
                     diagnostic=bool(diagnostic))
    files = []
    if resume:
        stored = json.loads(R._local(state, "identity.json").read_text(encoding="utf-8"))
        if stored != identity:
            differ = sorted(k for k in set(stored) | set(identity) if stored.get(k) != identity.get(k))
            raise ValueError(f"a resumed cross-check must keep its identity; it differs in {differ}")
        R._local(state, INDEX)
        state.completed = K21.read_index(output / INDEX, units=UNITS)
        state.session = 1 + sum(1 for kind, _ in state.completed if kind == "session")
    else:  # each with its SHA-256 sidecar, sent now: a runtime lost before the first full sync keeps them on Drive
        for name, value in (("config.json", {"config": cfg, "capacity": record}), ("identity.json", identity),
                            ("plan.json", plan(cfg, identity))):
            path = write_once_json(output / name, value)[0]
            files += [path, path.with_name(f"{path.name}.sha256")]
    session = {"session": state.session, "resumed": bool(resume), "hardware": state.hardware,
               "environment": KR.environment(), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    relative = K21._unique(state, f"sessions/session_{state.session}.json")
    files.append(R._write_json(state, relative, session))
    R._done(state, "session", state.session, relative, "COMPLETE")
    K21.publish(state, files)
    say(f"Cross-check session {state.session} of {state.run_tag}" + (" (resumed)" if resume else "")
        + (" - LOCAL mode, no Drive" if local else "") + f"; CAPACITY {gate['status']}"
        + (" - DIAGNOSTIC package: no architecture choice" if diagnostic else ""))
    return state


def prepare_local(*, repo_root, capacity_root, output_root, resume=False, say=print, diagnostic=False,
                  revision="r1"):
    """The declared local mode: a downloaded CAPACITY folder (read only) and a local package folder (no Drive).
    ``revision`` ("r1" by default, or "r2") names the CAPACITY config this checkout loads."""
    repo = Path(repo_root).resolve()
    cfg = revision_module(revision).load_config(repo)
    output = Path(output_root).resolve() / cfg["crosscheck"]["run_tag"]
    import torch

    hardware = {"device": "cuda" if torch.cuda.is_available() else "cpu"}
    capacity = CapacityReader(capacity_root)
    _stop_unless_ready(capacity.fetch, cfg, diagnostic)  # before the package's folder exists
    return new_state(cfg=cfg, output=output, drive=K21.LocalStore(output), capacity=capacity, repo=repo,
                     resume=resume, say=say, hardware=hardware, local=True, diagnostic=diagnostic)


def prepare(*, api, repo_root, resume=False, local_root=None, capacity_local=None, say=print, diagnostic=False,
            revision="r1"):
    """Colab: CAPACITY's run folder read only (a local copy of this runtime first, else Drive) and checked
    (``capacity_check``: READY, or intact data for a diagnostic package) before the package's own Drive folder
    ``EXP-2026-025/EXP-2026-025_jca_capacity_r1_crosscheck`` is opened or created (a real Drive write first).
    ``revision="r2"``: r2's config, CAPACITY ``EXP-2026-025_jca_capacity_r2`` and the package
    ``EXP-2026-025/EXP-2026-025_jca_capacity_r2_crosscheck``; ``local_root`` defaults to the revision's
    (``/content/k1_025`` for r1, ``/content/k1_025_r2`` for r2, ``profile``)."""
    from .drive_api import DriveInventory, DriveRun

    repo = Path(repo_root).resolve()
    cfg = revision_module(revision).load_config(repo)
    _check_package_config(cfg)
    hardware = K21.check_gpu(cfg, say)
    local_root = Path(profile(cfg)["local_root"] if local_root is None else local_root).resolve()
    inventory = DriveInventory(api)
    base, expect = tuple(cfg["output"]["drive_base"]), tuple(cfg["output"]["expect_in_base"])
    say("CAPACITY (read only)")
    capacity_drive = DriveRun.open(api, base, (*cfg["output"]["drive_run"], cfg["run_tag"]),
                                   local_root / "_capacity_read_only", expect_in_base=expect, inventory=inventory)
    capacity = CapacityReader(capacity_local, capacity_drive)
    _stop_unless_ready(capacity.fetch, cfg, diagnostic)  # before the package's Drive folder is created or opened
    tag = cfg["crosscheck"]["run_tag"]
    drive = DriveRun.open(api, base, tuple(cfg["crosscheck"]["drive_run"]), local_root / tag, expect_in_base=expect,
                          create=not resume, inventory=inventory, last=(INDEX,))
    drive.preflight()
    return new_state(cfg=cfg, output=local_root / tag, drive=drive, capacity=capacity, repo=repo, resume=resume,
                     say=say, hardware=hardware, diagnostic=diagnostic)


def _lock(state):
    """CAPACITY verified again and 020's compute flags set, every session; the ``lock|capacity`` unit (its references
    and the first session's flags) once. A later session whose flags or device differ records it (like CAPACITY's
    ``lock_compute``); a locked reference that changed stops the run."""
    try:
        record, gate = _stop_unless_ready(state.capacity.fetch, state.cfg, state.diagnostic)
    except K21.StopRun as error:
        raise K21.StopRun(f"CAPACITY changed or is incomplete: {error}") from None
    flags = K21.set_compute_flags(state.cfg)
    if not R._complete(state, "lock", "capacity"):
        relative = K21._unique(state, "checks/capacity_lock.json")
        path = R._write_json(state, relative, {**record, "flags": flags,
                                               "same_device_as_capacity": flags["device"] == (
                                                   record["devices"] or {}).get("compute_lock"),
                                               "gate": gate, "diagnostic_mode": state.diagnostic})
        R._done(state, "lock", "capacity", relative, "LOCKED", sha256=file_sha256(path))
        K21.publish(state, [path])
    lock = K21._entry_json(state, "lock", "capacity")
    if {k: v for k, v in lock.items() if k not in LOCK_EXTRA} != K21._plain(record):
        raise K21.StopRun("CAPACITY's references differ from this package's lock")
    if lock["flags"] != flags and not R._complete(state, "check", f"compute_session{state.session}"):
        relative = K21._unique(state, f"checks/compute_session{state.session}.json")
        path = R._write_json(state, relative, {"flags": flags, "differs_from_lock": True})
        R._done(state, "check", f"compute_session{state.session}", relative, "COMPLETE", differs=True)
        K21.publish(state, [path])
        state.say("  compute flags or device differ from the package's first session (recorded)")
    return lock


def _lock_noise(state, lock):
    """Card §5.3 (researcher's decision of 14/12/2026): the standard draws of the noise seeds, made once on this runtime
    right after the lock (``initial_noise``, float32 [1, 5, Z, Y, X], one array per case grid), each equal (SHA-256) to
    the noise CAPACITY recorded for its anchor outputs (seed, base 44) of every arm and case, staged, read back and
    committed as ``noise|s<seed>`` with the shape, dtype and hashes in the journal line. A draw that differs from
    CAPACITY's stops the package (this runtime's RNG is not CAPACITY's); nothing is loosened."""
    from .k1_joint_refine_model import initial_noise

    x = state.cfg["crosscheck"]
    shapes = _case_shapes(state.capacity.fetch, lock, x["aliases"])
    for seed in x["noise_seeds"]:
        key = noise_key(seed)
        if R._complete(state, "noise", key):
            continue
        R._done(state, "noise", key, None, "STARTED")
        arrays, entries, problems = {}, {}, []
        anchors = [a for a in x["anchors"] if int(a["capacity_noise"]) == int(seed)]
        if not anchors:
            problems.append(f"no anchor of CAPACITY has noise {seed}")
        for alias, shape in shapes.items():
            name = shape_name(shape)
            if name not in arrays:
                arrays[name] = np.ascontiguousarray(initial_noise(seed, shape).numpy(), dtype=np.float32)
                entries[name] = {"shape": list(arrays[name].shape), "tensor_sha256": R._tensor_sha(arrays[name]),
                                 "aliases": [], "capacity_anchor_outputs": []}
            entries[name]["aliases"].append(alias)
            for anchor in anchors:
                for arm in x["arms"]:
                    out_key = K21.output_key(arm, alias, anchor["capacity_noise"], anchor["capacity_base"])
                    recorded = (lock["anchors"].get(out_key) or {}).get("noise_sha256")
                    entries[name]["capacity_anchor_outputs"].append(out_key)
                    if recorded != entries[name]["tensor_sha256"]:
                        problems.append(f"{out_key}: CAPACITY's noise {str(recorded)[:12]} is not this runtime's "
                                        f"draw {entries[name]['tensor_sha256'][:12]}")
        if problems:
            message = (f"the standard draw of seed {seed} differs from CAPACITY's (another RNG; no tolerance on the "
                       "noise): " + "; ".join(problems[:4]))
            K21._mark_failed(state, "noise", key, None, message[:300])
            raise K21.StopRun(message)
        stem = K21._free_stem(state, f"noise/s{int(seed)}_session{state.session}", (".npz", ".npz.partial", ".json"))
        final = state.output / f"{stem}.npz"
        staging = final.with_name(final.name + ".partial")
        final.parent.mkdir(parents=True, exist_ok=True)
        with open(staging, "wb") as stream:
            np.savez(stream, **arrays)  # not compressed: random floats do not compress
        with np.load(staging) as data:
            reread = {name: data[name] for name in data.files}
        if set(reread) != set(arrays) or not all(reread[n].dtype == np.float32 and np.array_equal(reread[n], arrays[n])
                                                 for n in arrays):
            raise ValueError(f"noise {key}: the staged file differs from the draw")
        os.replace(staging, final)
        record = {"key": key, "seed": int(seed), "dtype": NOISE_DTYPE, "arrays": entries, "file": f"{stem}.npz",
                  "file_sha256": file_sha256(final), "status": "LOCKED", "session": state.session,
                  "source": ("k1_joint_refine_model.initial_noise on this runtime (CPU generator), equal to CAPACITY's "
                             "recorded anchor noise; every run, resume and rescoring combines this saved draw")}
        relative = f"{stem}.json"
        path = R._write_json(state, relative, record)
        R._done(state, "noise", key, relative, "LOCKED", sha256=file_sha256(path), dtype=NOISE_DTYPE,
                shapes={n: e["shape"] for n, e in entries.items()},
                tensor_sha256={n: e["tensor_sha256"] for n, e in entries.items()})
        K21.publish(state, [final, path])
        state.say(f"  noise {key}: saved ({', '.join(entries)}), equal to CAPACITY's anchor noise")


def sample_run(state, model, inputs, tensors, alphas, arm, alias, noise_r, noise_m, repeat, checkpoint_sha256, draws):
    """One run, validated, staged, read back and committed (npz + JSON record), like CAPACITY's outputs (no trace, no
    NIfTI). ``draws``: seed -> this case's saved standard draw (``load_noise``); never a new draw."""
    from .k1_joint_refine_model import compose, refine_sample

    cfg, x = state.cfg, state.cfg["crosscheck"]
    key = run_key(arm, alias, noise_r, noise_m, repeat, x["base_seed"])
    R._done(state, "crosscheck", key, None, "STARTED")
    started = time.perf_counter()
    noise = combine(draws, noise_r, noise_m)
    out = refine_sample(model, tensors["condition"], tensors["presence"], tensors["edit"], tensors["scaffold"],
                        alphas=alphas, steps=cfg["refiner"]["sample_steps"], arm=_rev(cfg).spec_of(cfg, arm)["mode"],
                        initial_noise=noise.to(tensors["edit"].device))
    residual = out["residual"][0, 0].float().cpu().numpy()
    probabilities = out["mask_probs"][0].float().cpu().numpy()
    refiner_labels = out["labels"][0].cpu().numpy().astype(np.uint8)
    g = inputs["g"]
    image, labels = compose(inputs["base"], residual, g["alpha"], g["edit"], g["scaffold"], refiner_labels)
    arrays = {"residual": residual, "mask_probs": probabilities, "refiner_labels": refiner_labels, "image": image,
              "labels": labels, "affine": np.asarray(g["affine"], np.float64),
              "alpha": np.asarray(g["alpha"], np.float32), "edit": np.asarray(g["edit"], bool)}
    K21.validate_output_arrays(arrays, inputs["shape"], traced=False, trace_steps=[])
    stem = K21._free_stem(state, f"runs/{arm}/{alias}_b{x['base_seed']}_r{noise_r}_m{noise_m}_rep{repeat}"
                                 f"_session{state.session}", (".npz", ".npz.partial", ".json"))
    final = state.output / f"{stem}.npz"
    staging = final.with_name(final.name + ".partial")
    final.parent.mkdir(parents=True, exist_ok=True)
    with open(staging, "wb") as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(staging) as data:
        reread = {name: data[name] for name in data.files}
    K21.validate_output_arrays(reread, inputs["shape"], traced=False, trace_steps=[])
    if not all(np.array_equal(reread[name], arrays[name]) for name in arrays):
        raise ValueError(f"{key}: the staged file differs from the arrays")
    os.replace(staging, final)
    unit = {"key": key, "arm": arm, "alias": alias, "base_seed": int(x["base_seed"]), "noise_r": int(noise_r),
            "noise_m": int(noise_m), "repeat": int(repeat), "status": "COMPLETE", "verification": "LOCAL_VERIFIED",
            "seconds": time.perf_counter() - started, "file": f"{stem}.npz", "file_sha256": file_sha256(final),
            "checkpoint_sha256": checkpoint_sha256, "base_patch_sha256": KG.array_sha256(inputs["base"]),
            "noise_sha256": R._tensor_sha(noise), "noise_r_sha256": R._tensor_sha(draws[int(noise_r)]),
            "noise_m_sha256": R._tensor_sha(draws[int(noise_m)]), "noise_source": "the saved draws noise|s<seed>",
            "steps_checked_finite": out["steps_checked"], "arrays": K21.array_summary(reread),
            "label_provenance": "synthetic: refiner prediction inside F, the oracle scaffold outside",
            "session": state.session}
    relative = f"{stem}.json"
    path = R._write_json(state, relative, unit)
    R._done(state, "crosscheck", key, relative, "COMPLETE")
    K21.publish(state, [final, path])
    return unit


def _sample_all(state, runs, lock, device):
    """Sample ``runs`` ((noise_r, noise_m, repeat) per arm and case) that are not committed yet."""
    import torch

    from .joint_pixel3d import cosine_schedule

    cfg, x = state.cfg, state.cfg["crosscheck"]
    alphas = cosine_schedule(cfg["refiner"]["timesteps"]).to(device)
    inputs = {alias: case_inputs(state.capacity.fetch, cfg, lock, alias) for alias in x["aliases"]}
    draws, problems = load_noise(lambda relative: R._local(state, relative), state.completed, cfg,
                                 {alias: inputs[alias]["shape"] for alias in x["aliases"]})
    if problems:
        raise K21.StopRun("the saved noise cannot be used: " + "; ".join(problems[:4]))
    for arm in x["arms"]:
        pending = [(alias, run) for alias in x["aliases"] for run in runs
                   if not R._complete(state, "crosscheck", run_key(arm, alias, *run, x["base_seed"]))]
        if not pending:
            continue
        reference = lock["arms"][arm]
        path = state.capacity.fetch(reference["checkpoint"])
        if file_sha256(path) != reference["checkpoint_sha256"]:
            raise K21.StopRun(f"{arm}: the checkpoint differs from CAPACITY's lock")
        model, meta = _rev(cfg).load_checkpoint(path, cfg=cfg, variant=arm, device=device,
                                                identity=lock["identity_sha256"])
        if meta["arm"] != arm or meta["identity"] != lock["identity_sha256"]:
            raise K21.StopRun(f"{arm}: the checkpoint is not CAPACITY's {arm}")
        for alias, run in pending:
            key = run_key(arm, alias, *run, x["base_seed"])
            try:
                sample_run(state, model, inputs[alias], case_tensors(inputs[alias], device), alphas, arm, alias,
                           *run, reference["checkpoint_sha256"], draws[alias])
            except Exception as error:
                K21._mark_failed(state, "crosscheck", key, None, KR.redact(f"{type(error).__name__}: {error}")[:300])
                raise
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


def run(state, *, device=None):
    """The package in the card's order; resumable (committed units are kept). Returns the stored reading."""
    x = state.cfg["crosscheck"]
    device = device or KR._device()
    if R._complete(state, "decision", "crosscheck"):
        state.say("The cross-check reading is committed; a later session does not score again (CPU: rescore)")
        return K21._entry_json(state, "decision", "crosscheck")
    lock = _lock(state)
    _lock_noise(state, lock)
    _sample_all(state, anchor_runs(x), lock, device)
    if not R._complete(state, "check", "anchors"):
        check = anchor_check(state.output, fetch=lambda relative: R._local(state, relative),
                             capacity_fetch=state.capacity.fetch)
        relative = K21._unique(state, f"checks/anchors_session{state.session}.json")
        path = R._write_json(state, relative, check)
        R._done(state, "check", "anchors", relative, "COMPLETE", outcome=check["status"])
        K21.publish(state, [path])
        state.say(f"Anchors: {check['status']} (largest differences {check['largest']})")
    check = K21._entry_json(state, "check", "anchors")
    if check["status"] == "REPRODUCED":
        _sample_all(state, off_diagonal_runs(x), lock, device)
    else:
        state.say("The anchors do not reproduce CAPACITY: the off-diagonal combinations are not run")
    result = score(state.output, fetch=lambda relative: R._local(state, relative), capacity_fetch=state.capacity.fetch)
    relative = K21._unique(state, f"crosscheck_session{state.session}.json")
    path = R._write_json(state, relative, result)
    R._done(state, "decision", "crosscheck", relative, "COMPLETE", outcome=result["status"])
    K21.publish(state, [path])
    state.say(f"Cross-check: {result['status']}; interpretation {result['interpretation']['status']}")
    return result


def run_phase(state, **options):
    """Notebook helper: ``run`` with its failure recorded (traceback, phase line) instead of lost. A failure blocks
    this session (a resumed session retries, like the runner's phases)."""
    if state.blocked:
        state.say(f"CROSSCHECK: not run, the package is BLOCKED in this session ({state.blocked})")
        return None
    began = time.perf_counter()
    try:
        return run(state, **options)
    except Exception as error:  # noqa: BLE001 - recorded with its traceback, then the cell stops
        trace = K21._failure(state, "CROSSCHECK", error)
        trace.write_text(KR.redact(trace.read_text(encoding="utf-8")), encoding="utf-8")
        message = KR.redact(f"{type(error).__name__}: {error}")
        state.blocked = f"CROSSCHECK failed: {message[:300]}"
        relative = K21._unique(state, f"phases/CROSSCHECK_session{state.session}.json")
        path = R._write_json(state, relative, {"phase": "CROSSCHECK", "status": "FAILED", "error": message[:600],
                                               "traceback": R._rel(state, trace),
                                               "seconds": time.perf_counter() - began})
        R._done(state, "phase", "CROSSCHECK", relative, "FAILED", error=message[:300])
        K21.publish(state, [trace, path])
        state.say(f"CROSSCHECK: FAILED ({message[:200]}); traceback {R._rel(state, trace)}")
        return None


publish_pending = K21.publish_pending


# --------------------------------------------------------------------------------------------- readings ----

def _f64(a):
    return np.asarray(a, np.float64)


def _max_abs(a, b, region=None):
    """The largest |a - b| (float64), on ``region`` (same grid) when given; None on an empty region (NA, never 0)."""
    d = np.abs(_f64(a) - _f64(b))
    if region is not None:
        d = d[np.asarray(region, bool)]
    return float(d.max()) if d.size else None


def _mean_abs(a, b, region):
    region = np.asarray(region, bool)
    return float(np.abs(_f64(a) - _f64(b))[region].mean()) if region.any() else None


def _diff(a, b):
    return None if a is None or b is None else a - b


def _run_arrays(fetch, index, key):
    """``(unit, arrays, problem)`` of a committed run: its record and arrays, or the problem (a missing, unreadable
    or changed file); ``(None, None, None)`` when the run is not committed."""
    entry = index.get(("crosscheck", key))
    if entry is None or entry.get("status") != "COMPLETE":
        return None, None, None
    try:
        unit = _json(fetch, entry["path"])
        path = fetch(unit["file"])
        if file_sha256(path) != unit["file_sha256"]:
            return None, None, f"{key}: the file differs from its SHA-256"
        with np.load(path) as data:
            arrays = {name: data[name] for name in data.files}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return None, None, f"{key}: the record or its file is missing or unreadable ({type(error).__name__})"
    return unit, arrays, None


def load_runs(root, fetch, capacity_fetch):
    """``(cfg, lock, cases, runs, problems)`` of a package folder from its saved files: the lock, each case's
    geometry and base 44 (from CAPACITY, hashes checked), the saved noise draws (``load_noise``; never drawn again) and
    every committed run checked (file SHA-256, schema, noise hash against the combination of the saved draws, base,
    checkpoint, image rebuilt from residual + base within 1e-6, labels outside F the scaffold)."""
    snapshot = _json(fetch, "config.json")
    cfg = snapshot["config"]
    _check_package_config(_rev(cfg)._own(cfg))
    x = cfg["crosscheck"]
    index = K21.read_index(fetch(INDEX), units=UNITS)
    problems = []
    entry = index.get(("lock", "capacity"))
    if entry is None or entry.get("status") != "LOCKED":
        return cfg, None, {}, {}, ["the package has no CAPACITY lock"]
    lock = _json(fetch, entry["path"])
    cases, runs = {}, {}
    for alias in x["aliases"]:
        try:
            cases[alias] = case_inputs(capacity_fetch, cfg, lock, alias)
        except (OSError, ValueError, KeyError) as error:
            problems.append(f"{alias}: CAPACITY's inputs ({type(error).__name__}: {error})")
    draws, found = load_noise(fetch, index, cfg, {alias: case["shape"] for alias, case in cases.items()})
    problems += found
    for kind, key in planned_keys(cfg):
        if kind != "crosscheck":
            continue
        arm, alias, _, noise_r, noise_m, _ = parse_run_key(key)
        unit, arrays, problem = _run_arrays(fetch, index, key)
        if problem is not None:
            problems.append(problem)
            continue
        if unit is None:
            continue
        case = cases.get(alias)
        if case is None:
            continue
        try:
            K21.validate_output_arrays(arrays, case["shape"], traced=False, trace_steps=[])
        except ValueError as error:
            problems.append(f"{key}: the saved arrays fail the output checks ({error})")
            continue
        own = draws.get(alias) or {}
        if (int(noise_r) in own and int(noise_m) in own  # a missing saved draw is already a problem
                and unit["noise_sha256"] != R._tensor_sha(combine(own, noise_r, noise_m))):
            problems.append(f"{key}: the noise is not the combination (r {noise_r}, m {noise_m}) of the saved draws")
        if unit["base_patch_sha256"] != KG.array_sha256(case["base"]):
            problems.append(f"{key}: sampled on another base")
        if unit["checkpoint_sha256"] != (lock["arms"].get(arm) or {}).get("checkpoint_sha256"):
            problems.append(f"{key}: sampled from another checkpoint than CAPACITY's {arm}")
        base, g = case["base"], case["g"]
        expected = np.where(arrays["edit"], base + arrays["alpha"] * arrays["residual"], base).astype(np.float32)
        if (float(np.abs(_f64(expected) - arrays["image"]).max()) > 1e-6
                or not np.array_equal(arrays["labels"][~arrays["edit"]], g["scaffold"][~arrays["edit"]])
                or not np.array_equal(arrays["edit"], g["edit"])):
            problems.append(f"{key}: the image or labels do not rebuild from residual + base and the scaffold")
        runs[key] = arrays
    return cfg, lock, cases, runs, problems


def anchor_check(root, *, fetch=None, capacity_fetch):
    """The anchors against CAPACITY's outputs and the repeat against its anchor (from the saved files only).
    REPRODUCED needs every anchor present with the same noise hash, base and checkpoint as the CAPACITY output, the
    labels identical (when the tolerance asks it) and the largest differences of image, residual and class
    probabilities within the tolerance; otherwise NOT_REPRODUCED with every reason (a missing anchor is a reason)."""
    root = Path(root)
    fetch = fetch or (lambda relative: root / relative)
    cfg, lock, _, runs, problems = load_runs(root, fetch, capacity_fetch)
    x = cfg["crosscheck"]
    tol = x["anchor_tolerance"]
    rows, reasons, repeat = [], list(problems), {}
    index = K21.read_index(fetch(INDEX), units=UNITS)
    largest = {name: None for name in ARRAYS}  # None until an anchor is compared (a missing anchor is never a 0)
    for arm in x["arms"]:
        for alias in x["aliases"]:
            for anchor in x["anchors"]:
                key = run_key(arm, alias, anchor["noise_r"], anchor["noise_m"], 0, x["base_seed"])
                out_key = K21.output_key(arm, alias, anchor["capacity_noise"], anchor["capacity_base"])
                ref = (lock or {}).get("anchors", {}).get(out_key)
                if key not in runs or ref is None:
                    reasons.append(f"{key}: the run or CAPACITY's {out_key} is missing")
                    rows.append({"key": key, "capacity": out_key, "status": "MISSING"})
                    continue
                unit = _json(fetch, index[("crosscheck", key)]["path"])
                try:
                    theirs = _npz(capacity_fetch, ref["file"])
                    if file_sha256(capacity_fetch(ref["file"])) != ref["file_sha256"]:
                        reasons.append(f"{out_key}: CAPACITY's file differs from its SHA-256")
                except (OSError, ValueError) as error:
                    reasons.append(f"{out_key}: CAPACITY's output is missing or unreadable ({type(error).__name__})")
                    rows.append({"key": key, "capacity": out_key, "status": "MISSING"})
                    continue
                same = {"noise": unit["noise_sha256"] == ref["noise_sha256"],
                        "base": unit["base_patch_sha256"] == ref["base_patch_sha256"],
                        "checkpoint": unit["checkpoint_sha256"] == ref["checkpoint_sha256"]}
                ours = runs[key]
                differences = {name: _max_abs(ours[name], theirs[name]) for name in ARRAYS}
                labels = {name: int((ours[name] != theirs[name]).sum()) for name in ("labels", "refiner_labels")}
                for name in ARRAYS:
                    largest[name] = differences[name] if largest[name] is None else max(largest[name],
                                                                                        differences[name])
                ok = (all(same.values()) and all(v <= float(tol["max_abs_difference"]) for v in differences.values())
                      and (not tol["labels_identical"] or not any(labels.values())))
                if not ok:
                    reasons.append(f"{key}: not reproduced (hashes {same}, largest {differences}, labels {labels})")
                rows.append({"key": key, "capacity": out_key, "status": "REPRODUCED" if ok else "NOT_REPRODUCED",
                             "same": same, "max_abs_difference": differences, "labels_differing": labels})
            i, j = x["repeat"]
            first, again = run_key(arm, alias, i, j, 0, x["base_seed"]), run_key(arm, alias, i, j, 1, x["base_seed"])
            if first in runs and again in runs:
                repeat[f"{arm}|{alias}"] = {
                    "max_abs_difference": {name: _max_abs(runs[again][name], runs[first][name]) for name in ARRAYS},
                    "labels_differing": int((runs[again]["labels"] != runs[first]["labels"]).sum())}
            else:
                reasons.append(f"{again}: the repeat or its anchor is missing")
                repeat[f"{arm}|{alias}"] = None
    return {"status": "NOT_REPRODUCED" if reasons else "REPRODUCED", "reasons": reasons, "rows": rows,
            "repeat": repeat, "largest": largest, "tolerance": tol,
            "rule": ("every anchor: the same noise hash, base and checkpoint as CAPACITY's output, labels identical "
                     "and the largest differences of image, residual and class probabilities each within the "
                     "tolerance (locked by the researcher on 14/12/2026: <= 1e-4); the repeat is recorded as the "
                     "backend's error, not judged; the tolerance is never S2's threshold")}


def _cavity_kappa(image, case):
    reading = KM.cavity_reading(image, case["g"]["cavity"], case["g"]["rim"], case["record"]["level"])
    return reading["kappa"]


def _pieces(image, case):
    """Per eligible reference piece: the piece level, the shell level and D = piece - shell (fixed reference voxels)."""
    out = {}
    g, record = case["g"], case["record"]
    for meta, mask, shell in zip(record["components"], list(g["components"]), list(g["shells"])):
        mask, shell = np.asarray(mask, bool), np.asarray(shell, bool)
        if not meta["eligible"] or not mask.any() or not shell.any():
            continue
        piece, rim = float(_f64(image)[mask].mean()), float(_f64(image)[shell].mean())
        out[str(meta["component"])] = {"piece": piece, "shell": rim, "D": piece - rim}
    return out


def _border(case, spacing_mm):
    """The voxels of valid at 0 < d <= ``spacing_mm`` mm from the reference ID 3 (real ZYX spacing); None when the
    case has no reference ID 3. The bound carries ``KG.EPS`` as A6.5's ``k1_021_a65.band_masks`` does, so at 1 mm it
    is that helper's first band exactly (a face neighbour at 1 mm spacing is in it)."""
    from scipy import ndimage

    g, record = case["g"], case["record"]
    valid = np.asarray(g["valid"], bool)
    truth = (np.asarray(g["label"]) == RET) & valid
    if not truth.any():
        return None
    distance = ndimage.distance_transform_edt(~truth, sampling=record["spacing_zyx_mm"])
    return (distance > 0) & (distance <= float(spacing_mm) + KG.EPS) & valid


def uv_reading(a, b, region):
    """U = ID 3 only in a, V = ID 3 only in b (on ``region``), delta = X_a - X_b: |U|, |V|, the means (None for an
    empty set) and U minus V; the expected direction is U > 0 and V < 0 together."""
    m_a, m_b = (a["labels"] == RET) & region, (b["labels"] == RET) & region
    u, v = m_a & ~m_b, m_b & ~m_a
    delta = _f64(a["image"]) - _f64(b["image"])
    mean_u = float(delta[u].mean()) if u.any() else None
    mean_v = float(delta[v].mean()) if v.any() else None
    expected = None if mean_u is None or mean_v is None else bool(mean_u > 0 and mean_v < 0)
    return {"U_voxels": int(u.sum()), "V_voxels": int(v.sum()), "mean_U_delta": mean_u, "mean_V_delta": mean_v,
            "difference_U_minus_V": _diff(mean_u, mean_v), "expected_direction": expected,
            "na_reason": None if expected is not None else "an empty U or V (NA, never 0)"}


def pair_reading(a, b, case, *, border_mm):
    """Every measure of one pair a (the 44 level of the changed variable) and b (its 11 level); signed values are a
    minus b. Both directions' measures are computed; the caller names which stream changed."""
    g = case["g"]
    valid, edit = np.asarray(g["valid"], bool), np.asarray(g["edit"], bool)
    region = edit & valid
    p_a, p_b = _f64(a["mask_probs"][RET]), _f64(b["mask_probs"][RET])
    id3_a, id3_b = (a["labels"] == RET) & valid, (b["labels"] == RET) & valid
    flips = id3_a ^ id3_b
    k_a, k_b = _cavity_kappa(a["image"], case), _cavity_kappa(b["image"], case)
    out = {"image_mae_in_F": _mean_abs(a["image"], b["image"], region),
           "image_max_abs_in_F": _max_abs(a["image"], b["image"], region),
           "residual_max_abs": _max_abs(a["residual"], b["residual"]),
           "image_max_abs_outside_F": _max_abs(a["image"], b["image"], ~edit),
           "labels_equal_outside_F": bool(np.array_equal(a["labels"][~edit], b["labels"][~edit])),
           "kappa": {"a": k_a, "b": k_b, "change": _diff(k_a, k_b)},
           "mean_abs_delta_p_id3_in_F": float(np.abs(p_a - p_b)[region].mean()) if region.any() else None,
           "probs_max_abs": _max_abs(a["mask_probs"], b["mask_probs"]),
           "labels_changed_in_F": int(((a["labels"] != b["labels"]) & region).sum()),
           "id3_state_changes": int(flips.sum()),
           "id3_voxels": {"a": int(id3_a.sum()), "b": int(id3_b.sum()), "change": int(id3_a.sum()) - int(id3_b.sum())}}
    if np.asarray(g["components"]).shape[0]:
        pieces_a, pieces_b = _pieces(a["image"], case), _pieces(b["image"], case)
        out["pieces_image"] = {c: {"D": {"a": pieces_a[c]["D"], "b": pieces_b[c]["D"],
                                         "change": pieces_a[c]["D"] - pieces_b[c]["D"]},
                                   "piece_level_change": pieces_a[c]["piece"] - pieces_b[c]["piece"],
                                   "shell_level_change": pieces_a[c]["shell"] - pieces_b[c]["shell"]}
                               for c in sorted(pieces_a) if c in pieces_b}
        labels = {}
        for meta, mask in zip(case["record"]["components"], list(g["components"])):
            mask = np.asarray(mask, bool) & valid
            labels[str(meta["component"])] = {
                "eligible": bool(meta["eligible"]), "voxels": int(mask.sum()),
                "id3_state_changes": int((flips & mask).sum()),
                "mean_abs_delta_p_id3": float(np.abs(p_a - p_b)[mask].mean()) if mask.any() else None,
                "id3_voxels": {"a": int((id3_a & mask).sum()), "b": int((id3_b & mask).sum())}}
        out["pieces_labels"] = labels
        truth = (np.asarray(g["label"]) == RET) & valid
        out["reference_id3"] = {"id3_state_changes": int((flips & truth).sum()),
                                "mean_abs_delta_p_id3": float(np.abs(p_a - p_b)[truth].mean()) if truth.any() else None}
        out["uv"] = uv_reading(a, b, region)
    border = _border(case, border_mm)
    out["border_1mm"] = None if border is None else {
        "voxels": int(border.sum()), "id3_state_changes": int((flips & border).sum()),
        "mean_abs_delta_p_id3": float(np.abs(p_a - p_b)[border].mean()) if border.any() else None}
    return out


REPEAT_MEASURES = ("image_mae_in_F", "image_max_abs_in_F", "residual_max_abs", "mean_abs_delta_p_id3_in_F",
                   "probs_max_abs", "labels_changed_in_F", "id3_state_changes")


def _exceeds(reading, repeat):
    """Per repeat measure: is the pair's value above the same measure between the repeat and its anchor? None when
    either is missing."""
    if repeat is None:
        return {name: None for name in REPEAT_MEASURES}
    return {name: None if reading.get(name) is None or repeat.get(name) is None else bool(
        reading[name] > repeat[name]) for name in REPEAT_MEASURES}


def readings(cfg, cases, runs):
    """§5.3 per arm and case: labels -> image (keep i, change j) and image -> labels (keep j, change i), each at both
    levels of the kept variable, with the repeat's error next to every measure."""
    x = cfg["crosscheck"]
    lo, hi = x["noise_seeds"]
    base, border_mm = x["base_seed"], x["border_mm"]
    out = {}
    for arm in x["arms"]:
        for alias in x["aliases"]:
            case = cases.get(alias)
            keys = {(i, j, k): run_key(arm, alias, i, j, k, base) for i in (lo, hi) for j in (lo, hi) for k in (0, 1)}
            first, again = runs.get(keys[(*x["repeat"], 0)]), runs.get(keys[(*x["repeat"], 1)])
            repeat = None
            if case is not None and first is not None and again is not None:
                repeat = pair_reading(again, first, case, border_mm=border_mm)

            def entry(high, low, repeat=repeat, case=case, keys=keys):
                """The pair (the 44 level, the 11 level of the changed noise), or MISSING_RUN (never zeros)."""
                a, b = runs.get(keys[high]), runs.get(keys[low])
                if case is None or a is None or b is None:
                    return {"status": "MISSING_RUN", "pair": [keys[high], keys[low]]}
                reading = pair_reading(a, b, case, border_mm=border_mm)
                return {"status": "OK", "pair": [keys[high], keys[low]], **reading,
                        "exceeds_repeat": _exceeds(reading, repeat)}

            out[f"{arm}|{alias}"] = {
                "labels_to_image": {f"i{kept}": entry((kept, hi, 0), (kept, lo, 0)) for kept in (lo, hi)},
                "image_to_labels": {f"j{kept}": entry((hi, kept, 0), (lo, kept, 0)) for kept in (lo, hi)},
                "repeat": repeat}
    return out


# ----------------------------------------------------------------------- card §9.4: localisation (r2) ----

def localisation_regions(case, cfg):
    """``(masks, info)``: card §9.4's regions of one case (``crosscheck.localisation.regions``), each a voxel mask of
    the case grid or None with the reason in ``info``. F: edit ∩ valid (r1's F). ``piece_<n>`` for n in
    ``pieces_voxels`` (41, 3): the one reference component complete in the patch with n voxels (else NA). ``cut_id3``:
    the expert ID 3 voxels of the components not complete in the patch (∩ valid). ``border_1mm``: r1's ``_border``
    (valid voxels at 0 < d <= 1 mm from the reference ID 3, the real spacing, A6.5's first band). A case with no
    reference ID 3 (N1) has only F; its other regions are NA."""
    x = cfg["crosscheck"]
    loc = x["localisation"]
    pieces = [f"piece_{int(n)}" for n in loc["pieces_voxels"]]
    names = ["F", *pieces, "cut_id3", "border_1mm"]
    if list(loc["regions"]) != names:
        raise ValueError(f"the localisation regions {loc['regions']} are not {names}")
    g, record = case["g"], case["record"]
    valid, edit = np.asarray(g["valid"], bool), np.asarray(g["edit"], bool)
    truth = (np.asarray(g["label"]) == RET) & valid
    masks = {"F": edit & valid}
    info = {"F": {"status": "OK", "voxels": int(masks["F"].sum())}}

    def na(name, reason):
        masks[name] = None
        info[name] = {"status": "NA", "reason": reason}

    if not truth.any():
        for name in names[1:]:
            na(name, "no reference ID 3 in this case (a negative case): only F is read")
        return masks, info
    metas = list(record["components"])
    components = [np.asarray(mask, bool) for mask in list(g["components"])]
    if len(metas) != len(components) or any("complete" not in m or "voxels" not in m for m in metas):
        for name in (*pieces, "cut_id3"):
            na(name, "the case record does not say which reference components are complete")
    else:
        complete = [(meta, mask) for meta, mask in zip(metas, components) if meta["complete"]]
        for n, name in zip(loc["pieces_voxels"], pieces):
            found = [(meta, mask) for meta, mask in complete if int(meta["voxels"]) == int(n)]
            if len(found) != 1:
                na(name, f"{len(found)} complete reference components of {int(n)} voxels (exactly one is needed)")
                continue
            meta, mask = found[0]
            masks[name] = mask & valid
            info[name] = {"status": "OK", "component": str(meta["component"]), "voxels": int(masks[name].sum()),
                          "eligible": bool(meta.get("eligible"))}
        cut = [(meta, mask) for meta, mask in zip(metas, components) if not meta["complete"]]
        if cut:
            masks["cut_id3"] = np.logical_or.reduce([mask for _, mask in cut]) & valid
            info["cut_id3"] = {"status": "OK", "components": [str(meta["component"]) for meta, _ in cut],
                               "voxels": int(masks["cut_id3"].sum())}
        else:
            na("cut_id3", "no reference component is cut by the patch edge")
    border = _border(case, x["border_mm"])
    if border is None or not border.any():
        na("border_1mm", "an empty 1 mm border")
    else:
        masks["border_1mm"] = border
        info["border_1mm"] = {"status": "OK", "voxels": int(border.sum()), "mm": float(x["border_mm"])}
    return masks, info


def region_reading(a, b, region, truth, *, changed, piece=False, d=None):
    """One region of one pair, a the 44 level and b the 11 level of the changed noise (signed a minus b): the voxels
    that change ID 3 state, the ID 3 counts (and those outside the reference: swelling shows there), the mean |Δp(ID3)|,
    the mean |Δimage| and the signed mean Δimage (both streams' changes), U (ID 3 only in a) and V (only in b) with
    their mean Δimage, and the correct direction: U brighter (> 0) and V darker (< 0) at once, read only when the mask
    noise alone changed (``changed == "mask"``); an empty U or V is NA (a piece fully covered in both outputs is not
    required to flip: NA, never a failure). For a piece: its covered reference voxels and its D change (``d``)."""
    region = np.asarray(region, bool)
    if not region.any():
        return {"status": "NA", "reason": "an empty region"}
    id3_a, id3_b = (a["labels"] == RET) & region, (b["labels"] == RET) & region
    reference = truth & region
    p = np.abs(_f64(a["mask_probs"][RET]) - _f64(b["mask_probs"][RET]))[region]
    delta = (_f64(a["image"]) - _f64(b["image"]))[region]
    uv = uv_reading(a, b, region)
    out = {"status": "OK", "voxels": int(region.sum()), "reference_id3_voxels": int(reference.sum()),
           "id3_voxels": {"a": int(id3_a.sum()), "b": int(id3_b.sum()), "change": int(id3_a.sum()) - int(id3_b.sum())},
           "id3_outside_reference": {"a": int((id3_a & ~truth).sum()), "b": int((id3_b & ~truth).sum())},
           "id3_state_changes": int((id3_a ^ id3_b).sum()), "mean_abs_delta_p_id3": float(p.mean()),
           "image_mean_abs_change": float(np.abs(delta).mean()), "image_mean_signed_change": float(delta.mean()),
           "D": d, "covered": None, "fully_covered_both": None,
           "U_voxels": uv["U_voxels"], "V_voxels": uv["V_voxels"], "mean_U_delta": uv["mean_U_delta"],
           "mean_V_delta": uv["mean_V_delta"], "difference_U_minus_V": uv["difference_U_minus_V"]}
    if piece:
        out["covered"] = {"a": int((id3_a & reference).sum()), "b": int((id3_b & reference).sum())}
        out["fully_covered_both"] = bool(reference.any()) and out["covered"]["a"] == out["covered"]["b"] == int(
            reference.sum())
    if changed != "mask":
        out["correct_direction"] = None
        out["direction_note"] = ("not read: the image noise changed (the direction is read when only the mask noise "
                                 "changes)" if changed == "image" else "not read: the repeat (no noise changed)")
    elif uv["expected_direction"] is None:
        out["correct_direction"] = None
        out["direction_note"] = ("NA: the piece is fully covered in both outputs; no flip is required (not a failure)"
                                 if out["fully_covered_both"] else "NA: an empty U or V (never 0)")
    else:
        out["correct_direction"] = uv["expected_direction"]
        out["direction_note"] = None
    return out


def localisation_pair(a, b, case, masks, info, *, changed, held):
    """Every region of one pair (``localisation_regions``) with the case's cavity kappa change, both streams' change
    in F (``streams``; ``own_change`` is the changed stream's, ``cross_change`` the other's), the case's ID 3 counts
    and, for a case with no reference ID 3 (N1), the note that every ID 3 voxel there is reported."""
    g = case["g"]
    valid = np.asarray(g["valid"], bool)
    truth = (np.asarray(g["label"]) == RET) & valid
    f = masks["F"]
    k_a, k_b = _cavity_kappa(a["image"], case), _cavity_kappa(b["image"], case)
    flips = ((a["labels"] == RET) ^ (b["labels"] == RET)) & f
    streams = {"image": {"image_mae_in_F": _mean_abs(a["image"], b["image"], f),
                         "residual_max_abs": _max_abs(a["residual"], b["residual"])},
               "mask": {"mean_abs_delta_p_id3_in_F": _mean_abs(a["mask_probs"][RET], b["mask_probs"][RET], f),
                        "probs_max_abs": _max_abs(a["mask_probs"], b["mask_probs"]),
                        "id3_state_changes_in_F": int(flips.sum())}}
    pieces_a, pieces_b = _pieces(a["image"], case), _pieces(b["image"], case)
    regions = {}
    for name, mask in masks.items():
        if mask is None:
            regions[name] = dict(info[name])
            continue
        piece, d = name.startswith("piece_"), None
        if piece:
            c = info[name]["component"]
            if c in pieces_a and c in pieces_b:
                d = {"a": pieces_a[c]["D"], "b": pieces_b[c]["D"], "change": pieces_a[c]["D"] - pieces_b[c]["D"]}
        regions[name] = region_reading(a, b, mask, truth, changed=changed, piece=piece, d=d)
    id3_a, id3_b = int(((a["labels"] == RET) & valid).sum()), int(((b["labels"] == RET) & valid).sum())
    negative = not truth.any()
    other = {"mask": "image", "image": "mask"}.get(changed)
    return {"status": "OK", "changed": changed, "held": held, "streams": streams,
            "own_change": streams[changed] if changed else None, "cross_change": streams[other] if other else None,
            "kappa": {"a": k_a, "b": k_b, "change": _diff(k_a, k_b)},
            "case_id3_voxels": {"a": id3_a, "b": id3_b, "change": id3_a - id3_b},
            "reference_id3_voxels": int(truth.sum()), "negative_case": negative,
            "negative_case_note": (f"no reference ID 3: every ID 3 voxel is reported (a: {id3_a}, b: {id3_b})"
                                   if negative else None),
            "regions": regions}


def localisation(cfg, cases, runs):
    """Card §9.4 "Định vị đáp ứng" for an r2 package (descriptive, never a gate): per arm and case, for the mask noise
    changed with the image noise held (``labels_to_image``, i = 11 and 44), the image noise changed with the mask noise
    held (``image_to_labels``, j = 11 and 44) and the repeat against its anchor, every region of
    ``localisation_regions`` (``localisation_pair``), signed 44 minus 11. A missing run is MISSING_RUN, never zeros."""
    x = cfg["crosscheck"]
    lo, hi = x["noise_seeds"]
    base = x["base_seed"]
    regions = {alias: localisation_regions(case, cfg) for alias, case in cases.items()}
    out = {}
    for arm in x["arms"]:
        for alias in x["aliases"]:
            case = cases.get(alias)
            keys = {(i, j, k): run_key(arm, alias, i, j, k, base) for i in (lo, hi) for j in (lo, hi) for k in (0, 1)}

            def entry(high, low, changed, held, case=case, keys=keys, alias=alias):
                a, b = runs.get(keys[high]), runs.get(keys[low])
                if case is None or a is None or b is None:
                    return {"status": "MISSING_RUN", "pair": [keys[high], keys[low]]}
                masks, info = regions[alias]
                return {**localisation_pair(a, b, case, masks, info, changed=changed, held=held),
                        "pair": [keys[high], keys[low]]}

            out[f"{arm}|{alias}"] = {
                "regions": None if case is None else regions[alias][1],
                "labels_to_image": {f"i{kept}": entry((kept, hi, 0), (kept, lo, 0), "mask", f"i={kept}")
                                    for kept in (lo, hi)},
                "image_to_labels": {f"j{kept}": entry((hi, kept, 0), (lo, kept, 0), "image", f"j={kept}")
                                    for kept in (lo, hi)},
                "repeat": entry((*x["repeat"], 1), (*x["repeat"], 0), None, "repeat")}
    loc = x["localisation"]
    return {"rule": loc["rule"], "regions": list(loc["regions"]), "pieces_voxels": list(loc["pieces_voxels"]),
            "direction": x["direction"], "border_mm": float(x["border_mm"]), "readings": out,
            "note": ("descriptive, never a gate: one training run per arm, two TRAIN patches; voxels are not "
                     "independent samples; correct_direction only when the mask noise alone changes; the border is "
                     "r1's (valid voxels at 0 < d <= 1 mm from the reference ID 3)")}


S2_STREAMS = (("labels", ("image", "residual")), ("image", ("mask_probs",)))  # changed noise -> arrays that must stay


def _finite(value):
    return value is not None and bool(np.isfinite(value))


STRICT_CONTROL_RULE = (
    "card §9.3 item 4 (Codex note of 14/12/2026): R1 returns B (image and residual) on every one of its 10 runs; SSS "
    "keeps the image and the residual when only the mask noise changes and the class probabilities when only the image "
    "noise changes, on all 12 rows (2 cases x 2 held levels x 3 arrays) within the repeat error of the same inputs "
    "(never the anchor tolerance); a missing arm or row, NA, NOT_EVALUATED or a failure blocks the interpretation; r2 "
    "has no NOT_APPLICABLE; SSJ and JJJ exchange at dec1, so neither is a negative control")


def stream_control_status(rows, expected_rows=None):
    """``(status, reason)`` of a stream control from its rows. r1 (``expected_rows`` None): FAIL when a row fails,
    NOT_EVALUATED when a row is, else PASS. Strict (r2, ``expected_rows`` 12): FAIL when a row fails; PASS only with
    exactly ``expected_rows`` rows, every one PASS; anything else (a missing, NA or not evaluated row, another count)
    is NOT_EVALUATED with the counts in the reason."""
    statuses = [row.get("status") for row in rows]
    if "FAIL" in statuses:
        return "FAIL", None
    if expected_rows is None:
        return ("NOT_EVALUATED" if "NOT_EVALUATED" in statuses else "PASS"), None
    passed = statuses.count("PASS")
    if len(rows) != int(expected_rows) or passed != len(rows):
        others = sorted({str(s) for s in statuses if s != "PASS"})
        return "NOT_EVALUATED", (f"{passed} of {int(expected_rows)} rows PASS ({len(rows)} rows"
                                 + (f"; {', '.join(others)}" if others else "") + ")")
    return "PASS", None


def _strict_identity(r1, x, expected):
    """r2's R1 control: PASS only with R1 among the arms and exactly ``negative_control.identity_runs`` runs."""
    need = int(x["negative_control"]["identity_runs"])
    out = {**r1, "expected_runs": need}
    if "R1" not in x["arms"]:
        out.update(status="MISSING", reason="R1, the identity control, is not among the arms")
    elif out["status"] == "PASS" and (out["runs"] != need or expected != need):
        out.update(status="NOT_EVALUATED", reason=f"{out['runs']} of {need} R1 runs")
    return out


def controls(cfg, cases, runs):
    """The mandatory negative controls. R1: every run's image equals base 44 and its residual is 0, exactly. S2: with
    one noise kept, the image and the residual do not move with the mask noise and the class probabilities do not move
    with the image noise, within the S2 repeat error of the same inputs and arrays (0 on a deterministic path: exact
    equality). A missing run is NOT_EVALUATED, never a pass.

    r2 (card §9.3 item 4, Codex note): the same two checks on SSS (``profile(cfg)["control_arm"]``), strict: R1 PASS
    needs R1 among the arms and exactly ``negative_control.identity_runs`` (10) runs; SSS PASS needs exactly
    ``negative_control.rows`` (12) rows, every one PASS (``stream_control_status``); a row whose change or repeat error
    is missing or not finite is NA; SSS absent from the arms is MISSING. r2 never returns NOT_APPLICABLE."""
    prof = profile(cfg)
    strict = prof["strict"]
    x = cfg["crosscheck"]
    lo, hi = x["noise_seeds"]
    base = x["base_seed"]
    r1 = {"status": "PASS", "failures": [], "runs": 0}
    for key, arrays in sorted(runs.items()):
        arm, alias = parse_run_key(key)[:2]
        if arm != "R1" or alias not in cases:
            continue
        r1["runs"] += 1
        if not np.array_equal(arrays["image"], cases[alias]["base"]) or np.any(arrays["residual"] != 0):
            r1["failures"].append(key)
    expected_r1 = len(x["aliases"]) * (len(x["noise_seeds"]) ** 2 + 1) if "R1" in x["arms"] else 0
    if r1["failures"]:
        r1["status"] = "FAIL"
    elif r1["runs"] != expected_r1:
        r1.update(status="NOT_EVALUATED", reason=f"{r1['runs']} of {expected_r1} R1 runs")
    if strict:
        r1 = _strict_identity(r1, x, expected_r1)
    control = prof["control_arm"]
    if control not in x["arms"]:
        if not strict:
            return {"R1": r1, "S2": {"status": "NOT_APPLICABLE"}}
        return {"R1": r1, control: {"status": "MISSING", "rows": [], "failures": [],
                                    "expected_rows": int(x["negative_control"]["rows"]),
                                    "reason": f"{control}, the negative control, is not among the arms {x['arms']}",
                                    "rule": STRICT_CONTROL_RULE}}
    rows = []
    for alias in x["aliases"]:
        def get(i, j, k=0, alias=alias):
            return runs.get(run_key(control, alias, i, j, k, base))

        first, again = get(*x["repeat"]), get(*x["repeat"], 1)
        for changed, names in S2_STREAMS:
            for kept in (lo, hi):
                pair = (get(kept, hi), get(kept, lo)) if changed == "labels" else (get(hi, kept), get(lo, kept))
                for name in names:
                    row = {"alias": alias, "changed_noise": "mask (j)" if changed == "labels" else "image (i)",
                           "kept": f"{'i' if changed == 'labels' else 'j'}={kept}", "array": name}
                    if None in pair or first is None or again is None:
                        rows.append({**row, "status": "NOT_EVALUATED", "reason": "a run or the repeat is missing"})
                        continue
                    change, error = _max_abs(pair[0][name], pair[1][name]), _max_abs(again[name], first[name])
                    if strict and not (_finite(change) and _finite(error)):
                        rows.append({**row, "max_abs_change": change if _finite(change) else None,
                                     "repeat_error": error if _finite(error) else None, "exact": None, "status": "NA",
                                     "reason": "the change or the repeat error is missing or not finite"})
                        continue
                    rows.append({**row, "max_abs_change": change, "repeat_error": error, "exact": change == 0.0,
                                 "status": "PASS" if change <= error else "FAIL"})
    status, reason = stream_control_status(rows, x["negative_control"]["rows"] if strict else None)
    check = {"status": status, "rows": rows,
             "failures": [f"{r['alias']}: {r['array']} moved by {r['max_abs_change']:.3g} with the "
                          f"{r['changed_noise']} noise changed ({r['kept']}) > repeat error {r['repeat_error']:.3g}"
                          for r in rows if r["status"] == "FAIL"],
             "rule": STRICT_CONTROL_RULE if strict else (
                 "card §5.3: S2 keeps the image (and residual) when only the mask noise changes and the class "
                 "probabilities when only the image noise changes; within the repeat error of the same inputs on "
                 "the run's backend (exact on a deterministic CPU fixture); a failure blocks the interpretation "
                 "until its cause is found (re-check on the deterministic path)")}
    if strict:
        check.update(expected_rows=int(x["negative_control"]["rows"]), reason=reason,
                     counts={s: sum(r["status"] == s for r in rows) for s in ("PASS", "FAIL", "NA", "NOT_EVALUATED")})
    return {"R1": r1, control: check}


def control_block(cfg, checks):
    """``(status, reason)`` when a negative control blocks the interpretation, else None. r1: R1 not PASS
    (``BLOCKED_R1_CONTROL``), or S2 neither PASS nor NOT_APPLICABLE (``BLOCKED_S2_CONTROL``). r2 (strict): R1 PASS on
    exactly ``identity_runs`` (10) runs with no failure, and the control arm PASS with exactly ``rows`` (12) rows, every
    one PASS; anything else - a missing arm or row, NA, NOT_EVALUATED, NOT_APPLICABLE, an error - blocks
    (``BLOCKED_R1_CONTROL``, ``BLOCKED_SSS_CONTROL``)."""
    prof = profile(cfg)
    r1 = checks.get("R1") or {}
    control = prof["control_arm"]
    check = checks.get(control) or {}
    if not prof["strict"]:
        if r1.get("status") != "PASS":
            return "BLOCKED_R1_CONTROL", f"R1 control {r1.get('status')}: {r1.get('failures')}"
        if check.get("status") not in ("PASS", "NOT_APPLICABLE"):
            return "BLOCKED_S2_CONTROL", (
                f"S2 control {check.get('status')}: the comparison is not interpreted until the cause is found "
                f"({(check.get('failures') or [])[:3]})")
        return None
    need_runs, need_rows = int(prof["negative_control"]["identity_runs"]), int(prof["negative_control"]["rows"])
    if r1.get("status") != "PASS" or r1.get("runs") != need_runs or r1.get("failures"):
        return "BLOCKED_R1_CONTROL", (f"R1 control {r1.get('status')}: {r1.get('runs')} of {need_runs} runs checked, "
                                      f"failures {r1.get('failures')}" + (f"; {r1['reason']}" if r1.get("reason")
                                                                          else ""))
    rows = check.get("rows") or []
    passed = sum(1 for row in rows if row.get("status") == "PASS")
    if check.get("status") != "PASS" or len(rows) != need_rows or passed != need_rows:
        return f"BLOCKED_{control}_CONTROL", (
            f"{control} control {check.get('status')}: {passed} of {need_rows} rows PASS ({len(rows)} rows); the "
            f"comparison is not interpreted until the cause is found ({(check.get('failures') or [])[:3]})"
            + (f"; {check['reason']}" if check.get("reason") else ""))
    return None


def capacity_reading(lock, capacity_fetch, *, cfg=None):
    """CAPACITY's own conclusions as stored: the decision, the §5.4 row and Q14 of J2, S2 and X2 (the pairing
    evidence counts only where Q14 passes its own rule: status OK and the ID 3 check discriminates). ``cfg`` names
    the revision (None: r1); r2 reads J2, SSS, SSJ, JJJ, its §9.4 A2 row, and records the §9.4 pairing part
    (``jca_pairing``) and the Q14 of each arm (``jca_q14``) as CAPACITY stored them."""
    decision_ref = (lock or {}).get("decision") or {}
    if not decision_ref.get("path"):
        return {"status": "MISSING", "reason": "no CAPACITY decision in the lock"}
    try:
        if file_sha256(capacity_fetch(decision_ref["path"])) != decision_ref["sha256"]:
            return {"status": "HASH_DIFFERS", "reason": "CAPACITY's decision differs from the locked SHA-256"}
        decision = _json(capacity_fetch, decision_ref["path"])
        swapped = None
        if decision_ref.get("descriptive"):
            if file_sha256(capacity_fetch(decision_ref["descriptive"])) != decision_ref["descriptive_sha256"]:
                return {"status": "HASH_DIFFERS",
                        "reason": "CAPACITY's descriptive file differs from the locked SHA-256"}
            swapped = _json(capacity_fetch, decision_ref["descriptive"]).get("swapped") or {}
    except (OSError, ValueError) as error:
        return {"status": "MISSING", "reason": f"CAPACITY's decision files cannot be read ({type(error).__name__})"}
    pairing = {}
    if swapped is not None:
        for arm in (K25.JCA_ARMS if cfg is None else _rev(cfg).JCA_ARMS):
            q14 = swapped.get(f"{arm}|P1") or {}
            check = (q14.get("check") or {}).get("id3_shell_contrast") or {}
            passes = q14.get("status") == "OK" and check.get("status") == "OK" and check.get("discriminates") is True
            pairing[arm] = {"q14_status": q14.get("status"), "q14_reason": q14.get("reason"),
                            "id3_check_status": check.get("status"), "id3_discriminates": check.get("discriminates"),
                            "pairing_evidence": "Q14_ID3_PASSES" if passes else "NOT_SHOWN"}
    reading = decision.get("jca_reading") or {}
    out = {"status": "OK", "decision": decision.get("decision"), "selection": decision.get("selection"),
           "jca_row": reading.get("row"), "jca_status": reading.get("status"), "pairing_q14": pairing}
    if cfg is not None and profile(cfg)["strict"]:
        out.update(jca_pairing=reading.get("pairing"), jca_q14=reading.get("q14"))
        early = decision.get("early_drift") or {}
        if (early.get("status") == "DIAGNOSTIC_ONLY" and early.get("agrees_with_final_drift") is True
                and decision.get("selection") is None and decision.get("decision") == "BLOCKED"
                and (decision.get("drift") or {}).get("status") == "BASELINE_DRIFT"
                and (cfg.get("early_drift") or {}).get("j0_only") == "DIAGNOSTIC_ONLY"):
            out["j0_diagnostic"] = True
    return out


def score(root, *, fetch=None, capacity_fetch):
    """The package's reading from its saved files only (the run and the CPU rescoring call this same function). An r2
    package (``profile``) is read with r2's gate rows, its strict controls and its identity's revision, and adds the
    §9.4 localisation (``localisation``); r1's result is unchanged."""
    root = Path(root)
    fetch = fetch or (lambda relative: root / relative)
    cfg, lock, cases, runs, problems = load_runs(root, fetch, capacity_fetch)
    prof = profile(cfg)
    x = cfg["crosscheck"]
    index = K21.read_index(fetch(INDEX), units=UNITS)
    identity = _json(fetch, "identity.json")
    diagnostic = bool(identity.get("diagnostic_mode"))
    if prof["strict"] and (identity.get("revision"), identity.get("version")) != (prof["revision"], prof["version"]):
        problems.append(f"the package's identity names revision {identity.get('revision')!r} and version "
                        f"{identity.get('version')!r}, not {prof['revision']} and {prof['version']}")
    fresh, fresh_problems = verify_capacity(capacity_fetch, None)  # CAPACITY again: files, hashes, publication
    problems += [f"CAPACITY: {p}" for p in fresh_problems]
    if lock is not None and fresh is not None and not fresh_problems and (
            {k: v for k, v in lock.items() if k not in LOCK_EXTRA} != K21._plain(fresh)):
        problems.append("CAPACITY's references differ from this package's lock")
    reading = capacity_reading(lock, capacity_fetch, cfg=cfg)
    gate = capacity_gate(reading, fresh_problems, cfg=cfg)
    if not allowed_by(gate, diagnostic):
        problems.append(f"CAPACITY {gate['status']}: the cross-check is not read ({'; '.join(gate['reasons'][:3])})")
    planned = [key for kind, key in planned_keys(cfg) if kind == "crosscheck"]
    done = [key for key in planned if key in runs]
    entry = index.get(("check", "anchors"))
    anchors = anchor_check(root, fetch=fetch, capacity_fetch=capacity_fetch) if entry else None
    stored_anchor = _json(fetch, entry["path"]) if entry else None
    if anchors is not None and stored_anchor is not None and anchors["status"] != stored_anchor["status"]:
        problems.append("the anchor check does not reproduce its stored outcome")
    head = {"runs_planned": len(planned), "runs_done": len(done),
            "runs_missing": [key for key in planned if key not in runs], "anchors": anchors,
            "tolerance": {**x["anchor_tolerance"], "decision": "locked by the researcher on 14/12/2026"},
            "direction": x["direction"], "capacity": reading,
            "capacity_gate": {**gate, "diagnostic_mode": diagnostic}}
    if prof["strict"]:
        head.update(revision=prof["revision"], localisation=None)
    refused = "not allowed: the cross-check is not read"
    if problems:
        return {**head, "status": "BLOCKED", "problems": problems, "controls": None, "readings": None,
                "interpretation": {"status": "BLOCKED", "reason": "; ".join(problems[:6]),
                                   "architecture_choice_allowed": False, "architecture_choice": refused}}
    if anchors is None or anchors["status"] != "REPRODUCED":
        return {**head, "status": "ANCHORS_NOT_REPRODUCED", "problems": [], "controls": None, "readings": None,
                "interpretation": {"status": "NOT_READABLE", "reason": (
                    "the anchors do not reproduce CAPACITY (or were not checked): the off-diagonal combinations were "
                    "not run and the cross-check cannot be interpreted"), "architecture_choice_allowed": False,
                    "architecture_choice": refused}}
    if head["runs_missing"]:
        return {**head, "status": "INCOMPLETE", "problems": [], "controls": None, "readings": None,
                "interpretation": {"status": "NOT_READABLE", "reason": f"{len(head['runs_missing'])} run(s) missing",
                                   "architecture_choice_allowed": False, "architecture_choice": refused}}
    checks = controls(cfg, cases, runs)
    values = readings(cfg, cases, runs)
    block = control_block(cfg, checks)
    if block is not None:
        status, reason = block
    elif gate["status"] != "READY":  # a diagnostic package on intact data (allowed_by): described, never chosen
        status, reason = "DIAGNOSTIC_ONLY", (f"diagnostic package: CAPACITY {gate['status']} "
                                             f"({'; '.join(gate['reasons'][:2])}); sensitivity is described, no "
                                             "architecture is chosen")
    else:
        status, reason = "READABLE", None
    choice = status == "READABLE" and gate["status"] == "READY"
    refusals = ([f"CAPACITY {gate['status']} (diagnostic package)"] if gate["status"] != "READY" else []) + (
        ["a control failed"] if status.startswith("BLOCKED_") else [])
    sensitivity = {}
    for key, entry in values.items():
        sensitivity[key] = {
            direction: {level: (None if reading.get("status") != "OK" else {
                "changed_stream": ("mean_abs_delta_p_id3_in_F" if direction == "labels_to_image" else
                                   "image_mae_in_F"),
                "changed_stream_exceeds_repeat": reading["exceeds_repeat"][
                    "mean_abs_delta_p_id3_in_F" if direction == "labels_to_image" else "image_mae_in_F"],
                "other_stream_exceeds_repeat": reading["exceeds_repeat"][
                    "image_mae_in_F" if direction == "labels_to_image" else "mean_abs_delta_p_id3_in_F"]})
                        for level, reading in entry[direction].items()}
            for direction in ("labels_to_image", "image_to_labels")}
    interpretation = {
        "status": status, "reason": reason, "sensitivity": sensitivity,
        "rule": ("card §5.3: a change above the repeat error when only the other stream's noise changes shows "
                 "sensitivity on these two trials, not pairing; if the labels swell, the position shifts or the swap "
                 "does not discriminate, the per-pair correspondence is not confirmed; near invariance is checked "
                 "within each stream (changed_stream) before it is attributed to JCA; J2 may respond through its "
                 "concatenated channels"),
        "architecture_choice_allowed": choice,
        "architecture_choice": ("allowed: CAPACITY READY (a valid decision and its §5.4 row) and the R1 and S2 controls "
                                "pass (the §5.4 row of CAPACITY may be used)" if choice else
                                "not allowed: " + "; ".join(refusals)),
        "pairing": "CAPACITY's Q14 per arm (capacity.pairing_q14): evidence only where it passes its own rule"}
    if prof["strict"]:
        n = prof["negative_control"]
        interpretation.update(
            rule=interpretation["rule"].replace("; J2 may respond", "; SSJ and JJJ exchange at dec1 (neither is a "
                                                "negative control); J2 may respond"),
            architecture_choice=(f"allowed: CAPACITY READY (a valid decision and its §9.4 A2 row) and the R1 "
                                 f"({n['identity_runs']}/{n['identity_runs']} runs) and {n['arm']} ({n['rows']}/"
                                 f"{n['rows']} rows) controls pass (the §9.4 A2 row of CAPACITY may be used)"
                                 if choice else "not allowed: " + "; ".join(refusals)),
            pairing=("CAPACITY's Q14 per arm (capacity.pairing_q14, capacity.jca_q14) and its §9.4 pairing part "
                     "(capacity.jca_pairing): evidence only where it passes its own rule; the localisation is "
                     "descriptive and never a gate"))
    result = {**head, "status": "COMPLETE", "problems": [], "controls": checks, "readings": values,
              "interpretation": interpretation}
    if prof["strict"]:
        result["localisation"] = localisation(cfg, cases, runs)
    return result


def rescore(root, capacity_root, *, keep_result=False):
    """CPU: recompute the package's reading and anchor check from the saved arrays (and CAPACITY's locked files) and
    compare them with the stored ones (1e-9), with every manifest against the files. Writes nothing. With
    ``keep_result`` the recomputed reading is returned too (``result``: for ``control_lines`` and
    ``localisation_lines``)."""
    root = Path(root)
    capacity = CapacityReader(capacity_root)
    index = K21.read_index(root / INDEX, units=UNITS)
    result = json.loads(json.dumps(score(root, capacity_fetch=capacity.fetch), allow_nan=False))
    differences, checked = K21.manifest_problems(root)
    differences = list(differences)
    entry = index.get(("decision", "crosscheck"))
    if entry is None:
        out = {"equal": None, "differences": ["no stored reading"], "status": result["status"]}
        return {**out, "result": result} if keep_result else out
    stored = json.loads((root / entry["path"]).read_text(encoding="utf-8"))
    differences += KR.compare_readings(result, stored, tolerance=1e-9, path="crosscheck")
    anchors = index.get(("check", "anchors"))
    if anchors is not None:
        again = json.loads(json.dumps(anchor_check(root, capacity_fetch=capacity.fetch), allow_nan=False))
        differences += KR.compare_readings(again, json.loads((root / anchors["path"]).read_text(encoding="utf-8")),
                                           tolerance=1e-9, path="anchors")
    out = {"equal": not differences, "differences": differences, "status": result["status"],
           "interpretation": result["interpretation"]["status"], "manifest_entries_checked": checked}
    return {**out, "result": result} if keep_result else out


def _stored_result(source):
    """A reading to display: a ``score`` result (stored or recomputed), ``rescore(..., keep_result=True)``'s output,
    a package state (its committed reading) or the path of a stored reading JSON; None when there is none yet."""
    if isinstance(source, CrossRun):
        entry = source.completed.get(("decision", "crosscheck"))
        return None if entry is None else json.loads(R._local(source, entry["path"]).read_text(encoding="utf-8"))
    if isinstance(source, (str, Path)):
        return json.loads(Path(source).read_text(encoding="utf-8"))
    if isinstance(source, dict) and "result" in source and "interpretation" not in source:
        return source["result"]
    if isinstance(source, dict) and isinstance(source.get("result"), dict) and "equal" in source:
        return source["result"]
    return source


def control_lines(source):
    """Plain table rows of the negative controls from a stored or rescored reading (``_stored_result``): R1 (runs
    returning B, of the expected), the stream control (S2 in r1, SSS in r2) as a summary row (rows PASS, of the
    expected) and one row per checked array (change, repeat error, exact, status)."""
    result = _stored_result(source) or {}
    lines = []
    for name, check in (result.get("controls") or {}).items():
        check = check or {}
        if name == "R1":
            expected = check.get("expected_runs")
            lines.append({"control": "R1", "alias": None, "changed_noise": None, "kept": None, "array": "image+residual",
                          "max_abs_change": None, "repeat_error": None, "exact": None, "status": check.get("status"),
                          "note": (f"{check.get('runs')} runs" + (f" of {expected}" if expected is not None else "")
                                   + f" return B; failures {check.get('failures') or []}"
                                   + (f"; {check['reason']}" if check.get("reason") else ""))})
            continue
        rows = check.get("rows") or []
        expected = check.get("expected_rows")
        passed = sum(1 for row in rows if row.get("status") == "PASS")
        lines.append({"control": name, "alias": None, "changed_noise": None, "kept": None, "array": "(all rows)",
                      "max_abs_change": None, "repeat_error": None, "exact": None, "status": check.get("status"),
                      "note": (f"{passed} of {expected if expected is not None else len(rows)} rows PASS"
                               + (f"; {check['reason']}" if check.get("reason") else ""))})
        for row in rows:
            lines.append({"control": name, "alias": row.get("alias"), "changed_noise": row.get("changed_noise"),
                          "kept": row.get("kept"), "array": row.get("array"),
                          "max_abs_change": row.get("max_abs_change"), "repeat_error": row.get("repeat_error"),
                          "exact": row.get("exact"), "status": row.get("status"), "note": row.get("reason")})
    return lines


def localisation_lines(source, *, repeat=True):
    """Plain table rows of card §9.4's localisation (r2) from a stored or rescored reading: one row per arm and case,
    direction, held level and region, with the voxels changing ID 3, the ID 3 counts (a = 44, b = 11) and those
    outside the reference, mean |Δp(ID3)|, mean |Δimage|, ΔD (pieces), Δkappa (on the F row), |U|, |V|, their signed
    mean Δimage and the correct direction; NA regions and missing runs as their own rows. Empty for an r1 reading."""
    result = _stored_result(source) or {}
    loc = (result.get("localisation") or {}).get("readings") or {}
    lines = []
    for key, entry in loc.items():
        directions = [("labels_to_image", entry["labels_to_image"]), ("image_to_labels", entry["image_to_labels"])]
        if repeat:
            directions.append(("repeat", {"repeat": entry["repeat"]}))
        for direction, pairs in directions:
            for level, pair in pairs.items():
                head = {"arm|case": key, "direction": direction, "held": pair.get("held", level),
                        "changed": pair.get("changed")}
                if pair.get("status") != "OK":
                    lines.append({**head, "region": None, "status": pair.get("status"), "note": " vs ".join(
                        pair.get("pair") or [])})
                    continue
                for region, r in pair["regions"].items():
                    line = {**head, "region": region, "status": r.get("status")}
                    if r.get("status") != "OK":
                        lines.append({**line, "note": r.get("reason")})
                        continue
                    note = r.get("direction_note")
                    if region == "F" and pair.get("negative_case"):
                        note = pair.get("negative_case_note")
                    lines.append({**line, "voxels": r["voxels"], "ref_id3": r["reference_id3_voxels"],
                                  "id3_a": r["id3_voxels"]["a"], "id3_b": r["id3_voxels"]["b"],
                                  "id3_changes": r["id3_state_changes"],
                                  "outside_ref_a": r["id3_outside_reference"]["a"],
                                  "outside_ref_b": r["id3_outside_reference"]["b"],
                                  "mean_abs_dp3": r["mean_abs_delta_p_id3"], "image_mean_abs": r["image_mean_abs_change"],
                                  "D_change": (r.get("D") or {}).get("change"),
                                  "kappa_change": pair["kappa"]["change"] if region == "F" else None,
                                  "U": r["U_voxels"], "V": r["V_voxels"], "mean_U": r["mean_U_delta"],
                                  "mean_V": r["mean_V_delta"], "correct_direction": r["correct_direction"],
                                  "note": note})
    return lines


def _display(lines, say, digits=6):
    """A table in the notebook (pandas when present), else one line per row."""
    if not lines:
        return
    try:
        import pandas as pd
        from IPython.display import display

        display(pd.DataFrame(lines).round(digits))
    except ImportError:
        for line in lines:
            say(str(line))


def show(state_or_result):
    """Notebook: the anchors, the controls (R1, S2 or SSS), both directions per arm and case, the §9.4 localisation
    (r2) and CAPACITY's pairing."""
    result = state_or_result
    say = print
    if isinstance(state_or_result, CrossRun):
        say = state_or_result.say
        result = _stored_result(state_or_result)
        if result is None:
            say("No cross-check reading yet")
            return None
    result = _stored_result(result)
    say(f"Cross-check: {result['status']}; runs {result['runs_done']}/{result['runs_planned']}; interpretation "
        f"{result['interpretation']['status']} {result['interpretation'].get('reason') or ''}")
    gate = result.get("capacity_gate") or {}
    say(f"CAPACITY for §5.3: {gate.get('status')}" + (" (diagnostic package)" if gate.get("diagnostic_mode") else "")
        + f"; architecture choice: {result['interpretation'].get('architecture_choice')}")
    if result.get("anchors"):
        say(f"Anchors: {result['anchors']['status']}; largest {result['anchors']['largest']}; tolerance "
            f"{result['tolerance']['max_abs_difference']} ({result['tolerance']['status']})")
    for name, check in (result.get("controls") or {}).items():
        say(f"Control {name}: {check.get('status')} {check.get('failures') or ''}")
    _display(control_lines(result), say)
    lines = []
    for key, entry in (result.get("readings") or {}).items():
        for direction in ("labels_to_image", "image_to_labels"):
            for level, reading in entry[direction].items():
                if reading.get("status") != "OK":
                    lines.append({"arm|case": key, "direction": direction, "kept": level, "status": reading["status"]})
                    continue
                lines.append({"arm|case": key, "direction": direction, "kept": level,
                              "image_mae_in_F": reading["image_mae_in_F"],
                              "mean_abs_dp3_in_F": reading["mean_abs_delta_p_id3_in_F"],
                              "labels_changed_in_F": reading["labels_changed_in_F"],
                              "id3_state_changes": reading["id3_state_changes"],
                              "kappa_change": reading["kappa"]["change"],
                              "border_changes": (reading["border_1mm"] or {}).get("id3_state_changes"),
                              "exceeds_repeat_image": reading["exceeds_repeat"]["image_mae_in_F"],
                              "exceeds_repeat_dp3": reading["exceeds_repeat"]["mean_abs_delta_p_id3_in_F"]})
    _display(lines, say)
    if result.get("localisation"):
        say("Card §9.4 localisation (descriptive; a = 44, b = 11; correct direction only when the mask noise alone "
            "changes):")
        _display(localisation_lines(result), say)
    capacity = result.get("capacity") or {}
    say(f"CAPACITY: {capacity.get('decision')}; §5.4 {capacity.get('jca_row')}; pairing (Q14) "
        f"{ {k: v.get('pairing_evidence') for k, v in (capacity.get('pairing_q14') or {}).items()} }"
        if "jca_pairing" not in capacity else
        f"CAPACITY: {capacity.get('decision')}; §9.4 A2 {capacity.get('jca_row')}; pairing part "
        f"{(capacity.get('jca_pairing') or {}).get('status')} {(capacity.get('jca_pairing') or {}).get('row')}; Q14 "
        f"{ {k: (v or {}).get('status') for k, v in (capacity.get('jca_q14') or {}).items()} }")
    return result
