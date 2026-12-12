"""EXP-2026-020 rev 2 on Colab (card ``experiments/registry/EXP-2026-020.md``): D-G and D-capacity, with resume.

The notebook ``notebooks/RHUH_GBM_Colab_k1_joint_refine_capacity_r1.ipynb`` only calls ``prepare``, ``run_phase``,
``load_models``, ``summarize``, ``show`` and ``publish_pending``.

- ``prepare`` binds K1's record read only (SHA-256 against the config), opens a new run folder through the Drive API
  (``DriveRun``: writes by folder ID with the server's MD5, requests spaced) and writes the config and identity.
- Phase G (CPU): rebuilds the pilot's two TRAIN patches with ``joint_pixel_data.load_pilot_data`` and checks their
  arrays against the pilot's; checks K1's lineage (roster, split and policy hashes, export SHA-256, cavity settings);
  recomputes the soft cavity p by K1's own path and checks it against K1's record; builds the oracle scaffold (ANY
  pooling), U, the refiner support S, F = S ∩ valid and alpha on the whole frame, the cavity guard regions, the
  reference components and the input audit; locks them before any GPU output. S ∩ patch (or F ∩ patch) empty, or a
  positive case without an eligible component, is INCONCLUSIVE_CAPACITY_INPUT: the GPU phases then do not run and
  the models are not loaded. K_oracle empty in a patch is BASE_NO_CAVITY_IN_PATCH (the case's cavity guard is NA).
- Phase BASE (GPU): K1 with r2's arm C on the 16-slice slab of each patch, base seeds 11/22/33 and 44 (descriptive);
  the float32 frame slab, the latents and a NIfTI pair are saved, read back and published one unit at a time; the
  first unit's time gives a projection. Then the zero-residual check (the untrained refiner must return every base
  exactly through the full locked trajectory; a failure stops the run before training), the base cavity status of
  every base (C20-R2-04, scored before training) and the base figure (generated images only).
- Phase CAPACITY (GPU, small): trains D-read and D-joint (same draws, same start, the same lock outside F), checks the
  checkpoint reload, samples every case at refiner noise s on base s (s = 11/22/33, the six primary outputs per arm)
  and the descriptive pairs (noise 44 on base 44, noise 11 on base 44), saves outputs (npz + NIfTI pairs), scores
  everything from the saved files (``score_folder``, also the local rescoring) and writes the decision.

A failure is recorded with its traceback and blocks the run; a resumed session (same RUN_TAG, same identity) keeps
every completed unit and retries the rest. No run file is overwritten (``_unique`` names). No patient ID is printed
or written: the cases are P1 and N1, their exports are identified by SHA-256 only, and error texts are redacted.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import platform
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import k1_joint_refine_geometry as KG
from . import k1_joint_refine_metrics as KM
from . import skeleton_test_run as R
from .manifest import file_sha256, write_once_json

CONFIG = "configs/experiments/EXP-2026-020.json"
VERSION = "k1-joint-refine-capacity-v2"
PHASES = ("G", "BASE", "CAPACITY")
ALIASES = ("P1", "N1")
ARMS = ("read", "joint")
INDEX = R.INDEX
PRE_KEYS = R.PRE_KEYS
TAGS = ("TWO_TRAIN_CASES", "ORACLE_TRAIN_SCAFFOLD", "ORACLE_TRAIN_SUPPORT_S", "CAPACITY_ONLY", "SYNTHETIC_IMAGES",
        "SYNTHETIC_LABELS_NOT_GROUND_TRUTH", "RULE_DERIVED_WEAK_CAVITY")
CODE = ("k1_joint_refine_geometry.py", "k1_joint_refine_metrics.py", "k1_joint_refine_model.py",
        "k1_joint_refine_run.py", "joint_pixel3d.py", "joint_pixel_data.py", "joint_pixel_run.py",
        "skeleton_fixes.py", "skeleton_test.py", "skeleton_test_run.py", "skeleton_geometry.py", "localized_wiring.py",
        "sampling.py", "e_eval.py", "cavity_test.py", "cavity_targets.py", "core_signal.py",
        "scaffold_conditioning_experiment.py", "scaffold.py", "working_grid.py", "representation.py", "codec.py",
        "model.py", "overfit.py", "stage3.py", "text.py", "z_regularization.py", "controls.py", "e_series.py",
        "manifest.py", "drive_api.py")
PRIVATE = re.compile(r"RHUH-\d+")


class StopRun(Exception):
    """A check of the card failed: the run is BLOCKED with this reason."""


class NotReady(RuntimeError):
    """A phase was called before its inputs exist: nothing is run and the run is not blocked."""


@dataclass
class RefineRun:
    """One run's state. ``cases`` maps P1/N1 to their in-memory geometry; no patient ID is kept in a file."""

    cfg: dict
    frozen: dict
    run_tag: str
    output: Path
    drive: object
    repo: Path
    identity: dict
    data_root: Path
    k1_record: dict
    k1_drive: object
    grid: dict
    say: Callable = print
    models: dict | None = None
    text_config: dict | None = None
    batch: int = 6
    session: int = 1
    resumed: bool = False
    completed: dict = field(default_factory=dict)
    blocked: str | None = None
    stopped: str | None = None
    cases: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    hardware: dict = field(default_factory=dict)
    summary: dict | None = None


def redact(text):
    """Error texts without patient IDs (a path in a traceback can name one)."""
    return PRIVATE.sub("<case>", str(text))


# ------------------------------------------------------------------------------------------------ config ----

def load_config(repo_root="."):
    cfg = json.loads((Path(repo_root) / CONFIG).read_text(encoding="utf-8"))
    return validate_config(cfg)


def validate_config(cfg):
    """Refuse a config that is not this card's frozen one (a change needs a new version and RUN_TAG)."""
    problems = []
    if cfg.get("experiment") != "EXP-2026-020" or cfg.get("version") != VERSION:
        problems.append("experiment or version")
    base, sampling, t, r = cfg["base"], cfg["sampling"], cfg["training"], cfg["refiner"]
    if base["seeds"] != [11, 22, 33] or base["descriptive_seed"] != 44:
        problems.append("base seeds")
    if sampling["seeds"] != base["seeds"] or sampling["descriptive_seed"] != base["descriptive_seed"]:
        problems.append("sampling seeds must be the base seeds")
    if base["arm"] != "C" or base["slab_slices"] != 16:
        problems.append("base recipe")
    if (t["seed"], t["updates"], t["batch"], t["learning_rate"], t["weight_decay"]) != (2026, 1200, 2, 3e-4, 0.01):
        problems.append("training budget")
    if (r["width"], r["condition_channels"], r["timesteps"], r["sample_steps"]) != (16, 4, 100, 50):
        problems.append("refiner")
    if r["presence"] != {"P1": 1.0, "N1": 0.0}:
        problems.append("presence")
    if sampling.get("descriptive_pairs") != [[44, 44], [11, 44]]:
        problems.append("descriptive refiner pairs (noise, base)")
    sc, edit, ev = cfg["scaffold"], cfg["edit"], cfg["evaluation"]
    if (sc["pooling"], sc["cell_mm"], sc["threshold"], sc["u_dilate_mm"]) != ("any", 8.0, 0.5, 3.0):
        problems.append("scaffold")
    if (edit["support_pooling"], edit["support_dilate_mm"], edit["alpha_ramp_mm"]) != ("any", 3.0, 3.0):
        problems.append("refiner support S or alpha")
    if (ev["cavity_min_voxels"], ev["base_cavity_max_L"], ev["base_cavity_min_kappa"], ev["max_L_increase"],
            ev["min_kappa_fraction"], ev["cavity_rim_mm"]) != (50, 0.5, 0.3, 0.15, 0.9, [1.0, 3.0]):
        problems.append("cavity guard")
    if problems:
        raise ValueError(f"The EXP-2026-020 config differs from the card in: {problems}")
    return cfg


def validate_run_tag(cfg, run_tag):
    R.validate_run_tag(run_tag)
    if not run_tag.startswith(cfg["run_prefix"]):
        raise ValueError(f"RUN_TAG must start with {cfg['run_prefix']}")
    return run_tag


def all_seeds(cfg):
    """The K1 base seeds: 11, 22, 33 and the descriptive 44."""
    return [*cfg["base"]["seeds"], cfg["base"]["descriptive_seed"]]


def output_pairs(cfg):
    """The refiner outputs per arm and case as (noise seed, base seed): the primary (s, s) for s in 11/22/33, then the
    descriptive pairs (44, 44) and (11, 44) (C20-R2-02)."""
    return [(int(s), int(s)) for s in cfg["sampling"]["seeds"]] + [
        (int(n), int(b)) for n, b in cfg["sampling"]["descriptive_pairs"]]


def is_primary(cfg, noise, base):
    return int(noise) == int(base) and int(base) in cfg["sampling"]["seeds"]


def lf_sha256(path):
    """SHA-256 of a text file with LF line ends (the same on Windows and Colab)."""
    return hashlib.sha256(Path(path).read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")).hexdigest()


def environment():
    """Interpreter and package versions of this session."""
    info = {"python": platform.python_version(), "platform": platform.platform(terse=True)}
    for name in ("numpy", "scipy", "torch", "diffusers", "transformers", "nibabel", "matplotlib"):
        try:
            info[name] = importlib.import_module(name).__version__
        except Exception:  # noqa: BLE001 - recorded as missing
            info[name] = None
    return info


def build_identity(cfg, frozen, run_tag, repo, parents):
    repo = Path(repo)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=False)
    identity = {"experiment": cfg["experiment"], "version": VERSION, "run_tag": run_tag,
                "config_sha256": R._json_sha(cfg),
                "frozen_sha256": {name: R._json_sha(value) for name, value in sorted(frozen.items())},
                "code_sha256": {f"rhuh_synthesis/{name}": lf_sha256(repo / "rhuh_synthesis" / name) for name in CODE
                                if (repo / "rhuh_synthesis" / name).is_file()},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "git_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
                "parents": dict(sorted(parents.items())), "scope": cfg["scope"], "tags": list(TAGS)}
    identity["identity_sha256"] = R._json_sha(identity)
    return identity


# ----------------------------------------------------------------------------------------------- prepare ----

def new_state(*, cfg, frozen, run_tag, output, drive, repo, data_root, k1_record, k1_drive, parents, grid,
              resume=False, say=print, hardware=None):
    """The run state with its identity, index and session file. A new run refuses an output with files; a resumed
    one fetches the identity and index from Drive and refuses another identity."""
    validate_run_tag(cfg, run_tag)
    output = Path(output).resolve()
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("RUN_TAG already has local results: keep them, choose a new RUN_TAG or resume")
    output.mkdir(parents=True, exist_ok=True)
    identity = build_identity(cfg, frozen, run_tag, repo, parents)
    state = RefineRun(cfg=cfg, frozen=frozen, run_tag=run_tag, output=output, drive=drive, repo=Path(repo),
                      identity=identity, data_root=Path(data_root), k1_record=k1_record, k1_drive=k1_drive,
                      grid=dict(grid), say=say, resumed=bool(resume), hardware=dict(hardware or {}))
    files = []
    if resume:
        stored = json.loads(R._local(state, "identity.json").read_text(encoding="utf-8"))
        if stored != identity:
            differ = sorted(k for k in set(stored) | set(identity) if stored.get(k) != identity.get(k))
            raise ValueError(f"A resumed run must keep its identity; it differs in {differ}: use a new RUN_TAG")
        R._local(state, INDEX)
        state.completed = R.read_index(output / INDEX)
        state.session = 1 + sum(1 for kind, _ in state.completed if kind == "session")
    else:
        files.append(write_once_json(output / "config.json", {"EXP-2026-020": cfg, "frozen": frozen})[0])
        files.append(write_once_json(output / "identity.json", identity)[0])
    session = {"session": state.session, "resumed": state.resumed, "hardware": state.hardware,
               "environment": environment(), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    relative = R._unique(state, f"sessions/session_{state.session}.json")
    files.append(R._write_json(state, relative, session))
    R._done(state, "session", state.session, relative, "COMPLETE")
    R._publish(state, files)
    say(f"Session {state.session} of {run_tag}" + (" (resumed: completed units are kept)" if resume else ""))
    return state


def prepare(*, api, repo_root, run_tag, resume=False, drive_rhuh="/content/drive/MyDrive/RHUH-GBM",
            local_root="/content/k1_joint_refine", say=print):
    """Bind K1's record read only, open the run folder (a real Drive write first) and write config and identity.
    The models are loaded by ``load_models`` after phase G, so an INCONCLUSIVE input costs no GPU time."""
    from .drive_api import DriveInventory, DriveRun

    repo = Path(repo_root).resolve()
    cfg = load_config(repo)
    frozen = R.load_frozen(repo, cfg)
    validate_run_tag(cfg, run_tag)
    local_root = Path(local_root).resolve()
    inventory = DriveInventory(api)
    base, expect, parent = tuple(cfg["output"]["drive_base"]), tuple(cfg["output"]["expect_in_base"]), cfg["parent"]
    say("Parent (read only): K1's record")
    k1 = DriveRun.open(api, base, tuple(parent["k1"]["drive_run"]), local_root / "_k1_read_only",
                       expect_in_base=expect, inventory=inventory)
    record_path = k1.fetch("record.json")
    if file_sha256(record_path) != parent["k1"]["record_sha256"]:
        raise ValueError("K1's record.json differs from the registered SHA-256")
    k1_record = json.loads(record_path.read_text(encoding="utf-8"))
    if (k1_record["weights"]["step"] != parent["k1"]["step"]
            or k1_record["weights"]["sha256"] != parent["k1"]["weights_sha256"]):
        raise ValueError("K1's record names other weights than the registered step-1000 file")
    data_root = Path(drive_rhuh) / "synthesis" / "EXP-2026-001"
    if not (data_root / "split" / "split.json").is_file():
        raise FileNotFoundError("The RHUH EXP-2026-001 folder is not reachable through the mount")
    drive = DriveRun.open(api, base, (*cfg["output"]["drive_run"], run_tag), local_root / run_tag,
                          expect_in_base=expect, create=not resume, inventory=inventory)
    drive.preflight()  # a real write, update, read and removal on Drive before any GPU time
    parents = {"k1_record_sha256": parent["k1"]["record_sha256"], "k1_weights_sha256": parent["k1"]["weights_sha256"],
               "pilot_manifest_sha256": parent["pilot"]["manifest_sha256"],
               "split_sha256_lf": parent["dataset"]["split_sha256_lf"],
               "policy_sha256": parent["dataset"]["policy_sha256"]}
    representation = frozen["EXP-2026-001"]["representation"]
    return new_state(cfg=cfg, frozen=frozen, run_tag=run_tag, output=local_root / run_tag, drive=drive, repo=repo,
                     data_root=data_root, k1_record=k1_record, k1_drive=k1, parents=parents,
                     grid={"crop_mm": representation["crop_mm"], "out_px": representation["out_px"]},
                     resume=resume, say=say, hardware=R.gpu_information())


def load_models(state):
    """K1 (fp32, SHA-256 checked), the SD 1.5 VAE and CLIP and the frozen DDIM (``skeleton_test_run.load_k1``);
    batch 6 on >= 40 GiB, else 3. Skipped when the run is stopped or blocked."""
    if state.stopped or state.blocked:
        state.say("Models not loaded: the run is " + (f"INCONCLUSIVE_CAPACITY_INPUT ({state.stopped})"
                                                       if state.stopped else f"BLOCKED ({state.blocked})"))
        return None
    if not R._complete(state, "lock", "geometry") or set(state.cases) != set(ALIASES):
        state.say("Models not loaded: run phase G first")
        return None
    weights = state.k1_drive.fetch(state.k1_record["weights"]["file"])
    if file_sha256(weights) != state.cfg["parent"]["k1"]["weights_sha256"]:
        raise ValueError("K1's weights differ from the registered SHA-256")
    state.models, state.text_config = R.load_k1(state, weights, state.k1_record)
    total = state.hardware.get("total_gib") or 0.0
    large = total >= state.cfg["batch"]["large_gpu_gib"]
    state.batch = state.cfg["batch"]["large"] if large else state.cfg["batch"]["small"]
    state.say(f"Models ready on {state.hardware.get('device')} ({total:.0f} GiB): batch {state.batch} slice pairs")
    return state.models


# ------------------------------------------------------------------------------------------------ phases ----

def run_phase(state, phase, **options):
    """Notebook helper: run one phase unless the run is blocked or stopped; a failure is recorded with its
    (redacted) traceback and blocks the run (a resumed session retries it)."""
    functions = {"G": phase_g, "BASE": phase_base, "CAPACITY": phase_capacity}
    if phase not in functions:
        raise ValueError(f"Unknown phase {phase!r}")
    if state.blocked:
        state.say(f"{phase}: not run, the run is BLOCKED ({state.blocked})")
        return None
    if state.stopped and phase != "G":
        state.say(f"{phase}: not run, INCONCLUSIVE_CAPACITY_INPUT ({state.stopped})")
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
        R._publish(state, [trace, path])
        state.say(f"{phase}: FAILED ({message[:200]}); traceback {R._rel(state, trace)}")
        return None
    status_name = (result or {}).get("status", "COMPLETE")
    status = {"phase": phase, "status": status_name, "seconds": time.perf_counter() - began, "options": options}
    relative = R._unique(state, f"phases/{phase}_session{state.session}.json")
    path = R._write_json(state, relative, status)
    R._done(state, "phase", phase, relative, status_name)
    R._publish(state, [path])
    state.timings.setdefault("phases", {}).setdefault(phase, []).append(status["seconds"])
    state.say(f"{phase}: {status_name.lower()} in {status['seconds']:.0f} s")
    return result


def _entry_json(state, kind, key):
    entry = state.completed[(kind, str(key))]
    return json.loads(R._local(state, entry["path"]).read_text(encoding="utf-8"))


def _close(a, b, tolerance):
    return a is not None and b is not None and abs(float(a) - float(b)) <= float(tolerance) + 1e-12


def check_soft_cavity(stats, entry, index, tolerance):
    """Problems of a recomputed p against K1's record entry of the case (one unit of the recorded rounding)."""
    problems = []
    if entry.get("patient") != index:
        problems.append(f"K1's record entry {index} names entry {entry.get('patient')}")
    for key, tol in tolerance.items():
        if not _close(stats.get(key), entry.get(key), tol):
            problems.append(f"{key} {stats.get(key)} differs from K1's {entry.get(key)}")
    return problems


def check_pilot_arrays(patch, expected):
    """Names of a rebuilt pilot patch's arrays that differ from the pilot's reference array hashes."""
    arrays = {"pre": patch["pre"], "post": patch["post"], "label": patch["label"], "coarse": patch["coarse"],
              "valid": patch["valid"], "affine": patch["patch_affine"]}
    reference = expected[patch["alias"]]
    if set(reference) != set(arrays):
        return [f"{patch['alias']} reference names"]
    return [f"{patch['alias']} {name}" for name, value in arrays.items() if KG.array_sha256(value) != reference[name]]


def check_lineage(lineage, members, split, policy, exp010):
    """Problems of K1's lineage against the accepted TRAIN roster, the split and policy and EXP-2026-010."""
    from .e_series import sha256_of

    problems = []
    if lineage["members"]["RHUH"] != members or lineage["members"].get("LUMIERE"):
        problems.append("K1's training roster differs from the accepted TRAIN roster")
    if lineage["settings"]["cavity_target"] != exp010["cavity_target"]:
        problems.append("K1's cavity settings differ from EXP-2026-010's")
    if lineage["rhuh"]["split_sha256"] != sha256_of(split) or lineage["rhuh"]["policy_sha256"] != sha256_of(policy):
        problems.append("K1's split or policy hash differs")
    return problems


def case_geometry(arrays, patch, start, p, cfg, grid):
    """Everything phase G builds for one case from its frame arrays, its pilot patch and p: the scaffold, U, S, F and
    alpha on the whole frame (cut to the patch), the slab, the guard regions, the reference components and the audit.
    Returns ``(case, record)``."""
    from .controls import frame_spacing
    from .representation import make_crop_map
    from .skeleton_geometry import latent_cells

    spacing = KG.check_unit_spacing(frame_spacing(arrays["frame_affine"]))
    sc, ed, ev, base = cfg["scaffold"], cfg["edit"], cfg["evaluation"], cfg["base"]
    shape = tuple(int(v) for v in np.asarray(patch["label"]).shape)
    if shape[0] != int(base["slab_slices"]):
        raise StopRun("The patch depth differs from the slab")
    start = tuple(int(v) for v in start)
    scaffold, s_record = KG.oracle_train_scaffold(p, arrays["pre_foreground"], spacing, cell_mm=sc["cell_mm"],
                                                  threshold=sc["threshold"], u_dilate_mm=sc["u_dilate_mm"])
    support, support_record = KG.refiner_support(scaffold["W"], arrays["label"], spacing, cell_mm=sc["cell_mm"],
                                                 dilate_mm=ed["support_dilate_mm"])
    edit_frame = KG.edit_region(support, arrays["pre_foreground"], arrays["post_support"])
    alpha_frame, _ = KG.alpha_map(edit_frame, spacing, ed["alpha_ramp_mm"])
    valid = np.asarray(patch["valid"], bool)
    edit = np.asarray(KG.cut(edit_frame, start, shape), bool)
    alpha = np.asarray(KG.cut(alpha_frame, start, shape), np.float32)
    if (edit & ~valid).any() or not np.array_equal(alpha > 0, edit):
        raise StopRun("F leaves the valid patch or alpha disagrees with F")
    label = np.asarray(patch["label"])
    inner, outer = (float(v) for v in ev["cavity_rim_mm"])
    cavity, rim = KG.cavity_rim(scaffold["W"], valid, label, start, shape, spacing, inner_mm=inner, rim_mm=outer)
    rows, masks, shells = KG.reference_components(label, arrays["label"], start, alpha, valid, patch["post"],
                                                  spacing, shell_mm=tuple(ev["shell_mm"]),
                                                  min_shell_voxels=ev["min_shell_voxels"],
                                                  contrast_min=ev["post_contrast_min"])
    audit = KG.input_audit(scaffold, support_record, arrays["label"], start, shape,
                           KG.cut(arrays["post_support"], start, shape), cell=int(sc["cell_mm"]),
                           u_dilate_mm=sc["u_dilate_mm"], spacing=spacing, pre_foreground=arrays["pre_foreground"])
    zs = slice(start[0], start[0] + shape[0])
    k_slab, u_slab = scaffold["K"][zs], scaffold["U"][zs]
    crop = make_crop_map(np.asarray(arrays["pre_foreground"], bool), crop_mm=grid["crop_mm"], out_px=grid["out_px"])
    covered = np.asarray(crop["covered_yx"], bool)
    patch_covered = bool(covered[start[1]: start[1] + shape[1], start[2]: start[2] + shape[2]].all())
    k_patch = np.asarray(KG.cut(scaffold["K"], start, shape), bool)
    u_patch = np.asarray(KG.cut(scaffold["U"], start, shape), bool)
    s_patch = np.asarray(KG.cut(support, start, shape), bool)
    id3 = label == KG.RET_ID
    case = {"start": start, "shape": shape, "spacing": spacing, "patch": patch, "p": KG.cut(p, start, shape),
            "w": KG.cut(scaffold["W"], start, shape), "k": k_patch, "u": u_patch, "s": s_patch,
            "scaffold": KG.cut(scaffold["mask"], start, shape), "edit": edit, "alpha": alpha, "cavity": cavity,
            "rim": rim, "components": rows, "component_masks": masks, "shells": shells, "k_slab": k_slab,
            "u_slab": u_slab, "mask_slab": scaffold["mask"][zs], "valid": valid,
            "case_status": KM.NO_CAVITY if not k_patch.any() else None}
    record = {"patch_start_zyx": list(start), "patch_shape_zyx": list(shape), "spacing_zyx_mm": list(spacing),
              "scaffold": s_record, "support": support_record, "audit": audit, "components": rows,
              "eligibility": KG.positive_eligibility(rows) if patch["alias"] == "P1" else None,
              "case_status": case["case_status"],
              "regions": {"k_patch_voxels": int(k_patch.sum()), "u_patch_voxels": int(u_patch.sum()),
                          "s_patch_voxels": int(s_patch.sum()), "F_voxels": int(edit.sum()),
                          "F_voxels_outside_U": int((edit & ~u_patch).sum()),
                          "alpha_core_voxels": int((alpha >= 1.0).sum()),
                          "alpha_band_voxels": int((edit & (alpha < 1.0)).sum()), "valid_voxels": int(valid.sum()),
                          "cavity_roi_voxels": int(cavity.sum()), "rim_voxels": int(rim.sum()),
                          "id3_patch_voxels": int(id3.sum()), "id3_in_F": int((id3 & edit).sum()),
                          "id3_in_alpha_core": int((id3 & (alpha >= 1.0)).sum()),
                          "id3_outside_F": int((id3 & ~edit).sum()),
                          "u_slab_voxels": int(u_slab.sum()), "k_slab_slices": int(k_slab.any(axis=(1, 2)).sum())},
              "crop": {"patch_covered": patch_covered,
                       "u_outside_coverage_voxels": int((u_slab & ~covered[None]).sum()),
                       "u_latent_cells": int(latent_cells(u_slab, crop).sum())},
              "presence": float(cfg["refiner"]["presence"][patch["alias"]])}
    return case, record


def geometry_arrays(case):
    """The arrays of a case that phase G locks (patch grid, plus the slab's K and U)."""
    def stack(items):
        return np.stack(items) if items else np.zeros((0, *case["shape"]), bool)

    patch = case["patch"]
    return {"pre": np.asarray(patch["pre"], np.float32), "post": np.asarray(patch["post"], np.float32),
            "label": np.asarray(patch["label"]).astype(np.uint8), "valid": np.asarray(case["valid"], bool),
            "p": np.asarray(case["p"], np.float32), "w": np.asarray(case["w"], bool),
            "k": np.asarray(case["k"], bool), "u": np.asarray(case["u"], bool), "s": np.asarray(case["s"], bool),
            "scaffold": np.asarray(case["scaffold"], np.uint8),
            "edit": np.asarray(case["edit"], bool), "alpha": np.asarray(case["alpha"], np.float32),
            "cavity": np.asarray(case["cavity"], bool), "rim": np.asarray(case["rim"], bool),
            "components": stack(case["component_masks"]), "shells": stack(case["shells"]),
            "k_slab": np.asarray(case["k_slab"], bool), "u_slab": np.asarray(case["u_slab"], bool),
            "affine": np.asarray(patch["patch_affine"], np.float64)}


def input_status(records):
    """READY, or INCONCLUSIVE_CAPACITY_INPUT with its reasons (card decision table: the positive case is not eligible,
    or S ∩ patch is empty; F ∩ patch empty is treated the same way, the refiner would have nothing to learn there).
    BASE_NO_CAVITY_IN_PATCH is a note, never a reason."""
    reasons = [f"S ∩ patch is empty for {alias}" for alias in ALIASES if not records[alias]["regions"]["s_patch_voxels"]]
    reasons += [f"F ∩ patch is empty for {alias}" for alias in ALIASES
                if records[alias]["regions"]["s_patch_voxels"] and not records[alias]["regions"]["F_voxels"]]
    if not records["P1"]["eligibility"]["eligible"]:
        reasons.append("P1 has no eligible complete reference component: "
                       + json.dumps(records["P1"]["eligibility"]["not_checkable"]))
    notes = [f"{alias}: {KM.NO_CAVITY} (the cavity guard of this case is NA)" for alias in ALIASES
             if records[alias]["case_status"] == KM.NO_CAVITY]
    return {"status": "INCONCLUSIVE_CAPACITY_INPUT" if reasons else "READY", "reasons": reasons, "notes": notes}


def phase_g(state):
    """Checks and geometry before any GPU work (card "D-G"); locks them in ``geometry_lock.json``."""
    from .cavity_test import test_inputs
    from .e_series import rhuh_training_members
    from .joint_pixel_data import _arrays, load_pilot_data
    from .scaffold_conditioning_experiment import cavity_reference, t1ce_source
    from .skeleton_fixes import scenario_ids

    cfg, frozen = state.cfg, state.frozen
    dataset, pilot = cfg["parent"]["dataset"], cfg["parent"]["pilot"]
    root = state.data_root

    def read(path):
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))

    state.say("G: rebuilding the pilot's two TRAIN patches (reads every accepted TRAIN export through the mount)")
    data = load_pilot_data(root, patch_shape=(16, 48, 48), expected_split_sha256=dataset["split_sha256_lf"],
                           expected_policy_sha256=dataset["policy_sha256"])
    patches = {patch["alias"]: patch for patch in data["patches"]}
    selected = {row["alias"]: row for row in data["provenance"]["selected"]}
    if set(patches) != set(ALIASES) or set(selected) != set(ALIASES):
        raise StopRun("G: the pilot selection is not P1 and N1")
    problems = [f"pilot array differs: {name}" for patch in data["patches"]
                for name in check_pilot_arrays(patch, pilot["reference_array_sha256"])]
    split = read(root / "split/split.json")
    policy = read(root / "registration_policy/acceptance_policy_v1.json")
    manifest = read(root / "manifest/case_manifest.json")["patients"]
    members = rhuh_training_members(split, policy)
    problems += check_lineage(state.k1_record["lineage"], members, split, policy, frozen["EXP-2026-010"])
    records = {}
    exp010, d2 = frozen["EXP-2026-010"], frozen["EXP-2026-008_d2"]
    for alias in ALIASES:
        member = selected[alias]["member"]  # private: never printed or written
        if member not in members:
            problems.append(f"{alias} is not an accepted TRAIN case")
            continue
        arrays, source = _arrays(root, member, dataset["split_sha256_lf"])
        if state.k1_record["lineage"]["rhuh"]["exports"].get(member) != source["source_sha256"]:
            problems.append(f"{alias}: the export differs from K1's lineage")
        sidecar = read(root / "export_v1" / "train" / f"{member}.json")
        try:
            t1ce = t1ce_source(manifest[member], sidecar)
            p, stats = cavity_reference(arrays, sidecar, t1ce, settings={"exp001": frozen["EXP-2026-001"],
                                                                         "exp010": exp010})
        except Exception as error:  # noqa: BLE001 - K1's path refused the case: BLOCKED with the reason
            problems.append(f"{alias}: K1's soft cavity path failed ({type(error).__name__}: {redact(error)})")
            continue
        index = members.index(member) + 1
        entry = state.k1_record["cavity_targets"][index - 1]
        found = check_soft_cavity(stats, entry, index, cfg["soft_cavity"]["stat_tolerance"])
        problems += [f"{alias}: {text}" for text in found]
        case, record = case_geometry(arrays, patches[alias], selected[alias]["start_zyx"], p, cfg, state.grid)
        if not record["crop"]["patch_covered"]:
            problems.append(f"{alias}: the patch leaves K1's crop coverage")
        if record["crop"]["u_outside_coverage_voxels"]:
            problems.append(f"{alias}: U leaves K1's crop coverage")
        if not record["audit"]["ok"]:
            problems.append(f"{alias}: the input audit failed")
        pre = {key: arrays[key] for key in PRE_KEYS}
        inputs = test_inputs(pre, exp010["test"], d2, cfg["base"]["rank"][alias],
                             slab=(case["start"][0], case["shape"][0]))
        cavity_slices = [int(k) for k in np.flatnonzero(case["k_slab"].any(axis=(1, 2)))]
        skeleton = scenario_ids(inputs, {"prompt_slices": {"cavity": cavity_slices, "pieces": []}})["skeleton"]
        case.update(pre_arrays=pre, level={k: float(inputs["level"][k]) for k in ("mu", "brain")},
                    sampler_inputs={"slab_start": inputs["slab_start"], "slices": inputs["slices"],
                                    "images": {"copy": inputs["images"]["copy"]}, "masks": {"C": case["mask_slab"]},
                                    "image_region": case["u_slab"], "mask_region": case["u_slab"],
                                    "scenario_ids": {"skeleton": skeleton}})
        record.update(alias=alias, level=case["level"],
                      skeleton_prompt_ids=[[int(v) for v in ids] for ids in skeleton],
                      cavity_prompt_slices=cavity_slices,
                      source={"export_sha256": source["source_sha256"], "sidecar_sha256": source["sidecar_sha256"],
                              "t1ce_sha256": file_sha256(t1ce), "k1_index": index},
                      soft_cavity={"recomputed": {k: float(stats[k]) for k in ("region_ml", "soft_ml",
                                                                                "ml_at_least_half", "max_p")},
                                   "k1_record": {k: entry[k] for k in ("region_ml", "soft_ml", "ml_at_least_half",
                                                                        "max_p")},
                                   "export_difference": float(stats["export_difference"]), "match": not found})
        record["arrays_sha256"] = KG.arrays_sha256(geometry_arrays(case))
        state.cases[alias] = case
        records[alias] = record
        regions = record["regions"]
        state.say(f"G {alias}: K_oracle {regions['k_patch_voxels']} voxels in the patch, S {regions['s_patch_voxels']},"
                  f" F {regions['F_voxels']} (alpha core {regions['alpha_core_voxels']}), cavity ROI "
                  f"{regions['cavity_roi_voxels']}, rim {regions['rim_voxels']}, ID 3 in F {regions['id3_in_F']}/"
                  f"{regions['id3_patch_voxels']}; p equals K1's record: {not found}")
    if problems:
        state.cases.clear()
        raise StopRun("G: " + "; ".join(problems))
    status = input_status(records)
    files = []
    if R._complete(state, "lock", "geometry"):
        lock = _entry_json(state, "lock", "geometry")
        for alias in ALIASES:
            if lock["cases"][alias]["arrays_sha256"] != records[alias]["arrays_sha256"]:
                state.cases.clear()
                raise StopRun(f"G: {alias}'s rebuilt geometry differs from the lock")
        if lock["inputs"] != status:
            state.cases.clear()
            raise StopRun("G: the input status differs from the lock")
        state.say("G: every case rebuilt equal to the lock")
    else:
        cases = {}
        for alias in ALIASES:
            npz = R._unique(state, f"geometry/{alias}.npz")
            (state.output / npz).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(state.output / npz, **geometry_arrays(state.cases[alias]))
            relative = R._unique(state, f"geometry/{alias}.json")
            files += [state.output / npz, R._write_json(state, relative, records[alias])]
            cases[alias] = {"npz": npz, "npz_sha256": file_sha256(state.output / npz), "record": relative,
                            "record_sha256": R._json_sha(records[alias]),
                            "arrays_sha256": records[alias]["arrays_sha256"]}
        lock = {"cases": cases, "inputs": status, "note": "locked before any GPU output"}
        relative = R._unique(state, "geometry_lock.json")
        files.append(R._write_json(state, relative, lock))
        R._done(state, "lock", "geometry", relative, "LOCKED", inputs=status["status"])
        R._publish(state, files)
    for note in status["notes"]:
        state.say("G: " + note)
    if status["reasons"]:
        state.stopped = "; ".join(status["reasons"])
        state.say("G: INCONCLUSIVE_CAPACITY_INPUT: " + state.stopped)
    else:
        state.say(f"G: inputs READY (P1 eligible components {records['P1']['eligibility']['eligible_components']})")
    return {"status": "COMPLETE", "inputs": status, "records": records}


def _require_geometry(state):
    if not R._complete(state, "lock", "geometry") or set(state.cases) != set(ALIASES):
        raise NotReady("phase G has not run in this session: run it first")
    if state.stopped:
        raise NotReady(f"INCONCLUSIVE_CAPACITY_INPUT: {state.stopped}")


def base_key(alias, seed):
    return f"{alias}|s{int(seed)}"


def output_key(arm, alias, noise, base):
    """The index key of a refiner output: arm, case, refiner noise seed, K1 base seed."""
    return f"{arm}|{alias}|n{int(noise)}|b{int(base)}"


def patch_of_frame(frame, start, shape):
    """The [Z, Y, X] patch of a saved frame slab (the slab already starts at the patch's first slice)."""
    frame = np.asarray(frame)
    if frame.shape[0] != int(shape[0]):
        raise ValueError("The saved slab and the patch differ in depth")
    return frame[:, start[1]: start[1] + shape[1], start[2]: start[2] + shape[2]]


def load_base(state, alias, seed):
    """The base patch [16, 48, 48] float32 of a case and seed, read from its saved frame slab."""
    case = state.cases[alias]
    unit = _entry_json(state, "base", base_key(alias, seed))
    with np.load(R._local(state, unit["file"])) as data:
        return patch_of_frame(data["frame"].astype(np.float32), case["start"], case["shape"])


def _short(value, digits=3):
    return "NA" if value is None else f"{value:.{digits}f}"


def projected_minutes(state):
    """Minutes left: the remaining base units at this session's mean unit time plus the config's refiner estimate."""
    times = state.timings.get("base")
    if not times:
        return math.nan
    left = sum(1 for a in ALIASES for s in all_seeds(state.cfg) if not R._complete(state, "base", base_key(a, s)))
    return left * float(np.mean(times)) / 60.0 + float(state.cfg["estimates"]["refiner_minutes_gpu"])


def phase_base(state, units=None):
    """K1 base units (arm C of r2) per case and seed, then the zero-residual check and the base figure. ``units``
    limits how many pending units this call runs (the notebook runs one first to time it)."""
    import torch

    from .e_eval import _sample
    from .joint_pixel_run import _save_nifti
    from .localized_wiring import SlabSampler
    from .skeleton_fixes import sampler_spec

    _require_geometry(state)
    if state.models is None:
        raise NotReady("the models are not loaded: run load_models(state) first")
    m, cfg = state.models, state.cfg
    arm = cfg["base"]["arm"]
    spec = sampler_spec(state.frozen["EXP-2026-017"], arm)
    rho = float(state.frozen["EXP-2026-017"]["arms"][arm]["noise_rho"])
    lock = _entry_json(state, "lock", "geometry")
    ran = 0
    for alias in ALIASES:
        pending = [s for s in all_seeds(cfg) if not R._complete(state, "base", base_key(alias, s))]
        if not pending or (units is not None and ran >= units):
            continue
        case = state.cases[alias]
        record = json.loads(R._local(state, lock["cases"][alias]["record"]).read_text(encoding="utf-8"))
        sampler = SlabSampler(case["sampler_inputs"], case["pre_arrays"], vae=m["vae"], encode_text=m["encode_text"],
                              text_config=state.text_config, codec=m["codec"], crop_mm=m["crop_mm"],
                              out_px=m["out_px"], device=m["device"], batch=state.batch)
        cells = int(sampler.support["image_region"].sum())
        if cells != record["crop"]["u_latent_cells"]:
            raise StopRun(f"{alias}: the sampler's region has {cells} latent cells, G locked "
                          f"{record['crop']['u_latent_cells']}")
        if not R._complete(state, "reference", alias):
            relative = R._unique(state, f"references/{alias}_round_trip.npz")
            (state.output / relative).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(state.output / relative, frame=np.asarray(sampler.round_trip["copy"], np.float32))
            R._done(state, "reference", alias, relative, "COMPLETE", sha256=file_sha256(state.output / relative))
            R._publish(state, [state.output / relative])
        affine = np.asarray(case["patch"]["patch_affine"], np.float64)
        for seed in pending:
            if units is not None and ran >= units:
                break
            key = base_key(alias, seed)
            cuda = str(m["device"]).startswith("cuda") and torch.cuda.is_available()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            result, batch = _sample(sampler, spec, seed, unet=m["unet"], scheduler=m["scheduler"],
                                    starts=state.frozen["EXP-2026-008_d2"]["starts"],
                                    num_inference_steps=m["num_inference_steps"], guidance_scale=m["guidance_scale"],
                                    batch=state.batch, label=key, noise_rho=rho)
            seconds = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
            for name in ("image_latents", "mask_latents"):
                if not bool(torch.isfinite(result[name]).all()):
                    raise StopRun(f"{key}: non-finite {name}")
            if batch < state.batch:
                state.say(f"{key}: out of memory at batch {state.batch}; batch {batch} from now on (noise unchanged)")
                state.batch = batch
            frame = np.asarray(sampler.to_frame_image(result["images"]), np.float32)
            stack = R._unique(state, f"base/{alias}_s{int(seed)}_session{state.session}.npz")
            stem = stack[: -len(".npz")]
            (state.output / stack).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(state.output / stack, frame=frame,
                                image_latents=result["image_latents"].float().cpu().numpy(),
                                mask_latents=result["mask_latents"].float().cpu().numpy(),
                                patch_start_zyx=np.asarray(case["start"], np.int64))
            with np.load(state.output / stack) as data:  # read back: everything after uses the saved file
                base = patch_of_frame(data["frame"].astype(np.float32), case["start"], case["shape"])
            if not np.isfinite(base).all():
                raise StopRun(f"{key}: the K1 base is not finite on the patch")
            _save_nifti(state.output / f"{stem}_image.nii.gz", base, affine)
            _save_nifti(state.output / f"{stem}_labels.nii.gz", case["scaffold"], affine, labels=True)
            reading = KM.cavity_reading(base, case["cavity"], case["rim"], case["level"])
            cavity_status = KM.cavity_status(reading, cfg["evaluation"], case_status=case["case_status"])
            unit = {"key": key, "alias": alias, "seed": int(seed), "descriptive": seed == cfg["base"]["descriptive_seed"],
                    "status": "COMPLETE", "arm": arm, "spec": spec, "noise_rho": rho, "batch": batch,
                    "seconds": seconds, "peak_gib": peak, "file": stack, "file_sha256": file_sha256(state.output / stack),
                    "nifti": [f"{stem}_image.nii.gz", f"{stem}_labels.nii.gz"],
                    "base_patch_sha256": KG.array_sha256(base),
                    "noise_sha256": R._tensor_sha(sampler.base_noise(seed, rho)),
                    "source_sha256": R._tensor_sha(sampler.sources["copy"]),
                    "mask_latent_sha256": R._tensor_sha(sampler.mask_sources["C"]),
                    "support_cells": cells, "prompts": [list(p) for p in sampler.prompts["skeleton"]],
                    "geometry_arrays_sha256": lock["cases"][alias]["arrays_sha256"],
                    "frame_mapping": "model grid to frame by working_grid.image_back; the patch is a plain slice",
                    "cavity": reading, "cavity_status": cavity_status, "case_status": case["case_status"],
                    "label_provenance": "the scaffold mask (a condition, not a label)", "session": state.session}
            relative = f"{stem}.json"
            path = R._write_json(state, relative, unit)
            R._done(state, "base", key, relative, "COMPLETE")
            R._publish(state, [state.output / stack, state.output / f"{stem}_image.nii.gz",
                               state.output / f"{stem}_labels.nii.gz", path])
            ran += 1
            state.timings.setdefault("base", []).append(seconds)
            state.say(f"  base {key}: {seconds:.0f} s, batch {batch}" + ("" if peak is None else f", peak {peak:.1f} GiB")
                      + f"; cavity L {_short(reading['L'])}, kappa {_short(reading['kappa'])} "
                        f"(ROI {reading['cavity_voxels']}, rim {reading['rim_voxels']}): {cavity_status}")
            if len(state.timings["base"]) == 1:
                state.say(f"  projected: about {projected_minutes(state):.0f} min of GPU left "
                          "(remaining base units at this unit's time + the refiner estimate)")
        del sampler
        if str(m["device"]).startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
    done = all(R._complete(state, "base", base_key(a, s)) for a in ALIASES for s in all_seeds(cfg))
    if done:
        if not R._complete(state, "check", "zero_residual"):
            zero_residual_check(state)
        if not R._complete(state, "check", "base_cavity"):
            base_cavity_check(state)
        if not R._complete(state, "figure", "base"):
            path = base_figure(state)
            R._done(state, "figure", "base", R._rel(state, path), "COMPLETE")
            R._publish(state, [path])
    return {"status": "COMPLETE" if done else "PARTIAL", "base_units_run": ran}


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def case_tensors(state, device):
    """Per case: the conditions and residual targets per base seed, the mask target, valid, F and presence, as tensors
    on ``device`` ([1, C, Z, Y, X]; valid and F [1, Z, Y, X])."""
    import torch

    from .k1_joint_refine_model import (
        condition_stack,
        mask_target,
        residual_target,
        scaffold_onehot,
    )

    tensors = {}
    for alias in ALIASES:
        case = state.cases[alias]
        patch = case["patch"]
        entry = {"mask": torch.from_numpy(mask_target(patch["label"], case["p"], case["valid"]))[None].to(device),
                 "valid": torch.from_numpy(np.asarray(case["valid"], bool))[None].to(device),
                 "edit": torch.from_numpy(np.asarray(case["edit"], bool))[None].to(device),
                 "scaffold": torch.from_numpy(scaffold_onehot(case["scaffold"]))[None].to(device),
                 "presence": torch.tensor([[float(state.cfg["refiner"]["presence"][alias])]], device=device),
                 "condition": {}, "residual": {}, "base": {}}
        for seed in all_seeds(state.cfg):
            base = load_base(state, alias, seed)
            entry["base"][seed] = base
            entry["condition"][seed] = torch.from_numpy(
                condition_stack(base, patch["pre"], case["k"], case["alpha"]))[None].to(device)
            entry["residual"][seed] = torch.from_numpy(
                residual_target(patch["post"], base, case["edit"], case["valid"]))[None].to(device)
        tensors[alias] = entry
    return tensors


def base_cavity_check(state):
    """Card D-G (C20-R2-04): the cavity status of every K1 base, scored before training from the saved bases:
    BASE_VALID, BASE_CAVITY_FAILURE, CAVITY_ROI_TOO_SMALL or BASE_NO_CAVITY_IN_PATCH (the last three make the cavity
    guard NA for that output, never IMAGE_REGRESSION)."""
    rule = state.cfg["evaluation"]
    rows = []
    for alias in ALIASES:
        case = state.cases[alias]
        for seed in all_seeds(state.cfg):
            reading = KM.cavity_reading(load_base(state, alias, seed), case["cavity"], case["rim"], case["level"])
            rows.append({"alias": alias, "base_seed": int(seed), "primary": seed in state.cfg["base"]["seeds"],
                         "reading": reading,
                         "status": KM.cavity_status(reading, rule, case_status=case["case_status"])})
    primary = [row for row in rows if row["primary"]]
    flag = all(row["status"] != "BASE_VALID" for row in primary)
    record = {"rows": rows, "rule": {k: rule[k] for k in ("cavity_min_voxels", "base_cavity_max_L",
                                                          "base_cavity_min_kappa", "cavity_rim_mm")},
              "cavity_guard_na_in_every_primary_base": flag,
              "note": "scored before training; a base that is not BASE_VALID makes the cavity guard NA"}
    relative = R._unique(state, "checks/base_cavity.json")
    path = R._write_json(state, relative, record)
    R._done(state, "check", "base_cavity", relative, "COMPLETE", unevaluated=flag)
    R._publish(state, [path])
    counts = {}
    for row in primary:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    state.say(f"  base cavity (primary bases): {counts}" + ("; the cavity guard will be NA everywhere "
                                                            "(CAVITY_GUARD_UNEVALUATED)" if flag else ""))
    return record


def zero_residual_check(state):
    """Card "Kiểm phần dư bằng 0": the untrained refiner (zero residual head) must return every base exactly, on the
    whole patch, through the full locked 50-step trajectory of both arms, for every (noise, base) pair that will be
    sampled; labels outside F must be the scaffold. A failure stops the run before training."""
    from .joint_pixel3d import cosine_schedule
    from .k1_joint_refine_model import (
        build_refiner,
        compose,
        initial_noise,
        refine_sample,
        state_sha256,
    )

    cfg = state.cfg
    device = _device()
    tensors = case_tensors(state, device)
    model = build_refiner(cfg["refiner"]["width"], seed=cfg["training"]["seed"]).to(device).eval()
    alphas = cosine_schedule(cfg["refiner"]["timesteps"]).to(device)
    rows, failed = [], []
    for alias in ALIASES:
        case, t = state.cases[alias], tensors[alias]
        for noise, base_seed in output_pairs(cfg):
            for arm in ARMS:
                out = refine_sample(model, t["condition"][base_seed], t["presence"], t["edit"], t["scaffold"],
                                    alphas=alphas, steps=cfg["refiner"]["sample_steps"],
                                    initial_noise=initial_noise(noise, case["shape"]).to(device), arm=arm)
                residual = out["residual"][0, 0].cpu().numpy()
                base = t["base"][base_seed]
                image, labels = compose(base, residual, case["alpha"], case["edit"], case["scaffold"],
                                        out["labels"][0].cpu().numpy())
                zero, equal = bool((residual == 0).all()), bool(np.array_equal(image, base))
                outside = bool(np.array_equal(labels[~case["edit"]], np.asarray(case["scaffold"])[~case["edit"]]))
                rows.append({"alias": alias, "noise_seed": int(noise), "base_seed": int(base_seed), "arm": arm,
                             "residual_zero": zero, "image_equals_base": equal,
                             "labels_outside_F_equal_scaffold": outside, "steps_checked": out["steps_checked"],
                             "pass": zero and equal and outside})
                if not rows[-1]["pass"]:
                    failed.append(f"{alias}|n{noise}|b{base_seed}|{arm}")
    relative = R._unique(state, "checks/zero_residual.json")
    path = R._write_json(state, relative, {"rows": rows, "pass": not failed, "model_sha256": state_sha256(model),
                                           "device": device})
    R._done(state, "check", "zero_residual", relative, "COMPLETE" if not failed else "FAILED")
    R._publish(state, [path])
    if failed:
        raise StopRun(f"The zero residual does not return the base: {failed} (stop before training)")
    state.say(f"  zero-residual check: {len(rows)} trajectories return the base exactly")


# --------------------------------------------------------------------------------------------- capacity ----

def phase_capacity(state):
    """Train D-read and D-joint, sample every case at every (noise, base) pair, save, score from the files and
    decide."""
    import torch

    from .joint_pixel3d import cosine_schedule
    from .k1_joint_refine_model import (
        build_refiner,
        load_checkpoint,
        parameter_count,
        same_weights,
        save_checkpoint,
        state_sha256,
        train_refiner,
    )

    _require_geometry(state)
    cfg, t = state.cfg, state.cfg["training"]
    if not all(R._complete(state, "base", base_key(a, s)) for a in ALIASES for s in all_seeds(cfg)):
        raise NotReady("every K1 base unit must be complete first (phase BASE)")
    if not R._complete(state, "check", "zero_residual"):
        raise NotReady("the zero-residual check has not passed")
    if not R._complete(state, "check", "base_cavity"):
        raise NotReady("the base cavity has not been scored (phase BASE)")
    device = _device()
    tensors = case_tensors(state, device)
    seeds = cfg["base"]["seeds"]
    shape = state.cases["P1"]["shape"]
    alphas = cosine_schedule(cfg["refiner"]["timesteps"]).to(device)

    def batch_of(choice):
        p1, n1 = tensors["P1"], tensors["N1"]
        s1, s2 = seeds[int(choice[0])], seeds[int(choice[1])]
        return {"condition": torch.cat((p1["condition"][s1], n1["condition"][s2])),
                "presence": torch.cat((p1["presence"], n1["presence"])),
                "residual": torch.cat((p1["residual"][s1], n1["residual"][s2])),
                "mask": torch.cat((p1["mask"], n1["mask"])), "valid": torch.cat((p1["valid"], n1["valid"])),
                "edit": torch.cat((p1["edit"], n1["edit"])), "scaffold": torch.cat((p1["scaffold"], n1["scaffold"]))}

    for arm in ARMS:
        if not R._complete(state, "train", arm):
            model = build_refiner(cfg["refiner"]["width"], seed=t["seed"]).to(device)
            start_sha = state_sha256(model)

            def log(row, arm=arm):
                state.say(f"  {arm} update {row['update']}: loss {row['loss']:.4f} (residual {row['residual_mse']:.4f}, "
                          f"mask {row['mask_ce']:.4f})")

            optimizer, rows, seconds = train_refiner(
                model, batch_of, arm=arm, updates=t["updates"], seed=t["seed"], learning_rate=t["learning_rate"],
                weight_decay=t["weight_decay"], grad_clip=t["grad_clip_norm"], timesteps=cfg["refiner"]["timesteps"],
                shape=shape, device=device, n_bases=len(seeds), log=log)
            checkpoint = R._unique(state, f"checkpoints/{arm}_update{int(t['updates']):06d}.pt")
            digest = save_checkpoint(state.output / checkpoint, model, optimizer, step=t["updates"], arm=arm,
                                     identity=state.identity["identity_sha256"])
            reloaded, meta = load_checkpoint(state.output / checkpoint, width=cfg["refiner"]["width"], device=device)
            if not same_weights(model, reloaded) or meta["step"] != t["updates"] or meta["arm"] != arm:
                raise StopRun(f"{arm}: the checkpoint reload differs from the trained weights")
            record = {"arm": arm, "updates": int(t["updates"]), "seconds": seconds, "parameters": parameter_count(model),
                      "start_sha256": start_sha, "final_sha256": state_sha256(model), "checkpoint": checkpoint,
                      "checkpoint_sha256": digest, "reload_exact": True, "log": rows, "device": device,
                      "draws": t["draws"], "session": state.session}
            relative = R._unique(state, f"train/{arm}.json")
            path = R._write_json(state, relative, record)
            R._done(state, "train", arm, relative, "COMPLETE")
            R._publish(state, [state.output / checkpoint, path])
            state.say(f"{arm}: trained {t['updates']} updates in {seconds:.0f} s ({record['parameters']} parameters)")
            del model, reloaded, optimizer
        trained = _entry_json(state, "train", arm)
        model, _ = load_checkpoint(R._local(state, trained["checkpoint"]), width=cfg["refiner"]["width"], device=device)
        for alias in ALIASES:
            for noise, base_seed in output_pairs(cfg):
                key = output_key(arm, alias, noise, base_seed)
                if R._complete(state, "output", key):
                    continue
                if is_primary(cfg, noise, base_seed):
                    sample_output(state, model, tensors, alphas, trained, arm, alias, noise, base_seed)
                    continue
                try:  # descriptive outputs have their own status and never block the decision
                    sample_output(state, model, tensors, alphas, trained, arm, alias, noise, base_seed)
                except Exception as error:  # noqa: BLE001 - recorded as this descriptive output's failure
                    message = redact(f"{type(error).__name__}: {error}")[:300]
                    relative = R._unique(state, f"outputs/{arm}/{alias}_n{int(noise)}_b{int(base_seed)}_failed.json")
                    path = R._write_json(state, relative, {"key": key, "role": "descriptive", "status": "FAILED",
                                                           "error": message, "session": state.session})
                    R._done(state, "output", key, relative, "FAILED", primary=False, error=message)
                    R._publish(state, [path])
                    state.say(f"  descriptive {key}: FAILED ({message}); the decision does not use it")
        del model
    result = score_folder(state.output, fetch=lambda relative: R._local(state, relative))
    names = {"scores": f"scores_session{state.session}.json", "swapped": f"swapped_session{state.session}.json",
             "descriptive": f"descriptive_session{state.session}.json",
             "decision": f"decision_session{state.session}.json"}
    written = {name: R._unique(state, relative) for name, relative in names.items()}
    paths = [R._write_json(state, written["scores"], result["rows"]),
             R._write_json(state, written["swapped"], result["swapped"]),
             R._write_json(state, written["descriptive"], result["descriptive"]),
             R._write_json(state, written["decision"], result["decision"])]
    R._done(state, "decision", "capacity", written["decision"], "COMPLETE", decision=result["decision"]["decision"],
            scores=written["scores"], swapped=written["swapped"], descriptive=written["descriptive"])
    paths += write_output_figures(state, result)
    R._publish(state, paths)
    state.summary = result
    comparison = (result["decision"].get("comparison") or {}).get("label")
    state.say(f"Decision (D-joint): {result['decision']['decision']}; D-read {result['decision']['D-read']['decision']}; "
              f"comparison {comparison}; flags {result['decision']['flags']}")
    return {"status": "COMPLETE", "decision": result["decision"]}


def sample_output(state, model, tensors, alphas, trained, arm, alias, noise, base_seed):
    """One refiner output: refiner noise ``noise`` on the K1 base of seed ``base_seed``; saved (npz + NIfTI pair +
    JSON) and published. Raises on a non-finite step (the sampler checks every step)."""
    from .joint_pixel_run import _save_nifti
    from .k1_joint_refine_model import compose, initial_noise, refine_sample

    cfg, case, tc = state.cfg, state.cases[alias], tensors[alias]
    key = output_key(arm, alias, noise, base_seed)
    affine = np.asarray(case["patch"]["patch_affine"], np.float64)
    started = time.perf_counter()
    out = refine_sample(model, tc["condition"][base_seed], tc["presence"], tc["edit"], tc["scaffold"], alphas=alphas,
                        steps=cfg["refiner"]["sample_steps"],
                        initial_noise=initial_noise(noise, case["shape"]).to(tc["edit"].device), arm=arm)
    residual = out["residual"][0, 0].float().cpu().numpy()
    probabilities = out["mask_probs"][0].float().cpu().numpy()
    refiner_labels = out["labels"][0].cpu().numpy().astype(np.uint8)
    base = tc["base"][base_seed]
    image, labels = compose(base, residual, case["alpha"], case["edit"], case["scaffold"], refiner_labels)
    stack = R._unique(state, f"outputs/{arm}/{alias}_n{int(noise)}_b{int(base_seed)}_session{state.session}.npz")
    stem = stack[: -len(".npz")]
    (state.output / stack).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(state.output / stack, residual=residual, mask_probs=probabilities,
                        refiner_labels=refiner_labels, image=image, labels=labels, affine=affine,
                        alpha=np.asarray(case["alpha"], np.float32), edit=np.asarray(case["edit"], bool))
    _save_nifti(state.output / f"{stem}_image.nii.gz", image, affine)
    _save_nifti(state.output / f"{stem}_labels.nii.gz", labels, affine, labels=True)
    primary = is_primary(cfg, noise, base_seed)
    unit = {"key": key, "arm": arm, "alias": alias, "noise_seed": int(noise), "base_seed": int(base_seed),
            "role": "primary" if primary else "descriptive", "status": "COMPLETE",
            "seconds": time.perf_counter() - started, "file": stack, "file_sha256": file_sha256(state.output / stack),
            "nifti": [f"{stem}_image.nii.gz", f"{stem}_labels.nii.gz"],
            "checkpoint_sha256": trained["checkpoint_sha256"],
            "noise_sha256": R._tensor_sha(initial_noise(noise, case["shape"])),
            "steps_checked_finite": out["steps_checked"],
            "out_of_unit_range_fraction": float(((image < 0) | (image > 1)).mean()),
            "label_provenance": "synthetic: refiner prediction inside F, the oracle scaffold outside",
            "session": state.session}
    relative = f"{stem}.json"
    path = R._write_json(state, relative, unit)
    R._done(state, "output", key, relative, "COMPLETE", primary=primary)
    R._publish(state, [state.output / stack, path, state.output / f"{stem}_image.nii.gz",
                       state.output / f"{stem}_labels.nii.gz"])
    return unit


# ------------------------------------------------------------------------------------------------ scoring ----

def _json_at(fetch, relative):
    return json.loads(Path(fetch(relative)).read_text(encoding="utf-8"))


def _npz_at(fetch, relative):
    with np.load(fetch(relative)) as data:
        return {key: data[key] for key in data.files}


def score_folder(root, *, fetch=None):
    """Every reading and the decision of a run folder from its saved files only (the phase and the local rescoring
    call this same function). ``fetch(relative)`` returns a local path (default: under ``root``). Descriptive outputs
    (noise 44 on base 44, noise 11 on base 44) are scored with their own status and never enter the decision."""
    root = Path(root)
    fetch = fetch or (lambda relative: root / relative)
    cfg = _json_at(fetch, "config.json")["EXP-2026-020"]
    rule = cfg["evaluation"]
    index = R.read_index(fetch(INDEX))

    def complete(kind, key):
        return index.get((kind, str(key)), {}).get("status") in ("COMPLETE", "LOCKED")

    empty = {"rows": [], "swapped": {}, "descriptive": {}}
    if not complete("lock", "geometry"):
        return {**empty, "decision": KM.run_reading([], blocked="phase G has no lock")}
    lock = _json_at(fetch, index[("lock", "geometry")]["path"])
    if lock["inputs"]["status"] != "READY":
        return {**empty, "decision": KM.run_reading([], inconclusive="; ".join(lock["inputs"]["reasons"]))}
    rows, swapped, problems = [], {}, []
    descriptive = {"outputs": [], "base_dependence": {}}
    if not complete("check", "zero_residual"):
        problems.append("the zero-residual check has not passed")
    stored_cavity = None
    if complete("check", "base_cavity"):
        stored_cavity = {(row["alias"], row["base_seed"]): row["status"]
                         for row in _json_at(fetch, index[("check", "base_cavity")]["path"])["rows"]}
    else:
        problems.append("the base cavity was not scored before training")
    for arm in ARMS:
        if not complete("train", arm):
            problems.append(f"{arm} is not trained")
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
            if not complete("base", base_key(alias, seed)):
                problems.append(f"missing base {base_key(alias, seed)}")
                continue
            unit = _json_at(fetch, index[("base", base_key(alias, seed))]["path"])
            base = patch_of_frame(_npz_at(fetch, unit["file"])["frame"].astype(np.float32), start, shape)
            if KG.array_sha256(base) != unit["base_patch_sha256"]:
                problems.append(f"base {base_key(alias, seed)} differs from its record")
            bases[seed] = (base, KM.mae(base, g["post"], g["valid"]))
            row = KM.score_output(arm="base", noise_seed=None, base_seed=seed, image=base, labels=g["scaffold"],
                                  base=base, base_mae=bases[seed][1], **common)
            rows.append(row)
            if stored_cavity is not None and row.get("finite") and (
                    stored_cavity.get((alias, int(seed))) != row["cavity_guard"]["base_status"]):
                problems.append(f"base {base_key(alias, seed)}: the cavity status differs from the one scored "
                                "before training")
        outputs = {}
        for arm in ARMS:
            for noise, base_seed in output_pairs(cfg):
                key = output_key(arm, alias, noise, base_seed)
                primary = is_primary(cfg, noise, base_seed)
                if not complete("output", key) or base_seed not in bases:
                    if primary:
                        problems.append(f"missing output {key}")
                    else:
                        descriptive["outputs"].append({"key": key, "status": index.get(("output", key), {}).get(
                            "status", "MISSING")})
                    continue
                out = _npz_at(fetch, _json_at(fetch, index[("output", key)]["path"])["file"])
                outputs[(arm, noise, base_seed)] = out
                base, base_mae = bases[base_seed]
                row = KM.score_output(arm=arm, noise_seed=noise, base_seed=base_seed, image=out["image"],
                                      labels=out["labels"], base=base, base_mae=base_mae, **common)
                rows.append(row)
                if not primary:
                    descriptive["outputs"].append({"key": key, "status": "COMPLETE", "finite": row["finite"]})
        decision_seeds = cfg["sampling"]["seeds"]
        for arm in ARMS:
            values = {(a, b): KM.pair_values(outputs[(arm, a, a)]["image"], outputs[(arm, b, b)]["labels"], g["valid"],
                                             g["edit"], record["level"], record["spacing_zyx_mm"], rule)
                      for a in decision_seeds for b in decision_seeds
                      if (arm, a, a) in outputs and (arm, b, b) in outputs}
            if len(values) == len(decision_seeds) ** 2:
                swapped[f"{arm}|{alias}"] = {"check": KM.swapped_check(values),
                                             "values": {f"{a}->{b}": v for (a, b), v in values.items()}}
            pairs = {"noise 11: base 11 vs base 44": ((arm, 11, 11), (arm, 11, 44)),
                     "base 44: noise 44 vs noise 11": ((arm, 44, 44), (arm, 11, 44))}
            descriptive["base_dependence"][f"{arm}|{alias}"] = {
                name: KM.output_agreement(outputs[a], outputs[b], g["edit"], g["valid"])
                if a in outputs and b in outputs else None for name, (a, b) in pairs.items()}
    decision = KM.run_reading(rows, blocked="; ".join(problems) if problems else None)
    return {"rows": rows, "swapped": swapped, "descriptive": descriptive, "decision": decision}


def compare_readings(new, old, *, tolerance=1e-9, path="$"):
    """Differences between two JSON readings (numbers within ``tolerance``)."""
    out = []
    if isinstance(new, dict) and isinstance(old, dict):
        for key in sorted(set(new) | set(old), key=str):
            if key not in new or key not in old:
                out.append(f"{path}.{key}: present in one reading only")
            else:
                out += compare_readings(new[key], old[key], tolerance=tolerance, path=f"{path}.{key}")
    elif isinstance(new, list) and isinstance(old, list):
        if len(new) != len(old):
            out.append(f"{path}: lengths {len(new)} and {len(old)}")
        else:
            for i, (a, b) in enumerate(zip(new, old)):
                out += compare_readings(a, b, tolerance=tolerance, path=f"{path}[{i}]")
    elif isinstance(new, bool) or isinstance(old, bool) or new is None or old is None:
        if new != old or type(new) is not type(old):
            out.append(f"{path}: {new} vs {old}")
    elif isinstance(new, (int, float)) and isinstance(old, (int, float)):
        if abs(float(new) - float(old)) > tolerance:
            out.append(f"{path}: {new} vs {old}")
    elif new != old:
        out.append(f"{path}: {new} vs {old}")
    return out


def rescore_folder(root):
    """Local rescoring of a downloaded run folder: recompute every reading from the saved arrays and compare with the
    stored scores and decision. Returns ``{"equal", "differences", "decision"}``."""
    root = Path(root)
    result = json.loads(json.dumps(score_folder(root), allow_nan=False))
    index = R.read_index(root / INDEX)
    entry = index.get(("decision", "capacity"))
    if entry is None:
        return {"equal": None, "differences": ["no stored decision"], "decision": result["decision"]["decision"]}
    stored_rows = json.loads((root / entry["scores"]).read_text(encoding="utf-8"))
    stored = json.loads((root / entry["path"]).read_text(encoding="utf-8"))
    differences = (compare_readings(result["rows"], stored_rows, path="rows")
                   + compare_readings(result["decision"], stored, path="decision"))
    for name in ("swapped", "descriptive"):
        if entry.get(name):
            differences += compare_readings(result[name], json.loads((root / entry[name]).read_text(encoding="utf-8")),
                                            path=name)
    return {"equal": not differences, "differences": differences, "decision": result["decision"]["decision"]}


# ------------------------------------------------------------------------------------------------ figures ----

def _f_window(image, level, window):
    f = (np.asarray(image, np.float64) - level["mu"]) / (level["brain"] - level["mu"])
    lo, hi = window
    return (np.clip(np.nan_to_num(f, nan=lo), lo, hi) - lo) / (hi - lo)


def figure_point(case):
    """(z, y, x) of the figures: the largest eligible reference component's centre, else F's, else the patch's."""
    eligible = [mask for mask, row in zip(case["component_masks"], case["components"]) if row["eligible"]]
    if eligible:
        region = max(eligible, key=lambda m: int(m.sum()))
    elif np.asarray(case["edit"]).any():
        region = np.asarray(case["edit"], bool)
    else:
        return tuple(n // 2 for n in case["shape"])
    points = np.argwhere(region)
    centre = np.round(points.mean(axis=0)).astype(int)
    nearest = points[np.argmin(((points - centre) ** 2).sum(axis=1))]  # a voxel of the region itself
    return tuple(int(v) for v in nearest)


def _planes(volume, point):
    z, y, x = point
    volume = np.asarray(volume)
    return volume[z], volume[:, y, :], volume[:, :, x]


def _save_figure(state, fig, name):
    relative = R._unique(state, f"figures/{name}.png")
    path = state.output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    return path


def base_figure(state):
    """Generated images only: the K1 base of every case and seed on the patch (axial), same f window, F and K_oracle
    outlined."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = all_seeds(state.cfg)
    window = state.cfg["evaluation"]["window_f"]
    fig, axes = plt.subplots(len(ALIASES), len(seeds), figsize=(3.2 * len(seeds), 3.4 * len(ALIASES)), squeeze=False)
    for row, alias in enumerate(ALIASES):
        case = state.cases[alias]
        z = figure_point(case)[0]
        for col, seed in enumerate(seeds):
            ax = axes[row, col]
            ax.imshow(_f_window(load_base(state, alias, seed)[z], case["level"], window), cmap="gray", vmin=0, vmax=1)
            if case["edit"][z].any():
                ax.contour(case["edit"][z], levels=[0.5], colors="white", linewidths=0.6)
            if case["k"][z].any():
                ax.contour(case["k"][z], levels=[0.5], colors="yellow", linewidths=0.6)
            ax.set_title(f"{alias} base seed {seed}" + (" (descriptive)" if seed == seeds[-1] else ""), fontsize=9)
            ax.set_axis_off()
    fig.suptitle(f"EXP-2026-020: K1 base (generated, arm C), f window {window}; white F, yellow K_oracle", fontsize=10)
    fig.tight_layout()
    path = _save_figure(state, fig, "base_generated")
    plt.close(fig)
    return path


def write_output_figures(state, result):
    """Per case: generated-only axial panels (D-base, D-read, D-joint images and labels, every (noise, base) pair), a
    generated-only three-plane figure (primary pairs) and, separately, the real PRE/POST/expert-label reference
    (``*_references_real``, never shown by ``show`` unless asked)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    window, pairs = state.cfg["evaluation"]["window_f"], output_pairs(state.cfg)
    colours = ListedColormap([(0, 0, 0, 0), (1.0, 0.85, 0.1, 0.55), (0.2, 0.6, 1.0, 0.55), (1.0, 0.2, 0.6, 0.8)])
    paths = []

    def panels(alias, noise, base_seed):
        found = [("D-base", load_base(state, alias, base_seed), state.cases[alias]["scaffold"])]
        for arm in ARMS:
            key = output_key(arm, alias, noise, base_seed)
            if not R._complete(state, "output", key):
                found.append((f"D-{arm} (failed)", None, None))
                continue
            unit = _entry_json(state, "output", key)
            with np.load(R._local(state, unit["file"])) as data:
                found.append((f"D-{arm}", data["image"], data["labels"]))
        return found

    for alias in ALIASES:
        case = state.cases[alias]
        point = figure_point(case)
        z = point[0]
        fig, axes = plt.subplots(3, len(pairs), figsize=(3.2 * len(pairs), 10), squeeze=False)
        for col, (noise, base_seed) in enumerate(pairs):
            for row, (name, image, labels) in enumerate(panels(alias, noise, base_seed)):
                ax = axes[row, col]
                ax.set_axis_off()
                if image is None:
                    ax.set_title(name, fontsize=9)
                    continue
                ax.imshow(_f_window(image[z], case["level"], window), cmap="gray", vmin=0, vmax=1)
                ax.imshow(np.asarray(labels[z]), cmap=colours, vmin=0, vmax=3, interpolation="nearest")
                if case["edit"][z].any():
                    ax.contour(case["edit"][z], levels=[0.5], colors="white", linewidths=0.5)
                tag = "" if is_primary(state.cfg, noise, base_seed) else " (descr.)"
                ax.set_title(f"{name} n{noise} b{base_seed}{tag}" if row else f"{name} b{base_seed}{tag}", fontsize=8)
        fig.suptitle(f"EXP-2026-020 {alias}: generated images and labels (yellow ID 1, blue ID 2, pink ID 3), white F; "
                     f"D-joint {result['decision']['decision']}", fontsize=10)
        fig.tight_layout()
        paths.append(_save_figure(state, fig, f"{alias}_outputs_generated"))
        plt.close(fig)
        decision_seeds = state.cfg["sampling"]["seeds"]
        fig, axes = plt.subplots(3 * len(decision_seeds), 3, figsize=(9, 2.6 * 3 * len(decision_seeds)), squeeze=False)
        for s_index, seed in enumerate(decision_seeds):
            for a_index, (name, image, labels) in enumerate(panels(alias, seed, seed)):
                row = s_index * 3 + a_index
                if image is None:
                    continue
                for col, (plane, label, title) in enumerate(zip(_planes(image, point), _planes(labels, point),
                                                                ("axial", "coronal", "sagittal"))):
                    ax = axes[row, col]
                    ax.imshow(_f_window(plane, case["level"], window), cmap="gray", vmin=0, vmax=1, aspect="auto")
                    ax.imshow(np.asarray(label), cmap=colours, vmin=0, vmax=3, interpolation="nearest", aspect="auto")
                    ax.set_title(f"{name} s{seed} {title}", fontsize=8)
                    ax.set_axis_off()
        fig.suptitle(f"EXP-2026-020 {alias}: three planes through {point} (generated)", fontsize=10)
        fig.tight_layout()
        paths.append(_save_figure(state, fig, f"{alias}_three_planes_generated"))
        plt.close(fig)
        patch = case["patch"]
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
        for ax, (name, image, labels) in zip(axes, (("PRE (real)", patch["pre"][0][z], None),
                                                    ("POST (real)", patch["post"][0][z], None),
                                                    ("expert labels on POST (real)", patch["post"][0][z],
                                                     np.asarray(patch["label"])[z]))):
            ax.imshow(_f_window(image, case["level"], window), cmap="gray", vmin=0, vmax=1)
            if labels is not None:
                ax.imshow(labels, cmap=colours, vmin=0, vmax=3, interpolation="nearest")
            ax.set_title(name, fontsize=9)
            ax.set_axis_off()
        fig.tight_layout()
        paths.append(_save_figure(state, fig, f"{alias}_references_real"))
        plt.close(fig)
    for path in paths:
        R._done(state, "figure", Path(path).stem, R._rel(state, path), "COMPLETE")
    return paths


# --------------------------------------------------------------------------------------- summary, publish ----

def report_text(summary, rows):
    """A short markdown report: the decision, the comparison with D-read, then one line per output (primary pairs and
    the descriptive ones, marked)."""
    decision = summary["decision"]
    scope = ("Capacity only: two TRAIN cases, an oracle scaffold and an oracle support S from the TRAIN post-op scan; "
             "synthetic images and labels (not ground truth). No generalization and no population CI.")
    lines = [f"# {summary['run_tag']}: {decision['decision']}", "", scope, ""]
    if decision.get("D-read"):
        comparison = decision.get("comparison") or {}
        lines += [f"- D-joint: {decision['D-joint']['decision']}", f"- D-read: {decision['D-read']['decision']}",
                  f"- comparison with D-read: {comparison.get('label')}", f"- flags: {decision.get('flags', [])}", ""]
    if summary.get("inputs"):
        lines += [f"Inputs: {summary['inputs']['status']}"] + [f"- {r}" for r in summary["inputs"]["reasons"]]
        lines += [f"- note: {n}" for n in summary["inputs"].get("notes", [])] + [""]
    if rows:
        lines += [("| case | arm | noise | base | role | outside F exact | MAE / base MAE | cavity guard | P1 ID3 Dice | "
                   "P1 image | N1 ID3 voxels |"), "|---|---|---|---|---|---|---|---|---|---|---|"]
        for row in rows:
            head = (f"| {row['alias']} | {row['arm']} | {row.get('noise_seed') or ''} | {row['base_seed']} | "
                    f"{'primary' if row.get('primary') else 'descriptive'} |")
            if not row.get("finite", True):
                lines.append(f"{head} non-finite | | | | | |")
                continue
            guard = row["base_guard"]
            ratio = None if not guard["base_mae_to_post"] else guard["mae_to_post"] / guard["base_mae_to_post"]
            labels = row.get("labels", {})
            image = row.get("image_at_components", {})
            negative = row.get("negative", {})
            lines.append(f"{head} {guard['outside_F_exact']} | {_short(ratio)} | {row['cavity_guard']['status']} | "
                         f"{_short(labels.get('id3_dice'))} | {image.get('pass', '')} | "
                         f"{negative.get('id3_voxels', '')} |")
    return "\n".join(lines) + "\n"


def summarize(state):
    """The run's status and decision (BLOCKED and INCONCLUSIVE included), written once per session with a short
    markdown report."""
    lock = _entry_json(state, "lock", "geometry") if R._complete(state, "lock", "geometry") else None
    rows = []
    if state.blocked:
        decision = KM.run_reading([], blocked=state.blocked)
    elif lock is not None and lock["inputs"]["status"] != "READY":
        decision = KM.run_reading([], inconclusive="; ".join(lock["inputs"]["reasons"]))
    elif state.summary is not None:
        decision, rows = state.summary["decision"], state.summary["rows"]
    elif R._complete(state, "decision", "capacity"):
        entry = state.completed[("decision", "capacity")]
        decision = json.loads(R._local(state, entry["path"]).read_text(encoding="utf-8"))
        rows = json.loads(R._local(state, entry["scores"]).read_text(encoding="utf-8"))
    else:
        decision = {"decision": "INCOMPLETE", "note": "phase CAPACITY has not finished"}
    summary = {"run_tag": state.run_tag, "session": state.session, "decision": decision,
               "inputs": None if lock is None else lock["inputs"], "timings": state.timings,
               "hardware": state.hardware, "batch": state.batch, "tags": list(TAGS)}
    path = R._write_json(state, R._unique(state, f"summary_session{state.session}.json"), summary)
    report = state.output / R._unique(state, f"report_session{state.session}.md")
    report.write_text(report_text(summary, rows), encoding="utf-8")
    R._publish(state, [path, report])
    comparison = (decision.get("comparison") or {}).get("label")
    state.say(f"{state.run_tag}: {decision['decision']}" + (f"; comparison with D-read {comparison}" if comparison else "")
              + (f"; flags {decision['flags']}" if decision.get("flags") else ""))
    for name in ("D-joint", "D-read"):
        part = decision.get(name) or {}
        if "guards_pass" in part:
            state.say(f"  {name}: {part['decision']}; guards {part['guards_pass']}, P1 labels "
                      f"{part['positive_label_pass']}, P1 image {part['positive_image_pass']}, N1 {part['negative_pass']}")
    return summary


def show(state, references=False):
    """Show the generated-only figures in the notebook; the real-scan reference figures only with ``references``."""
    from IPython.display import Image, display

    shown = []
    for (kind, key), entry in sorted(state.completed.items()):
        if kind != "figure" or entry["status"] != "COMPLETE":
            continue
        if "references_real" in key and not references:
            continue
        display(Image(filename=str(R._local(state, entry["path"]))))
        shown.append(entry["path"])
    return shown


def publish_pending(state):
    """Write the SHA-256 manifest of every run file, then sync and confirm everything on Drive (server MD5)."""
    files = sorted(p for p in state.output.rglob("*") if p.is_file() and ".partial" not in p.name
                   and not p.name.startswith("manifest_"))
    manifest = {R._rel(state, p): file_sha256(p) for p in files}
    path = R._write_json(state, R._unique(state, f"manifest_session{state.session}.json"), manifest)
    R._publish(state, [path])
    confirmed = state.drive.confirm()
    state.say("Every file confirmed by the Drive server" if confirmed else
              "Not every file is on Drive yet: run this cell again before closing the session")
    return {"confirmed": bool(confirmed), "files": len(manifest) + 1}
