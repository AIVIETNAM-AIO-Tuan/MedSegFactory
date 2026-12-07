"""Colab launcher of EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2 (card §7-§16): P0-P3, P5 and the report.

P0 binds the parent I12 step-500 run, K1, the private bundle, the 24 frozen TRAIN sources, the z-TV
run (only for its PRE-only sigma) and locks the confirmation cohort before any model output; it then
loads the models once and runs the technical checks on the real model. P1 is the one-step factorial
and condition screen on <= 16 fixed slices per pilot; P2/P3 are full-slab trajectories at seed 11.
P4 (bounded training diagnostics) lives in ``generator_diagnosis_r2_p4``. P5 freezes at most one pair
from the seed-11 rows, then opens seeds 22/33, the PRE-only bridge and the confirmation cases.

Every ORACLE / POST_VALID / TRAIN_OBSERVED row uses post-operative information: a TRAIN diagnostic,
never a PRE-only result (``track`` says which). Outputs go to
``RHUH-GBM/synthesis/EXP-2026-014/generator_diagnosis_r2/<RUN_TAG>``: each finished unit is written
locally first, then appended to ``completed.jsonl`` and uploaded by group; a Drive failure keeps a
pending list and never reruns GPU work. ``resume=True`` reloads the completed units of the same
identity (config, code, parent, K1, bundle, sources) and continues; another identity needs a new RUN_TAG.
"""
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

from . import generator_diagnosis_r2_decision as DE
from . import generator_diagnosis_r2_plan as PL
from . import generator_diagnosis_r2_regions as RR
from . import generator_diagnostics_launch as L1
from . import generator_diagnostics_regions as GR
from . import scaffold_conditioning as SC
from . import text3d_review as R

VERSION = PL.VERSION
PHASES = ("P0", "P1", "P2", "P3", "P4", "P5", "P6")
R1_REGIONS = {"regions": {"near_mm": GR.NEAR_MM, "cell": 8}}
OWN_CODE = ("generator_diagnosis_r2_launch.py", "generator_diagnosis_r2_p4.py", "generator_diagnosis_r2_plan.py",
            "generator_diagnosis_r2_gpu.py", "generator_diagnosis_r2_learning.py",
            "generator_diagnosis_r2_sampler.py", "generator_diagnosis_r2_regions.py",
            "generator_diagnosis_r2_metrics.py", "generator_diagnosis_r2_decision.py",
            "generator_diagnosis_r2_report.py", "e_series.py", "overfit.py")
CODE = tuple(dict.fromkeys(OWN_CODE + L1.CODE))
BEYOND_FLOOR = ("DETECTABLE_NOT_SUFFICIENT", "SMOOTHING_OR_TRADEOFF", "GUARD_FAILED", "MATERIAL_RESCUE",
                "MATERIAL_RESCUE_SCREEN_ONLY", "MATERIAL_RESCUE_GUARD_UNASSESSED",
                "MATERIAL_RESCUE_GUARD_UNASSESSED_SCREEN_ONLY")


# ------------------------------------------------------------------------------------------------ state ----

class R2Run:
    """Run state shared by the notebook cells; holds no secret and prints no patient identifier."""

    def __init__(self, **values):
        self.status = {phase: {} for phase in PHASES}
        self.units, self.p1, self.locks, self.arms = {}, {}, {}, {}
        self.index, self.planes, self.ref_planes, self.figures, self.timings = {}, {}, {}, {}, {}
        self.cache, self.blocked, self.resident, self.models, self.unet = {}, None, None, None, None
        self.session, self.resumed, self.drive, self.p5 = 1, False, None, None
        self.__dict__.update(values)

    def __repr__(self):
        return (f"R2Run(run_tag={self.run_tag!r}, pilots={list(self.pilots)}, units={len(self.units)}, "
                f"blocked={self.blocked!r})")

    def publish(self, paths=None):
        if self.drive is None:
            return {"uploaded": 0, "kept": 0, "failed": {}}
        status = self.drive.sync(paths=paths)
        self.say(f"Drive: {status['uploaded']} uploaded, {status['kept']} kept, {len(status['failed'])} pending")
        return status


def _rel(state, path):
    return Path(path).resolve().relative_to(state.output).as_posix()


def _unique(state, path):
    """A new file name, so that no earlier file is ever replaced locally or on Drive.

    Session ``n > 1`` of a resumed run adds ``_s<n>`` (Drive may hold the names of earlier sessions
    that this VM never downloaded); a name already used in this session gets ``_attempt<k>``.
    """
    path = Path(path)
    suffix = "".join(path.suffixes)
    stem = path.name[:-len(suffix)] if suffix else path.name
    if state.session > 1:
        stem += f"_s{state.session}"
    candidate, number = path.with_name(stem + suffix), 1
    while candidate.exists():
        number += 1
        candidate = path.with_name(f"{stem}_attempt{number}{suffix}")
    return candidate


def _write_json(state, relative, value):
    return L1._json(_unique(state, state.output / relative), value)


def _write_csv(state, relative, rows):
    return L1._csv(_unique(state, state.output / relative), rows)


def _done(state, kind, key, path, status):
    """Append one completion line after its file exists (the completion manifest of card §15)."""
    line = json.dumps({"kind": kind, "key": key, "path": _rel(state, path), "status": status}, allow_nan=False)
    manifest = state.output / "completed.jsonl"
    with manifest.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(line + "\n")
    return manifest


def _failure(state, name, error):
    path = _unique(state, state.output / "failures" / f"{name}.txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(traceback.format_exception(type(error), error, error.__traceback__)), encoding="utf-8")
    return path


def _oom(error):
    return "OutOfMemory" in type(error).__name__ or "out of memory" in str(error).lower()


def track_label(unit):
    """PRE_ONLY_TRACK only without any post-operative input; otherwise the oracle inputs by name."""
    oracle = []
    if unit["init"] != "FILL":
        oracle.append("ORACLE_INIT")
    if unit["anchor"] == "POST_VALID":
        oracle.append("POST_CONTEXT")
    if unit["condition"] == "TRAIN_OBSERVED":
        oracle.append("TRAIN_OBSERVED_SDF")
    if unit.get("tv") == "ON" and unit.get("tv_support") == "R_TRAIN_ORACLE":
        oracle.append("R_TRAIN_TV_SUPPORT")
    return "TRAIN_DIAGNOSTIC_ORACLE:" + "+".join(oracle) if oracle else "PRE_ONLY_TRACK"


# ------------------------------------------------------------------------------------------- resume/IO ----

STABLE_REFERENCE = ("status", "run_tag", "identity_sha256", "git_sha", "sigma", "support")


def _stable(reference):
    """Fields that identify an optional reference run; error text (which may change per session) stays out."""
    return {key: reference[key] for key in STABLE_REFERENCE if key in reference}


def _identity(state, parent_identity, training, bundle_sha256, tv_status, r1_status):
    from .text3d_gpu_launch import _sha

    repo = state.repo
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    identity = {"version": VERSION, "config": state.cfg, "run_tag": state.run_tag,
                "parent": {"run_tag": state.cfg["parent"]["run_tag"],
                           "identity_sha256": parent_identity["identity_sha256"],
                           "checkpoint_sha256": training["checkpoints"]["500"]["sha256"],
                           "training_record_sha256": R._json_hash(training)},
                "k1": {"sha256": state.k1["sha256"], "lineage_sha256": state.k1["lineage_sha256"],
                       "role": "architecture dependency of the strict I12 load and the P4-A K1-converted control"},
                "bundle_sha256": bundle_sha256, "source_exports": parent_identity["source_exports"],
                "tv_reference": _stable(tv_status), "r1_reference": _stable(r1_status),
                "code_sha256": {"rhuh_synthesis/" + name: _sha(repo / "rhuh_synthesis" / name) for name in CODE
                                if (repo / "rhuh_synthesis" / name).is_file()},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "scope": "TRAIN diagnostic with bounded updates; not a production model or a PRE-only result"}
    identity["identity_sha256"] = R._json_hash(identity)
    return identity


def _local_or_fetch(state, relative):
    path = state.output / relative
    if path.is_file():
        return path
    return state.drive.fetch(relative)


def _resume(state, identity):
    """Reload every completed unit/lock/arm of the same identity; anything else stops the resume."""
    saved = json.loads(_local_or_fetch(state, "identity.json").read_text(encoding="utf-8"))
    if saved.get("identity_sha256") != identity["identity_sha256"]:
        keys = sorted(key for key in set(saved) | set(identity)
                      if key != "identity_sha256" and saved.get(key) != identity.get(key))
        raise ValueError("Resume refused: the identity differs in " + ", ".join(keys) + ". If only tv_reference or "
                         "r1_reference differs, a Drive read of that optional run failed in this session: rerun the "
                         "cell; any other difference (config, code, parent, sources) needs a new RUN_TAG")
    manifest = state.output / "completed.jsonl"
    if not manifest.is_file():
        try:
            manifest = state.drive.fetch("completed.jsonl")
        except (OSError, ValueError, FileNotFoundError):
            return 0
    count = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        value = json.loads(_local_or_fetch(state, entry["path"]).read_text(encoding="utf-8"))
        kind, key = entry["kind"], entry["key"]
        if kind == "unit":
            _remember_unit(state, value)
        elif kind == "p1":
            state.p1[key] = value
        elif kind == "lock":
            state.locks[key] = value
        elif kind == "arm":
            state.arms[key] = value
        elif kind == "phase":
            state.status[value["phase"]].update(value["status"])
        count += 1
    state.say(f"Resume: {count} completed records reloaded ({len(state.units)} trajectories, "
              f"{len(state.p1)} P1 conditions, locks {sorted(state.locks)})")
    return count


def _session(state):
    """Append this session (hardware, environment) to ``sessions.jsonl`` and number it (``state.session``).

    A resumed run first downloads the earlier sessions' log so that the number, and every ``_s<n>`` file
    name of this session, is new; a resumed session is never number 1.
    """
    path = state.output / "sessions.jsonl"
    if state.resumed and not path.is_file() and state.drive is not None:
        try:
            state.drive.fetch("sessions.jsonl")
        except (OSError, ValueError, FileNotFoundError):
            pass
    previous = (sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
                if path.is_file() else 0)
    state.session = max(previous + 1, 2 if state.resumed else 1)
    line = {"session": state.session, "started_unix": time.time(), "hardware": state.hardware,
            "environment": state.environment, "resume": state.resumed}
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(R._safe(line), ensure_ascii=False, allow_nan=False) + "\n")
    return path


def _phase_done(state, phase, status):
    state.status[phase].update(status)
    path = _write_json(state, f"status/{phase}.json", {"phase": phase, "status": status})
    _done(state, "phase", phase, path, "COMPLETE")
    return path


# ------------------------------------------------------------------------------------------------ cases ----

def _source_arrays(state, alias):
    return L1.load_source(state.sources[alias], alias, state.source_exports[alias]["npz_sha256"])


def _flag_of(state, alias):
    if alias not in state.cache.setdefault("flags", {}):
        with np.load(state.sources[alias], allow_pickle=False) as archive:
            state.cache["flags"][alias] = int(SC.train_flag(archive["label"]))
    return state.cache["flags"][alias]


def _r1_case(state, alias, arrays, *, family_folder=None):
    """r1 ``build_case`` with the parent's +10 mm superior command of this case's flag and its anchor."""
    case_cfg = PL.case_config(state.parent_cfg, alias, _flag_of(state, alias))
    anchor = state.anchors[alias]
    case = L1.build_case(alias, arrays, source_sha256=state.source_exports[alias]["npz_sha256"],
                         parent_cfg=case_cfg, cfg=R1_REGIONS, anchor=anchor, family_folder=family_folder)
    case.anchor, case.case_cfg = anchor, case_cfg
    return case


def build_case(state, alias, arrays, *, family_folder=None):
    """r1 case plus the r2 regions (C, G_O, bands, F_small, P1 slices) and the fixed axial figure levels."""
    from . import generator_diagnosis_r2_gpu as G2

    case = _r1_case(state, alias, arrays, family_folder=family_folder)
    G2.case_regions(case, state.cfg)
    case.levels_z = PL.axial_levels(case, state.cfg["figures"]["axial_level_quantiles"])
    return case


def _eligibility(state, alias):
    """Input-only eligibility of one confirmation candidate (geometry, TRAIN_OBSERVED, C size); no model.

    Only the r1 case is built (the rule of card §4.2); the case is discarded afterwards.
    """
    try:
        case = _r1_case(state, alias, _source_arrays(state, alias))
        return RR.eligibility(case, state.cfg["regions"]["cell"])
    except (OSError, ValueError, KeyError, IndexError) as error:
        return False, f"build_failed:{type(error).__name__}", {"error": str(error)[:300]}


def _attach_gpu_inputs(state, case):
    """Sampler engine and the r2 latents/frames (zF, zP, zS, V0, Q0...) of one built case."""
    from . import generator_diagnosis_r2_gpu as G2
    from .text3d_image_only_run import ImageSampler

    batch = state.cfg["defaults"]["batch"]
    case.engine = ImageSampler(case.family, case.arrays, vae=state.models["vae"],
                               encode_text=state.models["encode_text"], batch=batch)
    G2.case_latents(case, state.models["vae"], batch)
    return case


def case_record(state, case):
    """Everything P0 knows about one case before any trajectory (no arrays, no identifiers)."""
    from . import generator_diagnosis_r2_gpu as G2

    record = L1.case_record(case) if hasattr(case, "exposure_summary") else {"case": case.alias}
    record.update(r2=G2.region_summary(case), p1_slices_global_z=[int(z) for z in case.r2.p1_slices],
                  axial_levels_global_z=case.levels_z, figure_centres_zyx=case.centres,
                  figure_rule="PRE-core centroid planes plus axial levels at PRE-core z quantiles, fixed before output")
    record.pop("replay_variability", None)
    record.pop("parent_units", None)
    return record


R2_REGION_LABELS = {"C": 1, "G_O": 2, "F_O": 3, "outside_F": 4}


def _region_nifti(state, case, folder):
    """r2 ROI labels (C=1, G_O=2, F_O=3, outside_F=4; 0 = not scored) and F_small, in the PRE frame."""
    labels = np.zeros(case.family.core.shape, np.uint8)
    r2 = case.r2.regions
    for name, value in sorted(R2_REGION_LABELS.items(), key=lambda item: -item[1]):
        labels[r2[name]] = value
    files = L1._nifti(_unique(state, folder / "r2_regions.nii.gz"), labels, case.family.frame_affine, kind="label")
    files += L1._nifti(_unique(state, folder / "F_small.nii.gz"), case.r2.F_small, case.family.frame_affine,
                       kind="label")
    return files


# ---------------------------------------------------------------------------------------------- prepare ----

def _bind_tv(state, get_tv, tv_local, parent_identity, training):
    """z-TV run: same parent and checkpoint; returns its PRE-only sigma and the locked TV recipe."""
    from .text3d_image_only_tv_launch import _parent_file, load_tv_config
    from .text3d_image_only_tv_review import _calibration

    read = lambda name: json.loads(_parent_file(tv_local, name, get_tv).read_text(encoding="utf-8"))
    bound = L1.bind_tv(read, state.parent_cfg, parent_identity, training)
    tv_cfg, tv_identity = read("tv_config.json"), read("identity.json")
    if tv_cfg != load_tv_config(state.repo):
        raise ValueError("z-TV run recipe differs from the locked EXP-2026-014-A1-IMAGE-ONLY-TV config")
    for name in ("calibration/scale.json", "calibration/sources.json"):
        _parent_file(tv_local, name, get_tv)
    scale = _calibration(tv_local, tv_cfg, tv_identity, bound["report"])
    return {"status": "AVAILABLE", "run_tag": state.cfg["parent"]["tv_run_tag"],
            "identity_sha256": bound["identity_sha256"], "sigma": [float(v) for v in scale["sigma"]],
            "tv_config": tv_cfg, "support": state.cfg["p3"]["tv_support"],
            "reading": "sigma from the 24 TRAIN PRE-only calibration of the z-TV run; nothing refitted"}


def _bind_r1(state, get_r1, r1_local):
    """r1 diagnostic run: provenance only (r2 replays every paired baseline inside this run)."""
    from .text3d_image_only_tv_launch import _parent_file

    identity = json.loads(_parent_file(r1_local, "identity.json", get_r1).read_text(encoding="utf-8"))
    return {"status": "AVAILABLE", "run_tag": state.cfg["parent"]["r1_run_tag"],
            "identity_sha256": identity.get("identity_sha256"), "git_sha": identity.get("git_sha"),
            "use": "provenance only; no r1 number is reused as a paired r2 baseline"}


def prepare_diagnosis_r2(*, api, dataset_root, bundle_path, run_tag, repo_root=".", resume=False,
                         parent_local_root="/content/text3d_image_only",
                         tv_local_root="/content/text3d_image_only_tv",
                         r1_local_root="/content/generator_diagnostics",
                         local_root="/content/generator_diagnosis_r2", load_models=True, say=print):
    """P0: bind every input, lock the confirmation cohort, build the pilots, load the models, check them.

    ``resume=True`` continues ``run_tag`` (same identity only). ``load_models=False`` stops after the
    CPU part (no model, no P0 model checks).
    """
    from .drive_api import DriveInventory, DriveRun
    from .text3d_gpu_data import load_bundle
    from .text3d_gpu_launch import _sha, check_k1, gpu_information, validate_run_tag
    from .text3d_image_only_tv_launch import _parent, _parent_file
    from .text3d_probe import load_config, training_sources

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    began = time.perf_counter()
    repo, dataset = Path(repo_root).resolve(), Path(dataset_root).resolve()
    cfg = PL.load_config(repo)
    validate_run_tag(run_tag)
    parent_tag, tv_tag, r1_tag = (cfg["parent"][key] for key in ("run_tag", "tv_run_tag", "r1_run_tag"))
    output = Path(local_root).resolve() / run_tag
    parent_local = Path(parent_local_root).resolve() / parent_tag
    k1_local = Path(parent_local_root).resolve() / "K1_read_only"
    tv_local = Path(tv_local_root).resolve() / tv_tag
    r1_local = Path(r1_local_root).resolve() / r1_tag
    for other in (parent_local, k1_local, tv_local, r1_local):
        if output == other or output.is_relative_to(other) or other.is_relative_to(output):
            raise ValueError("R2 output must be separate from the parent/K1/z-TV/r1 folders")
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("RUN_TAG already has results; keep them, choose a new RUN_TAG or pass resume=True")
    hardware = gpu_information() if load_models else {"device": "NOT_REQUESTED_CPU_ONLY"}
    inventory = DriveInventory(api)
    drives = {}

    def lazy(key, names, local):
        def get():
            if key not in drives:
                drives[key] = DriveRun.open(api, ("RHUH-GBM", "synthesis"), names, local,
                                            expect_in_base=("EXP-2026-001",), inventory=inventory)
            return drives[key]
        return get

    say(f"P0: binding parent {parent_tag} (config, identity, 500-update record, step-500 checkpoint hash)")
    get_parent = lazy("parent", (*cfg["parent"]["drive_run"], parent_tag), parent_local)
    parent_cfg, parent_identity, training, weights = _parent(parent_local, get_parent, repo)
    recipe = PL.parent_bindings(cfg, parent_cfg, training)
    bundle = load_bundle(bundle_path)
    if bundle.sha256 != cfg["parent"]["bundle_sha256"] or parent_identity["bundle_sha256"] != bundle.sha256:
        raise ValueError("Private bundle differs from the registered/parent bundle SHA256")
    sources = training_sources(dataset, load_config(repo))
    if (len(sources) != cfg["cohort"]["train_cases"] or set(sources) != set(bundle.metadata["source_exports"])
            or parent_identity["source_exports"] != bundle.metadata["source_exports"]
            or not set(cfg["pilots"]) <= set(sources)):
        raise ValueError("Parent I12, private bundle and frozen 24-case TRAIN cohort differ")
    for alias, path in sources.items():
        if not path.is_file() or _sha(path) != parent_identity["source_exports"][alias]["npz_sha256"]:
            raise ValueError(f"{alias}: TRAIN source differs from the parent I12 run")
    get_k1 = lazy("k1", (*cfg["parent"]["k1_drive_run"], parent_cfg["model"]["k1_tag"]), k1_local)
    k1_record = check_k1(json.loads(_parent_file(k1_local, "record.json", get_k1).read_text(encoding="utf-8")),
                         parent_cfg, bundle.metadata, dataset_root=dataset, repo_root=repo)
    k1_path = _parent_file(k1_local, k1_record["weights"]["file"], get_k1)
    k1 = {"path": k1_path, "sha256": k1_record["weights"]["sha256"], "lineage_sha256": k1_record["lineage_sha256"]}
    if (k1["sha256"] != parent_identity["k1_sha256"] or k1["lineage_sha256"] != parent_identity["k1_lineage_sha256"]
            or _sha(k1_path) != k1["sha256"]):
        raise ValueError("K1 lineage differs from the parent I12 run")
    drive = DriveRun.open(api, ("RHUH-GBM", "synthesis"), (*cfg["output"]["drive_run"], run_tag), output,
                          expect_in_base=("EXP-2026-001",), create=not resume, inventory=inventory)
    output.mkdir(parents=True, exist_ok=True)
    state = R2Run(cfg=cfg, parent_cfg=parent_cfg, run_tag=run_tag, output=output, drive=drive, say=say, repo=repo,
                  dataset=dataset, hardware=hardware, environment=L1._environment(), training=training,
                  weights=Path(weights), k1=k1, k1_record=k1_record, recipe=recipe, sources=sources,
                  source_exports=parent_identity["source_exports"], anchors=bundle.anchors["cases"],
                  pilots=list(cfg["pilots"]), cases={}, resumed=bool(resume), parent_identity=parent_identity)
    tv_status = {"status": "UNAVAILABLE"}
    try:
        state.tv = _bind_tv(state, lazy("tv", (*cfg["parent"]["tv_drive_run"], tv_tag), tv_local), tv_local,
                            parent_identity, training)
        tv_status = {key: state.tv[key] for key in ("status", "run_tag", "identity_sha256", "sigma", "support")}
    except (OSError, ValueError, KeyError, FileNotFoundError) as error:
        state.tv = {"status": "UNAVAILABLE", "reason": f"{type(error).__name__}: {error}"[:300]}
        tv_status = dict(state.tv)
        say("z-TV run unavailable: P3-TV units will be NA (" + state.tv["reason"] + ")")
    try:
        r1_status = _bind_r1(state, lazy("r1", (*cfg["parent"]["r1_drive_run"], r1_tag), r1_local), r1_local)
    except (OSError, ValueError, KeyError, FileNotFoundError) as error:
        r1_status = {"status": "UNAVAILABLE", "reason": f"{type(error).__name__}: {error}"[:300],
                     "use": "provenance only"}
    state.identity = _identity(state, parent_identity, training, bundle.sha256, tv_status, r1_status)
    if resume:
        _resume(state, state.identity)
        files = []
    else:
        files = [L1._json(output / "config.json", cfg), L1._json(output / "identity.json", state.identity),
                 L1._json(output / "parent_reference.json", {"identity": parent_identity, "training": training,
                                                             "recipe_checks": recipe, "tv": tv_status,
                                                             "r1": r1_status})]
    files.append(_session(state))
    state.publish(files)
    say(f"Session {state.session} of {run_tag}" + (" (resumed: completed records kept, never recomputed)"
                                                   if resume else ""))
    say("P0: replaying K1 (20000) and I12 (first 10000) slice draws on the CPU")
    statuses, k1_items, i12_items, ret = L1.exposure_tables(sources, parent_cfg["geometry"], k1_record, training)
    state.exposure = statuses
    _lock_cohort(state)
    fetch_parent = lambda relative: _parent_file(parent_local, relative, get_parent)
    from . import generator_diagnostics_parent as PA

    for alias in state.pilots:
        say(f"P0 {alias}: family (20 named scenarios), r2 regions, P1 slices, F_small, TRAIN_OBSERVED SDF")
        folder = Path("generation/I12") / alias
        for name in PA.FAMILY_FILES:
            fetch_parent(folder / name)
        case = build_case(state, alias, _source_arrays(state, alias), family_folder=parent_local / folder)
        L1.attach_exposure(case, statuses, k1_items, i12_items, ret)
        state.cases[alias] = case
    if "P0_cpu" not in state.locks:
        files = []
        for alias, case in state.cases.items():
            base = output / "p0" / alias
            files.append(L1._json(_unique(state, base / "case.json"), case_record(state, case)))
            files += _region_nifti(state, case, base)
        path = _write_json(state, "p0/cpu_lock.json", {"pilots": state.pilots, "cases": {
            alias: {"p1_slices": [int(z) for z in case.r2.p1_slices], "axial_levels": case.levels_z,
                    "family_sha256": case.family.sha256()} for alias, case in state.cases.items()}})
        _done(state, "lock", "P0_cpu", path, "LOCKED")
        state.locks["P0_cpu"] = json.loads(path.read_text(encoding="utf-8"))
        state.publish(files + [path, output / "completed.jsonl"])
    else:
        for alias, case in state.cases.items():
            if [int(z) for z in case.r2.p1_slices] != state.locks["P0_cpu"]["cases"][alias]["p1_slices"]:
                raise ValueError(f"{alias}: rebuilt P1 slices differ from the locked ones")
    state.timings["P0_cpu"] = time.perf_counter() - began
    if load_models:
        load_models_r2(state)
        run_p0_checks(state)
    return state


def _lock_cohort(state):
    """Confirmation cohort (card §4.2), locked and published before any P1 output; reused on resume."""
    cfg = state.cfg
    if "cohort" in state.locks:
        state.cohort = state.locks["cohort"]
        return state.cohort
    aliases = sorted(state.sources)
    flags = {alias: _flag_of(state, alias) for alias in aliases}
    state.say("P0: locking the confirmation cohort (PLACED, input-only eligibility, salted hash)")
    record = RR.confirmation_cohort(aliases, state.anchors, flags, lambda alias: _eligibility(state, alias),
                                    pilots=cfg["pilots"], salt=cfg["cohort"]["salt"],
                                    per_group=cfg["cohort"]["per_group"], total=cfg["cohort"]["total"],
                                    minimum=cfg["cohort"]["minimum"])
    record["flags"] = flags
    record["flag_counts"] = {"rET+": sum(flags.values()), "rET-": len(flags) - sum(flags.values())}
    record["placed_non_pilot"] = sorted(a for a in aliases if a not in cfg["pilots"]
                                        and state.anchors.get(a, {}).get("status") == "PLACED")
    record["eligibility_scope"] = "input metadata and geometry only; no model output of these cases was opened"
    path = _write_json(state, "p0/cohort.json", record)
    _done(state, "lock", "cohort", path, record["status"])
    state.locks["cohort"] = record
    state.cohort = record
    state.publish([path, state.output / "completed.jsonl"])
    state.say(f"Cohort: {record['n_confirmation']} confirmation ({record['groups']}), "
              f"{record['n_adaptation']} adaptation; status {record['status']}")
    return record


# ------------------------------------------------------------------------------------------- models/P0 ----

def load_models_r2(state):
    """VAE/CLIP/schedulers once and the K1-built image-only UNet with the strict I12 step-500 load (fp32 eval)."""
    import torch

    from . import scaffold_conditioning_experiment as X
    from .e_series import state_dict_sha256
    from .text3d_gpu_launch import _sha, load_gpu_models
    from .text3d_image_only_model import convert_image_only

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    began = time.perf_counter()
    state.say(f"GPU: {state.hardware['device']}; loading VAE/CLIP and the saved I12 step-500 UNet")
    make_unet4, models = load_gpu_models(state.parent_cfg, state.k1_record, state.k1["path"], say=state.say)
    device = next(models["vae"].parameters()).device
    unet = X.build_unet(make_unet4, state.k1["path"], state.k1["sha256"], 12, device=device).float()
    conversion = convert_image_only(unet)
    # the parent's trainable set: AdamW took every tensor with requires_grad after build + conversion
    state.train_flags = {name: bool(p.requires_grad) for name, p in unet.named_parameters()}
    checkpoint = state.training["checkpoints"]["500"]
    if _sha(state.weights) != checkpoint["sha256"]:
        raise ValueError("I12 step-500 weights differ from their recorded SHA256")
    unet.load_state_dict(torch.load(state.weights, map_location="cpu", weights_only=True), strict=True)
    unet.eval().requires_grad_(False)
    dtypes = sorted({str(parameter.dtype) for parameter in unet.parameters()})
    state_sha = state_dict_sha256(unet)
    state.models, state.unet, state.make_unet4, state.resident = models, unet, make_unet4, "I12"
    state.text = None
    state.model_record = {
        "conversion": conversion, "dtypes": dtypes, "checkpoint_sha256": checkpoint["sha256"], "strict_load": True,
        "loaded_state_sha256": state_sha, "recorded_state_sha256": checkpoint.get("state_sha256"),
        "loaded_state_matches_record": (state_sha == checkpoint.get("state_sha256")
                                        if checkpoint.get("state_sha256") else None),
        "in_channels": int(unet.config.in_channels), "out_channels": int(unet.config.out_channels),
        "eval": not unet.training, "requires_grad_now": any(p.requires_grad for p in unet.parameters()),
        "parent_trainable_tensors": sum(state.train_flags.values()),
        "parent_trainable_parameters": int(sum(p.numel() for n, p in unet.named_parameters()
                                               if state.train_flags[n])),
        "scheduler": type(models["scheduler"]).__name__, "noise_scheduler": type(models["noise_scheduler"]).__name__,
        "device": state.hardware.get("device"), "seconds": time.perf_counter() - began}
    state.publish([_write_json(state, "p0/models.json", state.model_record)])
    state.say(f"Models ready in {state.model_record['seconds']:.0f}s; UNet {dtypes}, eval, no gradients")
    return state


def ensure_weights(state, name, *, force=False):
    """Make ``name`` (I12 or a P4 endpoint arm) the resident UNet weights; strict load, hash checked."""
    import torch

    from .text3d_gpu_launch import _sha

    if state.resident == name and not force:
        return
    if name == "I12":
        path, sha = state.weights, state.training["checkpoints"]["500"]["sha256"]
    else:
        arm = state.arms.get(name)
        if not arm or arm.get("status") != "COMPLETE":
            raise RuntimeError(f"P4 arm {name} has no completed endpoint weights")
        weights = arm["weights"]
        local = Path(weights.get("local") or "")
        if weights.get("local") and local.is_file():
            path = local
        elif weights.get("relative"):
            path = Path(_local_or_fetch(state, weights["relative"]))
        else:
            raise RuntimeError(f"P4 arm {name}: its endpoint weights stayed on an earlier VM (not uploaded)")
        sha = weights["sha256"]
    if _sha(path) != sha:
        raise ValueError(f"{name} weights differ from their recorded SHA256")
    state.unet.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    state.unet.eval().requires_grad_(False)
    state.resident = name


def _require(state, *, models=True, p0=True):
    if models and (state.unet is None or state.models is None):
        raise RuntimeError("Models are not loaded: run prepare_diagnosis_r2(..., load_models=True) first")
    if p0 and state.status["P0"].get("pass") is not True:
        raise RuntimeError("P0 did not pass in this session: later phases are blocked (card §7.3); see p0/")
    if state.blocked:
        raise RuntimeError(f"Run blocked: {state.blocked}")


def run_p0_checks(state):
    """P0 on the real model each session (card §7.2-7.3): schedules, known noise, parity, anchors, replay."""
    import torch

    from . import generator_diagnosis_r2_gpu as G2
    from . import generator_diagnosis_r2_report as REP
    from . import generator_diagnosis_r2_sampler as SR
    from .pilot import release_maps_during_forward

    cfg, d, tol = state.cfg, state.cfg["defaults"], state.cfg["tolerances"]
    ddim, ddpm = state.models["scheduler"], state.models["noise_scheduler"]
    schedules = {}
    for steps, t in ((d["num_inference_steps"], d["t_start"]), *((d["num_inference_steps"], v) for v in
                                                                  cfg["p3"]["t_starts"]),
                     (cfg["p3"]["schedule_steps"], d["t_start"])):
        try:
            executed = SR.executed(ddim, steps, t)
            schedules[f"{steps}@{t}"] = {"status": "OK", "suffix_steps": len(executed), "timesteps": executed}
        except ValueError as error:
            schedules[f"{steps}@{t}"] = {"status": "MISSING", "reason": str(error)}
    default = schedules[f"{d['num_inference_steps']}@{d['t_start']}"]
    alphas_equal = bool(torch.equal(torch.as_tensor(ddim.alphas_cumprod, dtype=torch.float64),
                                    torch.as_tensor(ddpm.alphas_cumprod, dtype=torch.float64)))
    model = state.model_record
    global_checks = {
        "default_suffix_steps": default.get("suffix_steps"),
        "default_suffix_matches": default.get("suffix_steps") == d["expected_suffix_steps"],
        "alphas_ddim_equal_ddpm": alphas_equal,
        "prediction_type": ddim.config.prediction_type, "prediction_epsilon": ddim.config.prediction_type == "epsilon",
        "train_timesteps": int(ddpm.config.num_train_timesteps),
        "train_timesteps_1000": int(ddpm.config.num_train_timesteps) == 1000,
        "fp32": model["dtypes"] == ["torch.float32"], "channels_12_in_4_out":
            model["in_channels"] == 12 and model["out_channels"] == 4,
        "loaded_state_matches_record": model["loaded_state_matches_record"] is not False,
        "conversion_zero_jca": model["conversion"].get("conversion") == "verified_attn3_zero_residual"}
    passed = all(value for key, value in global_checks.items() if isinstance(value, bool))
    files, per_case = [], {}
    with release_maps_during_forward(state.unet):
        for alias in state.pilots:
            case = state.cases[alias]
            state.say(f"P0 {alias}: VAE latents/frames, pairing, known noise, direct-vs-sampler parity, anchors")
            _attach_gpu_inputs(state, case)
            if state.text is None:
                state.text = case.engine.text
            pairing = G2.pairing_record(case)
            timesteps = sorted({d["t_start"], *cfg["p3"]["t_starts"], *cfg["p1"]["timesteps"]})
            noise = [G2.known_noise(case.r2.zP, ddpm.alphas_cumprod, t, s, tol["known_noise_relative_l2"])
                     for t in timesteps for s in cfg["seeds"]["all"]]
            parity = G2.parity_checks(case, state.unet, ddim, d, tol)
            common = {"init": "FILL", "anchor": "PRE", "seed": d["seed"], "rho": d["rho"], "t_start": d["t_start"],
                      "steps": d["num_inference_steps"], "guidance": 1.0, "batch": d["batch"], "sdf": case.train_sdf,
                      "flag": case.train_flag}
            first, _, _ = G2.first_step(case, state.unet, ddim, **common)
            second, _, _ = G2.first_step(case, state.unet, ddim, **common)
            replay = {"epsilon_max_abs": float((first["epsilon"] - second["epsilon"]).abs().max()),
                      "bitwise_equal": bool(torch.equal(first["epsilon"], second["epsilon"])),
                      "reading": "two one-step replays, same input/seed/dtype; the trajectory floor comes from P2"}
            parts = {"pairing": bool(pairing["pass"]), "known_noise": all(row["pass"] for row in noise),
                     "parity_and_anchor_masks": all(entry["pass"] for entry in parity.values()),
                     "train_observed_available": case.train_sdf is not None}
            ok = all(parts.values())
            per_case[alias] = ok
            record = {"case": alias, "pass": ok, "parts": parts, "pairing": pairing, "known_noise": noise,
                      "parity": parity, "forward_replay": replay, "train_observed": case.train_record,
                      "oracle": case.oracle_record, "d1": case.r2.d1}
            files.append(_write_json(state, f"p0/{alias}/p0_checks.json", record))
            state.ref_planes[alias] = REP.reference_planes(case)
    passed = passed and all(per_case.values())
    status = {"pass": passed, "global": global_checks, "cases": per_case, "schedules": schedules,
              "device": state.hardware.get("device")}
    files.append(_write_json(state, "p0/p0_checks.json", status))
    state.status["P0"] = status
    state.figures["P0"] = REP.p0_figures(state)
    state.publish(files + [Path(f["path"]) for f in state.figures["P0"]])
    state.say("P0: " + ("PASS" if passed else "FAIL — later phases are blocked; see p0/p0_checks.json"))
    REP.show_phase(state, "P0")
    return status


# --------------------------------------------------------------------------------------------------- P1 ----

def _donor_payload(state, case, *, slab=False):
    """C5-C7 donor (adaptation cases minus the query, salted hash); P1 slices or the whole family slab."""
    from . import generator_diagnosis_r2_gpu as G2

    key = (case.alias, "slab" if slab else "p1")
    if key in state.cache.setdefault("donor", {}):
        return state.cache["donor"][key]
    donor, choice = RR.choose_donor(case.alias, state.cohort["adaptation"], state.cfg["p1"]["donor_salt"])
    arrays = _source_arrays(state, donor)
    slices = list(range(case.family.start, case.family.start + case.family.slices)) if slab else None
    payload = G2.donor_payload(case, donor, arrays, state.models["vae"], state.parent_cfg,
                               batch=state.cfg["defaults"]["batch"], cell=state.cfg["regions"]["cell"],
                               slices=slices)
    payload["choice"] = choice
    del arrays
    state.cache["donor"][key] = payload
    return payload


def _public(payload):
    return {key: value for key, value in payload.items() if key not in ("z_pre", "m_pre")}


def _p1_one(state, case, spec, donor, c4, keep):
    """One P1 condition with the OOM retry at batch 1; failures are records, never copies."""
    from . import generator_diagnosis_r2_gpu as G2

    batch = state.cfg["defaults"]["batch"]
    while True:
        try:
            return G2.p1_condition(case, state.unet, state.models["scheduler"], state.models["vae"], spec,
                                   batch=batch, donor=donor, c4_sdf=c4, keep=keep)
        except G2.OOM:
            if batch <= 1:
                raise
            batch = 1
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def run_first_step_audit(state):
    """P1 (card §8): 48 factorial + 24 iid + 6 sample + 96 intervention conditions (C0 reused), <= 16 slices."""
    from . import generator_diagnosis_r2_gpu as G2
    from . import generator_diagnosis_r2_report as REP
    from .pilot import release_maps_during_forward

    _require(state)
    began = time.perf_counter()
    cfg = state.cfg
    # decoded one-step x0 kept in memory for the factorial figure only (never written as a record)
    keep = {f"{cell}_t{cfg['p1']['sample_timestep']}_s{cfg['seeds']['screen']}_AR_mean_C0" for cell in cfg["p1"]["cells"]}
    counts = {"run": 0, "reused": 0, "na": 0, "failed": 0}
    state.cache.setdefault("p1_images", {})
    with release_maps_during_forward(state.unet):
        for alias in state.pilots:
            case = state.cases[alias]
            donor = _donor_payload(state, case)
            c4, c4_record = G2.shifted_sdf(case, state.parent_cfg, cfg["p1"]["c4_shift_ras_mm"])
            files = []
            if f"P1/{alias}/inputs" not in state.locks:
                path = _write_json(state, f"p1/{alias}/inputs.json", {"donor": _public(donor), "c4": c4_record,
                                                                      "slices": [int(z) for z in case.r2.p1_slices]})
                _done(state, "lock", f"P1/{alias}/inputs", path, "LOCKED")
                state.locks[f"P1/{alias}/inputs"] = {}
                files.append(path)
            for spec in PL.p1_conditions(cfg, alias):
                key = f"P1/{alias}/{spec['id']}"
                if key in state.p1:
                    continue
                if spec.get("reuse"):
                    source = state.p1.get(f"P1/{alias}/{spec['reuse']}")
                    if source is None:
                        continue
                    rows = [dict(row, family="intervention", condition_id=spec["id"]) for row in source["rows"]]
                    record = {key2: value for key2, value in source.items() if key2 != "rows"}
                    record.update(family="intervention", condition_id=spec["id"], id=spec["id"],
                                  reused_from=spec["reuse"], forward_run=False)
                    counts["reused"] += 1
                else:
                    try:
                        rows, record = _p1_one(state, case, spec, donor, c4, spec["id"] in keep)
                        record["forward_run"] = record.get("status") == "COMPLETE"
                        counts["run" if record["status"] == "COMPLETE" else "na"] += 1
                    except Exception as error:  # noqa: BLE001 - recorded with traceback; never a fake result
                        trace = _failure(state, f"P1_{alias}_{spec['id']}", error)
                        rows, record = [], dict(spec, status="FAILED", error=f"{type(error).__name__}: {error}"[:500],
                                                traceback=_rel(state, trace), out_of_memory=_oom(error),
                                                forward_run=True)
                        counts["failed"] += 1
                        files.append(trace)
                        if _oom(error):
                            state.blocked = f"OUT_OF_MEMORY_AT_BATCH_1 in P1/{alias}"
                image = record.pop("image", None)
                if image is not None:
                    state.cache["p1_images"][(alias, spec["cell"])] = image
                record.setdefault("id", spec["id"])
                record.update(case=alias, family=spec["family"], cell=spec["cell"], timestep=spec["timestep"],
                              seed=spec["seed"], noise="AR" if spec["rho"] else "iid", intervention=spec["intervention"],
                              target=spec["target"], condition="TRAIN_OBSERVED_ORACLE",
                              device=state.hardware.get("device"))
                value = dict(record, rows=rows)
                path = _write_json(state, f"p1/{alias}/conditions/{spec['id']}.json", value)
                _done(state, "p1", key, path, record["status"])
                state.p1[key] = value
                files.append(path)
                if state.blocked:
                    break
            state.publish(files + [state.output / "completed.jsonl"])
            if state.blocked:
                break
    records = list(state.p1.values())
    effects = PL.p1_effects(records, cfg)
    files = [_write_csv(state, "p1/effects.csv", effects),
             _write_csv(state, "p1/sample_vs_mean.csv", PL.p1_sample_vs_mean(records, cfg)),
             _write_csv(state, "p1/rows.csv", [row for record in records for row in record["rows"]]),
             _write_csv(state, "p1/conditions.csv", [{k: v for k, v in record.items() if k != "rows"}
                                                    for record in records])]
    if "p1_selection" not in state.locks and not state.blocked:
        selection = PL.choose_interventions(records, cfg)
        path = _write_json(state, "p1/selection.json", selection)
        _done(state, "lock", "p1_selection", path, "LOCKED")
        state.locks["p1_selection"] = selection
        files.append(path)
    forward = sum(1 for record in records if record.get("forward_run"))
    status = {"status": "COMPLETE" if not state.blocked else "BLOCKED", "conditions": len(records),
              "forward_conditions": forward, "forward_cap": cfg["budget"]["p1_forward_conditions"],
              "within_cap": forward <= cfg["budget"]["p1_forward_conditions"], "this_session": counts,
              "context_reading": PL.p1_context_label(effects),
              "selection": [item["code"] for item in state.locks.get("p1_selection", {}).get("selected", [])]}
    files.append(_phase_done(state, "P1", status))
    state.figures["P1"] = REP.p1_figures(state, effects)
    state.publish(files + [Path(f["path"]) for f in state.figures["P1"]] + [state.output / "completed.jsonl"])
    state.timings["P1"] = time.perf_counter() - began
    REP.show_phase(state, "P1")
    return status


# ---------------------------------------------------------------------------------------- trajectories ----

def _remember_unit(state, record):
    state.units[record["key"]] = record
    state.index[(record["case"], record["template"], int(record["seed"]), record["condition"],
                 int(record.get("replay", 0)))] = record["key"]


def lookup(state):
    def get(alias, name, seed, condition="TRAIN_OBSERVED", replay=0):
        key = state.index.get((alias, name, int(seed), condition, int(replay)))
        return state.units.get(key) if key else None
    return get


def _tv(state, case):
    from . import generator_diagnosis_r2_gpu as G2

    if case.alias in state.cache.setdefault("tv", {}):
        return state.cache["tv"][case.alias]
    if state.tv.get("status") != "AVAILABLE":
        value = (None, {"status": "NA", "na_reason": "z-TV run unavailable: " + str(state.tv.get("reason"))})
    else:
        step, record = G2.tv_settings(case, state.tv["sigma"], state.tv["tv_config"], support=state.tv["support"])
        if step is None or record.get("status") not in ("READY", "OK", "COMPLETE", "AVAILABLE"):
            value = (None, dict(record, na_reason=record.get("na_reason") or f"z-TV status {record.get('status')}"))
        else:
            value = (step, record)
    state.cache["tv"][case.alias] = value
    return value


def unit_spec(state, case, unit):
    """``run_unit`` spec of one planned unit, or ``(None, reason)`` when an input is unavailable."""
    from . import generator_diagnosis_r2_gpu as G2

    r2 = case.r2
    init = "ORACLE" if unit["init"] == "ORACLE_SMALL" else unit["init"]
    O = r2.O_small if unit["init"] == "ORACLE_SMALL" else None
    E = r2.E_small if unit["field"] == "F_small" else None
    if unit["condition"] == "TRAIN_OBSERVED":
        if case.train_sdf is None:
            return None, "TRAIN_OBSERVED SDF unavailable: " + str(case.train_status)
        sdf, flag = case.train_sdf, case.train_flag
    else:
        sdf, flag = case.family.latent["zero"], case.declared_flag
    prompt = z_pre = m_pre = None
    code = unit["intervention"]
    if code == "C1":
        prompt = ""
    elif code == "C2":
        prompt = SC.global_prompts(1 - flag)[0]
    elif code == "C3":
        sdf = np.zeros_like(np.asarray(sdf))
    elif code == "C4":
        if unit["condition"] != "TRAIN_OBSERVED":
            return None, "C4 shifts the TRAIN_OBSERVED point only"
        shifted, record = G2.shifted_sdf(case, state.parent_cfg, state.cfg["p1"]["c4_shift_ras_mm"])
        if shifted is None:
            return None, record["na_reason"]
        sdf = shifted
    elif code in ("C5", "C6", "C7"):
        payload = _donor_payload(state, case, slab=True)
        if payload["status"] != "READY":
            return None, payload.get("na_reason", "donor unavailable")
        z_pre = payload["z_pre"] if code in ("C5", "C6") else None
        m_pre = payload["m_pre"] if code in ("C5", "C7") else None
    tv = tv_record = None
    if unit["tv"] == "ON":
        tv, tv_record = _tv(state, case)
        if tv is None:
            return None, tv_record.get("na_reason", "z-TV unavailable")
    context = {key: unit[key] for key in ("key", "phase", "case", "unit", "seed", "init", "anchor", "field",
                                          "t_start", "steps", "rho", "guidance", "tv", "intervention", "weights",
                                          "condition", "budget", "replay")}
    context.update(template=unit["name"], tv_support=(tv_record or {}).get("support"),
                   tv_record=tv_record, prompt=prompt if prompt is not None else SC.global_prompts(flag)[0],
                   device=state.hardware.get("device"))
    context["track"] = track_label(dict(unit, tv_support=context["tv_support"]))
    spec = {"init": init, "anchor": unit["anchor"], "seed": unit["seed"], "t_start": unit["t_start"],
            "steps": unit["steps"], "rho": unit["rho"], "guidance": unit["guidance"], "sdf": sdf, "flag": flag,
            "tv": tv, "E": E, "O": O, "prompt": prompt, "context": context, "z_pre": z_pre, "m_pre": m_pre}
    return spec, ""


def _save_volumes(state, case, unit, bundle, *, before_final, snapshots):
    """NIfTI of one unit in the PRE frame: raw (NaN outside the slab -> 0 + validity mask), composed,
    optional raw_before_final and x0 snapshots (card §15). Returns ``(files, index)``; the index of
    relative paths goes into the unit record (the report reloads planes from it after a kernel restart)."""
    from . import generator_diagnostics_report as REP1

    family = case.family
    folder = state.output / "nifti" / unit["phase"] / case.alias / unit["unit"]
    out = state.cfg["outputs"]
    decoded, files, index = bundle["unit"], [], {}

    def save(relative, volume):
        paths = L1._nifti(_unique(state, folder / relative), volume, family.frame_affine)
        files.extend(paths)
        entry = {"path": _rel(state, paths[0]), "validity": _rel(state, paths[1]) if len(paths) > 1 else None}
        return entry

    if out["nifti_raw"]:
        entry = save("raw.nii.gz", REP1.frame_of(decoded["raw"], family))
        index.update(raw=entry["path"], raw_validity=entry["validity"])
    if out["nifti_composed"]:
        composed = family.source.copy()
        composed[family.zs] = decoded["composed"]
        entry = save("composed.nii.gz", composed)
        index.update(composed=entry["path"], composed_validity=entry["validity"])
    if before_final and decoded.get("raw_before_final") is not None:
        index["raw_before_final"] = save("raw_before_final.nii.gz",
                                         REP1.frame_of(decoded["raw_before_final"], family))["path"]
    for step, snap in (decoded.get("snapshots", {}).items() if snapshots else ()):
        entry = save(f"snapshots/step{step:02d}_x0.nii.gz", REP1.frame_of(snap["raw"], family))
        index.setdefault("snapshots", {})[str(step)] = dict(entry, timestep=int(snap["timestep"]))
    return files, index


def run_units(state, case, units, *, label):
    """Planned trajectory units of one case: budget check, OOM-paired retry inside, record, save, upload.

    Units already completed (this session or a resumed one) are skipped; NA inputs are recorded without
    a trajectory; a failure keeps its traceback and stays in the denominator.
    """
    import torch

    from . import generator_diagnosis_r2_gpu as G2
    from . import generator_diagnosis_r2_report as REP
    from .pilot import release_maps_during_forward

    out = state.cfg["outputs"]
    files, done = [], []
    pending = [u for u in units if u["key"] not in state.units]
    for unit in sorted(pending, key=lambda u: (u["weights"] != state.resident, u["weights"])):
        if state.blocked:
            break
        try:
            PL.check_budget(list(state.units.values()), state.cfg, unit["budget"])
        except RuntimeError as stop:
            state.say(f"{unit['key']}: {stop}")
            state.status.setdefault("budget_stops", {})[unit["key"]] = str(stop)
            continue
        spec, reason = unit_spec(state, case, unit)
        if spec is None:
            record = dict(unit, template=unit["name"], status="NA", na_reason=reason, rows=[],
                          track=track_label(unit), device=state.hardware.get("device"))
        else:
            ensure_weights(state, unit["weights"])
            before_final = unit["phase"] in out["raw_before_final_phases"]
            snapshots = unit["phase"] in out["snapshot_phases"]
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            try:
                with release_maps_during_forward(state.unet):
                    record, rows, bundle = G2.run_unit(case, state.unet, state.models["vae"],
                                                       state.models["scheduler"], spec,
                                                       batch=state.cfg["defaults"]["batch"],
                                                       before_final=before_final, snapshots=snapshots)
                record.update(rows=rows, peak_gib=(torch.cuda.max_memory_allocated() / 2**30
                                                   if torch.cuda.is_available() else None),
                              preserve_within_tolerance=(record["preserve_max"] is not None and record["preserve_max"]
                                                         <= state.cfg["tolerances"]["preserve_max_abs"]))
                saved, record["nifti"] = _save_volumes(state, case, unit, bundle, before_final=before_final,
                                                       snapshots=snapshots)
                files += saved
                state.planes[unit["key"]] = REP.unit_planes(case, bundle["unit"])
                del bundle
            except Exception as error:  # noqa: BLE001 - failure record with traceback; never a copied image
                trace = _failure(state, unit["key"].replace("/", "_"), error)
                record = dict(G2.failed_unit(spec, error), rows=[], traceback=_rel(state, trace))
                files.append(trace)
                if record["out_of_memory"]:
                    state.blocked = f"OUT_OF_MEMORY_AT_BATCH_1 in {unit['key']}"
        path = _write_json(state, f"units/{unit['phase']}/{case.alias}/{unit['unit']}.json", record)
        _done(state, "unit", unit["key"], path, record["status"])
        _remember_unit(state, record)
        files.append(path)
        done.append(record)
        state.say(f"{label} {unit['key']}: {record['status']}"
                  + (f" ({record['seconds']:.0f}s, batch {record['batch']})" if record.get("seconds") else "")
                  + (f" — {record.get('na_reason') or record.get('error', '')}" if record["status"] != "COMPLETE"
                     else ""))
        if len(done) == 1 and record.get("seconds"):
            remaining = len(pending) - 1
            state.say(f"Estimate: ~{remaining * record['seconds'] / 60:.0f} min for the {remaining} remaining "
                      f"{label} units of {case.alias} on this GPU (measured, not a promise)")
        if len(files) >= 12:
            state.publish(files + [state.output / "completed.jsonl"])
            files = []
    state.publish(files + [state.output / "completed.jsonl"])
    return done


def floors(state):
    """Numeric floors per (pilot, track) from the P2 replays of B-FP/B-OP (card §6.3)."""
    get, out = lookup(state), {}
    for alias in state.pilots:
        for arm, track in (("B-FP", "FILL"), ("B-OP", "ORACLE")):
            out[(alias, track)] = DE.floor_table(get(alias, arm, state.cfg["seeds"]["screen"]),
                                                 get(alias, arm, state.cfg["seeds"]["screen"], replay=1),
                                                 state.cfg["floor"]["multiplier"])
    return out


def _gates(state, spec):
    """Per-pilot not-eligible labels of the F_small comparisons (card §10.3)."""
    if not spec["id"].startswith("P3-F"):
        return None
    gates = {}
    for alias in state.pilots:
        r2 = state.cases[alias].r2
        if r2.field_small.get("distinct") != "DISTINCT":
            gates[alias] = "NO_DISTINCT_FIELD_INTERVENTION"
        elif r2.field_small.get("comparison_status") == "INVALID_COMPARISON":
            gates[alias] = "INVALID_COMPARISON"
        elif r2.condition_support.get("status") == "CONDITION_OUTSIDE_EDIT":
            gates[alias] = "CONDITION_OUTSIDE_EDIT"
    return gates or None


def comparisons(state, seed=None):
    """Every pre-registered comparison at one seed from the units present (missing ones are NOT_RUN)."""
    seed = state.cfg["seeds"]["screen"] if seed is None else seed
    selection = state.locks.get("p1_selection")
    specs = PL.comparisons(state.cfg, selection)
    temps = PL.templates(state.cfg, selection)
    table, get = floors(state), lookup(state)
    out = {}
    for spec in specs:
        seconds = [((get(alias, spec["pair"][0], seed) or {}).get("seconds")) for alias in state.pilots]
        seconds = [v for v in seconds if v]
        out[spec["id"]] = PL.evaluate_comparison(spec, get, table, state.cfg, state.pilots, temps, seed=seed,
                                                 screen_only=True, gates=_gates(state, spec),
                                                 runtime=float(np.median(seconds)) if seconds else None)
        if spec["id"].startswith(("T", "U")):
            out[spec["id"]]["floor_source"] = "P2 I12 replay floors used as a proxy (no replay of trained arms)"
    return out


def _comparison_rows(table):
    rows = []
    for cid, comparison in table.items():
        for track, pilots in (("pair", comparison["pilots"]), ("fill_pair", comparison.get("fill_track", {}))):
            for alias, row in pilots.items():
                rows.append({"comparison": cid, "kind": comparison["kind"], "track": track,
                             "pilot_label": comparison["pilot_label"], "case": alias, **row})
    return rows


def _save_comparisons(state, phase):
    table = comparisons(state)
    path = _write_json(state, f"{phase.lower()}/comparisons_seed11.json", table)
    return table, [path, _write_csv(state, f"{phase.lower()}/comparisons_seed11.csv", _comparison_rows(table))]


def run_context_trajectories(state):
    """P2 (card §9): six init x anchor arms per pilot at seed 11, plus the B-FP/B-OP numeric-floor replays."""
    from . import generator_diagnosis_r2_report as REP

    _require(state)
    began = time.perf_counter()
    units = PL.p2_units(state.cfg, state.pilots)
    for alias in state.pilots:
        run_units(state, state.cases[alias], [u for u in units if u["case"] == alias], label="P2")
    table = floors(state)
    files = [_write_csv(state, "p2/floors.csv", DE.floor_rows(table))]
    comparison, more = _save_comparisons(state, "P2")
    files += more
    records = [state.units.get(u["key"]) for u in units]
    status = {"status": "COMPLETE" if not state.blocked else "BLOCKED",
              "attempted": sum(1 for r in records if r and r["status"] in ("COMPLETE", "FAILED")),
              "complete": sum(1 for r in records if r and r["status"] == "COMPLETE"),
              "failed": sum(1 for r in records if r and r["status"] == "FAILED"),
              "na": sum(1 for r in records if r and r["status"] == "NA"),
              "labels": {cid: c["pilot_label"] for cid, c in comparison.items() if cid.startswith("B-")}}
    files.append(_phase_done(state, "P2", status))
    state.figures["P2"] = REP.p2_figures(state)
    state.publish(files + [Path(f["path"]) for f in state.figures["P2"]] + [state.output / "completed.jsonl"])
    state.timings["P2"] = time.perf_counter() - began
    REP.show_phase(state, "P2")
    return status


def run_bounded_sampling_controls(state):
    """P3 (card §10): t, schedule, rho 0, CFG 7.5, locked z-TV, F_small and <= 2 P1-selected interventions."""
    from . import generator_diagnosis_r2_report as REP

    _require(state)
    if "p1_selection" not in state.locks:
        raise RuntimeError("P1 selection is not locked: run run_first_step_audit first")
    if not all(floors(state).values()):
        raise RuntimeError("P2 numeric floors are missing: run run_context_trajectories first")
    began = time.perf_counter()
    selection = state.locks["p1_selection"]
    distinct = {alias: state.cases[alias].r2.field_small.get("distinct") == "DISTINCT" for alias in state.pilots}
    units = PL.p3_units(state.cfg, state.pilots, selection, field_distinct=distinct)
    for alias in state.pilots:
        run_units(state, state.cases[alias], [u for u in units if u["case"] == alias], label="P3")
    comparison, files = _save_comparisons(state, "P3")
    records = [state.units.get(u["key"]) for u in units]
    status = {"status": "COMPLETE" if not state.blocked else "BLOCKED",
              "attempted": sum(1 for r in records if r and r["status"] in ("COMPLETE", "FAILED")),
              "complete": sum(1 for r in records if r and r["status"] == "COMPLETE"),
              "failed": sum(1 for r in records if r and r["status"] == "FAILED"),
              "na": sum(1 for r in records if r and r["status"] == "NA"),
              "f_small_distinct": distinct,
              "labels": {cid: c["pilot_label"] for cid, c in comparison.items() if cid.startswith("P3")}}
    files.append(_phase_done(state, "P3", status))
    state.figures["P3"] = REP.p3_figures(state)
    state.publish(files + [Path(f["path"]) for f in state.figures["P3"]] + [state.output / "completed.jsonl"])
    state.timings["P3"] = time.perf_counter() - began
    REP.show_phase(state, "P3")
    return status


def run_learning_diagnostics(state, arms=None):
    """P4 (card §11): see ``generator_diagnosis_r2_p4.run_learning``; ``arms=None`` follows the card's gates."""
    from . import generator_diagnosis_r2_p4 as P4

    return P4.run_learning(state, arms=arms)


# --------------------------------------------------------------------------------------------------- P5 ----

def _per_seed(state, pair, aliases, temps, *, primary, guard, condition="TRAIN_OBSERVED"):
    table, get, out = floors(state), lookup(state), {}
    for seed in state.cfg["seeds"]["all"]:
        rows, _ = PL.pair_effects(pair, get, table, state.cfg, aliases, temps, seed=seed, condition=condition,
                                  primary=primary, guard=guard, screen_only=False)
        for alias, row in rows.items():
            out.setdefault(alias, {})[seed] = row
    return out


def _confirmation_case(state, alias):
    from . import generator_diagnosis_r2_report as REP

    case = build_case(state, alias, _source_arrays(state, alias))
    _attach_gpu_inputs(state, case)
    state.ref_planes[alias] = REP.reference_planes(case)  # small planes only; the case is dropped after
    return case


def freeze_candidate_and_run_replication(state, *, run_replication=True):
    """P5 (card §12): lock one pair from seed 11, then seeds 22/33, the PRE-only bridge and replication."""
    from . import generator_diagnosis_r2_report as REP

    _require(state)
    began = time.perf_counter()
    cfg = state.cfg
    selection = state.locks.get("p1_selection")
    temps = PL.templates(cfg, selection)
    files = []
    if "freeze" not in state.locks:
        seed11 = comparisons(state)
        specs = PL.comparisons(cfg, selection)
        record = PL.freeze_record([c for c in seed11.values() if c["kind"] != "NOT_ELIGIBLE"], specs)
        record["p4_gates"] = state.locks.get("p4_gates")
        record["seed11_comparisons_sha256"] = R._json_hash(seed11)
        path = _write_json(state, "p5/freeze.json", record)
        _done(state, "lock", "freeze", path, record["status"])
        state.locks["freeze"] = record
        state.publish([path, state.output / "completed.jsonl"])
    freeze = state.locks["freeze"]
    state.say(f"P5 freeze: {freeze['status']} {freeze.get('candidate') or ''} (kind {freeze.get('kind')}); "
              "locked before any seed-22/33 or confirmation output")
    seed_units = PL.seed_check_units(cfg, state.pilots, freeze, selection)
    for alias in state.pilots:
        run_units(state, state.cases[alias], [u for u in seed_units if u["case"] == alias], label="P5-seed")
    seed_record = fill_seed = None
    if freeze.get("pair"):
        per_seed = _per_seed(state, freeze["pair"], state.pilots, temps, primary=freeze["primary"],
                             guard=freeze["guard"])
        seed_record = dict(DE.seed_check(per_seed, cfg["effects"]), pair=freeze["pair"], per_seed=per_seed)
        if freeze.get("fill_pair"):
            fill = _per_seed(state, freeze["fill_pair"], state.pilots, temps, primary=freeze["primary"],
                             guard=freeze["guard"])
            fill_seed = dict(DE.seed_check(fill, cfg["effects"]), pair=freeze["fill_pair"], per_seed=fill,
                             reading="FILL track under TRAIN_OBSERVED: descriptive guard track")
    baselines = [r for r in state.units.values() if r.get("template") in cfg["p2"]["sealed_arms"]
                 and r.get("condition") == "TRAIN_OBSERVED" and not r.get("replay")]
    variation = PL.seed_variation(baselines)
    bridge_record = None
    bridge_units = PL.bridge_units(cfg, state.pilots, freeze, selection)
    if bridge_units:
        for alias in state.pilots:
            run_units(state, state.cases[alias], [u for u in bridge_units if u["case"] == alias], label="P5-bridge")
        get, table = lookup(state), floors(state)
        screen = cfg["seeds"]["screen"]
        oracle_track, _ = PL.pair_effects(freeze["fill_pair"], get, table, cfg, state.pilots, temps, seed=screen,
                                          primary=freeze["primary"], guard=freeze["guard"])
        deployed, _ = PL.pair_effects(freeze["fill_pair"], get, table, cfg, state.pilots, temps, seed=screen,
                                      condition="DEPLOYED_ZERO", primary=freeze["primary"], guard=freeze["guard"])
        bridge_record = dict(DE.bridge(oracle_track, deployed), deployed_zero_rows=deployed,
                             train_observed_rows=oracle_track,
                             floor_source="FILL-track P2 replay floors (TRAIN_OBSERVED) used as a proxy")
    replication = {}
    if run_replication and freeze.get("pair"):
        cases = state.cohort["confirmation"]
        units = PL.replication_units(cfg, cases, freeze, selection)
        for alias in cases:
            case_units = [u for u in units if u["case"] == alias]
            if all(u["key"] in state.units for u in case_units):
                continue
            state.say(f"P5 replication {alias}: building inputs (held out of every r2 update)")
            case = _confirmation_case(state, alias)
            run_units(state, case, case_units, label="P5-replication")
            del case
        get = lookup(state)
        tracks = [("pair", "TRAIN_OBSERVED", freeze["pair"])]
        if freeze.get("kind") == DE.DEPLOYABLE and freeze.get("fill_pair"):
            tracks.append(("fill_pair", "DEPLOYED_ZERO", freeze["fill_pair"]))
        for name, condition, pair in tracks:
            patients = {alias: {seed: (get(alias, pair[0], seed, condition), get(alias, pair[1], seed, condition))
                                for seed in cfg["p5"]["seeds"]} for alias in cases}
            result = DE.replication(patients, cfg["effects"], resamples=cfg["p5"]["bootstrap_resamples"],
                                    seed=cfg["p5"]["bootstrap_seed"], planned=len(cases) * len(cfg["p5"]["seeds"]) * 2,
                                    minimum_cases=cfg["cohort"]["minimum"], tolerances=cfg["tolerances"])
            result.update(track=name, condition=condition, pair=list(pair),
                          reading=("oracle restoration fidelity (TRAIN_OBSERVED)" if name == "pair" else
                                   "PRE-only track (DEPLOYED_ZERO): descriptive, never a realism confirmation"))
            replication[name] = result
    record = {"freeze": freeze, "seed_check": seed_record, "seed_check_fill_track": fill_seed,
              "seed_variation_baselines": variation, "bridge": bridge_record, "replication": replication,
              "cohort": {key: state.cohort[key] for key in ("confirmation", "status", "groups")}}
    files.append(_write_json(state, "p5/p5.json", record))
    files.append(_write_csv(state, "p5/seed_variation.csv", variation))
    for name, result in replication.items():
        files.append(_write_csv(state, f"p5/replication_{name}.csv", result["table"]))
    state.p5 = record
    status = {"status": "COMPLETE" if not state.blocked else "BLOCKED", "freeze": freeze["status"],
              "seed_check": (seed_record or {}).get("label"), "bridge": (bridge_record or {}).get("label"),
              "replication": {name: r["summary"].get("label") for name, r in replication.items()}}
    files.append(_phase_done(state, "P5", status))
    state.figures["P5"] = REP.p5_figures(state)
    state.publish(files + [Path(f["path"]) for f in state.figures["P5"]] + [state.output / "completed.jsonl"])
    state.timings["P5"] = time.perf_counter() - began
    REP.show_phase(state, "P5")
    return status


# ---------------------------------------------------------------------------------------------- summary ----

def _p5_record(state):
    if getattr(state, "p5", None):
        return state.p5
    path = state.output / "p5" / "p5.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def results(state):
    """Inputs of the cause ledger and the decision draft (labels only; the researcher writes the memo)."""
    from . import generator_diagnosis_r2_p4 as P4

    table = comparisons(state)
    p1 = list(state.p1.values())
    selection = state.locks.get("p1_selection") or {}
    chosen = ", ".join(f"{item['code']} ({item['role']}, median {item['median_relative_change']:+.3f})"
                       for item in selection.get("selected", []) if item.get("median_relative_change") is not None)
    return {"p0_pass": state.status["P0"].get("pass"), "comparisons": table,
            "p1_context": PL.p1_context_label(PL.p1_effects(p1, state.cfg)) if p1 else "NOT_RUN",
            "p1_conditions": (chosen or "no intervention selected") if selection else None,
            "p4": P4.summary_of(state)}


def summarize_diagnosis_r2(state):
    """P6: cause ledger draft, decision draft, budget, full tables and the HTML report (a new folder each call)."""
    from . import generator_diagnosis_r2_report as REP

    base = "summary" if state.session == 1 else f"summary_s{state.session}"
    folder, number = base, 1
    while (state.output / folder).exists():
        number += 1
        folder = f"{base}_{number}"
    inputs = results(state)
    ledger = DE.cause_ledger(inputs)
    p5 = _p5_record(state)
    replication = (p5.get("replication") or {}).get("pair")
    draft = DE.decision_draft(ledger, state.locks.get("freeze"), p5.get("seed_check"), p5.get("bridge"),
                              replication, inputs["p4"])
    budget = PL.budget_status(list(state.units.values()), state.cfg, updates=inputs["p4"]["updates"])
    document = REP.summary(state, inputs, ledger, draft, budget, p5)
    files = [L1._json(state.output / folder / "summary.json", document)]
    for name, rows in document["tables"].items():
        files.append(L1._csv(state.output / folder / f"{name}.csv", rows))
    html = state.output / folder / "report.html"
    with html.open("x", encoding="utf-8") as stream:
        stream.write(REP.report_html(state, document))
    files.append(html)
    state.summary = document
    state.status["P6"] = {"status": "COMPLETE", "folder": folder}
    state.publish(files)
    return document


def show_diagnosis_r2(state):
    """Every figure and summary table in the notebook (PNG first; the HTML report is a copy)."""
    from . import generator_diagnosis_r2_report as REP

    REP.show_all(state)


def publish_pending(state):
    """Upload pending files, write a SHA256 manifest and confirm Drive by MD5; never reruns GPU work."""
    from .text3d_gpu_launch import _sha

    hashes = {}
    for path in sorted(state.output.rglob("*")):
        if path.is_file() and not path.name.startswith("files_sha256"):
            hashes[path.relative_to(state.output).as_posix()] = _sha(path)
    L1._json(_unique(state, state.output / "manifests" / "files_sha256.json"),
             {"session": state.session, "scope": "files present on this VM (earlier sessions' files stay on Drive)",
              "sha256": hashes})
    state.publish()
    confirmed = state.drive.confirm() if state.drive is not None else False
    drive_path = "RHUH-GBM/synthesis/" + "/".join(state.cfg["output"]["drive_run"]) + "/" + state.run_tag
    state.say(f"Drive: {drive_path} (confirmed by MD5: {confirmed})")
    state.say(f"Local: {state.output}")
    state.say("NIfTI: nifti/<phase>/<case>/<unit>/; records: units/, p1/; figures: figures/; report: summary*/report.html")
    return {"run_tag": state.run_tag, "drive_path": drive_path, "drive_confirmed": confirmed,
            "local_output": str(state.output), "status": state.status, "blocked": state.blocked,
            "files": len(hashes)}
