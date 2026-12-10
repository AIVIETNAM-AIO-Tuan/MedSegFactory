"""EXP-2026-017 on Colab: bind K1, test_r1 and r1 read only; run phases G, V, CTJE, Z and B with resume; summarize,
draw and publish.

Card ``experiments/registry/EXP-2026-017.md`` (APPROVED rev 4); settings ``configs/experiments/EXP-2026-017.json``;
notebook ``notebooks/RHUH_GBM_Colab_k1_skeleton_fixes_r2.ipynb`` (r1 ran the rev 3 code), which calls only ``prepare``, ``run_phase``,
``summarize``, ``show`` and ``publish_pending``. Reuses the file, Drive and model helpers of ``skeleton_test_run``
(EXP-2026-016) without changing them.

- Parents are read only and bound by SHA-256: K1's record and weights, test_r1's record, and r1's run folder (its
  manifest by the registered hash, then every r1 file against the manifest). Only the pre-op keys of an export are
  loaded; no post-op value is read.
- G (CPU): the inputs rebuilt here equal test_r1's and r1's (slab, level, K, the valid voxels, C's mask and prompts),
  the code that builds them equals r1's (SHA-256 with LF line ends), then ``skeleton_fixes.case_fixes`` per case;
  locked before any GPU output. A resumed session rebuilds every case and needs the locked hashes.
- V (GPU, no sampling): the scenario masks C, E and T through K1's codec, the PRE round trip (saved once), the floors
  and the input-locked denominators; r1's inputs (noise SHA-256 per seed, latent hashes, round-trip P99) and r1 SK's
  saved stacks scored with this card's readouts (descriptive). ID 1 of mask C failing in any case blocks the run;
  ID 1 of mask E or T failing in one case removes that case from the arms using the mask, in two or more cases it
  blocks those arms (card rev 4).
- CTJE, Z, B: one unit per arm, case and seed (``SlabSampler`` through ``e_eval._sample``), saved, read back and
  scored from the file; J also against T of the same seed. A failed unit is recorded and the phase goes on, except
  a failed C unit, which blocks every arm and stops the run. A resumed session retries failed units.
- Every file goes to Drive (server MD5); a resumed session keeps every completed unit and never rewrites a file.

Outputs are synthetic, scenario-conditioned images of development cases. Scenario masks are conditions; J's labels
are synthetic labels of mixed origin. Nothing here is a forecast, a ground truth or a clinical finding.
"""
import csv
import io
import json
import math
import subprocess
import textwrap
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import skeleton_fixes as F
from . import skeleton_geometry as G
from . import skeleton_test as T
from . import skeleton_test_run as R
from .manifest import file_sha256, write_once_json
from .pilot import load_stack, save_stack

CODE = ("sampling.py", "localized_wiring.py", "cavity_test.py", "e_eval.py", "pilot.py", "scaffold.py",
        "cavity_level.py", "skeleton_geometry.py", "skeleton_test.py", "skeleton_test_run.py", "skeleton_fixes.py",
        "skeleton_fixes_run.py", "model.py", "overfit.py", "representation.py", "working_grid.py", "text.py",
        "cavity_targets.py", "stage3.py", "drive_api.py", "z_regularization.py", "z_continuity.py", "codec.py",
        "controls.py", "manifest.py")
GEOMETRY_CODE = ("cavity_test.py", "cavity_level.py", "skeleton_geometry.py", "scaffold.py", "representation.py",
                 "working_grid.py", "controls.py")  # build the slab, level, K and valid voxels: must equal r1's
INDEX = R.INDEX
PRE_KEYS = R.PRE_KEYS
SCENARIOS = ("C", "E", "T")
CLASS_COLOURS = {1: "#e8b007", 2: "#2fa4e7", 3: "#e0407e"}  # dataviz validator, dark: CVD dE 15.8, normal 29.5
K_COLOUR, FOOT_COLOUR = "#ffffff", "#9e9e9e"
CLASS_NAMES = {1: "khoang (ID 1)", 2: "phù (ID 2)", 3: "rET (ID 3)"}
CAPTION = {"C": "C: ID 1 trên K; vùng sinh U_C = K+3 mm",
           "Z": "Z: như C; nhiễu AR(1) theo z, rho 0,9",
           "B": "B: như C; vùng sinh U_B = các ô latent chạm K",
           "E": "E: ID 1 trên K, ID 2 trên vỏ phù ngẫu nhiên",
           "T": "T: ID 1 trên K, ID 3 trên mảnh; prompt thêm enhancing tumor",
           "J": "J: như T; mặt nạ thả ở t = 501 rồi đồng sinh"}
PRIMARY = {"Z": ("r_z", "at_most", ("z", "r_z_max")), "B": ("seam", "at_most", ("b", "sigma_max")),
           "E": ("d_O_own", "at_least", ("e", "d_min_f")), "T": ("m_pi", "at_least", ("t", "m_min_f")),
           "J": ("rho3", "at_least", ("j", "rho3_min"))}  # the quantity that picks each arm's worst case for review


@dataclass
class FixesRun:
    """One run's state. ``labels`` maps V1..V7 to ``(cohort, item)``; items are private and never printed. ``r1`` is
    ``bind_r1``'s result. Attribute names follow ``skeleton_test_run.SkeletonRun`` so its file helpers apply."""

    cfg: dict
    frozen: dict
    run_tag: str
    output: Path
    drive: object
    repo: Path
    labels: dict
    load_arrays: Callable
    test_record: dict
    r1: dict
    identity: dict
    grid: dict
    text_config: dict
    say: Callable = print
    models: dict | None = None
    batch: int = 6
    session: int = 1
    resumed: bool = False
    completed: dict = field(default_factory=dict)
    blocked: str | None = None
    cache: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    hardware: dict = field(default_factory=dict)
    summary: dict | None = None
    stamp: str | None = None


# -------------------------------------------------------------------------------------------- r1 (parent) ----

def bind_r1(fetch, cfg):
    """r1's run folder, read only: the manifest by its registered SHA-256, then every file against the manifest.

    ``fetch(relative) -> Path`` downloads one r1 file (``DriveRun.fetch``). Returns ``{"fetch": checked fetch,
    "manifest", "identity", "geometry", "index"}``; the checked fetch refuses a file the manifest does not list or
    whose SHA-256 differs from it.
    """
    parent = cfg["parent"]["r1"]
    manifest_path = fetch(parent["manifest"])
    if file_sha256(manifest_path) != parent["manifest_sha256"]:
        raise ValueError("r1's manifest differs from the registered SHA-256")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def checked(relative):
        expected = manifest.get(relative)
        if expected is None:
            raise ValueError(f"r1's manifest does not list {relative}")
        path = fetch(relative)
        if file_sha256(path) != expected:
            raise ValueError(f"r1's {relative} differs from its manifest")
        return path

    files = {}
    for relative, key in (("identity.json", "identity_sha256"), ("config.json", "config_sha256"),
                          ("geometry.json", "geometry_sha256"), ("completed.jsonl", "completed_sha256")):
        files[relative] = checked(relative)
        if manifest[relative] != parent[key]:
            raise ValueError(f"r1's {relative} differs from the registered SHA-256")
    identity = json.loads(files["identity.json"].read_text(encoding="utf-8"))
    if identity.get("experiment") != "EXP-2026-016":
        raise ValueError("The r1 folder is not an EXP-2026-016 run")
    return {"fetch": checked, "manifest": manifest, "identity": identity,
            "geometry": json.loads(files["geometry.json"].read_text(encoding="utf-8")),
            "index": R.read_index(files["completed.jsonl"])}


def r1_unit(state, label, seed):
    """r1's complete SK unit record of a case and seed (read only, checked against r1's manifest)."""
    key = T.unit_key(state.cfg["parent"]["r1"]["arm"], label, seed)
    entry = state.r1["index"].get(("unit", key))
    if entry is None or entry["status"] != "COMPLETE":
        raise ValueError(f"r1 holds no complete {key} unit")
    return json.loads(state.r1["fetch"](entry["path"]).read_text(encoding="utf-8"))


def r1_geometry(state, label):
    """r1's locked geometry arrays and record of a case, checked against r1's ``geometry.json``."""
    with np.load(state.r1["fetch"](f"geometry/{label}.npz")) as data:
        masks = {key: data[key] for key in data.files}
    record = json.loads(state.r1["fetch"](f"geometry/{label}.json").read_text(encoding="utf-8"))
    entry = state.r1["geometry"]["cases"].get(label)
    if entry is None or G.arrays_sha256(masks) != entry["arrays_sha256"] or R._json_sha(record) != entry["record_sha256"]:
        raise ValueError(f"{label}: r1's geometry files differ from r1's geometry.json")
    return masks, record


def r1_code_problems(state):
    """The code and frozen configs that build the slab, level and K equal r1's (identity hashes; a code file may
    differ in its line ends only)."""
    stored, problems = state.r1["identity"], []
    for name in GEOMETRY_CODE:
        key, path = f"rhuh_synthesis/{name}", state.repo / "rhuh_synthesis" / name
        if stored["code_sha256"].get(key) not in {file_sha256(path), F._lf_sha256(path)}:  # line ends aside
            problems.append(f"{key} differs from the code that built r1")
    if stored["config_sha256"] != R._json_sha(state.frozen["EXP-2026-016"]):
        problems.append("the frozen EXP-2026-016 config differs from r1's")
    for name, sha in sorted(stored["frozen_sha256"].items()):
        if name not in state.frozen or R._json_sha(state.frozen[name]) != sha:
            problems.append(f"the frozen {name} config differs from r1's")
    return problems


def r1_binding(state, label, inputs, masks):
    """Case inputs against r1's geometry: ``(record, problems)``."""
    r1_masks, r1_record = r1_geometry(state, label)
    record = {"cohort_equal": r1_record["cohort"] == state.labels[label][0],
              "slab_equal": int(r1_record["slab_start"]) == int(inputs["slab_start"])
              and int(r1_record["slices"]) == int(inputs["slices"]),
              "level_max_abs_raw": max(abs(float(inputs["level"][k]) - float(r1_record["level"][k]))
                                       for k in ("mu", "brain", "value")),
              "mask_C_equals_r1_mask_SK": bool(np.array_equal(masks["mask_C"], r1_masks["mask_SK"])),
              "valid_equals_r1": bool(np.array_equal(masks["valid"], r1_masks["valid"])),
              "Kc_equals_r1_K": bool(np.array_equal(masks["region_Kc"], r1_masks["region_K"]))}
    problems = [f"{label}: {key} fails" for key, value in record.items() if value is False]
    if record["level_max_abs_raw"] > state.cfg["parity"]["level_max_abs_raw"]:
        problems.append(f"{label}: the level differs from r1's by {record['level_max_abs_raw']:.2e}")
    return record, problems


def case_prompts(state, inputs, record):
    """Each scenario's prompt pair per slab slice, as ``SlabSampler`` builds them (CPU)."""
    from .text import scenario_prompts

    return {kind: [list(scenario_prompts(ids, state.text_config)["prompts"][0]) for ids in by_slice]
            for kind, by_slice in F.scenario_ids(inputs, record).items()}


def prompt_problems(state, label, prompts, record):
    """C's prompts must equal those of r1's SK units; the pieces' prompts change only on the slices with a piece."""
    problems = [f"{label}: C's prompts differ from r1 SK's (seed {seed})" for seed in state.cfg["seeds"]
                if r1_unit(state, label, seed)["prompts"] != prompts["skeleton"]]
    changed = [k for k, (a, b) in enumerate(zip(prompts["skeleton"], prompts["pieces"])) if a != b]
    if not set(changed) <= set(record["prompt_slices"]["pieces"]):
        problems.append(f"{label}: T's prompts change on a slice without a piece")
    return problems


# ---------------------------------------------------------------------------------------------- identity ----

def build_identity(cfg, frozen, run_tag, repo, parents):
    """What a resumed session must share with the first one: configs, code (SHA-256 with LF line ends), the oedema
    calibration, the commit and the parents."""
    repo = Path(repo)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=False)
    identity = {"experiment": cfg["experiment"], "version": F.VERSION, "run_tag": run_tag,
                "config_sha256": R._json_sha(cfg),
                "frozen_sha256": {k: R._json_sha(v) for k, v in sorted(frozen.items())},
                "code_sha256": {f"rhuh_synthesis/{name}": F._lf_sha256(repo / "rhuh_synthesis" / name) for name in CODE
                                if (repo / "rhuh_synthesis" / name).is_file()},
                "oedema": {"A_mm": F.locked_a(cfg), "calibration_sha256": cfg["oedema"]["calibration"]["record_sha256"]},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "git_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
                "parents": dict(sorted(parents.items())), "scope": cfg["scope"], "tags": list(F.TAGS)}
    identity["identity_sha256"] = R._json_sha(identity)
    return identity


def new_state(*, cfg, frozen, run_tag, output, drive, repo, labels, load_arrays, test_record, r1, parents, grid,
              text_config, resume=False, say=print, hardware=None):
    """The run state with its identity, index and session file. A new run refuses an output with files; a resumed
    one fetches the identity and index from Drive and refuses another identity. A failed VAE lock stays blocked."""
    R.validate_run_tag(run_tag)
    output = Path(output).resolve()
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("RUN_TAG already has local results: keep them, choose a new RUN_TAG or resume")
    output.mkdir(parents=True, exist_ok=True)
    identity = build_identity(cfg, frozen, run_tag, repo, parents)
    state = FixesRun(cfg=cfg, frozen=frozen, run_tag=run_tag, output=output, drive=drive, repo=Path(repo),
                     labels=dict(labels), load_arrays=load_arrays, test_record=test_record, r1=r1, identity=identity,
                     grid=dict(grid), text_config=text_config, say=say, resumed=bool(resume),
                     hardware=dict(hardware or {}))
    files = []
    if resume:
        stored = json.loads(R._local(state, "identity.json").read_text(encoding="utf-8"))
        if stored != identity:
            differ = sorted(k for k in set(stored) | set(identity) if stored.get(k) != identity.get(k))
            raise ValueError(f"A resumed run must keep its identity; it differs in {differ}: use a new RUN_TAG")
        R._local(state, INDEX)
        state.completed = R.read_index(output / INDEX)
        state.session = 1 + sum(1 for kind, _ in state.completed if kind == "session")
        vae = state.completed.get(("lock", "vae"))
        if vae is not None and vae["status"] == "FAILED":
            state.blocked = "ID 1 of mask C did not pass the VAE round trip in an earlier session"
    else:
        files.append(write_once_json(output / "config.json", {"EXP-2026-017": cfg, "frozen": frozen})[0])
        files.append(write_once_json(output / "identity.json", identity)[0])
    session = {"session": state.session, "resumed": state.resumed, "hardware": state.hardware,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    files.append(R._write_json(state, f"sessions/session_{state.session}.json", session))
    R._done(state, "session", state.session, f"sessions/session_{state.session}.json", "COMPLETE")
    R._publish(state, files)
    say(f"Session {state.session} of {run_tag}" + (" (resumed: completed units are kept)" if resume else ""))
    return state


def gpu_information():
    """The device, its memory and the library versions (``skeleton_test_run.gpu_information``)."""
    return R.gpu_information()


def prepare(*, api, repo_root, run_tag, resume=False, drive_rhuh="/content/drive/MyDrive/RHUH-GBM",
            local_root="/content/k1_skeleton_fixes", say=print, load_models=True):
    """Bind the parents read only, build the roster, open the run folder and load the models (Colab)."""
    from .cavity_targets import text_config_for
    from .drive_api import DriveInventory, DriveRun
    from .e_series import (
        accepted_development_pairs,
        heldout_labels,
        rhuh_training_members,
    )
    from .lumiere_scaffold_check import verified_split
    from .pilot import accepted_patients, local_copies

    repo = Path(repo_root).resolve()
    cfg = F.load_config(repo)
    F.locked_a(cfg)
    frozen = R.load_frozen(repo, cfg)
    R.validate_run_tag(run_tag)
    local_root = Path(local_root).resolve()
    inventory = DriveInventory(api)
    base, parent = tuple(cfg["output"]["drive_base"]), cfg["parent"]
    expect = tuple(cfg["output"]["expect_in_base"])

    say("Parents (read only): K1 record and weights, test_r1 record, r1 run folder")
    k1 = DriveRun.open(api, base, tuple(parent["k1"]["drive_run"]), local_root / "_k1_read_only",
                       expect_in_base=expect, inventory=inventory)
    k1_record_path = k1.fetch("record.json")
    if file_sha256(k1_record_path) != parent["k1"]["record_sha256"]:
        raise ValueError("K1's record.json differs from the registered SHA-256")
    k1_record = json.loads(k1_record_path.read_text(encoding="utf-8"))
    if k1_record["weights"]["step"] != parent["k1"]["step"] or k1_record["weights"]["sha256"] != parent["k1"]["weights_sha256"]:
        raise ValueError("K1's record names other weights than the registered step-1000 file")
    weights = k1.fetch(k1_record["weights"]["file"])
    if file_sha256(weights) != parent["k1"]["weights_sha256"]:
        raise ValueError("K1's weights differ from the registered SHA-256")
    tests = DriveRun.open(api, base, tuple(parent["test_r1"]["drive_run"]), local_root / "_test_r1_read_only",
                          expect_in_base=expect, inventory=inventory)
    test_path = tests.fetch(parent["test_r1"]["record"])
    if file_sha256(test_path) != parent["test_r1"]["record_sha256"]:
        raise ValueError("test_r1's record differs from the registered SHA-256")
    test_record = json.loads(test_path.read_text(encoding="utf-8"))
    if (test_record.get("cavity_test_sha256") != parent["test_r1"]["cavity_test_sha256"]
            or test_record["results"]["K1"]["weights"]["sha256"] != parent["k1"]["weights_sha256"]):
        raise ValueError("test_r1's record does not belong to the registered K1 weights and cavity test")
    r1_drive = DriveRun.open(api, base, tuple(parent["r1"]["drive_run"]), local_root / "_r1_read_only",
                             expect_in_base=expect, create=False, inventory=inventory)
    r1 = bind_r1(r1_drive.fetch, cfg)

    say("Cohort: LUMIERE r2 development exports (read only) and RHUH validation exports (mount)")
    lumiere_run = tuple(parent["lumiere_run"])
    lumiere_local = local_root / "_lumiere_r2_read_only"
    lumiere = DriveRun.open(api, lumiere_run[:-1], lumiere_run[-1:], lumiere_local, create=False, inventory=inventory)
    for name in ("run.json", "split.json", "registration_qc.csv", "summary.json"):
        lumiere.fetch(f"outputs/{name}")
    lumiere_split, lumiere_split_sha, _ = verified_split(lumiere_local / "outputs")
    lumiere.fetch_folder("outputs/export/development")  # pre-op inputs only are loaded from these exports
    dev_pairs, dev_counts = accepted_development_pairs(lumiere_local / "outputs", lumiere_split, lumiere_split_sha)
    private = Path(drive_rhuh) / "synthesis" / "EXP-2026-001"
    split = json.loads((private / "split/split.json").read_text(encoding="utf-8"))
    policy = json.loads((private / "registration_policy/acceptance_policy_v1.json").read_text(encoding="utf-8"))
    members = rhuh_training_members(split, policy)
    val_dir = private / "export_v1" / "val"
    val_patients = accepted_patients(split["roles"]["val"]["patients"], val_dir)
    if set(val_patients) & set(members) or set(val_patients) & set(split["roles"]["test"]["patients"]):
        raise ValueError("A validation patient is also in training or test")
    expected = frozen["EXP-2026-010"]["test"]["expected_heldout"]
    if len(val_patients) != expected["RHUH"] or dev_counts["accepted"] != expected["LUMIERE"]:
        raise ValueError("The held-out counts differ from EXP-2026-010's")
    labels = heldout_labels(val_patients, [path.stem for path, _ in dev_pairs])
    rhuh_paths = local_copies({p: val_dir / f"{p}.npz" for p in val_patients}, local_root / "_rhuh_val_read_only")
    dev_paths = {path.stem: path for path, _ in dev_pairs}

    def load_arrays(label):
        cohort, item = labels[label]
        with np.load(rhuh_paths[item] if cohort == "RHUH" else dev_paths[item]) as data:
            return {key: data[key] for key in PRE_KEYS}  # pre-op keys only

    drive = DriveRun.open(api, base, (*cfg["output"]["drive_run"], run_tag), local_root / run_tag,
                          expect_in_base=expect, create=not resume, inventory=inventory)
    access = drive.preflight()  # a real write, update, read and removal on Drive before any GPU time
    say("Drive free GiB: " + ("unknown" if access.get("free_gib") is None else f"{access['free_gib']:.1f}"))
    parents = {"k1_record_sha256": parent["k1"]["record_sha256"], "k1_weights_sha256": parent["k1"]["weights_sha256"],
               "test_r1_record_sha256": parent["test_r1"]["record_sha256"], "lumiere_split_sha256": lumiere_split_sha,
               "r1_manifest_sha256": parent["r1"]["manifest_sha256"],
               "r1_identity_sha256": parent["r1"]["identity_sha256"]}
    representation = frozen["EXP-2026-001"]["representation"]
    hardware = R.gpu_information()
    text_config = text_config_for(frozen["EXP-2026-001"]["text"], frozen["EXP-2026-010"]["text_class_names"])
    state = new_state(cfg=cfg, frozen=frozen, run_tag=run_tag, output=local_root / run_tag, drive=drive, repo=repo,
                      labels=labels, load_arrays=load_arrays, test_record=test_record, r1=r1, parents=parents,
                      grid={"crop_mm": representation["crop_mm"], "out_px": representation["out_px"]},
                      text_config=text_config, resume=resume, say=say, hardware=hardware)
    if load_models:
        state.models, state.text_config = R.load_k1(state, weights, k1_record)
        total = hardware.get("total_gib") or 0.0
        state.batch = cfg["batch"]["large"] if total >= cfg["batch"]["large_gpu_gib"] else cfg["batch"]["small"]
        say(f"Models ready on {hardware.get('device')} ({total:.0f} GiB): starting batch {state.batch} slice pairs")
    return state


# ------------------------------------------------------------------------------------------------ phases ----

def run_phase(state, phase):
    """Notebook helper: run one phase unless the run is blocked; a failure is recorded with its traceback and blocks
    the run (a resumed session retries it, except a failed VAE lock)."""
    functions = {"G": phase_g, "V": phase_v, "CTJE": phase_ctje, "Z": phase_z, "B": phase_b}
    if phase not in functions:
        raise ValueError(f"Unknown phase {phase!r}")
    if state.blocked:
        state.say(f"{phase}: not run, the run is blocked ({state.blocked})")
        return None
    began = time.perf_counter()
    try:
        result = functions[phase](state)
    except Exception as error:  # noqa: BLE001 - recorded with its traceback; the readings become BLOCKED
        trace = R._failure(state, phase, error)
        state.blocked = state.blocked or f"{phase} failed: {type(error).__name__}: {str(error)[:300]}"
        status = {"phase": phase, "status": "FAILED", "error": f"{type(error).__name__}: {error}"[:600],
                  "traceback": R._rel(state, trace), "seconds": time.perf_counter() - began}
        path = R._write_json(state, R._unique(state, f"phases/{phase}_session{state.session}.json"), status)
        R._done(state, "phase", phase, R._rel(state, path), "FAILED", error=status["error"][:300])
        R._publish(state, [trace, path])
        state.say(f"{phase}: FAILED ({type(error).__name__}: {str(error)[:200]}); traceback {R._rel(state, trace)}")
        return None
    status = {"phase": phase, "status": "COMPLETE", "seconds": time.perf_counter() - began}
    path = R._write_json(state, R._unique(state, f"phases/{phase}_session{state.session}.json"), status)
    R._done(state, "phase", phase, R._rel(state, path), "COMPLETE")
    R._publish(state, [path])
    state.timings[phase] = status["seconds"]
    state.say(f"{phase}: complete in {status['seconds']:.0f} s")
    return result


def phase_g(state):
    """Rebuild and check every case's inputs against test_r1 and r1, build this card's masks and regions, lock them.

    A resumed session rebuilds every case too and needs the arrays and record of the lock (the oedema layer and the
    pieces included); the locked files are then used.
    """
    from .cavity_test import test_inputs

    cfg = state.cfg
    exp010, d2 = state.frozen["EXP-2026-010"], state.frozen["EXP-2026-008_d2"]
    problems = r1_code_problems(state)
    if problems:
        raise ValueError("Phase G: " + "; ".join(problems))
    locked = R._complete(state, "lock", "geometry")
    lock = json.loads(R._local(state, "geometry.json").read_text(encoding="utf-8")) if locked else None
    rebuilt, entries, files = {}, {}, []
    for rank, label in enumerate(sorted(state.labels)):
        cohort, item = state.labels[label]
        arrays = state.load_arrays(label)
        inputs = test_inputs(arrays, exp010["test"], d2, rank)
        rebuilt[label] = {"cohort": cohort, "item": item, "slab_start": inputs["slab_start"], "level": inputs["level"]}
        masks, record = F.case_fixes(arrays, inputs, rank=rank, cfg=cfg, crop_mm=state.grid["crop_mm"],
                                     out_px=state.grid["out_px"])
        binding, found = r1_binding(state, label, inputs, masks)
        prompts = case_prompts(state, inputs, record)
        found += prompt_problems(state, label, prompts, record)
        record.update(label=label, cohort=cohort, rank=rank, r1_binding=binding, prompts=prompts)
        problems += found
        if lock is not None:
            entry = lock["cases"].get(label)
            if entry is None or G.arrays_sha256(masks) != entry["arrays_sha256"] or R._json_sha(record) != entry["record_sha256"]:
                problems.append(f"{label}: the rebuilt masks or record differ from the lock")
                continue
            locked_masks, locked_record = R._locked_case(state, label, lock)
            state.cache[label] = {"masks": locked_masks, "record": locked_record, "inputs": inputs}
            continue
        state.cache[label] = {"masks": masks, "record": record, "inputs": inputs}
        entries[label] = {"arrays_sha256": record["arrays_sha256"], "record_sha256": R._json_sha(record),
                          "na": record["na"], "regions_na": sorted(k for k, v in record["regions"].items()
                                                                   if "na_reason" in v)}
        state.say(f"G {label} ({cohort}): K in slab {record['K']['in_slab_ml']} ml; oedema "
                  f"{record['oedema']['in_slab_ml']} ml; pieces {record['pieces']['in_slab_ml']} ml in "
                  f"{record['pieces']['in_slab_components']}; NA {entries[label]['regions_na'] or 'none'}")
    problems += T.check_inputs(rebuilt, state.test_record, cfg)
    if problems:
        raise ValueError("Phase G: " + "; ".join(problems))
    if lock is not None:
        if sorted(lock["cases"]) != sorted(state.labels):
            raise ValueError("The locked geometry holds another roster")
        state.say("G: inputs equal test_r1's and r1's; every case rebuilt equal to the lock")
        return lock
    for label in sorted(state.labels):  # written only once every case passed
        files += R._write_geometry(state, label, state.cache[label]["masks"], state.cache[label]["record"])
    lock = {"cases": entries, "code_sha256": state.identity["code_sha256"]["rhuh_synthesis/skeleton_fixes.py"],
            "oedema_A_mm": F.locked_a(cfg), "note": "locked before any GPU output"}
    path = R._write_json(state, "geometry.json", lock)
    R._done(state, "lock", "geometry", "geometry.json", "LOCKED")
    R._publish(state, [*files, path])
    return lock


def _require(state, phase):
    if state.models is None:
        raise RuntimeError("Models are not loaded: prepare(..., load_models=True) first")
    if not R._complete(state, "lock", "geometry") or not state.cache:
        raise RuntimeError(f"Phase G is not locked in this session: run it before {phase}")
    if phase != "V" and not R._complete(state, "lock", "vae"):
        raise RuntimeError(f"Phase V is not locked: run it before {phase}")


def _check_cells(sampler, record, region, label):
    cells = int(sampler.support["image_region"].sum())
    if cells != record[f"U_{region}"]["latent_cells"]:
        raise ValueError(f"{label}: the sampler's region has {cells} latent cells, phase G locked "
                         f"{record[f'U_{region}']['latent_cells']} for U_{region}")


def decode_masks(vae, mask_latents, codec, batch):
    """Mask latents ``[N, 4, h, w]`` (scaled) to labels ``[N, H, W]`` uint8, as ``sampling.decode_pair`` decodes."""
    import torch

    from .codec import MASK_CODECS

    scale = float(vae.config.scaling_factor)
    reference = next(vae.parameters())
    parts = []
    with torch.no_grad():
        for start in range(0, len(mask_latents), batch):
            z = mask_latents[start : start + batch].to(device=reference.device, dtype=reference.dtype) / scale
            parts.append(MASK_CODECS[codec][1](vae.decode(z).sample.float().cpu().numpy()))
    return np.concatenate(parts)


def scenario_round_trip(state, sampler, name):
    """A scenario mask through K1's codec, on the frame slab: ``SlabSampler.mask_sources[name]`` decoded."""
    m = state.models
    return sampler.to_frame_labels(decode_masks(m["vae"], sampler.mask_sources[name], m["codec"], state.batch))


def r1_inputs(state, label, sampler, round_trip, masks, record):
    """r1's inputs against this run's (card "Kiểm khớp với r1"): the raw noise per seed (exact, flag
    PARENT_INPUT_DRIFT), the PRE and C mask latents (recorded), the PRE round trip P99 |delta f| (flag PARITY_DRIFT)."""
    noise = {}
    for seed in state.cfg["seeds"]:
        ours, theirs = R._tensor_sha(sampler.base_noise(seed)), r1_unit(state, label, seed)["noise_sha256"]
        noise[str(seed)] = {"sha256": ours, "r1_sha256": theirs, "equal": ours == theirs}
    first = r1_unit(state, label, state.cfg["seeds"][0])
    source, mask_latent = R._tensor_sha(sampler.sources["copy"]), R._tensor_sha(sampler.mask_sources["C"])
    old = load_stack(state.r1["fetch"](f"references/{label}_round_trip.npz"))[0]
    p99 = F.round_trip_parity(round_trip, old, masks, record["level"])
    return {"noise": noise, "PARENT_INPUT_DRIFT": not all(v["equal"] for v in noise.values()),
            "source_latent": "IDENTICAL" if source == first["source_sha256"] else "DIFFERENT",
            "mask_latent": "IDENTICAL" if mask_latent == first["mask_latent_sha256"] else "DIFFERENT",
            "source_sha256": source, "mask_latent_sha256": mask_latent, "round_trip_p99_f": p99,
            "PARITY_DRIFT": p99 is None or p99 > state.cfg["parity"]["round_trip_p99_f"]}


def r1_sk_metrics(state, label, round_trip):
    """r1 SK's saved stacks scored with this card's readouts on this run's masks and round trip (descriptive)."""
    case = state.cache[label]
    out = {}
    for seed in state.cfg["seeds"]:
        record = r1_unit(state, label, seed)
        image, labels = load_stack(state.r1["fetch"](record["stack"]))
        out[str(seed)] = F.unit_metrics(image, labels, case["masks"], case["record"]["level"], "C", state.cfg,
                                        spacing=case["record"]["spacing_zyx_mm"], round_trip=round_trip)
    return out


def phase_v(state):
    """Per case: the VAE check of the scenario masks, the PRE round trip, the floors, the input-locked denominators,
    the r1 input checks and r1 SK's readouts; then the lock (``skeleton_fixes.id1_lock``, card rev 4): ID 1 of mask C
    failing in any case fails the lock and blocks the run; ID 1 of mask E or T failing removes that case from the arms
    using the mask (the eligibility) and, in more cases than the config allows, blocks those arms."""
    _require(state, "V")
    if R._complete(state, "lock", "vae"):
        return json.loads(R._local(state, "vae.json").read_text(encoding="utf-8"))
    cfg, cases = state.cfg, {}
    for label in sorted(state.labels):
        if R._complete(state, "vae", label):
            cases[label] = json.loads(R._local(state, state.completed[("vae", label)]["path"]).read_text(encoding="utf-8"))
            continue
        case = state.cache[label]
        masks, record, inputs = case["masks"], case["record"], case["inputs"]
        sampler, _ = R._sampler(state, label, F.sampler_inputs(inputs, masks, record, "C"))
        _check_cells(sampler, record, "C", label)
        requested = {name: masks[f"mask_{name}"] for name in SCENARIOS}
        decoded = {name: scenario_round_trip(state, sampler, name) for name in SCENARIOS}
        check = F.vae_check(requested, decoded, masks, cfg)
        round_trip = R._round_trip(state, label, sampler)
        floors = F.reference_floors(round_trip, masks, record["level"], cfg, record["spacing_zyx_mm"])
        entry = {"label": label, "cohort": record["cohort"], "check": check, "floors": floors,
                 "eligibility": F.eligibility(record, check, floors),
                 "r1": r1_inputs(state, label, sampler, round_trip, masks, record),
                 "prompts_equal_sampler": all([list(p) for p in sampler.prompts[kind]] == record["prompts"][kind]
                                              for kind in record["prompts"]),
                 "tags": list(F.TAGS)}
        if not entry["prompts_equal_sampler"]:
            raise ValueError(f"{label}: the sampler's prompts differ from those checked in phase G")
        stem = R._unique(state, f"vae/{label}_session{state.session}.json")[: -len(".json")]
        stack = state.output / f"{stem}.npz"
        stack.parent.mkdir(parents=True, exist_ok=True)
        with stack.open("xb") as stream:
            np.savez_compressed(stream, **{f"requested_{k}": v.astype(np.uint8) for k, v in requested.items()},
                                **{f"decoded_{k}": np.asarray(v, np.uint8) for k, v in decoded.items()})
        r1_sk = R._write_json(state, R._unique(state, f"r1_sk/{label}_session{state.session}.json"),
                              {"label": label, "note": "r1 SK's saved stacks scored with this card's readouts "
                               "(descriptive)", "metrics": r1_sk_metrics(state, label, round_trip)})
        entry.update(masks_npz=f"{stem}.npz", masks_npz_sha256=file_sha256(stack), r1_sk=R._rel(state, r1_sk))
        path = R._write_json(state, f"{stem}.json", entry)
        R._done(state, "vae", label, f"{stem}.json", "COMPLETE")
        R._publish(state, [stack, path, r1_sk])
        cases[label] = entry
        d = check["dice"]
        state.say(f"V {label}: Dice ID1 C/E/T {_short(d['ID1_C'])}/{_short(d['ID1_E'])}/{_short(d['ID1_T'])}, "
                  f"ID2 {_short(d['ID2_slab'])}/{_short(d['ID2_footprint'])}, "
                  f"ID3 {_short(d['ID3_slab'])}; noise as r1 {not entry['r1']['PARENT_INPUT_DRIFT']}; round trip P99 "
                  f"{_short(entry['r1']['round_trip_p99_f'])} f; excluded from "
                  f"{sorted(a for a, why in entry['eligibility'].items() if why) or 'nothing'}")
    rule = F.id1_lock({label: entry["check"] for label, entry in cases.items()}, cfg)
    failed = rule["failed"]
    lock = {"cases": {label: {"record_sha256": R._json_sha(entry), "eligibility": entry["eligibility"],
                              "id1_ok_by_mask": entry["check"]["id1_ok_by_mask"], "id2_ok": entry["check"]["id2_ok"],
                              "id3_ok": entry["check"]["id3_ok"],
                              "flags": {"PARENT_INPUT_DRIFT": entry["r1"]["PARENT_INPUT_DRIFT"],
                                        "PARITY_DRIFT": entry["r1"]["PARITY_DRIFT"],
                                        "PIECE_LOST_IN_VAE": entry["check"]["piece_lost_in_vae"]}}
                      for label, entry in sorted(cases.items())},
            "id1_failed": failed, "id1_failed_by_mask": rule["failed_by_mask"], "blocked_arms": rule["blocked_arms"],
            "rule": cfg["vae"]["id1_rule"], "note": "input-locked denominators, decided before any sampling"}
    path = R._write_json(state, "vae.json", lock)
    R._done(state, "lock", "vae", "vae.json", "FAILED" if failed else "LOCKED")
    R._publish(state, [path])
    by_mask = rule["failed_by_mask"]
    state.say(f"V lock: ID 1 failed in mask C {by_mask['C'] or 'none'}, E {by_mask['E'] or 'none'}, "
              f"T {by_mask['T'] or 'none'}; arms blocked by phase V: "
              f"{', '.join(sorted(rule['blocked_arms'])) or 'none'}")
    if failed:
        state.blocked = f"ID 1 of mask C did not pass the VAE round trip in {failed}"
        raise ValueError(f"ID 1 of mask C did not pass the VAE round trip in {failed}: every arm is BLOCKED")
    return lock


def _units_phase(state, phase):
    _require(state, phase)
    seeds, region = state.cfg["seeds"], ("B" if phase == "B" else "C")
    for label in sorted(state.labels):
        case = state.cache[label]
        pending = [(arm, s) for arm in F.PHASE_ARMS[phase] for s in seeds
                   if not R._complete(state, "unit", F.unit_key(arm, label, s))]
        if not pending:
            continue
        sampler, _ = R._sampler(state, label, F.sampler_inputs(case["inputs"], case["masks"], case["record"], region))
        _check_cells(sampler, case["record"], region, label)
        round_trip = load_stack(R._local(state, f"references/{label}_round_trip.npz"))[0]
        for arm, seed in pending:
            if arm == "J" and not R._complete(state, "unit", F.unit_key("T", label, seed)):
                state.say(f"  J|{label}|s{seed}: not run, T of the same seed is not complete (T and J are BLOCKED)")
                continue
            try:
                run_unit(state, arm, label, seed, sampler, round_trip)
            except Exception as error:  # recorded; only a failed C stops the run (it blocks every arm)
                _unit_failure(state, F.unit_key(arm, label, seed), error)
                if arm == "C":
                    raise


def phase_ctje(state):
    """C, T, J and E, case by case (C first: every arm is compared with it; J after T of the same seed)."""
    return _units_phase(state, "CTJE")


def phase_z(state):
    """Z for every case."""
    return _units_phase(state, "Z")


def phase_b(state):
    """B for every case (a sampler of its own per case: the region is U_B)."""
    return _units_phase(state, "B")


def _unit_failure(state, key, error):
    trace = R._failure(state, "unit_" + key.replace("|", "_"), error)
    R._done(state, "unit", key, R._rel(state, trace), "FAILED", error=f"{type(error).__name__}: {error}"[:300])
    R._publish(state, [trace])
    state.say(f"  {key}: FAILED ({type(error).__name__}: {str(error)[:200]}); traceback {R._rel(state, trace)}")


def run_unit(state, arm, label, seed, sampler, round_trip):
    """Sample one unit, save the frame slab with its decoded labels, read it back, score it, record and publish it."""
    import torch

    from .e_eval import _sample

    key = F.unit_key(arm, label, seed)
    case = state.cache[label]
    masks, record = case["masks"], case["record"]
    spec, m = F.sampler_spec(state.cfg, arm), state.models
    rho = float(state.cfg["arms"][arm]["noise_rho"])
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
            raise FloatingPointError(f"{key}: non-finite {name}")
    if batch < state.batch:
        state.say(f"{key}: out of memory at batch {state.batch}; batch {batch} from now on (noise unchanged)")
        state.batch = batch
    frame, labels = sampler.to_frame_image(result["images"]), sampler.to_frame_labels(result["masks"])
    stack = R._unique(state, f"units/{arm}/{label}/s{seed}_session{state.session}.npz")
    stem = stack[: -len(".npz")]
    save_stack(state.output / stack, frame, labels)
    images, decoded = load_stack(state.output / stack)
    valid = np.asarray(masks["valid"], bool)
    if not np.isfinite(images[valid]).all():
        raise FloatingPointError(f"{key}: a non-finite image value inside the valid voxels")
    metrics = F.unit_metrics(images, decoded, masks, record["level"], arm, state.cfg,
                             spacing=record["spacing_zyx_mm"], round_trip=round_trip)
    if arm == "J":
        t_image, t_labels = load_stack(R._local(state, R._unit_record(state, F.unit_key("T", label, seed))["stack"]))
        metrics["cross"] = F.cross_metrics(images, decoded, t_image, t_labels, masks, record["level"], state.cfg,
                                           spacing=record["spacing_zyx_mm"])
    direct = float(np.median(frame[np.asarray(masks["core"], bool) & valid]))
    if abs(direct - metrics["core_median_raw"]) > state.cfg["parity"]["readout_max_abs_raw"]:
        raise ValueError(f"{key}: the readout from the saved file differs from the generated slab")
    unit = {"key": key, "arm": arm, "case": label, "cohort": record["cohort"], "seed": int(seed),
            "status": "COMPLETE", "spec": spec, "noise_rho": rho, "mask_stream": spec["mask_stream"],
            "mask_release_t": spec.get("mask_release_t"), "batch": batch, "seconds": seconds, "peak_gib": peak,
            "stack": stack, "stack_sha256": file_sha256(state.output / stack),
            "noise_raw_sha256": R._tensor_sha(sampler.base_noise(seed)),
            "noise_used_sha256": R._tensor_sha(sampler.base_noise(seed, rho)),
            "source_sha256": R._tensor_sha(sampler.sources[spec["image"]]),
            "mask_latent_sha256": R._tensor_sha(sampler.mask_sources[spec["mask"]]),
            "support_cells": int(sampler.support["image_region"].sum()),
            "scenario_seeds": {"oedema": record["oedema"]["seed"],
                               "pieces": int(state.cfg["pieces"]["seed_base"]) + int(record["rank"])},
            "prompts": [list(p) for p in sampler.prompts[spec["scenario"]]],
            "release_map": None if arm != "J" else {
                "region": "footprint_C (the latent cells of U_C)", "voxels": int(masks["footprint_C"].sum()),
                "sha256": G.arrays_sha256({"footprint_C": np.asarray(masks["footprint_C"], bool)})},
            "label_provenance": ("synthetic, generated inside the release region from t = 501, the scenario outside"
                                 if arm == "J" else "the scenario mask through K1's codec (a condition, not a label)"),
            "direct_core_median_raw": direct, "metrics": metrics, "session": state.session, "tags": list(F.TAGS)}
    path = R._write_json(state, f"{stem}.json", unit)
    R._done(state, "unit", key, f"{stem}.json", "COMPLETE")
    R._publish(state, [state.output / stack, path])
    _progress(state, arm, seconds, batch, peak, metrics)
    return unit


def _short(value, digits=3):
    return "NA" if value is None else f"{value:.{digits}f}"


def _progress(state, arm, seconds, batch, peak, metrics):
    state.timings.setdefault("units", []).append(seconds)
    region = "Kc_T" if arm in ("T", "J") else "Kc"
    line = (f"  {arm}: {seconds:.0f} s, batch {batch}" + ("" if peak is None else f", peak {peak:.1f} GiB")
            + f"; median f over {region} {_short(metrics['medians'].get(region))}")
    if arm in ("T", "J"):
        line += f", over the pieces {_short(metrics['labels']['m_pi'])}"
    if arm == "J":
        line += f"; rho1 {_short(metrics['labels']['rho1'])}, rho3 {_short(metrics['labels']['rho3'])}"
    state.say(line)
    if len(state.timings["units"]) == 1:
        state.say(f"  projected time left: about {projected_hours(state):.1f} h (from this session's timings)")


def projected_hours(state):
    """Hours left for the planned units not yet complete, from this session's mean unit time (all units 50 steps)."""
    times = state.timings.get("units")
    if not times:
        return math.nan
    left = sum(1 for unit in F.planned_units(state.cfg, sorted(state.labels))
               if not R._complete(state, "unit", unit["key"]))
    return left * float(np.mean(times)) / 3600.0


# --------------------------------------------------------------------------------------------- summary ----

def _dig(metrics, keys):
    value = metrics
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


R1_QUANTITIES = {"L_Kc": ("medians", "Kc"), "v_bright_N5_ml": ("v_bright_ml", "N5"),
                 "tissue_D_mae": ("tissue", "D", "mae"), "tissue_D_pearson": ("tissue", "D", "pearson"),
                 "tissue_D_ssim": ("tissue", "D", "ssim"), "zeta": ("roughness", "zeta"),
                 "dark_dice_K": ("dark_dice_K",), "drift_far": ("drift_far",)}


def r1_differences(c_metrics, r1_metrics, seeds):
    """C − r1 SK per quantity, paired by seed and averaged (descriptive: dropping r1's union of three skeletons)."""
    out = {}
    for name, keys in R1_QUANTITIES.items():
        c = [_dig(c_metrics.get(("C", s)), keys) for s in seeds]
        r = [_dig(r1_metrics.get(str(s)), keys) for s in seeds]
        out[name] = {"C": F._mean(c), "r1_SK": F._mean(r), "C_minus_r1_SK": F._mean([F._diff(a, b) for a, b in zip(c, r)])}
    return out


def _margin(arm, row, rule):
    name, kind, (group, key) = PRIMARY[arm]
    value = row.get(name)
    if arm == "E":
        value = None if row.get("d_O") is None or row.get("d_off") is None else row["d_O"] - max(row["d_off"], 0.0)
    if value is None:
        return -math.inf
    bound = rule[group][key]
    return bound - value if kind == "at_most" else value - bound


def worst_cases(values, decisions, cfg):
    """Each arm's case nearest its threshold on the failing side (or the farthest past it), by its primary quantity
    over the arm's denominator; NA counts as the worst. The seed figures show these cases at every seed."""
    out = {}
    for arm in PRIMARY:
        entry = decisions.get(arm) or {}
        pool = entry.get("cases_pi") if arm in ("T", "J") and entry.get("cases_pi") else entry.get("cases") or []
        if not pool:
            continue
        margins = {label: _margin(arm, values[label][arm], cfg["decision"]) for label in pool}
        label = min(sorted(margins), key=lambda k: margins[k])
        out[arm] = {"case": label, "quantity": PRIMARY[arm][0], "margin": None if math.isinf(margins[label]) else margins[label]}
    return out


def summarize_folder(root, *, fetch=None):
    """The summary of a run folder from its saved files alone: locks, unit stacks read back and rescored, the labels.

    ``fetch`` (a resumed Colab session) downloads a listed file the folder lacks. Every unit's readouts are recomputed
    from its stack (J also against T's stack) and compared with its record. Returns the summary dict with the private
    keys ``_units`` and ``_geometry`` (``summarize`` removes them before writing).
    """
    path = R._files(root, fetch)
    config = json.loads(path("config.json").read_text(encoding="utf-8"))
    cfg = F.validate_config(config["EXP-2026-017"])
    seeds = cfg["seeds"]
    identity = json.loads(path("identity.json").read_text(encoding="utf-8"))
    index = R.read_index(path(INDEX))
    history = [json.loads(line) for line in path(INDEX).read_text(encoding="utf-8").splitlines() if line.strip()]
    phase_failures = {key: e.get("error") for (kind, key), e in index.items() if kind == "phase" and e["status"] == "FAILED"}
    vae_entry = index.get(("lock", "vae"))
    blocked = None
    if ("lock", "geometry") not in index:
        blocked = "phase G is not locked" + (f" ({phase_failures['G']})" if "G" in phase_failures else "")
    elif vae_entry is not None and vae_entry["status"] == "FAILED":
        blocked = "ID 1 of mask C did not pass the VAE round trip"
    elif "V" in phase_failures and vae_entry is None:
        blocked = f"phase V failed: {phase_failures['V']}"
    summary = {"experiment": cfg["experiment"], "run_tag": identity["run_tag"],
               "identity_sha256": identity["identity_sha256"], "git_sha": identity["git_sha"], "tags": list(F.TAGS),
               "phase_failures": phase_failures, "problems": [],
               "failure_history": [{"key": e["key"], "session": e["session"], "error": e.get("error")}
                                   for e in history if e["kind"] == "unit" and e["status"] == "FAILED"]}
    if ("lock", "geometry") not in index:
        status = {arm: "BLOCKED" for arm in F.ARMS}
        summary.update(status={"blocked": blocked, "arms": status}, decisions=F.decide({}, {}, status, cfg), cases={})
        return summary
    geometry = json.loads(path("geometry.json").read_text(encoding="utf-8"))
    labels = sorted(geometry["cases"])
    records, masks = {}, {}
    for label in labels:
        records[label] = json.loads(path(f"geometry/{label}.json").read_text(encoding="utf-8"))
        with np.load(path(f"geometry/{label}.npz")) as data:
            masks[label] = {key: data[key] for key in data.files}
        if G.arrays_sha256(masks[label]) != geometry["cases"][label]["arrays_sha256"]:
            summary["problems"].append(f"{label}: geometry arrays differ from the lock")
    vae_cases, r1_sk = {}, {}
    for label in labels:
        entry = index.get(("vae", label))
        if entry is not None and entry["status"] == "COMPLETE":
            vae_cases[label] = json.loads(path(entry["path"]).read_text(encoding="utf-8"))
            r1_sk[label] = json.loads(path(vae_cases[label]["r1_sk"]).read_text(encoding="utf-8"))["metrics"]
    locked_v = vae_entry is not None and vae_entry["status"] == "LOCKED"
    eligible = {label: vae_cases[label]["eligibility"] for label in labels} if locked_v else {}
    id1_rule = F.id1_lock({label: entry["check"] for label, entry in vae_cases.items()}, cfg)
    if vae_entry is not None:
        stored = json.loads(path(vae_entry["path"]).read_text(encoding="utf-8"))
        if (stored.get("id1_failed") != id1_rule["failed"] or stored.get("blocked_arms") != id1_rule["blocked_arms"]
                or sorted(stored.get("cases", {})) != sorted(vae_cases)):
            summary["problems"].append("vae.json: the ID 1 rule read from the case files differs from the lock")
    blocked_arms = id1_rule["blocked_arms"] if locked_v else {}
    planned = F.planned_units(cfg, labels)
    completed, failed, units, per_case, round_trips = set(), set(), {}, {}, {}
    for unit in planned:  # planned order: T before J of the same case and seed
        key, arm, label, seed = unit["key"], unit["arm"], unit["case"], unit["seed"]
        entry = index.get(("unit", key))
        if entry is None:
            continue
        if entry["status"] != "COMPLETE":
            failed.add(key)
            continue
        record = json.loads(path(entry["path"]).read_text(encoding="utf-8"))
        image, decoded = load_stack(path(record["stack"]))
        if label not in round_trips:
            round_trips[label] = load_stack(path(f"references/{label}_round_trip.npz"))[0]
        level, spacing = records[label]["level"], records[label]["spacing_zyx_mm"]
        metrics = F.unit_metrics(image, decoded, masks[label], level, arm, cfg, spacing=spacing,
                                 round_trip=round_trips[label])
        if arm == "J":
            t_key = F.unit_key("T", label, seed)
            if t_key in units:
                t_image, t_labels = load_stack(path(units[t_key]["stack"]))
                metrics["cross"] = F.cross_metrics(image, decoded, t_image, t_labels, masks[label], level, cfg,
                                                   spacing=spacing)
            else:
                summary["problems"].append(f"{key}: T of the same seed is not complete")
        if not R._same_metrics(metrics, record["metrics"]):
            summary["problems"].append(f"{key}: readouts from the file differ from the unit record")
        units[key] = dict(record, metrics=metrics)
        completed.add(key)
        per_case.setdefault(label, {})[(arm, seed)] = metrics
    status = F.arm_status(planned, completed, failed, blocked_run=blocked is not None, blocked_arms=blocked_arms)
    if vae_entry is None and blocked is None:
        status = {arm: "INCOMPLETE" for arm in F.ARMS}  # the denominators are not locked yet
    values = {label: F.case_values(per_case.get(label, {}), seeds) for label in labels}
    decisions = F.decide(values, eligible, status, cfg) if eligible else F.decide({}, {}, status, cfg)
    run_flags = {name: sorted(label for label, entry in vae_cases.items() if entry["r1"][name])
                 for name in ("PARITY_DRIFT", "PARENT_INPUT_DRIFT")}
    run_flags["PIECE_LOST_IN_VAE"] = sorted(label for label, entry in vae_cases.items()
                                            if entry["check"]["piece_lost_in_vae"])
    flag_table = F.flags(values, cfg, run_flags)
    missing = {}
    for unit in planned:
        if unit["key"] not in completed and unit["key"] not in failed:
            missing[unit["arm"]] = missing.get(unit["arm"], 0) + 1
    summary.update(
        status={"blocked": blocked, "arms": status, "planned_units": len(planned), "complete_units": len(completed),
                "failed_units": sorted(failed), "missing_units": missing, "blocked_arms": blocked_arms},
        decisions=decisions, proposed=F.proposed(decisions, flag_table) if not blocked else {}, flags=flag_table,
        vae={label: {key: entry["check"][key] for key in ("dice", "id1_ok_by_mask", "id2_ok", "id3_ok",
                                                           "piece_retention", "oedema_retention", "piece_lost_in_vae")}
             for label, entry in vae_cases.items()},
        id1_failed_by_mask=id1_rule["failed_by_mask"],
        eligibility=eligible, eligibility_input={label: entry["eligibility"] for label, entry in vae_cases.items()},
        floors={label: entry["floors"] for label, entry in vae_cases.items()},
        r1={label: {key: entry["r1"][key] for key in ("PARENT_INPUT_DRIFT", "source_latent", "mask_latent",
                                                       "round_trip_p99_f", "PARITY_DRIFT")}
            for label, entry in vae_cases.items()},
        r1_differences={label: r1_differences(per_case.get(label, {}), r1_sk[label], seeds) for label in r1_sk},
        cases={label: {"cohort": records[label]["cohort"], "level": records[label]["level"],
                       "scale": records[label]["scale"], "slab_start": records[label]["slab_start"],
                       "na": records[label]["na"], "values": values[label],
                       "regions_na": sorted(k for k, v in records[label]["regions"].items() if "na_reason" in v),
                       "oedema": {k: records[label]["oedema"].get(k) for k in ("target_ml", "in_slab_ml",
                                                                               "in_footprint_ml", "c", "d_mm",
                                                                               "generated_share")},
                       "pieces": {k: records[label]["pieces"].get(k) for k in ("in_slab_ml", "in_slab_components",
                                                                               "Pi_components", "cut_at_slab_share",
                                                                               "in_footprint_share")}}
               for label in labels},
        arms=_arm_summary(units),
        worst=worst_cases(values, decisions, cfg) if not blocked else {})
    summary["_units"] = units
    summary["_geometry"] = {label: (masks[label], records[label]) for label in labels}
    return summary


def _arm_summary(units):
    out = {}
    for arm in F.ARMS:
        records = [u for u in units.values() if u["arm"] == arm]
        if not records:
            continue
        median = lambda *keys, chosen=records: T._median([_dig(u["metrics"], keys) for u in chosen])
        out[arm] = {"units": len(records), "tissue_D_mae": median("tissue", "D", "mae"),
                    "tissue_D_pearson": median("tissue", "D", "pearson"), "tissue_D_ssim": median("tissue", "D", "ssim"),
                    "v_bright_N5_ml": median("v_bright_ml", "N5"), "seam": median("seam", "ratio"),
                    "drift_far": median("drift_far"), "zeta": median("roughness", "zeta"),
                    "dark_dice_K": median("dark_dice_K"), "a1": median("labels", "a1"),
                    "seconds_median": T._median([u.get("seconds") for u in records]),
                    "batches": sorted({u.get("batch") for u in records if u.get("batch") is not None}),
                    "peak_gib_max": max([u["peak_gib"] for u in records if u.get("peak_gib") is not None], default=None)}
    return out


def _round(value, digits=4):
    if isinstance(value, float):
        return round(value, digits) if math.isfinite(value) else None
    return value


def cases_table(summary):
    """One row per case and arm: the seed-paired values the labels read (CSV text)."""
    rows = []
    for label, case in sorted(summary.get("cases", {}).items()):
        for arm in F.ARMS:
            for name, value in sorted(case["values"].get(arm, {}).items()):
                rows.append({"case": label, "cohort": case["cohort"], "arm": arm, "quantity": name,
                             "value": _round(value)})
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=["case", "cohort", "arm", "quantity", "value"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def units_table(units):
    """One row per unit: its main readouts (CSV text)."""
    fields = ["key", "arm", "case", "seed", "seconds", "batch", "L_Kc", "L_Kc_T", "m_pi", "rho1", "rho3", "p3", "a1",
              "zeta", "seam", "drift_far", "v_bright_N5_ml", "tissue_D_pearson", "tissue_D_ssim"]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for key, unit in sorted(units.items()):
        m = unit["metrics"]
        writer.writerow({"key": key, "arm": unit["arm"], "case": unit["case"], "seed": unit["seed"],
                         "seconds": _round(unit.get("seconds"), 1), "batch": unit.get("batch"),
                         "L_Kc": _round(_dig(m, ("medians", "Kc"))), "L_Kc_T": _round(_dig(m, ("medians", "Kc_T"))),
                         "m_pi": _round(_dig(m, ("labels", "m_pi"))), "rho1": _round(_dig(m, ("labels", "rho1"))),
                         "rho3": _round(_dig(m, ("labels", "rho3"))), "p3": _round(_dig(m, ("labels", "p3"))),
                         "a1": _round(_dig(m, ("labels", "a1"))), "zeta": _round(_dig(m, ("roughness", "zeta"))),
                         "seam": _round(_dig(m, ("seam", "ratio"))), "drift_far": _round(m.get("drift_far")),
                         "v_bright_N5_ml": _round(_dig(m, ("v_bright_ml", "N5"))),
                         "tissue_D_pearson": _round(_dig(m, ("tissue", "D", "pearson"))),
                         "tissue_D_ssim": _round(_dig(m, ("tissue", "D", "ssim")))})
    return stream.getvalue()


def axis1_folder(root, reference, *, fetch=None, summary=None):
    """Axis 1 (``cavity_morphology``) on every complete unit of a run folder, against ``reference``; descriptive.

    ``summary`` is ``summarize_folder(root)``, computed here when None. Its checks (locks, geometry hashes, stacks
    rescored against their records) stand behind the stacks read here, and its problems are passed on. Each unit is
    scored on its stack in f units with the case's PRE level, with K = the case's pre-op core in the slab and the
    foreground = the valid voxels. ``reference`` is ``cavity_morphology.reference_table``. Run locally after the
    download; never on Colab.
    """
    from . import cavity_morphology as M

    path = R._files(root, fetch)
    summary = summarize_folder(root, fetch=fetch) if summary is None else summary
    geometry = summary.get("_geometry", {})
    scores = {}
    for _, unit in sorted(summary.get("_units", {}).items()):
        masks, record = geometry[unit["case"]]
        image, _ = load_stack(path(unit["stack"]))
        valid = np.asarray(masks["valid"], bool)
        scores.setdefault(unit["case"], {}).setdefault(unit["arm"], {})[int(unit["seed"])] = M.cavity_measures(
            np.where(valid, T.f_scale(image, record["level"]), np.nan), masks["core"], valid,
            record["spacing_zyx_mm"])
    cases = {}
    for label in sorted(scores):
        arms = {}
        for arm in F.ARMS:
            if arm in scores[label]:
                arms[arm] = dict(M.seed_mean(scores[label][arm], reference),
                                 per_seed={str(seed): scores[label][arm][seed] for seed in sorted(scores[label][arm])})
        cases[label] = {"cohort": geometry[label][1]["cohort"], "arms": arms}
    return {"note": "Axis 1, descriptive (no threshold, no decision). Reference = real post-op T1ce of the accepted "
                    "RHUH training roster with their own level, not VAE round trips; generated slabs use the PRE "
                    "level. The cavity is a dark-region proxy, not an expert label. LUMIERE cases are placed in the "
                    "RHUH reference.",
            "run_tag": summary.get("run_tag"), "identity_sha256": summary.get("identity_sha256"),
            "summary_problems": list(summary.get("problems", [])), "units": int(sum(
                len(seeds) for arms in scores.values() for seeds in arms.values())),
            "reference": reference, "cases": cases}


def axis1_lines(result):
    """Console lines: each measure's reference median [P5, P95], then each arm's seed means and percentiles."""
    from . import cavity_morphology as M

    lines = [(f"axis 1 | {result['run_tag']} | {result['units']} units | reference {result['reference']['size']} "
              f"real post-op slabs ({result['reference']['na_cases']} NA)")]
    for key in M.MEASURES:
        ref = result["reference"]["measures"][key]
        cells = []
        for label, case in result["cases"].items():
            for arm, entry in case["arms"].items():
                if key in entry["mean"]:
                    mark = "!" if key in entry["outside_p5_p95"] else ""
                    cells.append(f"{label}{arm} {entry['mean'][key]:.2f}(p{entry['percentile'][key]:.0f}{mark})")
        head = (f"{key:18s} real {ref['median']:.2f} [{ref['p5']:.2f}, {ref['p95']:.2f}] n{ref['n']}" if ref["n"]
                else f"{key:18s} real NA")
        lines.append(head + " | " + " ".join(cells))
    lines.append("! = seed mean outside the real P5-P95")
    return lines


def summarize(state):
    """Write the summary, tables, report and figures; publish them. Runs on a blocked run too."""
    summary = summarize_folder(state.output, fetch=state.drive.fetch)
    units, geometry = summary.pop("_units", {}), summary.pop("_geometry", {})
    stamp = Path(R._unique(state, f"summary_session{state.session}.json")).stem.replace("summary_", "")
    state.stamp = stamp
    files, figures = [], {"files": [], "layout_problems": []}
    if units:
        files_, problems = write_figures(state.output, summary, units, geometry, state.cfg, stamp,
                                         lambda relative: R._local(state, relative))
        files += files_
        figures = {"files": [R._rel(state, p) for p in files_], "layout_problems": problems}
    summary["figures"] = figures
    files.append(R._write_json(state, f"summary_{stamp}.json", summary))
    tables = state.output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    for name, text in ((f"cases_{stamp}.csv", cases_table(summary)), (f"units_{stamp}.csv", units_table(units))):
        (tables / name).write_text(text, encoding="utf-8")
        files.append(tables / name)
    report = state.output / f"report_{stamp}.md"
    report.write_text(report_text(summary), encoding="utf-8")
    files.append(report)
    R._publish(state, files)
    state.summary = summary
    return summary


# --------------------------------------------------------------------------------------------- figures ----

def _planes(masks, cfg):
    """Axial slab indices at the registered quantiles, and K's in-slab centroid for the coronal and sagittal cuts."""
    slices = masks["core"].shape[0]
    axial = [min(int(np.rint(q * (slices - 1))), slices - 1) for q in cfg["figures"]["axial_quantiles"]]
    centre = np.argwhere(masks["core"]).mean(axis=0)
    return axial, int(np.rint(centre[1])), int(np.rint(centre[2]))


def _panel(ax, image, contours, title, window, aspect=1.0):
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad("black")
    ax.imshow(np.ma.masked_invalid(image), cmap=cmap, vmin=window[0], vmax=window[1], interpolation="nearest",
              aspect=aspect)
    for mask, style, colour, width in contours:
        if mask is not None and np.asarray(mask).any():
            ax.contour(np.asarray(mask, float), levels=[0.5], colors=[colour], linestyles=[style], linewidths=width)
    if title:
        ax.set_title(title, fontsize=7, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])


def _class_contours(label_volume, style, width):
    """One outline per class present: ``[(mask, style, colour, width)]`` (a solid, dotted... line per class colour)."""
    if label_volume is None:
        return []
    volume = np.asarray(label_volume)
    return [(volume == c, style, colour, width) for c, colour in CLASS_COLOURS.items() if (volume == c).any()]


def _views(volume, axial, y, x, box):
    return R._cuts(volume, axial, y, x, box)


def _view_names(axial):
    return [f"axial, lát {k}" for k in axial] + ["coronal (z x3)", "sagittal (z x3)"]


def layout_problems(fig):
    """Text that leaves the figure, or a suptitle that overlaps a panel (checked without viewing the PNG)."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    whole, problems = fig.bbox, []
    texts = ([fig._suptitle] if fig._suptitle is not None else []) + [
        t for ax in fig.axes for t in (ax.title, ax._left_title, ax.xaxis.label, ax.yaxis.label) if t.get_text()]
    for t in texts:
        box = t.get_window_extent(renderer)
        if box.x0 < whole.x0 - 1 or box.x1 > whole.x1 + 1 or box.y0 < whole.y0 - 1 or box.y1 > whole.y1 + 1:
            problems.append(f"outside the figure: {t.get_text()[:40]!r}")
    if fig._suptitle is not None:
        top = fig._suptitle.get_window_extent(renderer)
        if any(ax.get_tightbbox(renderer).overlaps(top) for ax in fig.axes):
            problems.append("the title overlaps a panel")
    return problems


def _header_text(title, legend, figures, width):
    return "\n".join([*textwrap.wrap(title, width), *textwrap.wrap(legend, width),
                      f"cửa sổ f {figures['window_f'][0]}..{figures['window_f'][1]}"])


def _header_inches(text):
    """Room above the panels for a suptitle of ``text`` at 8 pt (about 0.16 inch a line, plus a margin)."""
    return 0.16 * (text.count("\n") + 1) + 0.35


def _legend():
    classes = "; ".join(f"{CLASS_NAMES[c]} {colour}" for c, colour in CLASS_COLOURS.items())
    return (f"màu theo lớp: {classes}. Nét liền: mặt nạ yêu cầu; nét chấm: mặt nạ giải mã (ở J: nhãn cuối do mô hình "
            "sinh); nét đứt trắng: K; chấm xám mảnh: dấu chân vùng sinh")


def grid_figure(path, rows, masks, cfg, *, title, footprint_key=None):
    """Rows of a case (an arm or a seed each), columns: 3 axial cuts, a coronal and a sagittal strip through K.

    ``rows`` is ``[(row caption, image raw, requested labels or None, decoded labels or None, footprint key)]``. Window
    f in ``figures.window_f`` for every panel. Returns ``(path, layout problems)``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = cfg["figures"]
    axial, y, x = _planes(masks, cfg)
    box = R._view_box(masks["footprint_C"] | masks["footprint_B"], figures["margin_mm"], masks["core"].shape)
    names = _view_names(axial)
    size = figures["panel_inches"]
    header_text = _header_text(title, _legend(), figures, 150)
    header = _header_inches(header_text)
    height = size * len(rows) + header + 0.5
    fig, axes = plt.subplots(len(rows), len(names), figsize=(size * len(names) + 1.2, height), squeeze=False)
    k_cuts = _views(masks["core"], axial, y, x, box)
    for r, (caption, image, requested, decoded, foot) in enumerate(rows):
        image_cuts = _views(image, axial, y, x, box)
        foot_cuts = _views(masks[foot or footprint_key or "footprint_C"], axial, y, x, box)
        requested_cuts = None if requested is None else _views(requested, axial, y, x, box)
        decoded_cuts = None if decoded is None else _views(decoded, axial, y, x, box)
        for c, view in enumerate(image_cuts):
            contours = [(k_cuts[c], "dashed", K_COLOUR, 0.9), (foot_cuts[c], "dotted", FOOT_COLOUR, 0.6)]
            contours += _class_contours(None if requested_cuts is None else requested_cuts[c], "solid", 1.1)
            contours += _class_contours(None if decoded_cuts is None else decoded_cuts[c], "dotted", 1.3)
            _panel(axes[r][c], view, contours, caption if c == 0 else "", figures["window_f"],
                   aspect=3.0 if c >= len(axial) else 1.0)
            if r == 0:
                axes[r][c].set_xlabel(names[c], fontsize=7)
                axes[r][c].xaxis.set_label_position("top")
    fig.suptitle(header_text, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 1 - header / height))
    problems = layout_problems(fig)
    fig.savefig(path, dpi=figures["dpi"])
    plt.close(fig)
    return path, problems


def whole_figure(path, rows, masks, cfg, *, title):
    """Whole axial slices (3 cuts) of the slab, one row per arm: ``rows`` is ``[(caption, image raw, requested)]``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = cfg["figures"]
    axial, _, _ = _planes(masks, cfg)
    box = R._view_box(masks["valid"], 6, masks["core"].shape)
    size = figures["panel_inches"] * 1.3
    header_text = _header_text(title, "Trong viền chấm xám: ảnh sinh; ngoài viền: PRE qua VAE (giải phẫu thật). Nét "
                               "đứt trắng: K; nét liền theo màu lớp: mặt nạ yêu cầu", figures, 115)
    header = _header_inches(header_text)
    height = size * len(rows) + header + 0.5
    fig, axes = plt.subplots(len(rows), len(axial), figsize=(size * len(axial) + 0.6, height), squeeze=False)
    for r, (caption, image, requested) in enumerate(rows):
        for c, k in enumerate(axial):
            contours = [(masks["core"][k][box], "dashed", K_COLOUR, 0.9),
                        (masks["footprint_C"][k][box], "dotted", FOOT_COLOUR, 0.6)]
            contours += _class_contours(None if requested is None else requested[k][box], "solid", 1.0)
            _panel(axes[r][c], image[k][box], contours, caption if c == 0 else "", figures["window_f"])
            if r == 0:
                axes[r][c].set_xlabel(f"axial, lát {k}", fontsize=7)
                axes[r][c].xaxis.set_label_position("top")
    fig.suptitle(header_text, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 1 - header / height))
    problems = layout_problems(fig)
    fig.savefig(path, dpi=figures["dpi"])
    plt.close(fig)
    return path, problems


def _row_caption(arm, unit, scenario_mask_name):
    prompts = unit.get("prompts") or []
    middle = prompts[len(prompts) // 2] if prompts else ["", ""]
    return "\n".join([CAPTION[arm], f"mặt nạ kịch bản: {scenario_mask_name}",
                      "prompt ảnh (lát giữa): " + textwrap.fill(middle[0], 46)])


def write_figures(output, summary, units, geometry, cfg, stamp, local):
    """Per case: the arm figure (seed in ``figures.seed``), J beside T, whole slices; per arm, its worst case at every
    seed; per case, the PRE round-trip reference (Drive only: its name carries ``_references``). Generated images
    only in the shown figures. Returns ``(files, layout problems)``."""
    seed = cfg["figures"]["seed"]
    folder = Path(output) / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    files, problems = [], []

    def stack_of(arm, label, s):
        unit = units.get(F.unit_key(arm, label, s))
        return None if unit is None else (unit, *load_stack(local(unit["stack"])))

    def scaled(image, record):
        return T.f_scale(image, record["level"])

    for label, (masks, record) in sorted(geometry.items()):
        cohort = record["cohort"]
        rows, whole = [], []
        for arm in F.ARMS:
            found = stack_of(arm, label, seed)
            if found is None:
                continue
            unit, image, decoded = found
            scenario = F.SCENARIO_MASK[arm]
            requested = masks[f"mask_{scenario}"]
            rows.append((_row_caption(arm, unit, scenario), scaled(image, record), requested, decoded,
                         f"footprint_{F.FOOTPRINT_OF[arm]}"))
            whole.append((CAPTION[arm], scaled(image, record), requested))
        if rows:
            out, found = grid_figure(folder / f"{label}_seed{seed}_{stamp}.png", rows, masks, cfg,
                                     title=f"{label} ({cohort}), seed {seed}: ảnh sinh của các nhánh")
            files.append(out)
            problems += [f"{out.name}: {p}" for p in found]
            out, found = whole_figure(folder / f"{label}_whole_slices_seed{seed}_{stamp}.png", whole, masks, cfg,
                                      title=f"{label} ({cohort}), seed {seed}: toàn lát axial của slab")
            files.append(out)
            problems += [f"{out.name}: {p}" for p in found]
        t, j = stack_of("T", label, seed), stack_of("J", label, seed)
        if t is not None and j is not None:
            pair = [("T: mặt nạ cố định\n(nét chấm: mặt nạ yêu cầu qua VAE)", scaled(t[1], record), masks["mask_T"],
                     t[2], "footprint_C"),
                    ("J: thả ở t = 501\n(nét chấm: nhãn cuối do mô hình sinh;\nchấm xám: vùng thả)", scaled(j[1], record),
                     masks["mask_T"], j[2], "footprint_C")]
            out, found = grid_figure(folder / f"{label}_J_vs_T_seed{seed}_{stamp}.png", pair, masks, cfg,
                                     title=f"{label} ({cohort}), seed {seed}: J cạnh T, cùng kịch bản và cùng nhiễu")
            files.append(out)
            problems += [f"{out.name}: {p}" for p in found]
        try:
            ref = load_stack(local(f"references/{label}_round_trip.npz"))[0]
        except FileNotFoundError:
            ref = None
        if ref is not None:
            out, found = grid_figure(folder / f"{label}_references_{stamp}.png",
                                     [("PRE round trip\n(ảnh thật đã qua VAE)", scaled(ref, record), None, None,
                                       "footprint_C")], masks, cfg,
                                     title=f"{label}: tham chiếu PRE round trip (chỉ lưu Drive, không hiện)")
            files.append(out)
            problems += [f"{out.name}: {p}" for p in found]
    for arm, entry in sorted(summary.get("worst", {}).items()):
        label = entry["case"]
        masks, record = geometry[label]
        rows = []
        for s in cfg["seeds"]:
            found = stack_of(arm, label, s)
            if found is not None:
                unit, image, decoded = found
                rows.append((f"{arm}, seed {s}", scaled(image, record), masks[f"mask_{F.SCENARIO_MASK[arm]}"], decoded,
                             f"footprint_{F.FOOTPRINT_OF[arm]}"))
        if rows:
            out, found = grid_figure(folder / f"{arm}_worst_{label}_seeds_{stamp}.png", rows, masks, cfg,
                                     title=f"{arm}: ca {label} ({record['cohort']}) gần ngưỡng nhất về phía không đạt "
                                           f"theo {entry['quantity']}, cả 3 seed")
            files.append(out)
            problems += [f"{out.name}: {p}" for p in found]
    return files, problems


# ----------------------------------------------------------------------------------------------- report ----

def _fmt(value, digits=3):
    return R._fmt(value, digits)


def report_text(summary):
    """A short Vietnamese report of the labels, flags and per-case numbers (no patient ID)."""
    lines = [f"# EXP-2026-017 — {summary['run_tag']}", "",
             "Chẩn đoán chỉ suy luận trên K1, 7 ca phát triển (3 RHUH, 4 LUMIERE). Mặt nạ là kịch bản tổng hợp (điều",
             "kiện), nhãn cuối của J là nhãn tổng hợp, không phải nhãn thật. Không đọc ảnh hay nhãn sau mổ.",
             "Nhãn cuối chờ researcher xem ảnh.", ""]
    status = summary.get("status", {})
    if status.get("blocked"):
        lines += [f"**BLOCKED:** {status['blocked']}", ""]
    if status.get("blocked_arms"):
        lines += ["**Nhánh bị chặn ở pha V:** " + "; ".join(f"{arm}: {why}" for arm, why in
                                                          sorted(status["blocked_arms"].items())), ""]
    lines += ["## Nhãn theo luật đã khóa", "", "| Nhánh | Nhãn | rET | n (n_Π) | Giữ khoang | Đề xuất | Chấm sáng |",
              "|---|---|---|---|---|---|---|"]
    proposed = summary.get("proposed") or {}
    for arm, entry in summary.get("decisions", {}).items():
        n = f"{entry.get('n', 0)}" + (f" ({entry['n_pi']})" if "n_pi" in entry else "")
        bright = (entry.get("bright") or {}).get("label", "—")
        lines.append(f"| {arm} | {entry.get('label')} | {entry.get('ret', '—')} | {n} | "
                     f"{entry.get('keeps_cavity', '—')} | {', '.join((proposed.get(arm) or {}).get('proposed', [])) or '—'} "
                     f"| {bright} |")
    flags = summary.get("flags") or {}
    run_flags = flags.get("run", {})
    lines += ["", "Cờ của run: " + "; ".join(f"{k}: {', '.join(v) or 'không'}" for k, v in run_flags.items())]
    for arm in F.ARMS:
        if arm in flags:
            lines.append(f"- {arm}: SEAM {', '.join(flags[arm]['SEAM']) or 'không'}; ANCHOR_DRIFT "
                         f"{', '.join(flags[arm]['ANCHOR_DRIFT']) or 'không'}")
    lines.append(f"- Đơn vị: {status.get('complete_units', 0)}/{status.get('planned_units', 0)} xong; thiếu "
                 f"{status.get('missing_units') or {}}; hỏng {status.get('failed_units') or []}")
    if summary.get("failure_history"):
        lines.append(f"- Lượt từng hỏng (kể cả đã chạy lại): {[e['key'] for e in summary['failure_history']]}")
    if summary.get("problems"):
        lines += ["", "Vấn đề khi đọc lại file:"] + [f"- {p}" for p in summary["problems"]]
    if summary.get("vae"):
        lines += ["", "## Pha V: mặt nạ kịch bản qua codec của K1 (Dice theo lớp) và mẫu số khóa bằng đầu vào", "",
                  "| Ca | ID1 C / E / T | ID2 slab / dấu chân | ID3 | Nhiễu như r1 | P99 round trip (f) | Loại khỏi |",
                  "|---|---|---|---|---|---|---|"]
        for label, entry in sorted(summary["vae"].items()):
            d, r1 = entry["dice"], summary["r1"][label]
            excluded = summary.get("eligibility_input", {}).get(label, {})  # shown even when the lock failed
            out = "; ".join(f"{k}: {', '.join(v)}" for k, v in excluded.items() if v) or "—"
            lines.append(f"| {label} | {_fmt(d['ID1_C'])} / {_fmt(d['ID1_E'])} / {_fmt(d['ID1_T'])} | "
                         f"{_fmt(d['ID2_slab'])} / {_fmt(d['ID2_footprint'])} | "
                         f"{_fmt(d['ID3_slab'])} | {_fmt(not r1['PARENT_INPUT_DRIFT'])} | "
                         f"{_fmt(r1['round_trip_p99_f'], 4)} | {out} |")
        lines += ["", ("Luật ID 1 (rev 4): mặt nạ C không đạt ở bất kỳ ca nào thì cả run BLOCKED; mặt nạ E hoặc T "
                       "không đạt ở một ca thì nhánh dùng mặt nạ đó (E; hoặc T và J) là NA ở ca đó, từ hai ca thì các "
                       "nhánh đó BLOCKED. Ngưỡng Dice 0,8 cho mọi lớp.")]
    if summary.get("cases"):
        lines += ["", "## Từng ca (đơn vị f; trung bình 3 seed của hiệu ghép theo seed)", "",
                  "| Ca | L_C | Z−C | ζ_C | r_z | r_yx | B−C | σ_B | E−C | d_O | d_off | T−C | m_T(Π) | Δ_Π | Δ_ctrl |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for label, case in sorted(summary["cases"].items()):
            v = case["values"]
            lines.append(f"| {label} | {_fmt(v['C']['L'])} | {_fmt(v['Z']['L_minus_C'])} | {_fmt(v['Z']['zeta_C'])} | "
                         f"{_fmt(v['Z']['r_z'])} | {_fmt(v['Z']['r_yx'])} | {_fmt(v['B']['L_minus_C'])} | "
                         f"{_fmt(v['B']['seam'])} | {_fmt(v['E']['L_minus_C'])} | {_fmt(v['E']['d_O'])} | "
                         f"{_fmt(v['E']['d_off'])} | {_fmt(v['T']['L_minus_C'])} | {_fmt(v['T']['m_pi'])} | "
                         f"{_fmt(v['T']['delta_pi'])} | {_fmt(v['T']['delta_ctrl'])} |")
        lines += ["", "## J so với T (mốc codec là T)", "",
                  ("| Ca | ρ1 J (T) | a1 J−T | ρ3 J (T) | p3 J (T) | κ3 J (T) | b3 J | m(Π) J / T | V3_off ml | hiệu ảnh "
                   "| hiệu nhãn | drift_out ml gần / xa |"), "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for label, case in sorted(summary["cases"].items()):
            j = case["values"]["J"]
            lines.append(f"| {label} | {_fmt(j['rho1'])} ({_fmt(j['rho1_T'])}) | {_fmt(j['a1_gain'])} | "
                         f"{_fmt(j['rho3'])} ({_fmt(j['rho3_T'])}) | {_fmt(j['p3'])} ({_fmt(j['p3_T'])}) | "
                         f"{_fmt(j['kappa3'])} ({_fmt(j['kappa3_T'])}) | {_fmt(j['b3'])} | {_fmt(j['m_pi'])} / "
                         f"{_fmt(j['m_pi_T'])} | {_fmt(j['v3_off_ml'])} | {_fmt(j['image_effect'])} | "
                         f"{_fmt(j['label_effect'])} | {_fmt(j['drift_out_band_ml'])} / {_fmt(j['drift_out_far_ml'])} |")
        lines += ["", "## Từng nhánh (trung vị qua ca và seed; mô tả)", "",
                  "| Nhánh | MAE mô D | Pearson D | SSIM D | Chấm sáng N5 ml | Đường nối | Trôi xa | ζ | Dice tối–K | a1 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for arm, e in summary.get("arms", {}).items():
            lines.append(f"| {arm} | {_fmt(e['tissue_D_mae'])} | {_fmt(e['tissue_D_pearson'])} | "
                         f"{_fmt(e['tissue_D_ssim'])} | {_fmt(e['v_bright_N5_ml'])} | {_fmt(e['seam'])} | "
                         f"{_fmt(e['drift_far'])} | {_fmt(e['zeta'])} | {_fmt(e['dark_dice_K'])} | {_fmt(e['a1'])} |")
    if summary.get("r1_differences"):
        lines += ["", "## C so với r1 SK (bỏ hợp ba khung; mô tả)", "", "| Ca | " + " | ".join(R1_QUANTITIES) + " |",
                  "|---" * (len(R1_QUANTITIES) + 1) + "|"]
        for label, entry in sorted(summary["r1_differences"].items()):
            lines.append(f"| {label} | " + " | ".join(_fmt(entry[name]["C_minus_r1_SK"]) for name in R1_QUANTITIES) + " |")
    if summary.get("worst"):
        lines += ["", "Ca xem ở cả 3 seed (gần ngưỡng nhất về phía không đạt): "
                  + "; ".join(f"{arm} {e['case']} theo {e['quantity']}" for arm, e in sorted(summary["worst"].items()))]
    if (summary.get("figures") or {}).get("layout_problems"):
        lines += ["", "Hình có chữ tràn hoặc đè: " + "; ".join(summary["figures"]["layout_problems"])]
    lines += ["", "Ngưỡng là ngưỡng kỹ thuật khóa trước khi chạy, không phải ngưỡng lâm sàng. n = 7 ca phát triển, đã",
              "dùng nhiều vòng; không có khoảng tin cậy và chưa có chuyên gia đánh giá mù. Mọi đơn vị đã lên kế hoạch",
              "đều chạy, kể cả ở ca bị loại khỏi mẫu số vì đầu vào (ảnh vẫn để xem).", ""]
    return "\n".join(lines)


def show(state):
    """Print the readings and display the generated figures (never the reference figures)."""
    summary = getattr(state, "summary", None) or summarize(state)
    print(report_text(summary))
    try:
        from IPython.display import Image, display
    except ImportError:
        return summary
    for path in sorted((state.output / "figures").glob(f"*_{state.stamp}.png")):
        if "_references" not in path.name:
            display(Image(filename=str(path)))
    return summary


def publish_pending(state):
    """Write the SHA-256 manifest of every run file, then sync and confirm everything on Drive (server MD5)."""
    return R.publish_pending(state)
