"""EXP-2026-016 on Colab: bind the parents read only, run phases G, R, CORE and SE with resume, summarize and publish.

Card ``experiments/registry/EXP-2026-016.md``; notebook ``notebooks/RHUH_GBM_Colab_k1_skeleton_test.ipynb``. The
notebook only calls ``prepare``, ``run_phase``, ``summarize``, ``show`` and ``publish_pending``.

- Parents are read only: K1's record and weights (SHA-256 against the config), test_r1's record (SHA-256), LUMIERE
  r2's development exports (``e_series.accepted_development_pairs``) and the RHUH validation exports through the
  mount. Only the pre-op keys of an export are loaded; no post-op value is read.
- Phase G (CPU) rebuilds test_r1's inputs, which must equal test_r1's record, and locks the geometry before any GPU
  output. R runs on test_r1's arm A and is checked against test_r1 (block above 0.10 f). CORE runs N0, SK and SS
  case by case; SE last.
- Every unit is saved as a frame slab (``pilot.save_stack``), read back and scored from the file; its record and a
  line of ``completed.jsonl`` follow, and all three go to Drive (``DriveRun``, server MD5). A resumed session keeps
  every completed unit; files listed as complete are fetched, never rewritten. File names carry the session.
- A failure is recorded with its traceback and blocks the run; a resume retries it. A failed parity stays failed.

Outputs are synthetic, scenario-conditioned images of development cases, not forecasts and not labels.
"""
import hashlib
import json
import math
import re
import subprocess
import textwrap
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import skeleton_geometry as G
from . import skeleton_test as T
from .manifest import canonical_json, file_sha256, write_once_json
from .pilot import load_stack, save_stack

CODE = ("sampling.py", "localized_wiring.py", "cavity_test.py", "e_eval.py", "pilot.py", "scaffold.py",
        "cavity_level.py", "skeleton_geometry.py", "skeleton_test.py", "skeleton_test_run.py", "model.py",
        "overfit.py", "representation.py", "working_grid.py", "text.py", "cavity_targets.py", "stage3.py",
        "drive_api.py", "z_regularization.py", "codec.py", "controls.py")
PRE_KEYS = ("pre_image", "pre_label", "pre_foreground", "frame_affine")
INDEX = "completed.jsonl"
CAVITY_ID = 1


@dataclass
class SkeletonRun:
    """One run's state. ``labels`` maps V1..V7 to ``(cohort, item)``; items are private and never printed."""

    cfg: dict
    frozen: dict
    run_tag: str
    output: Path
    drive: object
    repo: Path
    labels: dict
    load_arrays: Callable
    test_record: dict
    identity: dict
    grid: dict
    say: Callable = print
    models: dict | None = None
    text_config: dict | None = None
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


# ------------------------------------------------------------------------------------------------- files ----

def _rel(state, path):
    return Path(path).resolve().relative_to(state.output.resolve()).as_posix()


def _json_sha(obj):
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _tensor_sha(tensor):
    value = np.ascontiguousarray(tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else tensor)
    digest = hashlib.sha256(f"{value.dtype.str}|{value.shape}|".encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def _unique(state, relative):
    """``relative``, or with ``_2``, ``_3``... before the suffix when that file exists: nothing is overwritten."""
    path = Path(relative)
    candidate, number = path, 1
    while (state.output / candidate).exists():
        number += 1
        candidate = path.with_name(f"{path.stem}_{number}{path.suffix}")
    return candidate.as_posix()


def _write_json(state, relative, obj):
    """Write a new JSON file under the run; never replaces one."""
    path = state.output / relative
    if path.exists():
        raise FileExistsError(f"{relative} exists: a run file is never rewritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    return path


def _done(state, kind, key, relative, status, **extra):
    """Append one line to ``completed.jsonl`` (the last line of a key wins on resume)."""
    entry = {"kind": kind, "key": str(key), "status": status, "path": relative, "session": state.session,
             "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}
    with (state.output / INDEX).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry, sort_keys=True) + "\n")
    state.completed[(kind, str(key))] = entry
    return entry


def _publish(state, paths):
    """Send files and the index to Drive; never raises (failures wait in the next sync and in ``publish_pending``)."""
    report = state.drive.sync([*[Path(p) for p in paths], state.output / INDEX])
    if report.get("failed"):
        state.say(f"Drive: {len(report['failed'])} file(s) wait for the next upload ({next(iter(report['failed']))})")
    return report


def _local(state, relative):
    """The local copy of a run file, fetched from Drive (MD5 checked) when this session lacks it."""
    path = state.output / relative
    return path if path.exists() else state.drive.fetch(relative)


def _failure(state, phase, error):
    relative = _unique(state, f"failures/{phase}_session{state.session}.txt")
    path = state.output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(traceback.format_exception(type(error), error, error.__traceback__)), encoding="utf-8")
    return path


def read_index(path):
    """``{(kind, key): last entry}`` of a ``completed.jsonl``."""
    index = {}
    path = Path(path)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                index[(entry["kind"], entry["key"])] = entry
    return index


def _complete(state, kind, key):
    entry = state.completed.get((kind, str(key)))
    return entry is not None and entry["status"] in ("COMPLETE", "LOCKED")


# ---------------------------------------------------------------------------------------------- identity ----

def validate_run_tag(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value) is None:
        raise ValueError("RUN_TAG must be a plain name without slashes or spaces")
    return value


def load_frozen(repo, cfg):
    """The frozen parent configs, read only."""
    return {name: json.loads((Path(repo) / path).read_text(encoding="utf-8"))
            for name, path in cfg["frozen_configs"].items()}


def build_identity(cfg, frozen, run_tag, repo, parents):
    """What a resumed session must share with the first one: configs, code, commit and parent hashes."""
    repo = Path(repo)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=False)
    identity = {"experiment": cfg["experiment"], "version": T.VERSION, "run_tag": run_tag,
                "config_sha256": _json_sha(cfg), "frozen_sha256": {k: _json_sha(v) for k, v in sorted(frozen.items())},
                "code_sha256": {f"rhuh_synthesis/{name}": file_sha256(repo / "rhuh_synthesis" / name) for name in CODE
                                if (repo / "rhuh_synthesis" / name).is_file()},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "git_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
                "parents": dict(sorted(parents.items())), "scope": cfg["scope"], "tags": list(T.TAGS)}
    identity["identity_sha256"] = _json_sha(identity)
    return identity


def new_state(*, cfg, frozen, run_tag, output, drive, repo, labels, load_arrays, test_record, parents, grid,
              resume=False, say=print, hardware=None):
    """The run state with its identity, index and session file. A new run refuses an output with files; a resumed
    one fetches the identity and index from Drive and refuses another identity."""
    validate_run_tag(run_tag)
    output = Path(output).resolve()
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("RUN_TAG already has local results: keep them, choose a new RUN_TAG or resume")
    output.mkdir(parents=True, exist_ok=True)
    identity = build_identity(cfg, frozen, run_tag, repo, parents)
    state = SkeletonRun(cfg=cfg, frozen=frozen, run_tag=run_tag, output=output, drive=drive, repo=Path(repo),
                        labels=dict(labels), load_arrays=load_arrays, test_record=test_record, identity=identity,
                        grid=dict(grid), say=say, resumed=bool(resume), hardware=dict(hardware or {}))
    files = []
    if resume:
        stored = json.loads(_local(state, "identity.json").read_text(encoding="utf-8"))
        if stored != identity:
            differ = sorted(k for k in set(stored) | set(identity) if stored.get(k) != identity.get(k))
            raise ValueError(f"A resumed run must keep its identity; it differs in {differ}: use a new RUN_TAG")
        _local(state, INDEX)
        state.completed = read_index(output / INDEX)
        state.session = 1 + sum(1 for kind, _ in state.completed if kind == "session")
        parity = state.completed.get(("lock", "parity"))
        if parity is not None and parity["status"] == "FAILED":
            state.blocked = "R parity with test_r1 failed in an earlier session"
    else:
        files.append(write_once_json(output / "config.json", {"EXP-2026-016": cfg, "frozen": frozen})[0])
        files.append(write_once_json(output / "identity.json", identity)[0])
    session = {"session": state.session, "resumed": state.resumed, "hardware": state.hardware,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    files.append(_write_json(state, f"sessions/session_{state.session}.json", session))
    _done(state, "session", state.session, f"sessions/session_{state.session}.json", "COMPLETE")
    _publish(state, files)
    say(f"Session {state.session} of {run_tag}" + (" (resumed: completed units are kept)" if resume else ""))
    return state


def prepare(*, api, repo_root, run_tag, resume=False, drive_rhuh="/content/drive/MyDrive/RHUH-GBM",
            local_root="/content/k1_skeleton", say=print, load_models=True):
    """Bind the parents read only, build the roster, open the run folder and load the models (Colab)."""
    from .drive_api import DriveInventory, DriveRun
    from .e_series import accepted_development_pairs, heldout_labels, rhuh_training_members
    from .lumiere_scaffold_check import verified_split
    from .pilot import accepted_patients, local_copies

    repo = Path(repo_root).resolve()
    cfg = T.load_config(repo)
    frozen = load_frozen(repo, cfg)
    validate_run_tag(run_tag)
    local_root = Path(local_root).resolve()
    inventory = DriveInventory(api)
    base, parent = tuple(cfg["output"]["drive_base"]), cfg["parent"]
    expect = tuple(cfg["output"]["expect_in_base"])

    say("Parents (read only): K1 record and weights, test_r1 record")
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
               "test_r1_record_sha256": parent["test_r1"]["record_sha256"], "lumiere_split_sha256": lumiere_split_sha}
    representation = frozen["EXP-2026-001"]["representation"]
    hardware = gpu_information()
    state = new_state(cfg=cfg, frozen=frozen, run_tag=run_tag, output=local_root / run_tag, drive=drive, repo=repo,
                      labels=labels, load_arrays=load_arrays, test_record=test_record, parents=parents,
                      grid={"crop_mm": representation["crop_mm"], "out_px": representation["out_px"]},
                      resume=resume, say=say, hardware=hardware)
    if load_models:
        state.models, state.text_config = load_k1(state, weights, k1_record)
        total = hardware.get("total_gib") or 0.0
        state.batch = cfg["batch"]["large"] if total >= cfg["batch"]["large_gpu_gib"] else cfg["batch"]["small"]
        say(f"Models ready on {hardware.get('device')} ({total:.0f} GiB): starting batch {state.batch} slice pairs")
    return state


def gpu_information():
    import torch

    if not torch.cuda.is_available():
        return {"device": "cpu", "total_gib": None, "torch": torch.__version__, "cuda": None}
    props = torch.cuda.get_device_properties(0)
    return {"device": props.name, "total_gib": props.total_memory / 2**30, "torch": torch.__version__,
            "cuda": torch.version.cuda}


def load_k1(state, weights, k1_record):
    """K1 in fp32 (``overfit.load_trained_unet``, SHA-256 checked), the SD 1.5 VAE and CLIP, the frozen DDIM."""
    import torch
    from diffusers import AutoencoderKL
    from huggingface_hub import hf_hub_download
    from transformers import CLIPTextModel, CLIPTokenizer

    from StableDiffusion.Our_UNet import UNet2DConditionModel

    from .cavity_targets import text_config_for
    from .model import reference_ddim_scheduler, scheduler_mismatches
    from .overfit import load_trained_unet
    from .stage3 import clip_encoder, load_reference_unet

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    names, exp001 = state.cfg["models"], state.frozen["EXP-2026-001"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = hf_hub_download(names["msf_repo"], names["msf_file"])
    unet4, _ = load_reference_unet(UNet2DConditionModel, UNet2DConditionModel.load_config(names["sd_repo"],
                                                                                          subfolder="unet"), checkpoint)
    if unet4 is None:
        raise ValueError("The author checkpoint keys do not match the vendored UNet")
    unet, report = load_trained_unet(unet4, weights, device=device)
    del unet4
    if device == "cuda":
        torch.cuda.empty_cache()
    if report["sha256"] != state.cfg["parent"]["k1"]["weights_sha256"] or report["sha256"] != k1_record["weights"]["sha256"]:
        raise ValueError("K1's loaded weights differ from the registered SHA-256")
    vae = AutoencoderKL.from_pretrained(names["sd_repo"], subfolder="vae").to(device).eval().requires_grad_(False)
    tokenizer = CLIPTokenizer.from_pretrained(names["sd_repo"], subfolder="tokenizer")
    encoder = CLIPTextModel.from_pretrained(names["sd_repo"], subfolder="text_encoder").to(device).eval()
    encoder.requires_grad_(False)
    scheduler = reference_ddim_scheduler()
    if scheduler_mismatches(scheduler):
        raise ValueError("The DDIM scheduler differs from the frozen one")
    text_config = text_config_for(exp001["text"], state.frozen["EXP-2026-010"]["text_class_names"])
    models = {"unet": unet, "vae": vae, "scheduler": scheduler, "encode_text": clip_encoder(tokenizer, encoder, device),
              "codec": exp001["representation"]["mask_codec"], "crop_mm": state.grid["crop_mm"],
              "out_px": state.grid["out_px"], "device": device,
              "num_inference_steps": exp001["sampling"]["num_inference_steps"],
              "guidance_scale": exp001["sampling"]["guidance_scale"], "weights": report}
    return models, text_config


# ------------------------------------------------------------------------------------------------ phases ----

def run_phase(state, phase):
    """Notebook helper: run one phase unless the run is blocked; a failure is recorded with its traceback and blocks
    the run (a resumed session retries it, except a failed parity)."""
    functions = {"G": phase_g, "R": phase_r, "CORE": phase_core, "SE": phase_se}
    if phase not in functions:
        raise ValueError(f"Unknown phase {phase!r}")
    if state.blocked:
        state.say(f"{phase}: not run, the run is blocked ({state.blocked})")
        return None
    began = time.perf_counter()
    try:
        result = functions[phase](state)
    except Exception as error:  # noqa: BLE001 - recorded with its traceback; the readings become BLOCKED
        trace = _failure(state, phase, error)
        state.blocked = state.blocked or f"{phase} failed: {type(error).__name__}: {str(error)[:300]}"
        status = {"phase": phase, "status": "FAILED", "error": f"{type(error).__name__}: {error}"[:600],
                  "traceback": _rel(state, trace), "seconds": time.perf_counter() - began}
        path = _write_json(state, _unique(state, f"phases/{phase}_session{state.session}.json"), status)
        _done(state, "phase", phase, _rel(state, path), "FAILED", error=status["error"][:300])
        _publish(state, [trace, path])
        state.say(f"{phase}: FAILED ({type(error).__name__}: {str(error)[:200]}); traceback {_rel(state, trace)}")
        return None
    status = {"phase": phase, "status": "COMPLETE", "seconds": time.perf_counter() - began}
    path = _write_json(state, _unique(state, f"phases/{phase}_session{state.session}.json"), status)
    _done(state, "phase", phase, _rel(state, path), "COMPLETE")
    _publish(state, [path])
    state.timings[phase] = status["seconds"]
    state.say(f"{phase}: complete in {status['seconds']:.0f} s")
    return result


def _locked_case(state, label, lock):
    """A case's masks and record from the locked files, checked against ``geometry.json``."""
    entry = lock["cases"].get(label)
    with np.load(_local(state, f"geometry/{label}.npz")) as data:
        masks = {key: data[key] for key in data.files}
    record = json.loads(_local(state, f"geometry/{label}.json").read_text(encoding="utf-8"))
    if entry is None or G.arrays_sha256(masks) != entry["arrays_sha256"] or _json_sha(record) != entry["record_sha256"]:
        raise ValueError(f"{label}: the locked geometry files differ from geometry.json")
    return masks, record


def _write_geometry(state, label, masks, record):
    """A case's geometry files before the lock. A file left by an interrupted session is kept only when equal."""
    npz, sidecar = state.output / f"geometry/{label}.npz", f"geometry/{label}.json"
    npz.parent.mkdir(parents=True, exist_ok=True)
    if npz.exists():
        with np.load(npz) as data:
            if G.arrays_sha256({key: data[key] for key in data.files}) != record["arrays_sha256"]:
                raise FileExistsError(f"geometry/{label}.npz exists with other arrays: use a new RUN_TAG")
    else:
        with npz.open("xb") as stream:
            np.savez_compressed(stream, **masks)
    path = state.output / sidecar
    if path.exists():
        if _json_sha(json.loads(path.read_text(encoding="utf-8"))) != _json_sha(record):
            raise FileExistsError(f"{sidecar} exists with another record: use a new RUN_TAG")
    else:
        _write_json(state, sidecar, record)
    return [npz, path]


def phase_g(state):
    """Rebuild test_r1's inputs (checked equal), the geometry and the dark-fill baseline of every case; lock them.

    A resumed session rebuilds and checks test_r1's inputs, and takes the geometry from the locked files (SHA-256
    checked against the lock); the identity already holds the code that built them.
    """
    from .cavity_test import test_inputs

    cfg, seeds = state.cfg, state.cfg["seeds"]
    exp010, d2 = state.frozen["EXP-2026-010"], state.frozen["EXP-2026-008_d2"]
    locked = _complete(state, "lock", "geometry")
    lock = json.loads(_local(state, "geometry.json").read_text(encoding="utf-8")) if locked else None
    rebuilt, entries, files = {}, {}, []
    for rank, label in enumerate(sorted(state.labels)):
        cohort, item = state.labels[label]
        arrays = state.load_arrays(label)
        inputs = test_inputs(arrays, exp010["test"], d2, rank)
        rebuilt[label] = {"cohort": cohort, "item": item, "slab_start": inputs["slab_start"], "level": inputs["level"]}
        if lock is not None:
            masks, record = _locked_case(state, label, lock)
            state.cache[label] = {"masks": masks, "record": record, "inputs": inputs}
            continue
        masks, record = G.case_geometry(arrays, inputs["slab_start"], inputs["slices"], level=inputs["level"],
                                        rank=rank, cfg=cfg, crop_mm=state.grid["crop_mm"], out_px=state.grid["out_px"],
                                        edit_region=inputs["image_region"])
        zs = slice(inputs["slab_start"], inputs["slab_start"] + inputs["slices"])
        baseline = {arm: T.unit_metrics(image, masks, inputs["level"], arm, cfg, spacing=record["spacing_zyx_mm"])
                    for arm, image in G.dark_fill(np.asarray(arrays["pre_image"])[zs], masks,
                                                  inputs["level"]["mu"]).items()}
        record.update(label=label, cohort=cohort, rank=rank, baseline={
            "note": "pre-op slab with the arm's skeleton set to mu (f = 0): a CPU baseline, not a generation",
            "comparisons": T.case_comparisons({arm: {s: m for s in seeds} for arm, m in baseline.items()}, seeds),
            "medians": {arm: m["medians"] for arm, m in baseline.items()},
            "dice": {arm: m["dice"] for arm, m in baseline.items()}})
        state.cache[label] = {"masks": masks, "record": record, "inputs": inputs}
        entries[label] = {"arrays_sha256": record["arrays_sha256"], "record_sha256": _json_sha(record),
                          "arms": record["arms"], "na": record["na"]}
        state.say(f"G {label} ({cohort}): arms {record['arms']}, NA {record['na'] or 'none'}; "
                  f"K in slab {record['K']['in_slab_ml']} ml, U {record['U']['in_slab_ml']} ml")
    problems = T.check_inputs(rebuilt, state.test_record, cfg)
    if problems:
        raise ValueError("Inputs rebuilt here differ from test_r1: " + "; ".join(problems))
    if lock is not None:
        if sorted(lock["cases"]) != sorted(state.labels):
            raise ValueError("The locked geometry holds another roster")
        state.say("G: test_r1's inputs rebuilt and equal; geometry taken from the lock (SHA-256 checked)")
        return lock
    for label in sorted(state.labels):  # written only once every case matches test_r1
        files += _write_geometry(state, label, state.cache[label]["masks"], state.cache[label]["record"])
    lock = {"cases": entries, "code_sha256": state.identity["code_sha256"]["rhuh_synthesis/skeleton_geometry.py"],
            "note": "locked before any GPU output"}
    path = _write_json(state, "geometry.json", lock)
    _done(state, "lock", "geometry", "geometry.json", "LOCKED")
    _publish(state, [*files, path])
    return lock


def _require(state, phase):
    if state.models is None:
        raise RuntimeError("Models are not loaded: prepare(..., load_models=True) first")
    if not _complete(state, "lock", "geometry") or not state.cache:
        raise RuntimeError(f"Phase G is not locked in this session: run it before {phase}")
    if phase in ("CORE", "SE") and not _complete(state, "lock", "parity"):
        raise RuntimeError(f"R's parity with test_r1 has not passed: {phase} does not run")


def _sampler(state, label, inputs):
    from .localized_wiring import SlabSampler

    m = state.models
    arrays = state.load_arrays(label)
    sampler = SlabSampler(inputs, arrays, vae=m["vae"], encode_text=m["encode_text"], text_config=state.text_config,
                          codec=m["codec"], crop_mm=m["crop_mm"], out_px=m["out_px"], device=m["device"],
                          batch=state.batch)
    return sampler, arrays


def _round_trip(state, label, sampler):
    """The decoded pre-op source of the case, saved once (reference only: never shown in the notebook)."""
    relative = f"references/{label}_round_trip.npz"
    if not _complete(state, "reference", label):
        image = sampler.round_trip["copy"]
        save_stack(state.output / relative, image, np.zeros(image.shape, np.uint8))
        _done(state, "reference", label, relative, "COMPLETE", sha256=file_sha256(state.output / relative))
        _publish(state, [state.output / relative])
    return load_stack(_local(state, relative))[0]


def noise_inputs(inputs, masks, record):
    """The noise arms' sampler inputs: PRE as the anchor source, U as the region, each arm's fixed mask, and one
    prompt set with the cavity class on every slice that holds K or a valid skeleton."""
    on = set(record["cavity_prompt_slices"])
    ids = [tuple(sorted(set(v) | {CAVITY_ID})) if k in on else tuple(v)
           for k, v in enumerate(inputs["scenario_ids"]["none"])]
    return {"slab_start": inputs["slab_start"], "slices": inputs["slices"],
            "images": {"copy": inputs["images"]["copy"]},
            "masks": {arm: masks[f"mask_{arm}"] for arm in record["arms"]},
            "image_region": masks["U"], "mask_region": masks["U"], "scenario_ids": {"skeleton": ids}}


def phase_r(state):
    """R on every case and seed, then the parity with test_r1 (locked; a failure blocks the run)."""
    _require(state, "R")
    seeds = state.cfg["seeds"]
    for label in sorted(state.labels):
        pending = [s for s in seeds if not _complete(state, "unit", T.unit_key("R", label, s))]
        if not pending:
            continue
        case = state.cache[label]
        sampler, arrays = _sampler(state, label, case["inputs"])
        round_trip = _round_trip(state, label, sampler)
        for seed in pending:
            run_unit(state, "R", label, seed, sampler, round_trip, arrays=arrays)
    if _complete(state, "lock", "parity"):
        return json.loads(_local(state, "parity.json").read_text(encoding="utf-8"))
    units = {label: {s: _unit_record(state, T.unit_key("R", label, s))["metrics"] for s in seeds}
             for label in sorted(state.labels)}
    levels = {label: state.cache[label]["record"]["level"] for label in state.labels}
    result = T.parity(units, state.test_record, levels, seeds, state.cfg)
    path = _write_json(state, "parity.json", result)
    _done(state, "lock", "parity", "parity.json", "LOCKED" if result["pass"] else "FAILED",
          max_abs_delta_f=result["max_abs_delta_f"])
    _publish(state, [path])
    state.say(f"R parity: max |delta f| {result['max_abs_delta_f']:.4f} (block > {result['block_f']}, flag > "
              f"{result['flag_f']}): {'PASS' if result['pass'] else 'FAIL'}"
              + (" with PARITY_DRIFT" if result["PARITY_DRIFT"] else ""))
    if not result["pass"]:
        state.blocked = "R parity with test_r1 failed"
        raise ValueError(f"R differs from test_r1 by {result['max_abs_delta_f']:.4f} f > {result['block_f']}")
    return result


def _noise_phase(state, phase):
    _require(state, phase)
    seeds = state.cfg["seeds"]
    for label in sorted(state.labels):
        case = state.cache[label]
        arms = [a for a in T.PHASE_ARMS[phase] if a in case["record"]["arms"]]
        pending = [(a, s) for a in arms for s in seeds if not _complete(state, "unit", T.unit_key(a, label, s))]
        if not pending:
            continue
        sampler, _ = _sampler(state, label, noise_inputs(case["inputs"], case["masks"], case["record"]))
        cells = int(sampler.support["image_region"].sum())
        if cells != case["record"]["U"]["latent_cells"]:
            raise ValueError(f"{label}: the sampler's region has {cells} latent cells, phase G locked "
                             f"{case['record']['U']['latent_cells']}")
        round_trip = _round_trip(state, label, sampler)
        for arm, seed in pending:
            run_unit(state, arm, label, seed, sampler, round_trip)


def phase_core(state):
    """N0, SK and SS, case by case."""
    return _noise_phase(state, "CORE")


def phase_se(state):
    """SE, case by case (after CORE)."""
    return _noise_phase(state, "SE")


def _unit_record(state, key):
    entry = state.completed[("unit", key)]
    return json.loads(_local(state, entry["path"]).read_text(encoding="utf-8"))


def run_unit(state, arm, label, seed, sampler, round_trip, *, arrays=None):
    """Sample one unit, save the frame slab, read it back, score it, record it and publish it."""
    import torch

    from .e_eval import _sample

    key = T.unit_key(arm, label, seed)
    case = state.cache[label]
    masks, record = case["masks"], case["record"]
    spec, m = T.sampler_spec(state.cfg, arm), state.models
    cuda = str(m["device"]).startswith("cuda") and torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result, batch = _sample(sampler, spec, seed, unet=m["unet"], scheduler=m["scheduler"],
                            starts=state.frozen["EXP-2026-008_d2"]["starts"],
                            num_inference_steps=m["num_inference_steps"], guidance_scale=m["guidance_scale"],
                            batch=state.batch, label=key)
    seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
    if batch < state.batch:
        state.say(f"{key}: out of memory at batch {state.batch}; batch {batch} from now on (noise unchanged)")
        state.batch = batch
    frame = sampler.to_frame_image(result["images"])
    stem = f"units/{arm}/{label}/s{seed}_session{state.session}"
    save_stack(state.output / f"{stem}.npz", frame, sampler.to_frame_labels(result["masks"]))
    images, _ = load_stack(state.output / f"{stem}.npz")
    metrics = T.unit_metrics(images, masks, record["level"], arm, state.cfg, spacing=record["spacing_zyx_mm"],
                             round_trip=round_trip)
    core = np.asarray(masks["skeleton_SK"], bool) & np.asarray(masks["valid"], bool)
    direct = float(np.median(frame[core]))
    if arm == "R" and arrays is not None:
        from .cavity_test import core_median

        test_r1_readout = core_median(sampler, case["inputs"], arrays, result["images"])
        if abs(test_r1_readout - direct) > 1e-7:
            raise ValueError(f"{key}: the slab core readout differs from cavity_test.core_median")
    if abs(direct - metrics["core_median_raw"]) > state.cfg["parity"]["readout_max_abs_raw"]:
        raise ValueError(f"{key}: the readout from the saved file differs from the generated slab")
    unit = {"key": key, "arm": arm, "case": label, "cohort": record["cohort"], "seed": int(seed), "status": "COMPLETE",
            "spec": spec, "batch": batch, "seconds": seconds, "peak_gib": peak, "stack": f"{stem}.npz",
            "stack_sha256": file_sha256(state.output / f"{stem}.npz"), "noise_sha256": _tensor_sha(sampler.base_noise(seed)),
            "source_sha256": _tensor_sha(sampler.sources[spec["image"]]),
            "mask_latent_sha256": _tensor_sha(sampler.mask_sources[spec["mask"]]),
            "support_cells": int(sampler.support["image_region"].sum()),
            "prompts": [list(p) for p in sampler.prompts[spec["scenario"]]], "direct_core_median_raw": direct,
            "metrics": metrics, "session": state.session, "tags": list(T.TAGS)}
    path = _write_json(state, f"{stem}.json", unit)
    _done(state, "unit", key, f"{stem}.json", "COMPLETE")
    _publish(state, [state.output / f"{stem}.npz", path])
    _progress(state, arm, seconds, batch, peak, metrics)
    return unit


def _progress(state, arm, seconds, batch, peak, metrics):
    kind = "R" if arm == "R" else "noise"
    times = state.timings.setdefault(f"units_{kind}", [])
    times.append(seconds)
    k = metrics["medians"].get("K")
    state.say(f"  {arm}: {seconds:.0f} s, batch {batch}" + ("" if peak is None else f", peak {peak:.1f} GiB")
              + ("" if k is None else f"; median f over K {k:+.3f}"))
    if len(times) == 1:
        state.say(f"  projected time left: about {projected_hours(state):.1f} h (from this session's timings)")


def projected_hours(state):
    """Hours left for the planned units not yet complete, from this session's mean unit times (steps-scaled)."""
    steps = {"R": state.cfg["arms"]["R"]["steps"], "noise": state.cfg["arms"]["SK"]["steps"]}
    means = {}
    for kind in ("R", "noise"):
        if state.timings.get(f"units_{kind}"):
            means[kind] = float(np.mean(state.timings[f"units_{kind}"]))
    if not means:
        return math.nan
    per_step = {kind: means[kind] / steps[kind] for kind in means}
    fallback = float(np.mean(list(per_step.values())))
    arms = {label: case["record"]["arms"] for label, case in state.cache.items()}
    left = 0.0
    for unit in T.planned_units(state.cfg, sorted(state.labels), arms):
        if not _complete(state, "unit", unit["key"]):
            kind = "R" if unit["arm"] == "R" else "noise"
            left += per_step.get(kind, fallback) * steps[kind]
    return left / 3600.0


# --------------------------------------------------------------------------------------------- summary ----

def _files(root, fetch):
    root = Path(root)

    def path(relative):
        local = root / relative
        if local.exists() or fetch is None:
            return local
        return fetch(relative)

    return path


def summarize_folder(root, *, fetch=None):
    """The summary of a run folder from its saved files alone: geometry, parity, unit stacks read back and rescored.

    ``fetch`` (a resumed Colab session) downloads a listed file the folder lacks. Each unit's readouts are
    recomputed from its stack and compared with its record. Returns the summary dict (written by ``summarize``).
    """
    path = _files(root, fetch)
    root = Path(root)
    config = json.loads(path("config.json").read_text(encoding="utf-8"))
    cfg, seeds = config["EXP-2026-016"], config["EXP-2026-016"]["seeds"]
    T.validate_config(cfg)
    identity = json.loads(path("identity.json").read_text(encoding="utf-8"))
    index = read_index(path(INDEX))
    phase_failures = {key: e.get("error") for (kind, key), e in index.items()
                      if kind == "phase" and e["status"] == "FAILED"}
    blocked = None
    if ("lock", "geometry") not in index:
        blocked = "phase G is not locked" + (f" ({phase_failures['G']})" if "G" in phase_failures else "")
    elif "G" in phase_failures or "R" in phase_failures:
        failed = "G" if "G" in phase_failures else "R"
        blocked = f"phase {failed} failed: {phase_failures[failed]}"
    parity_entry = index.get(("lock", "parity"))
    if parity_entry is not None and parity_entry["status"] == "FAILED":
        blocked = "R parity with test_r1 failed"
    summary = {"experiment": cfg["experiment"], "run_tag": identity["run_tag"],
               "identity_sha256": identity["identity_sha256"], "git_sha": identity["git_sha"], "tags": list(T.TAGS),
               "phase_failures": phase_failures, "problems": []}
    if blocked and ("lock", "geometry") not in index:
        status = {"blocked": blocked, "failed_arms": set(), "missing": {}}
        summary.update(status={"blocked": blocked}, decisions=T.decide({}, status, {}, cfg), cases={})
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
    parity_result = json.loads(path("parity.json").read_text(encoding="utf-8")) if parity_entry else None
    planned = T.planned_units(cfg, labels, {label: records[label]["arms"] for label in labels})
    units, by_case, by_arm, images = {}, {}, {}, {}
    failed_arms = {arm for phase in ("CORE", "SE") if phase in phase_failures for arm in T.PHASE_ARMS[phase]}
    missing = {}
    round_trips = {}
    for unit in planned:
        entry = index.get(("unit", unit["key"]))
        arm, label, seed = unit["arm"], unit["case"], unit["seed"]
        if entry is None:
            missing[arm] = missing.get(arm, 0) + 1
            continue
        if entry["status"] != "COMPLETE":
            failed_arms.add(arm)
            units[unit["key"]] = {"status": entry["status"]}
            continue
        record = json.loads(path(entry["path"]).read_text(encoding="utf-8"))
        stack, _ = load_stack(path(record["stack"]))
        if label not in round_trips:
            round_trips[label] = load_stack(path(f"references/{label}_round_trip.npz"))[0]
        level = records[label]["level"]
        metrics = T.unit_metrics(stack, masks[label], level, arm, cfg, spacing=records[label]["spacing_zyx_mm"],
                                 round_trip=round_trips[label])
        if not _same_metrics(metrics, record["metrics"]):
            summary["problems"].append(f"{unit['key']}: readouts from the file differ from the unit record")
        units[unit["key"]] = dict(record, metrics=metrics)
        by_case.setdefault(label, {}).setdefault(arm, {})[seed] = metrics
        by_arm.setdefault(arm, []).append(metrics)
        images.setdefault(label, {}).setdefault(arm, {})[seed] = stack
    cases = {}
    for label in labels:
        record = records[label]
        diversity = {}
        for arm, by_seed in images.get(label, {}).items():
            region = masks[label].get(f"region_{T.REGION_OF[arm]}")
            if region is not None and len(by_seed) == len(seeds):
                diversity[arm] = T.seed_diversity([by_seed[s] for s in seeds], region, record["level"],
                                                  cfg["geometry"]["min_region_voxels"])
        cases[label] = {"cohort": record["cohort"], "comparisons": T.case_comparisons(by_case.get(label, {}), seeds),
                        "baseline": record["baseline"]["comparisons"], "na": record["na"], "arms": record["arms"],
                        "regions": record["regions"], "level": record["level"], "scale": record["scale"],
                        "slab_start": record["slab_start"], "diversity": diversity,
                        "skeletons": {"SS": {k: record["SS"].get(k) for k in ("valid", "direction", "na_reason")},
                                      "SE": {k: record["SE"].get(k) for k in ("valid", "relative_error",
                                                                               "centroid_offset_mm", "na_reason")}}}
    flags = T.arm_flags(by_arm, cfg)
    status = {"blocked": blocked, "failed_arms": failed_arms, "missing": missing}
    decisions = T.decide({label: c["comparisons"] for label, c in cases.items()}, status, flags, cfg)
    complete = sum(1 for u in units.values() if u.get("status") == "COMPLETE")
    summary.update(
        status={"blocked": blocked, "failed_arms": sorted(failed_arms), "missing_units": missing,
                "planned_units": len(planned), "complete_units": complete},
        decisions=decisions,
        flags={"arms": flags, "DARK_WITHOUT_LABEL": T.dark_without_label(
            {label: c["comparisons"] for label, c in cases.items()}, cfg),
               "PARITY_DRIFT": None if parity_result is None else parity_result["PARITY_DRIFT"]},
        parity=parity_result, cases=cases, arms=_arm_summary(units, by_arm, cases),
        baseline_decisions=T.response_labels({label: c["baseline"] for label, c in cases.items()}, cfg))
    summary["_units"] = units
    return summary


def _same_metrics(a, b, tolerance=1e-6):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_same_metrics(a[k], b[k], tolerance) for k in a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(float(a) - float(b)) <= tolerance
    return a == b


def _field_median(metrics, group, key):
    return T._median([(m.get(group) or {}).get(key) for m in metrics])


def _arm_summary(units, by_arm, cases):
    out = {}
    for arm, metrics in by_arm.items():
        records = [u for u in units.values() if u.get("arm") == arm and u.get("status") == "COMPLETE"]
        own = "SK" if arm in ("R", "N0", "SK") else arm
        out[arm] = {"units": len(metrics),
                    "dice_own_median": T._median([m["dice"].get(own) for m in metrics]),
                    "diversity_median": T._median([c["diversity"].get(arm) for c in cases.values()]),
                    "tissue_mae_median": _field_median(metrics, "tissue", "mae"),
                    "tissue_pearson_median": _field_median(metrics, "tissue", "pearson"),
                    "bright_median": _field_median(metrics, "bright", "fraction"),
                    "bright_reference_median": _field_median(metrics, "bright", "reference_fraction"),
                    "drift_median": _field_median(metrics, "drift", "mean_abs"),
                    "seam_median": _field_median(metrics, "seam", "ratio"),
                    "seconds_median": T._median([r.get("seconds") for r in records]),
                    "batches": sorted({r.get("batch") for r in records if r.get("batch") is not None}),
                    "peak_gib_max": max([r["peak_gib"] for r in records if r.get("peak_gib") is not None],
                                        default=None)}
    return out


def summarize(state):
    """Write ``summary.json``, the tables, ``report.md`` and the figures; publish them. Runs on a blocked run too."""
    summary = summarize_folder(state.output, fetch=state.drive.fetch)
    units = summary.pop("_units", {})
    files = []
    stamp = Path(_unique(state, f"summary_session{state.session}.json")).stem.replace("summary_", "")
    state.stamp = stamp
    files.append(_write_json(state, f"summary_{stamp}.json", summary))
    tables = state.output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    if summary.get("cases"):
        for name, text in ((f"cases_{stamp}.csv", T.cases_table(summary)), (f"units_{stamp}.csv", T.units_table(units))):
            (tables / name).write_text(text, encoding="utf-8")
            files.append(tables / name)
    report = state.output / f"report_{stamp}.md"
    report.write_text(report_text(summary), encoding="utf-8")
    files.append(report)
    if summary.get("cases"):
        files += write_figures(state, summary, stamp)
    _publish(state, files)
    state.summary = summary
    return summary


# --------------------------------------------------------------------------------------------- figures ----

def _view_box(mask, margin, shape):
    found = np.argwhere(np.asarray(mask, bool).any(axis=0))
    if not len(found):
        return slice(0, shape[1]), slice(0, shape[2])
    lo, hi = found.min(axis=0) - margin, found.max(axis=0) + 1 + margin
    return slice(max(int(lo[0]), 0), min(int(hi[0]), shape[1])), slice(max(int(lo[1]), 0), min(int(hi[1]), shape[2]))


def _planes(masks, cfg):
    """Axial slab indices at the registered quantiles, and K's in-slab centroid for the coronal and sagittal cuts."""
    slices = masks["U"].shape[0]
    axial = [min(int(np.rint(q * (slices - 1))), slices - 1) for q in cfg["figures"]["axial_quantiles"]]
    centre = np.argwhere(masks["skeleton_SK"]).mean(axis=0)
    return axial, int(np.rint(centre[1])), int(np.rint(centre[2]))


def _panel(ax, image, contours, title, window, aspect=1.0):
    ax.imshow(image, cmap="gray", vmin=window[0], vmax=window[1], interpolation="nearest", aspect=aspect)
    for mask, style, colour in contours:
        if mask is not None and np.asarray(mask).any():
            ax.contour(np.asarray(mask, float), levels=[0.5], colors=[colour], linestyles=[style], linewidths=1.0)
    if title:
        ax.set_title(title, fontsize=7, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])


def _cuts(volume, axial, y, x, box):
    rows, cols = box
    views = [volume[k][rows, cols] for k in axial]
    views.append(volume[:, y, :][:, cols])  # coronal (z, x)
    views.append(volume[:, :, x][:, rows])  # sagittal (z, y)
    return views


def case_figure(path, columns, masks, record, cfg, *, title):
    """One case: a column per arm, with its caption (mask, start, prompts); rows are 3 axial cuts at the registered
    slab quantiles, a coronal and a sagittal strip through K's centroid (z stretched x3 for reading).

    ``columns`` is ``[(arm, slab image raw, caption)]``. Solid: the arm's skeleton; dashed: K; dotted: the footprint
    of the region the arm generates. Window f in ``figures.window_f`` for every panel of every case.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures, level = cfg["figures"], record["level"]
    axial, y, x = _planes(masks, cfg)
    box = _view_box(masks["footprint_U"] | masks.get("footprint_E", masks["footprint_U"]), figures["margin_mm"],
                    masks["U"].shape)
    views = [f"axial, lát {k} của slab" for k in axial] + ["coronal (z x3)", "sagittal (z x3)"]
    size = figures["panel_inches"]
    fig, axes = plt.subplots(len(views), len(columns), figsize=(size * len(columns) + 1.0, size * len(views) + 1.6),
                             squeeze=False)
    k_mask = masks["skeleton_SK"]
    for c, (arm, image, caption) in enumerate(columns):
        own = None if arm == "N0" else masks.get(f"skeleton_{'SK' if arm == 'R' else arm}")
        place = masks.get(f"footprint_{T.PLACE_OF[arm]}")
        image_views = _cuts(T.f_scale(image, level), axial, y, x, box)
        outlines = [_cuts(m, axial, y, x, box) if m is not None else [None] * len(views) for m in (own, k_mask, place)]
        for r, view in enumerate(image_views):
            contours = [(outlines[0][r], "solid", "#f2c14e"), (outlines[1][r], "dashed", "#5bc0eb"),
                        (outlines[2][r], "dotted", "#9bc53d")]
            _panel(axes[r][c], view, contours, caption if r == 0 else "", figures["window_f"],
                   aspect=3.0 if r >= len(axial) else 1.0)
            if c == 0:
                axes[r][c].set_ylabel(views[r], fontsize=8)
    fig.suptitle(title + "\nviền liền: khung của nhánh; viền đứt: K; viền chấm: vùng được sinh; cửa sổ f "
                 f"{figures['window_f'][0]}..{figures['window_f'][1]}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=figures["dpi"])
    plt.close(fig)
    return path


def seeds_figure(path, rows, masks, record, cfg, *, title):
    """N0 and SK at every seed, middle axial cut: the spread between seeds. ``rows`` is ``[(arm, {seed: image})]``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures, level = cfg["figures"], record["level"]
    axial, _, _ = _planes(masks, cfg)
    middle = axial[len(axial) // 2]
    box = _view_box(masks["footprint_U"], figures["margin_mm"], masks["U"].shape)
    columns = max(len(by_seed) for _, by_seed in rows)
    size = figures["panel_inches"]
    fig, axes = plt.subplots(len(rows), columns, figsize=(size * columns, size * len(rows) + 0.8), squeeze=False)
    for r, (arm, by_seed) in enumerate(rows):
        for c, (seed, image) in enumerate(sorted(by_seed.items())):
            view = T.f_scale(image, level)[middle][box]
            k = masks["skeleton_SK"][middle][box]
            _panel(axes[r][c], view, [(k, "dashed", "#5bc0eb")], f"{arm}, seed {seed}", figures["window_f"])
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=figures["dpi"])
    plt.close(fig)
    return path


def _caption(arm, unit):
    masks = {"R": "ID 1 trên K (như test_r1)", "N0": "rỗng", "SK": "ID 1 trên K", "SS": "ID 1 trên K dời 10 mm",
             "SE": "ID 1 trên ellipsoid nhám"}
    start = "lõi mức f = 0,5 ở t = 501" if arm == "R" else "nhiễu thuần ở t = 981"
    prompts = unit.get("prompts") or []
    middle = prompts[len(prompts) // 2] if prompts else ["", ""]
    wrap = lambda text: textwrap.fill(text, 40)
    return "\n".join([f"{arm}: mặt nạ {masks[arm]}", f"khởi đầu: {start}", f"ảnh: {wrap(middle[0])}",
                      f"mặt nạ: {wrap(middle[1])}"])


def write_figures(state, summary, stamp):
    """Per case: the seed figure and the arm figure (generated only), and the round-trip reference (Drive only)."""
    cfg, seed = state.cfg, state.cfg["figures"]["seed"]
    files = []
    folder = state.output / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for label, case in sorted(summary["cases"].items()):
        geometry = state.cache.get(label)
        if geometry is None:
            continue
        masks, record = geometry["masks"], geometry["record"]
        rows, by_arm = [], {}
        for arm in G.ARMS:
            key = T.unit_key(arm, label, seed)
            if not _complete(state, "unit", key):
                continue
            unit = _unit_record(state, key)
            image = load_stack(_local(state, unit["stack"]))[0]
            rows.append((arm, image, _caption(arm, unit)))
        for arm in ("N0", "SK"):
            images = {}
            for s in cfg["seeds"]:
                key = T.unit_key(arm, label, s)
                if _complete(state, "unit", key):
                    images[s] = load_stack(_local(state, _unit_record(state, key)["stack"]))[0]
            if images:
                by_arm[arm] = images
        if rows:
            files.append(case_figure(folder / f"{label}_seed{seed}_{stamp}.png", rows, masks, record, cfg,
                                     title=f"{label} ({case['cohort']}), seed {seed}: ảnh sinh (không có ảnh thật)"))
        if by_arm:
            files.append(seeds_figure(folder / f"{label}_seeds_{stamp}.png", list(by_arm.items()), masks, record, cfg,
                                      title=f"{label} ({case['cohort']}): N0 và SK ở các seed"))
        if _complete(state, "reference", label):
            reference = load_stack(_local(state, f"references/{label}_round_trip.npz"))[0]
            files.append(case_figure(folder / f"{label}_references_{stamp}.png",
                                     [("SK", reference, "PRE round trip\n(ảnh thật đã qua VAE)")], masks, record, cfg,
                                     title=f"{label}: tham chiếu PRE round trip (chỉ lưu Drive, không hiện)"))
    return files


# ----------------------------------------------------------------------------------------------- report ----

def _fmt(value, digits=3):
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "có" if value else "không"
    if isinstance(value, float):
        return f"{value:+.{digits}f}" if math.isfinite(value) else "NA"
    return str(value)


def report_text(summary):
    """A short Vietnamese report of the readings, flags and per-case numbers (no patient ID)."""
    lines = [f"# EXP-2026-016 — {summary['run_tag']}", "",
             "Chẩn đoán chỉ suy luận trên K1, 7 ca phát triển (3 RHUH, 4 LUMIERE). Mặt nạ khung là kịch bản tổng hợp,",
             "không phải nhãn. Không đọc ảnh hay nhãn sau mổ. Kết luận cuối chờ researcher xem ảnh.", ""]
    status = summary.get("status", {})
    if status.get("blocked"):
        lines += [f"**BLOCKED:** {status['blocked']}", ""]
    lines += ["## Kết quả theo luật đã khóa", "", "| Phép | Đáp ứng | Đọc | Cờ chất lượng |", "|---|---|---|---|"]
    for name, entry in summary.get("decisions", {}).items():
        lines.append(f"| {name} | {entry['response']} | {entry['reading']} | {', '.join(entry['quality_flags']) or '—'} |")
    flags = summary.get("flags") or {}
    dark = flags.get("DARK_WITHOUT_LABEL") or {}
    lines += ["", f"- DARK_WITHOUT_LABEL: {_fmt(dark.get('flag'))} (trung vị f của N0 trên K° {_fmt(dark.get('median_N0_K'))})",
              f"- PARITY_DRIFT: {_fmt(flags.get('PARITY_DRIFT'))}"]
    parity = summary.get("parity")
    if parity:
        lines.append(f"- R so với test_r1: max |Δf| {parity['max_abs_delta_f']:.4f} (chặn > {parity['block_f']}, "
                     f"cờ > {parity['flag_f']})")
    lines.append(f"- Đơn vị: {status.get('complete_units', 0)}/{status.get('planned_units', 0)} xong; "
                 f"thiếu {status.get('missing_units') or {}}; lỗi {status.get('failed_arms') or []}")
    if summary.get("problems"):
        lines += ["", "Vấn đề khi đọc lại file:"] + [f"- {p}" for p in summary["problems"]]
    if summary.get("cases"):
        lines += ["", "## Từng ca (đơn vị f; baseline = PRE lấp tối, không sinh)", "",
                  "| Ca | Cohort | A | L | a_P | a_Q | a_PE | a_QE | N0 trên K° | baseline A | NA |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for label, case in sorted(summary["cases"].items()):
            c, b = case["comparisons"], case["baseline"]
            na = "; ".join(f"{k}: {v}" for k, v in case["na"].items()) or "—"
            lines.append(f"| {label} | {case['cohort']} | {_fmt(c['A'])} | {_fmt(c['L'])} | {_fmt(c['a_P'])} | "
                         f"{_fmt(c['a_Q'])} | {_fmt(c['a_PE'])} | {_fmt(c['a_QE'])} | {_fmt(c['N0_K'])} | "
                         f"{_fmt(b['A'])} | {na} |")
        lines += ["", "## Từng nhánh (trung vị qua ca và seed; mô tả)", "",
                  "| Nhánh | Dice tối–khung | Đa dạng seed | MAE mô | Pearson mô | Sáng f>1,5 (PRE) | Trôi ngoài U | Đường nối |",
                  "|---|---|---|---|---|---|---|---|"]
        for arm, entry in summary.get("arms", {}).items():
            lines.append(f"| {arm} | {_fmt(entry['dice_own_median'])} | {_fmt(entry['diversity_median'])} | "
                         f"{_fmt(entry['tissue_mae_median'])} | {_fmt(entry['tissue_pearson_median'])} | "
                         f"{_fmt(entry['bright_median'])} ({_fmt(entry['bright_reference_median'])}) | "
                         f"{_fmt(entry['drift_median'])} | {_fmt(entry['seam_median'])} |")
    lines += ["", "Ngưỡng là ngưỡng kỹ thuật khóa trước khi chạy, không phải ngưỡng lâm sàng. n = 7 ca phát triển,",
              "đã dùng nhiều vòng; không có khoảng tin cậy và không có chuyên gia đánh giá mù.", ""]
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
    files = sorted(p for p in state.output.rglob("*") if p.is_file() and ".partial" not in p.name
                   and not p.name.startswith("manifest_"))
    manifest = {_rel(state, p): file_sha256(p) for p in files}
    path = _write_json(state, _unique(state, f"manifest_session{state.session}.json"), manifest)
    _publish(state, [path])
    confirmed = state.drive.confirm()
    state.say("Every file confirmed by the Drive server" if confirmed else
              "Not every file is on Drive yet: run this cell again before closing the session")
    return {"confirmed": bool(confirmed), "files": len(manifest) + 1}
