"""EXP-2026-029 runner (card ``experiments/registry/EXP-2026-029.md`` §5-§9): phases, manifest, resume, Drive
publishing, device records, evaluation and the read-only rescore. Isolated from the K1 runners (``k1_021_run`` is not
imported); it reuses only ``drive_api.DriveRun`` (sync / fetch / has / trash) and ``msf3d.metrics``.

Every model-, data- and GPU-specific step is an injected ``pipeline`` object (interface: ``PIPELINE_METHODS`` below and
the implementer's note), so the whole phase machine runs on the CPU with tiny fakes.

Run folder (local ``<local_root>/<run_tag>``, mirrored to Drive ``RHUH-GBM/EXP-2026-029/<run_tag>`` by
``DriveRun``, every file confirmed by server MD5; the manifest goes up only after every other file of the same sync)::

    identity.json (+ .sha256)   write-once: config, spec, arms, codecs, pair order, plan SHA-256
    plan.json (+ .sha256)       write-once: arms, pair order, codec modes, every sample unit
    manifest.json               the journal: sessions, flags, units {key: status, files {path: SHA-256}, record}
    sessions/session_NNN.json   write-once per session: device, versions, precision flags, cross_device
    G/lock.json                 cohort + geometry lock (aliases and hashes only)
    W/weights.json              sources, licence, counts, init SHA-256, stem zeros, JCA sites, structural verdicts
    W/measurements_<device>.json  GPU numeric measurements of one device (WARN only)
    V/format_<codec>.json, V/image/<mode>/<alias>.npz, V/label/<codec>/<mode>/<alias>.npz, V/pre/<alias>.npz,
    V/decision_<codec>.json     codec round trips and CODEC_PASS / BLOCKED_CODEC per path
    profile/<device>.json       memory/time profile of one device; profile/attempt_<device>_sNNN.json when it did not
                                fit (a session stop, RESOURCE_INSUFFICIENT_ON_THIS_GPU)
    budget/<device>.json        the researcher flag approve_budget=True for that device
    C/cache.pt + C/cache.json   moments, zPRE, conditions, CLIP embeddings (keyed by hashes)
    train/<arm>/resume_uNNNNN.pt + .json, train/<arm>/log_uA_uB.json   rotating resume checkpoints
    train/<arm>/final_uNNNNN.pt + .json, train/<arm>/train.json          write-once final weights
    samples/<arm>/<kind>/<name>.npz + .json                               one generated pair each
    E/scores.json, E/decision.json                                        evaluation tables and the reading
    G/cohort_review_sNNN.json, failures/<phase>_sNNN.txt (redacted traceback), decision_blocked_resource.json
    (only with the researcher flag declare_blocked_resource=True)

Rules encoded here (researcher, 14/12/2026):
- Hard stops (``IntegrityError``): a missing or corrupt file the manifest records, a missing or corrupt checksum or
  checkpoint sidecar, a changed config / codec / arm order / pair order on resume, a checkpoint of another arm, codec,
  pair order or plan, a model state that does not reload to its recorded SHA-256, split / policy / lock hashes,
  anti-leakage (only TRAIN roles; a PRE-only sample that touched POST), a patient ID in any record, structural gates
  (stem columns, zero cross-row gradient for SELF16, JCA sites, parameter counts).
- Never blocking: a different GPU or software between sessions or on resume sets ``cross_device`` and the
  ``CROSS_DEVICE`` flag with a warning; GPU numeric measurements are stored per device and only add WARN flags. An
  out-of-memory in phase M or in training stops the SESSION with RESOURCE_INSUFFICIENT_ON_THIS_GPU (recorded with the
  device and the bottleneck): a later session on a larger GPU profiles its own device and continues. BLOCKED_RESOURCE
  is written only when the researcher passes ``declare_blocked_resource=True``.
- The BUDGET gate after the profile of the current device stops unless ``approve_budget=True``.
- Atomic writes (``.partial`` + rename), write-once files (a name a lost runtime left behind is never reused),
  resume checkpoints every ``checkpoint_every`` updates; the previous one is trashed only after the new one and the
  manifest that records it are confirmed on Drive (rotation recorded in the manifest).
- ``rescore`` recomputes the codec decisions and the evaluation tables from the saved outputs and compares them byte
  for byte with the stored files; it writes nothing.
"""
from __future__ import annotations

import datetime
import gc
import hashlib
import json
import os
import re
import traceback
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np

from . import metrics as MX

EXPERIMENT = "EXP-2026-029"
PHASES = ("G", "W", "V", "M", "BUDGET", "C", "T", "S", "E")
MANIFEST, IDENTITY, PLAN = "manifest.json", "identity.json", "plan.json"
RESUME_FORMAT, FINAL_FORMAT = "msf3d-029-resume-v1", "msf3d-029-final-v1"
DONE = ("COMPLETE", "NA", "BLOCKED_CODEC", "BLOCKED_WEIGHTS", "BLOCKED_ARM")  # committed, never redone
PATIENT_ID = re.compile(r"RHUH-\d+", re.IGNORECASE)
RESOURCE_STOP = "RESOURCE_INSUFFICIENT_ON_THIS_GPU"
RESOURCE_HINT = "switch to G4 (RTX PRO 6000, 96 GB) or an 80-GB A100 and resume"
LARGE_GPU_GIB = 75  # at or above this the GPU already is one of those two
SIGNATURE_KEYS = ("gpu", "capability", "torch", "cuda", "cudnn")
SAMPLE_ARRAYS = ("image", "ids", "image_raw", "label_raw")
# Pipeline interface (implemented by the lead from Owner A/B/D modules; every array numpy or torch on the CPU, every
# record JSON-safe with aliases only). Source-frame arrays are [Z, Y, X] after the inverse geometric transform.
#   device_record() -> {gpu, capability, memory_bytes, torch, cuda, cudnn, precision}
#   lock_cohort() -> {lock_sha256, split_sha256_lf, policy_sha256, roles, counts {train_cases, positive_cases,
#       negative_cases, pieces}, aliases [TRnn], pilot {"P1": TRnn, "N1": TRnn}, pre_lock_before_post: True, ...}
#   reference(alias) for TRnn, "P1", "N1" -> {pre, post (float [0, 1]), label (uint8 0-3), valid, A, unknown (A minus
#       POST support, never scored), F (bool),
#       alpha (float32), W (bool or None), K0, K1s, K_obs (bool), level {mu, brain}, spacing (1, 1, 1),
#       roi {start, shape} or None, positive (bool)}
#   load_weights() -> {sources, msf_sha256, msf_counts, parameters {unet_14, unet_4, jca, vae}, arms {arm: {status
#       OK | BLOCKED_WEIGHTS, reason, init_sha256, stem_zero, jca_sites [16 source keys], cross_gradient (the four
#       floats of training.cross_stream_gradient)}}, measurements {name: {value, tolerance}}}; called every session
#   format_round_trip(codec, alias) -> {ids_equal, image_max_error}
#   image_round_trip(mode, alias) -> {image (decoded T1ce), clip_fraction, moments (mean, logvar)}; mode "mean"|"sNN"
#   label_round_trip(codec, mode, alias) -> {ids, clip_fraction, moments (mean, logvar)}
#   pre_round_trip(alias) -> {image}: E -> D of PRE alone, alias "P1" / "N1"
#   profile(arms) -> JSON record; raise an out-of-memory error (or status RESOURCE_INSUFFICIENT + bottleneck)
#   build_cache(arms) -> {"tensors": {name: tensor}, "record": JSON}; restore_cache(tensors, record)
#   start_arm(arm) -> state SHA-256 (must equal init_sha256); resume_arm(arm, payload) -> state SHA-256
#   train(arm, start_update, stop_update, checkpoint) -> records: training.train_arm with run.py's
#       checkpoint(update, records) callback after every update
#   snapshot(arm, optimizer=True) -> {"model": state_dict, "optimizer": state_dict or None}: the live tensors, saved
#       at once by torch.save (no full CPU copy; torch.load(weights_only=True)-safe); optimizer=False for a final
#   state_sha256(arm) -> model state SHA-256; structural_check(arm) -> cross_stream_gradient's four floats
#   load_final(arm, payload) -> state SHA-256; release(arm) optional (free the GPU)
#   sample(spec) -> {image, ids, image_raw [3, ...], label_raw [3, ...], x0 {step: (z_image, z_label)}, record
#       {noise_sha256 {image, label}, path (= spec["path"]), out_of_range_fraction, post_accessed (False, PRE only),
#       k_sha256, k_pooled_sha256 (PRE only)}} on the source frame, or {"status": "NA", "reason"}
PIPELINE_METHODS = ("device_record", "lock_cohort", "reference", "load_weights", "format_round_trip",
                    "image_round_trip", "label_round_trip", "pre_round_trip", "profile", "build_cache", "restore_cache",
                    "start_arm", "resume_arm", "train", "snapshot", "state_sha256", "structural_check", "load_final",
                    "sample")


class IntegrityError(RuntimeError):
    """A hard stop: data or checkpoint integrity, a changed plan, anti-leakage or a structural gate."""


class SessionStop(Exception):
    """A stop of this session only (budget pending, not enough memory on this GPU, codec or weights blocked)."""

    def __init__(self, status, message, record=None):
        super().__init__(f"{status}: {message}")
        self.status, self.message, self.record = status, message, record or {}


# ------------------------------------------------------------------------------------------------ files ----

def plain(obj):
    """JSON-safe copy: numpy scalars and arrays to Python, tuples to lists, every dict key to str."""
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return plain(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, str) and type(obj) is not str:  # e.g. torch.__version__ (TorchVersion): never pickled as a class
        return str(obj)
    return obj


def canonical_json(obj):
    """Deterministic JSON text (sorted keys, no NaN) used for hashing, write-once and the rescore comparison."""
    return json.dumps(plain(obj), indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def strict_json(text):
    """JSON that refuses duplicate keys and NaN/Infinity."""
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise ValueError(f"duplicate key {key!r}")
            out[key] = value
        return out

    def constant(name):
        raise ValueError(f"{name} is not allowed")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_private(text, where):
    """Refuse any text holding a patient ID (cases carry aliases only)."""
    if PATIENT_ID.search(text):
        raise IntegrityError(f"{where}: a patient ID would be written; records carry aliases only")
    return text


def redact(text):
    return PATIENT_ID.sub("[patient id]", str(text))


def atomic_write(path, write):
    """Write through ``<name>.partial`` then rename (a crash never leaves a half file under the final name)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "wb") as stream:
        write(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def config_sha256(cfg):
    return sha256_bytes(canonical_json(cfg).encode("utf-8"))


def _np(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")  # noqa: UP017 - Python 3.10


def is_oom(error):
    """An out-of-memory error from torch (CUDA OutOfMemoryError), the OS (MemoryError) or a message."""
    if isinstance(error, MemoryError) or "OutOfMemory" in type(error).__name__:
        return True
    return "out of memory" in str(error).lower()


class LocalDrive:
    """The declared local mode: no Drive; the run folder stays here (``sync`` uploads nothing)."""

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

    def trash(self, relative):
        return 0


# ------------------------------------------------------------------------------------------------- plan ----

def codec_modes(cfg):
    return ["mean"] + [f"s{int(s)}" for s in cfg["codec_gate"]["posterior_seeds"]]


def _pairs(values):
    return [[int(a), int(b)] for a, b in values]


def build_plan(cfg):
    """Everything a run will do, derived from the config only (device-independent): arms, codecs, pair order, codec
    modes and every sample unit in order (card §8.3-§8.4). The Descartes (11, 11) pair reuses the capacity sample."""
    t, s = cfg["training"], cfg["sampling"]
    arms, order = list(cfg["arms_to_train"]), list(t["order"])
    capacity = _pairs(s["capacity_seeds"])
    common = {"cfg_scale": float(s["cfg_scale"]), "steps": int(s["steps"]),
              "record_steps": [int(v) for v in s["record_steps"]], "decision_step": int(s["decision_step"])}
    samples = []

    def add(arm, kind, alias, seeds, name_parts=(), **extra):
        si, sm = (int(v) for v in seeds)
        name = "_".join([alias, *name_parts, f"i{si}", f"m{sm}"])
        key = f"{arm}/{kind}/{name}"
        samples.append({"key": key, "arm": arm, "codec": cfg["arms"][arm]["codec"], "kind": kind, "alias": alias,
                        "seeds": [si, sm], **common, **extra})

    for arm in arms:
        if not cfg["arms"][arm]["conditioned"]:
            for seeds in capacity:
                add(arm, "text_reference", "TEXT", seeds, path="text_reference", frame=None, h=1, intervention=None)
            continue
        for alias in order:
            for seeds in capacity:
                add(arm, "capacity", alias, seeds, path="oracle_capacity", frame="observed", h="observed",
                    intervention=None)
        descartes = s["descartes"]
        for alias in descartes.get("cases", order):
            for seeds in product(descartes["image"], descartes["label"]):
                if [int(v) for v in seeds] not in capacity:
                    add(arm, "descartes", alias, seeds, path="oracle_capacity", frame="observed", h="observed",
                        intervention=None)
        # the SELF16 numeric floor: the first capacity pair once more on every Descartes case (no config key yet)
        repeat = s.get("repeat", {"cases": list(descartes.get("cases", order)), "seeds": capacity[0]})
        for alias in repeat["cases"]:
            add(arm, "repeat", alias, repeat["seeds"], path="oracle_capacity", frame="observed", h="observed",
                intervention=None)
    ps = s["pre_scenario"]
    if ps["arm"] in arms:
        for alias in order:
            for frame, h, seeds in product(ps["frames"], ps["h"], _pairs(ps["seeds"])):
                add(ps["arm"], "pre_scenario", alias, seeds, (frame, f"h{int(h)}"), path="pre_scenario", frame=frame,
                    h=int(h), intervention=None)
    sc = s["shortcut"]
    if sc["arm"] in arms:
        for alias in order:
            for intervention in sc["interventions"]:
                add(sc["arm"], "shortcut", alias, sc["seeds"], (intervention,), path="oracle_capacity",
                    frame="observed", h="observed", intervention=intervention)
    hf = s["h_flip"]
    if hf["arm"] in arms:
        for alias in order:
            for seeds in _pairs(hf["seeds"]):
                add(hf["arm"], "h_flip", alias, seeds, path="oracle_capacity", frame="observed", h="flipped",
                    intervention=None)
    keys = [x["key"] for x in samples]
    if len(set(keys)) != len(keys):
        raise ValueError("the sample plan has duplicate keys")
    return {"experiment": EXPERIMENT, "version": cfg["version"], "arms": arms,
            "codecs": {arm: cfg["arms"][arm]["codec"] for arm in arms},
            "codecs_checked": sorted({a["codec"] for a in cfg["arms"].values()}),
            "codec_paths": {a["codec"]: a["path"] for a in cfg["arms"].values()},
            "codec_modes": codec_modes(cfg), "pair_order": order, "updates": int(t["updates"]),
            "checkpoint_every": int(t["checkpoint_every"]), "capacity_seeds": capacity, "samples": samples}


def build_identity(cfg, spec_sha256, plan):
    return {"experiment": EXPERIMENT, "version": cfg["version"], "run_tag": cfg["run_tag"],
            "arms_to_train": list(cfg["arms_to_train"]),
            "codecs": {arm: cfg["arms"][arm]["codec"] for arm in cfg["arms"]},
            "pair_order": list(cfg["training"]["order"]), "updates": int(cfg["training"]["updates"]),
            "checkpoint_every": int(cfg["training"]["checkpoint_every"]), "spec_sha256": spec_sha256,
            "config_sha256": config_sha256(cfg), "plan_sha256": sha256_bytes(canonical_json(plan).encode())}


IDENTITY_ORDER = ("experiment", "run_tag", "version", "arms_to_train", "codecs", "pair_order", "updates",
                  "checkpoint_every", "spec_sha256", "plan_sha256", "config_sha256")


def identity_differences(old, new):
    """The fields a resume may not change, codec / arm order / pair order named first."""
    return [f"{key}: {old.get(key)!r} -> {new.get(key)!r}" for key in IDENTITY_ORDER if old.get(key) != new.get(key)]


# ------------------------------------------------------------------------------------------------ state ----

@dataclass
class Run:
    cfg: dict
    spec: dict
    root: Path
    drive: object
    pipeline: object
    say: object
    identity: dict
    plan: dict
    manifest: dict
    session: int
    device: dict
    slug: str
    signature: dict
    approve_budget: bool = False
    declare_blocked_resource: bool = False
    unsynced: set = field(default_factory=set)
    manifest_pending: bool = False
    ready: dict = field(default_factory=dict)
    loaded_final: str = None
    verified: dict = field(default_factory=dict)


def device_signature(record):
    return {k: plain(record.get(k)) for k in SIGNATURE_KEYS}


def device_slug(record):
    name = re.sub(r"[^a-z0-9]+", "-", str(record.get("gpu") or "cpu").lower()).strip("-") or "unknown"
    memory = record.get("memory_bytes")
    return f"{name}-{round(int(memory) / 2 ** 30)}gib" if memory else name


def _units(state):
    return state.manifest["units"]


def _done(state, key):
    unit = _units(state).get(key)
    return unit is not None and unit["status"] in DONE


def _flag(state, flag, warning=None):
    flags = set(state.manifest.setdefault("flags", []))
    if flag not in flags:
        state.manifest["flags"] = sorted(flags | {flag})
    if warning:
        state.say(f"WARNING [{flag}]: {warning}")


def _write_manifest(state):
    text = check_private(canonical_json(state.manifest), MANIFEST)
    atomic_write(state.root / MANIFEST, lambda f: f.write(text.encode("utf-8")))
    state.manifest_pending = True


def _on_drive(state, relative):
    try:
        return bool(state.drive.has(relative))
    except Exception:  # noqa: BLE001 - only the protection of an orphan name is lost
        return False


def _recorded(state, relative):
    return any(relative in unit.get("files", {}) for unit in _units(state).values())


def _free(state, relative):
    """``relative`` or, when a lost runtime left a file of that name here or on Drive, ``stem__2.ext``,
    ``stem__3.ext``...: a run file is never overwritten."""
    path = Path(relative)
    candidate, n = path, 1
    while ((state.root / candidate).exists() or _recorded(state, candidate.as_posix())
           or _on_drive(state, candidate.as_posix())):
        n += 1
        candidate = path.with_name(f"{path.stem}__{n}{path.suffix}")
    return candidate.as_posix()


def _write_bytes(state, relative, data):
    relative = _free(state, relative)
    atomic_write(state.root / relative, lambda f: f.write(data))
    return relative, sha256_bytes(data)


def _write_json(state, relative, obj):
    text = check_private(canonical_json(obj), relative)
    return _write_bytes(state, relative, text.encode("utf-8"))


def _write_npz(state, relative, arrays):
    relative = _free(state, relative)
    atomic_write(state.root / relative, lambda f: np.savez_compressed(f, **arrays))
    return relative, file_sha256(state.root / relative)


def _write_torch(state, relative, payload):
    import torch

    relative = _free(state, relative)
    atomic_write(state.root / relative, lambda f: torch.save(payload, f))
    return relative, file_sha256(state.root / relative)


def _publish(state, relatives=()):
    """Send the new files and every earlier failure; the manifest only after all of them are confirmed by server
    MD5. Then rotate the superseded resume checkpoints. Never raises (Drive problems never stop a run)."""
    state.unsynced |= {Path(r).as_posix() for r in relatives}
    failed = {}
    if state.unsynced:
        report = state.drive.sync(sorted(state.unsynced))
        failed = dict(report.get("failed") or {})
        state.unsynced = {r for r in state.unsynced if r in failed}
    if failed:
        state.say(f"Drive: {len(failed)} file(s) not confirmed yet (retried at the next publish); the manifest waits")
        return False
    if state.manifest_pending:
        report = state.drive.sync([MANIFEST])
        if report.get("failed"):
            state.say("Drive: the manifest is not confirmed yet (retried at the next publish)")
            return False
        state.manifest_pending = False
    _rotate(state)
    return True


def publish(state):
    """The notebook's last cell: send every file Drive has not confirmed yet, then the manifest. ``confirmed`` is
    True only when nothing is left unsent and the manifest itself is confirmed by server MD5."""
    _publish(state)
    unsynced = sorted(state.unsynced)
    return {"confirmed": not unsynced and not state.manifest_pending, "unsynced": unsynced,
            "manifest_pending": bool(state.manifest_pending)}


def _commit(state, key, files, *, status="COMPLETE", record=None, **extra):
    """Record a unit in the manifest (after its files were written and hashed) and publish."""
    old = _units(state).get(key)
    if old is not None and old["status"] in DONE:
        raise IntegrityError(f"{key} is already committed ({old['status']}); a committed unit is never redone")
    _units(state)[key] = plain({"status": status, "files": dict(files), "record": record, "session": state.session,
                                "device": state.slug, "at": _now(), **extra})
    _write_manifest(state)
    _publish(state, list(files))


def _local(state, relative):
    """The local path of a run file, fetched from Drive (MD5-checked) when this runtime lacks it."""
    path = state.root / relative
    if path.is_file():
        return path
    try:
        return Path(state.drive.fetch(relative))
    except FileNotFoundError as error:
        raise IntegrityError(f"{relative}: recorded in the manifest but missing here and on Drive") from error


def _verified(state, relative, expected):
    """A run file checked against the SHA-256 the manifest recorded (missing or different = hard stop)."""
    if state.verified.get(relative) == expected:
        return state.root / relative
    path = _local(state, relative)
    actual = file_sha256(path)
    if actual != expected:
        raise IntegrityError(f"{relative}: SHA-256 {actual[:12]} differs from the recorded {expected[:12]} (corrupt)")
    state.verified[relative] = expected
    return path


def _unit_file(state, key, relative=None):
    unit = _units(state)[key]
    relative = relative or unit["record"]
    if relative not in unit["files"]:
        raise IntegrityError(f"{key}: {relative} has no recorded checksum")
    return _verified(state, relative, unit["files"][relative])


def _unit_json(state, key, relative=None):
    return strict_json(_unit_file(state, key, relative).read_text(encoding="utf-8"))


def _failure(state, phase, error):
    """A redacted traceback of a failed phase under a free name (best effort, never raises)."""
    try:
        text = redact("".join(traceback.format_exception(type(error), error, error.__traceback__)))
        relative, _ = _write_bytes(state, f"failures/{phase}_s{state.session:03d}.txt", text.encode("utf-8"))
        _publish(state, [relative])
    except Exception as problem:  # noqa: BLE001 - a failure record must not hide the original error
        state.say(f"could not record the {phase} failure ({type(problem).__name__})")


# ------------------------------------------------------------------------------------------------ start ----

def _sidecar_json(path, name):
    """A write-once JSON with its ``.sha256`` sidecar, checked (missing / corrupt checksum = hard stop)."""
    side = path.with_name(path.name + ".sha256")
    if not path.is_file() or not side.is_file():
        raise IntegrityError(f"{name} or its checksum sidecar is missing")
    data = path.read_bytes()
    expected = side.read_text(encoding="utf-8").split()[0] if side.read_text(encoding="utf-8").split() else ""
    if sha256_bytes(data) != expected:
        raise IntegrityError(f"{name}: the content does not match its checksum sidecar (corrupt)")
    return strict_json(data.decode("utf-8"))


def _write_fixed(root, name, obj):
    text = check_private(canonical_json(obj), name)
    data = text.encode("utf-8")
    path = Path(root) / name
    if path.exists():
        raise FileExistsError(f"{name} already exists")
    atomic_write(path, lambda f: f.write(data))
    side = f"{sha256_bytes(data)}  {name}\n".encode()
    atomic_write(path.with_name(name + ".sha256"), lambda f: f.write(side))


def start(*, cfg, spec, local_root, pipeline, drive=None, resume=False, say=print, approve_budget=False,
          declare_blocked_resource=False, git_sha=None, versions=None):
    """A new run (``resume=False``: refuses a run folder that already has files here or on Drive) or the next
    session of a run (``resume=True``: the local manifest when present, else Drive's; identity and plan must match the
    config exactly). Records the session's device and sets CROSS_DEVICE when it differs from an earlier session."""
    missing = [m for m in PIPELINE_METHODS if not callable(getattr(pipeline, m, None))]
    if missing:
        raise TypeError(f"the pipeline lacks {missing}")
    root = Path(local_root) / cfg["run_tag"]
    drive = drive if drive is not None else LocalDrive(root)

    def speak(text):
        say(redact(text))

    from .spec import SPEC_SHA256

    if cfg["spec"]["sha256"] != SPEC_SHA256:
        raise IntegrityError("the config pins another architecture spec SHA-256 than the code")
    plan = build_plan(cfg)
    identity = build_identity(cfg, SPEC_SHA256, plan)
    if not resume:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError("the run folder already has local files: resume it or choose a new run_tag")
        if _probe(drive, MANIFEST):
            raise FileExistsError("Drive already holds this run's manifest: resume it or choose a new run_tag")
        root.mkdir(parents=True, exist_ok=True)
        _write_fixed(root, IDENTITY, identity)
        _write_fixed(root, PLAN, plan)
        manifest = {"experiment": EXPERIMENT, "run_tag": cfg["run_tag"],
                    "identity_sha256": file_sha256(root / IDENTITY), "sessions": [], "flags": [], "units": {},
                    "rotations": []}
        fixed = [IDENTITY, IDENTITY + ".sha256", PLAN, PLAN + ".sha256"]
    else:
        root.mkdir(parents=True, exist_ok=True)
        for name in (IDENTITY, IDENTITY + ".sha256", PLAN, PLAN + ".sha256", MANIFEST):
            if not (root / name).is_file():
                try:
                    drive.fetch(name)
                except FileNotFoundError as error:
                    raise IntegrityError(f"resume: {name} is missing here and on Drive") from error
        stored = _sidecar_json(root / IDENTITY, IDENTITY)
        stored_plan = _sidecar_json(root / PLAN, PLAN)
        differences = identity_differences(stored, identity)
        if differences:
            raise IntegrityError("resume refused, the run's identity changed: " + "; ".join(differences))
        if canonical_json(stored_plan) != canonical_json(plan):
            raise IntegrityError("resume refused: the re-derived plan differs from plan.json")
        manifest = strict_json((root / MANIFEST).read_text(encoding="utf-8"))
        if manifest.get("identity_sha256") != file_sha256(root / IDENTITY):
            raise IntegrityError("resume refused: the manifest belongs to another identity")
        fixed = []
    device = plain(pipeline.device_record())
    slug, signature = device_slug(device), device_signature(device)
    session = len(manifest["sessions"]) + 1
    state = Run(cfg=cfg, spec=spec, root=root, drive=drive, pipeline=pipeline, say=speak, identity=identity,
                plan=plan, manifest=manifest, session=session, device=device, slug=slug, signature=signature,
                approve_budget=bool(approve_budget), declare_blocked_resource=bool(declare_blocked_resource))
    earlier = [s for s in manifest["sessions"] if s.get("signature") != signature]
    cross = bool(earlier)
    if cross:
        _flag(state, "CROSS_DEVICE", f"session {session} runs on {slug} {signature}, earlier sessions ran on "
                                     f"{sorted({s['device'] for s in earlier})}: recorded, never blocking")
    codes = {s.get("git_sha") for s in manifest["sessions"] if s.get("git_sha")}
    if git_sha and codes and git_sha not in codes:
        _flag(state, "CODE_CHANGED", f"session {session} runs code {git_sha[:12]}, earlier sessions {sorted(codes)}")
    record = {"session": session, "started": _now(), "device": device, "device_slug": slug, "signature": signature,
              "cross_device": cross, "git_sha": git_sha, "versions": versions or {},
              "approve_budget": bool(approve_budget), "declare_blocked_resource": bool(declare_blocked_resource)}
    relative, digest = _write_json(state, f"sessions/session_{session:03d}.json", record)
    manifest["sessions"].append({"session": session, "file": relative, "sha256": digest, "device": slug,
                                 "signature": signature, "git_sha": git_sha})
    _write_manifest(state)
    if resume:
        verify_committed(state)
        fixed = _pending_uploads(state)
    _publish(state, [*fixed, relative])
    speak(f"{EXPERIMENT} {cfg['run_tag']}: session {session} on {slug}" + (" (CROSS_DEVICE)" if cross else ""))
    return state


def open_drive(api, cfg, *, local_root, resume):
    """The run's Drive folder ``drive.base / drive.run / run_tag`` (RHUH-GBM/EXP-2026-029/<run_tag>) through the
    Drive API, mirroring ``<local_root>/<run_tag>``: a new run creates it and refuses one that already has files; a
    resume needs it to exist."""
    from ..drive_api import DriveRun

    return DriveRun.open(api, list(cfg["drive"]["base"]), [*cfg["drive"]["run"], cfg["run_tag"]],
                         Path(local_root) / cfg["run_tag"], create=not resume)


def _probe(drive, name):
    try:
        return bool(drive.has(name))
    except Exception:  # noqa: BLE001 - an unreachable Drive reads as absent for a new run
        return False


def _pending_uploads(state):
    """Run files of this runtime that Drive does not list (an earlier session of the same runtime could not send
    them): they go up before the manifest that records them."""
    names = [IDENTITY, IDENTITY + ".sha256", PLAN, PLAN + ".sha256"]
    names += [s["file"] for s in state.manifest["sessions"]]
    names += [r for u in _units(state).values() if u["status"] in DONE for r in u.get("files", {})]
    return sorted({r for r in names if (state.root / r).is_file() and not _on_drive(state, r)})


def verify_committed(state):
    """Every file of every committed unit is here or on Drive (its SHA-256 is checked when it is used). A rotated
    checkpoint is not owed. Missing = hard stop, before any GPU work; a Drive listing that fails is raised as it is
    (retry the session), never read as a missing file."""
    missing = []
    for key, unit in _units(state).items():
        if unit["status"] not in DONE:
            continue
        for relative in unit.get("files", {}):
            if not (state.root / relative).is_file() and not state.drive.has(relative):
                missing.append(f"{key}: {relative}")
    if missing:
        raise IntegrityError(f"{len(missing)} recorded file(s) are missing (first {missing[:3]}): the run folder "
                             "cannot be trusted; keep it as it is and report it")
    return True


# ------------------------------------------------------------------------------------------------- G ----

def check_cohort(record, cfg):
    """Hard checks of the cohort lock (split, policy, roles, PRE-before-POST, aliases only); returns the soft
    problems (counts that differ from the config's expected cohort: a researcher decision, never substituted)."""
    text = canonical_json(record)
    check_private(text, "G/lock.json")
    for key in ("lock_sha256", "split_sha256_lf", "policy_sha256", "roles", "counts", "aliases", "pilot",
                "pre_lock_before_post"):
        if key not in record:
            raise IntegrityError(f"G: the cohort lock lacks {key}")
    data = cfg["data"]
    if record["split_sha256_lf"] != data["split_sha256_lf"] or record["policy_sha256"] != data["policy_sha256"]:
        raise IntegrityError("G: the split or policy SHA-256 differs from the frozen config")
    if not set(record["roles"]) <= set(data["roles_allowed"]):
        raise IntegrityError(f"G: anti-leakage: roles {sorted(record['roles'])} outside {data['roles_allowed']}")
    if record["pre_lock_before_post"] is not True:
        raise IntegrityError("G: the PRE geometry was not locked before the first POST read")
    policy = data.get("missing_support_policy", "block")
    if record.get("missing_support_policy", "block") != policy:
        raise IntegrityError(f"G: the cohort was built under missing-support policy "
                             f"{record.get('missing_support_policy', 'block')!r}, the config says {policy!r}")
    bad = [a for a in record["aliases"] if not re.fullmatch(r"TR\d{2}", str(a))]
    if bad or set(record["pilot"]) != {"P1", "N1"} or not set(record["pilot"].values()) <= set(record["aliases"]):
        raise IntegrityError("G: aliases must be TRnn and the pilot must map P1/N1 to TRAIN aliases")
    expected = data["expected"]
    counts = record["counts"]
    names = {"train_cases": "train_cases", "positive_cases": "positive_cases", "negative_cases": "negative_cases",
             "pieces": "pieces"}
    return [f"{k}: {counts.get(v)} vs expected {expected[k]}" for k, v in names.items() if counts.get(v) != expected[k]]


def ensure_cohort(state):
    """Phase G (CPU): the cohort and geometry lock, re-derived every session it is needed and compared with the lock
    (a different lock SHA-256 = hard stop)."""
    if "G" in state.ready:
        return state.ready["G"]
    record = plain(state.pipeline.lock_cohort())
    problems = check_cohort(record, state.cfg)
    if _done(state, "G"):
        stored = _unit_json(state, "G")
        if stored["lock_sha256"] != record["lock_sha256"]:
            raise IntegrityError("G: the re-derived cohort lock differs from the locked one (data integrity)")
    elif problems:
        relative, digest = _write_json(state, f"G/cohort_review_s{state.session:03d}.json",
                                       {"lock": record, "problems": problems})
        _publish(state, [relative])
        raise SessionStop("COHORT_REVIEW", "the TRAIN cohort differs from the frozen expectation (never substituted; "
                                           "the researcher must approve a cohort change): " + "; ".join(problems))
    else:
        relative, digest = _write_json(state, "G/lock.json", record)
        _commit(state, "G", {relative: digest}, record=relative, lock_sha256=record["lock_sha256"])
    state.ready["G"] = record
    return record


def phase_g(state):
    record = ensure_cohort(state)
    state.say(f"G: cohort locked ({record['counts']}), lock {record['lock_sha256'][:12]}")


# ------------------------------------------------------------------------------------------------- W ----

def check_weights(record, cfg, spec):
    """Structural and exact gates of phase W (hard stops)."""
    from .spec import site_keys

    models, expected = cfg["models"], spec["weights"]
    if record["msf_sha256"] != models["msf_sha256"]:
        raise IntegrityError("W: the MSF checkpoint SHA-256 differs from the frozen one")
    if plain(record["msf_counts"]) != plain(models["msf_expected"]):
        raise IntegrityError(f"W: MSF counts {record['msf_counts']} differ from {models['msf_expected']}")
    want = {"unet_14": expected["unet3d_pre_expected"], "unet_4": expected["unet3d_reference_expected"],
            "jca": expected["jca_expected"], "vae": expected["vae3d_expected"]}
    if {k: int(record["parameters"].get(k, -1)) for k in want} != want:
        raise IntegrityError(f"W: parameter counts {record['parameters']} differ from the spec {want}")
    sites = site_keys(spec)
    for arm, info in record["arms"].items():
        if info["status"] != "OK":
            continue
        a = cfg["arms"][arm]
        if a["in_channels"] > 4 and info.get("stem_zero") is not True:
            raise IntegrityError(f"W: {arm}: stem columns 4:{a['in_channels']} are not bitwise 0")
        if list(info["jca_sites"]) != sites:
            raise IntegrityError(f"W: {arm}: the 16 JCA sites differ from the spec in name or order")
        g = info["cross_gradient"]
        cross = (float(g["image_output_from_label_rows"]), float(g["label_output_from_image_rows"]))
        if a["jca_mode"] == "self" and cross != (0.0, 0.0):
            raise IntegrityError(f"W: {arm}: a cross-row gradient {cross} where the structure has none")
        if a["jca_mode"] == "joint" and not all(v > 0 for v in cross):
            raise IntegrityError(f"W: {arm}: no cross-row gradient {cross} where JCA connects the rows")
    arms = record["arms"]
    if (all(arms.get(a, {}).get("status") == "OK" for a in ("FULL16", "SELF16"))
            and arms["FULL16"]["init_sha256"] != arms["SELF16"]["init_sha256"]):
        raise IntegrityError("W: FULL16 and SELF16 do not share the initial state SHA-256")


def weights_lock(record):
    """The device-independent part of phase W (sources, counts, init SHA-256, structural verdicts)."""
    arms = {}
    for arm, info in record["arms"].items():
        arms[arm] = {k: info.get(k) for k in ("status", "reason", "init_sha256", "stem_zero", "jca_sites")}
        arms[arm]["structural_ok"] = info["status"] == "OK"
    return plain({"sources": record.get("sources"), "msf_sha256": record["msf_sha256"],
                  "msf_counts": record["msf_counts"], "parameters": record["parameters"], "arms": arms})


def ensure_weights(state):
    """Phase W: sources, licence, transfer, strict load, counts, stem zeros, init hashes and structural JCA checks
    (hard gates); the device's numeric measurements are stored per device and only add WARN flags."""
    if "W" in state.ready:
        return state.ready["W"]
    record = plain(_call_gpu(state, "W", state.pipeline.load_weights))
    if record.get("transient_sources"):  # a network failure is never locked as BLOCKED_WEIGHTS
        raise SessionStop("WEIGHTS_SOURCE_UNAVAILABLE",
                          f"weight sources could not be read after retries ({record['transient_sources']}); "
                          "nothing was locked: resume the run later", record)
    check_weights(record, state.cfg, state.spec)
    lock = weights_lock(record)
    if _done(state, "W"):
        if canonical_json(_unit_json(state, "W")) != canonical_json(lock):
            raise IntegrityError("W: the weights rebuilt this session differ from the locked ones (sources, counts "
                                 "or initial SHA-256)")
    else:
        relative, digest = _write_json(state, "W/weights.json", lock)
        blocked = {a: i.get("reason") or i["status"] for a, i in record["arms"].items() if i["status"] != "OK"}
        _commit(state, "W", {relative: digest}, record=relative, blocked_arms=blocked)
    key = f"W/measurements/{state.slug}"
    if not _done(state, key):
        measured = record.get("measurements", {})
        warns = sorted(n for n, m in measured.items() if m.get("value") is not None and m.get("tolerance") is not None
                       and float(m["value"]) > float(m["tolerance"]))
        body = {"device": state.device, "measurements": measured, "warn": warns,
                "cross_gradient": {a: i.get("cross_gradient") for a, i in record["arms"].items()},
                "rule": "GPU numeric measurements: recorded per device, WARN only, never a gate"}
        relative, digest = _write_json(state, f"W/measurements_{state.slug}.json", body)
        _commit(state, key, {relative: digest}, record=relative, warn=warns)
        for name in warns:
            _flag(state, f"WARN_{name.upper()}", f"{name} on {state.slug} exceeds its tolerance (measurement only)")
    state.ready["W"] = record
    return record


def phase_w(state):
    ensure_weights(state)
    blocked = _units(state)["W"].get("blocked_arms") or {}
    if not [a for a in state.plan["arms"] if a not in blocked]:
        raise SessionStop("BLOCKED_WEIGHTS", f"no arm to train has usable weights: {blocked}")
    state.say("W: weights verified" + (f"; blocked {blocked}" if blocked else ""))


# ------------------------------------------------------------------------------------------------- V ----

def _arrays(**values):
    return {k: _np(v) for k, v in values.items()}


def _moments(out):
    mean, logvar = out["moments"]
    return {"moments_mean": _np(mean).astype(np.float32), "moments_logvar": _np(logvar).astype(np.float32)}


def phase_v(state):
    """Codec check (GPU): the format round trip without the VAE, then E->D for the mean and each posterior seed,
    every case, every codec; then the gates per codec from the saved arrays (``codec_tables``)."""
    lock = ensure_cohort(state)
    p = state.pipeline
    aliases = list(lock["aliases"])
    for codec in state.plan["codecs_checked"]:
        key = f"V/format/{codec}"
        if not _done(state, key):
            ensure_weights(state)
            rows = [{"alias": alias, **plain(p.format_round_trip(codec, alias))} for alias in aliases]
            relative, digest = _write_json(state, f"V/format_{codec}.json", {"codec": codec, "rows": rows})
            _commit(state, key, {relative: digest}, record=relative)
    for mode in state.plan["codec_modes"]:
        for alias in aliases:
            key = f"V/image/{mode}/{alias}"
            if not _done(state, key):
                ensure_weights(state)
                out = _call_gpu(state, "V", p.image_round_trip, mode, alias)
                arrays = {"image": _np(out["image"]).astype(np.float32),
                          "clip_fraction": np.float64(out.get("clip_fraction", np.nan)), **_moments(out)}
                relative, digest = _write_npz(state, f"V/image/{mode}/{alias}.npz", arrays)
                _commit(state, key, {relative: digest}, record=relative)
            for codec in state.plan["codecs_checked"]:
                key = f"V/label/{codec}/{mode}/{alias}"
                if not _done(state, key):
                    ensure_weights(state)
                    out = _call_gpu(state, "V", p.label_round_trip, codec, mode, alias)
                    arrays = {"ids": _np(out["ids"]).astype(np.uint8),
                              "clip_fraction": np.float64(out.get("clip_fraction", np.nan)), **_moments(out)}
                    relative, digest = _write_npz(state, f"V/label/{codec}/{mode}/{alias}.npz", arrays)
                    _commit(state, key, {relative: digest}, record=relative)
    for alias in state.plan["pair_order"]:
        key = f"V/pre/{alias}"
        if not _done(state, key):
            ensure_weights(state)
            out = _call_gpu(state, "V", p.pre_round_trip, alias)
            relative, digest = _write_npz(state, f"V/pre/{alias}.npz", {"image": _np(out["image"]).astype(np.float32)})
            _commit(state, key, {relative: digest}, record=relative)
    for codec in state.plan["codecs_checked"]:
        key = f"V/decision/{codec}"
        if _done(state, key):
            continue
        table = codec_tables(state.cfg, state.plan, lock, codec, _Reader(state), p.reference)
        relative, digest = _write_json(state, f"V/decision_{codec}.json", table)
        _commit(state, key, {relative: digest}, record=relative, decision=table["decision"]["decision"])
        state.say(f"V: {codec} -> {table['decision']['decision']}" + (
            f" ({'; '.join(table['decision']['reasons'][:3])})" if table["decision"]["reasons"] else ""))
    if not active_arms(state):
        state.say("V: every arm to train has a blocked path: no profile, cache, training or sampling; T, S and E "
                  "record BLOCKED (numbers kept; no codec is swapped after seeing the scores)")


def codec_tables(cfg, plan, lock, codec, reader, reference):
    """Every round trip of one codec from the saved arrays, its gates and the path decision (deterministic: the
    rescore recomputes it byte for byte)."""
    rule = {**cfg["codec_gate"], "shell_mm": cfg["capacity"]["shell_mm"],
            "min_shell_voxels": cfg["capacity"]["min_shell_voxels"]}
    p1 = lock["pilot"]["P1"]
    roi = reference("P1").get("roi")
    format_rows = reader.json(f"V/format/{codec}")["rows"]
    format_result = MX.format_gate(format_rows, cfg["codec_gate"]["format_image_max_error"])
    gates, rows_by_mode = {}, {}
    for mode in plan["codec_modes"]:
        rows = []
        for alias in lock["aliases"]:
            ref = reference(alias)
            img = reader.npz(f"V/image/{mode}/{alias}")
            lab = reader.npz(f"V/label/{codec}/{mode}/{alias}")
            landmarks = MX.landmark_pieces(ref["label"], roi) if alias == p1 else None
            clip = float(img["clip_fraction"])
            rows.append(MX.codec_case_reading(
                alias=alias, ref=ref, ids=lab["ids"], image=img["image"], rule=rule,
                clip_fraction=None if np.isnan(clip) else clip,
                moments=(lab["moments_mean"], lab["moments_logvar"]), landmarks=landmarks))
        rows_by_mode[mode] = rows
        gates[mode] = MX.codec_gate(rows, rule, expected_pieces=cfg["data"]["expected"]["pieces"])
    decision = MX.codec_decision(codec, plan["codec_paths"][codec], format_result, gates)
    pre_floor = {}
    for alias in plan["pair_order"]:
        ref = reference(alias)
        decoded = reader.npz(f"V/pre/{alias}")["image"]
        a_mask, edit = np.asarray(ref["A"], bool), np.asarray(ref["F"], bool)
        pre_floor[alias] = {"mae_A": MX.mae(decoded, ref["pre"], a_mask),
                            "mae_A_outside_F": MX.mae(decoded, ref["pre"], a_mask & ~edit),
                            "note": "E->D of PRE alone: the codec floor under the preservation MAE (reported)"}
    return {"codec": codec, "format": format_result, "format_rows": format_rows, "gates": gates,
            "rows": rows_by_mode, "decision": decision, "pre_round_trip": pre_floor}


def active_arms(state):
    """Arms to train whose weights and codec path are usable (BLOCKED_WEIGHTS / BLOCKED_CODEC drop an arm)."""
    blocked = (_units(state).get("W") or {}).get("blocked_arms") or {}
    out = []
    for arm in state.plan["arms"]:
        decision = (_units(state).get(f"V/decision/{state.plan['codecs'][arm]}") or {}).get("decision")
        if arm not in blocked and decision == MX.CODEC_PASS:
            out.append(arm)
    return out


def _blocked_reason(state, arm):
    blocked = (_units(state).get("W") or {}).get("blocked_arms") or {}
    if arm in blocked:
        return "BLOCKED_WEIGHTS", str(blocked[arm])
    decision = (_units(state).get(f"V/decision/{state.plan['codecs'][arm]}") or {}).get("decision")
    if decision != MX.CODEC_PASS:
        return "BLOCKED_CODEC", f"codec {state.plan['codecs'][arm]}: {decision}"
    return None, None


# --------------------------------------------------------------------------------------- M and BUDGET ----

def resource_hint(device):
    """What to do after an out-of-memory stop on ``device``: never "switch to" a GPU of the size already in use."""
    memory = (device or {}).get("memory_bytes")
    if memory and int(memory) >= LARGE_GPU_GIB * 2 ** 30:
        return (f"this GPU already has {int(memory) / 2 ** 30:.0f} GiB: restart the runtime (an earlier session can hold "
                "memory) and resume; if it stops again, report this message with the profile/attempt file")
    return RESOURCE_HINT


def _resource_stop(state, phase, error_or_record):
    """Record a session stop for lack of memory on this GPU (never a permanent BLOCKED)."""
    record = error_or_record if isinstance(error_or_record, dict) else {}
    bottleneck = record.get("bottleneck") or getattr(error_or_record, "bottleneck", None) or redact(
        str(error_or_record))[:300]
    body = {"status": RESOURCE_STOP, "phase": phase, "device": state.device, "device_slug": state.slug,
            "session": state.session, "bottleneck": bottleneck, "message": resource_hint(state.device),
            "profile": record or None}
    relative, _ = _write_json(state, f"profile/attempt_{state.slug}_s{state.session:03d}.json", body)
    _publish(state, [relative])
    if state.declare_blocked_resource:
        decision = {"decision": "BLOCKED_RESOURCE", "by": "researcher flag declare_blocked_resource=True",
                    "device": state.slug, "bottleneck": bottleneck, "attempt": relative}
        rel, digest = _write_json(state, "decision_blocked_resource.json", decision)
        _commit(state, "DECISION", {rel: digest}, record=rel, decision="BLOCKED_RESOURCE")
    raise SessionStop(RESOURCE_STOP, f"{phase} on {state.slug}: {bottleneck}; {body['message']}", body)


def _call_gpu(state, phase, function, *args):
    """``function(*args)``; an out-of-memory error becomes a session stop, any other error is raised."""
    try:
        return function(*args)
    except Exception as error:
        if is_oom(error):
            _resource_stop(state, phase, error)
        raise


def _paid_work_left(state):
    """Cache, training or sampling of a usable arm still to do (the profile and the budget gate guard only that
    work; blocked arms have none)."""
    active = active_arms(state)
    if not active:
        return False
    if not _done(state, "C"):
        return True
    if any(not _done(state, f"T/{a}/final") for a in active):
        return True
    return any(not _done(state, f"S/{x['key']}") for x in state.plan["samples"] if x["arm"] in active)


def phase_m(state):
    """Memory/time profile of THIS device (stored per device); not enough memory = session stop, never BLOCKED."""
    key = f"M/{state.slug}"
    if _done(state, key) or not _paid_work_left(state):
        return
    ensure_weights(state)
    record = plain(_call_gpu(state, "M", state.pipeline.profile, active_arms(state)))
    if record.get("status") in (RESOURCE_STOP, "RESOURCE_INSUFFICIENT", "OOM"):
        _resource_stop(state, "M", record)
    relative, digest = _write_json(state, f"profile/{state.slug}.json",
                                   {"device": state.device, "device_slug": state.slug, "profile": record})
    _commit(state, key, {relative: digest}, record=relative)
    state.say(f"M: profile of {state.slug} recorded")


def phase_budget(state):
    """The budget gate (card §7, §9): the profile of the current device must exist and the notebook must set
    approve_budget=True; the approval is recorded as the researcher flag, per device."""
    profile = f"M/{state.slug}"
    if not _paid_work_left(state):
        return
    if not _done(state, profile):
        raise SessionStop("BUDGET_PENDING", f"no profile for {state.slug} yet: run phase M on this device first")
    if not state.approve_budget:
        summary = _unit_json(state, profile)
        raise SessionStop("BUDGET_PENDING", "read the profile of this device, then set approve_budget=True to run "
                                            "the paid phases (cache, training, sampling)", summary)
    key = f"BUDGET/{state.slug}"
    if not _done(state, key):
        unit = _units(state)[profile]
        body = {"approved": True, "by": "researcher flag approve_budget=True (notebook)", "at": _now(),
                "session": state.session, "device_slug": state.slug, "profile_file": unit["record"],
                "profile_sha256": unit["files"][unit["record"]]}
        relative, digest = _write_json(state, f"budget/{state.slug}.json", body)
        _commit(state, key, {relative: digest}, record=relative)


# ------------------------------------------------------------------------------------------------- C ----

def ensure_cache(state):
    """Phase C: built once (moments, zPRE, conditions, CLIP embeddings keyed by hashes) and reloaded in every later
    session after its SHA-256 check, so every device trains on the same cached values."""
    import torch

    if "C" in state.ready:
        return
    if _done(state, "C"):
        unit = _units(state)["C"]
        tensors = torch.load(_unit_file(state, "C", unit["cache"]), map_location="cpu", weights_only=True)
        state.pipeline.restore_cache(tensors, _unit_json(state, "C"))
    else:
        ensure_weights(state)
        out = _call_gpu(state, "C", state.pipeline.build_cache, active_arms(state))
        cache, digest_c = _write_torch(state, "C/cache.pt", out["tensors"])
        relative, digest = _write_json(state, "C/cache.json", out["record"])
        _commit(state, "C", {cache: digest_c, relative: digest}, record=relative, cache=cache)
    state.ready["C"] = True


def phase_c(state):
    if active_arms(state):
        ensure_cache(state)


# ------------------------------------------------------------------------------------------------- T ----

def _meta(state, arm, update, history, kind):
    return {"format": RESUME_FORMAT if kind == "resume" else FINAL_FORMAT, "kind": kind, "arm": arm,
            "codec": state.plan["codecs"][arm], "pair_order": list(state.plan["pair_order"]),
            "plan_sha256": state.identity["plan_sha256"], "config_sha256": state.identity["config_sha256"],
            "init_sha256": ensure_weights(state)["arms"][arm]["init_sha256"], "update": int(update),
            "device_history": history}


META_CHECK = ("format", "kind", "arm", "codec", "pair_order", "plan_sha256", "init_sha256")


def check_checkpoint(state, arm, payload, sidecar, kind):
    """A checkpoint must belong to this arm, codec, pair order, plan and initial state (hard stop otherwise)."""
    want = _meta(state, arm, payload.get("update", -1), [], kind)
    for key in META_CHECK:
        if payload.get(key) != want[key] or sidecar.get(key) != want[key]:
            raise IntegrityError(f"T: {arm}: the {kind} checkpoint has {key}={payload.get(key)!r} (sidecar "
                                 f"{sidecar.get(key)!r}), this run needs {want[key]!r}: wrong {key}, resume refused")
    if payload.get("update") != sidecar.get("update"):
        raise IntegrityError(f"T: {arm}: the checkpoint and its sidecar disagree on the update")


def _load_checkpoint(state, key, arm, kind):
    import torch

    unit = _units(state)[key]
    sidecar_rel = unit["record"]
    sidecar = _unit_json(state, key, sidecar_rel)
    weights = sidecar.get("file")
    if weights not in unit["files"] or sidecar.get("file_sha256") != unit["files"][weights]:
        raise IntegrityError(f"{key}: the checkpoint sidecar does not match the manifest's checksum")
    payload = torch.load(_unit_file(state, key, weights), map_location="cpu", weights_only=True)
    check_checkpoint(state, arm, payload, sidecar, kind)
    return payload, sidecar


def _resume_units(state, arm, status=("COMPLETE",)):
    prefix = f"T/{arm}/resume/u"
    found = [(int(k[len(prefix):]), k) for k, u in _units(state).items() if k.startswith(prefix)
             and u["status"] in status]
    return sorted(found)


def _rotate(state):
    """Trash every superseded resume checkpoint (an older resume of an arm, or every resume once the final is
    committed) after the newer file and the manifest recording it are confirmed; the manifest records it first."""
    if state.unsynced or state.manifest_pending:
        return
    changed = False
    for arm in state.plan["arms"]:
        units = _resume_units(state, arm)
        final = _done(state, f"T/{arm}/final")
        stale = units if final else units[:-1]
        for _, key in stale:
            unit = _units(state)[key]
            unit["status"] = "ROTATED"
            unit["rotated_at"] = _now()
            unit["trashed"] = False
            state.manifest.setdefault("rotations", []).append({"unit": key, "session": state.session,
                                                               "at": unit["rotated_at"]})
            changed = True
    if not changed:
        pending = [k for k, u in _units(state).items() if u["status"] == "ROTATED" and not u.get("trashed")]
        if not pending:
            return
    else:
        _write_manifest(state)
        report = state.drive.sync([MANIFEST])
        if report.get("failed"):
            return
        state.manifest_pending = False
    for key, unit in list(_units(state).items()):
        if unit["status"] != "ROTATED" or unit.get("trashed"):
            continue
        weights = unit.get("checkpoint")
        try:
            state.drive.trash(weights)
        except Exception as error:  # noqa: BLE001 - an untrashed old checkpoint only costs space
            state.say(f"Drive: could not trash {weights} yet ({type(error).__name__}); retried later")
            continue
        path = state.root / weights
        if path.exists():
            path.unlink()
        unit["trashed"] = True
        state.verified.pop(weights, None)
        _write_manifest(state)
    if state.manifest_pending and not state.drive.sync([MANIFEST]).get("failed"):
        state.manifest_pending = False


def _snapshot(state, arm, kind):
    """The live state of the arm, written at once by the caller; the optimizer only for a resume checkpoint."""
    snap = state.pipeline.snapshot(arm, optimizer=kind == "resume")
    return snap, state.pipeline.state_sha256(arm)


def _save_checkpoint(state, arm, update, history, records, start, kind):
    snap, model_sha = _snapshot(state, arm, kind)
    meta = _meta(state, arm, update, history, kind)
    payload = {**meta, "model": snap["model"]}
    if kind == "resume":
        payload["optimizer"] = snap["optimizer"]
    name = f"resume_u{update:05d}" if kind == "resume" else f"final_u{update:05d}"
    weights, digest = _write_torch(state, f"train/{arm}/{name}.pt", payload)
    log, log_digest = _write_json(state, f"train/{arm}/log_u{start + 1:05d}_u{update:05d}.json",
                                  {"arm": arm, "from_update": start + 1, "to_update": update, "records": records})
    sidecar = {**meta, "file": weights, "file_sha256": digest, "model_state_sha256": model_sha, "log": log}
    side, side_digest = _write_json(state, f"train/{arm}/{name}.json", sidecar)
    return {weights: digest, log: log_digest, side: side_digest}, side, weights, model_sha, log


def phase_t(state):
    """Train FULL16 then SELF16 (TEXT16 only when the config lists it) from the shared start, with resume."""
    for arm in state.plan["arms"]:
        train_one(state, arm)


def train_one(state, arm):
    if _done(state, f"T/{arm}/final") or _done(state, f"T/{arm}"):
        return
    status, reason = _blocked_reason(state, arm)
    if status:
        _commit(state, f"T/{arm}", {}, status=status, reason=reason)
        state.say(f"T: {arm} not trained: {status} ({reason})")
        return
    ensure_weights(state)
    ensure_cache(state)
    p = state.pipeline
    updates, every = state.plan["updates"], state.plan["checkpoint_every"]
    resumes = _resume_units(state, arm)
    entry = {"session": state.session, "device": state.slug, "signature": state.signature}
    if resumes:
        payload, sidecar = _call_gpu(state, "T", _load_checkpoint, state, resumes[-1][1], arm, "resume")
        sha = _call_gpu(state, "T", p.resume_arm, arm, payload)
        start_update = int(payload["update"])
        history = list(payload["device_history"])
        del payload  # the CPU copy of the model and optimizer: freed before training goes on
        gc.collect()
        if sha != sidecar["model_state_sha256"]:
            raise IntegrityError(f"T: {arm}: the resumed model state hashes to {str(sha)[:12]}, its sidecar records "
                                 f"{sidecar['model_state_sha256'][:12]}")
        if history and history[-1].get("signature") != state.signature:
            _flag(state, "CROSS_DEVICE", f"{arm} resumes at update {start_update} on {state.slug}, it trained on "
                                         f"{history[-1].get('device')} before: recorded, never blocking")
        state.say(f"T: {arm} resumes after update {start_update}")
    else:
        sha = _call_gpu(state, "T", p.start_arm, arm)
        if sha != ensure_weights(state)["arms"][arm]["init_sha256"]:
            raise IntegrityError(f"T: {arm}: the initial model state differs from the locked init SHA-256")
        start_update, history = 0, []
    history = history + [{**entry, "from_update": start_update}]
    segment = {"start": start_update, "records": []}

    def checkpoint(update, records):
        segment["records"].append(records[-1])
        if update % every == 0 and update < updates:
            files, side, weights, _, _ = _save_checkpoint(state, arm, update, history, segment["records"],
                                                          segment["start"], "resume")
            _commit(state, f"T/{arm}/resume/u{update:05d}", files, record=side, checkpoint=weights, update=update)
            segment["start"], segment["records"] = update, []

    _call_gpu(state, "T", p.train, arm, start_update, updates, checkpoint)
    files, side, weights, model_sha, _ = _call_gpu(state, "T", _save_checkpoint, state, arm, updates, history,
                                                   segment["records"], segment["start"], "final")
    structural = plain(p.structural_check(arm))
    cross = (float(structural["image_output_from_label_rows"]), float(structural["label_output_from_image_rows"]))
    mode = state.cfg["arms"][arm]["jca_mode"]
    if (mode == "self" and cross != (0.0, 0.0)) or (mode == "joint" and not all(v > 0 for v in cross)):
        raise IntegrityError(f"T: {arm}: the trained model's cross-row gradient {cross} breaks the {mode} structure")
    logs = [_units(state)[k]["files"] for _, k in _resume_units(state, arm, ("COMPLETE", "ROTATED"))]
    log_names = sorted(n for f in logs for n in f if "/log_u" in n) + [n for n in files if "/log_u" in n]
    signatures = {json.dumps(h.get("signature"), sort_keys=True) for h in history}
    record = {"arm": arm, "codec": state.plan["codecs"][arm], "updates": updates,
              "init_sha256": ensure_weights(state)["arms"][arm]["init_sha256"], "final_sha256": model_sha,
              "final_weights": weights, "logs": log_names, "device_history": history,
              "cross_device": len(signatures) > 1, "structural_check": structural,
              "selection": "the fixed last update; no selection by montage (card §5.6)"}
    train_rel, train_digest = _write_json(state, f"train/{arm}/train.json", record)
    _commit(state, f"T/{arm}/final", {**files, train_rel: train_digest}, record=side, checkpoint=weights,
            train=train_rel, final_sha256=model_sha)
    release = getattr(p, "release", None)
    if callable(release):
        release(arm)
    state.say(f"T: {arm} trained to update {updates} (final {model_sha[:12]})")


# ------------------------------------------------------------------------------------------------- S ----

def ensure_final(state, arm):
    """The arm's final weights, loaded strictly after their file, sidecar and meta checks (one arm at a time)."""
    if state.loaded_final == arm:
        return
    release = getattr(state.pipeline, "release", None)
    if state.loaded_final and callable(release):
        release(state.loaded_final)
    ensure_weights(state)
    ensure_cache(state)
    key = f"T/{arm}/final"
    payload, sidecar = _call_gpu(state, "S", _load_checkpoint, state, key, arm, "final")
    sha = _call_gpu(state, "S", state.pipeline.load_final, arm, payload)
    del payload
    gc.collect()
    if sha != sidecar["model_state_sha256"]:
        raise IntegrityError(f"S: {arm}: the final weights load to {str(sha)[:12]}, recorded "
                             f"{sidecar['model_state_sha256'][:12]}")
    state.loaded_final = arm


def validate_sample(spec, out):
    """Keys, shapes, dtypes, finite values and IDs of one generated pair before its commit (technical errors are
    raised, never hidden)."""
    arrays = {k: _np(out[k]) for k in SAMPLE_ARRAYS}
    shape = arrays["image"].shape
    if arrays["image"].ndim != 3 or arrays["ids"].shape != shape:
        raise ValueError(f"{spec['key']}: image and ids must share one [Z, Y, X] shape")
    for name in ("image_raw", "label_raw"):
        if arrays[name].shape != (3, *shape):
            raise ValueError(f"{spec['key']}: {name} must be [3, Z, Y, X]")
    if not all(np.isfinite(arrays[k]).all() for k in ("image", "image_raw", "label_raw")):
        raise FloatingPointError(f"{spec['key']}: a non-finite output")
    ids = arrays["ids"]
    if not np.issubdtype(ids.dtype, np.integer) or int(ids.min()) < 0 or int(ids.max()) > 3:
        raise ValueError(f"{spec['key']}: ids must be integers 0-3")
    record = plain(out.get("record") or {})
    if set(record.get("noise_sha256", {})) != {"image", "label"}:
        raise ValueError(f"{spec['key']}: the record lacks the two noise SHA-256")
    if spec["path"] == "pre_scenario" and record.get("post_accessed") is not False:
        raise IntegrityError(f"{spec['key']}: anti-leakage: a PRE-only sample must report post_accessed=False")
    if record.get("path", spec["path"]) != spec["path"]:
        raise IntegrityError(f"{spec['key']}: generated on path {record.get('path')!r}, planned {spec['path']!r}")
    return arrays, record


def phase_s(state):
    """Every planned sample of the trained arms, arm by arm (one final-weights load per arm), each committed with its
    record."""
    for spec in [x for arm in state.plan["arms"] for x in state.plan["samples"] if x["arm"] == arm]:
        key = f"S/{spec['key']}"
        if _done(state, key):
            continue
        arm = spec["arm"]
        if not _done(state, f"T/{arm}/final"):
            status, reason = _blocked_reason(state, arm)
            if status is None:
                raise SessionStop("T_INCOMPLETE", f"{arm} has no final weights yet: run phase T first")
            _commit(state, key, {}, status="BLOCKED_ARM", reason=f"{status}: {reason}")
            continue
        ensure_final(state, arm)
        out = _call_gpu(state, "S", state.pipeline.sample, dict(spec))
        if out.get("status") == "NA":
            relative, digest = _write_json(state, f"samples/{spec['key']}.json",
                                           {"spec": spec, "status": "NA", "reason": out.get("reason")})
            _commit(state, key, {relative: digest}, status="NA", record=relative)
            continue
        arrays, record = validate_sample(spec, out)
        x0 = out.get("x0") or {}
        steps = sorted(int(k) for k in x0)
        if steps:
            arrays["x0_steps"] = np.asarray(steps, np.int64)
            arrays["x0_image"] = np.stack([_np(x0[k][0]).astype(np.float32) for k in steps])
            arrays["x0_label"] = np.stack([_np(x0[k][1]).astype(np.float32) for k in steps])
        arrays["image"] = arrays["image"].astype(np.float32)
        arrays["ids"] = arrays["ids"].astype(np.uint8)
        npz, npz_digest = _write_npz(state, f"samples/{spec['key']}.npz", arrays)
        body = {"spec": spec, "record": record, "arrays": npz, "device_slug": state.slug, "session": state.session,
                "final_sha256": _units(state)[f"T/{arm}/final"]["final_sha256"],
                "kind": "oracle" if spec["path"] == "oracle_capacity" else "synthetic",
                "note": "a synthetic scenario-conditioned sample, not an observed outcome"}
        relative, digest = _write_json(state, f"samples/{spec['key']}.json", body)
        _commit(state, key, {npz: npz_digest, relative: digest}, record=relative, arrays=npz)
    state.say("S: every planned sample is committed")


# ------------------------------------------------------------------------------------------------- E ----

class _Reader:
    """Verified access to committed run files by unit key (from a live run or a downloaded folder)."""

    def __init__(self, state):
        self.state = state

    def json(self, key, relative=None):
        return _unit_json(self.state, key, relative)

    def npz(self, key):
        unit = _units(self.state)[key]
        relative = unit.get("arrays") or unit["record"]
        with np.load(_unit_file(self.state, key, relative), allow_pickle=False) as data:
            return {k: data[k] for k in data.files}

    def sample(self, key, arrays=SAMPLE_ARRAYS):
        unit = _units(self.state).get(f"S/{key}")
        if unit is None or unit["status"] not in DONE:
            return None
        if unit.get("record") is None:  # BLOCKED_ARM: no file, the reason is in the manifest
            return {"status": unit["status"], "record": {"reason": unit.get("reason")}}
        record = self.json(f"S/{key}")
        if unit["status"] != "COMPLETE":
            return {"status": unit["status"], "record": record}
        with np.load(_unit_file(self.state, f"S/{key}", unit["arrays"]), allow_pickle=False) as data:
            out = {k: data[k] for k in arrays}
        return {"status": "COMPLETE", "record": record, **out}


def _sample_key(arm, kind, alias, seeds, *parts):
    return "/".join([arm, kind, "_".join([alias, *parts, f"i{int(seeds[0])}", f"m{int(seeds[1])}"])])


def noise_consistency(plan, reader):
    """Same case and seed -> the same noise SHA-256 in every arm, kind and scenario (named streams). A violation is
    a technical error."""
    seen, problems = {}, []
    for spec in plan["samples"]:
        sample = reader.sample(spec["key"], arrays=())
        if sample is None or sample["status"] != "COMPLETE":
            continue
        record = sample["record"]["record"]
        for stream, seed in (("image", spec["seeds"][0]), ("label", spec["seeds"][1])):
            key = (spec["alias"], stream, int(seed))
            sha = record["noise_sha256"][stream]
            if seen.setdefault(key, sha) != sha:
                problems.append(f"{spec['key']}: {stream} noise of seed {seed} differs from another sample's")
    return problems


def evaluation_tables(cfg, plan, reader, reference, *, flags=(), blocked=None):
    """All §8.3-§8.4 tables and the reading from the saved samples (deterministic: the rescore recomputes them)."""
    rule = cfg["capacity"]
    order, capacity = plan["pair_order"], [tuple(s) for s in plan["capacity_seeds"]]
    trained = [a for a in plan["arms"] if cfg["arms"][a]["conditioned"] and (reader.sample(
        _sample_key(a, "capacity", order[0], capacity[0]), ()) or {}).get("status") == "COMPLETE"]
    refs = {alias: reference(alias) for alias in order}
    positive = next((a for a in order if refs[a]["positive"]), None)
    rows, q14, descartes, swaps, independence = [], {}, {}, {}, {}
    technical = list(noise_consistency(plan, reader))
    for arm in trained:
        for alias in order:
            for seeds in capacity:
                s = reader.sample(_sample_key(arm, "capacity", alias, seeds))
                if s is None or s["status"] != "COMPLETE":
                    technical.append(f"{arm} {alias} {seeds}: missing capacity sample")
                    continue
                rows.append(MX.capacity_row(arm=arm, alias=alias, seeds=seeds, image=s["image"], ids=s["ids"],
                                            ref=refs[alias], rule=rule,
                                            out_of_range_fraction=s["record"]["record"].get("out_of_range_fraction")))
        if positive is not None:
            ref = refs[positive]
            samples = {int(sd[0]): reader.sample(_sample_key(arm, "capacity", positive, sd)) for sd in capacity}
            if all(v is not None and v["status"] == "COMPLETE" for v in samples.values()):
                images = {k: v["image"] for k, v in samples.items()}
                labels = {k: v["ids"] for k, v in samples.items()}
                roi = ref.get("roi")
                entry = {"volume": MX.q14_matrix(images, labels, ref["valid"], ref["F"], ref["level"], ref["spacing"],
                                                 rule)}
                if roi is not None:
                    entry["roi"] = MX.q14_matrix({k: MX.cut(v, roi) for k, v in images.items()},
                                                 {k: MX.cut(v, roi) for k, v in labels.items()},
                                                 MX.cut(ref["valid"], roi), MX.cut(ref["F"], roi), ref["level"],
                                                 ref["spacing"], rule)
                q14[arm] = entry
        descartes[arm], swaps[arm], independence[arm] = _descartes(cfg, plan, reader, arm, refs)
    q14_roi = {arm: entry.get("roi") for arm, entry in q14.items()}
    blocked_text = "; ".join(filter(None, [blocked, "; ".join(technical) if technical else None])) or None
    decision = MX.capacity_reading(rows, q14_roi, aliases=tuple(order), seeds=tuple(capacity), blocked=blocked_text,
                                   flags=flags)
    crosstalk = [f"{arm} {k}" for arm, v in independence.items() for k, r in v.items() if r.get("status") == "WARN"]
    decision["interventions"] = {"self16_numeric_crosstalk": crosstalk,
                                 "uv_interpretation": "blocked: SELF16 changed beyond its numeric floor (WARN)"
                                 if crosstalk else "readable"}
    scores = {"rows": rows, "q14": q14, "descartes": descartes, "noise_swap": swaps, "independence": independence,
              "pre_scenario": _pre_scenarios(cfg, plan, reader, refs, rule),
              "shortcut": _changes(cfg, plan, reader, refs, "shortcut"),
              "h_flip": _changes(cfg, plan, reader, refs, "h_flip"),
              "text_reference": _text_reference(plan, reader),
              "noise_consistency": technical, "inputs": {"flags": sorted(flags), "blocked": blocked}}
    return scores, decision


def _descartes(cfg, plan, reader, arm, refs):
    d = cfg["sampling"]["descartes"]
    images, labels = sorted(int(v) for v in d["image"]), sorted(int(v) for v in d["label"])
    base_label, new_label = labels[0], labels[-1]
    base_image, new_image = images[0], images[-1]
    codec = plan["codecs"][arm]
    uv, swaps, indep = {}, {}, {}

    def get(alias, si, sm):
        for kind in ("capacity", "descartes"):
            s = reader.sample(_sample_key(arm, kind, alias, (si, sm)))
            if s is not None:
                return s
        return None

    def complete(*samples):
        return all(x is not None and x["status"] == "COMPLETE" for x in samples)

    for alias in d.get("cases", plan["pair_order"]):
        ref = refs[alias]
        region = np.asarray(ref["valid"], bool)
        real = np.asarray(ref["label"]) == MX.RET_ID
        repeat = reader.sample(_sample_key(arm, "repeat", alias, (base_image, base_label)))
        original = get(alias, base_image, base_label)
        for i in images:
            a, b = get(alias, i, new_label), get(alias, i, base_label)
            if not complete(a, b):
                uv[f"{alias}|i{i}"] = {"status": "MISSING_SAMPLE"}
                continue
            uv[f"{alias}|i{i}"] = MX.uv_reading(a["image"], b["image"], a["ids"], b["ids"], region, ref["F"],
                                                real_ret=real, spacing=ref["spacing"])
            if cfg["arms"][arm]["jca_mode"] == "self":
                floor = complete(repeat, original)
                devices = {x["record"]["device_slug"] for x in ((a, b, repeat, original) if floor else (a, b))}
                indep[f"{alias}|i{i}"] = MX.stream_independence(
                    a["image"], b["image"], region, repeat=repeat["image"] if floor else None,
                    original=original["image"] if floor else None, same_device=len(devices) == 1)
        for j in labels:
            a, b = get(alias, new_image, j), get(alias, base_image, j)
            if not complete(a, b):
                swaps[f"{alias}|m{j}"] = {"status": "MISSING_SAMPLE"}
                continue
            swaps[f"{alias}|m{j}"] = MX.noise_swap_reading(a["label_raw"], b["label_raw"], a["ids"], b["ids"],
                                                           region, codec)
    return uv, swaps, indep


def _pre_scenarios(cfg, plan, reader, refs, rule):
    ps = cfg["sampling"]["pre_scenario"]
    arm = ps["arm"]
    if arm not in plan["arms"]:
        return {"status": "NOT_PLANNED"}
    out = {}
    for alias in plan["pair_order"]:
        ref = refs[alias]
        region = np.asarray(ref["A"], bool)
        case = {"k_shape": MX.k_shape_reading(ref), "outputs": {}, "k_pairs": {}, "h_pairs": {}, "q14": {}}
        got = {}
        for frame, h, seeds in product(ps["frames"], ps["h"], _pairs(ps["seeds"])):
            s = reader.sample(_sample_key(arm, "pre_scenario", alias, seeds, frame, f"h{int(h)}"))
            name = f"{frame}|h{int(h)}|i{seeds[0]}|m{seeds[1]}"
            if s is None or s["status"] != "COMPLETE":
                case["outputs"][name] = {"status": "MISSING_SAMPLE"}
                continue
            got[(frame, int(h), tuple(seeds))] = s
            case["outputs"][name] = {**MX.scenario_reading(s["image"], s["ids"], ref, ref[frame], rule),
                                     "k_sha256": s["record"]["record"].get("k_sha256"),
                                     "k_pooled_sha256": s["record"]["record"].get("k_pooled_sha256")}
        frames, hs = list(ps["frames"]), [int(h) for h in ps["h"]]
        for h, seeds in product(hs, _pairs(ps["seeds"])):
            pair = [got.get((f, h, tuple(seeds))) for f in frames[:2]]
            name = f"h{h}|i{seeds[0]}|m{seeds[1]}"
            if len(frames) < 2 or None in pair:
                case["k_pairs"][name] = {"status": "MISSING_SAMPLE"}
                continue
            pooled = [p["record"]["record"].get("k_pooled_sha256") for p in pair]
            if pooled[0] is not None and pooled[0] == pooled[1]:
                case["k_pairs"][name] = {"status": "NA", "reason": "K0 and K1s are identical after pooling"}
                continue
            diff = np.asarray(ref[frames[0]], bool) & ~np.asarray(ref[frames[1]], bool)
            reading = MX.scenario_pair(pair[0]["image"], pair[0]["ids"], pair[1]["image"], pair[1]["ids"], region)
            reading["id1_fraction_in_K0_minus_K1s"] = {
                f: (None if not diff.any() else float((np.asarray(p["ids"])[diff] == MX.CAVITY_ID).mean()))
                for f, p in zip(frames, pair)}
            reading["image_mean_in_K0_minus_K1s"] = {
                f: (None if not diff.any() else float(np.asarray(p["image"], np.float64)[diff].mean()))
                for f, p in zip(frames, pair)}
            case["k_pairs"][name] = {"status": "OK", **reading}
        for frame, seeds in product(frames, _pairs(ps["seeds"])):
            pair = [got.get((frame, h, tuple(seeds))) for h in sorted(hs)]
            name = f"{frame}|i{seeds[0]}|m{seeds[1]}"
            case["h_pairs"][name] = ({"status": "MISSING_SAMPLE"} if None in pair or len(pair) < 2 else
                                     {"status": "OK", **MX.scenario_pair(pair[0]["image"], pair[0]["ids"],
                                                                         pair[-1]["image"], pair[-1]["ids"], region)})
        for frame, h in product(frames, hs):
            samples = {int(sd[0]): got.get((frame, h, tuple(sd))) for sd in _pairs(ps["seeds"])}
            if None in samples.values() or len(samples) < 2:
                case["q14"][f"{frame}|h{h}"] = {"status": "MISSING_SAMPLE"}
                continue
            case["q14"][f"{frame}|h{h}"] = MX.q14_matrix({k: v["image"] for k, v in samples.items()},
                                                         {k: v["ids"] for k, v in samples.items()}, region, ref["F"],
                                                         ref["level"], ref["spacing"], rule)
        out[alias] = case
    return out


def _changes(cfg, plan, reader, refs, kind):
    block = cfg["sampling"][kind]
    arm = block["arm"]
    if arm not in plan["arms"]:
        return {"status": "NOT_PLANNED"}
    out = {}
    for spec in plan["samples"]:
        if spec["kind"] != kind:
            continue
        name = spec["key"].split("/", 2)[2]
        s = reader.sample(spec["key"])
        base = reader.sample(_sample_key(arm, "capacity", spec["alias"], spec["seeds"]))
        if s is None or base is None or base["status"] != "COMPLETE":
            out[name] = {"status": "MISSING_SAMPLE"}
        elif s["status"] == "NA":
            out[name] = {"status": "NA", "reason": s["record"].get("reason")}
        else:
            out[name] = {"status": "OK", "intervention": spec.get("intervention"), "h": spec.get("h"),
                         **MX.change_reading(s["image"], s["ids"], base["image"], base["ids"], refs[spec["alias"]])}
    return out


def _text_reference(plan, reader):
    out = {}
    for spec in plan["samples"]:
        if spec["kind"] != "text_reference":
            continue
        s = reader.sample(spec["key"])
        if s is None or s["status"] != "COMPLETE":
            out[spec["key"]] = {"status": "MISSING_SAMPLE"}
            continue
        ids = np.asarray(s["ids"])
        out[spec["key"]] = {"status": "OK", "voxels": {str(k): int((ids == k).sum()) for k in range(4)},
                            "note": "free text-only sample: never compared voxel-wise with a person"}
    return out


def _e_inputs(state):
    blocked = [f"{arm}: {status} ({reason})" for arm in ("FULL16", "SELF16")
               for status, reason in [_blocked_reason(state, arm) if arm in state.plan["arms"] else
                                      ("NOT_PLANNED", "not in arms_to_train")] if status]
    flags = sorted(state.manifest.get("flags", []))
    return flags, ("; ".join(blocked) or None)


def phase_e(state):
    """Evaluation from the saved samples only (after every planned sample is resolved); the reading is never
    PROMOTE."""
    if _done(state, "E"):
        return
    unresolved = [s["key"] for s in state.plan["samples"] if not _done(state, f"S/{s['key']}")]
    if unresolved:
        raise SessionStop("S_INCOMPLETE", f"{len(unresolved)} planned sample(s) are not committed yet "
                                          f"(first {unresolved[:2]})")
    ensure_cohort(state)
    flags, blocked = _e_inputs(state)
    scores, decision = evaluation_tables(state.cfg, state.plan, _Reader(state), state.pipeline.reference,
                                         flags=flags, blocked=blocked)
    s_rel, s_digest = _write_json(state, "E/scores.json", scores)
    d_rel, d_digest = _write_json(state, "E/decision.json", decision)
    _commit(state, "E", {s_rel: s_digest, d_rel: d_digest}, record=d_rel, scores=s_rel,
            decision=decision["decision"], inputs={"flags": flags, "blocked": blocked})
    state.say(f"E: {decision['decision']} ({decision['reason']})")


# ------------------------------------------------------------------------------------------------ driver ----

RUNNERS = {"G": phase_g, "W": phase_w, "V": phase_v, "M": phase_m, "BUDGET": phase_budget, "C": phase_c,
           "T": phase_t, "S": phase_s, "E": phase_e}


def run_phase(state, phase):
    """One phase. A session stop is returned to the caller; any other error is recorded (redacted traceback) and
    raised."""
    if phase not in RUNNERS:
        raise ValueError(f"unknown phase {phase!r}; phases are {PHASES}")
    try:
        RUNNERS[phase](state)
    except SessionStop:
        raise
    except Exception as error:  # IntegrityError (hard stop) included: recorded, then raised
        _failure(state, phase, error)
        raise


def run(state, *, until="E"):
    """Phases G -> E in order until ``until``. Returns ``{"status", "message"}``; a hard stop raises
    ``IntegrityError``."""
    for phase in PHASES:
        try:
            run_phase(state, phase)
        except SessionStop as stop:
            state.say(f"SESSION STOP {stop.status}: {stop.message}")
            _publish(state)
            return {"status": stop.status, "message": stop.message, "phase": phase, "record": stop.record}
        if phase == until:
            break
    _publish(state)
    return {"status": "OK", "message": f"phases up to {until} complete", "phase": until}


def summarize(state):
    """Unit counts by phase and status, the flags and the decision when present (aliases only)."""
    counts = {}
    for key, unit in _units(state).items():
        phase = key.split("/")[0]
        counts.setdefault(phase, {}).setdefault(unit["status"], 0)
        counts[phase][unit["status"]] += 1
    e = _units(state).get("E")
    return {"run_tag": state.cfg["run_tag"], "session": state.session, "device": state.slug,
            "flags": sorted(state.manifest.get("flags", [])), "units": counts,
            "decision": None if e is None else e.get("decision"), "unsynced": sorted(state.unsynced),
            "manifest_pending": state.manifest_pending}


# ----------------------------------------------------------------------------------------------- rescore ----

class _FolderState:
    """A read-only view of a downloaded run folder for ``_Reader`` (no Drive, nothing written)."""

    def __init__(self, root, manifest):
        self.root, self.manifest, self.verified = Path(root), manifest, {}
        self.drive = LocalDrive(root)


def rescore(root, *, cfg, pipeline):
    """Read-only: verify identity, plan and every recorded file, re-derive the cohort lock, recompute every codec
    decision and the evaluation tables from the saved outputs and compare them byte for byte with the stored files.
    Returns ``{"equal", "differences", "checked"}``; writes nothing (a corrupt file is a hard stop)."""
    root = Path(root)
    identity = _sidecar_json(root / IDENTITY, IDENTITY)
    plan = _sidecar_json(root / PLAN, PLAN)
    if canonical_json(plan) != canonical_json(build_plan(cfg)) or identity.get("config_sha256") != config_sha256(cfg):
        raise IntegrityError("rescore: the config differs from the run's identity or plan")
    manifest = strict_json((root / MANIFEST).read_text(encoding="utf-8"))
    view = _FolderState(root, manifest)
    for key, unit in manifest["units"].items():
        if unit["status"] in DONE:
            for relative, digest in unit.get("files", {}).items():
                _verified(view, relative, digest)
    reader = _Reader(view)
    lock = plain(pipeline.lock_cohort())
    check_cohort(lock, cfg)
    stored_lock = reader.json("G")
    if stored_lock["lock_sha256"] != lock["lock_sha256"]:
        raise IntegrityError("rescore: the re-derived cohort lock differs from the run's lock")
    differences, checked = [], []
    for codec in plan["codecs_checked"]:
        key = f"V/decision/{codec}"
        if manifest["units"].get(key, {}).get("status") != "COMPLETE":
            continue
        table = codec_tables(cfg, plan, stored_lock, codec, reader, pipeline.reference)
        _compare(view, key, manifest["units"][key]["record"], table, differences)
        checked.append(key)
    e = manifest["units"].get("E")
    if e is not None and e["status"] == "COMPLETE":
        inputs = e.get("inputs") or {}
        scores, decision = evaluation_tables(cfg, plan, reader, pipeline.reference, flags=inputs.get("flags", ()),
                                             blocked=inputs.get("blocked"))
        _compare(view, "E", e["scores"], scores, differences)
        _compare(view, "E", e["record"], decision, differences)
        checked.append("E")
    return {"equal": not differences, "differences": differences, "checked": checked}


def _compare(view, key, relative, obj, differences):
    stored = (view.root / relative).read_bytes()
    fresh = canonical_json(obj).encode("utf-8")
    if stored != fresh:
        differences.append(f"{key}: {relative} differs from the recomputed table ({len(stored)} vs {len(fresh)} B)")


# ------------------------------------------------------------------------------------------------- check ----

def load_config(path):
    return strict_json(Path(path).read_text(encoding="utf-8"))


def check(repo_root, config_path, *, counts=True):
    """``--check``: the config (strict), the spec (pinned SHA-256, equal to the config's), the vendored upstream
    hashes, the plan and, when ``counts``, the meta-device parameter counts of the 3D models against the spec."""
    from .spec import SPEC_SHA256, load_spec, verify_upstream

    problems = []
    cfg = load_config(config_path)
    spec = load_spec(repo_root)
    if cfg["spec"]["sha256"] != SPEC_SHA256:
        problems.append("the config pins another spec SHA-256")
    problems += verify_upstream(repo_root, spec)
    plan = build_plan(cfg)
    kinds = {}
    for s in plan["samples"]:
        kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
    out = {"plan": {"arms": plan["arms"], "pair_order": plan["pair_order"], "codec_modes": plan["codec_modes"],
                    "samples": len(plan["samples"]), "by_kind": kinds},
           "plan_sha256": sha256_bytes(canonical_json(plan).encode())}
    if counts:
        try:
            out["parameters"] = meta_parameter_counts()
            want = spec["weights"]
            for name, key in (("unet_14", "unet3d_pre_expected"), ("unet_4", "unet3d_reference_expected"),
                              ("jca", "jca_expected"), ("vae", "vae3d_expected")):
                if out["parameters"].get(name) != want[key]:
                    problems.append(f"{name}: {out['parameters'].get(name)} parameters, the spec says {want[key]}")
        except ImportError as error:
            problems.append(f"the 3D model modules are not importable yet ({error})")
    out["problems"], out["ok"] = problems, not problems
    return out


def meta_parameter_counts():
    """Parameter counts of the full 3D models built on the meta device (Owner A's ``unet.UNet3D`` and
    ``vae.AutoencoderKL3D`` with their contract defaults)."""
    import torch

    from .unet import UNet3D
    from .vae import AutoencoderKL3D

    with torch.device("meta"):
        u14 = UNet3D(in_channels=14)
        u4 = UNet3D(in_channels=4)
        vae = AutoencoderKL3D()

    def count(module):
        return sum(p.numel() for p in module.parameters())

    jca = sum(p.numel() for n, p in u14.named_parameters() if ".attn3." in n)
    return {"unet_14": count(u14), "unet_4": count(u4), "jca": jca, "vae": count(vae)}
