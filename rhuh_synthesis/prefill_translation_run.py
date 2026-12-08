"""Colab runner of EXP-2026-015 (card §11-§13): P0 bind -> P1 prepare -> P2 sanity -> P3 train -> P4 generate
-> P5 score -> P6 review -> P7 publish, one config and one pipeline.

- P0 binds the parent I12 step-500 run, K1 (architecture dependency of the strict load), the private bundle
  and the 24 frozen TRAIN sources, then locks fit 18 / dev 6 and loads the models once. The edit-mask
  column of conv_in is zeroed before the common-init hash.
- P1 builds every case's PRE-only generation inputs and VAE-mean latents P and S; the POST target Y,
  V/O cells and rET pools only for the fit cases (training). Dev targets are first read in P5.
- P2 runs the analytic objective checks, a CPU next-update exactness check on a small model and four
  reversible smoke updates (one per arm) on the real UNet, then restores the common init by hash.
- P3 trains A, B, C, D in that order, each 500 updates from the common init with a new AdamW, keyed draws
  and fixed monitors at 250/500; compact endpoint weights, draw ledger and reload check per arm.
- P4 generates 96 learned units + 4 mask controls from PRE-only inputs (one forward per slice at t = 501),
  saves raw (unclipped) and composed MRI on the 1 mm frame and the latent prediction per unit.
- P5 reads targets after generation and scores the saved files; P6 draws the arm-masked gallery and the
  decision draft; P7 publishes everything with a SHA256 manifest and Drive MD5.

Outputs go to ``RHUH-GBM/synthesis/EXP-2026-015/prefill_translation/<RUN_TAG>``, written locally first and
uploaded by group; a Drive failure keeps a pending list and never reruns GPU work. ``resume=True``
continues the same identity; an arm that started without completing is INCOMPLETE and stops the run
(card §12): no exact resume from weights alone, no silent retraining.
"""
import gc
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from . import generator_diagnosis_r2_launch as L
from . import generator_diagnostics_gpu as GPU
from . import generator_diagnostics_launch as L1
from . import generator_diagnostics_regions as GR
from . import prefill_translation_data as D
from . import prefill_translation_model as M
from . import scaffold_conditioning as SC
from . import text3d_review as R

VERSION = D.VERSION
PHASES = ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7")
OWN_CODE = ("prefill_translation_data.py", "prefill_translation_model.py", "prefill_translation_run.py",
            "prefill_translation_report.py")
CODE = tuple(dict.fromkeys(OWN_CODE + L.CODE + (
    "text3d_geometry.py", "text3d_scenarios.py", "centroid_geometry.py", "scaffold_conditioning.py",
    "text3d_image_only_model.py", "working_grid.py", "representation.py", "model.py", "codec.py",
    "drive_api.py", "text3d_gpu_run.py", "text3d_gpu_launch.py", "scaffold_conditioning_experiment.py",
    "scaffold_conditioning_io.py", "text3d_image_only_tv_launch.py", "pilot.py")))
OOM = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)


# ------------------------------------------------------------------------------------------------ state ----

class PrefillRun:
    """Run state shared by the notebook cells; holds no secret and prints no patient identifier."""

    def __init__(self, **values):
        self.status = {phase: {} for phase in PHASES}
        self.locks, self.arms, self.units, self.scores = {}, {}, {}, {}
        self.inputs, self.latents, self.cache, self.figures, self.timings = {}, {}, {}, {}, {}
        self.blocked, self.models, self.unet, self.resident, self.drive = None, None, None, None, None
        self.session, self.resumed = 1, False
        self.__dict__.update(values)

    def __repr__(self):
        return (f"PrefillRun(run_tag={self.run_tag!r}, fit={len(getattr(self, 'fit', []))}, "
                f"dev={len(getattr(self, 'dev', []))}, arms={ {k: v.get('status') for k, v in self.arms.items()} }, "
                f"units={len(self.units)}, blocked={self.blocked!r})")

    def publish(self, paths=None):
        if self.drive is None:
            return {"uploaded": 0, "kept": 0, "failed": {}}
        status = self.drive.sync(paths=paths)
        self.say(f"Drive: {status['uploaded']} uploaded, {status['kept']} kept, {len(status['failed'])} pending")
        return status

    @property
    def generated(self):
        return list(self.cfg["cohort"]["pilots"]) + list(self.cfg["cohort"]["dev"])


def _precision():
    return "bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "fp32"


def _phase_done(state, phase, status):
    state.status[phase].update(status)
    path = L._write_json(state, f"status/{phase}.json", {"phase": phase, "status": status})
    L._done(state, "phase", phase, path, status.get("status", "COMPLETE"))
    return path


REQUIRES = {"P1": "P0", "P2": "P1", "P3": "P2", "P4": "P3", "P5": "P4", "P6": "P5"}


def _require(state, phase, *, models=True):
    """Models loaded, the run not blocked, the previous phase passed and (after P1) this session's latents built."""
    if models and (state.unet is None or state.models is None):
        raise RuntimeError("Models are not loaded: run prepare_prefill_translation(..., load_models=True) first")
    if state.blocked:
        raise RuntimeError(f"Run blocked: {state.blocked}")
    previous = REQUIRES.get(phase)
    if previous and state.status[previous].get("pass") is not True:
        raise RuntimeError(f"{previous} has not passed in this run: {phase} is blocked (card §11)")
    if phase not in ("P0", "P1") and not state.latents:
        raise RuntimeError("Run P1 (prepare_inputs) in this session first: latents are rebuilt and checked each session")


def _sha(path):
    from .text3d_gpu_launch import _sha as sha

    return sha(path)


def _tensor_sha(value):
    array = np.ascontiguousarray(torch.as_tensor(value).detach().cpu().numpy())
    return hashlib.sha256(array.tobytes()).hexdigest()


# -------------------------------------------------------------------------------------------- identity ----

def _identity(state, parent_identity, training, bundle_sha256):
    repo = state.repo
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    identity = {"version": VERSION, "config": state.cfg, "run_tag": state.run_tag,
                "parent": {"run_tag": state.cfg["parent"]["run_tag"],
                           "identity_sha256": parent_identity["identity_sha256"],
                           "checkpoint_sha256": training["checkpoints"]["500"]["sha256"],
                           "training_record_sha256": R._json_hash(training)},
                "k1": {"sha256": state.k1["sha256"], "lineage_sha256": state.k1["lineage_sha256"],
                       "role": "architecture dependency of the strict I12 load"},
                "bundle_sha256": bundle_sha256, "source_exports": parent_identity["source_exports"],
                "roster": {"fit": state.fit, "dev": state.dev, "pilots": list(state.cfg["cohort"]["pilots"])},
                "code_sha256": {"rhuh_synthesis/" + name: _sha(repo / "rhuh_synthesis" / name) for name in CODE
                                if (repo / "rhuh_synthesis" / name).is_file()},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "scope": "TRAIN internal development of one recipe; not a production model or validation"}
    identity["identity_sha256"] = R._json_hash(identity)
    return identity


def _resume(state, identity):
    """Reload the completed records of the same identity; any other identity refuses the resume."""
    saved = json.loads(L._local_or_fetch(state, "identity.json").read_text(encoding="utf-8"))
    if saved.get("identity_sha256") != identity["identity_sha256"]:
        keys = sorted(key for key in set(saved) | set(identity)
                      if key != "identity_sha256" and saved.get(key) != identity.get(key))
        raise ValueError("Resume refused: the identity differs in " + ", ".join(keys)
                         + ". A change of config, code, parent or sources needs a new RUN_TAG")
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
        value = json.loads(L._local_or_fetch(state, entry["path"]).read_text(encoding="utf-8"))
        kind, key = entry["kind"], entry["key"]
        if kind == "lock":
            state.locks[key] = value
        elif kind in ("arm", "arm_start"):
            if kind == "arm" or key not in state.arms:
                state.arms[key] = value
        elif kind == "unit":
            state.units[key] = value
        elif kind == "score":
            state.scores[key] = value
        elif kind == "phase":
            state.status[value["phase"]].update(value["status"])
        count += 1
    state.say(f"Resume: {count} completed records reloaded (arms {sorted(state.arms)}, {len(state.units)} units)")
    return count


# ---------------------------------------------------------------------------------------------------- P0 ----

def _r3_roster(state, api, inventory):
    """Cross-check fit/dev with the R3 cohort lock on Drive (read only); UNAVAILABLE keeps the config roster."""
    from .drive_api import DriveRun

    cfg = state.cfg
    local = Path(state.output).parent / f"{state.run_tag}_r3_reference"
    try:
        r3 = DriveRun.open(api, ("RHUH-GBM", "synthesis"), (*cfg["parent"]["r3_drive_run"], cfg["parent"]["r3_run_tag"]),
                           local, expect_in_base=("EXP-2026-001",), inventory=inventory)
        record = json.loads(r3.fetch("p0/cohort.json").read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, FileNotFoundError) as error:
        return {"status": "UNAVAILABLE", "reason": f"{type(error).__name__}: {error}"[:300]}
    match = sorted(record.get("adaptation", [])) == state.fit and sorted(record.get("confirmation", [])) == state.dev
    if not match:
        raise ValueError("The registered fit/dev roster differs from the R3 cohort lock")
    return {"status": "MATCH", "run_tag": cfg["parent"]["r3_run_tag"]}


def prepare_prefill_translation(*, api, dataset_root, bundle_path, run_tag, repo_root=".", resume=False,
                                parent_local_root="/content/text3d_image_only",
                                local_root="/content/prefill_translation", load_models=True, say=print):
    """P0: bind every input, lock fit/dev, load the models once, zero the edit-mask column, hash the common init."""
    from .drive_api import DriveInventory, DriveRun
    from .text3d_gpu_data import load_bundle
    from .text3d_gpu_launch import check_k1, gpu_information, validate_run_tag
    from .text3d_image_only_tv_launch import _parent, _parent_file
    from .text3d_probe import load_config, training_sources

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    began = time.perf_counter()
    repo, dataset = Path(repo_root).resolve(), Path(dataset_root).resolve()
    cfg = D.load_config(repo)
    validate_run_tag(run_tag)
    parent_tag = cfg["parent"]["run_tag"]
    output = Path(local_root).resolve() / run_tag
    parent_local = Path(parent_local_root).resolve() / parent_tag
    k1_local = Path(parent_local_root).resolve() / "K1_read_only"
    for other in (parent_local, k1_local):
        if output == other or output.is_relative_to(other) or other.is_relative_to(output):
            raise ValueError("EXP-2026-015 output must be separate from the parent/K1 folders")
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("RUN_TAG already has results; keep them, choose a new RUN_TAG or pass resume=True")
    hardware = gpu_information() if load_models else {"device": "NOT_REQUESTED_CPU_ONLY"}
    inventory = DriveInventory(api)
    drives = {}

    def get_parent():
        if "parent" not in drives:
            drives["parent"] = DriveRun.open(api, ("RHUH-GBM", "synthesis"), (*cfg["parent"]["drive_run"], parent_tag),
                                             parent_local, expect_in_base=("EXP-2026-001",), inventory=inventory)
        return drives["parent"]

    def get_k1():
        if "k1" not in drives:
            drives["k1"] = DriveRun.open(api, ("RHUH-GBM", "synthesis"),
                                         (*cfg["parent"]["k1_drive_run"], parent_cfg["model"]["k1_tag"]), k1_local,
                                         expect_in_base=("EXP-2026-001",), inventory=inventory)
        return drives["k1"]

    say(f"P0: binding parent {parent_tag} (config, identity, 500-update record, step-500 checkpoint hash)")
    parent_cfg, parent_identity, training, weights = _parent(parent_local, get_parent, repo)
    geometry = D.check_parent_geometry(cfg, parent_cfg)
    recipe = {key: (parent_cfg["training"][key], cfg["training"][key])
              for key in ("lr", "weight_decay", "effective_batch", "microbatch")}
    if any(a != b for a, b in recipe.values()) or "500" not in training["checkpoints"]:
        raise ValueError(f"Training recipe differs from the parent I12 ({recipe}) or the step-500 record is missing")
    bundle = load_bundle(bundle_path)
    if bundle.sha256 != cfg["parent"]["bundle_sha256"] or parent_identity["bundle_sha256"] != bundle.sha256:
        raise ValueError("Private bundle differs from the registered/parent bundle SHA256")
    sources = training_sources(dataset, load_config(repo))
    if (len(sources) != cfg["cohort"]["train_cases"] or set(sources) != set(bundle.metadata["source_exports"])
            or parent_identity["source_exports"] != bundle.metadata["source_exports"]):
        raise ValueError("Parent I12, private bundle and the frozen 24-case TRAIN roster differ")
    for alias, path in sources.items():
        if not path.is_file() or _sha(path) != parent_identity["source_exports"][alias]["npz_sha256"]:
            raise ValueError(f"{alias}: TRAIN source differs from the parent I12 run")
    dev, pilots = sorted(cfg["cohort"]["dev"]), list(cfg["cohort"]["pilots"])
    fit = sorted(alias for alias in sources if alias not in dev)
    if (not set(dev) <= set(sources) or len(fit) != cfg["cohort"]["fit_cases"] or not set(pilots) <= set(fit)):
        raise ValueError("The 24-case roster does not split into the registered fit 18 / dev 6 with both pilots")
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
    state = PrefillRun(cfg=cfg, parent_cfg=parent_cfg, run_tag=run_tag, output=output, drive=drive, say=say,
                       repo=repo, dataset=dataset, hardware=hardware, environment=L1._environment(),
                       training=training, weights=Path(weights), k1=k1, k1_record=k1_record, sources=sources,
                       source_exports=parent_identity["source_exports"], fit=fit, dev=dev,
                       resumed=bool(resume), parent_identity=parent_identity)
    roster = _r3_roster(state, api, inventory)
    state.identity = _identity(state, parent_identity, training, bundle.sha256)
    if resume:
        _resume(state, state.identity)
        files = []
    else:
        files = [L1._json(output / "config.json", cfg), L1._json(output / "identity.json", state.identity),
                 L1._json(output / "parent_reference.json", {"identity": parent_identity, "training": training,
                                                             "geometry": geometry, "recipe": recipe,
                                                             "r3_roster": roster})]
    files.append(L._session(state))
    state.publish(files)
    say(f"Session {state.session} of {run_tag}" + (" (resumed: completed records kept, never recomputed)"
                                                   if resume else ""))
    _lock_cohort(state, roster)
    state.timings["P0_cpu"] = time.perf_counter() - began
    if load_models:
        load_models_prefill(state)
        _phase_done(state, "P0", {"status": "COMPLETE", "pass": True, "device": hardware.get("device"),
                                  "common_init_sha256": state.common_sha})
    return state


def _lock_cohort(state, roster):
    """fit/dev/pilots, the dev rET flag counts and the input-availability audit, before any model output."""
    if "cohort" in state.locks:
        return state.locks["cohort"]
    cfg = state.cfg
    flags = {}
    for alias in state.dev:
        with np.load(state.sources[alias], allow_pickle=False) as archive:
            flags[alias] = int(SC.train_flag(archive["label"]))
    counts = {"rET+": sum(flags.values()), "rET-": len(flags) - sum(flags.values())}
    if counts != cfg["cohort"]["dev_flag_counts"]:
        raise ValueError(f"Dev rET flag counts {counts} differ from the registered {cfg['cohort']['dev_flag_counts']}")
    record = {"fit": state.fit, "dev": state.dev, "pilots": list(cfg["cohort"]["pilots"]), "dev_flag_counts": counts,
              "r3_roster": roster, "status": "LOCKED",
              "reading": "dev = internal development on historical TRAIN (seen by K1/I12 and R3), not a validation",
              "input_audit": {
                  "generation": "GenerationInputs: PRE image, PRE labels (1/2/3), PRE support, frame affine, "
                                "PRE-only 20-name family (placeholder flag), empty prompt, seed",
                  "training_target": "TargetBundle: registered POST image, POST support/foreground, POST label "
                                     "(rET pools only); fit cases only, never a model input",
                  "scoring": "TargetBundle of the generated cases, read after their units are saved",
                  "never": "observed rET flag or prompt, POST points, TRAIN_OBSERVED SDF, cavity GT, POST-based crop"}}
    path = L._write_json(state, "p0/cohort.json", record)
    L._done(state, "lock", "cohort", path, "LOCKED")
    state.locks["cohort"] = record
    state.publish([path, state.output / "completed.jsonl"])
    state.say(f"Cohort: fit {len(state.fit)} (pilots {record['pilots']}), dev {state.dev} {counts}; "
              f"R3 roster {roster['status']}")
    return record


def load_models_prefill(state):
    """VAE/CLIP/scheduler once; K1-built image-only UNet, strict I12 load, edit-mask column zeroed, common hash."""
    from . import scaffold_conditioning_experiment as X
    from .text3d_gpu_launch import load_gpu_models
    from .text3d_image_only_model import convert_image_only

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    began = time.perf_counter()
    state.say(f"GPU: {state.hardware['device']}; loading VAE/CLIP and the saved I12 step-500 UNet")
    make_unet4, models = load_gpu_models(state.parent_cfg, state.k1_record, state.k1["path"], say=state.say)
    alphas = M.frozen_alphas(models["noise_scheduler"])  # before any add_noise can move the scheduler's table
    device = next(models["vae"].parameters()).device
    unet = X.build_unet(make_unet4, state.k1["path"], state.k1["sha256"], 12, device=device).float()
    conversion = convert_image_only(unet)
    state.train_flags = {name: bool(p.requires_grad) for name, p in unet.named_parameters()}
    checkpoint = state.training["checkpoints"]["500"]
    if _sha(state.weights) != checkpoint["sha256"]:
        raise ValueError("I12 step-500 weights differ from their recorded SHA256")
    unet.load_state_dict(torch.load(state.weights, map_location="cpu", weights_only=True), strict=True)
    i12_sha = M.state_sha256(unet)
    column = M.zero_edit_column(unet)
    state.common_sha = M.state_sha256(unet)
    unet.eval().requires_grad_(False)
    a, b, coefficients = M.coefficients(alphas, state.cfg["objective"]["timestep"],
                                       reference=D.schedule_coefficients(state.cfg["objective"]),
                                       tolerance=state.cfg["objective"]["coefficient_tolerance"])
    embedding = models["encode_text"]([state.cfg["inputs"]["text"]])[0].detach().cpu().float()
    state.models, state.unet, state.resident = models, unet, "COMMON"
    state.alphas, state.a, state.b, state.embedding = alphas, a, b, embedding
    locked = state.locks.get("common_init")
    if locked is not None and locked.get("common_init_sha256") != state.common_sha:
        raise ValueError("The rebuilt common init differs from the locked one")
    state.model_record = {
        "conversion": conversion, "i12_checkpoint_sha256": checkpoint["sha256"], "i12_state_sha256": i12_sha,
        "recorded_state_sha256": checkpoint.get("state_sha256"), "edit_column": column,
        "common_init_sha256": state.common_sha, "coefficients": coefficients,
        "text": {"prompt": state.cfg["inputs"]["text"], "embedding_shape": list(embedding.shape),
                 "embedding_sha256": _tensor_sha(embedding), "rule": "empty string through tokenizer/CLIP"},
        "in_channels": int(unet.config.in_channels), "out_channels": int(unet.config.out_channels),
        "trainable_tensors": sum(state.train_flags.values()), "device": state.hardware.get("device"),
        "precision": _precision(), "seconds": time.perf_counter() - began}
    if locked is None:
        path = L._write_json(state, "p0/models.json", state.model_record)
        L._done(state, "lock", "common_init", path, "LOCKED")
        state.locks["common_init"] = state.model_record
        state.publish([path, state.output / "completed.jsonl"])
    state.say(f"Models ready in {state.model_record['seconds']:.0f}s; edit-mask column 11 zeroed; common init "
              f"{state.common_sha[:12]}; a={coefficients['a_float32']:.10f} b={coefficients['b_float32']:.10f}")
    return state


def ensure_weights(state, name, *, force=False):
    """Make ``COMMON`` (I12 + zeroed column, hash checked) or a completed arm's endpoint the resident weights."""
    if state.resident == name and not force:
        return
    if name == "COMMON":
        if _sha(state.weights) != state.training["checkpoints"]["500"]["sha256"]:
            raise ValueError("I12 weights differ from their recorded SHA256")
        state.unet.load_state_dict(torch.load(state.weights, map_location="cpu", weights_only=True), strict=True)
        M.zero_edit_column(state.unet)
        if M.state_sha256(state.unet) != state.common_sha:
            raise ValueError("The restored common init differs from its hash")
    else:
        arm = state.arms.get(name)
        if not arm or arm.get("status") != "COMPLETE":
            raise RuntimeError(f"Arm {name} has no completed endpoint weights")
        weights = arm["weights"]
        local = Path(weights.get("local") or "")
        if weights.get("local") and local.is_file():
            path = local
        elif weights.get("relative"):
            path = Path(L._local_or_fetch(state, weights["relative"]))
        else:
            raise RuntimeError(f"Arm {name}: its endpoint weights stayed on an earlier VM (not uploaded)")
        if _sha(path) != weights["sha256"]:
            raise ValueError(f"{name} weights differ from their recorded SHA256")
        state.unet.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    state.unet.eval().requires_grad_(False)
    state.resident = name


def run_phase(state, phase, function):
    """Notebook helper (card §17): run one phase unless the run is blocked. A failure stops every dependent
    phase: its traceback is kept, the run is marked blocked and the final publish cell still runs."""
    if state.blocked:
        state.say(f"{phase}: not run — the run is blocked ({state.blocked})")
        return None
    try:
        return function(state)
    except Exception as error:  # noqa: BLE001 - recorded with traceback; dependent phases stop
        trace = L._failure(state, phase, error)
        state.blocked = f"{phase}_FAILED: {type(error).__name__}"
        _phase_done(state, phase, {"status": "FAILED", "pass": False, "error": f"{type(error).__name__}: {error}"[:500],
                                   "traceback": L._rel(state, trace)})
        state.publish([trace, state.output / "completed.jsonl"])
        state.say(f"{phase}: FAILED ({type(error).__name__}: {str(error)[:200]}); traceback {L._rel(state, trace)}")
        return None


# ---------------------------------------------------------------------------------------------------- P1 ----

CACHE_ARRAYS = ("P", "S", "labels", "Y", "E", "edit", "V", "O")
HASH_KEYS = ("latent_sha256", "edit_sha256", "E_sha256", "O_sha256", "slab")


def _inputs_of(state, alias):
    """PRE-only generation inputs of one case (CPU; reads no POST field)."""
    sha = state.source_exports[alias]["npz_sha256"]
    return D.build_generation_inputs(alias, D.load_pre(state.sources[alias], alias, sha), state.cfg)


def _latents_of(state, alias, inputs, *, target):
    """VAE-mean latents P and S of one case; with ``target`` also Y, V, O, eligible slices and pools."""
    cfg, vae = state.cfg, state.models["vae"]
    cell, batch = cfg["geometry"]["cell"], cfg["generation"]["batch"]
    family = inputs.family
    E, edit = D.edit_fields(family, cell)
    row = {"start": int(family.zs.start), "slices": int(family.slices),
           "P": M.encode_mean(vae, GPU.grid_of(inputs.pre["pre_image"], family), batch),
           "S": M.encode_mean(vae, GPU.grid_of(family.source, family), batch),
           "labels": D.label_fractions(inputs.pre, family, cell).float(), "E": E, "edit": edit}
    record = inputs.record()
    if target:
        bundle = D.load_target(state.sources[alias], alias, state.source_exports[alias]["npz_sha256"], inputs)
        row["Y"] = M.encode_mean(vae, GPU.grid_of(bundle.post_image, family), batch)
        row["V"], row["O"], row["eligible"], row["pools"] = D.target_fields(inputs, bundle, cell)
        record.update(eligible_slices=len(row["eligible"]), O_cells=int(row["O"].sum()), V_cells=int(row["V"].sum()),
                      pools={name: len(value) for name, value in row["pools"].items()},
                      target_flag=bundle.flag, target_use="training target and loss cells (fit case)")
        del bundle
    record.update(E_cells=int(E.sum()), edit_fraction_sum=float(edit.sum()), **_row_hashes(row))
    return row, record


def _row_hashes(row):
    """Hashes that bind one case's P1 tensors (latents, label fractions, edit fields, loss cells, slab)."""
    keys = ("P", "S", "labels") + (("Y",) if "Y" in row else ())
    out = {"latent_sha256": {key: _tensor_sha(row[key]) for key in keys},
           "edit_sha256": _tensor_sha(torch.as_tensor(row["edit"])), "E_sha256": _tensor_sha(torch.as_tensor(row["E"])),
           "slab": [int(row["start"]), int(row["slices"])]}
    if "O" in row:
        out["O_sha256"] = _tensor_sha(torch.as_tensor(row["O"]))
    return out


def _save_cache(state, alias, row):
    """P1 cache of one case (card §11: CPU caches + provenance), so a resumed session trains and generates
    from the same tensors; never overwrites a file."""
    path = L._unique(state, state.output / "p1" / "cache" / f"{alias}.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: (row[key].numpy() if torch.is_tensor(row[key]) else np.asarray(row[key]))
              for key in CACHE_ARRAYS if key in row}
    arrays["window"] = np.asarray([row["start"], row["slices"]], np.int64)
    if "eligible" in row:
        arrays["eligible"] = np.asarray(row["eligible"], np.int64)
        arrays["pool_positive"] = np.asarray(row["pools"]["positive"], np.int64)
        arrays["pool_negative"] = np.asarray(row["pools"]["negative"], np.int64)
    with path.open("xb") as stream:
        np.savez(stream, **arrays)
    return path


def _load_cache(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}
    row = {"start": int(data["window"][0]), "slices": int(data["window"][1]),
           "edit": data["edit"].astype(np.float32, copy=False)}
    row.update({key: torch.from_numpy(data[key]) for key in ("P", "S", "labels", "Y") if key in data})
    row.update({key: data[key].astype(bool, copy=False) for key in ("E", "V", "O") if key in data})
    if "eligible" in data:
        row["eligible"] = [int(v) for v in data["eligible"]]
        row["pools"] = {"positive": [int(v) for v in data["pool_positive"]],
                        "negative": [int(v) for v in data["pool_negative"]]}
    return row


def _cached_row(state, alias, relative):
    """The locked P1 tensors of one case from the cache (this VM or Drive); None when not readable."""
    try:
        return _load_cache(L._local_or_fetch(state, relative))
    except (OSError, ValueError, KeyError, FileNotFoundError) as error:
        state.say(f"P1 {alias}: cache not readable ({type(error).__name__}); rebuilding and comparing hashes")
        return None


def _check_locked(alias, found, locked):
    differ = sorted(key for key in HASH_KEYS if found.get(key) != locked.get(key))
    if differ:
        raise ValueError(f"P1 {alias}: {', '.join(differ)} differ from the locked P1 inputs. Training and "
                         "generation must use the same tensors in every session: a new RUN_TAG is needed")


def prepare_inputs(state):
    """P1 (card §11): PRE-only inputs and latents of all 24 cases; targets for the 18 fit cases only.

    The first session builds, caches and locks every tensor. A resumed session reads the cached tensors
    (hash checked against the lock), rebuilds only the CPU geometry of the generated cases and checks its
    hashes; when a cache file is unreadable the tensors are rebuilt and must hash equal to the lock.
    """
    _require(state, "P1")
    if state.cache.get("P1_ready"):
        return state.status["P1"]
    began = time.perf_counter()
    cfg, cell = state.cfg, state.cfg["geometry"]["cell"]
    locked = state.locks.get("P1")
    records, files = {}, []
    for alias in state.fit + state.dev:
        target, generated = alias in state.fit, alias in state.generated
        state.say(f"P1 {alias}: " + ("locked tensors" if locked else
                                    "PRE-only family (20 names), latents P/S" + (", target Y, V/O, pools" if target else "")))
        inputs = _inputs_of(state, alias) if (generated or not locked) else None
        row = _cached_row(state, alias, locked["cache_files"][alias]) if locked else None
        if row is None:
            row, records[alias] = _latents_of(state, alias, inputs or _inputs_of(state, alias), target=target)
        if locked:
            _check_locked(alias, _row_hashes(row), locked["cases"][alias])
            if inputs is not None:
                E, edit = D.edit_fields(inputs.family, cell)
                rebuilt = {"family_sha256": inputs.family.sha256(), "edit_sha256": _tensor_sha(torch.as_tensor(edit)),
                           "E_sha256": _tensor_sha(torch.as_tensor(E))}
                if any(rebuilt[key] != locked["cases"][alias][key] for key in rebuilt):
                    raise ValueError(f"P1 {alias}: the rebuilt PRE-only geometry differs from the locked one")
        else:
            records[alias]["cache"] = L._rel(state, _save_cache(state, alias, row))
            files.append(state.output / records[alias]["cache"])
        state.latents[alias] = row
        if generated:
            state.inputs[alias] = inputs
        del inputs
        gc.collect()
    blocked = sorted(alias for alias in state.fit if not state.latents[alias]["eligible"])
    monitor = {alias: D.monitor_slices(state.inputs[alias].family, state.latents[alias]["eligible"],
                                       cfg["monitor"]["quantiles"]) for alias in cfg["monitor"]["cases"]}
    if locked:
        if locked["monitor_slices"] != monitor or locked["train_data_sha256"] != _train_hash(state):
            raise ValueError("Monitor slices or training tensors differ from the locked P1 (identity drift)")
    else:
        lock = {"cases": {alias: {key: record[key] for key in ("family_sha256",) + HASH_KEYS if key in record}
                          for alias, record in records.items()},
                "cache_files": {alias: record["cache"] for alias, record in records.items()},
                "train_data_sha256": _train_hash(state), "monitor_slices": monitor, "fit_without_O": blocked}
        files += [L._write_json(state, f"p1/cases/{alias}.json", record) for alias, record in records.items()]
        path = L._write_json(state, "p1/lock.json", lock)
        L._done(state, "lock", "P1", path, "BLOCKED" if blocked else "LOCKED")
        state.locks["P1"] = lock
        files += _source_target_figures(state, monitor) + [path]
        state.publish(files + [state.output / "completed.jsonl"])
    state.monitor_slices = monitor
    if blocked:
        state.blocked = "FIT_CASE_WITHOUT_O_CELLS: " + ",".join(blocked)
        _phase_done(state, "P1", {"status": "BLOCKED", "pass": False, "reason": state.blocked})
        state.say(f"P1 BLOCKED: {state.blocked} (card §8: no silent drop; amend the card)")
        return state.status["P1"]
    state.timings["P1"] = time.perf_counter() - began
    status = {"status": "COMPLETE", "pass": True, "cases": len(state.latents), "session": state.session,
              "source": "cache" if locked else "built",
              "eligible_slices": {a: len(state.latents[a]["eligible"]) for a in state.fit},
              "monitor_slices": monitor}
    _phase_done(state, "P1", status)
    state.cache["P1_ready"] = True
    state.say(f"P1: {len(state.latents)} cases ready ({status['source']}); monitor slices {monitor}")
    return status


def train_data(state):
    return {alias: state.latents[alias] for alias in state.fit}


def _train_hash(state):
    out = {}
    for alias in state.fit:
        row = state.latents.get(alias)
        if row is None or "Y" not in row:
            continue
        digest = hashlib.sha256()
        for key in ("P", "S", "Y", "labels"):
            digest.update(key.encode() + np.ascontiguousarray(row[key].numpy()).tobytes())
        for key in ("O", "edit"):
            digest.update(key.encode() + np.ascontiguousarray(np.asarray(row[key])).tobytes())
        digest.update(json.dumps(row["pools"], sort_keys=True).encode())
        out[alias] = digest.hexdigest()
    return out


def _source_target_figures(state, monitor):
    """Review figure per pilot (TRAIN): PRE, PRE-fill source and registered POST at the monitor slices."""
    from . import prefill_translation_report as REP

    files = []
    for alias, zs in monitor.items():
        if not zs:
            continue
        inputs = state.inputs[alias]
        bundle = D.load_target(state.sources[alias], alias, state.source_exports[alias]["npz_sha256"], inputs)
        path = L._unique(state, state.output / "p1" / f"source_target_{alias}.png")
        REP.source_target_figure(path, inputs, bundle.post_image, zs, state.cfg)
        files.append(path)
    return files


# ---------------------------------------------------------------------------------------------------- P2 ----

def _tiny_unet():
    from StableDiffusion.Our_UNet import UNet2DConditionModel

    from .text3d_image_only_model import convert_image_only

    model = UNet2DConditionModel(sample_size=8, in_channels=12, out_channels=4,
                                 down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                                 up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"), block_out_channels=(32, 64),
                                 layers_per_block=1, norm_num_groups=8, cross_attention_dim=32, attention_head_dim=4)
    convert_image_only(model)
    return model.cpu().float()


def run_sanity(state):
    """P2 (card §11, §17): analytic objective, CPU next-update exactness, 4 reversible GPU smoke updates."""
    _require(state, "P2")
    if state.status["P2"].get("pass") is True:
        return state.status["P2"]
    began = time.perf_counter()
    cfg, t = state.cfg, state.cfg["training"]
    data = train_data(state)
    pilots = cfg["monitor"]["cases"]
    batch = M.monitor_batch(data, {a: state.monitor_slices[a] for a in pilots}, cfg["monitor"]["seeds"][:1],
                            cfg["monitor"]["noise_stream"])
    analytic = M.analytic_checks(batch["S"], batch["Y"], batch["O"], batch["noise"], state.a, state.b, P=batch["P"])
    small = {key: batch[key][:4, ..., :16, :16] for key in ("S", "Y", "P", "labels", "noise")}
    small["O"] = batch["O"][:4, :16, :16].clone()
    small["O"][:, :2, :2] = True  # determinism check only: every row of the 16x16 tile keeps loss cells
    tiny = {"Z": small["S"], "Y": small["Y"], "O": small["O"], "condition": small["P"], "labels": small["labels"],
            "edit": batch["edit"][:4, :, :16, :16], "noise": small["noise"]}
    tiny_embedding = torch.linspace(-1, 1, 5 * 32).reshape(5, 32)
    exact = M.next_update_exact(_tiny_unet, tiny, a=state.a, b=state.b, embedding=tiny_embedding, lr=t["lr"],
                                weight_decay=t["weight_decay"])
    smoke = _smoke_updates(state, data)
    ok = analytic["pass"] and exact["pass"] and smoke["pass"]
    record = {"analytic": analytic, "cpu_next_update": exact, "gpu_smoke": smoke, "pass": ok,
              "smoke_updates": smoke["updates"], "seconds": time.perf_counter() - began,
              "reading": "contract checks only; GPU backward is not required to be bitwise reproducible"}
    path = L._write_json(state, "p2/sanity.json", record)
    L._done(state, "lock", "P2", path, "PASS" if ok else "FAIL")
    state.locks["P2"] = record
    state.publish([path, state.output / "completed.jsonl"])
    if not ok:
        state.blocked = "P2_SANITY_FAILED"
    _phase_done(state, "P2", {"status": "COMPLETE" if ok else "FAILED", "pass": ok,
                              "smoke_updates": smoke["updates"]})
    state.say(f"P2: analytic {analytic['pass']}, CPU next-update exact {exact['pass']}, GPU smoke {smoke['pass']} "
              f"({smoke['updates']} reversible updates)")
    return state.status["P2"]


def _smoke_updates(state, data):
    """One update per arm from the common init on its own draw stream, then the common init restored by hash."""
    from .pilot import release_maps_during_forward

    t = state.cfg["training"]
    shape = tuple(next(iter(data.values()))["P"].shape[1:])
    draws = M.Draws(t["draw_stream"] + "smoke|", shape)
    rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    rows, updates = [], 0
    try:
        for arm in D.ARMS:
            if updates >= state.cfg["budget"]["smoke_updates_max"]:
                break
            optimizer, _ = _restart(state)
            items = M.plan_update(data, sorted(data), draws, 1, t["effective_batch"],
                                  probability=t["positive_probability"])
            batch = M.build_batch(arm, items, data, draws, 1)
            with release_maps_during_forward(state.unet):
                microbatch = t["microbatch"]
                try:
                    row = M.run_update(state.unet, optimizer, batch, microbatch=microbatch, precision=_precision(),
                                       a=state.a, b=state.b, embedding=state.embedding)
                except OOM:
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    microbatch = 1
                    row = M.run_update(state.unet, optimizer, batch, microbatch=1, precision=_precision(),
                                       a=state.a, b=state.b, embedding=state.embedding)
            updates += 1
            rows.append(dict(row, arm=arm, microbatch=microbatch))
            _stop_training(state, optimizer)
    finally:
        torch.set_rng_state(rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        ensure_weights(state, "COMMON", force=True)
    restored = M.state_sha256(state.unet) == state.common_sha
    return {"rows": rows, "updates": updates, "restored_common_init": restored,
            "pass": restored and len(rows) == len(D.ARMS) and all(r["finite"] for r in rows)}


# ---------------------------------------------------------------------------------------------------- P3 ----

def _restart(state):
    """Common init (I12 + zeroed column, by hash), the parent's trainable flags, checkpointing, new AdamW."""
    from .text3d_gpu_run import _enable_training_checkpointing

    ensure_weights(state, "COMMON", force=True)
    unet = state.unet
    for name, parameter in unet.named_parameters():
        parameter.requires_grad_(state.train_flags[name])
    checkpointing = _enable_training_checkpointing(unet)
    t = state.cfg["training"]
    optimizer = torch.optim.AdamW((p for p in unet.parameters() if p.requires_grad), lr=t["lr"],
                                  weight_decay=t["weight_decay"])
    state.resident = None
    return optimizer, checkpointing


def _stop_training(state, optimizer):
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    for parameter in state.unet.parameters():
        parameter.grad = None
    state.unet.eval().requires_grad_(False)
    state.resident = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _log_updates(path):
    path = Path(path)
    if not path.is_file():
        return 0
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            count += int(row.get("finite") is not False and "loss" in row)
    return count


def budget_used(state):
    """Successful updates so far: P2 smoke + every arm (completed, failed, or started with its log lost = 500)."""
    smoke = int(state.locks.get("P2", {}).get("smoke_updates", 0))
    total = smoke
    for arm, record in state.arms.items():
        if "updates_done" in record:
            total += int(record["updates_done"])
        else:
            logs = sorted((state.output / "train" / arm).glob("train_log*.jsonl"))
            total += _log_updates(logs[-1]) if logs else int(state.cfg["training"]["updates"])
    return total


def _monitor_tuple(state):
    if "monitor_tuple" not in state.cache:
        cfg = state.cfg
        state.cache["monitor_tuple"] = M.monitor_batch(train_data(state), state.monitor_slices, cfg["monitor"]["seeds"],
                                                       cfg["monitor"]["noise_stream"])
    return state.cache["monitor_tuple"]


def run_arm(state, arm):
    """One arm: common init, 0 -> 250 -> 500 keyed updates, monitors, compact endpoint weights, reload check."""
    from .pilot import release_maps_during_forward
    from .text3d_gpu_run import _weights

    cfg, t = state.cfg, state.cfg["training"]
    data = train_data(state)
    shape = tuple(next(iter(data.values()))["P"].shape[1:])
    draws = M.Draws(t["draw_stream"], shape)
    digest, expected = M.expected_draws(data, draws, t["updates"], t["effective_batch"],
                                        probability=t["positive_probability"])
    tuple_batch = _monitor_tuple(state)
    log = L._unique(state, state.output / "train" / arm / "train_log.jsonl")
    log.parent.mkdir(parents=True, exist_ok=True)
    state.say(f"P3 {arm}: train {cfg['arms'][arm]}, 0->{t['updates']} updates from the common init (new AdamW)")
    began = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    optimizer, rows, ledger, start = None, [], {}, 0
    microbatch = state.cache.get("microbatch", t["microbatch"])
    files = [log]
    try:
        optimizer, checkpointing = _restart(state)
        with release_maps_during_forward(state.unet):
            for stop in sorted(t["monitor_updates"]):
                microbatch = M.train_arm(arm, state.unet, optimizer, data, draws, start=start, stop=stop,
                                         effective=t["effective_batch"], microbatch=microbatch,
                                         precision=_precision(), a=state.a, b=state.b, embedding=state.embedding,
                                         probability=t["positive_probability"], log_path=log, ledger=ledger,
                                         say=state.say, report_every=t["report_every"], error=OOM)
                stage = M.monitor(state.unet, tuple_batch, arm, a=state.a, b=state.b, embedding=state.embedding,
                                  stage=f"{arm}_{stop}")
                rows += stage
                state.unet.train()
                if stop != t["updates"]:
                    files.append(L._write_json(state, f"train/{arm}/monitor_{stop}.json", {"arm": arm, "rows": stage}))
                    state.publish([files[-1]])
                start = stop
        _stop_training(state, optimizer)
        optimizer = None
        upload = bool(cfg["output"]["upload_endpoint_weights"])
        folder = (state.output if upload else state.output.parent / f"{state.run_tag}_local_weights") / "train" / arm
        folder.mkdir(parents=True, exist_ok=True)
        path = L._unique(state, folder / f"unet_{arm}_step{t['updates']:06d}.pt")
        info = _weights(path, state.unet)
        probe = {key: tuple_batch[key][:2] for key in ("S", "P", "labels", "edit", "noise")}
        first = M.translate(state.unet, source=probe["S"], condition=M.condition_of(arm, probe["P"], probe["S"]),
                            labels=probe["labels"], edit=probe["edit"], noise=probe["noise"], a=state.a, b=state.b,
                            embedding=state.embedding)
    except Exception:
        _stop_training(state, optimizer)
        raise
    weights = {"relative": L._rel(state, path) if upload else None, "local": str(path), "sha256": info["sha256"],
               "state_sha256": info["state_sha256"], "bytes": path.stat().st_size, "uploaded_to_drive": upload,
               "parent_compact_bytes": cfg["parent"]["compact_weights_bytes"]}
    early, end = sorted(t["monitor_updates"])  # 250 and 500 (validated); the stage names follow the config
    r = M.adaptation([x for x in rows if x["stage"] == f"{arm}_{early}"], [x for x in rows if x["stage"] == f"{arm}_{end}"],
                     cfg["monitor"]["adaptation"]["floor"])
    r["monitor_updates"] = [early, end]
    record = {"arm": arm, "status": "COMPLETE", "table": cfg["arms"][arm], "updates": t["updates"],
              "updates_done": _log_updates(log), "ledger_updates": ledger.get("updates", 0), "weights": weights,
              "common_init_sha256": state.common_sha, "draws_sha256": digest,
              "draws_match_expected": ledger["digest"].hexdigest() == digest and ledger.get("tally") == expected,
              "tally": ledger.get("tally"), "microbatch_start": state.cache.get("microbatch", t["microbatch"]),
              "microbatch_end": microbatch, "precision": _precision(), "gradient_checkpointing": checkpointing,
              "seconds": time.perf_counter() - began,
              "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
              "monitor_rows": rows, "adaptation": r, "log": L._rel(state, log), "cases": sorted(data),
              "data_sha256": state.locks["P1"]["train_data_sha256"],
              "reading": "TRAIN fit of one recipe on 18 historical TRAIN cases; endpoint fixed at 500"}
    state.arms[arm] = record
    ensure_weights(state, arm, force=True)  # strict reload from the saved file, hash checked
    second = M.translate(state.unet, source=probe["S"], condition=M.condition_of(arm, probe["P"], probe["S"]),
                         labels=probe["labels"], edit=probe["edit"], noise=probe["noise"], a=state.a, b=state.b,
                         embedding=state.embedding)
    record["reload"] = {"state_sha256_equal": M.state_sha256(state.unet) == info["state_sha256"],
                        "forward_max_abs": float((first - second).abs().max()),
                        "forward_bitwise_equal": bool(torch.equal(first, second))}
    record["reload"]["pass"] = (record["reload"]["state_sha256_equal"]
                                and record["reload"]["forward_max_abs"] <= cfg["tolerances"]["parity_max_abs"])
    if not record["reload"]["pass"] or not record["draws_match_expected"] or record["updates_done"] != t["updates"]:
        record["status"] = "FAILED_ENDPOINT_CHECK"
    files += [L._write_csv(state, f"train/{arm}/monitor.csv", rows)] + ([path] if upload else [])
    rec = L._write_json(state, f"train/{arm}/record.json", record)
    L._done(state, "arm", arm, rec, record["status"])
    state.publish(files + [rec, state.output / "completed.jsonl"])
    state.cache["microbatch"] = microbatch
    state.say(f"P3 {arm}: {record['status']} in {record['seconds'] / 60:.0f} min; GENERATION_INPUT monitor "
              f"{r['L_250']:.5f} -> {r['L_500']:.5f} (r = {r['r']:.3f}); weights {weights['bytes'] / 2**30:.2f} GiB")
    return record


def _arm_failure(state, arm, error):
    trace = L._failure(state, f"P3_{arm}", error)
    logs = sorted((state.output / "train" / arm).glob("train_log*.jsonl"))
    record = {"arm": arm, "status": "FAILED", "error": f"{type(error).__name__}: {error}"[:500],
              "traceback": L._rel(state, trace), "out_of_memory": L._oom(error),
              "updates_done": _log_updates(logs[-1]) if logs else 0}
    path = L._write_json(state, f"train/{arm}/record.json", record)
    L._done(state, "arm", arm, path, "FAILED")
    state.arms[arm] = record
    state.blocked = f"P3_{arm}_FAILED (card §17: stop; a retrain needs an amendment)"
    state.publish([trace, path, state.output / "completed.jsonl"] + logs)
    state.say(f"P3 {arm}: FAILED ({type(error).__name__}); traceback in {record['traceback']}")
    return record


def train_all(state):
    """P3 (card §12): A, B, C, D sequentially; an unfinished arm without valid state stops the run as INCOMPLETE."""
    _require(state, "P3")
    began = time.perf_counter()
    cfg = state.cfg
    for arm in D.ARMS:
        record = state.arms.get(arm, {})
        if record.get("status") == "COMPLETE":
            continue
        if record:
            if record.get("status") == "STARTED":
                record = dict(record, status="INCOMPLETE",
                              updates_lost="unknown (log not on Drive); counted as the full arm",
                              reason="the runtime ended during training; no valid full state exists")
                path = L._write_json(state, f"train/{arm}/record_incomplete.json", record)
                L._done(state, "arm", arm, path, "INCOMPLETE")
                state.arms[arm] = record
                state.publish([path, state.output / "completed.jsonl"])
            state.blocked = f"P3_{arm}_{record['status']} (card §12: retraining needs an amendment)"
            break
        used = budget_used(state)
        if used + cfg["training"]["updates"] > cfg["budget"]["hard_cap"]:
            state.blocked = f"BUDGET_STOP ({used} of {cfg['budget']['hard_cap']} updates used)"
            break
        start = {"arm": arm, "status": "STARTED", "started_unix": time.time(), "session": state.session,
                 "budget_used_before": used}
        path = L._write_json(state, f"train/{arm}/started.json", start)
        L._done(state, "arm_start", arm, path, "STARTED")
        state.arms[arm] = start
        state.publish([path, state.output / "completed.jsonl"])
        try:
            record = run_arm(state, arm)
        except Exception as error:  # noqa: BLE001 - recorded with traceback; dependent phases stop
            _arm_failure(state, arm, error)
            break
        if record["status"] != "COMPLETE":
            state.blocked = f"P3_{arm}_{record['status']}"
            break
    r = {arm: state.arms[arm]["adaptation"]["r"] for arm in D.ARMS
         if state.arms.get(arm, {}).get("status") == "COMPLETE"}
    flag = M.adaptation_flag(r, r_D_min=cfg["monitor"]["adaptation"]["r_D_min"],
                             r_B_max=cfg["monitor"]["adaptation"]["r_B_max"])
    complete = all(state.arms.get(arm, {}).get("status") == "COMPLETE" for arm in D.ARMS)
    status = {"status": "COMPLETE" if complete else "INCOMPLETE", "pass": complete,
              "arms": {arm: state.arms.get(arm, {}).get("status") for arm in D.ARMS}, "adaptation_r": r,
              "adaptation_flag": flag, "updates_used": budget_used(state), "hard_cap": cfg["budget"]["hard_cap"],
              "blocked": state.blocked}
    _phase_done(state, "P3", status)
    state.timings["P3"] = time.perf_counter() - began
    state.say(f"P3: {status['arms']}; updates {status['updates_used']}/{status['hard_cap']}; "
              f"adaptation flag {flag}")
    return status


# ---------------------------------------------------------------------------------------------------- P4 ----

def config_summary(repo_root="."):
    """What one run will do, from the validated config alone (no data, model, GPU or Drive): the CLI ``--check``."""
    cfg = D.load_config(repo_root)
    alpha_bar, a, b = D.schedule_coefficients(cfg["objective"])
    objective, units = cfg["objective"], planned_units(cfg)
    tolerance = float(objective["coefficient_tolerance"])
    return {"experiment": cfg["experiment"], "card": cfg["card"], "arms": D.ARM_TABLE,
            "contrasts": cfg["statistics"]["contrasts"], "updates_per_arm": cfg["training"]["updates"],
            "monitor_updates": cfg["training"]["monitor_updates"], "budget": cfg["budget"],
            "planned_units": len(units), "learned_units": sum(u["control"] is None for u in units),
            "mask_control_units": [u["key"] for u in units if u["control"]],
            "generated_cases": list(cfg["cohort"]["pilots"]) + list(cfg["cohort"]["dev"]),
            "scenario_names": list(D.scenario_commands(cfg)),
            "timestep": objective["timestep"], "alpha_bar_float64": alpha_bar, "a_float64": a, "b_float64": b,
            "coefficients_match_config": abs(a - objective["a_float64"]) <= tolerance
            and abs(b - objective["b_float64"]) <= tolerance}


def planned_units(cfg):
    """96 learned units (cases x arms x seeds) and 4 mask controls; identifiers are stable keys."""
    cases = list(cfg["cohort"]["pilots"]) + list(cfg["cohort"]["dev"])
    units = [{"key": f"{arm}|{case}|s{seed}", "arm": arm, "case": case, "seed": int(seed), "control": None}
             for arm in D.ARMS for case in cases for seed in cfg["generation"]["seeds"]]
    controls = cfg["generation"]["mask_controls"]
    units += [{"key": f"{controls['arm']}|{case}|s{controls['seed']}|{kind}", "arm": controls["arm"], "case": case,
               "seed": int(controls["seed"]), "control": kind}
              for case in controls["cases"] for kind in controls["kinds"]]
    return units


def crop_affine(family):
    """XYZ crop-grid index -> RAS mm: pixel centres at ``start + (i + .5) pixel - .5`` frame voxels, z = slab."""
    (ay, ax), pixel = family.crop["axes"], float(family.crop["pixel_mm"])
    to_frame = np.array([[pixel, 0, 0, ax["start"] + .5 * pixel - .5],
                         [0, pixel, 0, ay["start"] + .5 * pixel - .5],
                         [0, 0, 1, float(family.zs.start)], [0, 0, 0, 1]], float)
    return np.asarray(family.frame_affine, float) @ to_frame


def frame_validity(family):
    """Frame voxels the slab/crop actually predicts (box average defined); everything else is padding."""
    valid = np.zeros(family.core.shape, bool)
    valid[family.zs] = family.crop["covered_yx"][None]
    return valid


def compose(raw_frame, valid, family):
    """``W raw + (1 - W) source`` inside F and the predicted frame; the PRE-fill source everywhere else."""
    composed = np.array(family.source, np.float32, copy=True)
    slab = np.where(valid[family.zs], raw_frame[family.zs], 0.0).astype(np.float32)
    composed[family.zs] = GR.compose_slab(slab, family)
    return composed


def generate_unit(unet, vae, inputs, latents, unit, *, cfg, a, b, embedding):
    """One unit from PRE-only inputs: latents, raw crop/frame (unclipped), validity, composed frame, statistics.

    ``inputs`` is a ``GenerationInputs`` and ``latents`` holds only P, S, PRE label fractions and the edit
    fields of that case; no POST array or observed condition can reach this function.
    """
    family = inputs.family
    batch = cfg["generation"]["batch"]
    P, S = latents["P"], latents["S"]
    edit = latents["edit"]
    control = None
    if unit["control"]:
        edit, control = D.control_fields(inputs, cfg, unit["control"])
    noise = M.generation_noise(cfg["generation"]["noise_stream"], inputs.alias, unit["seed"], S.shape)
    Y_hat = M.translate(unet, source=S, condition=M.condition_of(unit["arm"], P, S), labels=latents["labels"],
                        edit=torch.as_tensor(edit)[:, None].float(), noise=noise, a=a, b=b, embedding=embedding,
                        batch=batch)
    crop, stats = M.decode_unclipped(vae, Y_hat, batch)
    frame = GPU.to_frame(crop, family)
    valid = frame_validity(family)
    finite = bool(np.isfinite(frame[valid]).all()) and bool(torch.isfinite(Y_hat).all())
    if finite and not np.array_equal(np.isfinite(frame), valid):
        raise ValueError("to_frame coverage differs from the slab/crop validity")
    raw = np.where(valid, frame, 0.0).astype(np.float32)
    composed = compose(raw, valid, family)
    outside = ~family.field
    composed_outside = float(np.max(np.abs(composed - family.source)[outside])) if outside.any() else 0.0
    in_valid = raw[valid]
    record = {"key": unit["key"], "arm": unit["arm"], "case": unit["case"], "seed": unit["seed"],
              "control": control, "finite": finite, "decode": stats,
              "raw_frame_range": {"min": float(in_valid.min()) if in_valid.size else None,
                                  "max": float(in_valid.max()) if in_valid.size else None,
                                  "fraction_below_0": float((in_valid < 0).mean()) if in_valid.size else None,
                                  "fraction_above_1": float((in_valid > 1).mean()) if in_valid.size else None},
              "latent_range": {"min": float(Y_hat.min()), "max": float(Y_hat.max())},
              "noise_sha256": _tensor_sha(noise), "latent_sha256": _tensor_sha(Y_hat),
              "composed_outside_F_max_abs": composed_outside, "valid_voxels": int(valid.sum())}
    return {"Y_hat": Y_hat, "crop": crop, "raw": raw, "valid": valid, "composed": composed, "record": record}


def _save_unit(state, unit, result):
    """raw/composed/crop NIfTI, latents npz, generation.json and geometry.json of one unit."""
    inputs = state.inputs[unit["case"]]
    family = inputs.family
    folder = state.output / "units" / unit["arm"] / unit["case"] / (
        f"s{unit['seed']}" + (f"_{unit['control']}" if unit["control"] else ""))
    folder.mkdir(parents=True, exist_ok=True)
    affine = np.asarray(family.frame_affine, float)
    roles = {}
    raw = L1._nifti(L._unique(state, folder / "raw_mri.nii.gz"), result["raw"], affine, validity=result["valid"])
    roles.update(raw=raw[0], raw_validity=raw[1])
    composed = L1._nifti(L._unique(state, folder / "composed_mri.nii.gz"), result["composed"], affine)
    roles["composed"] = composed[0]
    crop = L1._nifti(L._unique(state, folder / "raw_crop_unclipped.nii.gz"), result["crop"], crop_affine(family))
    roles["raw_crop"] = crop[0]
    if len(crop) > 1:
        roles["raw_crop_validity"] = crop[1]
    latent = L._unique(state, folder / "latents.npz")
    np.savez_compressed(latent, Y_hat=result["Y_hat"].numpy().astype(np.float32))
    roles["latents"] = latent
    files = raw + composed + crop + [latent]
    geometry = {"spatial_frame": D.SPATIAL_FRAME, "frame_affine_xyz_to_ras": affine.tolist(),
                "frame_shape_zyx": list(family.core.shape), "array_order": "ZYX; NIfTI written XYZ",
                "slab_z": [int(family.zs.start), int(family.slices)],
                "crop": {"crop_mm": family.crop["crop_mm"], "out_px": family.crop["out_px"],
                         "pixel_mm": family.crop["pixel_mm"],
                         "start_yx": [float(ax["start"]) for ax in family.crop["axes"]]},
                "crop_affine_xyz_to_ras": crop_affine(family).tolist(),
                "frame_mapping": "generator_diagnostics_gpu.to_frame -> working_grid.image_back (box average); "
                                 "uncovered voxels are padding (0) with validity 0",
                "composition": "W raw + (1 - W) PRE-fill source inside F and the predicted region; source elsewhere",
                "family_sha256": family.sha256(), "not_native": "not an inverse registration to native PRE/POST"}
    record = dict(result["record"], tags=list(D.TAGS), generated_segmentation="NOT_AVAILABLE",
                  inputs="PRE_ONLY: P, S, PRE label fractions, edit-mask fraction, empty prompt, seed",
                  method="one conditional UNet forward per slice at t = 501; x = a S + b eps; no scheduler step",
                  arm_table=state.cfg["arms"][unit["arm"]], weights_sha256=state.arms[unit["arm"]]["weights"]["sha256"],
                  run_tag=state.run_tag, identity_sha256=state.identity["identity_sha256"])
    roles["generation"] = L1._json(L._unique(state, folder / "generation.json"), record)
    roles["geometry"] = L1._json(L._unique(state, folder / "geometry.json"), geometry)
    files += [roles["generation"], roles["geometry"]]
    record["files"] = {role: L._rel(state, path) for role, path in roles.items()}
    record["sha256"] = {role: _sha(path) for role, path in roles.items()}
    record["status"] = "COMPLETE" if record["finite"] else "FAILED_NONFINITE"
    return record, files


def generate_all(state):
    """P4 (card §13): 96 learned units + 4 mask controls from PRE-only inputs; every attempt kept in the denominator."""
    _require(state, "P4")
    began = time.perf_counter()
    cfg = state.cfg
    units = planned_units(cfg)
    for arm in D.ARMS:
        todo = [u for u in units if u["arm"] == arm and u["key"] not in state.units]
        if not todo:
            continue
        ensure_weights(state, arm)
        files = []
        for unit in todo:
            try:
                result = generate_unit(state.unet, state.models["vae"], state.inputs[unit["case"]],
                                       {k: state.latents[unit["case"]][k] for k in ("P", "S", "labels", "edit", "E")},
                                       unit, cfg=cfg, a=state.a, b=state.b, embedding=state.embedding)
                record, saved = _save_unit(state, unit, result)
                files += saved
            except Exception as error:  # noqa: BLE001 - a failed unit stays in the denominator
                trace = L._failure(state, f"P4_{unit['key'].replace('|', '_')}", error)
                record = dict(unit, status="FAILED", error=f"{type(error).__name__}: {error}"[:500],
                              traceback=L._rel(state, trace))
                files.append(trace)
            path = L._write_json(state, f"units/records/{unit['key'].replace('|', '_')}.json", record)
            L._done(state, "unit", unit["key"], path, record["status"])
            state.units[unit["key"]] = record
            files.append(path)
            state.say(f"P4 {unit['key']}: {record['status']}")
        state.publish(files + [state.output / "completed.jsonl"])
    counts = {}
    for unit in units:
        status = state.units.get(unit["key"], {}).get("status", "NOT_RUN")
        counts[status] = counts.get(status, 0) + 1
    status = {"status": "COMPLETE", "pass": True, "planned": len(units), "counts": counts}
    _phase_done(state, "P4", status)
    state.timings["P4"] = time.perf_counter() - began
    state.say(f"P4: {counts} of {len(units)} planned units")
    return status


# ---------------------------------------------------------------------------------------------- P5-P7 ----

def score_all(state):
    """P5 (card §14): read targets after generation, score the saved files, aggregate per patient."""
    from . import prefill_translation_report as REP

    _require(state, "P5")
    return REP.score_run(state)


def review(state):
    """P6 (card §15-§16): arm-masked galleries, rubric template, decision draft."""
    from . import prefill_translation_report as REP

    return REP.review_run(state)


def publish_pending(state):
    """P7: report, SHA256 manifest and the final grouped sync; pending files are listed, never hidden."""
    from . import prefill_translation_report as REP

    return REP.publish_run(state)
