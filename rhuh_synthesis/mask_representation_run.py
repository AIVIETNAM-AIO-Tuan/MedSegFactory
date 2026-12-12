"""EXP-2026-019 Track C runner (Colab GPU): mask representations through the frozen SD 1.5 VAE.

Phases, each resumable from the run folder on Drive (``completed.jsonl``; a resumed session keeps the identity):

- ``prepare``: bind the parents read only (r2's run folder by its manifest hash and every r2 file by the manifest,
  K1_r1's record by its hash, LUMIERE r2's development exports, RHUH's frozen split and policy by their canonical
  hashes), build the roster, open the run folder, write the identity, load the VAE (fp32).
- ``I`` (CPU): every unit's reference, fixed pieces and descriptors, crop centres and the core + 10 mm fit; r2's slab
  arrays are checked against the case's own pre-op export. Locked in ``inputs.json`` before any VAE pass; a resumed
  session rebuilds them and must match.
- ``P``: R0 on r2's scenario masks against r2's phase-V decoded masks: Dice per class >= 0.99, else a flag; < 0.95
  blocks Track C.
- ``D``: R-dec. K1's soft cavity ``p`` comes from K1's bundle (card), bound to the TRAIN roster by each source
  export's hash, and must reproduce K1_r1's recorded per-case statistics; no bundle or a miss leaves R-dec BLOCKED
  and the rest runs. Then the training masks, 3,000 steps, the weights and log.
- ``U``: every variant on every unit (scenario, TRAIN, validation report-only, audit); readouts and decoded labels.
- ``M``: R0, R-crop128 and R-crop96 on the 24 TRAIN post-op images (descriptive MAE in f in the core + 10 mm).
- ``K``: R-dec on Track A's D3 mask latents (K1-generated) if that run folder holds them, else PENDING.
- ``summarize``: the two decisions (``mask_representation.decide``), tables and a short report.

Privacy: case names never leave the private loaders. Units are named V1..V7 (r2's labels), T01..T24 (position in
the sorted TRAIN roster, as K1_r1's record numbers them), val1.. and audit1.. (position in sorted order). No image is
saved or shown.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import mask_representation as MR
from . import skeleton_test_run as R
from .codec import (
    decode_mask_channels,
    decode_mask_channels_per_class,
    decode_mask_sdf,
    encode_mask_sdf,
)
from .manifest import file_sha256, write_once_json
from .representation import crop_back, crop_forward, make_crop_map
from .working_grid import core_centred_crop, core_fit, crop_image, image_back

CONFIG = Path("configs/experiments/EXP-2026-019_trackC.json")
INDEX = R.INDEX
CODE = ("mask_representation.py", "mask_representation_decoder.py", "mask_representation_run.py", "codec.py",
        "working_grid.py", "representation.py", "overfit.py", "model.py", "sampling.py", "cavity_targets.py",
        "text3d_gpu_data.py", "training.py", "scaffold.py", "controls.py", "drive_api.py", "e_series.py", "pilot.py",
        "lumiere_scaffold_check.py", "manifest.py", "skeleton_test_run.py")
PRE_KEYS = ("pre_image", "pre_label", "pre_foreground", "frame_affine")
MASK_CODEC = "class_separated_rgb"
PHASES = ("I", "P", "D", "U", "M", "K")


@dataclass
class TrackC:
    """One run's state. ``sources`` holds the private loaders; nothing in it is printed or written."""

    cfg: dict
    frozen: dict
    run_tag: str
    output: Path
    drive: object
    repo: Path
    identity: dict
    sources: dict
    say: Callable = print
    session: int = 1
    resumed: bool = False
    completed: dict = field(default_factory=dict)
    blocked: str | None = None
    vae: object = None
    device: str = "cpu"
    units: dict = field(default_factory=dict)
    crops: dict = field(default_factory=dict)
    decoder: object = None
    timings: dict = field(default_factory=dict)
    hardware: dict = field(default_factory=dict)
    api: object = None
    inventory: object = None
    local_root: Path | None = None


# ------------------------------------------------------------------------------------------------ config ----

def load_config(repo):
    cfg = json.loads((Path(repo) / CONFIG).read_text(encoding="utf-8"))
    return MR.validate_config(cfg)


def plan_summary(repo):
    """What a run will do, from the config only (no data, no GPU)."""
    cfg = load_config(repo)
    return {"variants": MR.variant_names(cfg), "selection_order": cfg["selection_order"], "rule": cfg["rule"],
            "cohort": cfg["cohort"], "decoder": {k: cfg["decoder"][k] for k in ("steps", "batch", "learning_rate",
                                                                                   "weight_decay", "seed")},
            "estimates": cfg["estimates"]}


def build_identity(cfg, frozen, run_tag, repo, parents):
    import subprocess

    repo = Path(repo)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=False)
    identity = {"experiment": cfg["experiment"], "track": cfg["track"], "version": cfg["version"], "run_tag": run_tag,
                "config_sha256": R._json_sha(cfg), "frozen_sha256": {k: R._json_sha(v) for k, v in sorted(frozen.items())},
                "code_sha256": {f"rhuh_synthesis/{name}": file_sha256(repo / "rhuh_synthesis" / name) for name in CODE
                                if (repo / "rhuh_synthesis" / name).is_file()},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "git_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
                "parents": dict(sorted(parents.items())), "scope": cfg["scope"]}
    identity["identity_sha256"] = R._json_sha(identity)
    return identity


# --------------------------------------------------------------------------------------------- prepare ----

def prepare(*, api, repo_root, run_tag, resume=False, drive_rhuh="/content/drive/MyDrive/RHUH-GBM",
            local_root="/content/ret_diagnosis_trackC", bundle_path=None, say=print, load_vae=True):
    """Bind the parents read only, build the roster, open the run folder and load the VAE (Colab).

    ``bundle_path``: K1's soft cavity bundle; default ``drive_rhuh / parent.k1.bundle.drive_path``. A missing bundle
    is not an error here: phase D records R-dec BLOCKED (card) and the rest of Track C runs.
    """
    from .drive_api import DriveInventory, DriveRun
    from .e_series import (
        accepted_development_pairs,
        heldout_labels,
        rhuh_training_members,
        sha256_of,
    )
    from .lumiere_scaffold_check import verified_split
    from .pilot import accepted_patients, local_copies

    repo = Path(repo_root).resolve()
    cfg = load_config(repo)
    frozen = R.load_frozen(repo, cfg)
    R.validate_run_tag(run_tag)
    local_root = Path(local_root).resolve()
    inventory = DriveInventory(api)
    base, parent = tuple(cfg["output"]["drive_base"]), cfg["parent"]
    expect = tuple(cfg["output"]["expect_in_base"])

    say("Parents (read only): r2's run folder by its manifest, K1_r1's record")
    r2 = DriveRun.open(api, base, tuple(parent["r2"]["drive_run"]), local_root / "_r2_read_only",
                       expect_in_base=expect, inventory=inventory)
    manifest_path = r2.fetch(parent["r2"]["manifest"])
    if file_sha256(manifest_path) != parent["r2"]["manifest_sha256"]:
        raise ValueError("r2's manifest differs from the registered SHA-256")
    r2_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    r2_files = {}
    session = int(parent["r2"]["session"])
    for label in parent["r2"]["labels"]:
        for relative in (f"geometry/{label}.npz", f"geometry/{label}.json", f"vae/{label}_session{session}.npz"):
            path = r2.fetch(relative)
            if relative not in r2_manifest or file_sha256(path) != r2_manifest[relative]:
                raise ValueError(f"r2's {relative} differs from its manifest")
            r2_files[relative] = path
    k1 = DriveRun.open(api, base, tuple(parent["k1"]["drive_run"]), local_root / "_k1_read_only",
                       expect_in_base=expect, inventory=inventory)
    k1_record_path = k1.fetch("record.json")
    if file_sha256(k1_record_path) != parent["k1"]["record_sha256"]:
        raise ValueError("K1_r1's record.json differs from the registered SHA-256")
    k1_record = json.loads(k1_record_path.read_text(encoding="utf-8"))

    say("Cohort: RHUH split and policy (mount), LUMIERE r2 development exports (read only, pre-op keys)")
    private = Path(drive_rhuh) / "synthesis" / "EXP-2026-001"
    split_path, policy_path = private / "split/split.json", private / "registration_policy/acceptance_policy_v1.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if sha256_of(split) != parent["rhuh_split_sha256"] or sha256_of(policy) != parent["rhuh_policy_sha256"]:
        raise ValueError("RHUH's split or acceptance policy differs from the registered canonical hash")
    members = rhuh_training_members(split, policy)
    if len(members) != parent["k1"]["training_members"] or k1_record["members"].get("RHUH") != len(members):
        raise ValueError("The accepted TRAIN roster differs from K1_r1's")
    test = set(split["roles"]["test"]["patients"])
    val_all = sorted(split["roles"]["val"]["patients"])
    excluded = sorted(set(policy["excluded_training"]) & set(split["roles"]["train"]["patients"]))
    if test & (set(members) | set(val_all) | set(excluded)):
        raise ValueError("A test patient would be read: stop")
    lumiere_run = tuple(parent["lumiere_run"])
    lumiere_local = local_root / "_lumiere_r2_read_only"
    lumiere = DriveRun.open(api, lumiere_run[:-1], lumiere_run[-1:], lumiere_local, create=False, inventory=inventory)
    for name in ("run.json", "split.json", "registration_qc.csv", "summary.json"):
        lumiere.fetch(f"outputs/{name}")
    lumiere_split, lumiere_split_sha, _ = verified_split(lumiere_local / "outputs")
    lumiere.fetch_folder("outputs/export/development")
    dev_pairs, dev_counts = accepted_development_pairs(lumiere_local / "outputs", lumiere_split, lumiere_split_sha)
    val_dir = private / "export_v1" / "val"
    val_accepted = accepted_patients(split["roles"]["val"]["patients"], val_dir)
    expected = frozen["EXP-2026-010"]["test"]["expected_heldout"]
    if len(val_accepted) != expected["RHUH"] or dev_counts["accepted"] != expected["LUMIERE"]:
        raise ValueError("The held-out counts differ from EXP-2026-010's")
    labels = heldout_labels(val_accepted, [path.stem for path, _ in dev_pairs])
    if sorted(labels) != sorted(parent["r2"]["labels"]):
        raise ValueError("The scenario labels differ from r2's")
    dev_paths = {path.stem: path for path, _ in dev_pairs}

    def one_export(patient, required):
        matches = sorted(private.glob(f"export_v1/train*/{patient}.npz"))
        if len(matches) > 1 or (required and not matches):
            raise ValueError(f"A TRAIN export is ambiguous or missing ({len(matches)} files)")
        return matches

    train_sources = {p: one_export(p, True)[0] for p in members}
    excluded_sources = {p: path for p in excluded for path in one_export(p, False)}
    val_sources = {p: val_dir / f"{p}.npz" for p in val_all if (val_dir / f"{p}.npz").exists()}
    copies = local_copies({**train_sources, **excluded_sources, **val_sources}, local_root / "_rhuh_read_only")

    def scenario_arrays(label):
        cohort, item = labels[label]
        path = copies[item] if cohort == "RHUH" else dev_paths[item]
        with np.load(path) as data:
            return {key: data[key] for key in PRE_KEYS}  # pre-op keys only

    def full_arrays(item):
        with np.load(copies[item]) as data:
            return {key: data[key] for key in data.files}

    def export_sha256(item):
        return file_sha256(copies[item])

    bundle = Path(bundle_path) if bundle_path else Path(drive_rhuh) / parent["k1"]["bundle"]["drive_path"]
    sources = {"scenario_arrays": scenario_arrays, "full_arrays": full_arrays, "export_sha256": export_sha256,
               "members": members, "val": sorted(val_sources), "excluded": sorted(excluded_sources),
               "val_accepted": set(val_accepted), "k1_record": k1_record, "r2_files": r2_files, "repo": repo,
               "k1_bundle": bundle, "split_file_sha256": file_sha256(split_path),
               "policy_file_sha256": file_sha256(policy_path)}
    drive = DriveRun.open(api, base, (*cfg["output"]["drive_run"], run_tag), local_root / run_tag,
                          expect_in_base=expect, create=not resume, inventory=inventory)
    drive.preflight()  # a real write, update, read and removal on Drive before any GPU time
    parents = {"r2_manifest_sha256": parent["r2"]["manifest_sha256"], "k1_record_sha256": parent["k1"]["record_sha256"],
               "rhuh_split_sha256": parent["rhuh_split_sha256"], "rhuh_policy_sha256": parent["rhuh_policy_sha256"],
               "lumiere_split_sha256": lumiere_split_sha}
    state = new_state(cfg=cfg, frozen=frozen, run_tag=run_tag, output=local_root / run_tag, drive=drive, repo=repo,
                      sources=sources, parents=parents, resume=resume, say=say)
    state.api, state.inventory, state.local_root = api, inventory, local_root
    if load_vae:
        load_models(state)
    return state


def new_state(*, cfg, frozen, run_tag, output, drive, repo, sources, parents, resume=False, say=print):
    """The run state with its identity, index and session file (``skeleton_test_run.new_state``'s rules)."""
    output = Path(output).resolve()
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("RUN_TAG already has local results: keep them, choose a new RUN_TAG or resume")
    output.mkdir(parents=True, exist_ok=True)
    identity = build_identity(cfg, frozen, run_tag, repo, parents)
    state = TrackC(cfg=cfg, frozen=frozen, run_tag=run_tag, output=output, drive=drive, repo=Path(repo),
                   identity=identity, sources=sources, say=say, resumed=bool(resume), hardware=R.gpu_information())
    files = []
    if resume:
        stored = json.loads(R._local(state, "identity.json").read_text(encoding="utf-8"))
        if stored != identity:
            differ = sorted(k for k in set(stored) | set(identity) if stored.get(k) != identity.get(k))
            raise ValueError(f"A resumed run must keep its identity; it differs in {differ}: use a new RUN_TAG")
        R._local(state, INDEX)
        state.completed = R.read_index(output / INDEX)
        state.session = 1 + sum(1 for kind, _ in state.completed if kind == "session")
        parity = state.completed.get(("parity", "all"))
        if parity is not None and parity["status"] == "BLOCKED":
            state.blocked = "R0 parity with r2 failed in an earlier session"
    else:
        files.append(write_once_json(output / "config.json", {"EXP-2026-019_trackC": cfg, "frozen": frozen})[0])
        files.append(write_once_json(output / "identity.json", identity)[0])
    session = {"session": state.session, "resumed": state.resumed, "hardware": state.hardware,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    files.append(R._write_json(state, f"sessions/session_{state.session}.json", session))
    R._done(state, "session", state.session, f"sessions/session_{state.session}.json", "COMPLETE")
    R._publish(state, files)
    say(f"Session {state.session} of {run_tag}" + (" (resumed: completed steps are kept)" if resume else ""))
    return state


def load_models(state):
    """The SD 1.5 VAE in fp32 with the settings of ``skeleton_test_run.load_k1`` (deterministic, no benchmark)."""
    import torch
    from diffusers import AutoencoderKL

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    state.device = "cuda" if torch.cuda.is_available() else "cpu"
    state.vae = AutoencoderKL.from_pretrained(state.cfg["models"]["sd_repo"], subfolder="vae").to(state.device)
    state.vae = state.vae.eval().requires_grad_(False)
    state.say(f"VAE ready on {state.hardware.get('device')}; VAE batch {state.cfg['batch']['vae']}")


def run_phase(state, phase, **options):
    """Notebook helper: run one phase unless the run is blocked; a failure is written with its traceback."""
    functions = {"I": phase_inputs, "P": phase_parity, "D": phase_decoder, "U": phase_units, "M": phase_image,
                 "K": phase_k1_latents}
    if phase not in functions:
        raise ValueError(f"Unknown phase {phase!r}; phases: {PHASES}")
    if state.blocked:
        state.say(f"Phase {phase} not run: Track C is BLOCKED ({state.blocked})")
        return None
    start = time.perf_counter()
    try:
        result = functions[phase](state, **options)
    except Exception as error:
        path = R._failure(state, phase, error)
        R._publish(state, [path])
        raise
    state.timings[phase] = round(time.perf_counter() - start, 1)
    state.say(f"Phase {phase} done in {state.timings[phase]:.0f} s")
    return result


# ------------------------------------------------------------------------------------------ VAE helpers ----

def _decode_raw(vae, latents, batch):
    """Scaled mask latents ``[N, 4, h, w]`` -> raw decoder output ``[N, 3, H, W]`` float32 (as ``decode_masks``)."""
    import torch

    scale = float(vae.config.scaling_factor)
    reference = next(vae.parameters())
    parts = []
    with torch.no_grad():
        for start in range(0, len(latents), batch):
            z = latents[start : start + batch].to(device=reference.device, dtype=reference.dtype) / scale
            parts.append(vae.decode(z).sample.float().cpu().numpy())
    return np.concatenate(parts) if parts else np.zeros((0, 3, 512, 512), np.float32)


def _channel_latents(vae, channels, batch):
    """Code channels ``[N, 3, H, W]`` in [-1, 1] -> scaled posterior-mean latents (as ``overfit.mask_latents``)."""
    import torch

    reference = next(vae.parameters())
    parts = []
    with torch.no_grad():
        for start in range(0, len(channels), batch):
            x = torch.from_numpy(np.ascontiguousarray(channels[start : start + batch], dtype=np.float32))
            parts.append(vae.encode(x.to(device=reference.device, dtype=reference.dtype)).latent_dist.mean.float().cpu())
    return torch.cat(parts) * float(vae.config.scaling_factor)


def _binary_latents(state, grid_labels):
    from .overfit import mask_latents

    return mask_latents(state.vae, np.asarray(grid_labels, np.uint8), mask_codec=MASK_CODEC,
                        device=next(state.vae.parameters()).device, batch=state.cfg["batch"]["vae"])


def _finite(array):
    return bool(np.isfinite(np.asarray(array)).all())


# ----------------------------------------------------------------------------------------------- units ----

def _crop_record(crop):
    return {"crop_mm": crop["crop_mm"], "start_yx": [crop["axes"][0]["start"], crop["axes"][1]["start"]],
            "centre_yx": crop.get("centre_yx"), "excluded_foreground_voxels": crop["excluded_foreground_voxels"]}


def unit_crops(cfg, pre_foreground, core, spacing):
    """``(crops, records)``: R0's crop and the core-centred crops of one unit, with the core + margin fit."""
    out, records = {}, {}
    out_px = int(cfg["geometry"]["out_px"])
    for name, spec in cfg["crops"].items():
        if spec["centre"] == "pre_foreground_bbox":
            crop = make_crop_map(pre_foreground, crop_mm=spec["crop_mm"], out_px=out_px)
        else:
            crop = core_centred_crop(core, pre_foreground, crop_mm=spec["crop_mm"], out_px=out_px)
        out[name] = crop
        records[name] = {**_crop_record(crop),
                         "fit": core_fit(core, crop, margin_mm=cfg["geometry"]["fit_margin_mm"], spacing_zyx=spacing)}
    return out, records


def build_units(state):
    """Every unit in memory and its locked record (no voxel data in the record)."""
    from .controls import frame_spacing
    from .scaffold import core_mask

    cfg, sources = state.cfg, state.sources
    units, crops, records = {}, {}, {}
    session = int(cfg["parent"]["r2"]["session"])
    for label in cfg["parent"]["r2"]["labels"]:
        files = sources["r2_files"]
        geometry_record = json.loads(Path(files[f"geometry/{label}.json"]).read_text(encoding="utf-8"))
        with np.load(files[f"geometry/{label}.npz"]) as data:
            geometry = {key: data[key] for key in data.files}
        with np.load(files[f"vae/{label}_session{session}.npz"]) as data:
            phase_v = {key: data[key] for key in data.files}
        arrays = sources["scenario_arrays"](label)
        spacing = frame_spacing(arrays["frame_affine"])
        if [float(s) for s in spacing] != [float(s) for s in geometry_record["spacing_zyx_mm"]]:
            raise ValueError(f"{label}: the export's spacing differs from r2's")
        zs = slice(int(geometry_record["slab_start"]), int(geometry_record["slab_start"]) + int(geometry_record["slices"]))
        crop192 = make_crop_map(arrays["pre_foreground"], crop_mm=cfg["crops"]["crop192"]["crop_mm"],
                                out_px=int(cfg["geometry"]["out_px"]))
        checks = {"valid_equals_r2": bool(np.array_equal(crop192["covered_yx"][None]
                                                          & np.asarray(arrays["pre_foreground"], bool)[zs],
                                                          np.asarray(geometry["valid"], bool))),
                  "core_equals_r2": bool(np.array_equal(core_mask(arrays["pre_label"])[zs],
                                                        np.asarray(geometry["core"], bool))),
                  "requested_equal_phase_v": all(np.array_equal(geometry[f"mask_{n}"], phase_v[f"requested_{n}"])
                                                 for n in MR.SCENARIO_MASKS)}
        if not all(checks.values()):
            raise ValueError(f"{label}: r2's slab arrays do not match this case's pre-op export ({checks})")
        unit = MR.scenario_unit(label, geometry, spacing_zyx=spacing, voxel_ml=float(geometry_record["voxel_ml"]))
        unit_crop, crop_records = unit_crops(cfg, arrays["pre_foreground"], unit["core"], spacing)
        if not np.array_equal(unit_crop["crop192"]["covered_yx"], crop192["covered_yx"]):
            raise ValueError(f"{label}: R0's crop is not reproducible")
        unit["frame_hw"] = tuple(np.asarray(arrays["pre_label"]).shape[1:])
        unit["phase_v"] = {n: phase_v[f"decoded_{n}"] for n in MR.SCENARIO_MASKS}
        units[unit["key"]], crops[unit["key"]] = unit, unit_crop
        records[unit["key"]] = {**MR.locked_inputs(unit), "crops": crop_records, "checks": checks,
                                "slab_start": zs.start}
    real_sets = (("train", [(f"T{i:02d}", p) for i, p in enumerate(sources["members"], start=1)]),
                 ("val", [(f"val{i}", p) for i, p in enumerate(sources["val"], start=1)]),
                 ("audit", [(f"audit{i}", p) for i, p in enumerate(sources["excluded"], start=1)]))
    for set_name, entries in real_sets:
        for label, item in entries:
            arrays = sources["full_arrays"](item)
            if not (np.asarray(arrays["label"]) == MR.RET_ID).any():
                continue
            spacing = frame_spacing(arrays["frame_affine"])
            unit = MR.real_unit(set_name, label, arrays["label"], arrays["pre_label"], spacing_zyx=spacing,
                                voxel_ml=float(np.prod(spacing)) / 1000.0)
            if not unit["core"].any():
                raise ValueError(f"{unit['key']}: no pre-op core to centre the core crops")
            unit_crop, crop_records = unit_crops(cfg, arrays["pre_foreground"], unit["core"], spacing)
            unit["frame_hw"] = tuple(np.asarray(arrays["label"]).shape[1:])
            if set_name == "val":
                unit["acceptance"] = "accept" if item in sources["val_accepted"] else "not accepted (registration QC)"
            units[unit["key"]], crops[unit["key"]] = unit, unit_crop
            records[unit["key"]] = {**MR.locked_inputs(unit), "crops": crop_records,
                                    **({"acceptance": unit["acceptance"]} if set_name == "val" else {})}
    return units, crops, records


def cohort_problems(cfg, records):
    """``(stop, notes)``: selection-set counts that differ from the card stop Track C; the others are recorded."""
    count = lambda s: [r for r in records.values() if r["set"] == s]
    pieces = lambda s: sum(len(r["components"]) for r in count(s))
    c = cfg["cohort"]
    stop, notes = [], []
    if len(count("train")) != c["train_ret_cases"] or pieces("train") != c["train_ret_pieces"]:
        stop.append(f"TRAIN rET: {len(count('train'))} cases, {pieces('train')} pieces "
                    f"(card {c['train_ret_cases']}, {c['train_ret_pieces']})")
    if pieces("scenario") != c["scenario_pieces"]:
        stop.append(f"scenario pieces {pieces('scenario')} (card {c['scenario_pieces']})")
    if len(count("val")) != c["val_ret_cases"]:
        notes.append(f"validation rET cases {len(count('val'))} (card {c['val_ret_cases']})")
    if len(count("audit")) != c["audit_ret_cases"] or pieces("audit") != c["audit_ret_pieces"]:
        notes.append(f"audit: {len(count('audit'))} cases, {pieces('audit')} pieces (card {c['audit_ret_cases']}, "
                     f"{c['audit_ret_pieces']})")
    return stop, notes


def phase_inputs(state):
    """Phase I (CPU): build every unit, lock ``inputs.json`` before any VAE pass (or match the locked one)."""
    units, crops, records = build_units(state)
    stop, notes = cohort_problems(state.cfg, records)
    if stop:  # recorded, not raised: "Run all" then skips every later phase and still writes the summary
        state.blocked = "the selection set differs from the card: " + "; ".join(stop)
        relative = R._unique(state, "inputs_blocked.json")
        path = R._write_json(state, relative, {"status": "BLOCKED", "stop": stop, "notes": notes})
        R._done(state, "inputs", "lock", relative, "BLOCKED")
        R._publish(state, [path])
        state.say(f"Track C BLOCKED: {state.blocked}")
        return {"status": "BLOCKED", "stop": stop, "notes": notes}
    tiny = sum(1 for r in records.values() if r["set"] in MR.SELECTION_SETS
               for row in r["components"] if row["thickness_class"] == "lt3mm")
    locked = {"units": records, "notes": notes, "selection_lt3mm_pieces": tiny,
              "rule": "pieces, descriptors, slices and crops fixed before any VAE pass"}
    state.units, state.crops = units, crops
    if R._complete(state, "inputs", "lock"):
        stored = json.loads(R._local(state, "inputs.json").read_text(encoding="utf-8"))
        if stored != json.loads(json.dumps(locked)):
            raise ValueError("The rebuilt inputs differ from the locked inputs.json")
        state.say("Inputs rebuilt and equal to the locked inputs.json")
        return locked
    path = R._write_json(state, "inputs.json", locked)
    R._done(state, "inputs", "lock", "inputs.json", "LOCKED")
    R._publish(state, [path])
    by_set = {s: sum(1 for r in records.values() if r["set"] == s) for s in MR.SETS}
    state.say(f"Inputs locked: units {by_set}; selection pieces < 3 mm in plane: {tiny}"
              + (" -> TINY_COMPONENT_PRESERVATION will be INCONCLUSIVE" if tiny < state.cfg["rule"]["min_components"]
                 else "") + (f"; notes: {notes}" if notes else ""))
    return locked


def _require_inputs(state):
    if not state.units:
        raise RuntimeError("Run phase I first (the units are built in memory there)")


# ---------------------------------------------------------------------------------------------- parity ----

def phase_parity(state):
    """Phase P: R0 on r2's scenario masks against r2's phase-V decoded masks (card: Dice per class)."""
    _require_inputs(state)
    if ("parity", "all") in state.completed:  # PASS, FLAGGED or BLOCKED: written once, never recomputed
        return json.loads(R._local(state, "parity.json").read_text(encoding="utf-8"))
    rule = state.cfg["parity"]
    cases, worst = {}, 1.0
    for key, unit in sorted(state.units.items()):
        if unit["set"] != "scenario":
            continue
        crop = state.crops[key]["crop192"]
        entry = {}
        for name in rule["masks"]:
            grid = crop_forward(unit["masks"][name], crop).astype(np.uint8)
            raw = _decode_raw(state.vae, _binary_latents(state, grid), state.cfg["batch"]["vae"])
            if not _finite(raw):
                raise FloatingPointError(f"{unit['label']} mask {name}: non-finite VAE output")
            ours = crop_back(decode_mask_channels(raw), crop, unit["frame_hw"])
            theirs = np.asarray(unit["phase_v"][name])
            dice = {}
            for class_id in (MR.CAVITY_ID, MR.OEDEMA_ID, MR.RET_ID):
                value = MR._dice(ours == class_id, theirs == class_id)
                if value is not None:
                    dice[f"ID{class_id}"] = round(value, 6)
                    worst = min(worst, value)
            entry[name] = {"dice": dice, "equal_share": round(float((ours == theirs).mean()), 6)}
        cases[unit["label"]] = entry
    status = "BLOCKED" if worst < rule["block_below"] else ("FLAGGED" if worst < rule["flag_below"] else "PASS")
    result = {"status": status, "worst_dice": round(worst, 6), "rule": rule, "cases": cases,
              "gpu": state.hardware.get("device")}
    path = R._write_json(state, "parity.json", result)
    R._done(state, "parity", "all", "parity.json", status)
    R._publish(state, [path])
    state.say(f"R0 parity with r2: {status} (worst per-class Dice {worst:.4f})")
    if status == "BLOCKED":  # recorded, not raised: later phases are skipped, the summary still runs
        state.blocked = f"R0 parity with r2: worst per-class Dice {worst:.4f} < {rule['block_below']}"
        state.say(f"Track C BLOCKED: {state.blocked}")
    return result


# --------------------------------------------------------------------------------------------- R-dec ----

def k1_cavity_check(row, ours, rule):
    """Do our recomputed statistics of one case reproduce K1_r1's recorded ones? ``(ok, differences)``."""
    differences = {}
    for key in rule["exact"]:
        if row.get(key) != ours.get(key):
            differences[key] = {"k1": row.get(key), "ours": ours.get(key)}
    a, b = float(row["grid_soft_sum"]), float(ours["grid_soft_sum"])
    if abs(a - b) > rule["grid_soft_sum_relative"] * max(abs(a), 1.0):
        differences["grid_soft_sum"] = {"k1": a, "ours": b}
    return not differences, differences


def open_k1_bundle(state):
    """K1's soft cavity bundle, verified (``text3d_gpu_data.load_bundle``) and bound to this run's roster files."""
    from .text3d_gpu_data import load_bundle

    spec, sources = state.cfg["parent"]["k1"]["bundle"], state.sources
    path = Path(sources["k1_bundle"])
    if not path.is_file():
        raise FileNotFoundError(f"K1's bundle {spec['drive_path']} is not at the given path")
    bundle = load_bundle(path)
    if bundle.sha256 != spec["sha256"]:
        raise ValueError("K1's bundle differs from the registered SHA-256")
    if (bundle.metadata["split_sha256"] != sources["split_file_sha256"]
            or bundle.metadata["policy_sha256"] != sources["policy_file_sha256"]):
        raise ValueError("K1's bundle was made from another split or acceptance policy file")
    expected = {f"T{i:02d}" for i in range(1, len(sources["members"]) + 1)}
    if set(bundle.metadata["source_exports"]) != expected:
        raise ValueError("K1's bundle holds another roster")
    return bundle


def k1_cavity_from_bundle(bundle, alias, arrays, export_sha256):
    """``(grid, p_grid, stats)``: K1's ``p`` of one TRAIN case on its working grid, with K1_r1's statistics."""
    from .cavity_targets import grid_target
    from .controls import frame_spacing
    from .working_grid import to_working_grid

    if bundle.metadata["source_exports"][alias]["npz_sha256"] != export_sha256:
        raise ValueError(f"{alias}: the bundle's source export is not this roster position's export")
    p = bundle.p(alias)
    if p.shape != np.asarray(arrays["label"]).shape:
        raise ValueError(f"{alias}: p and the export differ in shape")
    voxel_ml = float(np.prod(frame_spacing(arrays["frame_affine"]))) / 1000.0
    crop, grid = to_working_grid(arrays)
    p_grid = grid_target(p, crop, grid["label"])
    stats = {"soft_ml": round(float(p.sum()) * voxel_ml, 3),
             "ml_at_least_half": round(float((p >= 0.5).sum()) * voxel_ml, 3),
             "max_p": round(float(p.max()), 4), "grid_soft_sum": float(p_grid.sum())}
    return grid, p_grid, stats


def phase_decoder(state):
    """Phase D: R-dec. K1's ``p`` from its bundle, checked; the training masks; train; save; in-sample fit."""
    import torch

    from .mask_representation_decoder import (
        MaskDecoder,
        decode_latents,
        state_sha256,
        train_decoder,
    )
    from .training import SliceSampler, slice_pools

    if R._complete(state, "rdec", "model"):
        record = json.loads(R._local(state, "rdec/rdec.json").read_text(encoding="utf-8"))
        model = MaskDecoder(widths=tuple(state.cfg["decoder"]["widths"]))
        weights = R._local(state, record["weights"]["file"])
        if file_sha256(weights) != record["weights"]["sha256"]:
            raise ValueError("R-dec's weights differ from their recorded SHA-256")
        model.load_state_dict(torch.load(weights, map_location="cpu"))
        state.decoder = model.to(state.device).eval()
        return record
    if ("rdec", "model") in state.completed and state.completed[("rdec", "model")]["status"] == "BLOCKED":
        return json.loads(R._local(state, "rdec/rdec.json").read_text(encoding="utf-8"))
    cfg = state.cfg["decoder"]
    rows = {row["patient"]: row for row in state.sources["k1_record"]["cavity_targets"]}
    checks, latents, targets, pools, problem = [], {}, {}, {}, None
    try:
        bundle = open_k1_bundle(state)
    except Exception as error:  # noqa: BLE001 - card: no bundle -> R-dec BLOCKED, the rest of Track C runs
        bundle, problem = None, f"K1's bundle: {type(error).__name__}: {str(error)[:200]}"
    for index, item in enumerate(state.sources["members"] if bundle is not None else (), start=1):
        case = f"T{index:02d}"
        try:
            arrays = state.sources["full_arrays"](item)
            grid, p_grid, ours = k1_cavity_from_bundle(bundle, case, arrays, state.sources["export_sha256"](item))
        except Exception as error:  # noqa: BLE001 - recorded: R-dec is BLOCKED, the rest of Track C runs
            problem = f"{case}: {type(error).__name__}: {str(error)[:200]}"
            break
        ok, differences = k1_cavity_check(rows[index], ours, cfg["id1_check"])
        checks.append({"case": case, "ok": ok, "differences": differences, "ml_at_least_half": ours["ml_at_least_half"]})
        if not ok:
            problem = f"{case}: K1's cavity p is not reproduced ({sorted(differences)})"
            break
        target = np.asarray(grid["label"], np.uint8).copy()
        target[(p_grid >= float(cfg["cavity_p_min"])) & (target == 0)] = MR.CAVITY_ID
        latents[case] = _binary_latents(state, target)
        if not bool(torch.isfinite(latents[case]).all()):
            problem = f"{case}: non-finite training latents"
            break
        targets[case] = target
        pools[case] = slice_pools(grid["label"])
        state.say(f"R-dec inputs {index}/{len(state.sources['members'])}: K1's p bound and reproduced")
    if problem:
        record = {"status": "BLOCKED", "reason": problem, "checks": checks,
                  "rule": "card: ID 1 from K1's bundle, which must reproduce K1_r1's recorded statistics; no bundle "
                          "or a miss -> R-dec BLOCKED"}
        path = R._write_json(state, "rdec/rdec.json", record)
        R._done(state, "rdec", "model", "rdec/rdec.json", "BLOCKED")
        R._publish(state, [path])
        state.say(f"R-dec BLOCKED: {problem}")
        return record
    sampler = SliceSampler(pools, seed=cfg["seed"], positive_pool_probability=cfg["positive_pool_probability"])
    start = time.perf_counter()
    model, log = train_decoder(latents, targets, sampler, steps=cfg["steps"], batch=cfg["batch"],
                               lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"], seed=cfg["seed"],
                               device=state.device, log_every=cfg["log_every"], widths=cfg["widths"],
                               say=state.say)
    seconds = time.perf_counter() - start
    weights = state.output / "rdec" / "decoder.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    if weights.exists():
        raise FileExistsError("rdec/decoder.pt exists: a run file is never rewritten")
    torch.save(model.state_dict(), weights)
    fit = {}
    for case in sorted(latents):
        decoded = decode_latents(model, latents[case], batch=state.cfg["batch"]["decoder_eval"], device=state.device)
        fit[case] = {}
        for c in (MR.CAVITY_ID, MR.OEDEMA_ID, MR.RET_ID):
            value = MR._dice(decoded == c, targets[case] == c)
            fit[case][f"ID{c}"] = None if value is None else round(value, 6)
    record = {"status": "COMPLETE", "checks": checks, "bundle_sha256": bundle.sha256, "log": log,
              "seconds": round(seconds, 1),
              "sampler_counts": sampler.state_dict()["counts"],
              "weights": {"file": "rdec/decoder.pt", "sha256": file_sha256(weights), "state_sha256": state_sha256(model)},
              "in_sample_fit": fit, "note": "in-sample: the decoder learned these masks; ID 1 is K1's rule-derived "
              "p >= 0.5 (weak label)"}
    path = R._write_json(state, "rdec/rdec.json", record)
    R._done(state, "rdec", "model", "rdec/rdec.json", "COMPLETE")
    R._publish(state, [weights, path])
    state.decoder = model.eval()
    ret_fit = [v["ID3"] for v in fit.values() if v["ID3"] is not None]
    state.say(f"R-dec trained in {seconds:.0f} s; in-sample ID 3 Dice median {np.median(ret_fit):.3f}" if ret_fit
              else f"R-dec trained in {seconds:.0f} s")
    del latents, targets
    return record


# ---------------------------------------------------------------------------------------------- phase U ----

def _back(labels_grid, crop, frame_hw):
    return crop_back(np.asarray(labels_grid, np.uint8), crop, frame_hw)


def unit_decodes(state, unit, crops):
    """``(decoded, failures)``: ``{variant: {mask: uint8 volume}}`` for every variant that ran on this unit."""
    from .mask_representation_decoder import decode_latents

    cfg = state.cfg
    batch = cfg["batch"]["vae"]
    variants = cfg["variants"]
    shape = unit["ret"].shape
    z = np.flatnonzero(unit["encode_z"])
    decoded = {name: {} for name in MR.variant_names(cfg)}
    failures = {}
    def place(variant, mask_name, labels_grid, crop):
        full = np.zeros(shape, np.uint8)
        full[z] = _back(labels_grid, crop, unit["frame_hw"])
        decoded[variant][mask_name] = full

    for mask_name, volume in unit["masks"].items():
        slices = np.asarray(volume, np.uint8)[z]
        grids = {}
        grids["crop192"] = crop_forward(slices, crops["crop192"]).astype(np.uint8)
        latents = _binary_latents(state, grids["crop192"])
        raw = _decode_raw(state.vae, latents, batch)
        if not _finite(raw):
            for name, spec in variants.items():
                if name == "R0" or spec["kind"] in ("threshold", "decoder"):
                    failures[name] = f"mask {mask_name}: non-finite R0 latents or VAE output"
        else:
            place("R0", mask_name, decode_mask_channels(raw), crops["crop192"])
            for name, spec in variants.items():
                if spec["kind"] == "threshold":
                    place(name, mask_name, decode_mask_channels_per_class(raw, spec["thresholds"]), crops["crop192"])
                elif spec["kind"] == "decoder" and state.decoder is not None:
                    place(name, mask_name, decode_latents(state.decoder, latents, batch=cfg["batch"]["decoder_eval"],
                                                          device=state.device), crops["crop192"])
        del raw
        for name, spec in variants.items():
            if spec["kind"] != "vae" or name == "R0" or name in failures:
                continue
            crop = crops[spec["crop"]]
            if spec["code"] == "binary":
                grid = crop_forward(slices, crop).astype(np.uint8)
                raw = _decode_raw(state.vae, _binary_latents(state, grid), batch)
                labels_grid = decode_mask_channels(raw) if _finite(raw) else None
            else:
                channels = encode_mask_sdf(grids["crop192"], pixel_mm=crop["pixel_mm"], tau_mm=spec["tau_mm"],
                                           bias_mm=spec["bias_mm"])
                raw = _decode_raw(state.vae, _channel_latents(state.vae, channels, batch), batch)
                labels_grid = (decode_mask_sdf(raw, tau_mm=spec["tau_mm"], bias_mm=spec["bias_mm"])
                               if _finite(raw) else None)
            if labels_grid is None:
                failures[name] = f"mask {mask_name}: non-finite VAE output"
            else:
                place(name, mask_name, labels_grid, crop)
            del raw
    complete = {name: volumes for name, volumes in decoded.items()
                if name not in failures and set(volumes) == set(unit["masks"])}
    return complete, failures


def phase_units(state):
    """Phase U: every variant on every unit; readouts, decoded labels (encoded slices) and failures per unit."""
    _require_inputs(state)
    rdec = state.completed.get(("rdec", "model"))
    if rdec is None:
        raise RuntimeError("Run phase D first: R-dec is trained, or recorded BLOCKED, before the units")
    if rdec["status"] == "COMPLETE" and state.decoder is None:
        raise RuntimeError("R-dec is trained but not loaded in this session: run phase D (it loads the weights)")
    for key, unit in sorted(state.units.items(), key=lambda kv: (MR.SETS.index(kv[1]["set"]), kv[0])):
        if R._complete(state, "unit", key):
            continue
        start = time.perf_counter()
        crops = state.crops[key]
        decoded, failures = unit_decodes(state, unit, crops)
        valid = MR.unit_valid(unit, crops["crop192"]["covered_yx"])
        readouts = {}
        for name, volumes in decoded.items():
            spec = state.cfg["variants"][name]
            crop = crops[spec.get("crop", "crop192")] if spec["kind"] == "vae" else crops["crop192"]
            readouts[name] = MR.unit_readout(unit, volumes, valid=valid, covered_yx=crop["covered_yx"],
                                             kept_retention=state.cfg["rule"]["kept_retention"])
        if rdec["status"] != "COMPLETE":
            failures.setdefault("R-dec", "R-dec BLOCKED in phase D")
        stem = f"units/{unit['set']}_{unit['label']}"
        z = np.flatnonzero(unit["encode_z"])
        npz = state.output / f"{stem}.npz"
        npz.parent.mkdir(parents=True, exist_ok=True)
        with npz.open("xb") as stream:
            np.savez_compressed(stream, encoded_z=z.astype(np.int16),
                                **{f"{name}__{mask}": np.asarray(volume, np.uint8)[z]
                                   for name, volumes in decoded.items() for mask, volume in volumes.items()})
        entry = {"key": key, "set": unit["set"], "label": unit["label"], "readouts": readouts, "failures": failures,
                 "npz": f"{stem}.npz", "npz_sha256": file_sha256(npz), "seconds": round(time.perf_counter() - start, 1)}
        path = R._write_json(state, f"{stem}.json", entry)
        R._done(state, "unit", key, f"{stem}.json", "COMPLETE")
        R._publish(state, [npz, path])
        state.say(_unit_line(unit, readouts, failures, entry["seconds"]))


def _unit_line(unit, readouts, failures, seconds):
    parts = []
    for name in ("R0", "R-thr0.2", "R-dec", "R-crop96", "R-sdf+"):
        if name in readouts:
            pieces = readouts[name]["pieces"]
            parts.append(f"{name} {sum(p['kept'] for p in pieces)}/{len(pieces)}")
    failed = f"; failed {sorted(failures)}" if failures else ""
    return f"U {unit['key']}: kept pieces {', '.join(parts)}{failed} ({seconds:.0f} s)"


# ---------------------------------------------------------------------------------------------- phase M ----

def image_case(state, arrays):
    """MAE (f units) of the post-op image's VAE round trip in the core + 10 mm, for R0, R-crop128 and R-crop96."""
    import torch
    from scipy import ndimage

    from .controls import frame_spacing
    from .model import encode_pre_image
    from .sampling import decode_images
    from .scaffold import core_mask, fill_value

    cfg = state.cfg
    spacing = frame_spacing(arrays["frame_affine"])
    pre = np.asarray(arrays["pre_image"], np.float32)
    foreground = np.asarray(arrays["pre_foreground"], bool)
    core = core_mask(arrays["pre_label"])
    if not core.any():
        return {"na_reason": "empty pre-op core"}
    mu = fill_value(pre, foreground)
    brain = float(np.median(np.asarray(pre, np.float64)[foreground]))
    if not brain - mu > 0:
        return {"na_reason": "the brain median is not above the fill value"}
    names = cfg["image_round_trip"]["variants"]
    crops, _ = unit_crops(cfg, foreground, core, spacing)
    by_variant = {name: crops[cfg["variants"][name]["crop"]] for name in names}
    near = ndimage.distance_transform_edt(~core, sampling=[float(s) for s in spacing]) <= cfg["geometry"]["fit_margin_mm"] + 1e-9
    common = np.logical_and.reduce([crop["covered_yx"] for crop in by_variant.values()])
    region = near & np.asarray(arrays["post_support"], bool) & common[None]
    z = np.flatnonzero(region.any(axis=(1, 2)))
    if z.size == 0:
        return {"na_reason": "empty region"}
    post = np.asarray(arrays["post_image"], np.float32)
    out = {"voxels": int(region.sum()), "slices": int(z.size), "scale_raw": brain - mu}
    batch = cfg["batch"]["vae"]
    for name, crop in by_variant.items():
        grid = np.clip(crop_image(post[z], crop), 0.0, 1.0)
        parts = []
        for start in range(0, len(grid), batch):
            x = torch.from_numpy(np.ascontiguousarray(grid[start : start + batch], dtype=np.float32))[:, None]
            parts.append(decode_images(state.vae, encode_pre_image(state.vae, x)))
        back = image_back(np.concatenate(parts), crop, tuple(post.shape[1:]))
        inside = region[z]
        values = np.abs(back[inside].astype(np.float64) - post[z][inside].astype(np.float64)) / (brain - mu)
        out[name] = {"mae_f": None if not np.isfinite(values).all() else round(float(values.mean()), 6),
                     "nonfinite": int((~np.isfinite(values)).sum())}
    return out


def phase_image(state):
    """Phase M: the image round trip of the 24 TRAIN post-op images (descriptive)."""
    for index, item in enumerate(state.sources["members"], start=1):
        case = f"T{index:02d}"
        if R._complete(state, "image", case):
            continue
        entry = {"case": case, **image_case(state, state.sources["full_arrays"](item))}
        path = R._write_json(state, f"image/{case}.json", entry)
        R._done(state, "image", case, f"image/{case}.json", "COMPLETE")
        R._publish(state, [path])
        if "na_reason" in entry:
            state.say(f"M {case}: NA ({entry['na_reason']})")
        else:
            state.say(f"M {case}: MAE f " + ", ".join(f"{n} {entry[n]['mae_f']}" for n in
                                                      state.cfg["image_round_trip"]["variants"]))


# ---------------------------------------------------------------------------------------------- phase K ----

def phase_k1_latents(state, track_a_run_tag=None):
    """Phase K: R-dec and R0 on Track A's D3 mask latents (K1-generated), when that run folder holds them."""
    import torch

    from .drive_api import DriveRun
    from .mask_representation_decoder import decode_latents

    previous = state.completed.get(("d3", "all"))
    if previous is not None and previous["status"] != "PENDING":  # a PENDING check is retried in a later session
        return json.loads(R._local(state, previous["path"]).read_text(encoding="utf-8"))
    spec = state.cfg["d3_latents"]
    tag = track_a_run_tag or spec["default_run_tag"]
    result = {"track_a_run_tag": tag, "contract": spec["contract"]}
    rdec = state.completed.get(("rdec", "model"), {}).get("status")
    try:
        run = DriveRun.open(state.api, tuple(state.cfg["output"]["drive_base"]), (*spec["drive_run"], tag),
                            state.local_root / "_track_a_read_only", expect_in_base=tuple(state.cfg["output"]["expect_in_base"]),
                            create=False, inventory=state.inventory)
        present = run.has(spec["index"])
    except (FileNotFoundError, ValueError) as error:
        run, present = None, False
        result["reason"] = f"{type(error).__name__}: {str(error)[:160]}"
    if not present:
        result.update(status="PENDING", reason=result.get("reason", f"{spec['index']} is not in the Track A run"))
    elif rdec != "COMPLETE":
        result.update(status="BLOCKED", reason="R-dec is not trained")
    else:
        index = json.loads(run.fetch(spec["index"]).read_text(encoding="utf-8"))
        files = {}
        for relative in index["files"]:
            with np.load(run.fetch(relative)) as data:
                latents = np.asarray(data["mask_latents"], np.float32)
                reference = np.asarray(data["reference_grid"], np.uint8) if "reference_grid" in data.files else None
            if latents.ndim != 4 or latents.shape[1:] != (4, 64, 64) or not _finite(latents):
                files[relative] = {"status": "INVALID", "shape": list(latents.shape)}
                continue
            tensor = torch.from_numpy(latents)
            raw = _decode_raw(state.vae, tensor, state.cfg["batch"]["vae"])
            r0 = decode_mask_channels(raw) if _finite(raw) else None
            dec = decode_latents(state.decoder, tensor, batch=state.cfg["batch"]["decoder_eval"], device=state.device)
            entry = {"slices": len(latents), "pixel_mm2": (192.0 / 512.0) ** 2,
                     "ID3_pixels": {"R0": None if r0 is None else int((r0 == MR.RET_ID).sum()),
                                    "R-dec": int((dec == MR.RET_ID).sum())}}
            if r0 is not None:
                entry["R-dec_vs_R0_dice"] = {f"ID{c}": MR._dice(dec == c, r0 == c) for c in (1, 2, 3)}
            if reference is not None and reference.shape == dec.shape:
                entry["vs_reference_dice"] = {
                    name: {f"ID{c}": MR._dice(labels == c, reference == c) for c in (1, 2, 3)}
                    for name, labels in (("R0", r0), ("R-dec", dec)) if labels is not None}
            files[relative] = entry
        result.update(status="COMPLETE", files=files, note="descriptive; labels read back by K1 are not an "
                      "independent check of K1's own image-label pairs")
    relative = R._unique(state, "d3.json")
    path = R._write_json(state, relative, result)
    R._done(state, "d3", "all", relative, result["status"])
    R._publish(state, [path])
    state.say(f"K (R-dec on K1 latents): {result['status']}" + (f" ({result.get('reason')})" if result.get("reason") else ""))
    return result


# --------------------------------------------------------------------------------------------- summary ----

def _collect(cfg, completed, read_json):
    locked = read_json("inputs.json")
    readouts = {name: {} for name in MR.variant_names(cfg)}
    failures = {}
    for (kind, key), entry in sorted(completed.items()):
        if kind != "unit" or entry["status"] != "COMPLETE":
            continue
        record = read_json(entry["path"])
        for name, readout in record["readouts"].items():
            readouts[name][key] = readout
        for name, reason in record["failures"].items():
            failures.setdefault(name, {})[key] = reason
    return locked, readouts, failures


def collect(state):
    """``(locked, readouts_by_variant, failures)`` from the run's files (local copy or Drive)."""
    return _collect(state.cfg, state.completed,
                    lambda relative: json.loads(R._local(state, relative).read_text(encoding="utf-8")))


def decisions_from_folder(folder):
    """The two decisions recomputed from a downloaded run folder with the run's own config (read only)."""
    folder = Path(folder)
    cfg = MR.validate_config(json.loads((folder / "config.json").read_text(encoding="utf-8"))["EXP-2026-019_trackC"])
    completed = R.read_index(folder / INDEX)
    parity = completed.get(("parity", "all"))
    if parity is not None and parity["status"] == "BLOCKED":
        return {"status": "BLOCKED", "reason": "R0 parity with r2 failed"}
    inputs = completed.get(("inputs", "lock"))
    if inputs is None or inputs["status"] != "LOCKED":
        return {"status": "INCOMPLETE" if inputs is None else inputs["status"], "reason": "the inputs were not locked"}
    locked, readouts, failures = _collect(
        cfg, completed, lambda relative: json.loads((folder / relative).read_text(encoding="utf-8")))
    rdec = completed.get(("rdec", "model"))
    return decisions(cfg, locked, readouts, failures, None if rdec is None else rdec["status"])


def decisions(cfg, locked, readouts, failures, rdec_status):
    """The card's two decisions from the locked units and the readouts."""
    units = locked["units"]
    blocked = {}
    if rdec_status != "COMPLETE":
        blocked["R-dec"] = f"R-dec {rdec_status or 'not run'}"
    for name, by_unit in failures.items():
        bad = sorted(k for k in by_unit if units[k]["set"] in MR.SELECTION_SETS)
        if bad and name not in blocked:
            blocked[name] = f"failed on selection units {bad}"
    missing = sorted(k for k, u in units.items() if u["set"] in MR.SELECTION_SETS and k not in readouts.get("R0", {}))
    if missing:
        return {"status": "INCOMPLETE", "missing_units": missing}
    results = {}
    for name in MR.variant_names(cfg):
        if name in blocked:
            continue
        results[name] = {d: MR.variant_decision(units, readouts[name], readouts["R0"], d, cfg["rule"],
                                                scenario_only_too=(cfg["variants"][name]["kind"] == "decoder"))
                         for d in MR.DECISIONS}
    return {"status": "COMPLETE", "labels": MR.decide(units, results, cfg, blocked=blocked), "results": results,
            "blocked": blocked}


def _image_summary(state):
    rows = []
    for (kind, key), entry in sorted(state.completed.items()):
        if kind == "image" and entry["status"] == "COMPLETE":
            rows.append(json.loads(R._local(state, entry["path"]).read_text(encoding="utf-8")))
    names = state.cfg["image_round_trip"]["variants"]
    ok = [r for r in rows if "na_reason" not in r and all(r[n]["mae_f"] is not None for n in names)]
    out = {"cases": len(rows), "scored": len(ok), "na": [r["case"] for r in rows if "na_reason" in r]}
    for name in names:
        values = [r[name]["mae_f"] for r in ok]
        out[name] = None if not values else {"median_mae_f": round(float(np.median(values)), 6),
                                             "range": [round(min(values), 6), round(max(values), 6)]}
        if name != "R0" and ok:
            diff = [r[name]["mae_f"] - r["R0"]["mae_f"] for r in ok]
            out[name]["median_paired_minus_R0"] = round(float(np.median(diff)), 6)
            out[name]["cases_lower_than_R0"] = int(sum(d < 0 for d in diff))
    return out


def summarize(state):
    """The decisions, tables and report of this session; works on a BLOCKED or partial run too."""
    import csv
    import io

    stamp = f"session{state.session}"
    summary = {"experiment": "EXP-2026-019", "track": "C", "run_tag": state.run_tag,
               "identity_sha256": state.identity["identity_sha256"], "git_sha": state.identity["git_sha"],
               "blocked": state.blocked}
    parity = state.completed.get(("parity", "all"))
    summary["parity"] = None if parity is None else json.loads(R._local(state, "parity.json").read_text(encoding="utf-8"))
    rdec = state.completed.get(("rdec", "model"))
    summary["rdec"] = None if rdec is None else {k: v for k, v in json.loads(
        R._local(state, "rdec/rdec.json").read_text(encoding="utf-8")).items() if k != "log"}
    files = []
    if not R._complete(state, "inputs", "lock"):
        summary["decisions"] = {"status": "BLOCKED", "reason": state.blocked} if state.blocked else None
    else:
        locked, readouts, failures = collect(state)
        summary["selection_lt3mm_pieces"] = locked["selection_lt3mm_pieces"]
        summary["notes"] = locked["notes"]
        summary["decisions"] = (decisions(state.cfg, locked, readouts, failures, None if rdec is None else rdec["status"])
                                if not state.blocked else {"status": "BLOCKED", "reason": state.blocked})
        summary["failures"] = failures
        summary["groups"] = MR.piece_groups(locked["units"], readouts)
        summary["report_only"] = {k: {name: readouts[name].get(k) for name in readouts}
                                  for k, u in locked["units"].items() if u["set"] in ("val", "audit")}
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(["variant", "unit", "set", "piece", "thickness_mm", "class", "cut_at_edge", "volume_mm3",
                         "retention", "kept", "precision", "dice", "excess_ml", "outside_crop_share"])
        for name, by_unit in readouts.items():
            for key, readout in sorted(by_unit.items()):
                descriptors = {row["index"]: row for row in locked["units"][key]["components"]}
                for row in readout["pieces"]:
                    d = descriptors[row["index"]]
                    writer.writerow([name, key, locked["units"][key]["set"], row["index"], d["in_plane_thickness_mm"],
                                     d["thickness_class"], d["cut_at_edge"], d["volume_mm3"], row["retention"],
                                     row["kept"], row["precision"], row["dice"], row["excess_ml"],
                                     row.get("outside_crop_share")])
        table = state.output / R._unique(state, f"tables/pieces_{stamp}.csv")
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_text(buffer.getvalue(), encoding="utf-8")
        files.append(table)
    summary["image_round_trip"] = _image_summary(state)
    d3 = state.completed.get(("d3", "all"))
    summary["d3"] = None if d3 is None else {"status": d3["status"]}
    path = R._write_json(state, R._unique(state, f"summary_{stamp}.json"), summary)
    report = state.output / R._unique(state, f"report_{stamp}.md")
    report.write_text(report_text(summary), encoding="utf-8")
    files += [path, report]
    R._publish(state, files)
    return summary


def _fmt(value, digits=3):
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def report_text(summary):
    """A short Vietnamese report of the session (no case names, no image)."""
    lines = ["# EXP-2026-019 Track C — biểu diễn mặt nạ qua VAE", "",
             f"Run `{summary['run_tag']}`, commit `{(summary.get('git_sha') or '')[:12]}`.", ""]
    if summary.get("blocked"):
        lines += [f"**BLOCKED:** {summary['blocked']}", ""]
    parity = summary.get("parity")
    if parity:
        lines.append(f"- Kiểm khớp R0 với r2: {parity['status']} (Dice từng lớp thấp nhất {_fmt(parity['worst_dice'], 4)}).")
    rdec = summary.get("rdec")
    if rdec:
        lines.append(f"- R-dec: {rdec['status']}" + (f" ({rdec.get('reason')})" if rdec.get("reason") else "") + ".")
    tiny = summary.get("selection_lt3mm_pieces")
    if tiny is not None:
        lines.append(f"- Tập chọn có {tiny} mảnh mỏng dưới 3 mm trong mặt phẳng (cần ít nhất 3 để kết luận về mảnh rất nhỏ).")
    decisions_ = summary.get("decisions") or {}
    if decisions_.get("status") == "COMPLETE":
        lines += ["", "## Hai quyết định", ""]
        for name, entry in decisions_["labels"].items():
            extra = ""
            if entry["label"] == "NONE_PASSES" and entry.get("best_variant"):
                extra = f" — tốt nhất: {entry['best_variant']}"
            lines.append(f"- **{name}**: {entry['label']}{extra} (R0 tự đạt: {entry['R0_passes']}).")
        header = ("| Biến thể | Quyết định | Mảnh | Giữ | Dice trung vị | ID 3 giả (ml) | ID 3 giả, lát rỗng (ml) | "
                  "Giảm Dice ID 1 C | Giảm Dice ID 2 E | Giảm Dice ID 2 thật |")
        lines += ["", header, "|---|---|---|---|---|---|---|---|---|---|"]
        for variant, by_decision in decisions_["results"].items():
            for name, result in by_decision.items():
                s = result["selection"]
                if s.get("status") != "EVALUATED":
                    lines.append(f"| {variant} | {name} | {s.get('pieces', 'NA')} | {s.get('status')} | | | | | | |")
                    continue
                lines.append(f"| {variant} | {name} | {s['pieces']} | {s['kept']}/{s['pieces']} | "
                             f"{_fmt(s['median_dice'])} | {_fmt(s['median_fp_valid_ml'], 4)} | "
                             f"{_fmt(s['median_fp_empty_ml'], 4)} | {_fmt(s['median_id1_drop_mask_C'])} | "
                             f"{_fmt(s['median_id2_drop_mask_E'])} | {_fmt(s['median_id2_drop_real'])} |")
        if decisions_.get("blocked"):
            lines.append("")
            lines.append("Biến thể không đánh giá được: " + "; ".join(f"{k}: {v}" for k, v in decisions_["blocked"].items()))
    elif decisions_:
        lines.append(f"- Quyết định: {decisions_.get('status')} {decisions_.get('reason', '')}")
    image = summary.get("image_round_trip") or {}
    if image.get("scored"):
        lines += ["", "## Ảnh sau mổ qua VAE (chỉ mô tả)", ""]
        for name in ("R0", "R-crop128", "R-crop96"):
            entry = image.get(name)
            if entry:
                lines.append(f"- {name}: MAE trung vị {_fmt(entry['median_mae_f'], 4)} f"
                             + (f", chênh so với R0 {_fmt(entry.get('median_paired_minus_R0'), 4)} f, "
                                f"{entry.get('cases_lower_than_R0')}/{image['scored']} ca thấp hơn R0"
                                if name != "R0" else ""))
    if summary.get("d3"):
        lines += ["", f"- R-dec trên latent K1 sinh (D3): {summary['d3']['status']}."]
    caveat = ("Đạt ở đây chỉ nói biểu diễn mang được mảnh qua VAE; nó không nói ảnh và nhãn khớp nhau, và không "
              "phải nhận định lâm sàng. Tập kịch bản là tập development đã khai báo; ca val chỉ báo cáo.")
    lines += ["", caveat, ""]
    return "\n".join(lines)


def show(summary):
    """Print the decisions and the table (notebook)."""
    print(report_text(summary))


def publish_pending(state):
    """Write the SHA-256 manifest of every run file, then upload and confirm everything by Drive's MD5."""
    files = sorted(p for p in state.output.rglob("*") if p.is_file() and ".partial" not in p.name
                   and not p.name.startswith("manifest_"))
    manifest = {p.relative_to(state.output).as_posix(): file_sha256(p) for p in files}
    path = state.output / R._unique(state, f"manifest_session{state.session}.json")
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    state.drive.sync()
    confirmed = state.drive.confirm()
    return {"files": len(manifest), "confirmed": confirmed, "manifest": path.name}
