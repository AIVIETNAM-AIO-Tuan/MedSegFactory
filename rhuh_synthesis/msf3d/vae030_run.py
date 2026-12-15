"""EXP-2026-030 runner (card ``experiments/registry/EXP-2026-030.md`` §2-§6.2): the 3D VAE check of the C1 candidate
and, when the frozen decision table of §6.2 says so, the A0 / A1 adaptation of B3D on FIT22, its V re-check on the 24
locked TRAIN cases and the report, in ONE call (``orchestrate``) that never waits for an interaction.

It reuses the EXP-2026-029 run-folder machinery (``run.py``: write-once identity / plan, the manifest journal, atomic
writes, Drive publishing with the manifest never ahead of its files, rotation of resume checkpoints, session stops,
CROSS_DEVICE) and the EXP029 V functions (``run.codec_tables`` -> ``metrics.format_gate / codec_gate /
codec_decision``, unchanged thresholds). Every model-, data- and GPU-specific step is the injected ``backend``
(``BACKEND_METHODS``; ``vae030_backend.Vae030Backend`` on Colab, a numpy fake in the CPU tests). The diagnostic
readings come from ``vae_diag`` (Owner 1), imported lazily through ``_diag()``.

Three run folders (config ``run_tags``), each with identity.json / plan.json (+ .sha256) and its own manifest::

    diag  (EXP-2026-030_vae_diag_r1)
      launch.json (+ .sha256)          write-once: mode, fit arms, config + parent SHA-256, git SHA (card §6.2 ô đầu)
      G       G/lock.json, G/roles.json      parent cohort lock; CHECK2 = the pilot P1 / N1 TR aliases, FIT22 = rest
      W       W/vae.json                      VAE source lock and every variant record (D2D, B3D, C1, C2)
      F0/<codec>                      format round trip without the VAE (both codecs, 24 cases)
      D/<variant>/<alias>/<row>       CHECK2 round trips at mu: raw [3, Z, Y, X] + readings (D2D, B3D, C1, C2)
      Z/<variant>                     Z-phase fixtures
      D/r1_compare                    B3D vs the pinned r1 rows (WARN only; NA = NOT_RUN without the pinned file)
      P/C1                            the §3.3 probe from the saved D/C1 arrays
      V/C1/image/<mode>/<alias>, V/C1/label/<codec>/<mode>/<alias>, V/C1/pre/<alias>, V/C1/decision
                                      only after PROBE_PASS (else V/C1/decision NA, skipped with the reason)
      DEC                             FIT_REQUIRED | FIT_NOT_NEEDED with the structured evidence (§6.2 table)
      VB/B3D/...  VB/B3D/table        B3D at mu on the 24 cases: the paired baseline, never a decision
      R/report                        selection (§5 table), FIT22 / CHECK2 / pooled tables, bootstrap CIs
    A0, A1  (EXP-2026-030_vae_fit22_<arm>_r1), only for FIT_REQUIRED under AUTO_PRETRAIN
      PROFILE/<device>/<signature>    synthetic-data profile of THIS device (once per device signature)
      INIT                            B3D start (SHA-256 = diag W's B3D), role map, stored update schedule
      T/<arm>/resume/u<NNNNN>         every epoch: model + optimizer + cursor (rotated: the last one kept)
      T/<arm>/final                   the fixed last update (no optimizer)
      FREEZE                          strict reload into a new instance, eval, no gradient
      V/image|label|pre/...  V/decision   the V re-check of the frozen VAE on the 24 cases

Rules (card §3.3, §5, §6.2): the decision is read from structured, saved data only; B3D, D2D, C2, the scalar codec
and the ID1/ID2 Dice proposal flag never trigger a fit; a missing file, a hash error, a non-finite output, a geometry
error, an out-of-memory error or a lost runtime stops the phase (``IntegrityError`` / ``SessionStop``) and is never
read as a bad VAE; a not-evaluable gate (NA) stops the phase too; thresholds are the parent's, never changed; an arm
that fails V does not stop the next; all fail -> BLOCKED_CODEC, never a loop. A different GPU on resume sets
CROSS_DEVICE (warning) and profiles the new device; it never blocks. ``rescore`` recomputes every decision and table
from the saved files and compares them byte for byte, writing nothing; ``export`` writes NIfTI reconstructions with
the frame affine outside the run folders.
"""
from __future__ import annotations

import contextlib
import gc
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import codec as CODEC
from . import metrics as MX
from . import run as R

EXPERIMENT = "EXP-2026-030"
RUNNER_VERSION = "exp030-vae-run-v1"
LAUNCH = "launch.json"
DIAG = "diag"
FIT_ARMS = ("A0", "A1")
VARIANTS = ("D2D", "B3D", "C1", "C2")
MODES = ("AUTO_PRETRAIN", "DIAGNOSTIC_ONLY")
AUTO, DIAGNOSTIC_ONLY = MODES
FIT_REQUIRED, FIT_NOT_NEEDED = "FIT_REQUIRED", "FIT_NOT_NEEDED"
PROBE_PASS, PROBE_FAIL, PROBE_NOT_EVALUABLE = "PROBE_PASS", "PROBE_FAIL", "PROBE_NOT_EVALUABLE"
V_PASS, V_FAIL, V_NOT_EVALUABLE = "V_PASS", "V_FAIL", "V_NOT_EVALUABLE"
WEIGHTS_STOP = "WEIGHTS_SOURCE_UNAVAILABLE"
RESUME_FORMAT, FINAL_FORMAT = "exp030-vae-fit-resume-v1", "exp030-vae-fit-final-v1"
ROWS_IMAGE = {"post_image": "post", "pre_image": "pre"}
BACKEND_METHODS = ("device_record", "lock_cohort", "reference", "frame", "fetch_vae", "load_variant", "current_vae",
                   "format_round_trip", "diag_round_trip", "image_round_trip", "label_round_trip", "pre_round_trip",
                   "z_round_trip", "fit_rows", "fit_schedule", "profile_fit", "start_fit", "resume_fit", "train_fit",
                   "snapshot_fit", "fit_state_sha256", "freeze_fit", "release")
IDENTITY_ORDER = ("experiment", "run_key", "run_tag", "version", "config_sha256", "parent_config_sha256",
                  "parent_config_pin", "plan_sha256")
LAUNCH_CHECK = ("experiment", "version", "mode", "fit_arms", "config_sha256", "parent_config_sha256",
                "parent_config_pin", "run_tags")
FIT_META_CHECK = ("format", "kind", "arm", "plan_sha256", "config_sha256", "init_sha256", "role_map_sha256",
                  "schedule_sha256")
SOURCE_VOLATILE = ("path", "paths", "vae_dir", "revision_at_download", "transient")
NOT_SIGNALS = ("B3D, D2D and C2 round trips, the scalar codec and the ID1 / ID2 Dice proposal flag are descriptive: "
               "they never trigger the adaptation (card §6.2); only C1 on the RGB path decides")


def _diag():
    """Owner 1's ``vae_diag`` (lazy: the runner imports without it; the CPU tests may swap it)."""
    from . import vae_diag

    return vae_diag


def _sha(obj):
    return R.sha256_bytes(R.canonical_json(obj).encode("utf-8"))


def _finite_json(obj, counter=None):
    """A JSON-safe copy of a DESCRIPTIVE reading with every non-finite float as None (counted)."""
    counter = counter if counter is not None else [0]
    if isinstance(obj, dict):
        return {str(k): _finite_json(v, counter) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite_json(v, counter) for v in obj]
    value = R.plain(obj)
    if isinstance(value, float) and not np.isfinite(value):
        counter[0] += 1
        return None
    if isinstance(value, (list, dict)):
        return _finite_json(value, counter)
    return value


# ------------------------------------------------------------------------------------------------ config ----

def load_configs(repo_root, config_path):
    """``(cfg, parent_cfg)``: the EXP030 config (strict JSON) and its parent, whose file SHA-256 (raw bytes or LF
    normalised) must equal the pin ``parent_config.sha256`` (hard stop otherwise)."""
    cfg = R.load_config(config_path)
    path = Path(repo_root) / cfg["parent_config"]["path"]
    data = path.read_bytes()
    pin = cfg["parent_config"]["sha256"]
    if pin not in (R.sha256_bytes(data), R.sha256_bytes(data.replace(b"\r\n", b"\n"))):
        raise R.IntegrityError(f"the parent config {path.name} does not hash to the pinned {pin[:12]}")
    return cfg, R.strict_json(data.decode("utf-8"))


def codec_rule(parent):
    """The parent codec rule, as ``run.codec_tables`` builds it."""
    return {**parent["codec_gate"], "shell_mm": parent["capacity"]["shell_mm"],
            "min_shell_voxels": parent["capacity"]["min_shell_voxels"]}


def _codec_paths(parent):
    return {a["codec"]: a["path"] for a in parent["arms"].values()}


def v_codecs(cfg):
    return [cfg["v"]["codec"], *cfg["v"]["descriptive_codecs"]]


def config_problems(cfg, parent):
    """Consistency of the EXP030 config with itself and with its parent (every V criterion is the parent's)."""
    problems = []

    def need(ok, text):
        if not ok:
            problems.append(text)

    need(cfg.get("experiment") == EXPERIMENT, f"experiment must be {EXPERIMENT}")
    tags = cfg.get("run_tags", {})
    need(sorted(tags) == sorted([DIAG, *FIT_ARMS]) and len(set(tags.values())) == 3, "run_tags: diag, A0, A1, distinct")
    launch = cfg["launch"]
    need(list(launch["modes"]) == list(MODES) and launch["mode_default"] in MODES, f"launch modes must be {MODES}")
    allowed = [list(a) for a in launch["fit_arms_allowed"]]
    need(all(a and a == [x for x in FIT_ARMS if x in a] for a in allowed),
         "fit_arms_allowed: ordered subsets of A0, A1")
    need(list(launch["fit_arms_default"]) in allowed, "fit_arms_default must be allowed")
    need(list(cfg["variants"]["order"]) == ["F0", *VARIANTS], f"variants order must be F0, {', '.join(VARIANTS)}")
    d = cfg["diagnostics"]
    need(d["aliases"] == "CHECK2" and d["mode"] == "mean" and d["codec"] == MX.CLASS_SEPARATED,
         "diagnostics: CHECK2 at mu on class_separated_rgb")
    need(list(d["rows"]) == ["post_image", "pre_image", "post_label"], "diagnostics rows: post_image, pre_image, "
                                                                        "post_label")
    need(set(d["z_phase"]["variants"]) <= set(VARIANTS), "z_phase variants must be diagnostic variants")
    p, gate = cfg["probe"], parent["codec_gate"]
    need(p["variant"] == "C1" and p["mode"] == "mean" and p["codec"] == MX.CLASS_SEPARATED, "probe: C1 at mu on RGB")
    for key, parent_key in (("image_mae_max", "image_mae_max"), ("p1_id3_dice_min", "id3_dice_mean_min"),
                            ("n1_false_id3_max", "negative_false_id3_max")):
        need(float(p[key]) == float(gate[parent_key]), f"probe {key} differs from the parent codec_gate {parent_key}")
    v = cfg["v"]
    parent_codecs = set(_codec_paths(parent))
    need(v["codec"] == MX.CLASS_SEPARATED, "v.codec must be class_separated_rgb")
    need(list(v["modes"]) == R.codec_modes(parent), "v.modes must be the parent's mean + posterior seeds")
    need(set(v["descriptive_codecs"]) <= parent_codecs - {v["codec"]}, "descriptive codecs must be other parent codecs")
    need(set(v["b3d_baseline"]["modes"]) <= set(v["modes"]), "b3d_baseline modes must be V modes")
    f = cfg["fit"]
    need(f["init"] == "B3D", "fit.init must be B3D")
    need(sorted(f["arms"]) == sorted(FIT_ARMS), "fit arms must be A0 and A1")
    need(int(f["updates"]) == int(f["epochs"]) * int(f["cases_per_epoch"]), "fit.updates = epochs x cases_per_epoch")
    need(int(f["checkpoint_every"]) == int(f["cases_per_epoch"]), "fit.checkpoint_every must be one epoch")
    roles, expected = cfg["roles"], parent["data"]["expected"]
    need(list(roles["check_pilot_names"]) == ["P1", "N1"], "check_pilot_names must be P1, N1")
    fit, check = roles["expected"]["fit"], roles["expected"]["check"]
    need(int(f["cases_per_epoch"]) == int(fit["cases"]), "fit.cases_per_epoch must be the FIT22 case count")
    for key, parent_key in (("cases", "train_cases"), ("positive", "positive_cases"), ("negative", "negative_cases"),
                            ("pieces", "pieces")):
        need(int(fit[key]) + int(check[key]) == int(expected[parent_key]),
             f"roles {key}: FIT22 + CHECK2 differs from the parent {parent_key}")
    for name, block in (("fit", fit), ("check", check)):
        need(len(block["piece_voxels"]) == int(block["pieces"]), f"roles {name}: piece_voxels vs pieces")
    return problems


def _launch_request(cfg, settings):
    mode, arms = settings.get("mode"), settings.get("fit_arms")
    if mode is not None and mode not in cfg["launch"]["modes"]:
        raise ValueError(f"mode {mode!r} is not one of {cfg['launch']['modes']}")
    if arms is not None:
        arms = [str(a) for a in arms]
        if arms not in [list(a) for a in cfg["launch"]["fit_arms_allowed"]]:
            raise ValueError(f"fit arms {arms} are not allowed ({cfg['launch']['fit_arms_allowed']})")
    return {"mode": mode, "fit_arms": arms}


def launch_record(cfg, parent, request, git_sha):
    mode = request.get("mode") or cfg["launch"]["mode_default"]
    arms = list(request.get("fit_arms") or cfg["launch"]["fit_arms_default"])
    return {"experiment": EXPERIMENT, "version": cfg["version"], "mode": mode, "fit_arms": arms,
            "config_sha256": R.config_sha256(cfg), "parent_config_sha256": R.config_sha256(parent),
            "parent_config_pin": cfg["parent_config"]["sha256"], "run_tags": dict(cfg["run_tags"]),
            "git_sha_at_launch": git_sha, "runner": RUNNER_VERSION, "rule": cfg["launch"]["rule"],
            "budget": {"epochs": int(cfg["fit"]["epochs"]), "updates_per_arm": int(cfg["fit"]["updates"]),
                       "updates_max": int(cfg["fit"]["updates"]) * len(arms) if mode == AUTO else 0},
            "note": "recorded when the user started the notebook with this choice (card §6.2): no approval is asked "
                    "after the profile; time and memory are unknown until profiled"}


# ------------------------------------------------------------------------------------------------- plans ----

def diag_plan(cfg, parent):
    d = cfg["diagnostics"]
    return {"experiment": EXPERIMENT, "version": cfg["version"], "kind": DIAG, "arms": [],
            "variants": list(cfg["variants"]["order"]), "diag_variants": list(VARIANTS), "diag_rows": list(d["rows"]),
            "diag_mode": d["mode"], "diag_codec": d["codec"], "z_variants": list(d["z_phase"]["variants"]),
            "format_codecs": sorted(set(v_codecs(cfg))), "probe": dict(cfg["probe"]),
            "v_modes": list(cfg["v"]["modes"]),
            "v_codecs": v_codecs(cfg), "vb_modes": list(cfg["v"]["b3d_baseline"]["modes"]),
            "codec_paths": _codec_paths(parent), "run_tags": dict(cfg["run_tags"])}


def fit_plan(cfg, parent, arm):
    f = cfg["fit"]
    return {"experiment": EXPERIMENT, "version": cfg["version"], "kind": "fit", "arm": arm, "arms": [arm],
            "init": f["init"], "seed": int(f["seed"]), "epochs": int(f["epochs"]),
            "cases_per_epoch": int(f["cases_per_epoch"]), "updates": int(f["updates"]),
            "checkpoint_every": int(f["checkpoint_every"]), "row_weights": dict(f["row_weights"]),
            "kl_weight": float(f["kl_weight"]), "optimizer": dict(f["optimizer"]), "clip_norm": float(f["clip_norm"]),
            "precision": f["precision"], "activation_checkpoint": f["activation_checkpoint"],
            "objective": f["arms"][arm], "v_modes": list(cfg["v"]["modes"]), "v_codecs": v_codecs(cfg),
            "codec_paths": _codec_paths(parent), "profile_shapes": [list(s) for s in cfg["profile"]["shapes_zyx"]],
            "diag_run_tag": cfg["run_tags"][DIAG]}


def build_identity(cfg, parent, key, plan):
    return {"experiment": EXPERIMENT, "version": cfg["version"], "run_key": key, "run_tag": cfg["run_tags"][key],
            "config_sha256": R.config_sha256(cfg), "parent_config_sha256": R.config_sha256(parent),
            "parent_config_pin": cfg["parent_config"]["sha256"], "plan_sha256": _sha(plan), "runner": RUNNER_VERSION}


def _plan_of(cfg, parent, key):
    return diag_plan(cfg, parent) if key == DIAG else fit_plan(cfg, parent, key)


# ------------------------------------------------------------------------------------------------- state ----

@dataclass
class Run030(R.Run):
    key: str = DIAG
    parent_cfg: dict = None
    launch: dict = None


def _fixed_names(key):
    names = [R.IDENTITY, R.IDENTITY + ".sha256", R.PLAN, R.PLAN + ".sha256"]
    return names + ([LAUNCH, LAUNCH + ".sha256"] if key == DIAG else [])


def start_run(*, cfg, parent, key, local_root, backend, drive=None, resume=False, say=print, git_sha=None,
              versions=None, launch_request=None):
    """A new run folder (refuses one that has files here or a manifest on Drive) or the next session of one (identity,
    plan and, for the diag run, the launch must match: another mode or arm list is refused, never switched)."""
    tag = cfg["run_tags"][key]
    root = Path(local_root) / tag
    drive = drive if drive is not None else R.LocalDrive(root)
    plan = _plan_of(cfg, parent, key)
    identity = build_identity(cfg, parent, key, plan)
    request = launch_request or {}

    def speak(text):
        say(R.redact(text))

    if not resume:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"{tag}: the run folder already has local files: resume it or choose a new tag")
        if R._probe(drive, R.MANIFEST):
            raise FileExistsError(f"{tag}: Drive already holds this run's manifest: resume it or choose a new tag")
        root.mkdir(parents=True, exist_ok=True)
        R._write_fixed(root, R.IDENTITY, identity)
        R._write_fixed(root, R.PLAN, plan)
        launch = None
        if key == DIAG:
            launch = launch_record(cfg, parent, request, git_sha)
            R._write_fixed(root, LAUNCH, launch)
        manifest = {"experiment": EXPERIMENT, "run_tag": tag, "run_key": key,
                    "identity_sha256": R.file_sha256(root / R.IDENTITY), "sessions": [], "flags": [], "units": {},
                    "rotations": []}
        if key == DIAG:
            manifest["launch_sha256"] = R.file_sha256(root / LAUNCH)
        fixed = _fixed_names(key)
    else:
        root.mkdir(parents=True, exist_ok=True)
        for name in [*_fixed_names(key), R.MANIFEST]:
            if not (root / name).is_file():
                try:
                    drive.fetch(name)
                except FileNotFoundError as error:
                    raise R.IntegrityError(f"{tag}: resume: {name} is missing here and on Drive") from error
        stored = R._sidecar_json(root / R.IDENTITY, R.IDENTITY)
        differences = [f"{k}: {stored.get(k)!r} -> {identity.get(k)!r}" for k in IDENTITY_ORDER
                       if stored.get(k) != identity.get(k)]
        if differences:
            raise R.IntegrityError(f"{tag}: resume refused, the run's identity changed: " + "; ".join(differences))
        if R.canonical_json(R._sidecar_json(root / R.PLAN, R.PLAN)) != R.canonical_json(plan):
            raise R.IntegrityError(f"{tag}: resume refused: the re-derived plan differs from plan.json")
        manifest = R.strict_json((root / R.MANIFEST).read_text(encoding="utf-8"))
        if manifest.get("identity_sha256") != R.file_sha256(root / R.IDENTITY):
            raise R.IntegrityError(f"{tag}: resume refused: the manifest belongs to another identity")
        launch = None
        if key == DIAG:
            launch = R._sidecar_json(root / LAUNCH, LAUNCH)
            if manifest.get("launch_sha256") != R.file_sha256(root / LAUNCH):
                raise R.IntegrityError(f"{tag}: resume refused: the manifest belongs to another launch")
            wanted = launch_record(cfg, parent, {k: request.get(k) or launch.get(k) for k in ("mode", "fit_arms")},
                                   launch.get("git_sha_at_launch"))
            changed = [f"{k}: {launch.get(k)!r} -> {wanted.get(k)!r}" for k in LAUNCH_CHECK
                       if launch.get(k) != wanted.get(k)]
            if changed:
                raise R.IntegrityError("resume refused: the launch differs from the one recorded at the start "
                                       "(never switched silently): " + "; ".join(changed))
        fixed = []
    device = R.plain(backend.device_record())
    slug, signature = R.device_slug(device), R.device_signature(device)
    session = len(manifest["sessions"]) + 1
    state = Run030(cfg=cfg, spec=None, root=root, drive=drive, pipeline=backend, say=speak, identity=identity,
                   plan=plan, manifest=manifest, session=session, device=device, slug=slug, signature=signature,
                   key=key, parent_cfg=parent, launch=launch)
    earlier = [s for s in manifest["sessions"] if s.get("signature") != signature]
    cross = bool(earlier)
    if cross:
        R._flag(state, "CROSS_DEVICE", f"{tag} session {session} runs on {slug} {signature}, earlier sessions ran on "
                                       f"{sorted({s['device'] for s in earlier})}: recorded, never blocking")
    codes = {s.get("git_sha") for s in manifest["sessions"] if s.get("git_sha")}
    if git_sha and codes and git_sha not in codes:
        R._flag(state, "CODE_CHANGED", f"{tag} session {session} runs code {git_sha[:12]}, earlier {sorted(codes)}")
    record = {"session": session, "started": R._now(), "device": device, "device_slug": slug, "signature": signature,
              "cross_device": cross, "git_sha": git_sha, "versions": versions or {}, "runner": RUNNER_VERSION}
    relative, digest = R._write_json(state, f"sessions/session_{session:03d}.json", record)
    manifest["sessions"].append({"session": session, "file": relative, "sha256": digest, "device": slug,
                                 "signature": signature, "git_sha": git_sha})
    R._write_manifest(state)
    if resume:
        R.verify_committed(state)
        fixed = R._pending_uploads(state) + [n for n in _fixed_names(key)[4:]
                                             if (root / n).is_file() and not R._on_drive(state, n)]
    R._publish(state, [*fixed, relative])
    speak(f"{EXPERIMENT} {tag}: session {session} on {slug}" + (" (CROSS_DEVICE)" if cross else ""))
    return state


def _units(state):
    return state.manifest["units"]


def _status(state, key):
    unit = _units(state).get(key)
    return None if unit is None else unit["status"]


def _commit_json(state, key, relative, obj, **extra):
    rel, digest = R._write_json(state, relative, obj)
    R._commit(state, key, {rel: digest}, record=rel, **extra)
    return obj


def _commit_arrays(state, key, base, arrays, record=None, **extra):
    npz, npz_digest = R._write_npz(state, base + ".npz", arrays)
    files, main = {npz: npz_digest}, npz
    if record is not None:
        rel, digest = R._write_json(state, base + ".json", record)
        files[rel], main = digest, rel
    R._commit(state, key, files, record=main, arrays=npz, **extra)


def summarize(state):
    counts = {}
    for key, unit in _units(state).items():
        counts.setdefault(key.split("/")[0], {}).setdefault(unit["status"], 0)
        counts[key.split("/")[0]][unit["status"]] += 1
    return {"run_tag": state.identity["run_tag"], "session": state.session, "device": state.slug,
            "flags": sorted(state.manifest.get("flags", [])), "units": counts, "unsynced": sorted(state.unsynced),
            "manifest_pending": bool(state.manifest_pending)}


# ------------------------------------------------------------------------------------------------- G ----

def role_map(lock, cfg):
    """CHECK2 = the TR aliases of the pilot names (P1, N1 order), FIT22 = every other locked alias (sorted); each
    list gets its own SHA-256 (card §2.1)."""
    pilot = lock["pilot"]
    names = list(cfg["roles"]["check_pilot_names"])
    check2 = [pilot[n] for n in names]
    if len(set(check2)) != len(names) or not set(check2) <= set(lock["aliases"]):
        raise R.IntegrityError("G: the pilot names must map to distinct locked TRAIN aliases")
    fit22 = sorted(a for a in lock["aliases"] if a not in check2)
    out = {"FIT22": fit22, "CHECK2": check2, "pilot": {n: pilot[n] for n in names},
           "fit_sha256": _sha(fit22), "check_sha256": _sha(sorted(check2)), "rule": cfg["roles"]["rule"]}
    out["role_map_sha256"] = _sha({"FIT22": fit22, "CHECK2": check2})
    return out


def role_counts(aliases, reference):
    pieces, positive = [], 0
    for alias in aliases:
        _, sizes = MX.piece_masks(np.asarray(reference(alias)["label"]))
        positive += bool(sizes)
        pieces += [int(s) for s in sizes]
    return {"cases": len(aliases), "positive": positive, "negative": len(aliases) - positive, "pieces": len(pieces),
            "piece_voxels": sorted(pieces)}


def ensure_g(diag):
    """The parent cohort lock (re-derived every session it is needed; a different lock = hard stop) and the role
    map; counts and piece sizes differing from the config = COHORT_REVIEW session stop (never substituted)."""
    if "G" in diag.ready:
        return diag.ready["G"]
    p = diag.pipeline
    lock = R.plain(p.lock_cohort())
    problems = R.check_cohort(lock, diag.parent_cfg)
    roles = role_map(lock, diag.cfg)
    if R._done(diag, "G"):
        stored = R._unit_json(diag, "G")
        if stored["lock_sha256"] != lock["lock_sha256"]:
            raise R.IntegrityError("G: the re-derived cohort lock differs from the locked one (data integrity)")
        stored_roles = R._unit_json(diag, "G", _units(diag)["G"]["roles"])
        if stored_roles["role_map_sha256"] != roles["role_map_sha256"]:
            raise R.IntegrityError("G: the re-derived role map differs from the locked one")
        roles = stored_roles
    else:
        counts = {"fit": role_counts(roles["FIT22"], p.reference), "check": role_counts(roles["CHECK2"], p.reference)}
        expected = diag.cfg["roles"]["expected"]
        for name, got in counts.items():
            want = expected[name]
            problems += [f"{name} {k}: {got[k]} vs expected {want[k]}" for k in ("cases", "positive", "negative",
                                                                                  "pieces", "piece_voxels")
                         if got[k] != (sorted(want[k]) if k == "piece_voxels" else want[k])]
        if problems:
            relative, _ = R._write_json(diag, f"G/cohort_review_s{diag.session:03d}.json",
                                        {"lock": lock, "roles": roles, "counts": counts, "problems": problems})
            R._publish(diag, [relative])
            raise R.SessionStop("COHORT_REVIEW", "the TRAIN roles differ from the frozen expectation (never "
                                                 "substituted): " + "; ".join(problems))
        roles = {**roles, "counts": counts}
        lock_rel, lock_digest = R._write_json(diag, "G/lock.json", lock)
        roles_rel, roles_digest = R._write_json(diag, "G/roles.json", roles)
        R._commit(diag, "G", {lock_rel: lock_digest, roles_rel: roles_digest}, record=lock_rel, roles=roles_rel,
                  lock_sha256=lock["lock_sha256"], role_map_sha256=roles["role_map_sha256"])
        diag.say(f"G: FIT22 {len(roles['FIT22'])} cases, CHECK2 {roles['CHECK2']} (role map "
                 f"{roles['role_map_sha256'][:12]})")
    diag.ready["G"] = (lock, roles)
    return lock, roles


def _ref(backend, lock, alias):
    """The reference of a TR alias; P1's TR alias carries the pilot ROI (landmark pieces), as ``codec_tables``."""
    ref = dict(backend.reference(alias))
    if alias == lock["pilot"]["P1"]:
        ref["roi"] = backend.reference("P1").get("roi")
    return ref


# ------------------------------------------------------------------------------------------------- W ----

def _vae_sha(record):
    return record.get("state_sha256") or record.get("state_sha256_2d")


def _source_lock(record):
    return {k: v for k, v in R.plain(record).items() if k not in SOURCE_VOLATILE}


def _fetch_source(diag):
    vs = diag.cfg["vae_source"]
    src = R.plain(diag.pipeline.fetch_vae())
    if src.get("transient_sources"):
        raise R.SessionStop(WEIGHTS_STOP, "the VAE source could not be reached (transient: "
                                          f"{src['transient_sources']}); nothing locked, resume later")
    problems = [] if not src.get("blocked") else [str(src.get("reason") or src.get("blocked"))]
    if src.get("repo") != vs["repo"] or src.get("revision") != vs["revision"]:
        problems.append(f"source {src.get('repo')}@{src.get('revision')} is not the pinned {vs['repo']}@"
                        f"{vs['revision']}")
    files = src.get("files") or {}
    problems += [f"{name}: SHA-256 {str(files.get(name))[:12]} != pinned {want[:12]}"
                 for name, want in vs["files"].items() if files.get(name) != want]
    if vs.get("licence_required") and not src.get("licence"):
        problems.append("no licence recorded for the VAE source")
    if src.get("scaling_factor") is None or float(src["scaling_factor"]) != float(vs["scaling_factor"]):
        problems.append(f"scaling factor {src.get('scaling_factor')} != frozen {vs['scaling_factor']}")
    if problems:
        relative, _ = R._write_json(diag, f"W/blocked_s{diag.session:03d}.json",
                                    {"source": _source_lock(src), "problems": problems})
        R._publish(diag, [relative])
        raise R.IntegrityError("W: the VAE source is blocked (hash, licence, revision or scale): "
                               + "; ".join(problems))
    return _source_lock(src)


def _check_variant(name, record, locked=None):
    if name == "D2D":
        if record.get("status") != "2d_slicewise" or not record.get("state_sha256_2d"):
            raise R.IntegrityError("W: the D2D record lacks its 2D status or state SHA-256")
    elif record.get("variant") != name or not record.get("state_sha256") or not record.get("table_sha256"):
        raise R.IntegrityError(f"W: the {name} record lacks its variant, state or table SHA-256")
    if locked is not None:
        for field in ("state_sha256", "state_sha256_2d", "table_sha256"):
            if record.get(field) != locked.get(field):
                raise R.IntegrityError(f"W: {name} rebuilt with {field} {str(record.get(field))[:12]}, locked "
                                       f"{str(locked.get(field))[:12]} (wrong VAE)")


def ensure_w(diag):
    """The VAE source lock and the four variant records (card §3.1). A transient download error stops the session
    BEFORE any lock; a hash / licence / scale problem is a hard stop (W/blocked file, never a lock). Later sessions
    fetch again and must find the same source."""
    if "W" in diag.ready:
        return diag.ready["W"]
    source = _fetch_source(diag)
    if R._done(diag, "W"):
        stored = R._unit_json(diag, "W")
        if R.canonical_json(stored["source"]) != R.canonical_json(source):
            raise R.IntegrityError("W: the fetched VAE source differs from the locked one")
    else:
        records = {}
        for name in VARIANTS:
            record = R.plain(diag.pipeline.load_variant(name))
            _check_variant(name, record)
            records[name] = record
        shas = [_vae_sha(records[n]) for n in VARIANTS]
        if len(set(shas)) != len(shas):
            raise R.IntegrityError("W: two variants have the same state SHA-256 (the rule was not applied)")
        stored = {"source": source, "variants": records,
                  "scaling_factor": float(diag.cfg["vae_source"]["scaling_factor"]),
                  "rule": diag.cfg["variants"]["rule"]}
        _commit_json(diag, "W", "W/vae.json", stored, shas={n: _vae_sha(records[n]) for n in VARIANTS})
        diag.say("W: VAE source locked; " + ", ".join(f"{n} {_vae_sha(records[n])[:12]}" for n in VARIANTS))
    diag.ready["W"] = stored
    return stored


def _use_vae(diag, name):
    """Make ``name`` the backend's current VAE (rebuilt from the locked source; its hashes must equal the lock)."""
    w = ensure_w(diag)
    locked = w["variants"][name]
    current = diag.pipeline.current_vae() or {}
    if current.get("name") == name and current.get("state_sha256") == _vae_sha(locked):
        return _vae_sha(locked)
    record = R.plain(diag.pipeline.load_variant(name))
    _check_variant(name, record, locked)
    return _vae_sha(locked)


def _expect_vae(state, name, sha):
    """Before every round-trip unit: the backend's current VAE must be ``name`` with state ``sha`` (wrong VAE = hard
    stop)."""
    current = R.plain(state.pipeline.current_vae() or {})
    if current.get("name") != name or current.get("state_sha256") != sha:
        raise R.IntegrityError(f"wrong VAE: the backend holds {current.get('name')} "
                               f"{str(current.get('state_sha256'))[:12]}, this unit needs {name} {str(sha)[:12]}")


# ------------------------------------------------------------------------------------------------- F0 ----

def ensure_f0(diag):
    lock, _ = ensure_g(diag)
    limit = diag.parent_cfg["codec_gate"]["format_image_max_error"]
    for codec in diag.plan["format_codecs"]:
        key = f"F0/{codec}"
        if R._done(diag, key):
            continue
        rows = [{"alias": a, **R.plain(diag.pipeline.format_round_trip(codec, a))} for a in lock["aliases"]]
        gate = MX.format_gate(rows, limit)
        obj = {"codec": codec, "rows": rows, "gate": gate}
        if not gate["pass"]:
            relative, _ = R._write_json(diag, f"F0/failed_{codec}_s{diag.session:03d}.json", obj)
            R._publish(diag, [relative])
            raise R.IntegrityError(f"F0 {codec}: the format round trip fails on {gate['failed_cases']} (a data or "
                                   "software error: fix it and version the run; never a reason to train)")
        _commit_json(diag, key, f"F0/format_{codec}.json", obj)


# ------------------------------------------------------------------------------------------------- D ----

def _row_input(ref, frame, row, codec):
    if row in ROWS_IMAGE:
        source = np.asarray(ref[ROWS_IMAGE[row]], np.float32)
        return CODEC.encode_image(frame.to_model(source, np.float32(0)))
    return CODEC.encode_label(frame.to_model(np.asarray(ref["label"], np.uint8), 0), codec)


def _decoded(raw, frame, row, codec):
    """``(decoded_model, decoded_source)`` of a raw decoder output (image: T1ce; label: IDs)."""
    if row in ROWS_IMAGE:
        model = CODEC.decode_image(raw)["t1ce"]
        return model, frame.to_source(model, np.float32(0))
    model = np.asarray(CODEC.decode_label(raw, codec), np.uint8)
    return model, frame.to_source(model, 0)


def d_record(cfg, parent, *, variant, alias, row, ref, frame, raw, vae_sha):
    """The JSON record of one diagnostic round trip, computed from the saved raw output only (rescore repeats it)."""
    D = _diag()
    rule = codec_rule(parent)
    codec = cfg["diagnostics"]["codec"]
    if row in ROWS_IMAGE:
        original_source = np.asarray(ref[ROWS_IMAGE[row]], np.float32)
        original_model = frame.to_model(original_source, np.float32(0))
        decoded_model, decoded_source = _decoded(raw, frame, row, codec)
        readings = D.image_readings(decoded_source=decoded_source, original_source=original_source,
                                    decoded_model=decoded_model, original_model=original_model, raw_model=raw,
                                    ref=ref, frame=frame, rule=rule)
    else:
        readings = D.label_fields(raw, ref, frame, rule, rim_mm=cfg["diagnostics"]["label_rim_mm"])
        _, decoded_source = _decoded(raw, frame, row, codec)
    counter = [0]
    readings = _finite_json(readings, counter)
    return {"experiment": EXPERIMENT, "variant": variant, "alias": alias, "row": row, "mode": "mean",
            "codec": codec if row == "post_label" else None, "vae_state_sha256": vae_sha,
            "frame": {"source_shape_zyx": list(frame.source_shape_zyx), "shape_zyx": list(frame.shape_zyx),
                      "origin_zyx": list(frame.origin_zyx)},
            "decoded_source_sha256": R.sha256_bytes(np.ascontiguousarray(decoded_source).tobytes()),
            "readings": readings, "non_finite_readings": counter[0],
            "output": "reconstruction (VAE encode -> decode of the same scan), never a generated image"}


def _diag_unit(diag, lock, variant, alias, row, out, vae_sha):
    p, codec = diag.pipeline, diag.cfg["diagnostics"]["codec"]
    key = f"D/{variant}/{alias}/{row}"
    ref, frame = _ref(p, lock, alias), p.frame(alias)
    raw = np.asarray(R._np(out["raw_model"]), np.float32)
    if raw.shape != (3, *tuple(frame.shape_zyx)):
        raise R.IntegrityError(f"{key}: raw shape {raw.shape} is not [3, {tuple(frame.shape_zyx)}] (geometry)")
    if not np.isfinite(raw).all():
        raise R.IntegrityError(f"{key}: non-finite decoder output (a phase stop, never read as a bad VAE)")
    if "input_model" in out and not np.array_equal(np.asarray(R._np(out["input_model"]), np.float32),
                                                   _row_input(ref, frame, row, codec)):
        raise R.IntegrityError(f"{key}: the backend round-tripped another input than the locked {row}")
    _, decoded_source = _decoded(raw, frame, row, codec)
    if "decoded_source" in out and not np.array_equal(np.asarray(R._np(out["decoded_source"])), decoded_source):
        raise R.IntegrityError(f"{key}: the backend's decoded array differs from the codec decision on its raw output")
    arrays = {"raw_model": raw}
    moments = out.get("moments")
    if moments is not None:
        arrays.update(R._moments(out))
    record = d_record(diag.cfg, diag.parent_cfg, variant=variant, alias=alias, row=row, ref=ref, frame=frame,
                      raw=raw, vae_sha=vae_sha)
    _commit_arrays(diag, key, f"D/{variant}/{alias}_{row}", arrays, record, vae=variant, vae_state_sha256=vae_sha)


def phase_d(diag):
    """The CHECK2 round trips at mu of D2D, B3D, C1, C2 (three rows each) and the Z fixtures of each variant."""
    lock, roles = ensure_g(diag)
    p = diag.pipeline
    for variant in diag.plan["diag_variants"]:
        done_before = sum(R._done(diag, f"D/{variant}/{a}/{r}") for a in roles["CHECK2"]
                          for r in diag.plan["diag_rows"])
        for alias in roles["CHECK2"]:
            for row in diag.plan["diag_rows"]:
                key = f"D/{variant}/{alias}/{row}"
                if R._done(diag, key):
                    continue
                sha = _use_vae(diag, variant)
                _expect_vae(diag, variant, sha)
                out = R._call_gpu(diag, "D", p.diag_round_trip, alias, row)
                _diag_unit(diag, lock, variant, alias, row, out, sha)
        key = f"Z/{variant}"
        if variant in diag.plan["z_variants"] and not R._done(diag, key):
            sha = _use_vae(diag, variant)
            _expect_vae(diag, variant, sha)
            table = R._call_gpu(diag, "Z", _diag().z_table, p.z_round_trip, diag.cfg["diagnostics"]["z_phase"])
            counter = [0]
            obj = {"variant": variant, "vae_state_sha256": sha, "table": _finite_json(table, counter),
                   "non_finite_readings": counter[0]}
            _commit_json(diag, key, f"Z/{variant}.json", obj, vae=variant, vae_state_sha256=sha)
        if done_before < len(roles["CHECK2"]) * len(diag.plan["diag_rows"]):
            diag.say(f"D: {variant} diagnostics on CHECK2 saved")


def check2_rows(cfg, parent, lock, roles, reader, backend, variant):
    """``metrics.codec_case_reading`` rows of one variant's saved CHECK2 round trips at mu (P1 with landmarks)."""
    rule, codec = codec_rule(parent), cfg["diagnostics"]["codec"]
    p1, roi = lock["pilot"]["P1"], backend.reference("P1").get("roi")
    rows = []
    for alias in roles["CHECK2"]:
        ref, frame = backend.reference(alias), backend.frame(alias)
        image_raw = reader.npz(f"D/{variant}/{alias}/post_image")["raw_model"]
        label_raw = reader.npz(f"D/{variant}/{alias}/post_label")["raw_model"]
        decoded = CODEC.decode_image(image_raw)
        image = frame.to_source(decoded["t1ce"], np.float32(0))
        ids = frame.to_source(np.asarray(CODEC.decode_label(label_raw, codec), np.uint8), 0)
        landmarks = MX.landmark_pieces(ref["label"], roi) if alias == p1 else None
        rows.append(MX.codec_case_reading(alias=alias, ref=ref, ids=ids, image=image, rule=rule,
                                          clip_fraction=decoded["out_of_range_fraction"], landmarks=landmarks))
    return rows


def _files_of(state, *keys):
    return {k: dict(_units(state)[k]["files"]) for k in keys if k in _units(state)}


def r1_table(cfg, parent, lock, roles, reader, backend, r1):
    """B3D (this run) against the r1 mean rows of the CHECK2 aliases within numerical reproduction (WARN only)."""
    rows = {r["alias"]: r for r in check2_rows(cfg, parent, lock, roles, reader, backend, "B3D")}
    old = {r["alias"]: r for r in (r1.get("rows") or {}).get("mean", [])}
    fields = {"id3_dice": lambda r: r.get("id3_dice"), "id1_dice": lambda r: r.get("id1_dice"),
              "id2_dice": lambda r: r.get("id2_dice"),
              "false_id3_whole_volume": lambda r: r.get("false_id3_whole_volume"),
              "image_mae_valid": lambda r: (r.get("image") or {}).get("mae_valid"),
              "image_psnr_valid": lambda r: (r.get("image") or {}).get("psnr_valid"),
              "pieces_matched": lambda r: sum(bool(p.get("matched")) for p in r.get("pieces") or [])}
    compared, differences = {}, []
    for alias in roles["CHECK2"]:
        if alias not in old:
            differences.append(f"{alias}: no r1 mean row")
            continue
        entry = {}
        for name, get in fields.items():
            a, b = get(rows[alias]), get(old[alias])
            same = a == b if (a is None or b is None or isinstance(a, int) and isinstance(b, int)) else \
                abs(float(a) - float(b)) <= 1e-4 * max(1.0, abs(float(b)))
            entry[name] = {"exp030_b3d": a, "r1": b, "within_tolerance": bool(same)}
            if not same:
                differences.append(f"{alias} {name}: {a} vs r1 {b}")
        compared[alias] = entry
    return {"status": "WARN_B3D_R1_DRIFT" if differences else "MATCH", "rows": compared, "differences": differences,
            "tolerance": "|a - b| <= 1e-4 max(1, |b|); integers exact",
            "rule": cfg["diagnostics"]["r1_reference"]["rule"]}


def phase_r1(diag, r1_path):
    key = "D/r1_compare"
    if R._done(diag, key):
        return
    lock, roles = ensure_g(diag)
    pin = diag.cfg["diagnostics"]["r1_reference"]["sha256"]
    if r1_path is None or not Path(r1_path).is_file():
        R._commit(diag, key, {}, status="NA", reason="NOT_RUN: the pinned r1 decision file was not given")
        return
    if R.file_sha256(r1_path) != pin:
        R._commit(diag, key, {}, status="NA", reason="NOT_RUN: the given r1 file has another SHA-256 than the pin")
        return
    r1 = R.strict_json(Path(r1_path).read_text(encoding="utf-8"))
    table = r1_table(diag.cfg, diag.parent_cfg, lock, roles, R._Reader(diag), diag.pipeline, r1)
    if table["differences"]:
        R._flag(diag, "WARN_B3D_R1_DRIFT", f"B3D differs from r1 on {len(table['differences'])} reading(s): device or "
                                           "numerical drift, never a stop")
    _commit_json(diag, key, "D/r1_compare.json", {**table, "r1_sha256": pin}, outcome=table["status"])


# --------------------------------------------------------------------------------------------- P and V ----

def probe_record(cfg, parent, lock, roles, reader, backend, files):
    rule = codec_rule(parent)
    rows = check2_rows(cfg, parent, lock, roles, reader, backend, "C1")
    probe = _diag().probe_decision(rows, cfg["probe"], rule, p1_alias=roles["pilot"]["P1"],
                                   n1_alias=roles["pilot"]["N1"])
    return {"experiment": EXPERIMENT, "variant": "C1", "mode": "mean", "codec": cfg["probe"]["codec"],
            "probe": R.plain(probe), "rows": rows, "inputs": files,
            "rule": "card §3.3: both CHECK2 MAE, P1 Dice ID3, every P1 piece matched, both landmarks, N1 false ID3"}


def phase_p(diag):
    key = "P/C1"
    if R._done(diag, key):
        return R._unit_json(diag, key)
    lock, roles = ensure_g(diag)
    files = _files_of(diag, *[f"D/C1/{a}/{r}" for a in roles["CHECK2"] for r in ("post_image", "post_label")])
    obj = probe_record(diag.cfg, diag.parent_cfg, lock, roles, R._Reader(diag), diag.pipeline, files)
    decision = obj["probe"]["decision"]
    if decision not in (PROBE_PASS, PROBE_FAIL):
        relative, _ = R._write_json(diag, f"P/not_evaluable_s{diag.session:03d}.json", obj)
        R._publish(diag, [relative])
        raise R.SessionStop(PROBE_NOT_EVALUABLE, "the C1 probe is not evaluable (NA, e.g. a missing reference or "
                                                 "landmark): never read as a bad VAE; "
                            + "; ".join(obj["probe"]["reasons"]))
    _commit_json(diag, key, "P/C1.json", obj, decision=decision)
    reasons = obj["probe"]["reasons"]
    diag.say(f"P: C1 probe {decision}" + (f" ({'; '.join(reasons[:3])})" if reasons else ""))
    return obj


class _Mapped:
    """``codec_tables``' keys mapped onto one VAE's units: ``V/format/<codec>`` -> the diag run's ``F0/<codec>``,
    ``V/<rest>`` -> ``<prefix><rest>``."""

    def __init__(self, reader, prefix, formats):
        self.reader, self.prefix, self.formats = reader, prefix, formats

    def json(self, key, relative=None):
        if key.startswith("V/format/"):
            return self.formats.json("F0/" + key[len("V/format/"):])
        return self.reader.json(self.prefix + key[2:], relative)

    def npz(self, key):
        return self.reader.npz(self.prefix + key[2:])


def _kleene(values):
    values = list(values)
    if any(v is False for v in values):
        return False
    return None if any(v is None for v in values) or not values else True


def v_outcome(table):
    """V_PASS / V_FAIL / V_NOT_EVALUABLE of the RGB path (every mode, every gate; NA never passes) and the failed
    modes. A non-passing format round trip is an integrity error here (F0 stops before)."""
    if not table["format"]["pass"]:
        raise R.IntegrityError("V: the format round trip does not pass (F0 must stop before any V decision)")
    failed, open_ = [], []
    for mode, gate in table["gates"].items():
        ok = _kleene(gate["gates"].values()) if gate["gates"] else None
        if ok is False:
            failed.append(mode)
        elif ok is None:
            open_.append(mode)
    outcome = V_FAIL if failed else (V_NOT_EVALUABLE if open_ else V_PASS)
    if (outcome == V_PASS) != (table["decision"]["decision"] == MX.CODEC_PASS):
        raise R.IntegrityError("V: the outcome disagrees with metrics.codec_decision")
    return outcome, failed, open_


def v_table(cfg, parent, lock, roles, reader, reference, *, vae, modes, codecs, baseline=False):
    """The V tables of one VAE on the 24 cases from its saved units (EXP029 ``codec_tables`` per codec), the FIT22 /
    CHECK2 / pooled tables of the RGB path and the CHECK2 probe per mode (card §5 "Cách đọc")."""
    plan = {"codec_modes": list(modes), "codec_paths": _codec_paths(parent), "pair_order": list(lock["aliases"])}
    tables = {codec: R.codec_tables(parent, plan, lock, codec, reader, reference) for codec in codecs}
    main, rule = cfg["v"]["codec"], codec_rule(parent)
    fit, check = set(roles["FIT22"]), set(roles["CHECK2"])
    expected = cfg["roles"]["expected"]
    by_mode = {}
    for mode in modes:
        rows = tables[main]["rows"][mode]
        fit_gate = MX.codec_gate([r for r in rows if r["alias"] in fit], rule,
                                 expected_pieces=expected["fit"]["pieces"])
        check_rows = [r for r in rows if r["alias"] in check]
        check_gate = MX.codec_gate(check_rows, rule, expected_pieces=expected["check"]["pieces"])
        probe = R.plain(_diag().probe_decision(check_rows, {**cfg["probe"], "mode": mode}, rule,
                                               p1_alias=roles["pilot"]["P1"], n1_alias=roles["pilot"]["N1"]))
        applicable = {k: v for k, v in fit_gate["gates"].items() if k != "landmark_pieces"}
        p1_row = next((r for r in check_rows if r["alias"] == roles["pilot"]["P1"]), {})
        by_mode[mode] = {"FIT22": fit_gate,
                         "FIT22_applicable": {"gates": applicable, "pass": _kleene(applicable.values()),
                                              "not_applicable": ["landmark_pieces"]},
                         "CHECK2": check_gate, "CHECK2_probe": probe, "P1_id3_dice": p1_row.get("id3_dice"),
                         "pooled": tables[main]["gates"][mode]}
    out = {"experiment": EXPERIMENT, "vae": vae, "role": "baseline (never a decision)" if baseline else "decision",
           "modes": list(modes), "decision_codec": main, "codecs": tables, "roles": by_mode,
           "role_rule": "the 14-piece and landmark gates are not applied to a subtable that lacks them; FIT22, CHECK2 "
                        "and pooled reported apart; one P1 and one N1 give no generalisation CI"}
    if baseline:
        out["outcome"] = "BASELINE_ONLY"
        return out
    outcome, failed, open_ = v_outcome(tables[main])
    in_sample = all(by_mode[m]["FIT22_applicable"]["pass"] is True for m in modes) and any(
        by_mode[m]["CHECK2_probe"]["decision"] != PROBE_PASS for m in modes)
    p1_low = outcome == V_PASS and any(by_mode[m]["P1_id3_dice"] is not None and by_mode[m]["P1_id3_dice"] < float(
        cfg["probe"]["p1_id3_dice_min"]) for m in modes)
    flags = sorted(set(tables[main]["decision"]["flags"]) | ({"IN_SAMPLE_ONLY"} if in_sample else set())
                   | ({"P1_BELOW_PROBE_WHILE_V_PASS"} if p1_low else set()))
    out.update(outcome=outcome, failed_modes=failed, not_evaluable_modes=open_,
               reasons=tables[main]["decision"]["reasons"], flags=flags)
    return out


def _check_v_arrays(key, arrays, shape):
    for name, value in arrays.items():
        if name == "ids":
            if value.shape != shape or not np.issubdtype(value.dtype, np.integer) or (
                    value.size and (int(value.min()) < 0 or int(value.max()) > 3)):
                raise R.IntegrityError(f"{key}: decoded IDs must be integers 0-3 on the source frame {shape}")
        elif name == "image" and value.shape != shape:
            raise R.IntegrityError(f"{key}: the decoded image is not on the source frame {shape} (geometry)")
        if np.issubdtype(value.dtype, np.floating) and name != "clip_fraction" and not np.isfinite(value).all():
            raise R.IntegrityError(f"{key}: non-finite {name} (a phase stop, never read as a bad VAE)")


def v_units(state, *, lock, prefix, modes, codecs, vae, prepare, phase):
    """The round trips of one VAE on every locked case (image and every codec per mode, PRE at mu), each unit after
    the check that the backend holds THIS VAE. ``prepare()`` loads it (once) and returns its state SHA-256."""
    p = state.pipeline
    holder = {}

    def ready():
        if "sha" not in holder:
            holder["sha"] = prepare()
        _expect_vae(state, vae, holder["sha"])
        return holder["sha"]

    for alias in lock["aliases"]:
        shape = None
        for mode in modes:
            todo = [f"{prefix}image/{mode}/{alias}"] + [f"{prefix}label/{c}/{mode}/{alias}" for c in codecs]
            for key in todo:
                if R._done(state, key):
                    continue
                sha = ready()
                shape = shape or tuple(p.frame(alias).source_shape_zyx)
                if "/image/" in key:
                    out = R._call_gpu(state, phase, p.image_round_trip, mode, alias)
                    arrays = {"image": np.asarray(R._np(out["image"]), np.float32),
                              "clip_fraction": np.float64(out.get("clip_fraction", np.nan)), **R._moments(out)}
                else:
                    codec = key[len(prefix) + len("label/"):].split("/")[0]
                    out = R._call_gpu(state, phase, p.label_round_trip, codec, mode, alias)
                    ids = np.asarray(R._np(out["ids"]))
                    arrays = {"ids": ids.astype(np.uint8) if np.issubdtype(ids.dtype, np.integer) else ids,
                              "clip_fraction": np.float64(out.get("clip_fraction", np.nan)), **R._moments(out)}
                _check_v_arrays(key, arrays, shape)
                _commit_arrays(state, key, key, arrays, vae=vae, vae_state_sha256=sha)
        key = f"{prefix}pre/{alias}"
        if not R._done(state, key):
            sha = ready()
            shape = shape or tuple(p.frame(alias).source_shape_zyx)
            out = R._call_gpu(state, phase, p.pre_round_trip, alias)
            arrays = {"image": np.asarray(R._np(out["image"]), np.float32)}
            _check_v_arrays(key, arrays, shape)
            _commit_arrays(state, key, key, arrays, vae=vae, vae_state_sha256=sha)


def _check_table_units(view, prefix, sha, keys_like):
    """Every unit of a V table holds outputs of the same VAE state (a mixed table is a hard stop)."""
    bad = sorted(k for k, u in view.manifest["units"].items()
                 if k.startswith(prefix) and any(k.startswith(prefix + part) for part in keys_like)
                 and u["status"] in R.DONE and u.get("vae_state_sha256") != sha)
    if bad:
        raise R.IntegrityError(f"{prefix}: units from another VAE state ({bad[:3]})")


def _v_decision(state, key, relative, table, sha, phase):
    if table["outcome"] == V_NOT_EVALUABLE:
        rel, _ = R._write_json(state, relative.replace("decision", f"not_evaluable_s{state.session:03d}"), table)
        R._publish(state, [rel])
        raise R.SessionStop(V_NOT_EVALUABLE, f"{phase}: a V gate is not evaluable (NA: missing reference or round "
                                             f"trip) in {table['not_evaluable_modes']}; never read as a bad VAE")
    _commit_json(state, key, relative, {**table, "vae_state_sha256": sha}, decision=table["outcome"])
    state.say(f"{phase}: {table['vae']} V {table['outcome']}" + (
        f" (failed modes {table['failed_modes']}: {'; '.join(table['reasons'][:3])})" if table["failed_modes"] else ""))


def phase_v_c1(diag, probe):
    key = "V/C1/decision"
    if R._done(diag, key):
        return _status(diag, key)
    lock, roles = ensure_g(diag)
    if probe["probe"]["decision"] == PROBE_FAIL:
        R._commit(diag, key, {}, status="NA", reason="SKIPPED: C1 failed the P1/N1 probe (card §6.2: the 24-case V of "
                                                     "C1 is skipped, FIT_REQUIRED follows)")
        diag.say("V: C1 24-case V skipped (probe failed)")
        return "NA"
    ensure_f0(diag)
    v_units(diag, lock=lock, prefix="V/C1/", modes=diag.plan["v_modes"], codecs=diag.plan["v_codecs"], vae="C1",
            prepare=lambda: _use_vae(diag, "C1"), phase="V_C1")
    sha = _units(diag)["W"]["shas"]["C1"]
    _check_table_units(diag, "V/C1/", sha, ("image/", "label/", "pre/"))
    reader = _Mapped(R._Reader(diag), "V/C1/", R._Reader(diag))
    table = v_table(diag.cfg, diag.parent_cfg, lock, roles, reader, diag.pipeline.reference, vae="C1",
                    modes=diag.plan["v_modes"], codecs=diag.plan["v_codecs"])
    _v_decision(diag, key, "V/C1/decision.json", table, sha, "V")
    return "COMPLETE"


def dec_record(cfg, parent, view, launch):
    """The §6.2 decision from the saved probe and V files (structured; no log text)."""
    units = view.manifest["units"]
    reader = R._Reader(view)
    probe = reader.json("P/C1")["probe"]
    v_unit = units.get("V/C1/decision") or {}
    v = None
    if probe["decision"] == PROBE_FAIL:
        decision, route = FIT_REQUIRED, "C1_PROBE_FAIL"
        v = {"status": "SKIPPED", "reason": v_unit.get("reason")}
    else:
        table = reader.json("V/C1/decision")
        v = {"status": "COMPLETE", "outcome": table["outcome"], "failed_modes": table["failed_modes"],
             "reasons": table["reasons"], "flags": table["flags"],
             "gates": {m: g["gates"] for m, g in table["codecs"][cfg["v"]["codec"]]["gates"].items()}}
        decision, route = (FIT_NOT_NEEDED, "C1_V_PASS") if table["outcome"] == V_PASS else (FIT_REQUIRED, "C1_V_FAIL")
    if decision == FIT_NOT_NEEDED:
        step = "C1 frozen, no adaptation: profile and A0 / A1 skipped (card §6.2); report"
    elif launch["mode"] == DIAGNOSTIC_ONLY:
        step = "DIAGNOSTIC_ONLY: report and stop before any fit (no training)"
    else:
        step = f"AUTO_PRETRAIN: profile on this device, then fit {launch['fit_arms']} from B3D (card §4)"
    keys = ["G", "W", *[k for k in units if k.startswith("F0/")], "P/C1", "V/C1/decision"]
    w = reader.json("W")
    return {"experiment": EXPERIMENT, "decision": decision, "route": route,
            "probe": {"decision": probe["decision"], "failed": probe.get("failed", []), "checks": probe["checks"],
                      "reasons": probe["reasons"]},
            "v": v, "launch": {k: launch[k] for k in ("mode", "fit_arms")}, "next": step,
            "evidence": {k: dict(units[k]["files"]) for k in sorted(keys) if k in units and units[k]["files"]},
            "lock_sha256": units["G"]["lock_sha256"], "role_map_sha256": units["G"]["role_map_sha256"],
            "split_sha256_lf": parent["data"]["split_sha256_lf"], "policy_sha256": parent["data"]["policy_sha256"],
            "config_sha256": R.config_sha256(cfg), "parent_config_sha256": R.config_sha256(parent),
            "vae": {n: _vae_sha(w["variants"][n]) for n in VARIANTS}, "not_signals": NOT_SIGNALS,
            "rule": "card §6.2 decision table: C1 probe fail -> FIT_REQUIRED (C1 V skipped); probe pass and V RGB "
                    "fails at mu or any posterior seed -> FIT_REQUIRED; V RGB passes -> FIT_NOT_NEEDED"}


def phase_dec(diag):
    if R._done(diag, "DEC"):
        return R._unit_json(diag, "DEC")
    ensure_g(diag)
    obj = dec_record(diag.cfg, diag.parent_cfg, diag, diag.launch)
    _commit_json(diag, "DEC", "DEC/decision.json", obj, decision=obj["decision"], route=obj["route"])
    diag.say(f"DEC: {obj['decision']} ({obj['route']}); next: {obj['next']}")
    return obj


def phase_vb(diag, dec):
    """B3D at mu on the 24 cases: the paired baseline of §5 (never a decision); only when a 24-case V exists or
    will exist (C1's V ran, or FIT_REQUIRED under AUTO_PRETRAIN)."""
    key = "VB/B3D/table"
    if R._done(diag, key):
        return
    lock, roles = ensure_g(diag)
    needed = _status(diag, "V/C1/decision") == "COMPLETE" or (
        dec["decision"] == FIT_REQUIRED and diag.launch["mode"] == AUTO)
    if not needed:
        R._commit(diag, key, {}, status="NA", reason="no 24-case V table to pair with (C1 V skipped and no fit)")
        return
    ensure_f0(diag)
    modes = diag.plan["vb_modes"]
    v_units(diag, lock=lock, prefix="VB/B3D/", modes=modes, codecs=diag.plan["v_codecs"], vae="B3D",
            prepare=lambda: _use_vae(diag, "B3D"), phase="VB_B3D")
    sha = _units(diag)["W"]["shas"]["B3D"]
    _check_table_units(diag, "VB/B3D/", sha, ("image/", "label/", "pre/"))
    reader = _Mapped(R._Reader(diag), "VB/B3D/", R._Reader(diag))
    table = v_table(diag.cfg, diag.parent_cfg, lock, roles, reader, diag.pipeline.reference, vae="B3D", modes=modes,
                    codecs=diag.plan["v_codecs"], baseline=True)
    _commit_json(diag, key, "VB/B3D/table.json", {**table, "vae_state_sha256": sha})
    diag.say("VB: B3D baseline on the 24 cases saved (paired differences only)")


def run_diag(diag, settings):
    ensure_g(diag)
    if not R._done(diag, "W"):
        ensure_w(diag)  # card order G -> W -> F0; later sessions fetch the source only when a VAE is needed
    ensure_f0(diag)
    phase_d(diag)
    phase_r1(diag, settings.get("r1_reference"))
    probe = phase_p(diag)
    phase_v_c1(diag, probe)
    dec = phase_dec(diag)
    phase_vb(diag, dec)
    return dec


# ----------------------------------------------------------------------------------------------- fit ----

def _sig(signature):
    return _sha(signature)[:12]


def phase_profile(fit):
    key = f"PROFILE/{fit.slug}/{_sig(fit.signature)}"
    if R._done(fit, key):
        return
    p = fit.pipeline
    p.release()
    record = R.plain(R._call_gpu(fit, "PROFILE", lambda: p.profile_fit(arm=fit.key)))
    if record.get("status") == "RESOURCE_INSUFFICIENT":
        R._resource_stop(fit, "PROFILE", record)
    body = {"arm": fit.key, "device": fit.device, "device_slug": fit.slug, "signature": fit.signature,
            "profile": record, "data": "synthetic only, disposable model copy (card §4.3)"}
    _commit_json(fit, key, f"PROFILE/{fit.slug}_{_sig(fit.signature)}.json", body, signature=fit.signature)
    estimate = record.get("estimate") or {}
    fit.say(f"PROFILE {fit.key} on {fit.slug}: estimate {estimate} (synthetic data; real time unknown until trained)")


def check_schedule(schedule, roles, plan):
    entries = [[int(u), int(e), str(a)] for u, e, a in schedule]
    if [e[0] for e in entries] != list(range(1, plan["updates"] + 1)):
        raise R.IntegrityError("INIT: the update schedule must list updates 1..N once each")
    fit22, check2 = sorted(roles["FIT22"]), set(roles["CHECK2"])
    per = plan["cases_per_epoch"]
    for epoch in range(1, plan["epochs"] + 1):
        block = entries[(epoch - 1) * per:epoch * per]
        if [e[1] for e in block] != [epoch] * per or sorted(e[2] for e in block) != fit22:
            raise R.IntegrityError(f"INIT: epoch {epoch} is not one permutation of FIT22 (no replacement)")
    if any(e[2] in check2 for e in entries):
        raise R.IntegrityError("INIT: a CHECK2 alias would enter the fit loader")
    return entries


def ensure_init(fit, diag):
    """INIT: B3D start (its SHA-256 = diag W's B3D), role map and the stored update schedule (card §4.3)."""
    if "INIT" in fit.ready:
        return fit.ready["INIT"]
    _, roles = ensure_g(diag)
    b3d = _units(diag)["W"]["shas"][fit.plan["init"]]
    launch = {k: diag.launch[k] for k in ("mode", "fit_arms", "config_sha256", "parent_config_sha256")}
    if R._done(fit, "INIT"):
        init = R._unit_json(fit, "INIT")
        for name, want in (("init_sha256", b3d), ("role_map_sha256", roles["role_map_sha256"]), ("launch", launch),
                           ("diag_identity_sha256", diag.manifest["identity_sha256"])):
            if init.get(name) != want:
                raise R.IntegrityError(f"INIT: {name} differs from the diag run (wrong run, VAE or roles)")
    else:
        sha = R._call_gpu(fit, "INIT", fit.pipeline.start_fit, fit.key)
        if sha != b3d:
            raise R.IntegrityError(f"INIT: the start state {str(sha)[:12]} is not the locked B3D {b3d[:12]}")
        schedule = check_schedule(R.plain(fit.pipeline.fit_schedule()), roles, fit.plan)
        init = {"arm": fit.key, "init": fit.plan["init"], "init_sha256": sha,
                "role_map_sha256": roles["role_map_sha256"],
                "fit_sha256": roles["fit_sha256"], "check_sha256": roles["check_sha256"], "launch": launch,
                "diag_identity_sha256": diag.manifest["identity_sha256"], "schedule": schedule,
                "schedule_sha256": _sha(schedule), "seed": fit.plan["seed"],
                "rng": "every draw derives from (seed, epoch) for the order and (update, row) for xi: named CPU "
                       "streams 'EXP-2026-030/vae_fit_order' and 'EXP-2026-030/vae_fit_xi'; no generator state",
                "rule": "independent start from B3D (never C1 or the other arm's weights); CHECK2 never loaded"}
        _commit_json(fit, "INIT", "INIT/init.json", init, init_sha256=sha, schedule_sha256=init["schedule_sha256"])
        fit.ready["live_update"] = 0
    fit.ready["INIT"] = init
    return init


def _fit_meta(fit, init, update, history, kind):
    return {"format": RESUME_FORMAT if kind == "resume" else FINAL_FORMAT, "kind": kind, "arm": fit.key,
            "plan_sha256": fit.identity["plan_sha256"], "config_sha256": fit.identity["config_sha256"],
            "init_sha256": init["init_sha256"], "role_map_sha256": init["role_map_sha256"],
            "schedule_sha256": init["schedule_sha256"], "update": int(update),
            "epoch": -(-int(update) // fit.plan["cases_per_epoch"]), "cursor": {"next_update": int(update) + 1},
            "seed": fit.plan["seed"], "device_history": history}


def _save_fit(fit, init, update, history, segment, kind):
    p = fit.pipeline
    snap = p.snapshot_fit(optimizer=kind == "resume")
    model_sha = p.fit_state_sha256()
    meta = _fit_meta(fit, init, update, history, kind)
    payload = {**meta, "model": snap["model"]}
    if kind == "resume":
        if snap.get("optimizer") is None:
            raise R.IntegrityError("T: a resume checkpoint needs the optimizer state")
        payload["optimizer"] = snap["optimizer"]
    arm = fit.key
    name = f"{kind}_u{update:05d}"
    weights, digest = R._write_torch(fit, f"train/{arm}/{name}.pt", payload)
    log, log_digest = R._write_json(fit, f"train/{arm}/log_u{segment['start'] + 1:05d}_u{update:05d}.json",
                                    {"arm": arm, "from_update": segment["start"] + 1, "to_update": update,
                                     "records": segment["records"]})
    sidecar = {**meta, "file": weights, "file_sha256": digest, "model_state_sha256": model_sha, "log": log}
    side, side_digest = R._write_json(fit, f"train/{arm}/{name}.json", sidecar)
    return {weights: digest, log: log_digest, side: side_digest}, side, weights, model_sha


def _load_fit_checkpoint(view, key, init, kind, fit):
    import torch

    unit = view.manifest["units"][key]
    sidecar = R._unit_json(view, key, unit["record"])
    weights = sidecar.get("file")
    if weights not in unit["files"] or sidecar.get("file_sha256") != unit["files"][weights]:
        raise R.IntegrityError(f"{key}: the checkpoint sidecar does not match the manifest's checksum")
    payload = torch.load(R._unit_file(view, key, weights), map_location="cpu", weights_only=True)
    want = _fit_meta(fit, init, payload.get("update", -1), [], kind)
    for name in FIT_META_CHECK:
        if payload.get(name) != want[name] or sidecar.get(name) != want[name]:
            raise R.IntegrityError(f"{key}: the {kind} checkpoint has {name}={payload.get(name)!r} (sidecar "
                                   f"{sidecar.get(name)!r}), this run needs {want[name]!r}: resume refused")
    if payload.get("update") != sidecar.get("update") or (kind == "resume" and payload.get("update") != unit.get(
            "update")):
        raise R.IntegrityError(f"{key}: the checkpoint, its sidecar and the manifest disagree on the update")
    return payload, sidecar


def train_arm(fit, diag, init):
    """Updates up to the fixed last one, resumed from the latest verified epoch checkpoint (the rest replayed from
    the named streams); a resume checkpoint every epoch, then the final weights (no optimizer)."""
    arm, p = fit.key, fit.pipeline
    _, roles = ensure_g(diag)
    updates, every = fit.plan["updates"], fit.plan["checkpoint_every"]
    schedule = init["schedule"]
    resumes = R._resume_units(fit, arm)
    entry = {"session": fit.session, "device": fit.slug, "signature": fit.signature}
    if resumes:
        latest, key = resumes[-1]
        payload, sidecar = R._call_gpu(fit, "T", lambda: _load_fit_checkpoint(fit, key, init, "resume", fit))
        sha = R._call_gpu(fit, "T", p.resume_fit, arm, payload)
        start, history = int(payload["update"]), list(payload["device_history"])
        del payload
        gc.collect()
        if start != latest:
            raise R.IntegrityError(f"T: {arm}: the checkpoint holds update {start}, the manifest {latest} "
                                   "(wrong epoch)")
        if sha != sidecar["model_state_sha256"]:
            raise R.IntegrityError(f"T: {arm}: the resumed state {str(sha)[:12]} differs from its sidecar")
        if history and history[-1].get("signature") != fit.signature:
            R._flag(fit, "CROSS_DEVICE", f"{arm} resumes after update {start} on {fit.slug}, it trained on "
                                         f"{history[-1].get('device')} before: recorded, never blocking")
        fit.say(f"T: {arm} resumes after update {start}")
    else:
        if fit.ready.get("live_update") != 0:
            sha = R._call_gpu(fit, "T", lambda: p.start_fit(arm))
            if sha != init["init_sha256"]:
                raise R.IntegrityError(f"T: {arm}: the start state differs from INIT")
        start, history = 0, []
    history = history + [{**entry, "from_update": start}]
    segment = {"start": start, "records": []}
    check2 = set(roles["CHECK2"])

    def checkpoint(update, records):
        record = R.plain(records[-1])
        want = schedule[update - 1]
        if record.get("update", update) != update or record.get("alias") != want[2] or record.get("alias") in check2:
            raise R.IntegrityError(f"T: {arm}: update {update} trained {record.get('alias')!r}, the schedule says "
                                   f"{want[2]!r} (CHECK2 never enters the fit loader)")
        segment["records"].append(record)
        if update % every == 0 and update < updates:
            files, side, weights, _ = _save_fit(fit, init, update, history, segment, "resume")
            R._commit(fit, f"T/{arm}/resume/u{update:05d}", files, record=side, checkpoint=weights, update=update)
            segment["start"], segment["records"] = update, []

    fit.ready.pop("live_update", None)
    if start < updates:
        R._call_gpu(fit, "T", lambda: p.train_fit(arm, start, updates, checkpoint, schedule=schedule))
    files, side, weights, model_sha = R._call_gpu(fit, "T", lambda: _save_fit(fit, init, updates, history, segment,
                                                                               "final"))
    logs = [_units(fit)[k]["files"] for _, k in R._resume_units(fit, arm, ("COMPLETE", "ROTATED"))]
    log_names = sorted(n for f in logs for n in f if "/log_u" in n) + [n for n in files if "/log_u" in n]
    signatures = {R.canonical_json(h.get("signature")) for h in history}
    record = {"arm": arm, "updates": updates, "init_sha256": init["init_sha256"], "final_sha256": model_sha,
              "final_weights": weights, "logs": log_names, "device_history": history,
              "cross_device": len(signatures) > 1,
              "selection": "the fixed last update; no early stop, no epoch choice, never by CHECK2 (card §4.3)"}
    train_rel, train_digest = R._write_json(fit, f"train/{arm}/train.json", record)
    R._commit(fit, f"T/{arm}/final", {**files, train_rel: train_digest}, record=side, checkpoint=weights,
              train=train_rel, final_sha256=model_sha, updates=updates)
    fit.say(f"T: {arm} trained to update {updates} (final {model_sha[:12]})")


def _init_record(fit, diag):
    if "INIT" in fit.ready:
        return fit.ready["INIT"]
    init = R._unit_json(fit, "INIT")
    _, roles = ensure_g(diag)
    if init["role_map_sha256"] != roles["role_map_sha256"]:
        raise R.IntegrityError("INIT: the role map differs from the diag run")
    fit.ready["INIT"] = init
    return init


def ensure_frozen(fit, diag):
    """The final weights reloaded strictly into a NEW frozen instance (card §4.1); FREEZE records its SHA-256 and every
    later session must reproduce it."""
    if "frozen" in fit.ready:
        return fit.ready["frozen"]
    arm = fit.key
    init = _init_record(fit, diag)
    payload, sidecar = R._call_gpu(fit, "FREEZE", lambda: _load_fit_checkpoint(fit, f"T/{arm}/final", init, "final",
                                                                                 fit))
    sha = R._call_gpu(fit, "FREEZE", fit.pipeline.freeze_fit, payload)
    del payload
    gc.collect()
    if sha != sidecar["model_state_sha256"]:
        raise R.IntegrityError(f"FREEZE: {arm} reloads to {str(sha)[:12]}, its final records "
                               f"{sidecar['model_state_sha256'][:12]}")
    if R._done(fit, "FREEZE"):
        if R._unit_json(fit, "FREEZE")["frozen_sha256"] != sha:
            raise R.IntegrityError("FREEZE: the reloaded state differs from the frozen one")
    else:
        _commit_json(fit, "FREEZE", "FREEZE/freeze.json",
                     {"arm": arm, "final_sha256": sidecar["model_state_sha256"], "frozen_sha256": sha,
                      "final_file": sidecar["file"], "updates": int(sidecar["update"]),
                      "rule": "strict load into a new instance, eval, no parameter requires a gradient"},
                     frozen_sha256=sha)
    _expect_vae(fit, arm, sha)
    fit.ready["frozen"] = sha
    return sha


def run_fit(fit, diag):
    """One registered arm: profile -> INIT -> training -> FREEZE -> V on the 24 cases -> V/decision."""
    arm = fit.key
    dec = R._unit_json(diag, "DEC")
    if diag.launch["mode"] != AUTO or arm not in diag.launch["fit_arms"] or dec["decision"] != FIT_REQUIRED:
        raise R.IntegrityError(f"{arm}: no fit is registered by the launch and the decision")
    if R._done(fit, "V/decision"):
        return R._unit_json(fit, "V/decision")["outcome"]
    lock, roles = ensure_g(diag)
    if not R._done(fit, f"T/{arm}/final"):
        ensure_w(diag)
        phase_profile(fit)
        init = ensure_init(fit, diag)
        train_arm(fit, diag, init)
    if not R._done(fit, "FREEZE"):
        ensure_frozen(fit, diag)
    v_units(fit, lock=lock, prefix="V/", modes=fit.plan["v_modes"], codecs=fit.plan["v_codecs"], vae=arm,
            prepare=lambda: ensure_frozen(fit, diag), phase=f"V_{arm}")
    sha = _units(fit)["FREEZE"]["frozen_sha256"]
    _check_table_units(fit, "V/", sha, ("image/", "label/", "pre/"))
    reader = _Mapped(R._Reader(fit), "V/", R._Reader(diag))
    table = v_table(fit.cfg, fit.parent_cfg, lock, roles, reader, fit.pipeline.reference, vae=arm,
                    modes=fit.plan["v_modes"], codecs=fit.plan["v_codecs"])
    _v_decision(fit, "V/decision", "V/decision.json", table, sha, f"V {arm}")
    fit.pipeline.release()
    fit.ready.pop("frozen", None)
    return table["outcome"]


# ------------------------------------------------------------------------------------------------ report ----

def describe(values):
    """Mean, median and spread (no CI) of the present values."""
    v = np.asarray([x for x in values if x is not None], np.float64)
    if not v.size:
        return {"n": 0}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)), "min": float(v.min()),
            "max": float(v.max()), "q25": float(np.quantile(v, 0.25)), "q75": float(np.quantile(v, 0.75))}


def bootstrap(values, *, resamples, seed, ci):
    """Mean, median, spread and the percentile bootstrap CI of the mean over patients (exploratory, card §5)."""
    out = describe(values)
    if not out["n"]:
        return out
    from . import rng as RNG

    v = np.asarray([x for x in values if x is not None], np.float64)
    # a fresh named CPU stream per table cell (device-independent; every CI is reproducible alone)
    index = RNG.randint(0, v.size, int(resamples) * v.size, EXPERIMENT, "report_bootstrap", int(seed), v.size)
    means = v[index.numpy().reshape(int(resamples), v.size)].mean(axis=1)
    lo, hi = np.quantile(means, [(1.0 - ci) / 2.0, 1.0 - (1.0 - ci) / 2.0])
    return {**out, "ci": [float(lo), float(hi)], "ci_level": float(ci), "resamples": int(resamples), "seed": int(seed),
            "stream": [EXPERIMENT, "report_bootstrap", int(seed), int(v.size)],
            "method": "percentile bootstrap of the mean over patients (exploratory)"}


def _case_metrics(table, cfg):
    main = table["codecs"][cfg["v"]["codec"]]
    out = {}
    for row in main["rows"]["mean"]:
        pre = main["pre_round_trip"].get(row["alias"], {})
        out[row["alias"]] = {"image_mae_valid": row["image"]["mae_valid"],
                             "image_mae_outside_F": row["image"]["mae_outside_F"],
                             "id3_dice": row["id3_dice"] if row["positive"] else None,
                             "false_id3_scored": None if row["positive"] else row["false_id3_whole_volume"],
                             "pre_mae_A": pre.get("mae_A"), "pre_mae_A_outside_F": pre.get("mae_A_outside_F")}
    return out


METRICS = ("image_mae_valid", "image_mae_outside_F", "id3_dice", "false_id3_scored", "pre_mae_A",
           "pre_mae_A_outside_F")


def _strata(lock, roles, reference, frame):
    positive, negative, filled, shapes, pieces = [], [], [], {}, {}
    for alias in lock["aliases"]:
        ref = reference(alias)
        _, sizes = MX.piece_masks(np.asarray(ref["label"]))
        (positive if sizes else negative).append(alias)
        if sizes:
            pieces[alias] = sorted(int(s) for s in sizes)
        if bool(np.asarray(MX.unknown_of(ref, ref["label"])).any()):
            filled.append(alias)
        shape = "x".join(str(int(s)) for s in frame(alias).shape_zyx)
        shapes.setdefault(shape, []).append(alias)
    return {"positive": positive, "negative": negative, "filled_from_pre": filled, "frame_shapes": shapes,
            "piece_voxels": pieces, "roles": {"FIT22": roles["FIT22"], "CHECK2": roles["CHECK2"]},
            "timing": "not in the cohort lock; the timing stratum of every alias is in the EXP029 manifest"}


def build_report(cfg, parent, views, backend):
    """The R/report of the whole EXP030 launch from saved files only (rescore repeats it byte for byte)."""
    diag = views[DIAG]
    units = diag.manifest["units"]
    reader = R._Reader(diag)
    lock, roles = reader.json("G"), reader.json("G", units["G"]["roles"])
    launch = R._sidecar_json(Path(diag.root) / LAUNCH, LAUNCH)
    dec = reader.json("DEC")
    w = reader.json("W")
    boot = cfg["report"]["bootstrap"]
    tables, attempts, flags = {}, [], {}
    if units.get("V/C1/decision", {}).get("status") == "COMPLETE":
        tables["C1"] = reader.json("V/C1/decision")
    attempts.append({"vae": "C1", "state_sha256": _vae_sha(w["variants"]["C1"]), "updates": 0,
                     "probe": dec["probe"]["decision"], "v": tables["C1"]["outcome"] if "C1" in tables else "SKIPPED"})
    baseline = reader.json("VB/B3D/table") if units.get("VB/B3D/table", {}).get("status") == "COMPLETE" else None
    fits = {}
    if dec["decision"] == FIT_REQUIRED and launch["mode"] == AUTO:
        for arm in launch["fit_arms"]:
            view = views.get(arm)
            if view is None or view.manifest["units"].get("V/decision", {}).get("status") != "COMPLETE":
                raise R.IntegrityError(f"report: the registered arm {arm} has no V decision yet")
            fu = view.manifest["units"]
            tables[arm] = R._Reader(view).json("V/decision")
            final = fu[f"T/{arm}/final"]
            fits[arm] = {"updates": final["updates"], "final_sha256": final["final_sha256"],
                         "frozen_sha256": fu["FREEZE"]["frozen_sha256"], "v": tables[arm]["outcome"],
                         "flags": sorted(view.manifest.get("flags", []))}
            attempts.append({"vae": arm, "state_sha256": fits[arm]["frozen_sha256"], "updates": fits[arm]["updates"],
                             "v": tables[arm]["outcome"]})
    if dec["decision"] == FIT_NOT_NEEDED:
        selection = {"selected": "C1", "status": "C1_FROZEN", "state_sha256": _vae_sha(w["variants"]["C1"]),
                     "updates": 0, "reason": "C1 passed the full RGB V: no adaptation (card §5)"}
    elif launch["mode"] != AUTO:
        selection = {"selected": None, "status": "FIT_REQUIRED_NOT_RUN", "state_sha256": None, "updates": 0,
                     "reason": "DIAGNOSTIC_ONLY: the fit was not run by the launch choice; no candidate"}
    else:
        passing = [a for a in launch["fit_arms"] if fits[a]["v"] == V_PASS]
        if passing:
            arm = passing[0]
            selection = {"selected": arm, "status": f"{arm}_SELECTED", "state_sha256": fits[arm]["frozen_sha256"],
                         "updates": fits[arm]["updates"],
                         "reason": "A0 passes V: preferred, the simpler objective (card §5)" if arm == "A0" else
                         "A0 failed or was not run and A1 passes V (card §5)"}
        else:
            selection = {"selected": None, "status": MX.BLOCKED_CODEC, "state_sha256": None, "updates": 0,
                         "reason": "no candidate passes V: BLOCKED_CODEC before diffusion; no new loop, no threshold "
                                   "change (card §5, §6.2)"}
    for vae, table in tables.items():
        flags[vae] = table["flags"]
    summary = {vae: {"outcome": t["outcome"], "failed_modes": t["failed_modes"], "reasons": t["reasons"],
                     "flags": t["flags"],
                     "per_mode": {m: {"FIT22_applicable": r["FIT22_applicable"]["pass"],
                                      "CHECK2_gate": r["CHECK2"]["pass"],
                                      "CHECK2_probe": r["CHECK2_probe"]["decision"], "P1_id3_dice": r["P1_id3_dice"],
                                      "pooled_gates": r["pooled"]["gates"]} for m, r in t["roles"].items()}}
               for vae, t in tables.items()}
    per_case = {vae: _case_metrics(t, cfg) for vae, t in tables.items()}
    if baseline is not None:
        per_case["B3D"] = _case_metrics(baseline, cfg)
    continuous = {vae: {m: bootstrap([c[m] for c in cases.values()], resamples=boot["resamples"], seed=boot["seed"],
                                     ci=boot["ci"]) for m in METRICS} for vae, cases in per_case.items()}
    paired = {}
    pairs = [(v, "B3D") for v in per_case if v != "B3D" and "B3D" in per_case]
    if "A0" in per_case and "A1" in per_case:
        pairs.append(("A1", "A0"))
    for a, b in pairs:
        paired[f"{a}-{b}"] = {m: bootstrap([per_case[a][x][m] - per_case[b][x][m] for x in per_case[a]
                                            if per_case[a][x][m] is not None and per_case[b][x][m] is not None],
                                           resamples=boot["resamples"], seed=boot["seed"], ci=boot["ci"])
                              for m in METRICS}
    strata = _strata(lock, roles, backend.reference, backend.frame)
    groups = [("positive", strata["positive"]), ("negative", strata["negative"]),
              ("filled_from_pre", strata["filled_from_pre"])]
    groups += [(f"frame_{shape}", members) for shape, members in sorted(strata["frame_shapes"].items())]
    by_stratum = {vae: {name: {m: describe([cases[a][m] for a in members if a in cases]) for m in METRICS}
                        for name, members in groups}
                  for vae, cases in per_case.items()}
    variants = {}
    for variant in VARIANTS:
        rows = check2_rows(cfg, parent, lock, roles, reader, backend, variant)
        probe = R.plain(_diag().probe_decision(rows, cfg["probe"], codec_rule(parent), p1_alias=roles["pilot"]["P1"],
                                               n1_alias=roles["pilot"]["N1"]))
        z = units.get(f"Z/{variant}")
        variants[variant] = {"probe_reading": probe["decision"], "checks": probe["checks"],
                             "role": "decision" if variant == "C1" else "descriptive (never a signal)",
                             "z_pooled": (reader.json(f"Z/{variant}")["table"].get("pooled") if z and z["status"] ==
                                          "COMPLETE" else None)}
    r1 = units.get("D/r1_compare") or {}
    limitations = ["CHECK2 (P1, N1) were seen in earlier probes: not an independent test; no generalisation CI",
                   "reconstructions of real scans only; no generated postoperative image",
                   "bootstrap CIs are exploratory, per patient over the 24 locked TRAIN cases"]
    if any("IN_SAMPLE_ONLY" in f for f in flags.values()):
        limitations.append("IN_SAMPLE_ONLY: a fitted VAE passes on FIT22 but not on the CHECK2 probe")
    if any("P1_BELOW_PROBE_WHILE_V_PASS" in f for f in flags.values()):
        limitations.append("V passes pooled while P1 alone is below 0.90 Dice ID3: decision kept, reported apart")
    return {"experiment": EXPERIMENT, "version": cfg["version"], "launch": {k: launch[k] for k in ("mode", "fit_arms")},
            "decision": {k: dec[k] for k in ("decision", "route", "next")}, "probe": dec["probe"]["decision"],
            "selection": selection, "attempts": attempts, "fits": fits, "v": summary, "flags": flags,
            "continuous": continuous, "paired": paired, "strata": strata, "by_stratum": by_stratum,
            "variants_check2": variants, "r1_compare": {"status": r1.get("status"), "outcome": r1.get("outcome"),
                                                        "reason": r1.get("reason")},
            "limitations": limitations, "not_signals": NOT_SIGNALS,
            "output": "reconstructions (VAE encode -> decode), never generated postoperative images"}


def phase_report(diag, views):
    if R._done(diag, "R/report"):
        return R._unit_json(diag, "R/report")
    report = build_report(diag.cfg, diag.parent_cfg, views, diag.pipeline)
    inputs = {key: {"identity_sha256": v.manifest["identity_sha256"],
                    "units": {k: dict(u["files"]) for k, u in v.manifest["units"].items()
                              if k in ("DEC", "V/C1/decision", "VB/B3D/table", "V/decision", "FREEZE")}}
              for key, v in views.items()}
    _commit_json(diag, "R/report", "R/report.json", report, selection=report["selection"]["status"], inputs=inputs)
    diag.say(f"R: selection {report['selection']['status']}"
             + (f" ({report['selection']['selected']} {str(report['selection']['state_sha256'])[:12]})"
                if report["selection"]["selected"] else ""))
    return report


# ----------------------------------------------------------------------------------------------- orchestrate ----

def drive_opener(api, cfg):
    """``drive_for(key, run_tag, resume)`` through the Drive API (``RHUH-GBM/EXP-2026-030/<run_tag>``)."""

    def drive_for(key, tag, resume):
        return R.open_drive(api, {"drive": cfg["drive"], "run_tag": tag}, local_root=cfg["drive"]["local_root"],
                            resume=resume)

    return drive_for


def _open(cfg, parent, key, settings, backend, drive_for, say, git_sha, versions, request=None):
    tag, local_root = cfg["run_tags"][key], Path(settings["local_root"])
    resume = bool(settings.get("resume"))
    drive = None
    if drive_for is not None:
        if key != DIAG and resume:
            try:
                drive = drive_for(key, tag, True)
            except FileNotFoundError:
                drive = drive_for(key, tag, False)
        else:
            drive = drive_for(key, tag, resume)
    if key != DIAG:
        resume = (local_root / tag / R.MANIFEST).is_file() or (drive is not None and R._probe(drive, R.MANIFEST))
        if resume and not settings.get("resume"):
            raise FileExistsError(f"{tag} already exists: resume the launch or choose new run tags")
    return start_run(cfg=cfg, parent=parent, key=key, local_root=local_root, backend=backend, drive=drive,
                     resume=resume, say=say, git_sha=git_sha, versions=versions, launch_request=request)


def _updates_done(state):
    final = _units(state).get(f"T/{state.key}/final")
    if final is not None:
        return int(final["updates"])
    resumes = R._resume_units(state, state.key, ("COMPLETE", "ROTATED"))
    return resumes[-1][0] if resumes else 0


def publish_all(states):
    """The notebook's last cell: ``run.publish`` of every opened run folder (diag first). ``confirmed`` is True only
    when every folder has nothing left unsent and its manifest confirmed by server MD5."""
    out = {key: R.publish(state) for key, state in states.items()}
    return {"confirmed": bool(out) and all(o["confirmed"] for o in out.values()), "runs": out}


def _release_gpu(backend, error=None):
    """Drop every model the backend holds. The traceback of ``error`` (and of the errors behind it) keeps the failed
    step's tensors alive as long as the caller keeps the error, so its finished frames are cleared first. Best effort:
    it never hides the original error."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        traceback.clear_frames(error.__traceback__)
        error = error.__cause__ or error.__context__
    with contextlib.suppress(Exception):
        backend.release()


def orchestrate(settings, *, cfg, parent_cfg, backend, drive_for=None, say=print, git_sha=None, versions=None,
                states_out=None):
    """One call from the checks to the report (card §6.2), never waiting for an interaction.

    ``settings``: ``local_root`` (the runtime's run root), ``resume`` (bool), ``mode`` / ``fit_arms`` (None = the
    config default for a new launch, the recorded launch on resume; another value on resume is refused),
    ``r1_reference`` (the pinned r1 decision JSON, optional). ``drive_for(key, run_tag, resume)`` returns the Drive
    mirror of a run folder (None: local mode). Returns ``{status, message, phase, record, decision, route, launch,
    selection, final, updates, v, skipped, runs}`` (``v``: the V outcome of each VAE scored so far; ``skipped``: every
    NA unit of the diag run with its reason); a hard stop raises (recorded in ``failures/``). ``states_out`` (an
    optional dict, emptied first) receives every opened run folder as it opens, also when a hard stop raises, so
    the notebook's last cell can ``publish_all`` without a second launch. The GPU is released at the end of the call,
    also after a session stop or a hard stop, so a new call in the same runtime starts from an empty GPU."""
    problems = config_problems(cfg, parent_cfg)
    if problems:
        raise R.IntegrityError("the EXP030 config is inconsistent: " + "; ".join(problems))
    missing = [m for m in BACKEND_METHODS if not callable(getattr(backend, m, None))]
    if missing:
        raise TypeError(f"the backend lacks {missing}")
    request = _launch_request(cfg, settings)
    states = {} if states_out is None else states_out
    states.clear()
    where = {"phase": "START"}

    def step(state, phase, function, *args):
        where["phase"] = phase
        try:
            return function(*args)
        except R.SessionStop:
            raise
        except Exception as error:
            R._failure(state, phase.replace("/", "_"), error)
            raise

    diag = _open(cfg, parent_cfg, DIAG, settings, backend, drive_for, say, git_sha, versions, request)
    states[DIAG] = diag
    status, message, record = "COMPLETE", "EXP-2026-030 complete", None
    try:
        dec = step(diag, "DIAG", run_diag, diag, settings)
        if not R._done(diag, "R/report") and dec["decision"] == FIT_REQUIRED and diag.launch["mode"] == AUTO:
            backend.release()
            for arm in diag.launch["fit_arms"]:
                fit = step(diag, f"OPEN_{arm}", _open, cfg, parent_cfg, arm, settings, backend, drive_for, say,
                           git_sha, versions)
                states[arm] = fit
                step(fit, f"FIT_{arm}", run_fit, fit, diag)
        step(diag, "REPORT", phase_report, diag, states)
    except R.SessionStop as stop:
        say(R.redact(f"SESSION STOP {stop.status}: {stop.message}"))
        status, message, record = stop.status, stop.message, stop.record
        _release_gpu(backend, stop)
    except BaseException as error:
        _release_gpu(backend, error)
        raise
    else:
        _release_gpu(backend)
    for state in states.values():
        R._publish(state)
    units = _units(diag)
    report = R._unit_json(diag, "R/report") if R._done(diag, "R/report") else None
    dec_unit = units.get("DEC") or {}
    updates = {arm: _updates_done(s) for arm, s in states.items() if arm != DIAG}
    if report is not None:
        updates = {arm: int(f["updates"]) for arm, f in report["fits"].items()}
    v = {"C1": units["V/C1/decision"]["decision"]} if _status(diag, "V/C1/decision") == "COMPLETE" else {}
    v.update({arm: _units(s)["V/decision"]["decision"] for arm, s in states.items()
              if arm != DIAG and _status(s, "V/decision") == "COMPLETE"})
    return {"status": status, "message": message, "phase": where["phase"] if status != "COMPLETE" else "REPORT",
            "record": record, "decision": dec_unit.get("decision"), "route": dec_unit.get("route"),
            "launch": {k: diag.launch[k] for k in ("mode", "fit_arms")},
            "selection": None if report is None else report["selection"],
            "final": None if report is None else report["selection"]["status"],
            "updates": updates, "v": v,
            "skipped": {k: u.get("reason") for k, u in sorted(units.items()) if u["status"] == "NA"},
            "runs": {key: summarize(s) for key, s in states.items()}}


# ------------------------------------------------------------------------------------------------ rescore ----

def _view(root, cfg, parent, key):
    root = Path(root)
    identity = R._sidecar_json(root / R.IDENTITY, R.IDENTITY)
    plan = R._sidecar_json(root / R.PLAN, R.PLAN)
    want = build_identity(cfg, parent, key, _plan_of(cfg, parent, key))
    if R.canonical_json(plan) != R.canonical_json(_plan_of(cfg, parent, key)) or any(
            identity.get(k) != want.get(k) for k in IDENTITY_ORDER):
        raise R.IntegrityError(f"{root.name}: the config differs from the run's identity or plan")
    manifest = R.strict_json((root / R.MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("identity_sha256") != R.file_sha256(root / R.IDENTITY):
        raise R.IntegrityError(f"{root.name}: the manifest belongs to another identity")
    if key == DIAG:
        R._sidecar_json(root / LAUNCH, LAUNCH)
        if manifest.get("launch_sha256") != R.file_sha256(root / LAUNCH):
            raise R.IntegrityError(f"{root.name}: the manifest belongs to another launch")
    view = R._FolderState(root, manifest)
    view.key = key
    for unit in manifest["units"].values():
        if unit["status"] in R.DONE:
            for relative, digest in unit.get("files", {}).items():
                R._verified(view, relative, digest)
    return view


def rescore(root_diag, roots_fit=None, *, cfg, parent_cfg, backend, r1_reference=None):
    """Read-only: verify identity, plan, launch and every recorded file of the diag run and the given fit runs,
    re-derive the cohort lock and the role map, recompute every D reading, the probe, the V tables and decisions,
    DEC, the B3D baseline and the report, and compare them byte for byte. Returns ``{equal, differences, checked}``."""
    views = {DIAG: _view(root_diag, cfg, parent_cfg, DIAG)}
    for arm, root in (roots_fit or {}).items():
        views[arm] = _view(root, cfg, parent_cfg, arm)
    diag = views[DIAG]
    units = diag.manifest["units"]
    reader = R._Reader(diag)
    lock = R.plain(backend.lock_cohort())
    R.check_cohort(lock, parent_cfg)
    stored_lock = reader.json("G")
    if stored_lock["lock_sha256"] != lock["lock_sha256"]:
        raise R.IntegrityError("rescore: the re-derived cohort lock differs from the run's lock")
    roles = reader.json("G", units["G"]["roles"])
    if role_map(lock, cfg)["role_map_sha256"] != roles["role_map_sha256"]:
        raise R.IntegrityError("rescore: the re-derived role map differs from the run's")
    differences, checked = [], []

    def compare(view, key, relative, obj):
        R._compare(view, key, relative, obj, differences)
        checked.append(f"{view.key}:{key}")

    for key, unit in sorted(units.items()):
        if key.startswith("D/") and key != "D/r1_compare" and unit["status"] == "COMPLETE":
            _, variant, alias, row = key.split("/")
            raw = reader.npz(key)["raw_model"]
            obj = d_record(cfg, parent_cfg, variant=variant, alias=alias, row=row,
                           ref=_ref(backend, stored_lock, alias), frame=backend.frame(alias), raw=raw,
                           vae_sha=unit["vae_state_sha256"])
            compare(diag, key, unit["record"], obj)
    if units.get("D/r1_compare", {}).get("status") == "COMPLETE" and r1_reference is not None:
        r1 = R.strict_json(Path(r1_reference).read_text(encoding="utf-8"))
        table = r1_table(cfg, parent_cfg, stored_lock, roles, reader, backend, r1)
        compare(diag, "D/r1_compare", units["D/r1_compare"]["record"],
                {**table, "r1_sha256": cfg["diagnostics"]["r1_reference"]["sha256"]})
    if units.get("P/C1", {}).get("status") == "COMPLETE":
        files = {k: dict(units[k]["files"]) for k in [f"D/C1/{a}/{r}" for a in roles["CHECK2"]
                                                     for r in ("post_image", "post_label")] if k in units}
        compare(diag, "P/C1", units["P/C1"]["record"],
                probe_record(cfg, parent_cfg, stored_lock, roles, reader, backend, files))
    plan = diag_plan(cfg, parent_cfg)
    for key, prefix, vae, modes, baseline in (("V/C1/decision", "V/C1/", "C1", plan["v_modes"], False),
                                              ("VB/B3D/table", "VB/B3D/", "B3D", plan["vb_modes"], True)):
        unit = units.get(key) or {}
        if unit.get("status") != "COMPLETE":
            continue
        sha = units["W"]["shas"][vae]
        _check_table_units(diag, prefix, sha, ("image/", "label/", "pre/"))
        table = v_table(cfg, parent_cfg, stored_lock, roles, _Mapped(reader, prefix, reader), backend.reference,
                        vae=vae, modes=modes, codecs=plan["v_codecs"], baseline=baseline)
        compare(diag, key, unit["record"], {**table, "vae_state_sha256": sha})
    if units.get("DEC", {}).get("status") == "COMPLETE":
        launch = R._sidecar_json(Path(diag.root) / LAUNCH, LAUNCH)
        compare(diag, "DEC", units["DEC"]["record"], dec_record(cfg, parent_cfg, diag, launch))
    for arm, view in views.items():
        if arm == DIAG:
            continue
        unit = view.manifest["units"].get("V/decision") or {}
        if unit.get("status") != "COMPLETE":
            continue
        sha = view.manifest["units"]["FREEZE"]["frozen_sha256"]
        _check_table_units(view, "V/", sha, ("image/", "label/", "pre/"))
        fp = fit_plan(cfg, parent_cfg, arm)
        table = v_table(cfg, parent_cfg, stored_lock, roles, _Mapped(R._Reader(view), "V/", reader),
                        backend.reference, vae=arm, modes=fp["v_modes"], codecs=fp["v_codecs"])
        compare(view, "V/decision", unit["record"], {**table, "vae_state_sha256": sha})
    report = units.get("R/report") or {}
    if report.get("status") == "COMPLETE":
        for key, recorded in (report.get("inputs") or {}).items():
            if key not in views:
                differences.append(f"R/report: the run {key} was not given to the rescore")
            elif recorded["identity_sha256"] != views[key].manifest["identity_sha256"]:
                differences.append(f"R/report: the run {key} is not the one the report read")
        if not any(d.startswith("R/report") for d in differences):
            compare(diag, "R/report", report["record"], build_report(cfg, parent_cfg, views, backend))
    return {"equal": not differences, "differences": differences, "checked": checked}


# ------------------------------------------------------------------------------------------------ export ----

def export(root_diag, roots_fit=None, *, cfg, parent_cfg, backend, out_dir, montages=True, say=print):
    """NIfTI reconstructions (source frame, qform = sform = the frame affine, read back) and before / after montages
    of the saved CHECK2 diagnostics and of the mu outputs of every V table (C1, the B3D baseline, the fitted arms).
    The run folders are only read; ``out_dir`` must lie outside every one of them."""
    from . import export as EX

    roots = {DIAG: Path(root_diag).resolve(), **{a: Path(r).resolve() for a, r in (roots_fit or {}).items()}}
    out_dir = Path(out_dir).resolve()
    for root in roots.values():
        if out_dir == root or root in out_dir.parents:
            raise EX.ExportError("the export folder must be outside every run folder (run folders are read-only)")
    views = {key: _view(root, cfg, parent_cfg, key) for key, root in roots.items()}
    lock = R._Reader(views[DIAG]).json("G")
    codec = cfg["v"]["codec"]
    items = []

    def write(view, vae, alias, name, image, ids, sources, kind):
        ref = backend.reference(alias)
        affine = np.asarray(ref["affine"], float)
        check = R.plain(EX._check_frame(affine, np.shape(ref["pre"])))
        folder = out_dir / vae / kind
        files = {}
        if image is not None:
            files["image"] = EX._nifti(folder / f"{alias}_{name}_image.nii.gz", image, affine, labels=False)
        if ids is not None:
            files["ids"] = EX._nifti(folder / f"{alias}_{name}_ids.nii.gz", ids, affine, labels=True)
        if montages and image is not None:
            original = np.asarray(ref["pre"] if name == "pre_image" else ref["post"], np.float32)
            label = np.asarray(ref["label"])
            centre = EX.centre_of(label == MX.RET_ID) if (label == MX.RET_ID).any() else EX.centre_of(ref["F"])
            files["montage"] = _diag().montage_before_after(
                folder / f"{alias}_{name}_montage.png", original, image, None if name == "pre_image" else label, ids,
                centre, f"reconstruction · {vae} · {alias} · {name}")
        sidecar = {"experiment": EXPERIMENT, "run_tag": view.manifest["run_tag"], "vae": vae, "alias": alias,
                   "item": name, "output": "reconstruction (VAE encode -> decode of the same scan)",
                   "sources": sources, "frame": {"space": "source frame (RAS, 1 mm)", "affine": affine.tolist(),
                                                 "check": check}, "files_sha256": files}
        R.check_private(R.canonical_json(sidecar), "export sidecar")
        side = folder / f"{alias}_{name}.json"
        R.atomic_write(side, lambda f, s=sidecar: f.write(R.canonical_json(s).encode("utf-8")))
        items.append({"vae": vae, "alias": alias, "item": name, "folder": folder.relative_to(out_dir).as_posix(),
                      **files})
        say(f"export: {vae} {alias} {name}")

    diag = views[DIAG]
    reader = R._Reader(diag)
    for key, unit in sorted(diag.manifest["units"].items()):
        if not key.startswith("D/") or key == "D/r1_compare" or unit["status"] != "COMPLETE":
            continue
        _, variant, alias, row = key.split("/")
        frame = backend.frame(alias)
        _, decoded = _decoded(reader.npz(key)["raw_model"], frame, row, cfg["diagnostics"]["codec"])
        sources = {"unit": key, "arrays_sha256": unit["files"][unit["arrays"]]}
        if row in ROWS_IMAGE:
            write(diag, variant, alias, row, decoded.astype(np.float32), None, sources, "CHECK2_diagnostics")
        else:
            write(diag, variant, alias, row, None, decoded, sources, "CHECK2_diagnostics")
    tables = [(diag, "C1", "V/C1/"), (diag, "B3D", "VB/B3D/")] + [(v, a, "V/") for a, v in views.items() if a != DIAG]
    for view, vae, prefix in tables:
        vu = view.manifest["units"]
        rd = R._Reader(view)
        for alias in lock["aliases"]:
            image_key, label_key = f"{prefix}image/mean/{alias}", f"{prefix}label/{codec}/mean/{alias}"
            if vu.get(image_key, {}).get("status") != "COMPLETE" or vu.get(label_key, {}).get("status") != "COMPLETE":
                continue
            sources = {"image": {"unit": image_key, "sha256": vu[image_key]["files"][vu[image_key]["record"]]},
                       "ids": {"unit": label_key, "sha256": vu[label_key]["files"][vu[label_key]["record"]]}}
            write(view, vae, alias, "V_mean", rd.npz(image_key)["image"].astype(np.float32),
                  rd.npz(label_key)["ids"], sources, "V_mean")
    summary = {"experiment": EXPERIMENT, "exported": len(items), "items": items, "items_sha256": _sha(items),
               "output": "reconstructions, never generated postoperative images"}
    R.atomic_write(out_dir / "export_summary.json", lambda f: f.write(R.canonical_json(summary).encode("utf-8")))
    return summary
