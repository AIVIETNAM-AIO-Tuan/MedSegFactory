"""EXP-2026-019 Track A, session 1, on Colab: phases G, V, P, D0, D1, D2, D3 and D4 with resume; summary, figures and
publishing.

Card ``experiments/registry/EXP-2026-019.md`` (rev 3); settings ``configs/experiments/EXP-2026-019_trackA.json``; the
rules and readouts live in ``ret_diagnosis``; notebook ``notebooks/RHUH_GBM_Colab_ret_diagnosis_s1_trackA_r1.ipynb``,
which calls only ``prepare``, ``run_phase``, ``summarize``, ``show`` and ``publish_pending``. The file, Drive and
model helpers of ``skeleton_test_run`` (EXP-2026-016) and ``skeleton_fixes_run`` (EXP-2026-017) are reused unchanged.

- Parents are read only and bound by SHA-256: K1's record and weights; EXP-2026-017 r2's run folder (its manifest by
  the registered hash, then every file against the manifest); the split, the acceptance policy and the calibration;
  K1's soft cavity bundle; E4's record and weights (D4 only; missing, D4 is BLOCKED).
- G (CPU): r2's locked masks and records of V1-V7, the rebuilt inputs (slab, level, prompts, noise) against r2, the
  control mask M_no3, the slice lists of D2, D3 and D4, the soft cavity (K1's bundle for the training cases; the
  validation cases computed by K1's code after its parity on the 24 training cases), locked before any GPU output.
- V (GPU, no sampling): R and N of every D2 case through K1's codec (the card's rule, locked denominators) and the
  real post-op image's VAE round trip (m_rt, k_rt).
- P: T_w1 (the new path at w = 1) against r2's T; under PARITY_DRIFT T_w1 and C_rep at every seed on the same
  device, the only comparators of D0 and D1 then (C19-R2-01). D0: T_np; D1: T_w4, T_w12 (``sampling``'s six rows);
  D2: R and N from the real post-op image noised to 401, 601, 801 (retention and label response apart, C19-R2-03);
  D3: the reading mode (``fixed_image``), on every case whatever happens to the soft cavity (C19-R2-02); D4: K1 and
  K1+E4 on pre-op slices. A failed unit is recorded and its branch reads BLOCKED; a resumed session retries it.

Outputs are synthetic images of development cases (D0, D1), restorations and reads of real scans (D2, D3, D4: real
tissue, kept on Drive and never shown here). Scenario masks are conditions; the real labels are expert (ID 2, ID 3) or
rule-derived (the soft cavity, ID 1). Nothing here is a forecast, a ground truth or a clinical finding; the readings are
screening diagnostics. No patient ID is printed or written: cases are V1-V7, TR01-TR24 and VA1-VA6.
"""
import json
import math
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import ret_diagnosis as D
from . import skeleton_fixes as F
from . import skeleton_fixes_run as FR
from . import skeleton_test as T
from . import skeleton_test_run as R
from .manifest import file_sha256, write_once_json
from .pilot import load_stack, save_stack

CODE = tuple(dict.fromkeys(FR.CODE + ("ret_diagnosis.py", "ret_diagnosis_run.py", "residual_test.py", "e4_rows.py",
                                      "core_signal.py", "training.py", "text3d_gpu_data.py", "evaluation.py",
                                      "representation.py")))
INDEX = R.INDEX
PRE_KEYS = R.PRE_KEYS
SEED_D3 = 11
BLOCKING_PHASES = ("G", "V", "P")


@dataclass
class TrackARun:
    """One run's state. ``labels`` maps V1..V7 to ``(cohort, item)`` and ``cases`` maps TR01..TR24 and VA1..VA6 to
    their role; items and patients are private and never printed. Attribute names follow
    ``skeleton_test_run.SkeletonRun`` so its file helpers apply."""

    cfg: dict
    frozen: dict
    run_tag: str
    output: Path
    drive: object
    repo: Path
    labels: dict
    load_arrays: Callable
    cases: dict
    load_export: Callable
    r2: dict
    identity: dict
    grid: dict
    text_config: dict
    post_sequences: Callable | None = None
    bundle_p: Callable | None = None
    e4: dict = field(default_factory=dict)
    say: Callable = print
    models: dict | None = None
    extra_unet: object | None = None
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


# ------------------------------------------------------------------------------------------- the sampler ----

def edit_sampler_class():
    """``SlabSampler`` with EXP-2026-019's two sampler modes (built lazily: the wiring imports torch)."""
    import torch

    from .localized_wiring import SlabSampler, mask_stream
    from .sampling import LocalizedEdit, decode_pair, sample_pairs

    class EditSampler(SlabSampler):
        """``run`` takes ``contrast`` (a mask source name) and ``weight`` (D1's mask contrast guidance) or
        ``reading=True`` (D3: the image fixed at q(image, 0, eps), the mask from noise over the whole slice, empty
        prompts). Without them it is ``SlabSampler.run`` itself."""

        @torch.no_grad()
        def run(self, spec, seed, *, unet, scheduler, num_inference_steps, guidance_scale, batch, starts,
                regions="arm", label="", noise_rho=0.0, tv=None, force_global=False, contrast=None, weight=1.0,
                reading=False):
            if contrast is None and not reading:
                if float(weight) != 1.0:
                    raise ValueError(f"{label}: a contrast weight needs a contrast mask")
                return super().run(spec, seed, unet=unet, scheduler=scheduler,
                                   num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
                                   batch=batch, starts=starts, regions=regions, label=label, noise_rho=noise_rho,
                                   tv=tv, force_global=force_global)
            if contrast is not None and reading:
                raise ValueError(f"{label}: the contrast and reading modes exclude each other")
            if tv is not None or force_global or float(noise_rho) != 0.0 or spec["sampler"] != "localized":
                raise ValueError(f"{label}: the EXP-2026-019 modes run the chunked localized path only")
            t_start = spec.get("t_start")
            if isinstance(t_start, str):
                t_start = starts[t_start]
            t_start = None if t_start is None else int(t_start)
            if reading and (t_start is not None or regions != "arm"):
                raise ValueError(f"{label}: the reading mode starts from noise over the whole slice")
            if contrast is not None and mask_stream(spec, label) != (True, None):
                raise ValueError(f"{label}: the contrast guidance needs a fixed mask without a release")
            reference = next(unet.parameters())
            device, dtype = reference.device, reference.dtype
            noise = self.base_noise(seed)
            n = len(self.conditions[0])
            prompts = self.prompts[spec["scenario"]]
            images, masks, image_latents, mask_latents_out = [], [], [], []
            for start in range(0, n, batch):
                rows = list(range(start, min(start + batch, n)))
                z_pre = self.conditions[0][rows].to(device=device, dtype=dtype)
                m_pre = self.conditions[1][rows].to(device=device, dtype=dtype)
                embed = lambda texts: torch.stack([self.text[t] for t in texts]).to(device=device, dtype=dtype)
                empty = embed([""] * len(rows))
                chunk_noise = torch.cat([noise[:n][rows], noise[n:][rows]])
                source = self.sources[spec["image"]][rows]
                if reading:
                    image_text = mask_text = empty
                    whole = torch.ones_like(self.support["image_region"][rows])
                    edit = LocalizedEdit(source, torch.zeros_like(source), chunk_noise, whole, whole, None, False,
                                         None, fixed_image=True)
                else:
                    image_text = embed([prompts[r][0] for r in rows])
                    mask_text = embed([prompts[r][1] for r in rows])
                    image_region, mask_region = self._regions(spec["sampler"], regions, rows)
                    edit = LocalizedEdit(source, self.mask_sources[spec["mask"]][rows], chunk_noise, image_region,
                                         mask_region, None if regions == "full" else t_start, True, None,
                                         contrast_mask=self.mask_sources[contrast][rows],
                                         contrast_weight=float(weight))
                result = sample_pairs(unet, scheduler, z_pre, m_pre, image_text, empty, mask_text, empty,
                                      num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
                                      edit=edit)
                decoded_images, decoded_masks = decode_pair(self.vae, result[0], result[1], mask_codec=self.codec)
                bad = [rows[i] for i in range(len(rows)) if not np.isfinite(decoded_images[i]).all()]
                if bad:
                    raise FloatingPointError(f"{label} seed {seed}: non-finite decoded image on slice(s) {bad}")
                images.append(decoded_images)
                masks.append(decoded_masks)
                image_latents.append(result[0].float().cpu())
                mask_latents_out.append(result[1].float().cpu())
            return {"images": np.concatenate(images), "masks": np.concatenate(masks),
                    "image_latents": torch.cat(image_latents), "mask_latents": torch.cat(mask_latents_out)}

    return EditSampler


def make_sampler(state, arrays, inputs, *, text_config=None, zero_conditions=False):
    """An ``EditSampler`` on the working grid; ``zero_conditions`` sets z_pre and m_pre to 0 (E4's rows, D4)."""
    import torch

    m = state.models
    sampler = edit_sampler_class()(inputs, arrays, vae=m["vae"], encode_text=m["encode_text"],
                                   text_config=text_config or state.text_config, codec=m["codec"],
                                   crop_mm=m["crop_mm"], out_px=m["out_px"], device=m["device"], batch=state.batch)
    if zero_conditions:
        sampler.conditions = tuple(torch.zeros_like(c) for c in sampler.conditions)
    return sampler


# ---------------------------------------------------------------------------------------------- r2 (parent) ----

def bind_r2(fetch, cfg):
    """r2's run folder, read only: the manifest by its registered SHA-256, then every file against the manifest.
    Returns ``{"fetch": checked fetch, "manifest", "identity", "geometry", "vae", "index"}``."""
    parent = cfg["parent"]["r2"]
    manifest_path = fetch(parent["manifest"])
    if file_sha256(manifest_path) != parent["manifest_sha256"]:
        raise ValueError("r2's manifest differs from the registered SHA-256")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def checked(relative):
        expected = manifest.get(relative)
        if expected is None:
            raise ValueError(f"r2's manifest does not list {relative}")
        path = fetch(relative)
        if file_sha256(path) != expected:
            raise ValueError(f"r2's {relative} differs from its manifest")
        return path

    files = {}
    for relative, key in (("identity.json", "identity_sha256"), ("config.json", "config_sha256"),
                          ("geometry.json", "geometry_sha256"), ("vae.json", "vae_sha256"),
                          ("completed.jsonl", "completed_sha256")):
        files[relative] = checked(relative)
        if manifest[relative] != parent[key]:
            raise ValueError(f"r2's {relative} differs from the registered SHA-256")
    identity = json.loads(files["identity.json"].read_text(encoding="utf-8"))
    if identity.get("experiment") != parent["experiment"] or identity.get("git_sha") != parent["git_sha"]:
        raise ValueError("The r2 folder is not the registered EXP-2026-017 run")
    return {"fetch": checked, "manifest": manifest, "identity": identity,
            "geometry": json.loads(files["geometry.json"].read_text(encoding="utf-8")),
            "vae": json.loads(files["vae.json"].read_text(encoding="utf-8")),
            "index": R.read_index(files["completed.jsonl"])}


def r2_unit(state, arm, label, seed):
    """r2's complete unit record (read only, checked against r2's manifest)."""
    key = F.unit_key(arm, label, seed)
    entry = state.r2["index"].get(("unit", key))
    if entry is None or entry["status"] != "COMPLETE":
        raise ValueError(f"r2 holds no complete {key} unit")
    return json.loads(state.r2["fetch"](entry["path"]).read_text(encoding="utf-8"))


def r2_stack(state, arm, label, seed):
    return load_stack(state.r2["fetch"](r2_unit(state, arm, label, seed)["stack"]))[0]


def r2_geometry(state, label):
    """r2's locked masks and record of a case, checked against r2's ``geometry.json``."""
    from . import skeleton_geometry as G

    with np.load(state.r2["fetch"](f"geometry/{label}.npz")) as data:
        masks = {key: data[key] for key in data.files}
    record = json.loads(state.r2["fetch"](f"geometry/{label}.json").read_text(encoding="utf-8"))
    entry = state.r2["geometry"]["cases"].get(label)
    if entry is None or G.arrays_sha256(masks) != entry["arrays_sha256"] or R._json_sha(record) != entry["record_sha256"]:
        raise ValueError(f"{label}: r2's geometry files differ from r2's geometry.json")
    return masks, record


def noise_sha(seed, slices, latent_hw):
    """SHA-256 of ``SlabSampler.base_noise(seed)`` at rho 0, computed without the VAE (CPU)."""
    import torch

    eta = torch.randn((2 * int(slices), 4, *latent_hw), generator=torch.Generator().manual_seed(int(seed)))
    return R._tensor_sha(eta)


# ---------------------------------------------------------------------------------------------- identity ----

def build_identity(cfg, frozen, run_tag, repo, parents):
    """What a resumed session must share with the first one: configs, code (SHA-256 with LF line ends), the commit
    and the parents."""
    repo = Path(repo)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=False)
    identity = {"experiment": cfg["experiment"], "track": cfg["track"], "version": D.VERSION, "run_tag": run_tag,
                "config_sha256": R._json_sha(cfg),
                "frozen_sha256": {k: R._json_sha(v) for k, v in sorted(frozen.items())},
                "code_sha256": {f"rhuh_synthesis/{name}": F._lf_sha256(repo / "rhuh_synthesis" / name) for name in CODE
                                if (repo / "rhuh_synthesis" / name).is_file()},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "git_dirty": bool(dirty.stdout.strip()) if dirty.returncode == 0 else None,
                "parents": dict(sorted(parents.items())), "scope": cfg["scope"], "tags": list(D.TAGS)}
    identity["identity_sha256"] = R._json_sha(identity)
    return identity


def new_state(*, cfg, frozen, run_tag, output, drive, repo, labels, load_arrays, cases, load_export, r2, parents,
              grid, text_config, post_sequences=None, bundle_p=None, e4=None, resume=False, say=print,
              hardware=None):
    """The run state with its identity, index and session file. A new run refuses an output with files; a resumed
    one fetches the identity and index from Drive and refuses another identity."""
    R.validate_run_tag(run_tag)
    if not run_tag.startswith("EXP-2026-019_"):
        raise ValueError("The card's run prefix is EXP-2026-019_")
    output = Path(output).resolve()
    if not resume and output.exists() and any(output.iterdir()):
        raise FileExistsError("RUN_TAG already has local results: keep them, choose a new RUN_TAG or resume")
    output.mkdir(parents=True, exist_ok=True)
    identity = build_identity(cfg, frozen, run_tag, repo, parents)
    state = TrackARun(cfg=cfg, frozen=frozen, run_tag=run_tag, output=output, drive=drive, repo=Path(repo),
                      labels=dict(labels), load_arrays=load_arrays, cases=dict(cases), load_export=load_export, r2=r2,
                      identity=identity, grid=dict(grid), text_config=text_config, post_sequences=post_sequences,
                      bundle_p=bundle_p, e4=dict(e4 or {}), say=say, resumed=bool(resume),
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
    else:
        files.append(write_once_json(output / "config.json", {"EXP-2026-019_trackA": cfg, "frozen": frozen})[0])
        files.append(write_once_json(output / "identity.json", identity)[0])
    session = {"session": state.session, "resumed": state.resumed, "hardware": state.hardware,
               "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    files.append(R._write_json(state, f"sessions/session_{state.session}.json", session))
    R._done(state, "session", state.session, f"sessions/session_{state.session}.json", "COMPLETE")
    R._publish(state, files)
    say(f"Session {state.session} of {run_tag}" + (" (resumed: completed units are kept)" if resume else ""))
    return state


# ------------------------------------------------------------------------------------------------ prepare ----

def drive_file(drive_rhuh, manifest_path):
    """A case-manifest path (``data/RHUH-GBM/...``, relative to the repository) on the mounted Drive."""
    text = str(manifest_path).replace("\\", "/")
    prefix = "data/RHUH-GBM/"
    return Path(drive_rhuh) / text[len(prefix):] if text.startswith(prefix) else Path(text)


def find_e4(api, base, cfg, local_root, inventory, expect):
    """E4's record on Drive (D4): ``{"status": "FOUND", "run", "record", ...}`` or ``{"status": "BLOCKED", "why"}``.
    The weights are fetched and hashed in phase D4 only."""
    from .drive_api import DriveRun

    parent = cfg["parent"]["e4"]
    try:
        run = DriveRun.open(api, base, tuple(parent["drive_run"]), Path(local_root) / "_e4_read_only",
                            expect_in_base=expect, create=False, inventory=inventory)
        record_path = run.fetch(parent["record"])
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001 - a missing E4 run blocks D4 only (card, choice 1)
        return {"status": "BLOCKED", "why": f"E4's run folder or record is not reachable on Drive ({type(error).__name__})"}
    weights = record.get("weights") or {}
    sha = str(weights.get("sha256", ""))
    if record.get("run") != "K1+E4" or not sha.startswith(parent["weights_sha256_prefix"]) or not weights.get("file"):
        return {"status": "BLOCKED", "why": "E4's record names other weights than the card's f97b391ba55c"}
    return {"status": "FOUND", "run": run, "file": weights["file"], "sha256": sha, "step": weights.get("step"),
            "record_sha256": file_sha256(record_path)}


def prepare(*, api, repo_root, run_tag, resume=False, drive_rhuh="/content/drive/MyDrive/RHUH-GBM",
            bundle_path=None, local_root="/content/ret_diagnosis", say=print, load_models=True):
    """Bind the parents read only, build the rosters, open the run folder and load K1 (Colab)."""
    from .cavity_targets import text_config_for
    from .core_signal import sequences_in_frame, visit_files
    from .drive_api import DriveInventory, DriveRun
    from .e_series import (
        accepted_development_pairs,
        heldout_labels,
        rhuh_training_members,
    )
    from .lumiere_scaffold_check import verified_split
    from .pilot import accepted_patients, local_copies

    repo = Path(repo_root).resolve()
    cfg = D.load_config(repo)
    frozen = R.load_frozen(repo, cfg)
    R.validate_run_tag(run_tag)
    local_root = Path(local_root).resolve()
    inventory = DriveInventory(api)
    base, parent = tuple(cfg["output"]["drive_base"]), cfg["parent"]
    expect = tuple(cfg["output"]["expect_in_base"])

    say("Parents (read only): K1 record and weights, r2 run folder")
    k1 = DriveRun.open(api, base, tuple(parent["k1"]["drive_run"]), local_root / "_k1_read_only",
                       expect_in_base=expect, inventory=inventory)
    k1_record_path = k1.fetch("record.json")
    if file_sha256(k1_record_path) != parent["k1"]["record_sha256"]:
        raise ValueError("K1's record.json differs from the registered SHA-256")
    k1_record = json.loads(k1_record_path.read_text(encoding="utf-8"))
    if k1_record["weights"]["step"] != parent["k1"]["step"] or k1_record["weights"]["sha256"] != parent["k1"]["weights_sha256"]:
        raise ValueError("K1's record names other weights than the registered step-1000 file")
    if k1_record.get("lineage_sha256") != parent["k1"]["lineage_sha256"]:
        raise ValueError("K1's lineage differs from the registered SHA-256")
    weights = k1.fetch(k1_record["weights"]["file"])
    if file_sha256(weights) != parent["k1"]["weights_sha256"]:
        raise ValueError("K1's weights differ from the registered SHA-256")
    r2_drive = DriveRun.open(api, base, tuple(parent["r2"]["drive_run"]), local_root / "_r2_read_only",
                             expect_in_base=expect, create=False, inventory=inventory)
    r2 = bind_r2(r2_drive.fetch, cfg)

    say("Cohort: LUMIERE r2 development exports (read only), RHUH training and validation exports (mount)")
    lumiere_run = tuple(parent["lumiere_run"])
    lumiere_local = local_root / "_lumiere_r2_read_only"
    lumiere = DriveRun.open(api, lumiere_run[:-1], lumiere_run[-1:], lumiere_local, create=False, inventory=inventory)
    for name in ("run.json", "split.json", "registration_qc.csv", "summary.json"):
        lumiere.fetch(f"outputs/{name}")
    lumiere_split, lumiere_split_sha, _ = verified_split(lumiere_local / "outputs")
    lumiere.fetch_folder("outputs/export/development")  # pre-op inputs only are loaded from these exports
    dev_pairs, dev_counts = accepted_development_pairs(lumiere_local / "outputs", lumiere_split, lumiere_split_sha)
    private = Path(drive_rhuh) / "synthesis" / "EXP-2026-001"
    split_path, policy_path = private / "split/split.json", private / "registration_policy/acceptance_policy_v1.json"
    for path, key in ((split_path, "split"), (policy_path, "policy")):
        if file_sha256(path) != parent[key]["file_sha256"]:
            raise ValueError(f"The {key} file differs from the registered SHA-256")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    if R._json_sha(split) != parent["split"]["canonical_sha256"] or R._json_sha(policy) != parent["policy"]["canonical_sha256"]:
        raise ValueError("The split or the policy differs from K1's lineage")
    members = rhuh_training_members(split, policy)
    if list(members) != list(k1_record["lineage"]["members"]["RHUH"]):
        raise ValueError("RHUH's training roster differs from K1's")
    exports = k1_record["lineage"]["rhuh"]["exports"]
    val_dir = private / "export_v1" / "val"
    val_all = sorted(split["roles"]["val"]["patients"])
    val_accepted = accepted_patients(val_all, val_dir)
    test = set(split["roles"]["test"]["patients"])
    if set(val_all) & set(members) or set(val_all) & test or set(members) & test:
        raise ValueError("A validation or training patient is also in another role")
    expected = frozen["EXP-2026-010"]["test"]["expected_heldout"]
    if len(val_accepted) != expected["RHUH"] or dev_counts["accepted"] != expected["LUMIERE"]:
        raise ValueError("The held-out counts differ from EXP-2026-010's")
    labels = heldout_labels(val_accepted, [path.stem for path, _ in dev_pairs])
    rhuh_val_paths = local_copies({p: val_dir / f"{p}.npz" for p in val_all}, local_root / "_rhuh_val_read_only")
    dev_paths = {path.stem: path for path, _ in dev_pairs}

    def load_arrays(label):
        cohort, item = labels[label]
        with np.load(rhuh_val_paths[item] if cohort == "RHUH" else dev_paths[item]) as data:
            return {key: data[key] for key in PRE_KEYS}  # pre-op keys only

    cases, private_paths = {}, {}
    for number, patient in enumerate(members, start=1):
        alias, chosen = f"TR{number:02d}", None
        for candidate in sorted(private.glob(f"export_v1/train*/{patient}.npz")):
            copy = local_copies({alias: candidate}, local_root / "_rhuh_train_read_only" / candidate.parent.name)[alias]
            if file_sha256(copy) == exports[patient]:
                chosen = (candidate, copy)
                break
        if chosen is None:
            raise ValueError(f"{alias}: no training export has K1's registered SHA-256")
        cases[alias] = {"role": "train", "accepted": True, "v_label": None}
        private_paths[alias] = {"patient": patient, "npz": chosen[1], "sidecar": chosen[0].with_suffix(".json")}
    v_of = {item: label for label, (cohort, item) in labels.items() if cohort == "RHUH"}
    for number, patient in enumerate(val_all, start=1):
        alias = f"VA{number}"
        cases[alias] = {"role": "val", "accepted": patient in val_accepted, "v_label": v_of.get(patient)}
        private_paths[alias] = {"patient": patient, "npz": rhuh_val_paths[patient], "sidecar": val_dir / f"{patient}.json"}

    def load_export(alias):
        with np.load(private_paths[alias]["npz"]) as data:
            return {key: data[key] for key in data.files}

    case_manifest = json.loads((private / "manifest/case_manifest.json").read_text(encoding="utf-8"))["patients"]

    def post_sequences(alias):
        """The post-op sequences of a case moved into its export frame (K1's path), and its sidecar."""
        entry = private_paths[alias]
        source = case_manifest[entry["patient"]]["post"]["t1ce"]
        sidecar = json.loads(Path(entry["sidecar"]).read_text(encoding="utf-8"))
        t1ce = drive_file(drive_rhuh, source["path"])
        if not t1ce.is_file():
            raise FileNotFoundError(f"{alias}: the processed post-op T1ce is not reachable on Drive")
        if file_sha256(t1ce) != source["file_sha256"] or source["file_sha256"] != sidecar["source_hashes"]["post"]["t1ce"]:
            raise ValueError(f"{alias}: the post-op T1ce differs from the manifest or the export")
        return sequences_in_frame(visit_files(t1ce), sidecar), sidecar

    bundle_p, bundle_sha = None, None
    if bundle_path is not None and Path(bundle_path).is_file():
        from .text3d_gpu_data import load_bundle

        bundle_copy = local_copies({"bundle": Path(bundle_path)}, local_root / "_bundle_read_only")["bundle"]
        bundle = load_bundle(bundle_copy)
        if bundle.sha256 != parent["bundle"]["sha256"]:
            raise ValueError("The soft cavity bundle differs from the registered SHA-256")
        by_sha = {source["npz_sha256"]: alias for alias, source in bundle.metadata["source_exports"].items()}
        to_bundle = {}
        for alias, entry in private_paths.items():
            if cases[alias]["role"] == "train":
                if exports[entry["patient"]] not in by_sha:
                    raise ValueError(f"{alias}: K1's bundle holds no soft cavity for this export")
                to_bundle[alias] = by_sha[exports[entry["patient"]]]
        bundle_sha = bundle.sha256
        bundle_p = lambda alias: bundle.p(to_bundle[alias])  # the bundle's own hash checks run on access
    else:
        say("The soft cavity bundle is not available: D2 is BLOCKED (D3 needs no soft cavity and runs fully)")

    e4 = find_e4(api, base, cfg, local_root, inventory, expect)
    say("E4 (D4): " + ("record found; the weights are fetched in phase D4" if e4["status"] == "FOUND"
                       else f"BLOCKED ({e4['why']})"))
    drive = DriveRun.open(api, base, (*cfg["output"]["drive_run"], run_tag), local_root / run_tag,
                          expect_in_base=expect, create=not resume, inventory=inventory)
    access = drive.preflight()  # a real write, update, read and removal on Drive before any GPU time
    say("Drive free GiB: " + ("unknown" if access.get("free_gib") is None else f"{access['free_gib']:.1f}"))
    parents = {"k1_record_sha256": parent["k1"]["record_sha256"], "k1_weights_sha256": parent["k1"]["weights_sha256"],
               "lumiere_split_sha256": lumiere_split_sha, "r2_manifest_sha256": parent["r2"]["manifest_sha256"],
               "r2_identity_sha256": parent["r2"]["identity_sha256"], "bundle_sha256": bundle_sha,
               "split_canonical_sha256": parent["split"]["canonical_sha256"],
               "e4": {k: e4.get(k) for k in ("status", "sha256", "record_sha256", "why")}}
    representation = frozen["EXP-2026-001"]["representation"]
    hardware = R.gpu_information()
    text_config = text_config_for(frozen["EXP-2026-001"]["text"], frozen["EXP-2026-010"]["text_class_names"])
    state = new_state(cfg=cfg, frozen=frozen, run_tag=run_tag, output=local_root / run_tag, drive=drive, repo=repo,
                      labels=labels, load_arrays=load_arrays, cases=cases, load_export=load_export, r2=r2,
                      parents=parents, grid={"crop_mm": representation["crop_mm"], "out_px": representation["out_px"]},
                      text_config=text_config, post_sequences=post_sequences, bundle_p=bundle_p, e4=e4, resume=resume,
                      say=say, hardware=hardware)
    if load_models:
        state.models, state.text_config = R.load_k1(state, weights, k1_record)
        total = hardware.get("total_gib") or 0.0
        state.batch = cfg["batch"]["large"] if total >= cfg["batch"]["large_gpu_gib"] else cfg["batch"]["small"]
        say(f"Models ready on {hardware.get('device')} ({total:.0f} GiB): starting batch {state.batch} slices")
    return state


# ------------------------------------------------------------------------------------------------- phases ----

def run_phase(state, phase):
    """Notebook helper: run one phase unless the run is blocked; a failure is recorded with its traceback. A failure
    of G, V or P (what every test needs) blocks the run; one of D0-D4 reads BLOCKED for that test only (statuses per
    endpoint, C19-R2-02). A resumed session retries a failed phase."""
    functions = {"G": phase_g, "V": phase_v, "P": phase_p, "D0": phase_d0, "D1": phase_d1, "D2": phase_d2,
                 "D3": phase_d3, "D4": phase_d4}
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
        if phase in BLOCKING_PHASES:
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


def _require(state, phase, *locks):
    if state.models is None:
        raise RuntimeError("Models are not loaded: prepare(..., load_models=True) first")
    if not R._complete(state, "lock", "geometry") or "lock" not in state.cache:
        raise RuntimeError(f"Phase G is not locked in this session: run it before {phase}")
    for lock in locks:
        if not R._complete(state, "lock", lock):
            raise RuntimeError(f"The {lock} lock is missing: run its phase before {phase}")


# ---------------------------------------------------------------------------------------------- phase G ----

def v_case(state, label):
    """r2's locked masks and record of V1-V7, the rebuilt inputs and the checks against r2: ``(case, problems)``."""
    from .cavity_test import test_inputs

    masks, record = r2_geometry(state, label)
    arrays = state.load_arrays(label)
    rank = sorted(state.labels).index(label)
    inputs = test_inputs(arrays, state.frozen["EXP-2026-010"]["test"], state.frozen["EXP-2026-008_d2"], rank)
    problems = []
    if record["cohort"] != state.labels[label][0] or int(record["rank"]) != rank:
        problems.append(f"{label}: cohort or rank differs from r2's")
    if int(inputs["slab_start"]) != int(record["slab_start"]) or int(inputs["slices"]) != int(record["slices"]):
        problems.append(f"{label}: the slab differs from r2's")
    level = max(abs(float(inputs["level"][k]) - float(record["level"][k])) for k in ("mu", "brain", "value"))
    if level > state.cfg["parity"]["level_max_abs_raw"]:
        problems.append(f"{label}: the level differs from r2's by {level:.2e}")
    no3 = D.control_mask(masks["mask_T"])
    pieces = np.asarray(masks["mask_T"]) == D.RET_ID
    entry = {"r2_arrays_sha256": state.r2["geometry"]["cases"][label]["arrays_sha256"],
             "r2_record_sha256": state.r2["geometry"]["cases"][label]["record_sha256"],
             "slab_start": int(record["slab_start"]), "slices": int(record["slices"]), "level_max_abs_raw": level,
             "no3_sha256": R._tensor_sha(no3), "piece_voxels": int(pieces.sum()),
             "C_is_ID1_on_every_piece_voxel": bool((np.asarray(masks["mask_C"])[pieces] == D.CAVITY_ID).all())}
    prompts = FR.case_prompts(state, inputs, record)
    latent_hw = (state.grid["out_px"] // 8,) * 2
    noise = {str(s): noise_sha(s, record["slices"], latent_hw) for s in state.cfg["seeds"]}
    pi = label in state.cfg["cases_pi"]
    arms = (("T", state.cfg["seeds"]), ("C", state.cfg["seeds"])) if pi else (("C", [SEED_D3]),)
    for arm, seeds in arms:
        kind = "pieces" if arm == "T" else "skeleton"
        for seed in seeds:
            unit = r2_unit(state, arm, label, seed)
            if unit["noise_raw_sha256"] != noise[str(seed)]:
                problems.append(f"{label}: the noise of seed {seed} differs from r2's {arm}")
            if unit["prompts"] != prompts[kind]:
                problems.append(f"{label}: {arm}'s prompts differ from r2's (seed {seed})")
    entry.update(noise_sha256=noise, prompts_sha256=R._json_sha(prompts))
    case = {"masks": {**masks, "mask_no3": no3}, "record": record, "inputs": inputs, "prompts": prompts}
    return case, entry, problems


def sampler_inputs_v(case, region="C"):
    """``SlabSampler`` inputs of a V case: r2's (PRE as the source, U_C, masks C, E, T) plus M_no3."""
    inputs = F.sampler_inputs(case["inputs"], case["masks"], case["record"], region)
    inputs["masks"] = {**inputs["masks"], "no3": case["masks"]["mask_no3"]}
    return inputs


def rhuh_sets(state, arrays_of):
    """The D2, D3 and D4 case and slice sets from the exports (CPU): ``(sets, problems)``."""
    cfg, sets, problems = state.cfg, {"d2": {}, "d3_non_ret": {}, "d4": {}}, []
    for alias in sorted(state.cases):
        arrays, case = arrays_of(alias), state.cases[alias]
        has_ret = bool((np.asarray(arrays["label"]) == D.RET_ID).any())
        info = {"role": case["role"], "accepted": case["accepted"], "v_label": case["v_label"]}
        if has_ret:
            slices, areas = D.slice_list("ret", arrays["label"], cfg["d2"]["slices"])
            sets["d2"][alias] = {**info, "slices": slices, "areas": areas}
        if case["role"] == "val":
            if not has_ret:
                slices, areas = D.slice_list("core", arrays["pre_label"], cfg["d3"]["slices"])
                sets["d3_non_ret"][alias] = {**info, "slices": slices, "areas": areas}
            slices, areas = D.slice_list("pre_ret", arrays["pre_label"], cfg["d4"]["slices"])
            sets["d4"][alias] = {**info, "slices": slices, "areas": areas}
    counts = {"train_ret": sum(v["role"] == "train" for v in sets["d2"].values()),
              "val_ret": sum(v["role"] == "val" for v in sets["d2"].values()),
              "val_non_ret": len(sets["d3_non_ret"]), "val": len(sets["d4"])}
    expected = {"train_ret": cfg["d2"]["train_cases"], "val_ret": cfg["d2"]["dev_cases"],
                "val_non_ret": cfg["d3"]["non_ret_cases"], "val": cfg["d4"]["cases"]}
    problems += [f"{name}: {counts[name]} cases, the card names {expected[name]}" for name in expected
                 if counts[name] != expected[name]]
    for group in ("d2", "d3_non_ret"):
        problems += [f"{alias}: {len(v['slices'])} slices for {group}" for alias, v in sets[group].items()
                     if len(v["slices"]) != cfg["d2"]["slices"]]
    sets["counts"] = counts
    return sets, problems


def soft_cavity(state, alias):
    """``(p [Z, Y, X], NA reason)`` of a case by K1's own path (``cavity_targets.frame_target``; CPU)."""
    from .cavity_targets import frame_target
    from .core_signal import reproduces_export

    sequences, sidecar = state.post_sequences(alias)
    arrays = state.load_export(alias)
    difference, same = reproduces_export(sequences, arrays, sidecar)
    if difference > state.cfg["soft_cavity"]["export_max_abs"] or not same:
        return None, f"the moved T1ce does not reproduce the export (max {difference:.2e})"
    p, _, reason = frame_target(sequences, arrays, state.frozen["EXP-2026-001"]["evaluation"],
                                state.frozen["EXP-2026-010"]["cavity_target"])
    return p, reason


def soft_cavity_parity(state):
    """K1's path recomputed on the 24 training cases against K1's bundle (|delta p| max <= 1e-6), then the
    validation rET cases' p. Returns ``(record, {alias: p})``; a failed parity blocks the dev part."""
    rule = state.cfg["soft_cavity"]
    train = sorted(a for a, c in state.cases.items() if c["role"] == "train")
    record = {"cases": len(train), "max_abs_p": None, "na": [], "differ": [], "pass": False}
    if state.bundle_p is None:
        record["why"] = "no bundle"
        return record, {}
    if state.post_sequences is None or len(train) != rule["train_cases"]:
        record["why"] = "the post-op sequences or the training roster are not available"
        return record, {}
    worst = 0.0
    for alias in train:
        try:
            p, reason = soft_cavity(state, alias)
        except Exception as error:  # noqa: BLE001 - a missing file fails the parity, never the run
            p, reason = None, f"{type(error).__name__}: {str(error)[:120]}"
        if p is None or reason:
            record["na"].append({"case": alias, "why": reason})
            continue
        reference = state.bundle_p(alias)
        if p.shape != reference.shape:
            record["differ"].append({"case": alias, "why": "shape"})
            continue
        difference = float(np.abs(p.astype(np.float64) - reference.astype(np.float64)).max())
        worst = max(worst, difference)
        if difference > rule["parity_max_abs_p"]:
            record["differ"].append({"case": alias, "max_abs_p": difference})
        state.say(f"  G soft cavity {alias}: |delta p| max {difference:.1e}")
    record["max_abs_p"] = worst
    record["pass"] = not record["na"] and not record["differ"]
    if not record["pass"]:
        record["why"] = "K1's path does not reproduce the bundle on every training case"
        return record, {}
    values = {}
    for alias in sorted(a for a, c in state.cases.items() if c["role"] == "val"):
        if not (np.asarray(state.load_export(alias)["label"]) == D.RET_ID).any():
            continue
        p, reason = soft_cavity(state, alias)
        if p is None or reason:
            record.setdefault("val_na", []).append({"case": alias, "why": reason})
            continue
        values[alias] = p
    return record, values


def spec_problems(cfg, frozen017):
    """The slab arms must be r2's: T_w1 and D1 run r2's arm T, C_rep runs r2's arm C, T_np is arm T with C's
    prompts; r2 ran both with uncorrelated noise (rho 0) on region C."""
    t, c = F.sampler_spec(frozen017, "T"), F.sampler_spec(frozen017, "C")
    problems = []
    if dict(cfg["d1"]["spec"]) != t:
        problems.append("D1's spec differs from r2's arm T")
    if dict(cfg["parity"]["c_spec"]) != c:
        problems.append("C_rep's spec differs from r2's arm C")
    if dict(cfg["d0"]["spec"]) != {**t, "scenario": c["scenario"]}:
        problems.append("T_np's spec is not arm T with C's prompts")
    for arm in ("T", "C"):
        if frozen017["arms"][arm]["noise_rho"] != 0.0 or frozen017["arms"][arm]["region"] != "C":
            problems.append(f"r2's arm {arm} ran with other noise or another region")
    return problems


def phase_g(state):
    """Bind and rebuild every input, check it against r2 and the frozen hashes, lock it before any GPU output.
    A resumed session rebuilds the cheap inputs, checks them against the lock and reuses the locked soft cavity."""
    cfg = state.cfg
    locked = R._complete(state, "lock", "geometry")
    lock = json.loads(R._local(state, "geometry.json").read_text(encoding="utf-8")) if locked else None
    problems = []
    calibration = state.frozen["EXP-2026-011"]["session0"]["calibration"]
    if (calibration["private_record_sha256"] != cfg["parent"]["calibration"]["canonical_sha256"]
            or calibration["delta"] != D.delta(cfg)):
        problems.append("delta or the calibration record differs from EXP-2026-011's")
    problems += spec_problems(cfg, state.frozen["EXP-2026-017"])
    v_entries, state.cache["v"] = {}, {}
    for label in sorted(state.labels):
        case, entry, found = v_case(state, label)
        problems += found
        state.cache["v"][label] = case
        v_entries[label] = entry
        state.say(f"G {label}: slab and level as r2; noise and prompts checked; M_no3 has {entry['piece_voxels']} "
                  f"fewer ID-3 voxels than T; C carries ID 1 on every piece voxel: "
                  f"{entry['C_is_ID1_on_every_piece_voxel']}")
    sets, found = rhuh_sets(state, state.load_export)
    problems += found
    if problems:
        raise ValueError("Phase G: " + "; ".join(problems))
    if lock is not None:
        stored = {key: lock[key] for key in ("v_cases", "sets")}
        if stored != {"v_cases": v_entries, "sets": sets}:
            raise ValueError("Phase G: the rebuilt inputs differ from the lock")
        state.cache["lock"] = lock
        state.cache["p"] = _locked_p(state, lock)
        state.say("G: every input rebuilt equal to the lock")
        return lock
    parents = _parent_metrics(state)
    files = [R._write_json(state, "parents/r2_units.json", parents)]
    record, values = soft_cavity_parity(state)
    p_files = {}
    for alias, p in values.items():
        sel = sets["d2"][alias]["slices"]
        relative = f"inputs/{alias}_soft_cavity.npz"
        path = state.output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez_compressed(stream, p=np.asarray(p, np.float32)[sel])
        files.append(path)
        p_files[alias] = {"file": relative, "sha256": file_sha256(path)}
    dev = sorted(a for a, v in sets["d2"].items() if v["role"] == "val")
    dev_blocked = not record["pass"] or any(a not in p_files for a in dev)
    train_p = {}
    if state.bundle_p is not None:
        for alias, v in sets["d2"].items():
            if v["role"] == "train":
                train_p[alias] = R._tensor_sha(np.asarray(state.bundle_p(alias), np.float32)[v["slices"]])
    lock = {"v_cases": v_entries, "sets": sets,
            "soft_cavity": {"parity": record, "dev_blocked": dev_blocked, "val_files": p_files,
                            "train_bundle_sha256": train_p, "bundle": state.bundle_p is not None,
                            "why": None if not dev_blocked else (record.get("why") or "a validation case has no p")},
            "parents_sha256": R._json_sha(parents),
            "code_sha256": state.identity["code_sha256"]["rhuh_synthesis/ret_diagnosis_run.py"],
            "note": "locked before any GPU output; aliases only"}
    path = R._write_json(state, "geometry.json", lock)
    R._done(state, "lock", "geometry", "geometry.json", "LOCKED")
    R._publish(state, [*files, path])
    state.cache["lock"] = lock
    state.cache["p"] = _locked_p(state, lock)
    state.say(f"G: locked; D2 cases {sorted(sets['d2'])}; soft cavity parity "
              f"{'PASS' if record['pass'] else 'FAIL'} (max {record['max_abs_p']}); D2's dev part "
              f"{'BLOCKED' if dev_blocked else 'runs'}; D3 runs on every case")
    return lock


def _parent_metrics(state):
    """r2's T and C unit records that the readings compare with (metrics, stack and noise hashes), copied once."""
    out = {}
    for label in sorted(state.labels):
        pi = label in state.cfg["cases_pi"]
        arms = (("T", state.cfg["seeds"]), ("C", state.cfg["seeds"])) if pi else (("C", [SEED_D3]),)
        for arm, seeds in arms:
            for seed in seeds:
                unit = r2_unit(state, arm, label, seed)
                out.setdefault(label, {}).setdefault(arm, {})[str(seed)] = {
                    "metrics": unit["metrics"], "stack": unit["stack"], "stack_sha256": unit["stack_sha256"],
                    "noise_raw_sha256": unit["noise_raw_sha256"]}
    return out


def _locked_p(state, lock):
    """The soft cavity of every D2 case on its selected slices: the bundle's (training) or the locked file (dev)."""
    out, sets = {}, lock["sets"]["d2"]
    for alias, entry in sets.items():
        if entry["role"] == "train" and state.bundle_p is not None:
            p = np.asarray(state.bundle_p(alias), np.float32)[entry["slices"]]
            if R._tensor_sha(p) != lock["soft_cavity"]["train_bundle_sha256"][alias]:
                raise ValueError(f"{alias}: the bundle's soft cavity differs from the lock")
            out[alias] = p
        elif alias in lock["soft_cavity"]["val_files"]:
            entry_file = lock["soft_cavity"]["val_files"][alias]
            path = R._local(state, entry_file["file"])
            if file_sha256(path) != entry_file["sha256"]:
                raise ValueError(f"{alias}: the locked soft cavity file differs from the lock")
            with np.load(path) as data:
                out[alias] = data["p"]
    return out


# ------------------------------------------------------------------------------------- D2 / D3 / D4 contexts ----

def _crop(state, arrays):
    from .representation import make_crop_map

    return make_crop_map(arrays["pre_foreground"], crop_mm=state.grid["crop_mm"], out_px=state.grid["out_px"])


def d2_context(state, alias):
    """A D2 case on its selected slices (CPU): sampler inputs, the soft cavity on the grid, readout regions."""
    from .cavity_targets import grid_target
    from .controls import frame_spacing
    from .representation import crop_forward
    from .text import slice_classes
    from .training import CAVITY_PROMPT_THRESHOLD

    cfg, entry = state.cfg, state.cache["lock"]["sets"]["d2"][alias]
    arrays = state.load_export(alias)
    sel = list(entry["slices"])
    spacing = frame_spacing(arrays["frame_affine"])
    label = np.asarray(arrays["label"])
    if (label == D.CAVITY_ID).any():
        raise ValueError(f"{alias}: the post-op label uses ID 1, which is K1's soft cavity")
    valid = D.post_valid(arrays)
    u_r = D.ret_region(label, valid, spacing, cfg["d2"]["dilate_mm"])
    rim = D.rim_region(label, valid, spacing, *cfg["d2"]["rim_mm"])
    crop = _crop(state, arrays)
    r_label = label[sel].astype(np.uint8)
    grid_r = crop_forward(r_label, crop).astype(np.uint8)
    p = state.cache["p"].get(alias)
    p_grid = None if p is None else grid_target(p, crop, grid_r)
    prompt_labels = grid_r if p_grid is None else np.where(p_grid >= CAVITY_PROMPT_THRESHOLD, D.CAVITY_ID, grid_r)
    ids = [slice_classes(s) for s in prompt_labels]
    covered = np.asarray(crop["covered_yx"], bool)[None]
    inputs = {"slab_start": 0, "slices": len(sel), "images": {"post": np.asarray(arrays["post_image"])[sel]},
              "masks": {"R": r_label, "N": D.without_ret(r_label)}, "image_region": u_r[sel],
              "mask_region": u_r[sel], "scenario_ids": {"real": ids}}
    sub = {"pre_image": np.asarray(arrays["pre_image"])[sel], "pre_label": np.asarray(arrays["pre_label"])[sel],
           "pre_foreground": arrays["pre_foreground"]}
    return {"inputs": inputs, "arrays": sub, "p_grid": p_grid, "grid_r": grid_r, "levels": D.levels_post(arrays),
            "lesion": (label[sel] == D.RET_ID) & valid[sel] & covered, "rim": rim[sel] & covered,
            "valid": valid[sel] & covered, "slices": sel, "voxel_ml": float(np.prod(spacing)) / 1000.0,
            "truth": label[sel], "u_r_voxels": int(u_r[sel].sum())}


def d2_sampler(state, alias, context):
    """The D2 sampler with R and N encoded with the soft cavity (``residual_test.soft_mask_latents``)."""
    from .residual_test import soft_mask_latents

    sampler = make_sampler(state, context["arrays"], context["inputs"])
    if not np.array_equal(sampler.grid["masks"]["R"], context["grid_r"]):
        raise ValueError(f"{alias}: the sampler's grid label differs from the context's")
    if context["p_grid"] is None:
        raise ValueError(f"{alias}: no soft cavity (D2 is BLOCKED for this case)")
    vae = state.models["vae"]
    for name in ("R", "N"):
        sampler.mask_sources[name] = soft_mask_latents(vae, sampler.grid["masks"][name], context["p_grid"],
                                                       batch=state.batch)
    return sampler


def d4_context(state, alias):
    """A D4 case on its pre-op slices: E4's rows (ID 1 -> 0, z_pre = m_pre = 0, pre-op prompts), U_pre."""
    from .controls import frame_spacing
    from .e4_rows import mapped_pre_label
    from .representation import crop_forward
    from .text import slice_classes

    cfg, entry = state.cfg, state.cache["lock"]["sets"]["d4"][alias]
    arrays = state.load_export(alias)
    sel = list(entry["slices"])
    spacing = frame_spacing(arrays["frame_affine"])
    pre_label, foreground = np.asarray(arrays["pre_label"]), np.asarray(arrays["pre_foreground"], bool)
    r_pre = mapped_pre_label(pre_label)[sel].astype(np.uint8)
    u_pre = D.dilated(pre_label == D.RET_ID, spacing, cfg["d4"]["dilate_mm"]) & foreground
    crop = _crop(state, arrays)
    ids = [slice_classes(s) for s in crop_forward(r_pre, crop).astype(np.uint8)]
    covered = np.asarray(crop["covered_yx"], bool)[None]
    inputs = {"slab_start": 0, "slices": len(sel), "images": {"pre": np.asarray(arrays["pre_image"])[sel]},
              "masks": {"Rpre": r_pre, "Npre": D.without_ret(r_pre)}, "image_region": u_pre[sel],
              "mask_region": u_pre[sel], "scenario_ids": {"pre": ids}}
    sub = {"pre_image": np.asarray(arrays["pre_image"])[sel], "pre_label": pre_label[sel],
           "pre_foreground": arrays["pre_foreground"]}
    return {"inputs": inputs, "arrays": sub, "levels": D.levels_pre(arrays), "slices": sel,
            "lesion": (pre_label[sel] == D.RET_ID) & foreground[sel] & covered, "valid": foreground[sel] & covered}


def read_context(state, kind, case):
    """A D3 input: ``ret`` (a D2 case's real slices), ``non_ret`` (a validation case without rET) or ``gen_C`` (r2's
    C image, seed 11, of V1-V7), with the case's own PRE channels."""
    lock = state.cache["lock"]
    if kind == "gen_C":
        v = state.cache["v"][case]
        record = v["record"]
        image = np.nan_to_num(r2_stack(state, "C", case, SEED_D3), nan=0.0)
        n = int(record["slices"])
        whole = np.ones((n, *image.shape[1:]), bool)
        inputs = {"slab_start": int(record["slab_start"]), "slices": n, "images": {"src": image},
                  "masks": {"ref": np.asarray(v["masks"]["mask_C"], np.uint8)},
                  "image_region": whole, "mask_region": whole, "scenario_ids": {"empty": [()] * n}}
        return {"inputs": inputs, "arrays": state.load_arrays(case), "masks": v["masks"], "record": record}
    group = "d2" if kind == "ret" else "d3_non_ret"
    sel = list(lock["sets"][group][case]["slices"])
    arrays = state.load_export(case)
    whole = np.ones((len(sel), *np.asarray(arrays["label"]).shape[1:]), bool)
    inputs = {"slab_start": 0, "slices": len(sel), "images": {"src": np.asarray(arrays["post_image"])[sel]},
              "masks": {"ref": np.asarray(arrays["label"])[sel].astype(np.uint8)}, "image_region": whole,
              "mask_region": whole, "scenario_ids": {"empty": [()] * len(sel)}}
    sub = {"pre_image": np.asarray(arrays["pre_image"])[sel], "pre_label": np.asarray(arrays["pre_label"])[sel],
           "pre_foreground": arrays["pre_foreground"]}
    crop = _crop(state, arrays)
    covered = np.asarray(crop["covered_yx"], bool)[None]
    valid = D.post_valid(arrays)[sel] & covered
    p = state.cache.get("p", {}).get(case)
    return {"inputs": inputs, "arrays": sub, "truth": np.asarray(arrays["label"])[sel], "valid": valid,
            "covered": np.broadcast_to(covered, valid.shape), "p": p, "slices": sel,
            "voxel_ml": _voxel_ml(arrays)}


def _voxel_ml(arrays):
    from .controls import frame_spacing

    return float(np.prod(frame_spacing(arrays["frame_affine"]))) / 1000.0


# ---------------------------------------------------------------------------------------------- phase V ----

def phase_v(state):
    """Per D2 case: R and N through K1's codec (the card's rule) and the real image's VAE round trip; the lock of the
    D2 denominators, decided before any sampling. The dev part is not run when phase G blocked it."""
    from .residual_test import decoded_masks

    _require(state, "V")
    if R._complete(state, "lock", "vae"):
        return json.loads(R._local(state, "vae.json").read_text(encoding="utf-8"))
    lock, cfg = state.cache["lock"], state.cfg
    blocked_dev = lock["soft_cavity"]["dev_blocked"]
    cases = {}
    for alias, entry in sorted(lock["sets"]["d2"].items()):
        if entry["role"] == "val" and blocked_dev:
            continue
        if not lock["soft_cavity"]["bundle"]:
            continue
        if R._complete(state, "vae", alias):
            cases[alias] = json.loads(R._local(state, state.completed[("vae", alias)]["path"]).read_text(encoding="utf-8"))
            continue
        context = d2_context(state, alias)
        sampler = d2_sampler(state, alias, context)
        m = state.models
        decoded = {name: FR.decode_masks(m["vae"], sampler.mask_sources[name], m["codec"], state.batch)
                   for name in ("R", "N")}
        check = D.codec_check(sampler.grid["masks"]["R"], decoded["R"], decoded["N"], cfg)
        raw = decoded_masks(m["vae"], sampler.mask_sources["R"], batch=state.batch)
        p = context["p_grid"]
        unit = np.clip(raw[:, 0] / 2.0 + 0.5, 0.0, 1.0)
        check["R_id1_mae"] = None if not (p > 0).any() else float(np.abs(unit[p > 0] - p[p > 0]).mean())
        round_trip = sampler.round_trip["post"]
        relative = f"references/{alias}_post_round_trip.npz"
        save_stack(state.output / relative, np.where(np.isfinite(round_trip), np.clip(round_trip, 0, 1), np.nan),
                   np.zeros(round_trip.shape, np.uint8))
        readouts = D.slice_readouts(D.to_f(round_trip, context["levels"]), context["lesion"], context["rim"])
        entry_v = {"case": alias, "role": entry["role"], "accepted": entry["accepted"], "check": check,
                   "round_trip": {"file": relative, "sha256": file_sha256(state.output / relative),
                                  "readouts": readouts, "m_rt": D._pooled_median([s["m"] for s in readouts]),
                                  "k_rt": D._pooled_median([s["k"] for s in readouts])},
                   "levels": list(context["levels"]), "u_r_voxels": context["u_r_voxels"],
                   "rim_voxels": int(np.asarray(context["rim"], bool).sum()),
                   "rim_voxels_by_slice": [int(z.sum()) for z in np.asarray(context["rim"], bool)],
                   "lesion_voxels": int(np.asarray(context["lesion"], bool).sum()),
                   "u_r_cells": int(sampler.support["image_region"].sum()),
                   "prompts": [list(p) for p in sampler.prompts["real"]], "tags": list(D.TAGS)}
        path = R._write_json(state, f"vae/{alias}_session{state.session}.json", entry_v)
        R._done(state, "vae", alias, R._rel(state, path), "COMPLETE")
        R._publish(state, [state.output / relative, path])
        cases[alias] = entry_v
        state.say(f"V {alias} ({entry['role']}): ID-3 Dice of R {_short(check['R_id3_dice'])}, N's spurious share "
                  f"{_short(check['N_spurious_share'])}: {'pass' if check['pass'] else 'NA for D2'}")
    groups = {}
    for role in ("train", "val"):
        attempted = sorted(a for a, v in cases.items() if v["role"] == role)
        passed = [a for a in attempted if cases[a]["check"]["pass"]]
        groups[role] = D.denominators(attempted, passed, [a for a in attempted if a not in passed])
    scheduler = state.models["scheduler"]
    signal = {str(t): float(math.sqrt(float(scheduler.alphas_cumprod[int(t)]))) for t in cfg["d2"]["t_starts"]}
    vae_lock = {"cases": {a: {"pass": v["check"]["pass"], "role": v["role"], "record_sha256": R._json_sha(v)}
                          for a, v in sorted(cases.items())},
                "denominators": groups, "dev_blocked": blocked_dev, "bundle": lock["soft_cavity"]["bundle"],
                "signal_remaining": signal, "rule": cfg["vae"]["rule"],
                "note": "input-locked denominators, decided before any sampling"}
    path = R._write_json(state, "vae.json", vae_lock)
    R._done(state, "lock", "vae", "vae.json", "LOCKED")
    R._publish(state, [path])
    state.say(f"V lock: train {groups['train']['codec_pass']}/{groups['train']['attempted']} pass, dev "
              + ("BLOCKED" if blocked_dev else f"{groups['val']['codec_pass']}/{groups['val']['attempted']} pass"))
    return vae_lock


# ------------------------------------------------------------------------------------------- slab units ----

def slab_arms(cfg):
    """The slab arms of P, D0 and D1: ``{arm: (phase, spec, contrast weight or None for the plain path, the r2 arm
    it is scored as)}``. C_rep (r2's arm C regenerated) runs under PARITY_DRIFT only (C19-R2-01)."""
    out = {"T_w1": ("P", dict(cfg["d1"]["spec"]), 1.0, "T"), "C_rep": ("P", dict(cfg["parity"]["c_spec"]), None, "C"),
           "T_np": ("D0", dict(cfg["d0"]["spec"]), None, "T")}
    for w in sorted(cfg["d1"]["weights"]):
        out[f"T_w{int(w)}"] = ("D1", dict(cfg["d1"]["spec"]), float(w), "T")
    return out


def run_slab_unit(state, arm, label, seed, sampler, round_trip):
    """One slab unit of P, D0 or D1: sample, save the frame slab with its labels, read it back, score it (card 017's
    readouts as r2's arm T, or C for C_rep, on r2's masks and round trip), record and publish it."""
    import torch

    from .e_eval import _sample

    key = F.unit_key(arm, label, seed)
    case = state.cache["v"][label]
    masks, record = case["masks"], case["record"]
    phase, spec, weight, score_as = slab_arms(state.cfg)[arm]
    options = {} if weight is None else {"contrast": "no3", "weight": weight}
    m = state.models
    cuda = str(m["device"]).startswith("cuda") and torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result, batch = _sample(sampler, spec, seed, unet=m["unet"], scheduler=m["scheduler"],
                            starts=state.frozen["EXP-2026-008_d2"]["starts"],
                            num_inference_steps=m["num_inference_steps"], guidance_scale=m["guidance_scale"],
                            batch=state.batch, label=key, **options)
    seconds = time.perf_counter() - started
    peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else None
    _finite(result, key)
    if batch < state.batch:
        state.say(f"{key}: out of memory at batch {state.batch}; batch {batch} from now on (noise unchanged)")
        state.batch = batch
    frame, labels = sampler.to_frame_image(result["images"]), sampler.to_frame_labels(result["masks"])
    stack = R._unique(state, f"units/{arm}/{label}/s{seed}_session{state.session}.npz")
    save_stack(state.output / stack, frame, labels)
    images, decoded = load_stack(state.output / stack)
    valid = np.asarray(masks["valid"], bool)
    if not np.isfinite(images[valid]).all():
        raise FloatingPointError(f"{key}: a non-finite image value inside the valid voxels")
    metrics = F.unit_metrics(images, decoded, masks, record["level"], score_as, state.frozen["EXP-2026-017"],
                             spacing=record["spacing_zyx_mm"], round_trip=round_trip)
    footprint = np.asarray(masks["footprint_C"], bool) & valid
    metrics["saturated_share"] = D.saturated_share(images, footprint)
    if phase == "P":  # T_w1 against r2's T (the lock at seed 11), C_rep against r2's C (descriptive)
        old = r2_stack(state, score_as, label, seed)
        metrics["parity_p99_f"] = D.p99_abs(T.f_scale(images, record["level"]), T.f_scale(old, record["level"]),
                                            footprint)
    direct = float(np.median(frame[np.asarray(masks["core"], bool) & valid]))
    if abs(direct - metrics["core_median_raw"]) > state.frozen["EXP-2026-017"]["parity"]["readout_max_abs_raw"]:
        raise ValueError(f"{key}: the readout from the saved file differs from the generated slab")
    unit = {"key": key, "phase": phase, "arm": arm, "scored_as": score_as, "case": label,
            "cohort": record["cohort"], "seed": int(seed), "status": "COMPLETE", "spec": spec, "contrast": options,
            "device": state.hardware.get("device"),
            "batch": batch, "seconds": seconds, "peak_gib": peak, "cost": _cost(state.cfg, arm=arm),
            "stack": stack, "stack_sha256": file_sha256(state.output / stack),
            "noise_raw_sha256": R._tensor_sha(sampler.base_noise(seed)),
            "source_sha256": R._tensor_sha(sampler.sources[spec["image"]]),
            "mask_latent_sha256": R._tensor_sha(sampler.mask_sources[spec["mask"]]),
            "control_latent_sha256": R._tensor_sha(sampler.mask_sources["no3"]) if options else None,
            "support_cells": int(sampler.support["image_region"].sum()),
            "prompts": [list(p) for p in sampler.prompts[spec["scenario"]]],
            "label_provenance": "the scenario mask through K1's codec (a condition, not a label)",
            "direct_core_median_raw": direct, "metrics": metrics, "session": state.session, "tags": list(D.TAGS)}
    return _record_unit(state, key, stack, unit, seconds)


def _finite(result, key):
    import torch

    for name in ("image_latents", "mask_latents"):
        if not bool(torch.isfinite(result[name]).all()):
            raise FloatingPointError(f"{key}: non-finite {name}")


def _record_unit(state, key, relative, unit, seconds, extra=()):
    stem = relative[: -len(".npz")]
    path = R._write_json(state, f"{stem}.json", unit)
    R._done(state, "unit", key, f"{stem}.json", "COMPLETE")
    R._publish(state, [state.output / relative, *extra, path])
    state.timings.setdefault("units", []).append((seconds, unit["cost"]))
    state.say(f"  {key}: {seconds:.0f} s, batch {unit['batch']}" + _unit_line(unit))
    if len(state.timings["units"]) == 1:
        state.say(f"  projected time left: about {projected_hours(state):.1f} h (from this unit's time)")
    return unit


def _unit_line(unit):
    metrics = unit.get("metrics") or {}
    if "medians" in metrics:
        return (f"; median f over Kc_T {_short(metrics['medians'].get('Kc_T'))}, over the pieces "
                f"{_short(metrics['labels'].get('m_pi'))}")
    if "readouts" in unit:
        return f"; m over rET {_short(D._pooled_median([s['m'] for s in unit['readouts']]))}"
    return ""


def _slab_phase(state, phase, arms, seeds_of):
    """Every pending unit of ``arms`` for n_Pi, a sampler per case (with M_no3), r2's round trip as the reference."""
    for label in state.cfg["cases_pi"]:
        pending = [(arm, s) for arm in arms for s in seeds_of(arm)
                   if not R._complete(state, "unit", F.unit_key(arm, label, s))]
        if not pending:
            continue
        case = state.cache["v"][label]
        sampler = make_sampler(state, state.load_arrays(label), sampler_inputs_v(case))
        FR._check_cells(sampler, case["record"], "C", label)
        round_trip = load_stack(state.r2["fetch"](f"references/{label}_round_trip.npz"))[0]
        for arm, seed in pending:
            try:
                run_slab_unit(state, arm, label, seed, sampler, round_trip)
            except Exception as error:  # noqa: BLE001 - recorded; the unit's branch reads BLOCKED
                FR._unit_failure(state, F.unit_key(arm, label, seed), error)
        if phase == "P" and label not in state.cache.setdefault("pre_round_trip", {}):
            new = sampler.round_trip["copy"]
            state.cache["pre_round_trip"][label] = F.round_trip_parity(new, round_trip, case["masks"],
                                                                       case["record"]["level"])


# ------------------------------------------------------------------------------------------------ phase P ----

def phase_p(state):
    """T_w1 (the new path at w = 1) at seed 11 against r2's T: the parity lock. Under PARITY_DRIFT (C19-R2-01) the
    session then regenerates T_w1 and C (C_rep) for the 5 cases at every seed, on the parity lock's device, before D0
    and D1 are scored: they compare with these units only."""
    _require(state, "P", "vae")
    cfg, first = state.cfg, cfg_seed(state)
    if not R._complete(state, "lock", "parity"):
        _slab_phase(state, "P", ["T_w1"], lambda arm: [first])
        values, devices = {}, set()
        for label in cfg["cases_pi"]:
            key = F.unit_key("T_w1", label, first)
            if R._complete(state, "unit", key):
                unit = R._unit_record(state, key)
                values[label] = unit["metrics"].get("parity_p99_f")
                devices.add(unit.get("device"))
            else:
                values[label] = None
        decision = D.parity_decision(values, cfg)
        decision["devices"] = sorted(str(d) for d in devices)
        decision["device"] = next(iter(devices)) if len(devices) == 1 else None
        if decision["device"] is None and decision["status"] != "BLOCKED":
            decision.update(status="BLOCKED", why="the parity units ran on more than one device")
        decision["pre_round_trip_p99_f"] = state.cache.get("pre_round_trip", {})
        if decision["status"] == "PARITY_DRIFT":
            decision["drift_units"] = [F.unit_key(arm, v, s) for arm in cfg["parity"]["drift_arms"]
                                       for v in cfg["cases_pi"] for s in cfg["seeds"]
                                       if not (arm == "T_w1" and s == first)]
        path = R._write_json(state, "parity.json", decision)
        R._done(state, "lock", "parity", "parity.json", "LOCKED")
        R._publish(state, [path])
        state.say(f"P: {decision['status']} (largest P99 |delta f| {_short(decision['max_p99_f'])})"
                  + (f"; {len(decision['drift_units'])} more units (T_w1 and C_rep at every seed) before D0 and D1"
                     if decision["status"] == "PARITY_DRIFT" else ""))
    decision = _parity(state)
    if decision["status"] == "PARITY_DRIFT" and _on_parity_device(state, "P (drift units)"):
        _slab_phase(state, "P", list(cfg["parity"]["drift_arms"]), lambda arm: cfg["seeds"])
    return decision


def _on_parity_device(state, phase):
    """P's drift units, D0 and D1 run on the device of the parity lock only: units of another device would never be
    paired with it (the summary would read D0 and D1 INCONCLUSIVE, MIXED_DEVICES)."""
    parity, here = _parity(state), state.hardware.get("device")
    if parity.get("device") is not None and here == parity["device"]:
        return True
    state.say(f"{phase}: not run in this session: it runs on {here}, the parity lock on {parity.get('devices')}. "
              "Resume on the parity lock's device")
    return False


def cfg_seed(state):
    return int(state.cfg["parity"]["seed"])


def _parity(state):
    if not R._complete(state, "lock", "parity"):
        raise RuntimeError("Phase P's parity lock is missing: run P first")
    return json.loads(R._local(state, "parity.json").read_text(encoding="utf-8"))


def _slab_ready(state, phase):
    """D0 and D1 run after the parity lock, not under a BLOCKED parity, on the parity lock's device, and under
    PARITY_DRIFT after the drift units (their comparators) are complete."""
    _require(state, phase, "vae")
    parity = _parity(state)
    if parity["status"] == "BLOCKED":
        state.say(f"{phase}: BLOCKED by phase P's parity ({parity.get('why') or _short(parity['max_p99_f'])})")
        return False
    if not _on_parity_device(state, phase):
        return False
    if parity["status"] == "PARITY_DRIFT":
        states = [state.completed.get(("unit", key), {}).get("status") for key in parity["drift_units"]]
        if "FAILED" in states:
            state.say(f"{phase}: BLOCKED: a drift unit of phase P (a comparator) failed")
            return False
        pending = sum(s != "COMPLETE" for s in states)
        if pending:
            state.say(f"{phase}: waits for {pending} drift units of phase P (run P again first)")
            return False
    return True


def phase_d0(state):
    """T_np: mask T with C's prompts, 5 cases x 3 seeds (BLOCKED by a parity above the block threshold)."""
    if not _slab_ready(state, "D0"):
        return None
    return _slab_phase(state, "D0", ["T_np"], lambda arm: state.cfg["seeds"])


def phase_d1(state):
    """T_w4 and T_w12: the mask contrast guidance against M_no3, 5 cases x 3 seeds x 2 weights."""
    if not _slab_ready(state, "D1"):
        return None
    arms = [f"T_w{int(w)}" for w in sorted(state.cfg["d1"]["weights"])]
    return _slab_phase(state, "D1", arms, lambda arm: state.cfg["seeds"])


# ----------------------------------------------------------------------------------------------- phase D2 ----

def d2_key(mask, alias, t, seed):
    return f"D2_{mask}|{alias}|t{int(t)}|s{int(seed)}"


def d2_cases(state):
    """The D2 cases that sample: every case that passed phase V (dev ones only when the dev part runs)."""
    vae = json.loads(R._local(state, "vae.json").read_text(encoding="utf-8"))
    return sorted(a for a, v in vae["cases"].items() if v["pass"])


def phase_d2(state):
    """R and N from the real post-op slices noised to each start, seeds 11 and 22 (the codec-checked cases only)."""
    _require(state, "D2", "vae")
    cfg = state.cfg
    for alias in d2_cases(state):
        pending = [(mask, t, s) for t in cfg["d2"]["t_starts"] for s in cfg["d2"]["seeds"] for mask in ("R", "N")
                   if not R._complete(state, "unit", d2_key(mask, alias, t, s))]
        if not pending:
            continue
        context = d2_context(state, alias)
        sampler = d2_sampler(state, alias, context)
        for mask, t, seed in pending:
            try:
                run_d2_unit(state, alias, mask, t, seed, sampler, context)
            except Exception as error:  # noqa: BLE001 - recorded; D2 reads BLOCKED
                FR._unit_failure(state, d2_key(mask, alias, t, seed), error)


def run_d2_unit(state, alias, mask, t, seed, sampler, context):
    import torch

    from .e_eval import _sample

    key = d2_key(mask, alias, t, seed)
    spec = {"sampler": "localized", "image": "post", "t_start": int(t), "mask_stream": "fixed", "mask": mask,
            "scenario": "real"}
    m = state.models
    cuda = str(m["device"]).startswith("cuda") and torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result, batch = _sample(sampler, spec, seed, unet=m["unet"], scheduler=m["scheduler"],
                            starts=state.frozen["EXP-2026-008_d2"]["starts"],
                            num_inference_steps=m["num_inference_steps"], guidance_scale=m["guidance_scale"],
                            batch=state.batch, label=key)
    seconds = time.perf_counter() - started
    _finite(result, key)
    state.batch = min(state.batch, batch)
    frame, labels = sampler.to_frame_image(result["images"]), sampler.to_frame_labels(result["masks"])
    stack = R._unique(state, f"units/D2/{alias}/{mask}_t{int(t)}_s{seed}_session{state.session}.npz")
    save_stack(state.output / stack, frame, labels)
    images, _ = load_stack(state.output / stack)
    if not np.isfinite(images[context["valid"]]).all():
        raise FloatingPointError(f"{key}: a non-finite image value inside the valid voxels")
    readouts = D.slice_readouts(D.to_f(images, context["levels"]), context["lesion"], context["rim"])
    unit = {"key": key, "phase": "D2", "mask": mask, "case": alias, "t_start": int(t), "seed": int(seed),
            "status": "COMPLETE", "spec": spec, "batch": batch, "seconds": seconds, "cost": _cost(state.cfg, t=t),
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if cuda else None,
            "stack": stack, "stack_sha256": file_sha256(state.output / stack),
            "noise_raw_sha256": R._tensor_sha(sampler.base_noise(seed)),
            "source_sha256": R._tensor_sha(sampler.sources["post"]),
            "mask_latent_sha256": R._tensor_sha(sampler.mask_sources[mask]),
            "prompts": [list(p) for p in sampler.prompts["real"]], "readouts": readouts,
            "label_provenance": "the real label (expert ID 2 and ID 3, rule-derived soft cavity) as a fixed condition",
            "session": state.session, "tags": list(D.TAGS)}
    return _record_unit(state, key, stack, unit, seconds)


# ----------------------------------------------------------------------------------------------- phase D3 ----

def d3_key(kind, case):
    return f"D3|{kind}|{case}"


def d3_plan(state):
    """``[(kind, case)]``: the D2 rET cases, train and dev (D3 needs no soft cavity, C19-R2-02), the validation cases
    without rET, r2's C images."""
    lock = state.cache["lock"]
    plan = [("ret", a) for a in sorted(lock["sets"]["d2"])]
    plan += [("non_ret", a) for a in sorted(lock["sets"]["d3_non_ret"])]
    plan += [("gen_C", v) for v in sorted(state.labels)]
    return plan


def phase_d3(state):
    """The reading mode: the image fixed at q(image, 0, eps), the mask from noise, empty prompts, PRE channels kept.
    Once every unit has run, the index Track C reads (``d3/mask_latents_index.json``) is written."""
    _require(state, "D3", "vae")
    plan = d3_plan(state)
    for kind, case in plan:
        key = d3_key(kind, case)
        if R._complete(state, "unit", key):
            continue
        try:
            run_d3_unit(state, kind, case)
        except Exception as error:  # noqa: BLE001 - recorded; D3 reads BLOCKED
            FR._unit_failure(state, key, error)
    return write_d3_index(state, plan)


def write_d3_index(state, plan):
    """Track C's contract (``EXP-2026-019_trackC.json`` ``d3_latents``): ``{"files": [npz]}``, each npz with
    ``mask_latents`` [N, 4, 64, 64] (scaled, K1's grid) and ``reference_grid`` [N, 512, 512] uint8 (the real label,
    or r2's scenario mask C for ``gen_C``). Written once, when no D3 unit is left to run."""
    if R._complete(state, "lock", "d3_index"):
        return None
    states = {d3_key(k, c): state.completed.get(("unit", d3_key(k, c)), {}).get("status") for k, c in plan}
    if any(s not in ("COMPLETE", "FAILED") for s in states.values()):
        return None
    files = [R._unit_record(state, key)["file"] for key, s in states.items() if s == "COMPLETE"]
    index = {"files": files, "failed": sorted(k for k, s in states.items() if s == "FAILED"),
             "note": "labels read back by K1 are not an independent check of K1's own image-label pairs; "
                     "reference_grid is the real label (ret, non_ret) or r2's scenario mask C (gen_C)"}
    path = R._write_json(state, "d3/mask_latents_index.json", index)
    R._done(state, "lock", "d3_index", "d3/mask_latents_index.json", "LOCKED")
    R._publish(state, [path])
    return index


def run_d3_unit(state, kind, case):
    import torch

    from .e_eval import _sample, mask_channel_maps

    key = d3_key(kind, case)
    context = read_context(state, kind, case)
    sampler = make_sampler(state, context["arrays"], context["inputs"])
    spec = {"sampler": "localized", "image": "src", "t_start": None, "mask_stream": "free", "mask": None,
            "scenario": "empty"}
    m = state.models
    started = time.perf_counter()
    result, batch = _sample(sampler, spec, SEED_D3, unet=m["unet"], scheduler=m["scheduler"],
                            starts=state.frozen["EXP-2026-008_d2"]["starts"],
                            num_inference_steps=m["num_inference_steps"], guidance_scale=m["guidance_scale"],
                            batch=state.batch, label=key, reading=True)
    seconds = time.perf_counter() - started
    _finite(result, key)
    state.batch = min(state.batch, batch)
    if not torch.equal(result["image_latents"], sampler.sources["src"].float().cpu()):
        raise ValueError(f"{key}: the reading mode changed the image")
    labels = sampler.to_frame_labels(result["masks"])
    channels = {name: sampler.to_frame_image(mask_channel_maps(m["vae"], result["mask_latents"], channel_index=index))
                for name, index in (("ID1", 0), ("ID3", 2))}
    relative = R._unique(state, f"units/D3/{kind}/{case}_session{state.session}.npz")
    path = state.output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, labels=np.asarray(labels, np.uint8), mask_latents=result["mask_latents"].numpy(),
                            id1=channels["ID1"].astype(np.float16), id3=channels["ID3"].astype(np.float16),
                            reference_grid=np.asarray(sampler.grid["masks"]["ref"], np.uint8))
    with np.load(path) as data:
        read = data["labels"]
    readouts = read_metrics(kind, read, context)
    unit = {"key": key, "phase": "D3", "kind": kind, "case": case, "seed": SEED_D3, "status": "COMPLETE",
            "batch": batch, "seconds": seconds, "cost": _cost(state.cfg, slices=len(read)), "file": relative,
            "file_sha256": file_sha256(path), "noise_raw_sha256": R._tensor_sha(sampler.base_noise(SEED_D3)),
            "source_sha256": R._tensor_sha(sampler.sources["src"]), "prompts": ["", ""], "readouts": readouts,
            "label_provenance": "read by K1 itself: not an independent check of K1's pairs",
            "session": state.session, "tags": list(D.TAGS)}
    return _record_unit(state, key, relative, unit, seconds)


def read_metrics(kind, read, context):
    """D3's readouts of one input: pooled ID-3 Dice against the real label (``ret``), the read ID-3 ml per slice
    (``non_ret``), or the read ID 1 against r2's dark voxels f_C < 0.5 in the footprint of C (``gen_C``)."""
    read = np.asarray(read)
    if kind == "gen_C":
        masks, record = context["masks"], context["record"]
        image = context["inputs"]["images"]["src"]
        footprint = np.asarray(masks["footprint_C"], bool) & np.asarray(masks["valid"], bool)
        dark = (T.f_scale(image, record["level"]) < 0.5) & footprint
        return {"dice_id1_dark": D.pooled_dice((read == D.CAVITY_ID) & footprint, dark),
                "read_id3_ml": round(float((read == D.RET_ID).sum()) * float(np.prod(record["spacing_zyx_mm"])) / 1000.0, 6)}
    covered = np.asarray(context["covered"], bool)
    truth = np.asarray(context["truth"])
    if kind == "ret":
        out = {"dice_id3": D.pooled_dice((read == D.RET_ID) & covered, (truth == D.RET_ID) & covered),
               "read_id3_ml": D.spurious_ml(read, context["voxel_ml"], covered)}
        p = context.get("p")
        out["dice_id1_soft"] = (None if p is None else
                                D.pooled_dice((read == D.CAVITY_ID) & covered, (np.asarray(p) >= 0.5) & covered))
        return out
    return {"spurious_ml": D.spurious_ml(read, context["voxel_ml"], covered)}


# ----------------------------------------------------------------------------------------------- phase D4 ----

def d4_key(model, mask, alias, seed):
    return f"D4_{model}_{mask}|{alias}|s{int(seed)}"


def phase_d4(state):
    """K1 and K1+E4 on the validation cases' pre-op slices under E4's rows, from D2's main start (optional: BLOCKED
    without E4's weights or without D2's main start)."""
    _require(state, "D4", "vae")
    if state.e4.get("status") != "FOUND":
        state.say(f"D4: BLOCKED ({state.e4.get('why', 'E4 not found')})")
        return None
    t_main = main_start(state)
    if t_main is None:
        state.say("D4: waits for D2's main start (D2 at 601 incomplete or BLOCKED)")
        return None
    if state.extra_unet is None:
        state.extra_unet = load_e4(state)
    from .e4_rows import pre_op_text_config

    text_pre = pre_op_text_config(state.text_config, state.cfg["d4"]["organ_phrase"])
    for alias in sorted(state.cache["lock"]["sets"]["d4"]):
        if not state.cache["lock"]["sets"]["d4"][alias]["slices"]:
            continue
        pending = [(model, mask, s) for model in ("K1", "E4") for mask in ("Rpre", "Npre") for s in state.cfg["d4"]["seeds"]
                   if not R._complete(state, "unit", d4_key(model, mask, alias, s))]
        if not pending:
            continue
        context = d4_context(state, alias)
        sampler = make_sampler(state, context["arrays"], context["inputs"], text_config=text_pre, zero_conditions=True)
        for model, mask, seed in pending:
            try:
                run_d4_unit(state, model, mask, alias, seed, t_main, sampler, context)
            except Exception as error:  # noqa: BLE001 - recorded; D4 reads BLOCKED
                FR._unit_failure(state, d4_key(model, mask, alias, seed), error)
    return t_main


def load_e4(state):
    """K1+E4 in fp32: E4's weights fetched from its run folder, SHA-256 checked against E4's record and the card's
    prefix, loaded on the author checkpoint like K1."""
    from huggingface_hub import hf_hub_download

    from StableDiffusion.Our_UNet import UNet2DConditionModel

    from .overfit import load_trained_unet
    from .stage3 import load_reference_unet

    weights = state.e4["run"].fetch(state.e4["file"])
    if file_sha256(weights) != state.e4["sha256"]:
        raise ValueError("E4's weights differ from E4's record")
    names = state.cfg["models"]
    checkpoint = hf_hub_download(names["msf_repo"], names["msf_file"])
    unet4, _ = load_reference_unet(UNet2DConditionModel, UNet2DConditionModel.load_config(names["sd_repo"],
                                                                                          subfolder="unet"), checkpoint)
    if unet4 is None:
        raise ValueError("The author checkpoint keys do not match the vendored UNet")
    unet, report = load_trained_unet(unet4, weights, device=state.models["device"])
    if report["sha256"] != state.e4["sha256"]:
        raise ValueError("E4's loaded weights differ from its record")
    state.say(f"E4 loaded ({state.e4['sha256'][:12]})")
    return unet


def run_d4_unit(state, model, mask, alias, seed, t_main, sampler, context):
    from .e_eval import _sample

    key = d4_key(model, mask, alias, seed)
    spec = {"sampler": "localized", "image": "pre", "t_start": int(t_main), "mask_stream": "fixed", "mask": mask,
            "scenario": "pre"}
    m = state.models
    unet = m["unet"] if model == "K1" else state.extra_unet
    started = time.perf_counter()
    result, batch = _sample(sampler, spec, seed, unet=unet, scheduler=m["scheduler"],
                            starts=state.frozen["EXP-2026-008_d2"]["starts"],
                            num_inference_steps=m["num_inference_steps"], guidance_scale=m["guidance_scale"],
                            batch=state.batch, label=key)
    seconds = time.perf_counter() - started
    _finite(result, key)
    state.batch = min(state.batch, batch)
    frame, labels = sampler.to_frame_image(result["images"]), sampler.to_frame_labels(result["masks"])
    stack = R._unique(state, f"units/D4/{alias}/{model}_{mask}_s{seed}_session{state.session}.npz")
    save_stack(state.output / stack, frame, labels)
    images, _ = load_stack(state.output / stack)
    if not np.isfinite(images[context["valid"]]).all():
        raise FloatingPointError(f"{key}: a non-finite image value inside the valid voxels")
    readouts = D.slice_readouts(D.to_f(images, context["levels"]), context["lesion"], None)
    unit = {"key": key, "phase": "D4", "model": model, "mask": mask, "case": alias, "t_start": int(t_main),
            "seed": int(seed), "status": "COMPLETE", "batch": batch, "seconds": seconds,
            "cost": _cost(state.cfg, t=t_main), "stack": stack, "stack_sha256": file_sha256(state.output / stack),
            "noise_raw_sha256": R._tensor_sha(sampler.base_noise(seed)),
            "prompts": [list(p) for p in sampler.prompts["pre"]], "readouts": readouts,
            "label_provenance": "the pre-op expert label (ID 1 -> 0) as a fixed condition, E4's rows",
            "session": state.session, "tags": list(D.TAGS)}
    return _record_unit(state, key, stack, unit, seconds)


# ------------------------------------------------------------------------------------- D2 values, main t ----

def d2_values(index_records, vae, cfg):
    """``{alias: {t: values}}`` from complete D2 unit records and the V entries (round-trip readouts)."""
    out = {}
    for alias, entry in vae["entries"].items():
        for t in cfg["d2"]["t_starts"]:
            units = {mask: {} for mask in ("R", "N")}
            for mask in ("R", "N"):
                for seed in cfg["d2"]["seeds"]:
                    record = index_records.get(d2_key(mask, alias, t, seed))
                    if record is not None:
                        units[mask][seed] = record["readouts"]
            if len(units["R"]) == len(units["N"]) == len(cfg["d2"]["seeds"]):
                values = D.d2_case_values(units["R"], units["N"], entry["round_trip"]["readouts"])
            else:
                values = None
            out.setdefault(alias, {})[str(t)] = values
    return out


def d2_core(cfg, lock, vae, entries, records, statuses):
    """D2's per-case states at every start and its main start (shared by the summary and by D4).

    ``entries`` maps a phase-V case to its entry. Returns ``{"train", "dev", "values", "states", "t_main",
    "t_flags", "status", "planned"}``; ``t_main`` is None until the in-sample 601 units are complete."""
    rule, d = cfg["d2"], D.delta(cfg)
    dev_blocked = lock["soft_cavity"]["dev_blocked"]
    train = sorted(a for a, v in lock["sets"]["d2"].items() if v["role"] == "train")
    dev = [] if dev_blocked else sorted(a for a, v in lock["sets"]["d2"].items() if v["role"] == "val")
    missing = [a for a in train + dev if a not in vae["cases"] or a not in entries]
    passing = {a: e for a, e in entries.items() if vae["cases"].get(a, {}).get("pass")}
    planned = [d2_key(mask, a, t, s) for a in sorted(passing) for t in rule["t_starts"] for s in rule["seeds"]
               for mask in ("R", "N")]
    values = d2_values(records, {"entries": passing}, cfg)
    states = {a: {str(t): D.d2_case_state((values.get(a) or {}).get(str(t)), d,
                                          rim_voxels=entries[a].get("rim_voxels"),
                                          codec_pass=bool(vae["cases"][a]["pass"]),
                                          rim_min_voxels=rule["rim_min_voxels"], rim_ratio=rule["rim_ratio"])
                  for t in rule["t_starts"]}
              for a in train + dev if a not in missing}
    status = "INCOMPLETE" if missing else D.unit_status(planned, statuses)
    first = [k for k in planned if f"|t{rule['t_main']}|" in k and k.split("|")[1] in train]
    t_main, t_flags = None, []
    if not missing and not D.unit_status(first, statuses):
        t_main, t_flags = D.d2_main_t({a: states[a][str(rule["t_main"])] for a in train}, cfg)
    return {"train": train, "dev": dev, "values": values, "states": states, "t_main": t_main, "t_flags": t_flags,
            "status": status, "planned": planned, "missing": missing}


def main_start(state):
    """D2's main start from the complete 601 units of the in-sample cases (None while incomplete or BLOCKED, and
    without the soft cavity bundle: D4 starts at D2's main start, so it waits with D2)."""
    if not state.cache["lock"]["soft_cavity"]["bundle"]:
        return None
    vae = json.loads(R._local(state, "vae.json").read_text(encoding="utf-8"))
    records, statuses = {}, {}
    for (kind, key), entry in state.completed.items():
        if kind == "unit" and key.startswith("D2_"):
            statuses[key] = entry["status"]
            if entry["status"] == "COMPLETE":
                records[key] = R._unit_record(state, key)
    entries = {a: json.loads(R._local(state, state.completed[("vae", a)]["path"]).read_text(encoding="utf-8"))
               for a in vae["cases"]}
    return d2_core(state.cfg, state.cache["lock"], vae, entries, records, statuses)["t_main"]


# ------------------------------------------------------------------------------------------- projection ----

def _cost(cfg, *, arm=None, t=None, slices=None):
    """A unit's cost in slice-steps: 12 slices x 50 steps for a slab (x 1.5 with the contrast rows), 4 slices x the
    steps after the start for D2 and D4, the slices x 50 for D3."""
    steps_after = lambda start: 1 + int(start) // 20  # the 50-step schedule 981, 961, ..., 1 from ``start`` on
    if arm is not None:
        return 12 * 50 * (1.5 if arm in ("T_w4", "T_w12") else 1.0)
    if t is not None:
        return cfg["d2"]["slices"] * steps_after(t)
    return int(slices) * 50


def planned_units(state):
    """``[(key, cost)]`` of every unit this card plans, given the locks so far (for the projection only)."""
    cfg, out = state.cfg, []
    pi, seeds = cfg["cases_pi"], cfg["seeds"]
    parity = (json.loads(R._local(state, "parity.json").read_text(encoding="utf-8"))
              if R._complete(state, "lock", "parity") else {"status": "PASS"})
    if parity["status"] != "BLOCKED":
        if parity["status"] == "PARITY_DRIFT":  # C19-R2-01: T_w1 and C_rep at every seed, 25 units beyond P's 5
            out += [(F.unit_key(arm, v, s), _cost(cfg, arm=arm)) for arm in cfg["parity"]["drift_arms"] for v in pi
                    for s in seeds]
        else:
            out += [(F.unit_key("T_w1", v, cfg_seed(state)), _cost(cfg, arm="T_w1")) for v in pi]
        arms = ("T_np", *(f"T_w{int(w)}" for w in cfg["d1"]["weights"]))
        out += [(F.unit_key(arm, v, s), _cost(cfg, arm=arm)) for arm in arms for v in pi for s in seeds]
    if R._complete(state, "lock", "vae") and "lock" in state.cache:
        for alias in d2_cases(state):
            out += [(d2_key(mask, alias, t, s), _cost(cfg, t=t)) for t in cfg["d2"]["t_starts"]
                    for s in cfg["d2"]["seeds"] for mask in ("R", "N")]
        for kind, case in d3_plan(state):
            n = 12 if kind == "gen_C" else cfg["d3"]["slices"]
            out.append((d3_key(kind, case), _cost(cfg, slices=n)))
        if state.e4.get("status") == "FOUND":
            for alias in state.cache["lock"]["sets"]["d4"]:
                out += [(d4_key(model, mask, alias, s), _cost(cfg, t=cfg["d2"]["t_main"])) for model in ("K1", "E4")
                        for mask in ("Rpre", "Npre") for s in cfg["d4"]["seeds"]]
    return out


def projected_hours(state):
    """Hours left for the planned units not yet complete, from this session's seconds per slice-step."""
    times = state.timings.get("units")
    if not times:
        return math.nan
    rate = float(np.median([seconds / cost for seconds, cost in times]))
    left = sum(cost for key, cost in planned_units(state) if not R._complete(state, "unit", key))
    return left * rate / 3600.0


def _short(value, digits=3):
    return "NA" if value is None else f"{value:.{digits}f}"


# ------------------------------------------------------------------------------------------------ summary ----

def _read_folder(root, fetch):
    root = Path(root)

    def local(relative):
        path = root / relative
        return path if path.exists() or fetch is None else fetch(relative)

    def load(relative):
        return json.loads(local(relative).read_text(encoding="utf-8"))

    return R.read_index(local(INDEX)), load("config.json"), load


def summarize_folder(root, *, fetch=None):
    """Every reading of the card from a run folder (the local copy, or Drive through ``fetch``): unit records are
    re-read, the frozen rules of ``ret_diagnosis`` applied. Returns the summary dict (nothing is written)."""
    index, config, load = _read_folder(root, fetch)
    cfg = config["EXP-2026-019_trackA"]
    D.validate_config(cfg)
    identity = load("identity.json")
    statuses = {key: e["status"] for (kind, key), e in index.items() if kind == "unit"}
    records = {key: load(e["path"]) for (kind, key), e in index.items() if kind == "unit" and e["status"] == "COMPLETE"}
    locked = lambda name: index.get(("lock", name), {}).get("status") == "LOCKED"
    summary = {"experiment": cfg["experiment"], "track": cfg["track"], "version": D.VERSION, "tags": list(D.TAGS),
               "units": {"complete": len(records), "failed": sorted(k for k, s in statuses.items() if s == "FAILED")}}
    if not locked("geometry"):
        summary["status"] = "INCOMPLETE: phase G is not locked"
        return summary
    lock = load("geometry.json")
    parents = load("parents/r2_units.json")
    parity = load("parity.json") if locked("parity") else None
    summary["parity"] = parity
    summary["D0"], summary["D1"] = _slab_summaries(cfg, parity, parents, records, statuses)
    summary["D2"] = _d2_summary(cfg, lock, index, records, statuses, load, locked)
    summary["D3"] = _d3_summary(cfg, lock, records, statuses, locked, load)
    e4 = (identity.get("parents") or {}).get("e4") or {}
    summary["D4"] = _d4_summary(cfg, lock, records, statuses, summary["D2"].get("t_main"), e4.get("status"))
    for name in ("D0", "D1", "D2", "D3", "D4"):  # a failed phase blocks its own test only
        entry = index.get(("phase", name))
        if entry and entry["status"] == "FAILED" and summary[name].get("label") in ("INCOMPLETE", None):
            summary[name] = {**summary[name], "label": "BLOCKED", "why": f"phase {name} failed: {entry.get('error')}"}
    summary["combined"] = D.combined(summary["D1"]["label"], summary["D2"]["label"])
    summary["note"] = ("A suggestion for the next step, not a causal conclusion. Thresholds are engineering choices "
                       "locked before the run, not clinical thresholds.")
    return summary


def _device_check(keys, records):
    """``(status, devices)``: INCONCLUSIVE when the complete units among ``keys`` ran on more than one device."""
    devices = sorted({str(records[k].get("device")) for k in keys if k in records})
    return ("INCONCLUSIVE" if len(devices) > 1 else None), devices


def _slab_summaries(cfg, parity, parents, records, statuses):
    """D0 and D1. Comparators: r2's T and C, or under PARITY_DRIFT (C19-R2-01) the session's T_w1 and C_rep of the
    same seed; every session unit they use (with P's T_w1 at seed 11) must share one device."""
    seeds, pi = cfg["seeds"], cfg["cases_pi"]
    drift = parity is not None and parity["status"] == "PARITY_DRIFT"
    slab_status = "INCOMPLETE" if parity is None else "BLOCKED" if parity["status"] == "BLOCKED" else None

    def slab_metrics(arm, label):
        return {s: (records.get(F.unit_key(arm, label, s)) or {}).get("metrics") for s in seeds}

    def paired(arm, label):  # never seed 11 for 22 or 33: a missing unit stays missing
        if drift:
            return slab_metrics({"T": "T_w1", "C": "C_rep"}[arm], label)
        return {s: (parents.get(label, {}).get(arm, {}).get(str(s)) or {}).get("metrics") for s in seeds}

    parity_keys = [F.unit_key("T_w1", v, cfg["parity"]["seed"]) for v in pi]
    drift_keys = list(parity.get("drift_units", [])) if drift else []
    paired_with = ("this session's T_w1 and C_rep at the same seed (PARITY_DRIFT, "
                   f"{len(drift_keys)} units beyond phase P's {len(parity_keys)})" if drift else "r2's T and C")
    out = []
    for name, arms in (("D0", ["T_np"]), ("D1", [f"T_w{int(w)}" for w in sorted(cfg["d1"]["weights"])])):
        planned = [F.unit_key(arm, v, s) for arm in arms for v in pi for s in seeds] + drift_keys
        device_status, devices = _device_check(planned + parity_keys, records)
        status = slab_status or D.unit_status(planned, statuses) or device_status
        flags = ["MIXED_DEVICES"] if device_status else []
        if name == "D0":
            rows = {}
            for label in pi:
                units = {}
                for s in seeds:
                    units[("T", s)] = paired("T", label)[s]
                    units[("C", s)] = paired("C", label)[s]
                    units[("T_np", s)] = slab_metrics("T_np", label)[s]
                rows[label] = D.d0_values(units, seeds)
            out.append({"label": D.d0_label(rows, cfg, status=status), "flags": flags, "paired_with": paired_with,
                        "devices": devices, "cases": rows})
            continue
        weights = sorted(cfg["d1"]["weights"])
        rows = {label: {w: D.d1_values(slab_metrics(f"T_w{int(w)}", label), paired("T", label),
                                       paired("C", label), seeds, cfg) for w in weights} for label in pi}
        out.append({"label": D.d1_label(rows, cfg, status=status), "flags": flags,
                    "label_flags": D.d1_flags(rows, cfg), "paired_with": paired_with, "devices": devices,
                    "cases": {k: {str(w): v for w, v in r.items()} for k, r in rows.items()}})
    return out[0], out[1]


def _d2_summary(cfg, lock, index, records, statuses, load, locked):
    dev_blocked = lock["soft_cavity"]["dev_blocked"]
    if not lock["soft_cavity"]["bundle"]:
        return {"label": "BLOCKED", "why": "no soft cavity bundle: neither part has K1's soft cavity",
                "dev_blocked": True, "t_main": None}
    if not locked("vae"):
        return {"label": "INCOMPLETE", "why": "phase V is not locked", "dev_blocked": dev_blocked, "t_main": None}
    vae = load("vae.json")
    entries = {a: load(index[("vae", a)]["path"]) for a in vae["cases"]}
    core = d2_core(cfg, lock, vae, entries, records, statuses)
    t_main = core["t_main"]
    at_main = lambda group: {a: core["states"][a][str(t_main)]["label_used"] for a in group}
    reading = D.d2_reading(at_main(core["train"]) if t_main else {}, at_main(core["dev"]) if t_main else {}, cfg,
                           dev_blocked=dev_blocked, status=core["status"] or (None if t_main else "INCOMPLETE"))
    sets = lock["sets"]["d2"]
    cases = {}
    for a in sorted(sets):
        blocked = sets[a]["role"] == "val" and dev_blocked
        cases[a] = {"role": sets[a]["role"], "accepted": sets[a]["accepted"],
                    "codec_pass": vae["cases"].get(a, {}).get("pass"),
                    "rim_voxels": (entries.get(a) or {}).get("rim_voxels"),
                    "by_t": core["values"].get(a), "states": core["states"].get(a),
                    "note": "dev part BLOCKED: no reproducible soft cavity" if blocked else None}
    return {"label": reading["label"], "flags": core["t_flags"] + reading["flags"], "t_main": t_main,
            "reading": reading, "dev_blocked": dev_blocked, "why": lock["soft_cavity"]["why"],
            "denominators": vae["denominators"], "signal_remaining": vae["signal_remaining"], "cases": cases,
            "note": "a restoration from real post-op slices: whether K1 uses the label, not that it makes new rET; "
                    "two dev cases prove neither generalisation nor memorisation"}


def _d3_summary(cfg, lock, records, statuses, locked, load):
    """D3 needs no soft cavity (C19-R2-02): every selected case runs, the dev ones too."""
    if not locked("vae"):
        return {"label": "INCOMPLETE"}
    vae = load("vae.json")
    train = sorted(a for a, v in lock["sets"]["d2"].items() if v["role"] == "train")
    dev = sorted(a for a, v in lock["sets"]["d2"].items() if v["role"] == "val")
    planned = [d3_key("ret", a) for a in train + dev]
    planned += [d3_key("non_ret", a) for a in sorted(lock["sets"]["d3_non_ret"])]
    planned += [d3_key("gen_C", v) for v in sorted(lock["v_cases"])]
    status = D.unit_status(planned, statuses)
    dice = lambda a: (records.get(d3_key("ret", a)) or {}).get("readouts", {}).get("dice_id3")
    spurious = []
    for a in sorted(lock["sets"]["d3_non_ret"]):
        record = records.get(d3_key("non_ret", a))
        if record is None:
            spurious = None
            break
        spurious += record["readouts"]["spurious_ml"]
    label = D.d3_label({a: dice(a) for a in train}, {a: dice(a) for a in dev}, spurious, cfg, status=status)
    checked = lambda a: vae["cases"].get(a, {}).get("pass")
    groups = {"codec_pass": sorted(a for a in train + dev if checked(a) is True),
              "codec_fail": sorted(a for a in train + dev if checked(a) is False),
              "not_checked": sorted(a for a in train + dev if checked(a) is None)}
    generated = {v: (records.get(d3_key("gen_C", v)) or {}).get("readouts") for v in sorted(lock["v_cases"])}
    return {"label": label, "dice_id3": {a: dice(a) for a in train + dev}, "spurious_ml_per_slice": spurious,
            "groups_by_codec_check": groups, "generated_C": generated,
            "note": "K1 reading K1's own pairs is not an independent check"}


def _d4_summary(cfg, lock, records, statuses, t_main, e4_status):
    cases = sorted(lock["sets"]["d4"])
    planned = [d4_key(model, mask, a, s) for a in cases for model in ("K1", "E4") for mask in ("Rpre", "Npre")
               for s in cfg["d4"]["seeds"] if lock["sets"]["d4"][a]["slices"]]
    if e4_status != "FOUND":
        return {"label": "BLOCKED", "why": "E4's weights were not found on Drive (the card's choice 1)"}
    if not any(k in statuses for k in planned):
        return {"label": "INCOMPLETE",
                "why": "no D4 unit ran" + (" (D2's main start is not known)" if t_main is None else "")}
    status = D.unit_status(planned, statuses)
    out = {}
    for model in ("K1", "E4"):
        values = {}
        for a in cases:
            r = {s: (records.get(d4_key(model, "Rpre", a, s)) or {}).get("readouts") for s in cfg["d4"]["seeds"]}
            n = {s: (records.get(d4_key(model, "Npre", a, s)) or {}).get("readouts") for s in cfg["d4"]["seeds"]}
            if any(v is None for v in (*r.values(), *n.values())):
                values[a] = None
                continue
            values[a] = D.paired_c(r, n)[0]
        out[model] = values
    return {"label": D.d4_label(out["E4"], cfg, status=status), "t_main": t_main, "c_pre": out,
            "note": "K1 runs the same inputs for comparison only; K1 never learned pre-op rows"}


def summarize(state):
    """The summary from the run folder, written once per session with a short report, and the figures."""
    summary = summarize_folder(state.output, fetch=state.drive.fetch)
    state.stamp = time.strftime("%Y%m%d_%H%M%S")
    summary["e4"] = {k: state.e4.get(k) for k in ("status", "why", "sha256")}
    path = R._write_json(state, R._unique(state, f"summary/summary_session{state.session}.json"), summary)
    report = state.output / R._unique(state, f"summary/report_session{state.session}.txt")
    report.write_text(report_text(summary), encoding="utf-8")
    files = [path, report]
    try:
        files += write_figures(state, summary)
    except Exception as error:  # noqa: BLE001 - a figure never blocks the readings
        state.say(f"Figures not drawn ({type(error).__name__}: {str(error)[:200]})")
    R._publish(state, files)
    state.summary = summary
    return summary


def _state_text(states):
    """One case's D2 states per start, short: retention, N kept, label response, LABEL_USED or NA."""
    parts = []
    for t, s in (states or {}).items():
        used = f"NA({s['na']})" if s["na"] else ("LABEL_USED" if s["label_used"] else "not used")
        parts.append(f"t{t}: {s['retention']}, N_KEPT {s['n_kept']}, c>=delta {s['label_response']}, {used}")
    return "; ".join(parts)


def report_text(summary):
    """The plain-text report: labels, denominators and the per-case numbers behind them (aliases only)."""
    lines = ["EXP-2026-019 Track A, session 1: screening diagnostics on development and training cases.",
             "Not a clinical finding; thresholds are engineering choices locked before the run.", ""]
    parity = summary.get("parity") or {}
    lines.append(f"Phase P parity: {parity.get('status', 'not locked')} (largest P99 |delta f| "
                 f"{_short(parity.get('max_p99_f'))}; device {parity.get('devices')})")
    for name in ("D0", "D1", "D2", "D3", "D4"):
        part = summary.get(name) or {}
        flags = part.get("flags") or []
        lines.append(f"{name}: {part.get('label', 'not run')}" + (f" [{', '.join(flags)}]" if flags else ""))
    lines.append(f"Combined reading: {summary.get('combined', {}).get('reading')}")
    d0, d1 = summary.get("D0") or {}, summary.get("D1") or {}
    lines.append(f"D0 and D1 compare with {d1.get('paired_with')}; devices {d1.get('devices')}")
    for case, row in (d0.get("cases") or {}).items():
        lines.append(f"  D0 {case}: prompt {_short(row.get('prompt_effect'))}, mask {_short(row.get('mask_effect'))}")
    for case, row in (d1.get("cases") or {}).items():
        parts = [f"w{w}: m {_short(v.get('m_Tw'))}, l {_short(v.get('l'))}, c {_short(v.get('c'))}"
                 for w, v in row.items()]
        lines.append(f"  D1 {case}: " + "; ".join(parts))
    lines.append(f"D1 flags (never change the label): {d1.get('label_flags')}")
    d2 = summary.get("D2") or {}
    for role, d in (d2.get("denominators") or {}).items():
        lines.append(f"D2 {role}: attempted {d['attempted']}, codec pass {d['codec_pass']}, NA {d['na']}")
    reading = d2.get("reading") or {}
    lines.append(f"D2 main start: {d2.get('t_main')}; dev part {'BLOCKED' if d2.get('dev_blocked') else 'run'}; "
                 f"all NA as LABEL_USED: {reading.get('na_as_used')}, as not: {reading.get('na_as_not')}")
    for case, row in (d2.get("cases") or {}).items():
        lines.append(f"  {case} ({row['role']}, rim {row.get('rim_voxels')} voxels): "
                     + (row.get("note") or _state_text(row.get("states"))))
    d3 = summary.get("D3") or {}
    lines.append(f"D3 ID-3 Dice per case: {d3.get('dice_id3')}; groups by the codec check: "
                 f"{d3.get('groups_by_codec_check')}")
    d4 = summary.get("D4") or {}
    lines.append(f"D4 c_pre: {d4.get('c_pre')}" + (f" ({d4['why']})" if d4.get("why") else ""))
    lines.append(f"Failed units: {summary.get('units', {}).get('failed')}")
    return "\n".join(lines) + "\n"


def write_figures(state, summary):
    """D0 and D1 only (generated slab images; real PRE and POST rows are never drawn): per case, at seed 11, the
    slice with the most piece voxels for r2's T, T_np, T_w4, T_w12 and r2's C, with mask T's ID 1 and ID 3 contours."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seed = cfg_seed(state)
    drift = (summary.get("parity") or {}).get("status") == "PARITY_DRIFT"  # the comparators D0 and D1 used
    weights = [f"T_w{int(w)}" for w in sorted(state.cfg["d1"]["weights"])]
    columns = ["T_w1", "T_np", *weights, "C_rep"] if drift else ["T (r2)", "T_np", *weights, "C (r2)"]
    rows = [label for label in state.cfg["cases_pi"] if label in state.cache.get("v", {})]
    if not rows:
        return []
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(3.2 * len(columns), 3.4 * len(rows)), squeeze=False)
    for r, label in enumerate(rows):
        case = state.cache["v"][label]
        masks, level = case["masks"], case["record"]["level"]
        z = int(np.argmax((np.asarray(masks["mask_T"]) == D.RET_ID).sum(axis=(1, 2))))
        for c, name in enumerate(columns):
            ax = axes[r][c]
            ax.axis("off")
            try:
                if name.endswith("(r2)"):
                    image = r2_stack(state, name.split()[0], label, seed)
                else:
                    key = F.unit_key(name, label, seed)
                    if not R._complete(state, "unit", key):
                        ax.set_title(f"{label} {name}: not run", fontsize=8)
                        continue
                    image = load_stack(R._local(state, R._unit_record(state, key)["stack"]))[0]
            except Exception as error:  # noqa: BLE001 - a missing panel stays empty, named
                ax.set_title(f"{label} {name}: not drawn ({type(error).__name__})", fontsize=8)
                continue
            f = T.f_scale(image[z], level)
            ax.imshow(np.nan_to_num(f, nan=0.0), cmap="gray", vmin=-0.5, vmax=3.5)
            mask = np.asarray(masks["mask_T"])[z]
            for value, colour in ((D.CAVITY_ID, FR.CLASS_COLOURS[1]), (D.RET_ID, FR.CLASS_COLOURS[3])):
                if (mask == value).any():
                    ax.contour(mask == value, levels=[0.5], colors=[colour], linewidths=0.6)
            ax.set_title(f"{label} {name}, s{seed}", fontsize=8)
    fig.suptitle("D0/D1: generated slab images only (f window -0.5 to 3.5); mask T contours: ID 1 yellow, ID 3 pink",
                 fontsize=9)
    relative = R._unique(state, f"figures/d0_d1_session{state.session}.png")
    path = state.output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return [path]


def show(state):
    """Notebook helper: print the report of the last summary (no image of a real scan is shown)."""
    if state.summary is None:
        state.say("No summary yet: run summarize(state) first")
        return None
    state.say(report_text(state.summary))
    return state.summary


def publish_pending(state):
    """The SHA-256 manifest of every run file, then sync and confirm on Drive (``skeleton_test_run``)."""
    return R.publish_pending(state)


__all__ = ["TrackARun", "bind_r2", "make_sampler", "new_state", "prepare", "publish_pending", "run_phase",
           "show", "summarize", "summarize_folder"]
