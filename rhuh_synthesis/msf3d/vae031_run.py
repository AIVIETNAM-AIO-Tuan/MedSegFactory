"""EXP031. Fixed TRAIN reconstruction comparisons, no diffusion or inference from PRE."""
from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np
import torch

from . import codec, rng, weights
from . import metrics as mx
from . import run as R
from . import vae030_run as parent
from . import vae_fit as fit
from .vae030_backend import Vae030Backend, fetch_vae_source
from .vae031_fit import train_step
from .vae031_grid import ids_back, image_back, upsample
from .vae031_model import SliceVAE
from .vae031_report import summarize
from .vae031_state import restore_checkpoint, save_checkpoint

ARMS = ("D2_F", "HR_F", "D2_A0", "D2_A1", "HR_A0", "HR_A1", "Z3_A0", "Z3_A1")
RGB = "class_separated_rgb"
MODES = ("mean", "s11", "s22", "s33")


def normalized_hash(path):
    return R.sha256_bytes(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def configuration(repo):
    cfg = R.load_config(repo / "configs/experiments/EXP-2026-031.json")
    source = repo / cfg["parent"]
    if normalized_hash(source) != cfg["parent_sha256_lf"]:
        raise R.IntegrityError("EXP030 parent configuration changed")
    base, original = parent.load_configs(repo, source)
    issues = parent.config_problems(base, original)
    if (issues or cfg["experiment"] != "EXP-2026-031" or tuple(cfg["arms"]) != ARMS
            or tuple(base["v"]["modes"]) != MODES or base["v"]["codec"] != RGB
            or cfg["xy_factor"] != [8, 3] or cfg["z_kernel"] != [3, 1, 1]
            or cfg["lambda_by_arm"] != {"A0": 0, "A1": 0.5}
            or cfg["precision"] != "train_bf16_fp32_master_eval_fp32"
            or cfg["summary"] != {"seed": 20261214, "resamples": 20000}
            or any(type(cfg["chunk"][k]) is not int or cfg["chunk"][k] < 1 for k in ("D2", "Z3", "HR"))):
        raise R.IntegrityError(f"Unexpected EXP031 design or parent: {issues}")
    code = {f.name: normalized_hash(f) for f in sorted(Path(__file__).parent.glob("*.py"))}
    return cfg, base, original, R.sha256_bytes(R.canonical_json([cfg, code]).encode())


def put(path, obj):
    """Never replace a committed measurement. Verify digest on every read."""
    data = R.canonical_json(obj)
    R.check_private(data, path.name)
    blob = R.canonical_json({"sha256": R.sha256_bytes(data.encode()), "data": obj}).encode()
    if path.exists():
        if path.read_bytes() != blob:
            raise R.IntegrityError(f"Record differs: {path.name}")
    else:
        R.atomic_write(path, lambda f: f.write(blob))
    if path.read_bytes() != blob:
        raise R.IntegrityError(f"Incomplete write: {path.name}")


def get(path):
    envelope = R.load_config(path)
    obj = envelope["data"]
    if R.sha256_bytes(R.canonical_json(obj).encode()) != envelope["sha256"]:
        raise R.IntegrityError(f"Damaged record: {path.name}")
    return obj


def cohort(backend, base, original):
    lock = R.plain(backend.lock_cohort())
    problems = R.check_cohort(lock, original)
    if problems:
        raise R.IntegrityError(f"Cohort review: {problems}")
    roles = parent.role_map(lock, base)
    for role, group in (("FIT22", "fit"), ("CHECK2", "check")):
        got = parent.role_counts(roles[role], backend.reference)
        if got != base["roles"]["expected"][group]:
            raise R.IntegrityError(f"Unexpected {role} denominators")
    return lock, roles


def model_factory(base, device, vae_dir=None):
    from diffusers import AutoencoderKL

    spec = base["vae_source"]
    if vae_dir is None:
        source = fetch_vae_source(spec, Path("/content/exp031_hf"))
        if source.get("blocked") or source.get("transient"):
            raise R.IntegrityError(f"VAE source unavailable: {source.get('reason')}")
        vae_dir = source["vae_dir"]
    for path, digest in spec["files"].items():
        if R.file_sha256(Path(vae_dir) / Path(path).name) != digest:
            raise R.IntegrityError("SD1.5 VAE source digest mismatch")

    def make(kind):
        vae = AutoencoderKL.from_pretrained(vae_dir, local_files_only=True, use_safetensors=True)
        if float(vae.config.scaling_factor) != spec["scaling_factor"]:
            raise R.IntegrityError("Unexpected scale")
        return SliceVAE(vae, kind).float().to(device)

    return make


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _prepare_training(model, base):
    model.train().requires_grad_(True)
    if hasattr(model.vae, "enable_gradient_checkpointing"):
        model.vae.enable_gradient_checkpointing()
    return fit.make_optimizer(model, base["fit"])


def profile(make, cfg, base, device, dtype, *, kinds=("D2", "HR", "Z3")):
    """One full synthetic person per shape. Always use disposable weights."""
    results = {}
    for kind in kinds:
        for dims in cfg["profile_shapes"]:
            rows = fit.synthetic_rows(dims)
            model = make(kind)
            optimizer = _prepare_training(model, base)
            if torch.device(device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            _sync(device)
            start = time.monotonic()
            rec = train_step(model, optimizer, rows, arm=kind + "_A1", cfg_fit=base["fit"], update=1,
                             chunk=cfg["chunk"][kind], autocast_dtype=dtype)
            _sync(device)
            name = f"{kind}_{'x'.join(map(str, dims))}"
            results[name] = {"seconds": time.monotonic() - start, "loss": rec["loss"],
                             "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
                             if torch.device(device).type == "cuda" else None}
            print("Synthetic step", name, results[name], flush=True)
            del rows, model, optimizer
            gc.collect()
    return results


def fit_arm(backend, base, folder, identity, make, chunk, dtype, roles, *, step_fn=train_step):
    arm = identity["arm"]
    kind = arm.split("_")[0]
    model = make(kind)
    if arm.endswith("_F"):
        return model.eval().requires_grad_(False)
    opt = _prepare_training(model, base)
    plan = base["fit"]
    # The backend returns one [update, epoch, alias] per step, never a list of epochs.
    order = [tuple(row) for row in backend.fit_schedule()]
    expected = fit.update_schedule(roles["FIT22"], plan["epochs"], seed=plan["seed"])
    if (order != expected or len(order) != plan["updates"]
            or set(roles["FIT22"]).intersection(roles.get("CHECK2", []))):
        raise R.IntegrityError("Invalid fit schedule or CHECK2 leak")
    subjects = [alias for _, _, alias in order]
    interval = plan["checkpoint_every"]
    total = len(subjects)
    records, final = restore_checkpoint(folder, identity=identity, model=model, optimizer=opt)
    if (len(records) > total or len(records) % interval or final != (len(records) == total)
            or any(rec["arm"] != arm or rec["update"] != i or rec["alias"] != subjects[i - 1]
                   for i, rec in enumerate(records, 1))):
        raise R.IntegrityError("Checkpoint history does not match frozen schedule")
    for idx in range(len(records), total):
        alias = subjects[idx]
        update = idx + 1
        rec = step_fn(model, opt, backend.fit_rows(alias), arm=arm, cfg_fit=plan, update=update, chunk=chunk,
                      autocast_dtype=dtype)
        records.append(dict(rec, alias=alias))
        if update % interval == 0 or update == total:
            print(arm, update, "/", total, "loss", round(rec["loss"], 6), flush=True)
            save_checkpoint(folder, identity=identity, model=model, optimizer=opt, records=records, final=update == total)
    del opt, model
    model = make(kind)
    saved, final = restore_checkpoint(folder, identity=identity, model=model, optimizer=None)
    if not final or saved != records:
        raise R.IntegrityError("Final state did not reload")
    put(folder / "history.json", records)
    return model.eval().requires_grad_(False)


@torch.no_grad()
def grid_check(x, is_mask, chunk):
    """Volumes on the model grid, including per-axis padding. No learned layers."""
    out = []
    for b in x[0].transpose(0, 1).split(chunk):
        pixels = upsample(b, is_mask=is_mask)
        if is_mask:
            idx = (pixels > 0).to(torch.uint8)
            ids = idx[:, 0] + 2 * idx[:, 1] + 3 * idx[:, 2]
            out.append(ids_back(ids, x.shape[-2:]).cpu().numpy())
        else:
            out.append(image_back((pixels[:, 0] + 1) / 2, x.shape[-2:]).cpu().numpy())
    return np.concatenate(out)


def posterior(mode, alias, is_mask, shape, kind):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "mean":
        return None
    z, y, x = shape
    h, w = (((y + 2) // 3, (x + 2) // 3) if kind == "HR" else (y // 8, x // 8))
    return rng.normal((z, 4, h, w), "EXP-2026-031", "v", alias, "mask" if is_mask else "post", int(mode[1:]))


def measure(alias, ref, ids, image, rule, p1):
    marks = mx.landmark_pieces(ref["label"], ref["roi"]) if p1 else None
    row = mx.codec_case_reading(alias=alias, ref=ref, ids=ids, image=image, rule=rule, landmarks=marks)
    if not row.get("finite") or (p1 and marks[0]["status"] != "IDENTIFIED"):
        raise R.IntegrityError("Nonfinite reconstruction or missing reference landmarks")
    known = ~mx.unknown_of(ref, ids)
    gt, pred = ref["label"] == 3, ids == 3
    row["counts"] = {"tp": int((known & gt & pred).sum()), "fp": int((known & ~gt & pred).sum()),
                     "fn": int((known & gt & ~pred).sum())}
    valid = ref["valid"]
    pairs = valid[1:] & valid[:-1]
    row["image"]["z_mae"] = mx.mae(np.diff(image, axis=0), np.diff(ref["post"], axis=0), pairs)
    return row


@torch.no_grad()
def reconstruct(backend, model, alias, mode, chunk):
    ref = backend.reference(alias)
    frame = backend.frame(alias)
    result = {}
    f0 = {}
    for key in ("label", "post"):
        mask = key == "label"
        native = frame.to_model(ref[key], 0)
        encoded = codec.encode_label(native, RGB) if mask else codec.encode_image(native)
        x = torch.as_tensor(encoded, device=backend.device, dtype=torch.float32).unsqueeze(0)
        if model.kind == "HR" and mode == "mean":
            check = grid_check(x, mask, chunk)
            if mask and not np.array_equal(native, check):
                raise R.IntegrityError("F0 high-resolution label transfer changed an ID")
            if not mask:
                f0["image_mae"] = mx.mae(frame.to_source(check, np.float32(0)), ref["post"], ref["valid"])
        noise = posterior(mode, alias, mask, native.shape, model.kind)
        restored = model.reconstruct(x, is_mask=mask, chunk=chunk, xi=noise)
        result[key] = frame.to_source(restored, 0 if mask else np.float32(0))
    return result, f0


def _read_npz(path):
    with np.load(path, allow_pickle=False) as arrays:
        return arrays["label"], arrays["post"]


def _case(folder, model, backend, alias, mode, chunk, rule, roles, state_hash):
    """Rescore from a private committed NPZ. Store one reconstruction per arm, case and posterior."""
    stem = folder / mode / alias
    path = stem.with_suffix(".npz")
    receipt = stem.with_suffix(".json")
    p1 = alias == roles["pilot"]["P1"]
    pilot = "P1" if p1 else alias
    if receipt.exists():
        info = get(receipt)
        if (info["state_sha256"] != state_hash or info["mode"] != mode or info["row"]["alias"] != alias
                or info["arm"] != folder.name or info["sha256"] != R.file_sha256(path)):
            raise R.IntegrityError("Wrong arm, mode or damaged reconstruction")
        return info["row"]
    started = time.monotonic()
    outputs, f0 = reconstruct(backend, model, pilot, mode, chunk)
    R.atomic_write(path, lambda f: np.savez_compressed(f, **outputs))
    saved = _read_npz(path)
    if any(not np.array_equal(v, outputs[k]) for v, k in zip(saved, ("label", "post"))):
        raise R.IntegrityError("NPZ readback differs")
    row = measure(alias, backend.reference(pilot), *saved, rule, p1)
    put(receipt, {"sha256": R.file_sha256(path), "state_sha256": state_hash, "mode": mode, "row": row,
                  "arm": folder.name, "hr_f0": f0, "seconds": time.monotonic() - started})
    return row


def decide(tables, original, roles, formats):
    expected = set(roles["FIT22"] + roles["CHECK2"])
    if set(tables) != set(MODES) or len(expected) != 24 or len(formats) != 24:
        raise R.IntegrityError("V requires every case and mode")
    rule = parent.codec_rule(original)
    gates = {}
    for mode, rows in tables.items():
        if len(rows) != 24 or {r["alias"] for r in rows} != expected:
            raise R.IntegrityError("Incomplete V cohort")
        if sum(r["positive"] for r in rows) != 7 or sum(len(r["pieces"]) for r in rows) != 14:
            raise R.IntegrityError("Incorrect denominators")
        gates[mode] = mx.codec_gate(rows, rule, expected_pieces=14)
    check = mx.format_gate(formats, rule["format_image_max_error"])
    decision = mx.codec_decision(RGB, "class_separated_rgb", check, gates)
    if any(g["pass"] is not True for g in gates.values()) and decision["decision"] == "CODEC_PASS":
        raise R.IntegrityError("Gate not fully evaluable")
    return {"decision": decision, "gates": gates, "format": check}


def evaluate(backend, model, folder, roles, original, formats, chunk, identity):
    state_hash = weights.state_sha256(model.state_dict())
    put(folder / "identity.json", {"state_sha256": state_hash, **identity})
    tables = {mode: [] for mode in MODES}
    for index, alias in enumerate(roles["CHECK2"] + roles["FIT22"], 1):
        for mode in MODES:
            row = _case(folder, model, backend, alias, mode, chunk, parent.codec_rule(original), roles, state_hash)
            tables[mode].append(row)
        print(f"{folder.name} V {index}/24, mean ID3={tables['mean'][-1]['id3_dice']}", flush=True)
    result = decide(tables, original, roles, formats)
    put(folder / "decision.json", dict(result, tables=tables, state_sha256=state_hash, identity=identity))
    print(folder.name, result["decision"]["decision"], flush=True)


def report(root, digest):
    meta = get(root / "run.json")
    if meta["design"] != digest:
        raise R.IntegrityError("Wrong design for report")
    tables, decisions = {}, {}
    for arm in ARMS:
        path = root / arm / "decision.json"
        if path.exists():
            obj = get(path)
            if obj["identity"] != {**meta, "arm": arm}:
                raise R.IntegrityError("Foreign arm in report")
            if get(root / arm / "identity.json") != {**obj["identity"], "state_sha256": obj["state_sha256"]}:
                raise R.IntegrityError("Foreign weights in report")
            tables[arm] = obj["tables"]
            decisions[arm] = obj["decision"]
    if not tables:
        raise R.IntegrityError("No completed arm")
    result = summarize(tables, meta["roles"])
    result["decisions"] = decisions
    result["not_completed"] = [a for a in ARMS if a not in tables]
    path = root / ("summary_" + "_".join(tables) + ".json")
    put(path, result)
    print("Report", path)
    for arm, modes in result["arms"].items():
        row = modes["mean"]["pooled"]
        print(arm, decisions[arm]["decision"], {k: row[k] for k in
              ("id3_dice", "matched", "precision", "recall", "volume_ratio", "image_mae_valid", "z_mae")})
    print("Not completed:", result["not_completed"])
    return result


def run(repo, root, *, action, arms, data_root=None, bundle_path=None, vae_dir=None):
    cfg, base, original, digest = configuration(repo)
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError("Select unique registered arms")
    if action == "check":
        print("EXP031", digest, "arms", list(ARMS), "updates per fit", base["fit"]["updates"])
        return
    if action == "report":
        return report(root, digest)
    if action not in ("run", "profile"):
        raise ValueError(action)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    name = torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
    make = model_factory(base, device, vae_dir)
    session = {"device": name, "torch": str(torch.__version__), "design": digest, "fit_autocast": str(dtype)}
    if action == "profile":
        kinds = tuple(dict.fromkeys(arm.split("_")[0] for arm in arms))
        records = profile(make, cfg, base, device, dtype, kinds=kinds)
        put(root / "profiles" / f"{time.time_ns()}.json", {"session": session, "synthetic": records})
        return records
    if data_root is None:
        raise ValueError("Supply the approved EXP001 exports")
    bundle = bundle_path or data_root.parents[1] / original["data"]["soft_cavity_bundle"]["path"]
    if not bundle.is_file():
        raise FileNotFoundError("Expected EXP029 soft cavity bundle")
    print("Verifying the PRE locks and the 24 TRAIN references...", flush=True)
    backend = Vae030Backend(base, original, repo_root=repo, data_root=data_root,
                            device=device, bundle_path=bundle_path, case_cache=1)
    lock, roles = cohort(backend, base, original)
    meta = {"experiment": cfg["experiment"], "version": cfg["version"], "design": digest,
            "cohort": lock["lock_sha256"], "roles": roles, "source": base["vae_source"]["files"]}
    put(root / "run.json", meta)
    records = root / "sessions"
    devices = {get(p)["device"] for p in records.glob("*.json")}
    session["cross_device"] = bool(devices - {name})
    if session["cross_device"]:
        print("CROSS_DEVICE", name)
    put(records / f"{time.time_ns()}.json", {**session, "arms": list(arms)})
    formats = [dict(backend.format_round_trip(RGB, a), alias=a) for a in lock["aliases"]]
    if not mx.format_gate(formats, original["codec_gate"]["format_image_max_error"])["pass"]:
        raise R.IntegrityError("F0 failed before VAE")
    for arm in arms:
        identity = {**meta, "arm": arm}
        sub = root / arm
        chunk = cfg["chunk"][arm.split("_")[0]]
        model = fit_arm(backend, base, sub, identity, make, chunk, dtype, roles)
        evaluate(backend, model, sub, roles, original, formats, chunk, identity)
        del model
        gc.collect()
        report(root, digest)
