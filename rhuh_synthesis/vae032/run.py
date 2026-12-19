"""EXP032, three HR VAE comparisons on the locked EXP031 data and evaluation grid."""
from __future__ import annotations

import gc
import time
from functools import partial
from pathlib import Path

import torch

from ..msf3d import run as R
from ..msf3d import vae031_run as V
from .fit import synthetic_rows, train_step
from .report import report

ARMS = ("HR_FOCAL", "HR_ASL", "HR_TVERSKY")
CONFIG = "configs/experiments/EXP-2026-032.json"
CONFIG_SHA = "b8c8029defd3bc584766d25299b1cb4ad4725727c0c1d6e180abf9cfa36d4657"


def configuration(repo):
    """Use the 031 code digest without changing the set of modules it hashes."""
    if V.normalized_hash(repo / CONFIG) != CONFIG_SHA:
        raise R.IntegrityError("EXP032 r1 configuration mismatch")
    cfg = R.load_config(repo / CONFIG)
    design, base, original, digest = V.configuration(repo)
    if (cfg["parent_design"] != digest or cfg["base_commit"] != design["base_commit"]
            or tuple(cfg["arms"]) != ARMS or design["chunk"]["HR"] != 2):
        raise R.IntegrityError("Mismatched EXP031 package or HR configuration")
    files = [*Path(__file__).parent.glob("*.py"), repo / "scripts/run_msf3d_032.py"]
    code = {f.name: V.normalized_hash(f) for f in files}
    return cfg, design, base, original, R.config_sha256([cfg, code])


def source(base, device, vae_dir, cache):
    if vae_dir is None:
        fetched = V.fetch_vae_source(base["vae_source"], cache)
        if fetched.get("blocked") or fetched.get("transient") or not fetched.get("vae_dir"):
            raise R.IntegrityError(f"EXP032 VAE source unavailable: {fetched.get('reason')}")
        vae_dir = fetched["vae_dir"]
    return V.model_factory(base, device, vae_dir=vae_dir)


def profile(make, shapes, plan, loss_cfg, chunk, dtype, device, arms):
    """A disposable full optimizer step for each requested loss and shape."""
    out = {}
    for shape in shapes:
        rows = synthetic_rows(shape)
        for arm in arms:
            if torch.device(device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            model = make("HR")
            opt = V._prepare_training(model, {"fit": plan})
            V._sync(device)
            start = time.monotonic()
            r = train_step(model, opt, rows, arm=arm, cfg_fit=plan, loss_cfg=loss_cfg, update=1,
                           chunk=chunk, autocast_dtype=dtype)
            V._sync(device)
            tag = f"{arm}_{'x'.join(map(str, shape))}"
            out[tag] = {"seconds": time.monotonic() - start, "loss": r["loss"], "aux": r["rows"]["mask"]["aux"],
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
                        if torch.device(device).type == "cuda" else None}
            print("Synthetic step", tag, out[tag], flush=True)
            del opt, model
            gc.collect()
        del rows
    return out


def fit_arm(backend, base, folder, identity, make, chunk, dtype, roles, loss_cfg):
    """New SD1.5 start per arm. Resume only committed epochs for this exact run."""
    arm = identity["arm"]
    if arm not in ARMS or folder.name != arm:
        raise R.IntegrityError("Wrong EXP032 arm folder")
    # Use the exact same validated schedule, draw stream and resume semantics as HR_A0.
    return V.fit_arm(backend, base, folder, identity, make, chunk, dtype, roles,
                     step_fn=partial(train_step, loss_cfg=loss_cfg))


def _check_destination(root, cfg, digest, controls, data_root):
    if root is None:
        raise ValueError("Supply an EXP032 output directory")
    dest = root.resolve()
    if any(p.startswith("EXP-2026-031") for p in dest.parts):
        raise R.IntegrityError("Keep EXP032 outputs outside EXP031")
    for path in (controls, data_root):
        if path is not None and (dest.is_relative_to(path.resolve()) or path.resolve().is_relative_to(dest)):
            raise R.IntegrityError("Use disjoint input and output directories")
    if (root / "run.json").exists():
        prev = V.get(root / "run.json")
        if prev["experiment"] != cfg["experiment"] or prev["design"] != digest:
            raise R.IntegrityError("Different experiment or changed code at destination")


def run(repo, root, *, action, arms=ARMS, data_root=None, bundle_path=None, vae_dir=None, controls=None):
    cfg, design, base, original, digest = configuration(repo)
    if not arms or len(set(arms)) != len(arms) or not set(arms) <= set(ARMS):
        raise ValueError("Select distinct EXP032 arms only")
    if action != "report" and controls is not None:
        raise ValueError("Only --report accepts --controls. Training never reads an EXP031 run.")
    if action == "check":
        print("EXP032", digest, list(ARMS), "steps per arm", base["fit"]["updates"],
              "parent", cfg["parent_design"], flush=True)
        return
    _check_destination(root, cfg, digest, controls, data_root)
    if action == "report":
        return report(root, digest, controls=controls, parent_digest=cfg["parent_design"])
    if action not in ("profile", "run"):
        raise ValueError(action)
    if action == "run":
        if data_root is None:
            raise ValueError("Supply the accepted EXP001 training exports")
        bundle = bundle_path or data_root.parents[1] / original["data"]["soft_cavity_bundle"]["path"]
        if not bundle.is_file():
            raise FileNotFoundError("Missing EXP029 soft cavity bundle")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    name = torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
    cache = Path("/content/exp032_hf")
    make = source(base, device, vae_dir, cache)
    chunk = design["chunk"]["HR"]
    session = {"device": name, "torch": str(torch.__version__), "design": digest, "fit_autocast": str(dtype),
               "arms": list(arms)}
    if action == "profile":
        stats = profile(make, design["profile_shapes"], base["fit"], cfg["loss"], chunk, dtype, device, arms)
        V.put(root / "profiles" / f"{time.time_ns()}.json", {"session": session, "synthetic": stats})
        return stats
    backend = V.Vae030Backend(base, original, repo_root=repo, data_root=data_root, device=device,
                              bundle_path=bundle_path, cache_dir=cache, case_cache=1)
    print("EXP032 verifying PRE locks and the 24 TRAIN references...", flush=True)
    lock, roles = V.cohort(backend, base, original)
    meta = {"experiment": cfg["experiment"], "version": cfg["version"], "design": digest,
            "cohort": lock["lock_sha256"], "roles": roles, "source": base["vae_source"]["files"]}
    V.put(root / "run.json", meta)
    directory = root / "sessions"
    session["cross_device"] = any(V.get(p)["device"] != name for p in directory.glob("*.json"))
    if session["cross_device"]:
        print("CROSS_DEVICE", name)
    V.put(directory / f"{time.time_ns()}.json", session)
    formats = [dict(backend.format_round_trip(V.RGB, a), alias=a) for a in lock["aliases"]]
    if not V.mx.format_gate(formats, original["codec_gate"]["format_image_max_error"])["pass"]:
        raise R.IntegrityError("EXP032 F0 failed")
    for arm in arms:
        identity = {**meta, "arm": arm}
        folder = root / arm
        model = fit_arm(backend, base, folder, identity, make, chunk, dtype, roles, cfg["loss"])
        V.evaluate(backend, model, folder, roles, original, formats, chunk, identity)
        del model
        gc.collect()
        report(root, digest)
