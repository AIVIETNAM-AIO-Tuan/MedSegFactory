"""Main TEXT3D GPU recipe: matched H11/H12 training, then PRE-only generation.

This is the exploratory main-gpu-v1 amendment, not a reopened historical D2
gate. The legacy weak mask teacher remains a limitation. No separate overfit,
new architecture, loss, learned prior, or automatic timestep fallback is added.
Callers provide already-loaded models; this module never downloads a model.
"""

import base64
import copy
import gc
import hashlib
import html
import inspect
import json
import random
import subprocess
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from . import scaffold_conditioning_experiment as X
from . import training as T
from .e_series import state_dict_sha256
from .localized_wiring import ScenarioSampler
from .overfit import release_attention_maps
from .pilot import halving_batch, release_maps_during_forward
from .scaffold_conditioning_io import export_unit, write_checked_nifti
from .stage3 import tf32_disabled
from .text3d_geometry import PRE_KEYS, build_family
from .text3d_probe import _load_pre, digest, write_json
from .text3d_scenarios import compile_scenario, standard_scenarios


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _publish(callback, paths):
    if callback is not None:
        callback([Path(p) for p in paths])


def _release(unet=None):
    if unet is not None:
        release_attention_maps(unet)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _enable_training_checkpointing(unet):
    """Enable the vendored module/value hook or a current native Diffusers API.

    Our_UNet predates ModelMixin's enable= hook. Its nested blocks read their
    gradient_checkpointing flags directly and invoke torch checkpoint themselves.
    Select by signature rather than swallowing TypeError from model internals.
    """
    if not hasattr(unet, "enable_gradient_checkpointing"):
        return {"enabled": False, "api": "not_exposed", "modules": 0}
    setter = getattr(unet, "_set_gradient_checkpointing", None)
    parameters = inspect.signature(setter).parameters if setter is not None else {}
    if {"module", "value"}.issubset(parameters):
        unet.apply(partial(setter, value=True))
        api = "legacy_module_value"
    else:
        unet.enable_gradient_checkpointing()
        api = "native"
    flags = [module.gradient_checkpointing for module in unet.modules()
             if hasattr(module, "gradient_checkpointing")]
    if not flags or not all(flags):
        raise RuntimeError("Gradient checkpointing did not enable all checkpoint-capable blocks")
    return {"enabled": True, "api": api, "modules": len(flags)}


def _recipe(cfg):
    t, g = cfg["training"], cfg["generation"]
    if (t["arms"] != ["H11", "H12"] or t["steps"] != 500 or t["checkpoint_steps"] != [250, 500]
            or t["separate_overfit_steps"] != 0 or t["microbatch"] * t["accumulation"] != t["effective_batch"]
            or t["effective_batch"] != 20 or t["seed"] != 2026 or t["lr"] != 1e-5
            or t["weight_decay"] != .01 or t["positive_probability"] != .5
            or g["scenario_ids"] != ["zero", "requested"] or g["seed"] != 11 or g["rho"] != .9
            or g["t_start"] != 501 or g["num_inference_steps"] != 50 or g["guidance_scale"] != 7.5
            or g["fixed_mask"] is not False or g["path"] != "sequence"
            or set(g["patients"]) != {"T16", "T15"}
            or set(g.get("command_text", {})) != {"T16", "T15"}):
        raise ValueError("Main GPU recipe differs from the approved main-gpu-v1; use a new amendment")
    for alias, request in g["patients"].items():
        if request.get("ret_flag") not in (0, 1):
            raise ValueError("Each declared patient scenario needs an explicit 0/1 rET flag")
        command = compile_scenario(g["command_text"][alias], image_noise_seed=g["seed"])
        declared_max = (command["magnitude_range_mm"] or [command["magnitude_mm"]])[-1]
        if declared_max > 10 or command["ret_flag"] != request["ret_flag"]:
            raise ValueError("Command must stay within10mm and agree with its declared rET flag")


def _sampler(cache, cfg):
    t = cfg["training"]
    return T.ExposureSampler(X.pools_of(cache), seed=t["seed"], positive_pool_probability=t["positive_probability"],
                             exposure=X.exposure_table(cache))


class _DrawAudit:
    """Incremental digest of actual draws, preserving the sampler checkpoint API."""

    def __init__(self, sampler):
        self.sampler, self.digest, self.draws = sampler, hashlib.sha256(), 0

    def batch(self, size):
        items = self.sampler.batch(size)
        for item in items:
            self.digest.update(json.dumps(item, separators=(",", ":")).encode() + b"\n")
        self.draws += len(items)
        return items

    def __getattr__(self, name):
        return getattr(self.sampler, name)


def _startup_check(unet, cache, scheduler, cfg, spatial_key):
    """One finite forward/backward without optimizer update or advancing arm RNGs."""
    t = cfg["training"]
    device = next(unet.parameters()).device
    devices = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        _seed(t["seed"])
        trial = _sampler(cache, cfg).batch(t["microbatch"])
        unet.train()
        with release_maps_during_forward(unet):
            loss = T.train_step(unet, cache, trial, scheduler, rng=np.random.default_rng(t["seed"]),
                                generator=torch.Generator().manual_seed(t["seed"]), spatial_key=spatial_key)
            if not torch.isfinite(loss):
                raise FloatingPointError("Startup loss is not finite")
            loss.backward()
        grads = [p.grad for p in unet.parameters() if p.grad is not None]
        if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
            raise FloatingPointError("Startup gradients are missing or non-finite")
        result = {"loss": float(loss.detach()), "finite_gradients": True, "gradient_tensors": len(grads),
                  "optimizer_updates": 0, "items_sha256": _json_hash(trial)}
        unet.zero_grad(set_to_none=True)
        # A fixed posterior-mean epsilon fixture is also compared across fresh arms.
        patient, z, _ = trial[0]
        spatial = cache["patients"][patient]["sdf"][[z]] if spatial_key else None
        batch = X.fixture_batch(cache, patient, [z], timestep=501, seed=t["seed"], device=device,
                                dtype=torch.float32, scheduler=scheduler, spatial=spatial)
        keys = ("noisy_image", "noisy_mask", "z_pre", "m_pre", "image_text", "mask_text")
        unet.eval()
        with torch.no_grad(), tf32_disabled(), release_maps_during_forward(unet):
            eps = X.eps_forward(unet, *(batch[k] for k in keys), 501).detach().float().cpu()
        if not torch.isfinite(eps).all():
            raise FloatingPointError("Startup epsilon is not finite")
    _release(unet)
    return result, eps


def _weights(path, unet):
    """Small state-dict checkpoint, read back before its manifest is published."""
    if path.exists():
        raise FileExistsError(path)
    state = {k: v.detach().cpu() for k, v in unet.state_dict().items()}
    partial = path.with_name(path.name + ".partial")
    torch.save(state, partial)
    partial.replace(path)
    check = torch.load(path, map_location="cpu", weights_only=True)
    if set(check) != set(state) or any(not torch.equal(check[k], state[k]) for k in state):
        raise ValueError("Compact checkpoint readback differs")
    return {"path": str(path.name), "sha256": digest(path), "state_sha256": state_dict_sha256(unet)}


def _train_arm(arm, *, cache, cfg, models, make_unet4, k1, output, local, identity, publish, say,
               reference_epsilon=None):
    t = cfg["training"]
    folder, private = output / "train" / arm, local / "train" / arm
    folder.mkdir(parents=True)
    private.mkdir(parents=True)
    device = next(models["vae"].parameters()).device
    channels, spatial = (11, None) if arm == "H11" else (12, "sdf")
    unet = X.build_unet(make_unet4, k1["path"], k1["sha256"], channels, device=device).float()
    optimizer = None
    began = time.perf_counter()
    try:
        checkpointing = _enable_training_checkpointing(unet)
        startup, eps = _startup_check(unet, cache, models["noise_scheduler"], cfg, spatial)
        startup["gradient_checkpointing"] = checkpointing
        if reference_epsilon is not None:
            difference = float((eps-reference_epsilon).abs().max())
            scale = float(reference_epsilon.abs().max())
            relative = difference / max(scale, 1e-12)
            zero = bool((unet.conv_in.weight[:, 11:] == 0).all())
            startup["zero_column_parity"] = {"max_abs": difference, "relative": relative,
                                             "added_column_zero": zero, "tolerance": 1e-5}
            if not zero or relative > 1e-5:
                raise ValueError("Fresh H12 does not reproduce H11 with its zero spatial column")
        _seed(t["seed"])
        sampler = _DrawAudit(_sampler(cache, cfg))
        rng, generator = np.random.default_rng(t["seed"]), torch.Generator().manual_seed(t["seed"])
        optimizer = torch.optim.AdamW(unet.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        precision = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
        log = folder / "train_log.jsonl"
        checkpoints = {}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for start, end in ((0, 250), (250, 500)):
            say(f"{arm}: main training {start+1}–{end}; effective batch {t['effective_batch']}, {precision}")
            current = start
            while current < end:
                count = min(int(t.get("log_every", 10)), end-current)
                if count < 1:
                    raise ValueError("log_every must be positive")
                with release_maps_during_forward(unet):
                    step = T.train(unet, cache, sampler, models["noise_scheduler"], optimizer, steps=count,
                                   start_step=current, accumulation=t["accumulation"], microbatch=t["microbatch"],
                                   rng=rng, generator=generator, log_path=log, precision=precision,
                                   config_sha256=identity, spatial_key=spatial)
                if step != current+count:
                    raise ValueError("Training returned a wrong progress-step count")
                current = step
                last = json.loads(log.read_text().splitlines()[-1])
                say(f"{arm}: {step}/500, loss={last['loss']:.5f}, elapsed={time.perf_counter()-began:.0f}s")
            if step != end:
                raise ValueError("Training returned a wrong global optimizer step")
            # Full AdamW/RNG state stays local and is never passed to the publisher.
            T.save_checkpoint(private/f"checkpoint-{end:06d}.pt", unet=unet, optimizer=optimizer, step=end,
                              sampler=sampler, rng=rng, generator=generator, config_sha256=identity)
            weight = folder/f"unet_step{end:06d}.pt"
            info = _weights(weight, unet)
            info.update(step=end, draws=sampler.draws, draws_sha256=sampler.digest.hexdigest(),
                        exposure_tally=copy.deepcopy(sampler.tally), full_resume_location="LOCAL_ONLY_SIBLING")
            manifest = folder/f"weights{end}.json"
            write_json(manifest, info)
            checkpoints[str(end)] = info
            _publish(publish, [weight, manifest, log])
        lines = [json.loads(v) for v in log.read_text().splitlines() if v.strip()]
        if ([row["step"] for row in lines] != list(range(1, 501))
                or not all(row["finite"] for row in lines)):
            raise ValueError("Training log is not exactly 500 finite optimizer updates")
        result = {"status": "COMPLETE", "arm": arm, "updates": 500, "separate_overfit_updates": 0,
                  "seed": t["seed"], "precision": precision, "startup": startup,
                  "draws": sampler.draws, "draws_sha256": sampler.digest.hexdigest(),
                  "exposure_tally": sampler.tally, "checkpoints": checkpoints,
                  "loss_first_50": float(np.mean([r["loss"] for r in lines[:50]])),
                  "loss_last_50": float(np.mean([r["loss"] for r in lines[-50:]])),
                  "sdf_column_abs_sum": float(unet.conv_in.weight[:, 11:].detach().abs().sum()) if spatial else None,
                  "seconds": time.perf_counter()-began,
                  "peak_gib": torch.cuda.max_memory_allocated()/2**30 if device.type == "cuda" else None}
        write_json(folder/"training.json", result)
        _publish(publish, [folder/"training.json"])
        return result, eps
    finally:
        release_attention_maps(unet)
        del optimizer, unet
        _release()


def _family(pre, cfg, flag, command_text=None):
    # Both flags have identical geometry; only the semantic presence text changes.
    scenarios = standard_scenarios(cfg["generation"]["initial_family_magnitudes_mm"], ret_flag=flag,
                                   image_noise_seed=cfg["generation"]["seed"])
    if command_text is not None:
        command = compile_scenario(command_text, image_noise_seed=cfg["generation"]["seed"])
        declared_max = (command["magnitude_range_mm"] or [command["magnitude_mm"]])[-1]
        if command["ret_flag"] != flag or declared_max > 10:
            raise ValueError("Requested command conflicts with its semantic flag or exceeds10mm")
        scenarios["requested"] = command
    g = cfg["geometry"]
    geometry_cfg = {"geometry": g, "representation": {k: g[k] for k in ("crop_mm", "out_px", "cell")},
                    "source": cfg["source"]}
    family = build_family({k: pre[k] for k in PRE_KEYS}, scenarios, cfg=geometry_cfg)
    # ScenarioSampler's historical envelope API only needs this key collection.
    family.q_set = tuple(family.latent)
    return family, scenarios


def _figures(folder, family, out):
    """Clean and label-overlay views; slice choice uses PRE core only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .working_grid import image_back, labels_back

    centre = np.rint(np.argwhere(family.core).mean(axis=0)).astype(int)
    z, y, x = centre
    raw_image = family.source.copy()
    raw_label = np.zeros(family.core.shape, np.uint8)
    raw_image[family.zs] = image_back(out["images"], family.crop, family.core.shape[1:])
    raw_label[family.zs] = labels_back(out["labels"], family.crop, family.core.shape[1:])
    with np.load(folder/"composed.npz") as f:
        composed, labels = family.source.copy(), np.zeros(family.core.shape, np.uint8)
        composed[family.zs], labels[family.zs] = f["image"], f["labels"]
    views = (lambda a: a[z, :, ::-1], lambda a: a[:, y, ::-1], lambda a: a[:, :, x])
    pngs = []
    for overlay in (False, True):
        fig, axes = plt.subplots(3, 3, figsize=(11, 10), facecolor="black")
        for row, (name, image, label) in enumerate((("PRE-derived source", family.source, None),
                                                   ("Raw decoded MRI", raw_image, raw_label),
                                                   ("Composed MRI", composed, labels))):
            for col, (plane, view) in enumerate(zip(("axial", "coronal", "sagittal"), views)):
                ax = axes[row, col]; ax.imshow(view(image), cmap="gray", vmin=0, vmax=1, origin="lower")
                if overlay and label is not None:
                    for cls, color in ((1, "cyan"), (2, "lime"), (3, "yellow")):
                        mask = view(label == cls)
                        if mask.any() and not mask.all():
                            ax.contour(mask, levels=[.5], colors=[color], linewidths=.6)
                ax.set_title(f"{name} | {plane}", color="white", fontsize=9); ax.axis("off")
        fig.suptitle(f"{folder.parent.parent.name} / {folder.parent.name} / {folder.name} | PRE-selected ZYX {centre.tolist()}",
                     color="white", fontsize=10)
        fig.tight_layout()
        path = folder/("overlay.png" if overlay else "clean.png")
        fig.savefig(path, dpi=110, facecolor=fig.get_facecolor()); plt.close(fig); pngs.append(path)
    return pngs


def _save_generation(folder, family, out, sampler):
    folder.mkdir(parents=True)
    meta = X.save_plain_unit(folder, family, out, sampler, portable=True)
    export = export_unit(folder)
    geometry = json.loads((folder/"geometry.json").read_text())
    raw_affine = np.asarray(geometry["raw_grid_affine_xyz_to_ras"])
    raw_files = {}
    for name, array, dtype in (("raw_mri", out["images"], np.float32), ("raw_labels", out["labels"], np.uint8)):
        path = folder/"nifti"/(name+".nii.gz")
        raw_files[path.name] = write_checked_nifti(path, array, raw_affine, dtype)
    pngs = _figures(folder, family, out)
    return dict(meta, export=export, raw_export=raw_files, figures=[p.name for p in pngs])


def _generate(arm, *, cfg, models, make_unet4, k1, training, output, sources, publish, say):
    g = cfg["generation"]
    weight = output/"train"/arm/training["checkpoints"]["500"]["path"]
    if digest(weight) != training["checkpoints"]["500"]["sha256"]:
        raise ValueError("Final training weights changed before generation")
    device = next(models["vae"].parameters()).device
    unet = X.build_unet(make_unet4, k1["path"], k1["sha256"], 11 if arm == "H11" else 12, device=device)
    rows = []
    try:
        unet.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
        unet.eval()
        for alias, request in g["patients"].items():
            try:
                pre, source_hash = _load_pre(sources[alias])
                family, commands = _family(pre, cfg, request["ret_flag"], g["command_text"][alias])
                family_path = output/"generation"/arm/alias/"family.json"
                family_path.parent.mkdir(parents=True)
                write_json(family_path, family.record())
                valid = [name for name in g["scenario_ids"] if family.records[name]["valid"]]
                sampler = (ScenarioSampler(family, pre, vae=models["vae"], encode_text=models["encode_text"],
                                           codec=models["codec"], batch=g["batch"]) if valid else None)
                for name in g["scenario_ids"]:
                    row = {"arm": arm, "case": alias, "scenario": name, "ret_flag": request["ret_flag"],
                           "source_npz_sha256": source_hash, "family_sha256": family.sha256(),
                           "command": commands[name], "geometry": family.records[name]}
                    rows.append(row)
                    if not family.records[name]["valid"]:
                        row.update(status="INVALID_SCENARIO", reasons=family.records[name]["problems"])
                        say(f"{arm}/{alias}/{name}: invalid PRE geometry; retained without generation")
                        continue
                    sdf = None if arm == "H11" else sampler.sdf[name]
                    row["inputs"] = sampler.input_record(sdf, request["ret_flag"], g["seed"], g["rho"])
                    began = time.perf_counter()
                    try:
                        def sample(batch, model=unet, engine=sampler, condition=sdf, flag=request["ret_flag"]):
                            with release_maps_during_forward(model):
                                return engine.run(model, copy.deepcopy(models["scheduler"]), sdf=condition,
                                                   flag=flag, seed=g["seed"], rho=g["rho"],
                                                   t_start=g["t_start"], num_inference_steps=g["num_inference_steps"],
                                                   guidance_scale=g["guidance_scale"], batch=batch, path=g["path"])
                        say(f"{arm}/{alias}/{name}: full family Z extent, seed {g['seed']}")
                        out, used = halving_batch(sample, g["batch"])
                        folder = family_path.parent/name
                        row.update(status="COMPLETE", batch=used, saved=_save_generation(folder, family, out, sampler),
                                   seconds=time.perf_counter()-began)
                        write_json(folder/"generation.json", row)
                        del out
                    except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError) as error:
                        row.update(status="FAILED", error=f"{type(error).__name__}: {error}")
                        say(f"{arm}/{alias}/{name}: {row['error']}")
                        _release(unet)
                # Publish the completed patient/arm group once, including its family record.
                _publish(publish, [p for p in family_path.parent.rglob("*") if p.is_file()])
                del sampler, family, pre
                _release(unet)
            except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError) as error:
                for name in g["scenario_ids"]:
                    if not any(r["case"] == alias and r["scenario"] == name for r in rows):
                        rows.append({"arm": arm, "case": alias, "scenario": name, "status": "FAILED",
                                     "error": f"{type(error).__name__}: {error}"})
                say(f"{arm}/{alias}: generation setup failed: {error}")
        return rows
    finally:
        release_attention_maps(unet)
        del unet
        _release()


def _gallery(output, rows):
    body = ["<!doctype html><meta charset='utf-8'><title>TEXT3D main GPU</title>",
            "<style>body{background:#171717;color:#eee;font-family:sans-serif}img{max-width:100%}</style>",
            "<h1>TEXT3D exploratory main run</h1><p>Synthetic scenarios; legacy weak mask teacher; no clinical validation.</p>"]
    for row in rows:
        label = f"{row['arm']} / {row['case']} / {row['scenario']} / {row['status']}"
        body.append("<h2>"+html.escape(label)+"</h2>")
        if row["status"] == "COMPLETE":
            folder = output/"generation"/row["arm"]/row["case"]/row["scenario"]
            for name in row["saved"]["figures"]:
                encoded = base64.b64encode((folder/name).read_bytes()).decode("ascii")
                body.append("<img alt='"+html.escape(name)+"' src='data:image/png;base64,"+encoded+"'>")
        else:
            body.append("<p>"+html.escape(str(row.get("error", row.get("reasons", []))))+"</p>")
    path = output/"gallery_standalone.html"
    with path.open("x", encoding="utf-8") as f:
        f.write("\n".join(body))
    return path


def _generation_comparability(rows):
    """Report actual control comparability, including OOM batch fallbacks."""
    result = []
    for alias in ("T16", "T15"):
        for command in ("zero", "requested"):
            paired = {row["arm"]: row for row in rows if row["case"] == alias and row["scenario"] == command}
            row = {"case": alias, "scenario": command, "both_complete": all(
                paired.get(arm, {}).get("status") == "COMPLETE" for arm in ("H11", "H12"))}
            if row["both_complete"]:
                a, b = paired["H11"], paired["H12"]
                row.update(shared_inputs_equal=all(a["inputs"][key] == b["inputs"][key] for key in
                                                   ("shared_sha256", "noise_sha256", "prompts", "slices")),
                           family_equal=a["family_sha256"] == b["family_sha256"],
                           batch_equal=a["batch"] == b["batch"], batches={arm: paired[arm]["batch"] for arm in paired})
                row["matched_control"] = row["shared_inputs_equal"] and row["family_equal"] and row["batch_equal"]
                if not row["batch_equal"]:
                    row["warning"] = "OOM fallback batches differ; numerical control is not strictly matched"
            else:
                row["matched_control"] = False
            result.append(row)
    return result


def run_gpu_main(dataset_root, bundle_path, output_dir, *, make_unet4, models, k1, cfg=None,
                 repo_root=None, publish=None, say=print):
    """Run the approved main recipe in a fresh immutable directory.

    ``publish(paths)`` is called after cache preparation, each compact checkpoint
    and each saved generation. The sibling ``<run>_local`` contains the private
    feature cache and full optimizer/RNG checkpoints and is never published.
    Existing completed or partial run directories are refused; choose a new tag.
    """
    from .text3d_gpu_data import load_bundle, load_gpu_config, prepare_gpu_cache

    repo = Path(repo_root or Path(__file__).resolve().parents[1])
    cfg = load_gpu_config(repo_root=repo) if cfg is None else copy.deepcopy(cfg)
    _recipe(cfg)
    output = Path(output_dir).resolve()
    local = output.with_name(output.name+"_local")
    if (output.exists() and (not output.is_dir() or any(output.iterdir()))) or local.exists():
        raise FileExistsError("Run or local checkpoint directory exists; choose a new immutable RUN_TAG")
    required = {"vae", "encode_text", "codec", "scheduler", "noise_scheduler"}
    if not required.issubset(models):
        raise ValueError("Missing model components: "+str(sorted(required-set(models))))
    if digest(k1["path"]) != k1["sha256"]:
        raise ValueError("K1 weights differ from their frozen hash")
    bundle = load_bundle(bundle_path)
    code = ("text3d_gpu_run.py", "text3d_gpu_data.py", "text3d_geometry.py", "text3d_scenarios.py",
            "training.py", "model.py", "codec.py", "localized_wiring.py", "sampling.py",
            "scaffold_conditioning.py", "scaffold_conditioning_experiment.py", "scaffold_conditioning_io.py",
            "representation.py", "working_grid.py", "z_regularization.py", "cavity_level.py", "scaffold.py",
            "pilot.py", "overfit.py", "e_series.py", "text3d_probe.py", "stage3.py", "text.py")
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, text=True, capture_output=True, check=False)
    identity = {"version": "text3d-main-gpu-v1", "config": cfg, "bundle_sha256": bundle.sha256,
                "k1_sha256": k1["sha256"], "k1_lineage_sha256": k1["lineage_sha256"],
                "code_sha256": {name: digest(repo/"rhuh_synthesis"/name) for name in code},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None,
                "environment": {"torch": torch.__version__, "numpy": np.__version__,
                                "cuda": torch.version.cuda},
                "local_only_files": "feature cache and full optimizer/RNG checkpoints in sibling run_local",
                "historical_parent_gate": "UNCHANGED; new main-gpu-v1 exploratory amendment, not a parent PASS"}
    identity_hash = _json_hash(identity)
    output.mkdir(parents=True, exist_ok=True); local.mkdir(parents=True)
    write_json(output/"identity.json", dict(identity, identity_sha256=identity_hash))
    write_json(output/"config.json", cfg)
    report = {"status": "RUNNING", "identity_sha256": identity_hash, "training": {}, "generation": [],
              "limitations": ["Legacy weak-p mask teacher is not complete cavity GT.",
                              "TRAIN examples only; no held-out or clinical validation.",
                              "Text is semantic; numerical displacement enters through the SDF in H12."]}
    try:
        text_config = cfg.get("text_config") or json.loads((repo/"configs/experiments/EXP-2026-001.json").read_text())["text"]
        cache, data_report = prepare_gpu_cache(dataset_root, bundle_path, models["vae"], models["encode_text"],
                                               text_config, cfg, repo_root=repo, say=say)
        if set(cache["patients"]) != {f"T{i:02d}" for i in range(1, 25)}:
            raise ValueError("Prepared cache does not contain exactly the frozen24 TRAIN aliases")
        torch.save(cache, local/"feature_cache.pt")
        public_data = {k: v for k, v in data_report.items() if k != "private_source_paths"}
        write_json(output/"cache_report.json", public_data)
        _publish(publish, [output/"identity.json", output/"config.json", output/"cache_report.json"])
        reference_eps = None
        for arm in cfg["training"]["arms"]:
            result, eps = _train_arm(arm, cache=cache, cfg=cfg, models=models, make_unet4=make_unet4, k1=k1,
                                     output=output, local=local, identity=identity_hash, publish=publish, say=say,
                                     reference_epsilon=reference_eps)
            report["training"][arm] = result
            if arm == "H11":
                reference_eps = eps
        a, b = (report["training"][arm] for arm in ("H11", "H12"))
        if (a["draws_sha256"] != b["draws_sha256"] or a["draws"] != b["draws"]
                or a["draws"] != cfg["training"]["steps"]*cfg["training"]["effective_batch"]
                or a["exposure_tally"] != b["exposure_tally"]):
            raise ValueError("Actual H11/H12 training draws/exposures differ")
        report["matched_draws"] = {"pass": True, "draws_per_arm": a["draws"], "sha256": a["draws_sha256"]}
        sources = {key: Path(path) for key, path in data_report["private_source_paths"].items()}
        del cache, reference_eps
        _release()
        for arm in cfg["training"]["arms"]:
            report["generation"].extend(_generate(arm, cfg=cfg, models=models, make_unet4=make_unet4, k1=k1,
                                                   training=report["training"][arm], output=output, sources=sources,
                                                   publish=publish, say=say))
        report["generation_comparability"] = _generation_comparability(report["generation"])
        completed = sum(row["status"] == "COMPLETE" for row in report["generation"])
        report.update(status="COMPLETE" if completed == 8 else "COMPLETE_WITH_GENERATION_FAILURES",
                      attempted_outputs=8, completed_outputs=completed)
        gallery = _gallery(output, report["generation"])
        write_json(output/"report.json", report)
        _publish(publish, [output/"report.json", gallery])
        return report
    except Exception as error:
        report.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        write_json(output/"failed.json", report)
        _publish(publish, [output/"failed.json"])
        raise
