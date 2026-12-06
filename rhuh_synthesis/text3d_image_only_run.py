"""I12 image-only ablation: unchanged PRE/SDF/appearance recipe, no mask stream.

The K1 warm start is explicit. Removing mask loss and joint cross-attention is
not training a model from scratch and does not erase its historical lineage.
All patient data and generated images remain in the private run directory.
"""
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from diffusers.utils.torch_utils import randn_tensor

from . import scaffold_conditioning as SC
from . import scaffold_conditioning_experiment as X
from . import training as T
from .model import encode_pre_image, mask_fractions
from .pilot import halving_batch, release_maps_during_forward
from .representation import crop_forward
from .sampling import decode_images, latent_support
from .scaffold_conditioning_io import write_checked_nifti
from .text3d_gpu_data import _array_sha
from .text3d_gpu_run import (
    _DrawAudit,
    _enable_training_checkpointing,
    _family,
    _json_hash,
    _publish,
    _release,
    _sampler,
    _seed,
    _weights,
)
from .text3d_image_only_data import prepare_image_only_cache
from .text3d_probe import _load_pre, digest, write_json
from .text3d_scenarios import compile_scenario
from .working_grid import crop_image, image_back
from .z_regularization import ar1_noise

ARM = "I12"
VERSION = "text3d-image-only-v1"
__all__ = ["prepare_image_only_cache", "run_image_only_main"]


def _recipe(cfg):
    t, g = cfg["training"], cfg["generation"]
    if (cfg.get("version") != VERSION or t["arms"] != [ARM] or t["steps"] != 500
            or t["checkpoint_steps"] != [250, 500] or t["microbatch"] != 2 or t["accumulation"] != 10
            or t["effective_batch"] != 20 or t["seed"] != 2026 or t["lr"] != 1e-5
            or t["weight_decay"] != .01 or t["positive_probability"] != .5
            or g["scenario_ids"] != ["zero", "requested"] or g["seed"] != 11 or g["rho"] != .9
            or g["t_start"] != 501 or g["num_inference_steps"] != 50 or g["guidance_scale"] != 7.5
            or cfg["source"]["level_f"] != .5 or t.get("image_loss_weight") != .5
            or t.get("separate_overfit_steps") != 0 or set(g["patients"]) != {"T16", "T15"}
            or set(g["command_text"]) != set(g["patients"]) or g["path"] != "sequence"):
        raise ValueError("Image-only recipe differs from the approved I12 ablation")
    for alias, request in g["patients"].items():
        command = compile_scenario(g["command_text"][alias], image_noise_seed=g["seed"])
        magnitude = (command["magnitude_range_mm"] or [command["magnitude_mm"]])[-1]
        if request.get("ret_flag") not in (0, 1) or command["ret_flag"] != request["ret_flag"] or magnitude > 10:
            raise ValueError("Image-only command must agree with its rET flag and stay within 10 mm")


def _loss_batch(unet, cache, items, scheduler, *, rng, generator):
    """One true image batch; only POST MRI posterior sampling and image CFG text."""
    from .text3d_image_only_model import image_only_training_loss

    items = list(items)
    if not items:
        raise ValueError("An image-only training batch cannot be empty")
    records, names, dropped = cache["patients"], [], 0
    fields = {key: [] for key in ("image_mean", "image_logvar", "z_pre", "m_pre", "sdf")}
    for alias, z, _pool in items:
        row = records[alias]
        if not 0 <= int(z) < row["slices"]:
            raise ValueError("Sampler selected a slice outside its image-only cache")
        # Preserve the reference image-prompt dropout draw, including its
        # (single) prompt-variant choice; no mask prompt is used or encoded.
        rng.integers(1)
        drop_image, _ = T.text_dropout(rng)
        names.append("" if drop_image else row["image_prompt"])
        dropped += int(drop_image)
        for key, values in fields.items():
            values.append(row[key][int(z)])
    reference = next(unet.parameters())
    stack = {key: torch.stack(value).to(device=reference.device) for key, value in fields.items()}
    mean, logvar = stack["image_mean"], stack["image_logvar"]
    posterior_noise = randn_tensor(mean.shape, generator=generator, device=mean.device, dtype=mean.dtype)
    clean = ((mean + torch.exp(.5 * logvar) * posterior_noise) * cache["scaling_factor"]).to(reference.dtype)
    text = torch.stack([cache["text"][name] for name in names]).to(reference.device, reference.dtype)
    result = image_only_training_loss(unet, scheduler, clean_image=clean,
                                     z_pre=stack["z_pre"].to(reference.dtype),
                                     m_pre=stack["m_pre"].to(reference.dtype), sdf=stack["sdf"].to(reference.dtype),
                                     encoder_hidden_states=text, generator=generator)
    return result, dropped


def _startup_check(unet, cache, scheduler, cfg):
    t = cfg["training"]
    device = next(unet.parameters()).device
    devices = list(range(torch.cuda.device_count())) if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        _seed(t["seed"])
        items = _sampler(cache, cfg).batch(t["microbatch"])
        unet.train()
        with release_maps_during_forward(unet):
            losses, _ = _loss_batch(unet, cache, items, scheduler,
                                    rng=np.random.default_rng(t["seed"]),
                                    generator=torch.Generator().manual_seed(t["seed"]))
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError("I12 startup loss is non-finite")
            losses["loss"].backward()
        gradients = [p.grad for p in unet.parameters() if p.grad is not None]
        if not gradients or not all(bool(torch.isfinite(value).all()) for value in gradients):
            raise FloatingPointError("I12 startup gradients are missing or non-finite")
        record = {"loss": float(losses["loss"].detach()), "image_mse": float(losses["image_mse"].detach()),
                  "finite_gradients": True, "gradient_tensors": len(gradients), "optimizer_updates": 0,
                  "items_sha256": _json_hash(items), "mask_rows": 0}
        unet.zero_grad(set_to_none=True)
    _release(unet)
    return record


def train_steps(unet, cache, sampler, scheduler, optimizer, *, steps, start_step, accumulation,
                microbatch, rng, generator, log_path, precision="fp32"):
    """Accumulate the unchanged image-loss coefficient; log raw and weighted MSE."""
    if precision not in ("bf16", "fp32") or min(steps, accumulation, microbatch) < 1 or start_step < 0:
        raise ValueError("Invalid image-only training loop settings")
    device_type = next(unet.parameters()).device.type
    unet.train()
    for step in range(start_step + 1, start_step + steps + 1):
        optimizer.zero_grad(set_to_none=True)
        losses, image_mses, dropped = [], [], 0
        for _ in range(accumulation):
            with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=precision == "bf16"):
                result, count = _loss_batch(unet, cache, sampler.batch(microbatch), scheduler,
                                             rng=rng, generator=generator)
            value, mse = float(result["loss"].detach()), float(result["image_mse"].detach())
            if not math.isfinite(value) or not math.isfinite(mse):
                with Path(log_path).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"step": step, "loss": None, "image_mse": None, "finite": False}) + "\n")
                raise FloatingPointError(f"Non-finite I12 image loss at update {step}")
            (result["loss"] / accumulation).backward()
            losses.append(value); image_mses.append(mse); dropped += count
        gradients = [p.grad.detach() for p in unet.parameters() if p.grad is not None]
        if not gradients:
            raise FloatingPointError(f"No I12 gradients at update {step}")
        norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
        if not bool(torch.isfinite(norm)):
            with Path(log_path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"step": step, "loss": float(np.mean(losses)),
                                         "finite": False, "reason": "nonfinite_gradient"}) + "\n")
            raise FloatingPointError(f"Non-finite I12 gradients at update {step}")
        optimizer.step()
        row = {"step": step, "loss": float(np.mean(losses)), "image_mse": float(np.mean(image_mses)),
               "finite": True, "mask_rows": 0, "image_prompt_dropped": dropped,
               "image_rows": microbatch * accumulation, "gradient_norm": float(norm)}
        with Path(log_path).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    return start_step + steps


def _train(cache, cfg, models, make_unet4, k1, output, local, identity, publish, say, baseline_training):
    from .text3d_image_only_model import convert_image_only

    t = cfg["training"]
    expected = _DrawAudit(_sampler(cache, cfg))
    for _ in range(t["steps"] * t["accumulation"]):
        expected.batch(t["microbatch"])
    baseline = {"status": "NOT_PROVIDED", "same_training_noise": False}
    if baseline_training is not None:
        same = (baseline_training.get("draws") == expected.draws
                and baseline_training.get("draws_sha256") == expected.digest.hexdigest()
                and baseline_training.get("exposure_tally") == expected.tally)
        if not same:
            raise ValueError("Available H12 training exposure/draw hashes differ; refusing unmatched I12 training")
        baseline = {"status": "MATCH", "same_training_noise": False,
                    "draws_sha256": baseline_training["draws_sha256"]}
    folder, private = output / "train" / ARM, local / "train" / ARM
    folder.mkdir(parents=True); private.mkdir(parents=True)
    device = next(models["vae"].parameters()).device
    unet = X.build_unet(make_unet4, k1["path"], k1["sha256"], 12, device=device).float()
    optimizer = None
    began = time.perf_counter()
    try:
        conversion = convert_image_only(unet)
        checkpointing = _enable_training_checkpointing(unet)
        startup = _startup_check(unet, cache, models["noise_scheduler"], cfg)
        startup["gradient_checkpointing"] = checkpointing
        _seed(t["seed"])
        sampler = _DrawAudit(_sampler(cache, cfg))
        rng, generator = np.random.default_rng(t["seed"]), torch.Generator().manual_seed(t["seed"])
        optimizer = torch.optim.AdamW((p for p in unet.parameters() if p.requires_grad),
                                     lr=t["lr"], weight_decay=t["weight_decay"])
        precision = "bf16" if device.type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
        log, checkpoints = folder / "train_log.jsonl", {}
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for start, end in ((0, 250), (250, 500)):
            current = start
            while current < end:
                count = min(int(t.get("log_every", 10)), end - current)
                if count < 1:
                    raise ValueError("log_every must be positive")
                with release_maps_during_forward(unet):
                    current = train_steps(unet, cache, sampler, models["noise_scheduler"], optimizer,
                                          steps=count, start_step=current, accumulation=t["accumulation"],
                                          microbatch=t["microbatch"], rng=rng, generator=generator,
                                          log_path=log, precision=precision)
                last = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
                say(f"I12: {current}/500, image MSE={last['image_mse']:.5f}, elapsed={time.perf_counter()-began:.0f}s")
            T.save_checkpoint(private / f"checkpoint-{end:06d}.pt", unet=unet, optimizer=optimizer, step=end,
                              sampler=sampler, rng=rng, generator=generator, config_sha256=identity)
            weight = folder / f"unet_step{end:06d}.pt"
            info = _weights(weight, unet)
            info.update(step=end, draws=sampler.draws, draws_sha256=sampler.digest.hexdigest(),
                        exposure_tally=copy.deepcopy(sampler.tally), full_resume_location="LOCAL_ONLY_SIBLING")
            manifest = folder / f"weights{end}.json"
            write_json(manifest, info); checkpoints[str(end)] = info
            _publish(publish, [weight, manifest, log])
        lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
        if ([row["step"] for row in lines] != list(range(1, 501))
                or not all(row["finite"] and row["mask_rows"] == 0 for row in lines)
                or sampler.draws != 10000):
            raise ValueError("I12 did not complete exactly 500 image-only updates and 10000 draws")
        # A fresh counter on the same cache proves the independent exposure
        # sampler still follows the historical H12 recipe, without a GPU run.
        reference_match = (expected.digest.hexdigest() == sampler.digest.hexdigest()
                           and expected.tally == sampler.tally)
        if not reference_match:
            raise ValueError("I12 exposure draws differ from its frozen TEXT3D sampler")
        result = {"version": VERSION, "status": "COMPLETE", "arm": ARM, "updates": 500,
                  "startup": startup, "conversion": conversion, "changed_parameter_audit": conversion,
                  "mask_rows": 0, "mask_loss": "NOT_APPLICABLE_NO_MASK_STREAM", "image_loss_coefficient": .5,
                  "precision": precision, "seed": t["seed"], "checkpoints": checkpoints,
                  "draws": sampler.draws, "draws_sha256": sampler.digest.hexdigest(),
                  "exposure_tally": sampler.tally, "frozen_sampler_replay_match": reference_match,
                  "historical_H12_draw_comparison": baseline,
                  "training_noise_comparison": "NOT_BIT_IDENTICAL_SINGLE_STREAM_POSTERIOR_NOISE_TIMESTEP_DRAWS",
                  "loss_first_50": float(np.mean([r["loss"] for r in lines[:50]])),
                  "loss_last_50": float(np.mean([r["loss"] for r in lines[-50:]])),
                  "image_mse_first_50": float(np.mean([r["image_mse"] for r in lines[:50]])),
                  "image_mse_last_50": float(np.mean([r["image_mse"] for r in lines[-50:]])),
                  "sdf_column_abs_sum": float(unet.conv_in.weight[:, 11:].detach().abs().sum()),
                  "seconds": time.perf_counter() - began,
                  "peak_gib": torch.cuda.max_memory_allocated()/2**30 if device.type == "cuda" else None}
        write_json(folder / "training.json", result)
        _publish(publish, [folder / "training.json"])
        return result
    finally:
        _release(unet)
        del optimizer, unet
        _release()


class ImageSampler:
    """PRE-only cached conditions; no mask VAE encode, latent or prompt."""
    def __init__(self, family, pre, *, vae, encode_text, batch=2):
        self.family, self.vae = family, vae
        self.indices = list(range(family.zs.start, family.zs.stop))
        def encode(volume):
            grid = np.clip(crop_image(np.asarray(volume, np.float32)[family.zs], family.crop), 0, 1)
            parts = []
            for start in range(0, len(grid), batch):
                value = torch.from_numpy(np.ascontiguousarray(grid[start:start+batch]))[:, None]
                parts.append(encode_pre_image(vae, value).float().cpu())
            return torch.cat(parts)
        self.z_pre, self.source = encode(pre["pre_image"]), encode(family.source)
        labels = crop_forward(pre["pre_label"][family.zs], family.crop).astype(np.uint8)
        self.m_pre = mask_fractions(labels)
        field = crop_forward(family.field[family.zs].astype(np.uint8), family.crop).astype(bool)
        self.edit_region = latent_support(field)
        self.text = {name: e.detach().cpu().float() for name, e in zip(
            [""] + [SC.global_prompts(flag)[0] for flag in (0, 1)],
            encode_text([""] + [SC.global_prompts(flag)[0] for flag in (0, 1)]))}

    def noise(self, seed, rho):
        # Reproduce the historical two-stream random draw and retain precisely
        # its image prefix. The unused innovation tail is never a neural row,
        # target, state or partner; this also preserves AR(1)'s original math.
        eta = torch.randn((2 * len(self.z_pre), *self.z_pre.shape[1:]),
                          generator=torch.Generator().manual_seed(int(seed)))
        return ar1_noise(eta, rho, self.indices)[:len(self.z_pre)].clone()

    def input_record(self, sdf, flag, seed, rho):
        values = {"z_pre": self.z_pre, "m_pre": self.m_pre, "source": self.source,
                  "edit_region": self.edit_region}
        shared = {key: _array_sha(value.numpy()) for key, value in values.items()}
        return {"shared_sha256": _json_hash(shared), "shared_fields": shared,
                "sdf_sha256": _array_sha(np.asarray(sdf)), "prompt": SC.global_prompts(flag)[0],
                "noise_sha256": _array_sha(self.noise(seed, rho).numpy()),
                "slices": [self.indices[0], len(self.indices)], "mask_neural_rows": 0,
                "image_noise_innovations": "EXACT_HISTORICAL_IMAGE_PREFIX", "rho": rho}

    @torch.no_grad()
    def run(self, unet, scheduler, *, sdf, flag, seed, rho, t_start, num_inference_steps,
            guidance_scale, batch, tv=None):
        from .text3d_image_only_model import sample_image_only

        ref = next(unet.parameters()); n = len(self.z_pre)
        expand = lambda text: self.text[text].to(ref.device, ref.dtype)[None].expand(n, -1, -1)
        latents, metadata = sample_image_only(
            unet, scheduler, source=self.source, z_pre=self.z_pre.to(ref.device, ref.dtype),
            m_pre=self.m_pre, sdf=torch.as_tensor(sdf), noise=self.noise(seed, rho), edit_region=self.edit_region,
            embeddings_cond=expand(SC.global_prompts(flag)[0]), embeddings_uncond=expand(""),
            start_timestep=t_start, num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale, batch_size=batch, tv=tv)
        images = np.concatenate([decode_images(self.vae, latents[start:start+batch])
                                 for start in range(0, n, batch)])
        if not np.isfinite(images).all():
            raise FloatingPointError("Non-finite I12 decoded MRI")
        return {"images": images, "sampling": metadata}


def _save_family(folder, family, scenarios):
    folder.mkdir(parents=True)
    path = folder / "family_geometry.npz"
    arrays = {"F": family.field.astype(np.uint8), "weight": family.weight.astype(np.float32),
              "source": family.source.astype(np.float32), "U": family.coverage.astype(np.uint8),
              "core": family.core.astype(np.uint8), "support": family.support.astype(np.uint8)}
    for name in scenarios:
        arrays["R_" + name] = family.conditions[name].R_valid.astype(np.uint8)
        arrays["sdf_latent_" + name] = family.latent[name]
    np.savez_compressed(path, **arrays)
    record = family.record()
    record["exports"] = {"file": path.name, "sha256": digest(path), "array_axes": "ZYX",
                         "keys": sorted(arrays), "sdf_latent_axes": "ZCHW"}
    write_json(folder / "family.json", record)


def save_generation(folder, family, images, sampling):
    """Save MRI/validity only; no synthetic mask is manufactured for exporters."""
    images = np.asarray(images, np.float32)
    if images.shape != (family.slices, family.crop["out_px"], family.crop["out_px"]) or not np.isfinite(images).all():
        raise ValueError("Generated MRI does not fit the frozen working grid")
    folder.mkdir(parents=True)
    frame = image_back(images, family.crop, family.support.shape[1:])
    valid = family.coverage[family.zs].astype(bool)
    source, weight = family.source[family.zs], family.weight[family.zs]
    changed = weight * frame + (1 - weight) * source
    composed = np.where(valid & family.field[family.zs], changed, source).astype(np.float32)
    if not np.isfinite(composed).all():
        raise FloatingPointError("Non-finite I12 composed MRI")
    np.savez_compressed(folder / "raw.npz", images=images)
    np.savez_compressed(folder / "composed.npz", image=composed, validity=valid)
    np.savez_compressed(folder / "context.npz", source=np.asarray(family.source, np.float32))
    # The same pixel-centre mapping as scaffold_conditioning_io.save_geometry,
    # with an image-only payload contract rather than fabricated label arrays.
    crop = family.crop
    mapping = np.diag([crop["pixel_mm"], crop["pixel_mm"], 1., 1.])
    mapping[:3, 3] = [crop["axes"][1]["start"] + .5 * crop["pixel_mm"] - .5,
                      crop["axes"][0]["start"] + .5 * crop["pixel_mm"] - .5, family.start]
    geometry = {"version": "EXP-014-A1-image-only-geometry-v1", "array_axes": "ZYX", "world": "RAS",
                "units": "mm", "frame_shape_zyx": list(family.source.shape),
                "frame_affine_xyz_to_ras": family.frame_affine.tolist(),
                "spacing_xyz_mm": np.linalg.norm(family.frame_affine[:3, :3], axis=0).tolist(),
                "slab_start": int(family.start), "slab_count": int(family.slices),
                "raw_grid_affine_xyz_to_ras": (family.frame_affine @ mapping).tolist(),
                "crop": {"out_px": int(crop["out_px"]), "pixel_mm": float(crop["pixel_mm"]),
                         "starts_yx": [float(a["start"]) for a in crop["axes"]],
                         "pixel_center_mapping": "start + (i + 0.5) * pixel_mm - 0.5"},
                "envelope_sha256": family.sha256(), "synthetic_mask": "NOT_PRODUCED_IMAGE_ONLY",
                "files": {name: digest(folder / name) for name in ("raw.npz", "composed.npz", "context.npz")}}
    write_json(folder / "geometry.json", geometry)
    nifti = folder / "nifti"; nifti.mkdir()
    full = family.source.copy(); full[family.zs] = composed
    validity = np.zeros(family.source.shape, np.uint8); validity[family.zs] = valid
    files = {}
    for name, value, affine, dtype in (
            ("raw_mri", images, np.asarray(geometry["raw_grid_affine_xyz_to_ras"]), np.float32),
            ("composed_mri", full, family.frame_affine, np.float32),
            ("validity", validity, family.frame_affine, np.uint8)):
        path = nifti / (name + ".nii.gz")
        files[path.relative_to(folder).as_posix()] = write_checked_nifti(path, value, affine, dtype)
    meta = {"status": "COMPLETE", "kind": "IMAGE_ONLY_NO_SYNTHETIC_MASK", "sampling": sampling,
            "grid_shape_zyx": list(images.shape), "frame_shape_zyx": list(family.source.shape),
            "files": {**{name: digest(folder / name) for name in
                          ("raw.npz", "composed.npz", "context.npz", "geometry.json")}, **files},
            "synthetic_labels": "NOT_PRODUCED", "Dice": "NA_NO_SYNTHETIC_MASK"}
    write_json(folder / "meta.json", meta)
    return meta


def _generate(cfg, models, make_unet4, k1, training, output, sources, publish, say):
    from .text3d_image_only_model import convert_image_only

    g = cfg["generation"]
    weight = output / "train" / ARM / training["checkpoints"]["500"]["path"]
    if digest(weight) != training["checkpoints"]["500"]["sha256"]:
        raise ValueError("I12 weights changed before generation")
    device = next(models["vae"].parameters()).device
    unet = X.build_unet(make_unet4, k1["path"], k1["sha256"], 12, device=device)
    rows = []
    try:
        convert_image_only(unet)
        unet.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
        unet.eval()
        for alias, request in g["patients"].items():
            case_folder = output / "generation" / ARM / alias
            try:
                pre, source_hash = _load_pre(sources[alias])
                family, commands = _family(pre, cfg, request["ret_flag"], g["command_text"][alias])
                _save_family(case_folder, family, g["scenario_ids"])
                sampler = ImageSampler(family, pre, vae=models["vae"], encode_text=models["encode_text"], batch=g["batch"])
                for scenario in g["scenario_ids"]:
                    row = {"arm": ARM, "case": alias, "scenario": scenario, "seed": g["seed"],
                           "ret_flag": request["ret_flag"], "command": commands[scenario],
                           "source_npz_sha256": source_hash, "family_sha256": family.sha256(),
                           "geometry": family.records[scenario], "synthetic_mask": "NOT_PRODUCED"}
                    rows.append(row)
                    folder = case_folder / scenario / f"seed{g['seed']}"
                    if not family.records[scenario]["valid"]:
                        folder.mkdir(parents=True)
                        row.update(status="INVALID_SCENARIO", reasons=family.records[scenario]["problems"])
                    else:
                        sdf = family.latent[scenario]
                        row["inputs"] = sampler.input_record(sdf, request["ret_flag"], g["seed"], g["rho"])
                        began = time.perf_counter()
                        try:
                            def sample(batch, model=unet, engine=sampler, condition=sdf, flag=request["ret_flag"]):
                                with release_maps_during_forward(model):
                                    return engine.run(model, copy.deepcopy(models["scheduler"]), sdf=condition,
                                                       flag=flag, seed=g["seed"], rho=g["rho"],
                                                       t_start=g["t_start"], num_inference_steps=g["num_inference_steps"],
                                                       guidance_scale=g["guidance_scale"], batch=batch)
                            say(f"I12/{alias}/{scenario}: full family Z extent, seed {g['seed']}")
                            out, used = halving_batch(sample, g["batch"])
                            saved = save_generation(folder, family, out["images"], out["sampling"])
                            row.update(status="COMPLETE", batch=used, saved=saved, seconds=time.perf_counter()-began)
                            del out
                        except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError) as error:
                            folder.mkdir(parents=True, exist_ok=True)
                            row.update(status="FAILED", error=f"{type(error).__name__}: {error}")
                            _release(unet)
                    row["folder"] = folder.relative_to(output).as_posix()
                    write_json(folder / "generation.json", row)
                _publish(publish, [path for path in case_folder.rglob("*") if path.is_file()])
                del sampler, family, pre
                _release(unet)
            except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError) as error:
                for scenario in g["scenario_ids"]:
                    if not any(row["case"] == alias and row["scenario"] == scenario for row in rows):
                        rows.append({"arm": ARM, "case": alias, "scenario": scenario, "status": "FAILED",
                                     "error": f"{type(error).__name__}: {error}"})
                say(f"I12/{alias}: setup failed: {error}")
        return rows
    finally:
        _release(unet)
        del unet
        _release()


def run_image_only_main(*, cfg, cache, cache_report, models, make_unet4, k1, dataset_root,
                        cpu_config, output_dir, local_dir=None, identity=None, baseline_training=None,
                        publish=None, say=print):
    """Train 500 updates and generate the four frozen PRE-only I12 scenarios.

    The launcher owns fresh-run/Drive protection and identity/config files. This
    runner refuses any existing train/generation/report or local-resume folder.
    """
    del dataset_root, cpu_config
    _recipe(cfg)
    output = Path(output_dir).resolve()
    local = Path(local_dir).resolve() if local_dir is not None else output.with_name(output.name + "_local")
    if any((output / name).exists() for name in ("train", "generation", "report.json")) or local.exists():
        raise FileExistsError("Image-only run artifacts exist; choose a new immutable RUN_TAG")
    if set(cache["patients"]) != {f"T{i:02d}" for i in range(1, 25)}:
        raise ValueError("I12 requires exactly the frozen 24 accepted TRAIN aliases")
    if any("mask_mean" in row or "mask_logvar" in row for row in cache["patients"].values()):
        raise ValueError("I12 cache must not contain mask target latents")
    if digest(k1["path"]) != k1["sha256"]:
        raise ValueError("K1 warm-start weights differ from their frozen hash")
    required = {"vae", "encode_text", "scheduler", "noise_scheduler"}
    if not required.issubset(models):
        raise ValueError("Missing image-only model components")
    identity_sha = identity.get("identity_sha256", _json_hash(identity)) if isinstance(identity, dict) else str(identity or _json_hash(cfg))
    output.mkdir(parents=True, exist_ok=True); local.mkdir(parents=True)
    torch.save(cache, local / "image_only_feature_cache.pt")
    public_data = {key: value for key, value in cache_report.items() if key != "private_source_paths"}
    write_json(output / "cache_report.json", public_data)
    _publish(publish, [path for path in (output / "config.json", output / "identity.json", output / "cache_report.json")
                       if path.is_file()])
    report = {"version": VERSION, "status": "RUNNING", "identity_sha256": identity_sha,
              "training": {}, "generation": [], "synthetic_masks": "NOT_PRODUCED",
              "limitations": ["K1 warm start retains historical joint-training lineage.",
                              "TRAIN examples only; no clinical or held-out validation.",
                              "Diffusion training noise is not bit-identical to dual-stream H12."]}
    try:
        training = _train(cache, cfg, models, make_unet4, k1, output, local, identity_sha, publish, say, baseline_training)
        report["training"][ARM] = training
        sources = {alias: Path(path) for alias, path in cache_report["private_source_paths"].items()}
        # The caller may still retain the cache. Remove this runner's references
        # before building the inference UNet; the cache itself is CPU tensors.
        report["generation"] = _generate(cfg, models, make_unet4, k1, training, output, sources, publish, say)
        complete = sum(row["status"] == "COMPLETE" for row in report["generation"])
        report.update(status="COMPLETE" if complete == 4 else "GENERATION_INCOMPLETE",
                      attempted_generations=4, complete_generations=complete)
        write_json(output / "report.json", report)
        _publish(publish, [output / "report.json"])
        return report
    except Exception as error:
        report.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        write_json(output / "failed.json", report)
        _publish(publish, [output / "failed.json"])
        raise
