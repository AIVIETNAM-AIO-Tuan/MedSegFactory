"""Bounded EXP018 TRAIN-only joint pixel pilot; private immutable run artifacts."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .joint_pixel3d import JointPixelUNet, cosine_schedule, ddim_sample, training_loss
from .joint_pixel_data import load_pilot_data
from .joint_pixel_metrics import evaluate_capacity, score_pair


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def serializable(value):
    if isinstance(value, dict):
        return {str(k): serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(serializable(value), stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_config(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if cfg["id"] != "EXP-2026-018" or cfg["version"] != "joint-voxel-capacity-v1":
        raise ValueError("Unexpected pilot config")
    if cfg["wall_budget_seconds"] > 7200:
        raise ValueError("Local budget exceeds authorized two hours")
    if cfg["patch_shape"] != [16, 48, 48] or cfg["sample_seeds"] != [11, 22, 33]:
        raise ValueError("Frozen patch/seeds changed; create a new protocol version")
    return cfg


def make_tensors(patches, device):
    image = torch.from_numpy(np.stack([p["post"] for p in patches])).float().to(device)
    labels = torch.from_numpy(np.stack([p["label"] for p in patches])).long().to(device)
    condition = torch.from_numpy(np.stack([
        np.concatenate([p["pre"], p["coarse"]], axis=0) for p in patches
    ])).float().to(device)
    valid = torch.from_numpy(np.stack([p["valid"] for p in patches])).bool().to(device)
    presence = torch.tensor([[p["scenario_presence"]] for p in patches], device=device).float()
    return image, labels, condition, valid, presence


def class_weights(labels, valid, cap):
    hist = torch.bincount(labels[valid], minlength=4).float()
    weights = torch.sqrt(hist.sum() / (4 * hist.clamp_min(1))).clamp(max=cap)
    # Normalize over observed classes; absent ID1 remains a competing output, never a fabricated target.
    weights = weights / weights[hist > 0].mean()
    return weights, hist


def _checkpoint(path, model, optimizer, step, generator, identity):
    if path.exists():
        raise FileExistsError(path)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                "generator": generator.get_state(), "torch_rng": torch.get_rng_state(),
                "identity": identity}, path)


def _save_nifti(path, array_zyx, affine, *, labels=False):
    import nibabel as nib
    data = np.asarray(array_zyx, dtype=np.uint8 if labels else np.float32)
    if data.ndim == 4:
        data = data[0]
    image = nib.Nifti1Image(data.transpose(2, 1, 0), np.asarray(affine, float))
    image.set_qform(affine, code=1)
    image.set_sform(affine, code=1)
    image.header.set_xyzt_units("mm")
    nib.save(image, str(path))
    reread = nib.load(str(path))
    if not np.allclose(reread.affine, affine, atol=1e-5) or reread.shape != data.transpose(2, 1, 0).shape:
        raise ValueError("Saved NIfTI geometry mismatch")


def _small_masks(patch):
    for key in ("small_component_masks", "complete_small_component_masks", "complete_component_masks"):
        if key in patch:
            return patch[key]
    if "small_complete_mask" in patch:
        from scipy import ndimage
        lab, count = ndimage.label(patch["small_complete_mask"])
        return [lab == i for i in range(1, count + 1)]
    return None


def _plot(run, patches, predictions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for row, p in enumerate(patches):
        ret = p["label"] == 3
        z = int(np.argmax(ret.sum(axis=(1, 2)))) if ret.any() else len(ret) // 2
        pred = predictions[(p["alias"], 11)]
        ims = [p["pre"][0, z], p["post"][0, z], pred["image"][0, z], p["label"][z], pred["labels"][z]]
        for col, im in enumerate(ims):
            axes[row, col].imshow(im, cmap="gray" if col < 3 else "viridis", vmin=0, vmax=1 if col < 3 else 3)
            axes[row, col].set_axis_off()
            axes[row, col].set_title(["PRE", "Real POST target", "Generated seed11", "Real target IDs", "Generated IDs"][col])
        axes[row, 0].set_ylabel(p["alias"])
    fig.suptitle("EXP018: two TRAIN patches; capacity only; synthetic outputs")
    fig.tight_layout()
    fig.savefig(run / "preview_seed11.png", dpi=140)
    plt.close(fig)


def run_pilot(config_path, data_root, out, *, device="cpu", benchmark_path=None):
    cfg = load_config(config_path)
    started = time.perf_counter()
    torch.set_num_threads(cfg["cpu_threads"])
    torch.manual_seed(cfg["train_seed"])
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    run = Path(out)
    run.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    sources = {str(p.relative_to(root)): sha256(p) for p in [
        root / "rhuh_synthesis" / name for name in
        ["joint_pixel3d.py", "joint_pixel_data.py", "joint_pixel_metrics.py", "joint_pixel_run.py"]
    ]}
    identity = {"run_id": run.name, "config_sha256": sha256(config_path), "source_sha256": sources,
                "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                "torch": torch.__version__, "python": platform.python_version(), "device": device,
                "scope": "Two TRAIN subjects, one patch each; fit capacity only", "cuda_available": torch.cuda.is_available()}
    write_json(run / "identity.json", identity)
    write_json(run / "config.json", cfg)
    if benchmark_path:
        benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
        write_json(run / "benchmark.json", benchmark)
    data = load_pilot_data(data_root, patch_shape=tuple(cfg["patch_shape"]))
    patches = data["patches"]
    if len(patches) != 2 or {p["alias"] for p in patches} != {"P1", "N1"}:
        raise ValueError("Pilot requires exactly P1 and N1 TRAIN patches")
    write_json(run / "data_provenance_private.json", data["provenance"])
    write_json(run / "data_summary.json", data["summary"])
    for p in patches:
        np.savez_compressed(run / (p["alias"] + "_reference.npz"),
                            pre=p["pre"], post=p["post"], label=p["label"], coarse=p["coarse"],
                            valid=p["valid"], affine=p["patch_affine"])
    baselines = []
    for p in patches:
        shifted = np.zeros_like(p["label"])
        shifted[..., 2:] = p["label"][..., :-2]
        controls = [("PRE_copy_empty_mask", p["pre"], np.zeros_like(p["label"])),
                    ("constant_PRE_mean_empty_mask", np.full_like(p["pre"], p["pre"][0][p["valid"]].mean()),
                     np.zeros_like(p["label"])),
                    ("ORACLE_READOUT_ONLY_real_POST_shifted_label_2mm", p["post"], shifted)]
        for name, baseline_image, baseline_label in controls:
            baselines.append({"alias": p["alias"], "baseline": name, **score_pair(
                baseline_image, baseline_label, p["post"], p["label"], p["pre"], p["valid"],
                complete_component_masks=_small_masks(p))})
    write_json(run / "baseline_preflight.json", baselines)
    image, labels, condition, valid, presence = make_tensors(patches, device)
    model = JointPixelUNet(base_channels=cfg["width"], condition_channels=2, presence_channels=1).to(device)
    alphas = cosine_schedule(cfg["timesteps"]).to(device)
    weights, hist = class_weights(labels, valid, cfg["class_weight_cap"])
    write_json(run / "training_contract.json", {"class_counts": hist.cpu().tolist(), "class_weights": weights.cpu().tolist(),
               "parameters": sum(p.numel() for p in model.parameters()), "last_alpha_bar": float(alphas[-1]),
               "presence": presence.cpu().tolist(), "presence_semantics": "requested TRAIN-fit scenario, never fine POST mask"})
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])
    generator = torch.Generator(device=device).manual_seed(cfg["train_seed"])
    # Measure real backward + optimizer steps before committing to the full bounded run.
    durations = []
    log = []
    completed = 0
    model.train()
    for step in range(1, cfg["train_steps"] + 1):
        if time.perf_counter() - started > cfg["wall_budget_seconds"] - cfg["runtime_reserve_seconds"]:
            _checkpoint(run / f"checkpoint_step{completed:06d}_incomplete.pt", model, optimizer, completed, generator, identity)
            write_json(run / "status.json", {"status": "INCOMPLETE", "reason": "wall budget", "completed_steps": completed})
            return
        tick = time.perf_counter()
        t = torch.randint(0, cfg["timesteps"], (2,), generator=generator, device=device)
        noise = torch.randn((2, 5, *cfg["patch_shape"]), generator=generator, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = training_loss(model, image, labels, condition, presence, alphas=alphas, timesteps=t,
                             noise=noise, valid=valid[:, None], class_weights=weights)
        if not torch.isfinite(loss["loss"]):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        loss["loss"].backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        durations.append(elapsed)
        completed = step
        if step == 20:
            per_step = float(np.median(durations[5:]))
            projection = cfg["runtime_safety_factor"] * (per_step * cfg["train_steps"] + per_step * cfg["sample_steps"] * 3) + cfg["runtime_reserve_seconds"]
            write_json(run / "runtime_projection.json", {"median_step_seconds": per_step,
                       "conservative_total_seconds": projection, "budget_seconds": cfg["wall_budget_seconds"],
                       "measured_warmup_steps": 20})
            print(json.dumps({"profile_seconds_per_update": per_step, "projected_minutes": projection / 60}), flush=True)
            if projection > cfg["wall_budget_seconds"]:
                _checkpoint(run / "checkpoint_step000020_profile_only.pt", model, optimizer, step, generator, identity)
                write_json(run / "status.json", {"status": "COLAB_REQUIRED", "reason": "measured projection exceeds local budget"})
                return
        if step == 1 or step % 100 == 0:
            row = {"step": step, **{k: float(v.detach()) for k, v in loss.items()}, "grad_norm": float(grad),
                   "elapsed_seconds": time.perf_counter() - started}
            log.append(row)
            with (run / "training.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    final_path = run / f"checkpoint_step{completed:06d}.pt"
    _checkpoint(final_path, model, optimizer, completed, generator, identity)
    reloaded = JointPixelUNet(base_channels=cfg["width"], condition_channels=2, presence_channels=1).to(device)
    state = torch.load(final_path, map_location=device, weights_only=False)
    reloaded.load_state_dict(state["model"])
    if any(not torch.equal(v, reloaded.state_dict()[k]) for k, v in model.state_dict().items()):
        raise AssertionError("Checkpoint reload mismatch")
    model = reloaded.eval()
    results, predictions = [], {}
    for seed in cfg["sample_seeds"]:
        if time.perf_counter() - started >= cfg["wall_budget_seconds"]:
            write_json(run / "status.json", {"status": "INCOMPLETE", "reason": "sampling wall budget"})
            return
        rng = torch.Generator(device=device).manual_seed(seed)
        with torch.inference_mode():
            sample = ddim_sample(model, condition, presence, alphas=alphas, steps=cfg["sample_steps"], generator=rng)
        for i, p in enumerate(patches):
            im = sample["image"][i].cpu().numpy()
            lab = sample["labels"][i].cpu().numpy()
            probs = sample["mask_probs"][i].cpu().numpy()
            dest = run / f'{p["alias"]}_seed{seed}.npz'
            np.savez_compressed(dest, image=im, labels=lab, mask_probs=probs, affine=p["patch_affine"])
            with np.load(dest, allow_pickle=False) as saved:
                scored = score_pair(saved["image"], saved["labels"], p["post"], p["label"], p["pre"], p["valid"],
                                    complete_component_masks=_small_masks(p))
                if not np.isfinite(saved["image"]).all() or not np.isfinite(saved["mask_probs"]).all():
                    raise FloatingPointError("Invalid saved output")
            results.append({"alias": p["alias"], "seed": seed, **scored})
            predictions[(p["alias"], seed)] = {"image": im, "labels": lab}
            _save_nifti(run / f'{p["alias"]}_seed{seed}_image.nii.gz', im, p["patch_affine"])
            _save_nifti(run / f'{p["alias"]}_seed{seed}_labels.nii.gz', lab, p["patch_affine"], labels=True)
    decision = evaluate_capacity(results, cfg["gates"])
    report = {"run_id": run.name, "scope": identity["scope"], "steps": completed, "subjects": 2,
              "outputs": len(results), "results": results, "baselines": baselines, "decision": decision,
              "seconds": time.perf_counter() - started, "checkpoint_reload_exact": True,
              "metrics_recomputed_from_saved_arrays": True, "population_CI": "not applicable: two TRAIN subjects"}
    write_json(run / "report.json", report)
    lines = ["# EXP018 two-TRAIN-case capacity pilot", "", "No population/generalization claim; final checkpoint only.",
             "", "Decision: " + json.dumps(decision), "", f"Updates: {completed}; subjects: 2; outputs: {len(results)}.",
             "", "| Case | Seed | ID3 Dice | ID3 FP voxels | Image MAE in target ID3 | PRE baseline MAE |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in results:
        lines.append("| " + " | ".join(str(row.get(k)) for k in
                     ["alias", "seed", "id3_dice", "id3_fp_voxels", "image_id3_mae", "pre_id3_mae"]) + " |")
    lines += ["", "![Fixed seed 11 preview](preview_seed11.png)", "", "Complete metrics and limitations: report.json."]
    (run / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _plot(run, patches, predictions)
    write_json(run / "status.json", {"status": "COMPLETE", "decision": decision, "seconds": time.perf_counter() - started})
    write_json(run / "manifest.json", {p.name: sha256(p) for p in run.iterdir() if p.is_file()})
    print(json.dumps({"status": "COMPLETE", "decision": decision, "minutes": report["seconds"] / 60}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--benchmark")
    args = parser.parse_args(argv)
    existed_before = Path(args.out).exists()
    try:
        run_pilot(args.config, args.data_root, args.out, device=args.device, benchmark_path=args.benchmark)
    except Exception as error:
        out = Path(args.out)
        if not existed_before and out.is_dir() and not (out / "status.json").exists():
            write_json(out / "status.json", {"status": "FAILED", "exception_type": type(error).__name__,
                       "reason": "See private local traceback; failure not hidden"})
        raise


if __name__ == "__main__":
    main()
