"""Train-only frozen C_ref diagnostic. Protocol EXP-2026-014-A1-CREF."""

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy import ndimage, stats

from .cavity_targets import grid_target
from .codec import decode_mask_channels, encode_soft_cavity_channels
from .manifest import write_once_json
from .representation import crop_forward, make_crop_map
from .scaffold_conditioning_io import write_checked_nifti
from .working_grid import labels_back
from .z_consistency import array_sha256, file_sha256, sha256_json


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cavity_input(p, labels, crop, arm):
    """Use frozen p or C_ref, retaining the existing priority of nonzero labels."""
    if arm == "binary_frame":
        cavity = crop_forward((p >= 0.5).astype(np.float32), crop)
        cavity[labels != 0] = 0.0
        return cavity
    cavity = grid_target(p, crop, labels)
    if arm == "binary_grid":
        return (cavity >= 0.5).astype(np.float32)
    if arm != "soft":
        raise ValueError(f"Unknown arm {arm}")
    return cavity


@torch.inference_mode()
def vae_roundtrip(vae, encoded):
    reference = next(vae.parameters())
    tensor = torch.from_numpy(np.ascontiguousarray(encoded)).to(reference.device, reference.dtype)
    # D2 stores unscaled posterior means and decodes them directly.
    result = vae.decode(vae.encode(tensor).latent_dist.mean).sample
    return result.float().cpu().numpy()


def class_metrics(target, predicted, coverage, *, ratio, dice_min, floor_ml=0.0):
    target, predicted = target & coverage, predicted & coverage
    n, m, hit = int(target.sum()), int(predicted.sum()), int((target & predicted).sum())
    dice = 2 * hit / (n + m) if n + m else None
    retention = m / n if n else None
    gated = n > 0 and n * 0.001 >= floor_ml
    return {"target_ml": n * 0.001, "decoded_ml": m * 0.001, "dice": dice,
            "ratio": retention, "sensitivity": hit / n if n else None,
            "precision": hit / m if m else None, "fp_ml": (m - hit) * 0.001,
            "fn_ml": (n - hit) * 0.001,
            "components": int(ndimage.label(predicted, np.ones((3, 3, 3), bool))[1]),
            "gated": gated, "pass": (ratio[0] <= retention <= ratio[1] and dice >= dice_min)
            if gated else None}


def score_frame(p, labels, prediction, crop, cfg):
    coverage = np.broadcast_to(crop["covered_yx"], labels.shape)
    cavity = class_metrics(p >= 0.5, prediction == 1, coverage,
                           ratio=cfg["cavity_ratio"], dice_min=cfg["cavity_dice_min"])
    ret = class_metrics(labels == 3, prediction == 3, coverage, ratio=cfg["ret_ratio"],
                        dice_min=cfg["ret_dice_min"], floor_ml=cfg["ret_floor_ml"])
    edema = class_metrics(labels == 2, prediction == 2, coverage, ratio=[0.0, float("inf")], dice_min=0.0)
    return {"cavity": cavity, "ret": ret, "id2": edema}


def measure_patient(vae, p, labels, foreground, cfg, *, say=print):
    """Process complete volumes, reusing only exact identical VAE inputs."""
    crop = make_crop_map(foreground, crop_mm=cfg["crop_mm"], out_px=cfg["out_px"])
    shape = labels.shape
    result, predictions = {}, {}
    valid = crop["axes"][0]["valid"][:, None] & crop["axes"][1]["valid"][None, :]
    cached = {}
    evaluated, reused = 0, 0
    for arm in cfg["arms"]:
        frames = {name: np.zeros(shape, np.uint8) for name in ("identity", "vae")}
        accum = {name: {"soft_error": 0.0, "union": 0, "target": 0, "pred": 0, "hit": 0}
                 for name in frames}
        began = time.perf_counter()
        for start in range(0, shape[0], cfg["batch_size"]):
            z = slice(start, min(start + cfg["batch_size"], shape[0]))
            grid_labels = crop_forward(labels[z], crop)
            cavity = cavity_input(p[z], grid_labels, crop, arm)
            encoded = encode_soft_cavity_channels(grid_labels, cavity)
            decoded = np.empty_like(encoded)
            keys = [array_sha256(value) for value in encoded]
            missing = []
            for j, key in enumerate(keys):
                if key in cached:
                    reused += 1
                else:
                    missing.append(j)
            if missing:
                fresh = vae_roundtrip(vae, encoded[missing])
                evaluated += len(missing)
                for j, value in zip(missing, fresh):
                    cached[keys[j]] = value.copy()
            for j, key in enumerate(keys):
                decoded[j] = cached[key]
            for name, channels in (("identity", encoded), ("vae", decoded)):
                hard = decode_mask_channels(channels)
                frames[name][z] = labels_back(hard, crop, shape[1:])
                target_grid = cavity >= 0.5
                predicted_grid = hard == 1
                channel = np.clip(channels[:, 0] / 2.0 + 0.5, 0.0, 1.0)
                union = ((cavity > 0) | predicted_grid) & valid
                a = accum[name]
                a["soft_error"] += float(np.abs(channel - cavity)[union].sum(dtype=np.float64))
                a["union"] += int(union.sum())
                a["target"] += int((target_grid & valid).sum())
                a["pred"] += int((predicted_grid & valid).sum())
                a["hit"] += int((target_grid & predicted_grid & valid).sum())
        for name, prediction in frames.items():
            a = accum[name]
            row = score_frame(p, labels, prediction, crop, cfg)
            mae = a["soft_error"] / a["union"] if a["union"] else None
            row.update(own_union_mae=mae, union_pixels=a["union"],
                       grid_cavity_dice=2 * a["hit"] / (a["target"] + a["pred"])
                       if a["target"] + a["pred"] else None)
            row["combined_pass"] = bool(row["cavity"]["pass"] and row["ret"]["pass"] is not False
                                        and mae is not None and mae <= cfg["union_mae_max"])
            result[f"{arm}_{name}"] = row
            predictions[f"{arm}_{name}"] = prediction
        say(f"  {arm}: {time.perf_counter() - began:.1f}s, cavity VAE Dice "
            f"{result[arm + '_vae']['cavity']['dice']:.4f}")
    return result, predictions, crop, {"evaluated_slices": evaluated, "exact_input_reused": reused}


def calibration(row, baseline, cfg):
    differences = {}
    ok = True
    for name in ("cavity", "ret"):
        a, b = row[name], baseline[name]
        dv = abs(a["decoded_ml"] - b["decoded_ml"])
        tolerance = max(cfg["calibration_volume_absolute_ml"],
                        cfg["calibration_volume_relative"] * b["decoded_ml"])
        dd = abs(a["dice"] - b["dice"]) if a["dice"] is not None and b["dice"] is not None else None
        passed = dv <= tolerance and (dd is None or dd <= cfg["calibration_dice_tolerance"])
        differences[name] = {"volume_difference_ml": dv, "dice_difference": dd, "pass": passed}
        ok &= passed
    return {"pass": bool(ok), "differences": differences}


def summarize(rows, cfg):
    summary = {}
    keys = list(next(iter(rows.values()))["metrics"])
    labels = sorted(rows)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    indices = rng.integers(0, len(labels), (cfg["bootstrap_replicates"], len(labels)))
    for key in keys:
        data = [rows[t]["metrics"][key] for t in labels]
        summary[key] = {"n": len(data), "cavity_pass": sum(r["cavity"]["pass"] for r in data),
                        "combined_pass": sum(r["combined_pass"] for r in data),
                        "cavity_failed": [t for t, r in zip(labels, data) if not r["cavity"]["pass"]],
                        "cavity_dice_mean": float(np.mean([r["cavity"]["dice"] for r in data])),
                        "cavity_ratio_median": float(np.median([r["cavity"]["ratio"] for r in data])),
                        "ret_positive_pass": sum(r["ret"]["pass"] for r in data if r["ret"]["gated"]),
                        "ret_positive_n": sum(r["ret"]["gated"] for r in data),
                        "ret_negative_fp_total_ml": sum(r["ret"]["decoded_ml"] for r in data
                                                        if r["ret"]["target_ml"] == 0)}
    contrasts = {}
    for arm in cfg["arms"][1:]:
        a = [rows[t]["metrics"][arm + "_vae"] for t in labels]
        b = [rows[t]["metrics"]["soft_vae"] for t in labels]
        win = sum(x["cavity"]["pass"] and not y["cavity"]["pass"] for x, y in zip(a, b))
        lose = sum(y["cavity"]["pass"] and not x["cavity"]["pass"] for x, y in zip(a, b))
        paired = {}
        for name, differences in (
                ("cavity_dice", [x["cavity"]["dice"] - y["cavity"]["dice"] for x, y in zip(a, b)]),
                ("cavity_pass_rate", [int(x["cavity"]["pass"]) - int(y["cavity"]["pass"]) for x, y in zip(a, b)])):
            differences = np.asarray(differences)
            paired[name] = {"mean_difference": float(differences.mean()),
                            "ci95": np.quantile(differences[indices].mean(axis=1), [0.025, 0.975]).tolist()}
        contrasts[arm] = {"vs": "soft_vae", "wins": win, "losses": lose,
                          "exact_p": float(stats.binomtest(win, win + lose).pvalue) if win + lose else 1.0,
                          **paired}
    return {"arms": summary, "contrasts": contrasts}


def run_probe(workspace, output, vae_directory, *, repo, device="cuda", say=print):
    """Run the preregistered diagnostic using the archived train split and references."""
    import diffusers
    from diffusers import AutoencoderKL

    workspace, output, repo = Path(workspace), Path(output), Path(repo)
    cfg_path = repo / "configs/experiments/EXP-2026-014-A1-CREF.json"
    cfg = read_json(cfg_path)
    if (cfg["reference_threshold"] != 0.5 or cfg["dtype"] != "float32"
            or cfg["posterior"] != "mean_unscaled" or cfg["batch_size"] not in (1, 2, 4)):
        raise ValueError("This diagnostic requires threshold 0.5, float32, mean_unscaled and batch size 1, 2 or 4")
    base = workspace / "data/RHUH-GBM/synthesis/EXP-2026-001"
    parent = base.parent / "EXP-2026-014/sdf_preop"
    audit_path = parent / "cpu_preflight_20261203_r2/train_cpu_audit.json"
    audit = read_json(audit_path)["margin"]["per_case"]
    references = parent / "cpu_preflight_20261203_r1/d0/cavity_reference"
    split_path = base / "split/split.json"
    policy_path = base / "registration_policy/acceptance_policy_v1.json"
    split, policy = read_json(split_path), read_json(policy_path)
    members = sorted(set(split["roles"]["train"]["patients"]) - set(policy["excluded_training"]))
    notebook_path = workspace / "notebooks/RHUH_GBM_Colab_scaffold_preop.ipynb"
    nb = read_json(notebook_path)
    summaries = ["".join(o.get("text", [])) for c in nb["cells"] for o in c.get("outputs", [])
                 if "SUMMARY\n" in "".join(o.get("text", []))]
    saved = json.loads(summaries[-1].split("SUMMARY\n", 1)[1])
    baseline = saved["d2"]["representation_gate"]["per_patient"]
    if saved["run_tag"] != cfg["parent_run"] or len(members) != 24 or len(baseline) != 24:
        raise ValueError("The archived D2 cohort or parent run differs")
    paths = {f"T{i:02d}": next(base.glob(f"export_v1/train*/{p}.npz"))
             for i, p in enumerate(members, 1)}
    vae_directory = Path(vae_directory)
    code_files = ["cavity_representation_probe.py", "cavity_targets.py", "codec.py", "representation.py",
                  "working_grid.py", "scaffold_conditioning_io.py"]
    identity = {"experiment": cfg["experiment"], "config": cfg, "config_sha256": file_sha256(cfg_path),
                "split_sha256": file_sha256(split_path), "policy_sha256": file_sha256(policy_path),
                "audit_sha256": file_sha256(audit_path), "notebook_sha256": file_sha256(notebook_path),
                "code": {n: file_sha256(repo / "rhuh_synthesis" / n) for n in code_files},
                "vae": {n: file_sha256(vae_directory / n) for n in
                        ("config.json", "diffusion_pytorch_model.safetensors")},
                "exports": {t: file_sha256(p) for t, p in paths.items()},
                "references": {t: audit[t]["p_sha256"] for t in paths},
                "environment": {"python": platform.python_version(), "torch": torch.__version__,
                                "diffusers": diffusers.__version__, "numpy": np.__version__,
                                "scipy": scipy.__version__,
                                "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None}}
    digest = sha256_json(identity)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "identity.json").exists():
        if read_json(output / "identity.json") != identity:
            raise ValueError("Run identity changed. Choose a new output directory")
    else:
        write_once_json(output / "identity.json", identity)
    if (output / "report.json").exists():
        completed = read_json(output / "report.json")
        if file_sha256(output / "per_patient.csv") != completed["csv_sha256"]:
            raise ValueError("Completed CSV changed")
        for t in paths:
            row = read_json(output / t / "metrics.json")
            if row["identity_sha256"] != digest:
                raise ValueError(f"{t} completed under a different identity")
            for name, expected in row["files"].items():
                if file_sha256(output / t / name) != expected:
                    raise ValueError(f"{t}/{name} changed")
        return completed
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    vae = AutoencoderKL.from_pretrained(vae_directory, local_files_only=True, torch_dtype=torch.float32)
    vae = vae.to(device).eval().requires_grad_(False)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    rows = {}
    order = [cfg["calibration_case"]] + [t for t in paths if t != cfg["calibration_case"]]
    for t in order:
        folder = output / t
        saved_path = folder / "metrics.json"
        if saved_path.exists():
            row = read_json(saved_path)
            if row["identity_sha256"] != digest:
                raise ValueError(f"{t} completed under a different identity")
            for name, expected in row["files"].items():
                if file_sha256(folder / name) != expected:
                    raise ValueError(f"{t}/{name} changed")
            rows[t] = row
            continue
        say(f"{t}: beginning full-volume diagnostic")
        case_began = time.perf_counter()
        with np.load(paths[t], allow_pickle=False) as a:
            labels = a["label"]
            foreground = a["pre_foreground"]
            affine = a["frame_affine"]
        if not np.allclose(np.linalg.norm(affine[:3, :3], axis=0), 1.0):
            raise ValueError(f"{t}: expected the frozen 1 mm frame")
        with np.load(references / f"{t}.npz", allow_pickle=False) as f:
            p = f["p"]
        if array_sha256(p) != audit[t]["p_sha256"] or labels.shape != p.shape:
            raise ValueError(f"{t}: frozen cavity reference changed")
        if not (p >= 0.5).any() or ((p > 0) & (labels != 0)).any():
            raise ValueError(f"{t}: empty C_ref or cavity overlaps an existing postoperative label")
        crop = make_crop_map(foreground, crop_mm=cfg["crop_mm"], out_px=cfg["out_px"])
        coverage = np.broadcast_to(crop["covered_yx"], p.shape)
        for target, expected in ((p >= 0.5, baseline[t]["cavity"]), (labels == 3, baseline[t]["ret"])):
            if abs(float((target & coverage).sum()) * 0.001 - expected["target_ml"]) > 1e-7:
                raise ValueError(f"{t}: target volume differs from archived D2")
        metrics, predictions, crop, compute = measure_patient(vae, p, labels, foreground, cfg, say=say)
        check = calibration(metrics["soft_vae"], baseline[t], cfg)
        if t == cfg["calibration_case"] and not check["pass"]:
            write_once_json(output / "calibration_failed.json", check)
            raise ValueError("Soft arm failed the preregistered D2 reproduction tolerance")
        folder.mkdir(parents=True, exist_ok=True)
        volumes = {**predictions, "c_ref": (p >= 0.5).astype(np.uint8), "real_label": labels,
                   "validity": coverage.astype(np.uint8)}
        if t in cfg["image_export_cases"]:
            with np.load(paths[t], allow_pickle=False) as a:
                volumes.update(real_pre=a["pre_image"], real_post=a["post_image"])
            volumes["weak_cavity_soft"] = p
        files = {}
        for name, volume in volumes.items():
            dtype = np.float32 if name in ("real_pre", "real_post", "weak_cavity_soft") else np.uint8
            files[name + ".nii.gz"] = write_checked_nifti(folder / f"{name}.nii.gz", volume, affine, dtype)
        row = {"identity_sha256": digest, "case": t, "metrics": metrics, "calibration": check,
               "compute": compute, "files": files, "seconds": time.perf_counter() - case_began}
        write_once_json(saved_path, row)
        rows[t] = row
        say(f"{t}: saved, {row['seconds']:.1f}s; {len(rows)}/24 cases complete")
    summary = summarize(rows, cfg)
    report = {"experiment": cfg["experiment"], "identity_sha256": digest, "status": "COMPLETE",
              "n": 24, "ret_positive_n": 7, "ret_negative_n": 17, "summary": summary,
              "all_soft_reproduction_pass": all(r["calibration"]["pass"] for r in rows.values()),
              "seconds_this_session": time.perf_counter() - began,
              "seconds_cases_total": sum(r["seconds"] for r in rows.values()),
              "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else None,
              "limitations": ["Rule-derived C_ref, no expert cavity ground truth", "Training-cohort diagnostic",
                              "Frozen VAE reconstruction only", "No generator training or generated MRI"]}
    fields = ["case", "path", "cavity_target_ml", "cavity_decoded_ml", "cavity_dice", "cavity_ratio",
              "cavity_pass", "ret_target_ml", "ret_decoded_ml", "ret_dice", "ret_pass", "own_union_mae"]
    with (output / "per_patient.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for t in sorted(rows):
            for key, r in rows[t]["metrics"].items():
                writer.writerow({"case": t, "path": key, "cavity_target_ml": r["cavity"]["target_ml"],
                                 "cavity_decoded_ml": r["cavity"]["decoded_ml"], "cavity_dice": r["cavity"]["dice"],
                                 "cavity_ratio": r["cavity"]["ratio"], "cavity_pass": r["cavity"]["pass"],
                                 "ret_target_ml": r["ret"]["target_ml"], "ret_decoded_ml": r["ret"]["decoded_ml"],
                                 "ret_dice": r["ret"]["dice"], "ret_pass": r["ret"]["pass"],
                                 "own_union_mae": r["own_union_mae"]})
    report["csv_sha256"] = file_sha256(output / "per_patient.csv")
    write_once_json(output / "report.json", report)
    return report
