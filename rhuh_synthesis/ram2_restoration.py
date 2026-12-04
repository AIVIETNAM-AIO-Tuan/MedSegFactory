"""Phase runner for the train-only RAM 2 restoration feasibility experiment."""

import hashlib
import importlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np

from . import restoration_math as RM
from .manifest import canonical_json, write_once_json
from .scaffold_conditioning_io import digest, write_checked_nifti

CONFIG = "configs/experiments/EXP-2026-014-A1-RAM2.json"
PHASES = ("source_audit", "qc_import", "freeze_cohort", "profile", "calibration",
          "known_physics_eval", "estimated_physics_eval", "t08_review", "review_import", "report")


class StopRestoration(RuntimeError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hash(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def _local(root, relative, fetch):
    path = root / relative
    if not path.exists() and fetch is not None:
        try:
            fetch(Path(relative).as_posix())
        except FileNotFoundError:
            pass
    return path if path.exists() else None


def _need(root, relative, fetch):
    path = _local(root, relative, fetch)
    if path is None:
        raise StopRestoration("PREREQUISITE_MISSING", f"Required artifact {relative} is missing")
    return path


def _report(root, phase, fetch):
    path = _local(root, f"reports/{phase}.json", fetch)
    return _checked_json(root, path.relative_to(root), fetch) if path else None


def _checked_json(root, relative, fetch):
    path = _need(root, relative, fetch)
    sidecar = _need(root, str(relative) + ".sha256", fetch)
    # The project's historical writer hashes UTF-8 LF text before Windows
    # newline translation. Honor that contract when moving runs to Colab.
    text_hash = hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
    if text_hash != sidecar.read_text(encoding="utf-8").split()[0]:
        raise ValueError(f"{relative}: completed JSON checksum differs")
    return _json(path)


def _save_report(root, phase, record):
    write_once_json(root / "reports" / f"{phase}.json", record)
    return record


def _unit(root, key, inputs, fetch):
    folder = Path("units") / key
    path = _local(root, folder / "record.json", fetch)
    if path is None:
        return None
    record = _checked_json(root, folder / "record.json", fetch)
    if record["inputs"] != inputs:
        raise ValueError(f"{key}: completed inputs differ; use a new RUN_TAG")
    for name, expected in record["files"].items():
        actual = _need(root, folder / name, fetch)
        if digest(actual) != expected:
            raise ValueError(f"{key}/{name}: completed output hash differs")
    return record


def _finish_unit(root, key, inputs, volumes, affine, details):
    folder = root / "units" / key
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, volume in volumes.items():
        dtype = np.uint8 if name in ("label", "brain", "validity") else np.float32
        filename = f"{name}.nii.gz"
        files[filename] = write_checked_nifti(folder / filename, volume, affine, dtype)
    record = {"inputs": inputs, "files": files, **details}
    write_once_json(folder / "record.json", record)
    return record


def _pad(volume, cfg):
    amount = cfg["physics"]["pad_zx"]
    return np.pad(volume, ((amount, amount), (0, 0), (amount, amount)), mode="reflect")


def _unpad(volume, cfg):
    amount = cfg["physics"]["pad_zx"]
    return volume[amount:-amount, :, amount:-amount] if amount else volume


def _upstream_commit(package):
    module = importlib.import_module(package)
    candidates = list(Path(module.__file__).resolve().parents)[:4]
    try:
        direct = importlib.metadata.distribution(package).read_text("direct_url.json")
        if direct:
            info = json.loads(direct)
            if info.get("vcs_info", {}).get("commit_id"):
                return info["vcs_info"]["commit_id"]
            if info.get("url", "").startswith("file:"):
                candidates.insert(0, Path(url2pathname(urlparse(info["url"]).path)))
    except importlib.metadata.PackageNotFoundError:
        pass
    for path in candidates:
        if (path / ".git").exists():
            return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    return None


def make_physics(height, width, sigma_mm, spacing_z_mm, noise_sigma, device):
    """DeepInverse operator sharing the exact discrete OTF of the CPU baseline."""
    import deepinv as dinv
    import torch

    transfer = torch.as_tensor(RM.gaussian_otf(height, sigma_mm, spacing_z_mm),
                               dtype=torch.complex64, device=device)[None, None, :, None]

    def forward(value, **kwargs):
        return torch.fft.ifft(torch.fft.fft(value, dim=-2) * transfer, dim=-2).real

    def adjoint(value, **kwargs):
        return torch.fft.ifft(torch.fft.fft(value, dim=-2) * transfer.conj(), dim=-2).real

    physics = dinv.physics.LinearPhysics(A=forward, A_adjoint=adjoint,
                                         noise_model=dinv.physics.GaussianNoise(noise_sigma))
    physics.img_shape = (1, height, width)
    return physics.to(device)


class RAM2Backend:
    """Pinned frozen RAM 2, with explicit seeds for upstream random solver probes."""

    def __init__(self, cfg):
        import torch
        from blurlabs.models import RAM2
        from blurlabs.models._configs import DEFAULT_RAM2_CONFIG, RAM2Config
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

        for name, expected in (("blurlabs", cfg["model"]["source_commit"]),
                               ("deepinv", cfg["model"]["deepinv_commit"])):
            actual = _upstream_commit(name)
            if actual != expected:
                raise StopRestoration("DEPENDENCY_PIN_MISMATCH", f"{name}: install the configured source commit")
        model_cfg = cfg["model"]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            raise StopRestoration("GPU_REQUIRED_FOR_PILOT", "Use a GPU runtime for the bounded RAM 2 pilot")
        try:
            config_path = hf_hub_download(model_cfg["repository"], "config.json", revision=model_cfg["revision"])
            info = RAM2Config.from_json(config_path)
            if info != DEFAULT_RAM2_CONFIG:
                raise ValueError("Pinned weights configuration differs from the supported RAM 2 architecture")
            checkpoint = hf_hub_download(model_cfg["repository"], info.checkpoint, revision=model_cfg["revision"])
        except GatedRepoError as error:
            raise StopRestoration("MODEL_ACCESS_REQUIRED", "Grant access to blurlabs/ram2 and configure HF_TOKEN") from error
        except HfHubHTTPError as error:
            raise StopRestoration("MODEL_DOWNLOAD_FAILED", "RAM 2 download failed; inspect HF access/network") from error
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        self.model = RAM2(pretrained=checkpoint).to(device=self.device, dtype=torch.float32).eval().requires_grad_(False)
        self.cfg = cfg
        self.identity = {"kind": "RAM2", "repository": model_cfg["repository"],
                         "revision": model_cfg["revision"], "weights_sha256": digest(checkpoint),
                         "source_commit": model_cfg["source_commit"], "deepinv_commit": model_cfg["deepinv_commit"],
                         "torch": torch.__version__, "cuda": torch.version.cuda,
                         "gpu": torch.cuda.get_device_name(torch.cuda.current_device()), "dtype": "float32"}
        torch.cuda.reset_peak_memory_stats()

    def restore(self, volume, sigma_mm, spacing_z_mm, seed, *, limit_seconds, say=print):
        import torch

        physics = make_physics(volume.shape[0], volume.shape[2], sigma_mm, spacing_z_mm,
                               self.cfg["physics"]["noise_sigma"], self.device)
        output = np.empty_like(volume, dtype=np.float32)
        began = time.perf_counter()
        for y in range(volume.shape[1]):
            if time.perf_counter() - began >= limit_seconds:
                raise StopRestoration("BUDGET_REVIEW", "RAM 2 inference reached its remaining phase budget")
            tensor = torch.as_tensor(np.ascontiguousarray(volume[:, y, :]),
                                     device=self.device, dtype=torch.float32)[None, None]
            # RAM2 draws random Rademacher/noise probes even in eval mode.
            with torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(_seed(seed, y))
                predicted = self.model(tensor, physics, sigma=self.cfg["physics"]["noise_sigma"],
                                       max_iter=self.cfg["model"]["max_iter"])
            output[:, y, :] = predicted[0, 0].float().cpu().numpy()
            if not np.isfinite(output[:, y, :]).all():
                raise ValueError(f"RAM2 produced nonfinite output at coronal slice {y}")
            if (y + 1) % 20 == 0 or y + 1 == volume.shape[1]:
                say(f"RAM 2 coronal planes {y + 1}/{volume.shape[1]}")
        return output, {"model_seconds": time.perf_counter() - began,
                        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3}


def _read_source(root, fetch):
    return _json(_need(root, "source/manifest.json", fetch))


def _cohort(root, fetch, source, cfg):
    record = _checked_json(root, "cohort.json", fetch)
    if record.get("status") not in ("OK", "FROZEN", "COMPLETE"):
        raise StopRestoration("REFERENCE_QC_REQUIRED", "Freeze the six-case source QC cohort first")
    cal, evaluation = record["calibration"], record["evaluation"]
    combined = cal + evaluation
    if (len(cal) != 2 or len(evaluation) != 4 or len(set(combined)) != 6
            or cfg["target"] in combined or not set(combined).issubset(source["cases"])):
        raise ValueError("Calibration/evaluation membership is invalid or overlaps the target")
    if (sum(source["cases"][x]["ret_ml"] > 0 for x in cal) != 1
            or sum(source["cases"][x]["ret_ml"] > 0 for x in evaluation) != 2):
        raise ValueError("Calibration/evaluation rET strata differ from the frozen design")
    qc = _checked_json(root, "source/qc_import.json", fetch)
    if (qc["identity"] != record["identity"] or _hash(qc["decisions"]) != record["identity"]["qc_sha256"]
            or len(record["readers"]) != 2 or len(set(record["readers"])) != 2):
        raise ValueError("Cohort QC provenance differs")
    return record


def _case(source, label, dataset_root):
    from .restoration_source import load_case

    return load_case(source["cases"][label], dataset_root=dataset_root)


def _observed(case, label, sigma, cfg):
    clean, normalization = RM.normalize_image(case["image"])
    full = _pad(clean, cfg)
    seed = _seed(cfg["physics"]["seed"], label, sigma)
    rng = np.random.default_rng(seed)
    y = RM.blur_z(full, sigma, case["spacing"][0])
    y += rng.normal(0, cfg["physics"]["noise_sigma"], y.shape).astype(np.float32)
    return clean, y, normalization, seed


def _scores(case, clean, padded, cfg):
    return RM.score_restoration(clean, _unpad(padded, cfg), case["brain"], case["label"], case["spacing"])


def _calibrate(root, dataset_root, cfg, source, cohort, identity, fetch, say):
    saved = _report(root, "calibration", fetch)
    if saved:
        return saved
    measurements = []
    for label in cohort["calibration"]:
        case = _case(source, label, dataset_root)
        for sigma in cfg["physics"]["synthetic_sigma_mm"]:
            clean, y, _, _ = _observed(case, label, sigma, cfg)
            row = {"case": label, "sigma_mm": sigma, "B0": _scores(case, clean, y, cfg), "B1": {}}
            for strength in cfg["baseline"]["regularization"]:
                restored = RM.tikhonov_z(y, sigma, strength, case["spacing"][0])
                row["B1"][str(strength)] = _scores(case, clean, restored, cfg)
            measurements.append(row)
            say(f"Calibration {label}, sigma {sigma:g} mm: classical baselines complete")
    means = {str(s): float(np.mean([r["B1"][str(s)]["psnr"] for r in measurements]))
             for s in cfg["baseline"]["regularization"]}
    top = max(means.values())
    selected = max(float(s) for s, value in means.items() if top - value <= cfg["baseline"]["tie_db"])
    b0 = float(np.mean([r["B0"]["psnr"] for r in measurements]))
    baseline = "B1" if means[str(selected)] > b0 else "B0"
    return _save_report(root, "calibration", {"status": "OK", "phase": "calibration", "identity": identity,
                                              "regularization": selected, "baseline": baseline,
                                              "baseline_means_db": means, "B0_mean_db": b0,
                                              "measurements": measurements})


def evaluate_gate(rows, evaluation, baseline, cfg):
    """Patient-paired exploratory feasibility rules, with no slice-level inference."""
    expected = {(label, sigma) for label in evaluation for sigma in cfg["physics"]["synthetic_sigma_mm"]}
    actual = [(row["case"], row["sigma_mm"]) for row in rows]
    if len(set(evaluation)) != 4 or len(actual) != len(expected) or set(actual) != expected:
        return {"status": "INCONCLUSIVE_TECHNICAL", "expected_patients": len(evaluation)}
    if any(row["scores"][method]["psnr"] is None for row in rows for method in ("R", baseline)):
        return {"status": "INCONCLUSIVE_METRIC_NA", "n": len(evaluation), "reason": "undefined PSNR"}
    differences, failures, ret_patients = {}, [], set()
    for label in evaluation:
        patient = [r for r in rows if r["case"] == label]
        differences[label] = float(np.mean([r["scores"]["R"]["psnr"] - r["scores"][baseline]["psnr"] for r in patient]))
        for row in patient:
            ram, base = row["scores"]["R"], row["scores"][baseline]
            if ram["ret_label_voxels"]:
                ret_patients.add(label)
                if ram["ret_roi_mae"] is None or base["ret_roi_mae"] is None:
                    failures.append(f"{label}: ret_roi_NA")
                elif ram["ret_roi_mae"] - base["ret_roi_mae"] > cfg["gate"]["ret_relative_margin"] * max(
                        base["ret_roi_mae"], cfg["gate"]["ret_denominator_floor"]):
                    failures.append(f"{label}: ret_roi_error")
            for axis in ("z", "y", "x"):
                a, b = ram["gradient_error"][axis], base["gradient_error"][axis]
                if a is None or b is None:
                    failures.append(f"{label}: gradient_{axis}_NA")
                elif a - b > cfg["gate"]["gradient_margin_per_mm"]:
                    failures.append(f"{label}: gradient_{axis}")
    delta = np.asarray(list(differences.values()))
    rng = np.random.default_rng(cfg["gate"]["bootstrap_seed"])
    bootstrap = delta[rng.integers(0, len(delta), (cfg["gate"]["bootstrap_samples"], len(delta)))].mean(axis=1)
    primary = bool(delta.mean() >= cfg["gate"]["mean_delta_psnr_db"] and
                   (delta > 0).sum() >= cfg["gate"]["minimum_improved_patients"] and
                   delta.min() >= cfg["gate"]["minimum_patient_delta_db"])
    complete = len(evaluation) == 4 and len(ret_patients) == 2
    status = "GO_TO_PHYSICS_VALIDATION" if primary and complete and not failures else "ITERATE"
    if not complete or any("ret_roi_NA" in failure for failure in failures):
        status = "INCONCLUSIVE_RET"
    elif any("gradient_" in failure and "NA" in failure for failure in failures):
        status = "INCONCLUSIVE_METRIC_NA"
    return {"status": status,
            "primary_pass": primary, "safety_pass": complete and not failures, "n": len(evaluation),
            "ret_n": len(ret_patients), "delta_psnr_db_by_patient": differences,
            "mean_delta_psnr_db": float(delta.mean()), "descriptive_ci95": np.quantile(bootstrap, [.025, .975]).tolist(),
            "guard_failures": sorted(set(failures))}


def _evaluate(root, dataset_root, cfg, source, cohort, calibration, identity, fetch, backend, say, checkpoint=None):
    from .restoration_review import export_known_grids

    rows, spent = [], 0.0
    for label in cohort["evaluation"]:
        case = _case(source, label, dataset_root)
        for sigma in cfg["physics"]["synthetic_sigma_mm"]:
            key = f"known/{label}/sigma{sigma:g}"
            inputs = {"identity": identity, "model": backend.identity, "manifest": _hash(source),
                      "cohort": _hash(cohort), "calibration": _hash(calibration), "case": label, "sigma_mm": sigma}
            record = _unit(root, key, inputs, fetch)
            if record is None:
                clean, y, normalization, seed = _observed(case, label, sigma, cfg)
                classical = RM.tikhonov_z(y, sigma, calibration["regularization"], case["spacing"][0])
                try:
                    restored, timing = _restore(root, "synthetic", backend, y, sigma, case["spacing"][0],
                                                 seed, cfg, fetch, say, checkpoint)
                except Exception as error:  # noqa: BLE001 - preserve failed-pair denominator and traceback
                    failed = {"status": "INCONCLUSIVE_TECHNICAL", "phase": "known_physics_eval",
                              "reason": getattr(error, "status", type(error).__name__),
                              "failed_case": label, "failed_sigma_mm": sigma,
                              "expected_patients": 4, "expected_volumes": 8,
                              "completed_patients": len({r["case"] for r in rows
                                                         if sum(v["case"] == r["case"] for v in rows) == 2}),
                              "completed_volumes": len(rows), "rows": rows, "model": backend.identity,
                              "gate": {"status": "INCONCLUSIVE_TECHNICAL", "expected_patients": 4},
                              "traceback": traceback.format_exc()}
                    write_once_json(root / "reports" / f"known_partial_{_hash(failed)[:12]}.json", failed)
                    _mutable_json(root / "progress/known_physics_eval.json", failed)
                    _checkpoint(checkpoint)
                    return failed
                scores = {"B0": _scores(case, clean, y, cfg), "B1": _scores(case, clean, classical, cfg),
                          "R": _scores(case, clean, restored, cfg)}
                volumes = {"reference": clean, "observed": _unpad(y, cfg), "classical": _unpad(classical, cfg),
                           "restored": _unpad(restored, cfg), "label": case["label"], "brain": case["brain"]}
                record = _finish_unit(root, key, inputs, volumes, case["affine"],
                                      {"case": label, "sigma_mm": sigma, "normalization": normalization,
                                       "noise_seed": seed, "scores": scores,
                                       "data_consistency": _residuals(y, {"B0": y, "B1": classical, "R": restored},
                                                                      sigma, case, cfg),
                                       "volumes": {name: f"units/{key}/{name}.nii.gz" for name in volumes}, **timing})
                _checkpoint(checkpoint)
            spent += record["model_seconds"]
            rows.append(record)
            say(f"Known physics {label}, sigma {sigma:g}: PSNR R={record['scores']['R']['psnr']} dB")
    gate = evaluate_gate(rows, cohort["evaluation"], calibration["baseline"], cfg)
    figures = export_known_grids(root, rows, cfg)
    return _save_report(root, "known_physics_eval", {"status": "OK", "phase": "known_physics_eval",
                                                      "model": backend.identity, "rows": rows, "gate": gate,
                                                      "model_seconds": spent, "figures": figures,
                                                      "expected_patients": 4, "completed_patients": 4,
                                                      "expected_volumes": 8, "completed_volumes": 8,
                                                      "visual_review_status": "PENDING_HUMAN_REVIEW"})


def _residuals(observed, predictions, sigma, case, cfg):
    result = {}
    for name, prediction in predictions.items():
        residual = _unpad(RM.blur_z(prediction, sigma, case["spacing"][0]) - observed, cfg)[case["brain"]]
        rms = float(np.sqrt(np.mean(np.square(residual.astype(np.float64)))))
        result[name] = {"rms_unit": rms,
                        "rms_over_assumed_noise": {str(s): rms / s for s in (.005, .01, .02)}}
    return result


def _mutable_json(path, value):
    """Atomic growing journal; completed units and reports are immutable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(canonical_json(value), encoding="utf-8")
    os.replace(partial, path)


def _checkpoint(callback):
    if callback is not None:
        result = callback()
        if isinstance(result, dict) and result.get("failed"):
            raise StopRestoration("CHECKPOINT_SYNC_REQUIRED", "Drive checkpoint failed; keep the local runtime open")


def _restore(root, budget, backend, volume, sigma, spacing, seed, cfg, fetch, say, checkpoint=None):
    path = _local(root, f"budgets/{budget}.json", fetch)
    journal = _json(path) if path else {"attempts": []}
    if any(row["status"] == "RUNNING" for row in journal["attempts"]):
        raise StopRestoration("BUDGET_REVIEW", "An interrupted inference has unknown cost; review it before a new run")
    spent = sum(row["wall_seconds"] for row in journal["attempts"])
    remaining = cfg["budget_seconds"][budget] - spent
    if remaining <= 0:
        raise StopRestoration("BUDGET_REVIEW", f"The {budget} phase budget is exhausted")
    attempt = {"index": len(journal["attempts"]), "status": "RUNNING", "wall_seconds": 0,
               "sigma_mm": sigma, "seed": seed, "shape_zyx": list(volume.shape)}
    journal["attempts"].append(attempt)
    path = root / "budgets" / f"{budget}.json"
    _mutable_json(path, journal)
    # Persist RUNNING remotely before GPU work. A lost VM cannot silently reset cost.
    try:
        _checkpoint(checkpoint)
    except BaseException:
        attempt["status"] = "NOT_STARTED"
        _mutable_json(path, journal)
        raise
    began = time.perf_counter()
    try:
        restored, timing = backend.restore(volume, sigma, spacing, seed, limit_seconds=remaining, say=say)
        if restored.shape != volume.shape or not np.isfinite(restored).all():
            raise ValueError("Backend returned invalid geometry or nonfinite values")
        attempt["status"] = "COMPLETE"
        return restored, timing
    except BaseException:
        attempt["status"] = "FAILED"
        raise
    finally:
        attempt["wall_seconds"] = time.perf_counter() - began
        _mutable_json(path, journal)
        _checkpoint(checkpoint)


def _profile(root, dataset_root, cfg, source, identity, fetch, backend, say, checkpoint=None):
    saved = _report(root, "profile", fetch)
    if saved:
        if saved["model"] != backend.identity:
            raise ValueError("Profile model/runtime differs; use a new run")
        return saved
    case = _case(source, cfg["target"], dataset_root)
    normalized, _ = RM.normalize_image(case["image"])
    # Fixed source mid-coronal slab. This measures cost, not image quality.
    mid = normalized.shape[1] // 2
    slab = _pad(normalized[:, max(0, mid - 2):mid + 2, :], cfg)
    sigma = cfg["physics"]["target_sigma_mm"]
    seed = cfg["model"]["probe_seed"]
    first, timing = _restore(root, "profile", backend, slab, sigma, case["spacing"][0], seed,
                             cfg, fetch, say, checkpoint)
    second, _ = _restore(root, "profile", backend, slab, sigma, case["spacing"][0], seed,
                          cfg, fetch, say, checkpoint)
    difference = float(np.max(np.abs(first - second)))
    per_plane = timing["model_seconds"] / slab.shape[1]
    source_planes = {label: record["shape_xyz"][1] for label, record in source["cases"].items()}
    # Full evaluation size is not chosen from model outputs.
    cohort_path = _local(root, "cohort.json", fetch)
    selected = _json(cohort_path)["evaluation"] if cohort_path else None
    forecast = (sum(source_planes[x] for x in selected) if selected else 4 * max(source_planes.values()))
    forecast *= len(cfg["physics"]["synthetic_sigma_mm"]) * per_plane
    target_forecast = source_planes[cfg["target"]] * len(cfg["physics"]["sensitivity_factors"]) * per_plane
    return _save_report(root, "profile", {"status": "OK" if difference <= cfg["model"]["repeat_tolerance"]
                                         else "REPEATABILITY_FAILED", "phase": "profile", "identity": identity,
                                         "model": backend.identity, "repeat_max_abs": difference,
                                         "seconds_per_coronal_plane": per_plane, **timing,
                                         "synthetic_forecast_seconds": forecast,
                                         "target_forecast_seconds": target_forecast,
                                         "forecast_is_conservative": selected is None,
                                         "within_budget_forecast": forecast <= cfg["budget_seconds"]["synthetic"]
                                         and target_forecast <= cfg["budget_seconds"]["target"]})


def _t08(root, dataset_root, cfg, source, calibration, identity, fetch, backend, say, checkpoint=None):
    from .restoration_review import export_review

    case = _case(source, cfg["target"], dataset_root)
    observed, normalization = RM.normalize_image(case["image"])
    full = _pad(observed, cfg)
    records = []
    for factor in cfg["physics"]["sensitivity_factors"]:
        sigma = round(cfg["physics"]["target_sigma_mm"] * factor, 8)
        key = f"target/{cfg['target']}/sigma{sigma:g}"
        inputs = {"identity": identity, "model": backend.identity, "manifest": _hash(source),
                  "calibration": _hash(calibration), "case": cfg["target"], "sigma_mm": sigma}
        row = _unit(root, key, inputs, fetch)
        if row is None:
            seed = _seed(cfg["model"]["probe_seed"], cfg["target"])
            classical = RM.tikhonov_z(full, sigma, calibration["regularization"], case["spacing"][0])
            restored, timing = _restore(root, "target", backend, full, sigma, case["spacing"][0],
                                         seed, cfg, fetch, say, checkpoint)
            residuals = _residuals(full, {"B0": full, "B1": classical, "R": restored}, sigma, case, cfg)
            volumes = {"observed": observed, "classical": _unpad(classical, cfg),
                       "restored": _unpad(restored, cfg), "label": case["label"], "brain": case["brain"]}
            row = _finish_unit(root, key, inputs, volumes, case["affine"], {
                "case": cfg["target"], "sigma_mm": sigma, "physics_status": "ASSUMED_A",
                "primary_display": factor == 1.0, "normalization": normalization,
                "data_consistency": residuals, "psnr": None, "psnr_reason": "no_clean_reference",
                "volumes": {name: f"units/{key}/{name}.nii.gz" for name in volumes}, **timing})
            _checkpoint(checkpoint)
        records.append(row)
    review = export_review(root, records, cfg)
    return _save_report(root, "t08_review", {"status": "ENGINEERING_ONLY_ASSUMED_A", "phase": "t08_review",
                                            "model": backend.identity, "rows": records, **review})


def _identity(repo_root, cfg):
    modules = ("ram2_restoration.py", "restoration_math.py", "restoration_source.py", "restoration_review.py",
               "scaffold_conditioning_io.py", "manifest.py", "evaluation.py")
    def source_hash(path):
        return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()

    files = {f"rhuh_synthesis/{name}": source_hash(repo_root / "rhuh_synthesis" / name) for name in modules}
    for name in ("nifti.py", "dicom.py", "intensity.py"):
        files[f"rhuh_qc/{name}"] = source_hash(repo_root / "rhuh_qc" / name)
    return {"config": _hash(cfg), "code": files, "code_hash_convention": "UTF8_LF"}


def _validate_config(cfg):
    supported = ((cfg["model"]["dtype"], "float32"), (cfg["model"]["batch_size"], 1),
                 (cfg["physics"]["axis"], "z"), (cfg["physics"]["processing_plane"], "coronal"),
                 (cfg["physics"]["boundary"], "circular_on_reflect_padded_volume"),
                 (cfg["physics"]["truncate_sigma"], 4), (cfg["baseline"]["method"], "exact_fft_tikhonov"))
    if any(actual != expected for actual, expected in supported):
        raise ValueError("Config requests a method/dtype/axis not implemented by this frozen pilot")
    if cfg["physics"]["pad_zx"] < 0 or not isinstance(cfg["physics"]["pad_zx"], int):
        raise ValueError("pad_zx must be a nonnegative integer")


def _environment(repo_root, root, phase):
    versions = {}
    for name in ("numpy", "scipy", "nibabel", "torch", "deepinv", "blurlabs", "scikit-image"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    result = {"python": sys.version, "packages": versions}
    try:
        result["git_sha"] = subprocess.check_output(["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True).strip()
        result["git_dirty"] = bool(subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain", "--untracked-files=no"], text=True).strip())
    except subprocess.CalledProcessError:
        result["git_sha"] = None
    write_once_json(root / "environment" / f"{phase}_{_hash(result)[:12]}.json", result)


def _summary(root, fetch):
    phases = {phase: _report(root, phase, fetch) for phase in PHASES if phase != "report"}
    phases = {phase: value for phase, value in phases.items() if value is not None}
    if "known_physics_eval" not in phases:
        partial = _local(root, "progress/known_physics_eval.json", fetch)
        if partial:
            phases["known_physics_eval"] = _json(partial)
    gate = phases.get("known_physics_eval", {}).get("gate")
    record = {"status": "ENGINEERING_ONLY", "phases": {phase: value["status"] for phase, value in phases.items()},
              "known_physics_gate": gate, "teacher_approved": False, "D3_unlocked": False,
              "decision": "REJECT_FOR_CURRENT_SETUP" if gate and gate["status"] == "ITERATE"
              else "INCONCLUSIVE" if gate is None or gate["status"].startswith("INCONCLUSIVE")
              else "ENGINEERING_PILOT_ONLY",
              "limitations": ["RAM 2 cannot correct mask-only VAE representation failure",
                              "T08 has no clean reference and its DICOM-to-NIfTI lineage is unresolved",
                              "ASSUMED_A restoration is a model-assisted derivative, not ground truth",
                              "Four evaluation patients support a descriptive pilot only"]}
    write_once_json(root / "reports" / f"summary_{_hash(record)[:12]}.json", record)
    return record


def run_phase(phase, *, dataset_root, output_dir, repo_root, config_path=CONFIG, qc_paths=(),
              review_paths=(), fetch=None, say=print, backend=None, checkpoint=None):
    """Run one auditable phase. Human forms stay external; completed artifacts are checked.

    ``backend`` is injectable for fixture tests. Its identity is recorded verbatim;
    a test backend is never relabelled as RAM 2. No inference imports occur in CPU phases.
    """
    if phase not in PHASES:
        raise ValueError(f"Unknown phase {phase!r}")
    repo_root, dataset_root, root = (Path(p).resolve() for p in (repo_root, dataset_root, output_dir))
    config_path = Path(config_path)
    cfg = _json(config_path if config_path.is_absolute() else repo_root / config_path)
    _validate_config(cfg)
    identity = _identity(repo_root, cfg)
    root.mkdir(parents=True, exist_ok=True)
    old = _local(root, "run_identity.json", fetch)
    if old is not None and _json(old) != identity:
        raise ValueError("Code/config changed; use a new RUN_TAG to preserve completed records")
    write_once_json(root / "run_identity.json", identity)
    write_once_json(root / "config.json", cfg)
    _environment(repo_root, root, phase)
    start = time.perf_counter()
    try:
        if phase == "source_audit":
            from .restoration_source import source_audit

            manifest = _local(root, "source/manifest.json", fetch)
            if manifest:
                saved = _json(manifest)
                for relative in saved["artifacts"]:
                    _need(root, relative, fetch)
                _need(root, "source/report.json", fetch)
            result = source_audit(dataset_root, root, cfg, say=say)
            manifest = _json(root / "source/manifest.json")
            result = {**result, "figures": [name for name in manifest["artifacts"] if name.endswith(".png")
                                             and (f"/{cfg['target']}.png" in name or "native_candidates" in name)]}
            return _save_report(root, phase, result)
        if phase == "report":
            return _summary(root, fetch)
        source = _read_source(root, fetch)
        report = _json(_need(root, "source/report.json", fetch))
        if digest(root / "source/manifest.json") != report["manifest_sha256"]:
            raise ValueError("Source manifest checksum differs")
        if phase in ("qc_import", "freeze_cohort"):
            from .restoration_source import import_qc_and_freeze

            if not qc_paths:
                frozen = _local(root, "cohort.json", fetch)
                if frozen:
                    return _cohort(root, fetch, source, cfg)
                raise StopRestoration("REFERENCE_QC_REQUIRED", "Fill two independent source-QC CSVs and set QC_CSVS")
            result = import_qc_and_freeze(root, qc_paths, cfg)
            return _save_report(root, phase, result) if result["status"] == "OK" else result
        if phase == "estimated_physics_eval":
            if cfg["physics"]["estimated_method"] is not None:
                raise StopRestoration("ESTIMATOR_NOT_IMPLEMENTED", "A validated estimator needs a separate amendment")
            return _save_report(root, phase, {"status": "ESTIMATOR_NOT_READY", "phase": phase})
        if phase == "review_import":
            from .restoration_review import import_review

            target = _report(root, "t08_review", fetch)
            if target is None:
                raise StopRestoration("PREREQUISITE_MISSING", "Finish t08_review first")
            mapping = _checked_json(root, "review/map.json", fetch)
            for relative in mapping["files"]:
                _need(root, relative, fetch)
            result = import_review(root, review_paths, cfg)
            return _save_report(root, phase, result) if result["status"] == "OK" else result
        if phase == "profile":
            backend = backend or RAM2Backend(cfg)
            return _profile(root, dataset_root, cfg, source, identity, fetch, backend, say, checkpoint)
        cohort = _cohort(root, fetch, source, cfg)
        if cohort["identity"]["manifest_sha256"] != report["manifest_sha256"]:
            raise ValueError("Cohort belongs to a different source manifest")
        if phase == "calibration":
            return _calibrate(root, dataset_root, cfg, source, cohort, identity, fetch, say)
        calibration = _report(root, "calibration", fetch)
        profile = _report(root, "profile", fetch)
        if calibration is None or profile is None:
            raise StopRestoration("PREREQUISITE_MISSING", "Complete profile and calibration before model evaluation")
        if profile["status"] != "OK" or not profile["within_budget_forecast"]:
            raise StopRestoration("PROFILE_REVIEW", "Review the repeatability/cost profile before scaling")
        backend = backend or RAM2Backend(cfg)
        if backend.identity != profile["model"]:
            raise ValueError("Model/runtime differs from profile; use a new run")
        if phase == "known_physics_eval":
            return _evaluate(root, dataset_root, cfg, source, cohort, calibration, identity, fetch, backend, say, checkpoint)
        known = _report(root, "known_physics_eval", fetch)
        if known is None or known["gate"]["status"] != "GO_TO_PHYSICS_VALIDATION":
            raise StopRestoration("SKIPPED_BY_GATE", "Known-physics primary and safety rules must pass before T08")
        return _t08(root, dataset_root, cfg, source, calibration, identity, fetch, backend, say, checkpoint)
    except StopRestoration as error:
        result = {"status": error.status, "phase": phase, "message": str(error)}
        write_once_json(root / "attempts" / f"{phase}_{_hash(result)[:12]}.json", result)
        say(f"{error.status}: {error}")
        return result
    except Exception as error:
        record = {"status": "ERROR", "phase": phase, "error_type": type(error).__name__,
                  "traceback": traceback.format_exc(), "elapsed_seconds": time.perf_counter() - start}
        write_once_json(root / "attempts" / f"{phase}_{time.time_ns()}.json", record)
        raise
