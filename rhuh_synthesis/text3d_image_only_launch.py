"""Colab launch of the matched image-only continuation; no local GPU execution."""

import hashlib
import json
import os
import subprocess
import time
import traceback
from copy import deepcopy
from pathlib import Path

from .text3d_gpu_launch import (
    _sha,
    apply_command_texts,
    check_k1,
    gpu_information,
    load_gpu_models,
    validate_run_tag,
)

CONFIG = "configs/experiments/EXP-2026-014-A1-IMAGE-ONLY.json"


def load_image_only_config(repo_root="."):
    """Permit the registered ablation only, preserving the H12 recipe otherwise."""
    from .text3d_gpu_data import load_gpu_config

    repo = Path(repo_root)
    cfg = json.loads((repo / CONFIG).read_text(encoding="utf-8"))
    expected = deepcopy(load_gpu_config(repo))
    expected.update(version="text3d-image-only-v1", experiment="EXP-2026-014-A1-IMAGE-ONLY",
                    scope="MATCHED_IMAGE_ONLY_CONTINUATION")
    expected["training"].update(arms=["I12"], mask_teacher="NONE_legacy_p_only_sampling_pool",
                                image_loss_weight=0.5)
    expected["generation"]["batch"] = 2
    expected["model"].update(image_only_channels=12, joint_attention="zero_residual_after_K1_load")
    expected["baseline"] = {"run_tag": "gpu_main_r3", "optional": True, "arms": ["H11", "H12"]}
    expected["claims"].update(mask_generation=False, clinical_validation=False)
    if cfg != expected:
        raise ValueError("Image-only config differs from the registered matched I12 recipe")
    return cfg


def _write(path, document):
    Path(path).write_text(json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8")


def _identity(repo, cfg, bundle, k1, hardware):
    names = ("text3d_image_only_launch.py", "text3d_image_only_run.py", "text3d_image_only_model.py",
             "text3d_image_only_data.py", "text3d_image_only_review.py", "text3d_gpu_run.py",
             "text3d_gpu_data.py", "text3d_geometry.py", "text3d_scenarios.py", "text3d_probe.py",
             "text3d_review.py", "text3d_review_figures.py", "training.py", "sampling.py", "model.py",
             "working_grid.py", "scaffold_conditioning.py", "scaffold_conditioning_experiment.py",
             "scaffold_conditioning_io.py", "stage3.py", "colab_packages.py")
    files = [repo / "rhuh_synthesis" / name for name in names]
    files += [repo / "StableDiffusion" / name for name in
              ("Our_UNet.py", "Our_AttnBlock.py", "Our_Attention.py")]
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=False)
    identity = {"version": "text3d-image-only-v1", "config": cfg, "bundle_sha256": bundle.sha256,
                "source_exports": bundle.metadata["source_exports"], "k1_sha256": k1["sha256"],
                "k1_lineage_sha256": k1["lineage_sha256"],
                "code_sha256": {str(path.relative_to(repo)): _sha(path) for path in files},
                "git_sha": git.stdout.strip() if git.returncode == 0 else None, "hardware": hardware,
                "stochastic_comparison": "same patient draws/budget; training noise consumption differs",
                "limitations": ["K1 image weights previously saw joint training",
                                "two TRAIN examples and one inference seed; no generalization claim"]}
    identity["identity_sha256"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return identity


def _baseline(api, inventory, local_root, cfg, say):
    """Optional completed-r3 images, without downloading weights or soft masks."""
    from .text3d_review_colab import _existing_run

    tag = cfg["baseline"]["run_tag"]
    root = Path(local_root)
    legacy = root.parent / "text3d_main" / tag
    path = legacy if (legacy / "report.json").is_file() else root / ("baseline_" + tag)
    try:
        baseline = _existing_run(path, tag, api, inventory, say)
        report = json.loads((baseline / "report.json").read_text(encoding="utf-8"))
        return baseline, report.get("training", {}).get("H12"), {"status": "AVAILABLE", "run_tag": tag}
    except Exception as error:  # noqa: BLE001 - optional baseline must not discard the I12 run
        reason = f"{type(error).__name__}: {error}"
        say("Historical H12 comparison unavailable; I12 will still be evaluated against PRE/fill: " + reason)
        return None, None, {"status": "UNAVAILABLE", "run_tag": tag, "reason": reason}


def launch_colab_image_only(*, api, dataset_root, bundle_path, run_tag, repo_root=".",
                           command_texts=None, local_root="/content/text3d_image_only", say=print):
    """Train I12, generate real image outputs, score and publish grouped results."""
    from .cavity_targets import text_config_for
    from .drive_api import DriveInventory, DriveRun
    from .text3d_gpu_data import load_bundle
    from .text3d_image_only_run import prepare_image_only_cache, run_image_only_main
    from .text3d_probe import load_config, training_sources

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    validate_run_tag(run_tag)
    repo, dataset = Path(repo_root).resolve(), Path(dataset_root).resolve()
    cfg = apply_command_texts(load_image_only_config(repo), command_texts)
    hardware = gpu_information()
    say(f"GPU: {hardware['device']} ({hardware['vram_gib']:.1f} GiB); I12 image only, 500 updates")
    bundle = load_bundle(bundle_path)
    cpu_config = load_config(repo)
    sources = training_sources(dataset, cpu_config)
    if set(sources) != set(bundle.metadata["source_exports"]) or len(sources) != 24:
        raise ValueError("Expected exactly the 24 frozen TRAIN source aliases")
    for alias, path in sources.items():
        if not path.is_file() or _sha(path) != bundle.metadata["source_exports"][alias]["npz_sha256"]:
            raise ValueError(f"{alias}: TRAIN export is missing or differs from the private bundle")
    output = Path(local_root) / run_tag
    private = output.with_name(output.name + "_local")
    if (output.exists() and any(output.iterdir())) or private.exists():
        raise FileExistsError("Existing run/private cache is immutable; use a new RUN_TAG")
    inventory = DriveInventory(api)
    drive = DriveRun.open(api, ("RHUH-GBM", "synthesis"), ("EXP-2026-014", "image_only", run_tag), output,
                          expect_in_base=("EXP-2026-001",), create=True, inventory=inventory)
    k1_drive = DriveRun.open(api, ("RHUH-GBM", "synthesis"),
                             ("EXP-2026-010", "train", cfg["model"]["k1_tag"]),
                             Path(local_root) / "K1_read_only", expect_in_base=("EXP-2026-001",),
                             inventory=inventory)
    record = check_k1(json.loads(k1_drive.fetch("record.json").read_text(encoding="utf-8")), cfg,
                      bundle.metadata, dataset_root=dataset, repo_root=repo)
    k1_path = k1_drive.fetch(record["weights"]["file"])
    k1 = {"path": k1_path, "sha256": record["weights"]["sha256"],
          "lineage_sha256": record["lineage_sha256"]}
    e1 = json.loads((repo / "configs/experiments/EXP-2026-001.json").read_text(encoding="utf-8"))
    e10 = json.loads((repo / "configs/experiments/EXP-2026-010.json").read_text(encoding="utf-8"))
    cfg["text_config"] = text_config_for(e1["text"], e10["text_class_names"])
    output.mkdir(parents=True, exist_ok=True)
    identity = _identity(repo, cfg, bundle, k1, hardware)
    _write(output / "config.json", cfg)
    _write(output / "identity.json", identity)

    def publish(paths=None):
        status = drive.sync(paths=paths)
        say(f"Drive: {status['uploaded']} uploaded, {status['kept']} kept, {len(status['failed'])} pending")
        return status

    started = time.perf_counter()
    try:
        import torch

        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        baseline_dir, baseline_training, baseline_status = _baseline(api, inventory, local_root, cfg, say)
        make_unet4, models = load_gpu_models(cfg, record, k1_path, say=say)
        cache, cache_report = prepare_image_only_cache(
            dataset, bundle_path, models["vae"], models["encode_text"], cfg["text_config"], cfg,
            repo_root=repo, say=say)
        report = run_image_only_main(cfg=cfg, cache=cache, cache_report=cache_report, models=models,
                                     make_unet4=make_unet4, k1=k1, dataset_root=dataset,
                                     cpu_config=cpu_config, output_dir=output, local_dir=private,
                                     identity=identity, baseline_training=baseline_training,
                                     publish=publish, say=say)
        report["baseline"] = baseline_status
        report["identity_sha256"] = identity["identity_sha256"]
        _write(output / "report.json", report)
        # Evaluation reads POST only after the PRE-only generation stage has returned.
        from .text3d_image_only_review import review_image_only_run

        review = review_image_only_run(output, dataset, repo_root=repo, baseline_dir=baseline_dir, say=say)
        _write(output / "review_summary.json", review)
        publish()
        confirmed = drive.confirm()
        summary = {"run_tag": run_tag, "gpu": hardware, "seconds": time.perf_counter() - started,
                   "report": report, "review": review, "drive_confirmed": confirmed,
                   "local_output": str(output), "baseline": baseline_status}
        say(f"I12 training/generation/review finished; Drive confirmed={confirmed}")
        return summary
    except Exception:
        (output / "launcher_failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        publish()
        raise
