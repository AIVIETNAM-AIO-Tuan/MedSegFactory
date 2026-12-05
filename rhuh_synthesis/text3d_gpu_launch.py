"""Colab storage/model setup for the TEXT3D main GPU notebook.

The notebook owns authentication and storage mounting only. This module loads
the already selected K1 model, then calls the reusable main training runner.
It does not connect this Codex session to a user's Colab runtime.
"""

import hashlib
import json
import os
import re
import time
import traceback
from copy import deepcopy
from pathlib import Path


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            result.update(block)
    return result.hexdigest()


def validate_run_tag(value):
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value) is None:
        raise ValueError("RUN_TAG must be a new plain name, without slashes or spaces")
    return value


def apply_command_texts(cfg, command_texts=None):
    """Compile actual notebook commands before loading models; never read POST."""
    from .text3d_scenarios import compile_scenario

    configured = deepcopy(cfg)
    generation = configured["generation"]
    commands = generation["command_text"] if command_texts is None else command_texts
    if not isinstance(commands, dict) or set(commands) != set(generation["patients"]):
        raise ValueError("Provide one declared command for each generation case (T16 and T15)")
    generation["command_text"] = dict(commands)
    for alias, text in commands.items():
        record = compile_scenario(text, image_noise_seed=generation["seed"])
        declared_max = (record["magnitude_range_mm"] or [record["magnitude_mm"]])[-1]
        if declared_max > 10:
            raise ValueError("This main run supports declared displacements up to 10 mm")
        generation["patients"][alias]["ret_flag"] = record["ret_flag"]
    return configured


def check_k1(record, cfg, bundle_metadata=None, *, dataset_root=None, repo_root=None):
    """Bind initialization to K1's saved record, rather than an arbitrary file."""
    from .e_series import sha256_of

    if record.get("run") != "K1":
        raise ValueError("The initialization record is not K1")
    if record.get("weights", {}).get("step") != cfg["model"]["k1_step"]:
        raise ValueError("The saved K1 step differs from the main GPU recipe")
    if sha256_of(record["lineage"]) != record.get("lineage_sha256"):
        raise ValueError("K1 lineage does not match its recorded digest")
    if bundle_metadata is not None:
        from .text3d_probe import load_config, training_sources

        if dataset_root is None:
            raise ValueError("K1 cohort verification requires the frozen dataset_root")
        root = Path(dataset_root)
        cohort_cfg = load_config(repo_root)
        documents = {}
        for name in ("split", "policy"):
            path = root / cohort_cfg["dataset"][name]
            if _sha(path) != bundle_metadata[name + "_sha256"]:
                raise ValueError(f"Frozen {name} file bytes differ from the private TRAIN bundle")
            documents[name] = json.loads(path.read_text(encoding="utf-8"))
        # The bundle pins original bytes; historical K1 pins canonical JSON content.
        # Derive both from the same verified files, never accept either hash blindly.
        sources = training_sources(root, cohort_cfg)
        expected = {path.stem: bundle_metadata["source_exports"][alias]["npz_sha256"]
                    for alias, path in sources.items()}
        lineage = record["lineage"]
        rhuh = lineage.get("rhuh", {})
        mismatches = [name for name in ("split", "policy")
                      if rhuh.get(name + "_sha256") != sha256_of(documents[name])]
        if rhuh.get("exports") != expected:
            mismatches.append("patient-to-export hashes")
        if lineage.get("members", {}).get("RHUH") != sorted(expected):
            mismatches.append("RHUH membership")
        if lineage.get("members", {}).get("LUMIERE", []):
            mismatches.append("unexpected LUMIERE members")
        if mismatches:
            raise ValueError("K1 training sources/split/policy differ from the private TRAIN bundle: "
                             + ", ".join(mismatches))
    for value in (record["weights"]["sha256"], record["start"]["author_checkpoint_sha256"]):
        if not isinstance(value, str) or re.fullmatch(r"[a-fA-F0-9]{64}", value) is None:
            raise ValueError("K1 lacks a valid weight/checkpoint SHA256")
    return record


def gpu_information():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU runtime in Colab, then Run all. No CPU training fallback is used.")
    return {"device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
            "torch": torch.__version__, "vram_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
            "bf16_supported": torch.cuda.is_bf16_supported()}


def load_gpu_models(cfg, k1_record, k1_path, *, say=print):
    """Load the project's existing frozen encoders and author's UNet factory."""
    import torch
    from diffusers import AutoencoderKL, DDPMScheduler
    from huggingface_hub import hf_hub_download
    from transformers import CLIPTextModel, CLIPTokenizer

    from StableDiffusion.Our_UNet import UNet2DConditionModel

    from .model import reference_ddim_scheduler, scheduler_mismatches
    from .stage3 import clip_encoder, load_reference_unet

    model = cfg["model"]
    if _sha(k1_path) != k1_record["weights"]["sha256"]:
        raise ValueError("Downloaded K1 weights differ from their record")
    checkpoint = hf_hub_download(model["msf_repo"], model["msf_file"])
    if _sha(checkpoint) != k1_record["start"]["author_checkpoint_sha256"]:
        raise ValueError("The author checkpoint differs from K1's initialization")
    unet_config = UNet2DConditionModel.load_config(model["sd_repo"], subfolder="unet")

    def make_unet4():
        unet, report = load_reference_unet(UNet2DConditionModel, unet_config, checkpoint)
        if unet is None:
            raise ValueError(f"The author UNet checkpoint has incompatible keys: {report}")
        return unet

    say("Loading frozen VAE and CLIP; then the main run will build one shared TRAIN cache")
    vae = AutoencoderKL.from_pretrained(model["sd_repo"], subfolder="vae").to("cuda").eval().requires_grad_(False)
    encoder = CLIPTextModel.from_pretrained(
        model["sd_repo"], subfolder="text_encoder").to("cuda").eval().requires_grad_(False)
    tokenizer = CLIPTokenizer.from_pretrained(model["sd_repo"], subfolder="tokenizer")
    sampler = reference_ddim_scheduler()
    if scheduler_mismatches(sampler):
        raise ValueError("Sampling scheduler differs from the project's DDIM recipe")
    models = {"vae": vae, "encode_text": clip_encoder(tokenizer, encoder, "cuda"),
              "text_encoder": encoder, "codec": model["mask_codec"], "scheduler": sampler,
              "noise_scheduler": DDPMScheduler.from_pretrained(model["sd_repo"], subfolder="scheduler")}
    torch.cuda.reset_peak_memory_stats()
    return make_unet4, models


def launch_colab_main(*, api, dataset_root, bundle_path, run_tag, repo_root=".", command_texts=None,
                      local_root="/content/text3d_main", say=print):
    """Start a fresh main run on the user's Colab GPU and persist outputs to Drive.

    All private input and output data stays in the user's authorized Colab/Drive.
    The API client is created by the notebook after the user authenticates.
    """
    from .cavity_targets import text_config_for
    from .drive_api import DriveInventory, DriveRun
    from .text3d_gpu_data import load_bundle, load_gpu_config
    from .text3d_gpu_run import run_gpu_main
    from .text3d_probe import load_config, training_sources

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    validate_run_tag(run_tag)
    repo, dataset = Path(repo_root).resolve(), Path(dataset_root).resolve()
    cfg = apply_command_texts(load_gpu_config(repo), command_texts)
    hardware = gpu_information()
    say(f"GPU: {hardware['device']} ({hardware['vram_gib']:.1f} GiB); main training, no separate overfit")
    bundle = load_bundle(bundle_path)
    sources = training_sources(dataset, load_config(repo))
    # Check private input presence/binding before downloading/loading large models.
    if len(sources) != 24:
        raise ValueError("The main run uses all 24 accepted TRAIN sources")
    for alias, path in sources.items():
        if not path.is_file() or _sha(path) != bundle.metadata["source_exports"][alias]["npz_sha256"]:
            raise ValueError(f"{alias}: TRAIN export is missing or differs from the private bundle")
    local = Path(local_root) / run_tag
    if local.exists() and any(local.iterdir()):
        raise FileExistsError("This local run already has files. Preserve it and choose a new RUN_TAG.")
    inventory = DriveInventory(api)
    output_drive = DriveRun.open(
        api, ("RHUH-GBM", "synthesis"), ("EXP-2026-014", "text3d_gpu", run_tag), local,
        expect_in_base=("EXP-2026-001",), create=True, inventory=inventory)
    local.mkdir(parents=True, exist_ok=True)
    say("Drive folder selected; shared metadata inventory, no capacity check or test-upload probe")
    k1_drive = DriveRun.open(
        api, ("RHUH-GBM", "synthesis"), ("EXP-2026-010", "train", cfg["model"]["k1_tag"]),
        Path(local_root) / "K1_read_only", expect_in_base=("EXP-2026-001",), inventory=inventory)
    record = check_k1(json.loads(k1_drive.fetch("record.json").read_text(encoding="utf-8")), cfg,
                      bundle.metadata, dataset_root=dataset, repo_root=repo)
    k1_path = k1_drive.fetch(record["weights"]["file"])
    k1 = {"path": k1_path, "sha256": record["weights"]["sha256"],
          "lineage_sha256": record["lineage_sha256"]}
    e1 = json.loads((repo / "configs/experiments/EXP-2026-001.json").read_text(encoding="utf-8"))
    e10 = json.loads((repo / "configs/experiments/EXP-2026-010.json").read_text(encoding="utf-8"))
    cfg["text_config"] = text_config_for(e1["text"], e10["text_class_names"])

    def publish(paths=None):
        result = output_drive.sync(paths=paths)
        say(f"Drive: {result['uploaded']} uploaded, {result['kept']} kept, {len(result['failed'])} pending")
        return result

    started = time.perf_counter()
    try:
        import torch

        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        make_unet4, models = load_gpu_models(cfg, record, k1_path, say=say)
        report = run_gpu_main(dataset, bundle_path, local, make_unet4=make_unet4, models=models,
                              k1=k1, cfg=cfg, repo_root=repo, publish=publish, say=say)
        published = output_drive.confirm()
        summary = {"run_tag": run_tag, "gpu": hardware, "seconds": time.perf_counter() - started,
                   "report": report, "drive_confirmed": published, "local_output": str(local)}
        say(f"Main run finished; Drive confirmed={published}")
        return summary
    except Exception:
        # Preserve genuine failure evidence; do not report a stopped GPU run as completed.
        local.mkdir(parents=True, exist_ok=True)
        failure = local / "launcher_failure.txt"
        with failure.open("x", encoding="utf-8") as stream:
            stream.write(traceback.format_exc())
        # One failure group also includes partial logs and startup metadata.
        # The sibling feature/optimizer cache is outside this output root.
        publish()
        raise
