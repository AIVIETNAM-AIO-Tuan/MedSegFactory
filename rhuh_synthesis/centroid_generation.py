"""Bounded, image-only centroid pilot using frozen Stage5-r2 weights.

This fallback is an engineering editing demonstration. Stage5 ID1 meant
necrosis, so neither its companion mask stream nor a cavity-filled initial
image constitutes a learned postoperative cavity or trusted synthetic label.
The separate geometry record must explicitly permit generation first.
"""
import hashlib
import itertools
import json
import time
from pathlib import Path

SD_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
STAGE5_SHA256 = "ffdcb9cda7544802e1580ec2bb5b1dfa50ed748dbe2f1191ab95ffdaf700cd2c"
PROMPTS = (
    "Postoperative contrast-enhanced T1-weighted brain MRI. Resection cavity. Residual enhancing tumor in this volume: absent.",
    "Segmentation task: necrosis, peritumoral abnormality, enhancing tumor.",
    "",
)


def verify_inference_imports():
    """Import the complete sampler/IO closure before loading any model or patient."""
    import importlib
    import importlib.metadata
    import sys

    modules = ("model", "representation", "sampling", "scaffold_conditioning_io", "working_grid", "z_regularization")
    imported = {name: str(importlib.import_module("rhuh_synthesis." + name).__file__) for name in modules}
    packages = ("torch", "torchvision", "numpy", "scipy", "nibabel", "pydicom", "pandas", "matplotlib",
                "ipywidgets", "widgetsnbextension", "jupyterlab_widgets", "ipython", "traitlets", "comm",
                "diffusers", "transformers", "huggingface_hub", "accelerate", "safetensors", "tokenizers",
                "requests", "urllib3", "charset-normalizer", "idna", "certifi", "regex", "PyYAML", "tqdm",
                "psutil", "importlib_metadata", "zipp", "python-dateutil", "pytz", "tzdata", "contourpy",
                "cycler", "fonttools", "kiwisolver", "pyparsing", "decorator", "jedi", "matplotlib-inline",
                "prompt_toolkit", "pygments", "stack_data", "exceptiongroup", "asttokens", "executing",
                "pure_eval", "parso", "wcwidth", "six", "colorama")
    versions = {name: importlib.metadata.version(name) for name in packages}
    import numpy
    import torch

    return {"status": "FULL_INFERENCE_IMPORT_CLOSURE_READY", "python": sys.version, "modules": imported,
            "packages": versions, "torch_source": torch.__file__, "numpy_source": numpy.__file__}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path, value):
    path = Path(path)
    data = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError("Completed pilot record differs: " + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)


def prepare_public_text_assets(cache_dir):
    """Download only public SD1.5 text components, without account credentials."""
    from huggingface_hub import hf_hub_download

    cache = Path(cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    names = ["tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/tokenizer_config.json",
             "tokenizer/special_tokens_map.json", "text_encoder/config.json", "text_encoder/model.safetensors"]
    paths = {}
    for name in names:
        print("Public model preparation: " + name, flush=True)
        paths[name] = hf_hub_download(SD_REPO, name, revision=SD_REVISION, token=False,
            cache_dir=cache / "hub", local_dir=cache / "sd15")
    record = {"repo": SD_REPO, "revision": SD_REVISION, "authentication": "TOKEN_FALSE_PUBLIC_ONLY",
              "files": {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()}}
    _json(cache / "public_text_assets.json", record)
    return {"tokenizer": cache / "sd15/tokenizer", "text_encoder": cache / "sd15/text_encoder", "record": record}


class JointSDPAProcessor:
    """The original two-stage joint attention algebra, using fused SDPA.

    The image output uses queries from mask rows and keys/values from image
    rows. The mask output then queries that image output, as in DualAttnProcessor.
    This drops optional full attention maps, never swaps joint attention for
    ordinary independent attention. A small parity fixture precedes adoption.
    """

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, *args, **kwargs):
        import torch
        from torch.nn import functional as F

        if attention_mask is not None:
            raise ValueError("Joint SDPA pilot expects the original unmasked joint attention")
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        ndim = hidden_states.ndim
        if ndim == 4:
            batch, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch, channel, height * width).transpose(1, 2)
        if hidden_states.shape[0] % 2:
            raise ValueError("Joint attention needs equal image/mask row blocks")
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        image, mask = hidden_states.chunk(2, dim=0)

        def attention(query, key, value):
            count, tokens, inner = query.shape
            dim = inner // attn.heads
            q = query.view(count, tokens, attn.heads, dim).transpose(1, 2)
            k = key.view(count, key.shape[1], attn.heads, dim).transpose(1, 2)
            v = value.view(count, value.shape[1], attn.heads, dim).transpose(1, 2)
            result = F.scaled_dot_product_attention(q, k, v, dropout_p=0., is_causal=False, scale=attn.scale)
            return result.transpose(1, 2).reshape(count, tokens, inner).to(query.dtype)

        image = attention(attn.to_q(mask), attn.to_k(image), attn.to_v(image))
        mask = attention(attn.to_q_mask(image), attn.to_k_mask(mask), attn.to_v_mask(mask))
        result = attn.to_out[1](attn.to_out[0](torch.cat([image, mask], dim=0)))
        if ndim == 4:
            result = result.transpose(-1, -2).reshape(batch, channel, height, width)
        if attn.residual_connection:
            result = result + residual
        return result / attn.rescale_output_factor


def joint_sdpa_parity():
    """Small synthetic CPU check of joint attention before changing processors."""
    import torch

    from StableDiffusion.Our_Attention import Attention, DualAttnProcessor

    with torch.random.fork_rng():
        torch.manual_seed(20261205)
        layer = Attention(query_dim=32, heads=4, dim_head=8)
        # The joint modules in the model add these three trained projections.
        layer.to_q_mask = torch.nn.Linear(32, 32, bias=False)
        layer.to_k_mask = torch.nn.Linear(32, 32, bias=False)
        layer.to_v_mask = torch.nn.Linear(32, 32, bias=False)
        values = torch.randn(4, 17, 32)
        with torch.no_grad():
            expected = DualAttnProcessor(32)(layer, values)
            actual = JointSDPAProcessor()(layer, values)
        difference = float((expected - actual).abs().max())
    if difference > 1e-5:
        raise ValueError(f"Joint SDPA fixture failed: {difference}")
    return {"max_abs_float32": difference, "tolerance": 1e-5, "pass": True}


def prepare_generation_models(*, unet_config, vae_dir, text_assets, weights,
                              expected_sha256=STAGE5_SHA256, device="cuda"):
    """Load one complete frozen UNet, fp32 VAE and CPU text encoder.

    The UNet remains on CPU until its sampling turn; VAE encoding/decoding and
    UNet denoising use GPU in separate phases to stay within the laptop budget.
    """
    import importlib.metadata

    import torch
    from diffusers import AutoencoderKL
    from transformers import CLIPTextModel, CLIPTokenizer

    from StableDiffusion.Our_UNet import UNet2DConditionModel

    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("This bounded preparation requires the probed CUDA device")
    if sha256(weights) != expected_sha256:
        raise ValueError("Frozen generation checkpoint differs from its expected SHA256")
    parity = joint_sdpa_parity()
    state = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
    if state["conv_in.weight"].shape[1] != 11:
        raise ValueError("Fallback expects the 11-channel full Stage5/K1 state")
    config = json.loads(Path(unet_config).read_text(encoding="utf-8"))
    with torch.device("meta"):
        unet = UNet2DConditionModel.from_config(config, in_channels=11)
    unet.load_state_dict(state, strict=True, assign=True)
    unet = unet.to(dtype=torch.float16, device="cpu").eval().requires_grad_(False)
    replacements = 0
    processors = {}
    for name, processor in unet.attn_processors.items():
        if processor.__class__.__name__ == "DualAttnProcessor":
            processors[name] = JointSDPAProcessor()
            replacements += 1
        else:
            processors[name] = processor
    if replacements < 1:
        raise ValueError("No original joint attention processors found")
    unet.set_attn_processor(processors)
    vae = AutoencoderKL.from_pretrained(str(vae_dir), local_files_only=True, use_safetensors=True)
    vae = vae.to(device="cpu", dtype=torch.float32).eval().requires_grad_(False)
    tokenizer = CLIPTokenizer.from_pretrained(str(text_assets["tokenizer"]), local_files_only=True)
    encoder = CLIPTextModel.from_pretrained(str(text_assets["text_encoder"]), local_files_only=True,
                                           use_safetensors=True).float().eval().requires_grad_(False)
    tokens = tokenizer(list(PROMPTS), padding="max_length", max_length=77, truncation=True, return_tensors="pt")
    with torch.no_grad():
        text = encoder(tokens.input_ids)[0].detach().cpu()
    del encoder, tokens, state
    record = {"checkpoint_sha256": expected_sha256, "checkpoint_kind": "STAGE5_R2_IMAGE_ONLY_FALLBACK",
              "checkpoint_is_K1": False, "learned_cavity_label_claim": False,
              "dtype": {"unet": "float16", "vae": "float32", "text": "float32"},
              "joint_sdpa_replacements": replacements, "joint_sdpa_parity": parity,
              "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "packages": {name: importlib.metadata.version(name) for name in
                           ("diffusers", "transformers", "huggingface_hub", "safetensors")},
              "prompts": list(PROMPTS), "inference": "NOT_RUN_MODEL_PREPARATION_ONLY"}
    return {"unet": unet, "vae": vae, "text": text, "device": device, "record": record}


def synthetic_forward_profile(models):
    """One batch-pair CFG-shaped UNet call, random inputs only, at 512px latent size."""
    import torch

    unet, device = models["unet"], models["device"]
    unet.to(device=device, dtype=torch.float16)
    torch.cuda.reset_peak_memory_stats()
    began = time.perf_counter()
    try:
        generator = torch.Generator(device="cpu").manual_seed(20261205)
        sample = torch.randn((4, 11, 64, 64), generator=generator).to(device=device, dtype=torch.float16)
        text = torch.randn((4, 77, 768), generator=generator).to(device=device, dtype=torch.float16)
        with torch.no_grad():
            result = unet(sample, torch.full((4,), 501, device=device), encoder_hidden_states=text).sample
        torch.cuda.synchronize()
        if tuple(result.shape) != (4, 4, 64, 64) or not bool(torch.isfinite(result).all()):
            raise ValueError("Synthetic fp16 forward has invalid shape or nonfinite output")
        return {"status": "SYNTHETIC_FORWARD_FINITE", "shape": list(result.shape),
                "seconds": time.perf_counter() - began,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "max_abs_output": float(result.abs().max()), "patient_inputs": False}
    finally:
        unet.cpu()
        torch.cuda.empty_cache()


def _load_geometry(case_dir):
    import numpy as np

    folder = Path(case_dir).resolve()
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    if record.get("eligible_for_generation") is not True:
        raise ValueError("Geometry gate did not explicitly permit this patient pilot")
    source = folder / "generation_inputs.npz"
    if record.get("files", {}).get(source.name) != sha256(source):
        raise ValueError("Generation inputs differ from the frozen geometry record")
    required = {"pre_image", "pre_label", "pre_foreground", "frame_affine",
                "ZERO_core", "PLUS_core", "ZERO_R", "PLUS_R", "commonF", "commonweight"}
    with np.load(source, allow_pickle=False) as saved:
        if not required <= set(saved.files):
            raise ValueError("Frozen geometry input contract is incomplete")
        allowed = required | {"ZERO_start", "PLUS_start"}
        # POST arrays may share the source container; never deserialize or use
        # those targets in this generation path, even for normalization.
        arrays = {name: saved[name] for name in sorted(allowed & set(saved.files))}
    shape = arrays["pre_image"].shape
    if len(shape) != 3 or not np.isfinite(arrays["pre_image"]).all():
        raise ValueError("PRE image must be finite ZYX")
    for name in required - {"frame_affine"}:
        if arrays[name].shape != shape:
            raise ValueError("Geometry input shape differs: " + name)
    for name in ("ZERO_core", "PLUS_core", "ZERO_R", "PLUS_R", "commonF", "pre_foreground"):
        if not np.isin(arrays[name], (0, 1)).all():
            raise ValueError("Geometry mask is not binary: " + name)
    if (not np.isfinite(arrays["commonweight"]).all() or arrays["commonweight"].min() < 0
            or arrays["commonweight"].max() > 1):
        raise ValueError("Invalid common edit weight")
    if not np.isin(arrays["pre_label"], (0, 1, 2, 3)).all():
        raise ValueError("PRE label ontology differs")
    affine = np.asarray(arrays["frame_affine"], float)
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0., 0., 0., 1.])
            or not np.allclose(affine[:3, :3].T @ affine[:3, :3], np.eye(3), atol=1e-6)):
        raise ValueError("This pilot requires an orthogonal 1-mm frame")
    return arrays, record


def prepare_source_images(arrays):
    """PRE-only shared fill and arm starts, clamped to the declared commonF."""
    import numpy as np
    from scipy import ndimage

    pre = np.asarray(arrays["pre_image"], np.float32)
    support = np.asarray(arrays["pre_foreground"], bool)
    field = np.asarray(arrays["commonF"], bool)
    fg = pre[support & (pre > 0)]
    if not len(fg):
        raise ValueError("No positive PRE support for the shared source level")
    mu, median = float(np.quantile(fg, .1)), float(np.median(fg))
    fill = mu + .5 * (median - mu)
    source = {}
    for arm in ("ZERO", "PLUS"):
        if arm + "_start" in arrays:
            start = np.asarray(arrays[arm + "_start"], np.float32)
        else:
            core = np.asarray(arrays[arm + "_core"], bool)
            distance = ndimage.distance_transform_edt(~core)
            weight = np.where(core, 1., np.clip(1. - (distance - .5) / 2., 0., 1.)) * field
            start = ((1. - weight) * pre + weight * fill).astype(np.float32)
        if start.shape != pre.shape or not np.isfinite(start).all():
            raise ValueError("Invalid initial source: " + arm)
        source[arm] = np.where(field, start, pre).astype(np.float32)
    return source, {"mu": mu, "brain_median": median, "shared_level_f": .5, "shared_fill": fill,
                    "outside_commonF": "EXACT_PRE_COPY_BEFORE_ENCODING",
                    "spatial_mechanism": "DIFFERENT_SOURCE_INITIALIZATION_WITH_SAME_COMMON_EDIT_REGION",
                    "post_target_read": False}


def run_centroid_generation(case_dir, output_dir, *, models, slice_indices, seed=11,
                            max_seconds=900., smoke=True):
    """Generate ZERO/PLUS image edits only after the explicit geometry gate.

    Three adjacent slices are the initial smoke. Twelve slices are permitted
    only by an explicit second call with smoke=False and its own output tag.
    The generated companion mask is never exported as a cavity label.
    """
    import numpy as np
    import torch

    from .model import encode_pre_image, mask_fractions, reference_ddim_scheduler
    from .representation import crop_forward, make_crop_map
    from .sampling import LocalizedEdit, decode_images, latent_support, sample_sequence
    from .scaffold_conditioning_io import write_checked_nifti
    from .working_grid import crop_image, image_back
    from .z_regularization import ar1_noise

    arrays, geometry = _load_geometry(case_dir)
    indices = [int(i) for i in slice_indices]
    limit = 3 if smoke else 12
    if (not indices or len(indices) > limit or any(b != a + 1 for a, b in itertools.pairwise(indices))
            or indices[0] < 0 or indices[-1] >= len(arrays["pre_image"])):
        raise ValueError("Use one contiguous, explicitly frozen slab within the pilot slice cap")
    output = Path(output_dir).resolve()
    if output == Path(case_dir).resolve() or output.is_relative_to(Path(case_dir).resolve()):
        raise ValueError("Generation output must be a separate new run")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Pilot output already holds files; preserve it and use a fresh generation tag")
    output.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    record = {"case": geometry.get("case", "UNKNOWN"),
              "purpose": "RETROSPECTIVE_GEOMETRY_IMAGE_EDITING_DEMO_ONLY", "clinical_validation": "NOT_PERFORMED",
              "geometry_record_sha256": sha256(Path(case_dir) / "record.json"),
              "model": models["record"], "slice_indices": indices, "seed": int(seed), "smoke": bool(smoke),
              "sampling": {"steps": 50, "t_start": 501, "executed_steps": 26, "guidance_scale": 7.5,
                           "noise_rho": .9, "eta": 0., "batch_pairs": 1}, "arms": {}, "files": {}}
    _json(output / "identity.json", record)
    unet, vae, device = models["unet"], models["vae"], models["device"]
    try:
        pre = np.asarray(arrays["pre_image"], np.float32)
        support = np.asarray(arrays["pre_foreground"], bool)
        crop = make_crop_map(support, crop_mm=192, out_px=512)
        field = np.asarray(arrays["commonF"], bool)
        if (field[indices] & ~crop["covered_yx"][None]).any():
            raise ValueError("Editable pilot region leaves the frozen working crop")
        selected = np.asarray(indices)
        labels = crop_forward(np.asarray(arrays["pre_label"])[selected], crop).astype(np.uint8)
        latent_region = latent_support(crop_forward(field[selected].astype(np.uint8), crop).astype(bool))
        grid_pre = crop_image(pre[selected], crop)
        source, source_record = prepare_source_images(arrays)
        record["source_preparation"] = source_record

        def encode_grid(grid):
            parts = []
            for z in range(len(grid)):
                x = torch.from_numpy(np.ascontiguousarray(grid[z:z + 1]))[:, None]
                parts.append(encode_pre_image(vae, x).float().cpu())
            return torch.cat(parts)

        vae.to(device=device, dtype=torch.float32)
        z_pre = encode_grid(grid_pre)
        starts = {arm: encode_grid(crop_image(image[selected], crop)) for arm, image in source.items()}
        with torch.no_grad():
            empty = vae.encode(torch.full((1, 3, 512, 512), -1., device=device)).latent_dist.mean
            empty = (empty * float(vae.config.scaling_factor)).float().cpu().expand(len(indices), -1, -1, -1).clone()
        vae.cpu()
        torch.cuda.empty_cache()
        m_pre = mask_fractions(labels)
        noise = ar1_noise(torch.randn((2 * len(indices), *z_pre.shape[1:]),
                                    generator=torch.Generator().manual_seed(int(seed))), .9, indices)
        embeds = [models["text"][i:i + 1].expand(len(indices), -1, -1).to(device=device, dtype=torch.float16)
                  for i in range(3)]
        for arm in ("ZERO", "PLUS"):
            if time.perf_counter() - began > max_seconds:
                raise TimeoutError("Bounded generation budget exhausted before " + arm)
            unet.to(device=device, dtype=torch.float16)
            torch.cuda.reset_peak_memory_stats()
            step_start = time.perf_counter()
            edit = LocalizedEdit(starts[arm], empty, noise, latent_region, torch.ones_like(latent_region), 501, False)
            image_latent, _ = sample_sequence(unet, reference_ddim_scheduler(),
                z_pre.to(device=device, dtype=torch.float16), m_pre.to(device=device, dtype=torch.float16),
                embeds[0], embeds[2], embeds[1], embeds[2], edit=edit, batch=1,
                num_inference_steps=50, guidance_scale=7.5)
            peak = torch.cuda.max_memory_allocated() / 2**30
            image_latent = image_latent.float().cpu()
            unet.cpu()
            torch.cuda.empty_cache()
            vae.to(device=device, dtype=torch.float32)
            decoded = np.concatenate([decode_images(vae, image_latent[z:z + 1]) for z in range(len(indices))])
            vae.cpu()
            torch.cuda.empty_cache()
            if not np.isfinite(decoded).all():
                raise FloatingPointError("Generated MRI slab contains NaN/Inf")
            framed = image_back(decoded, crop, pre.shape[1:])
            weight = np.asarray(arrays["commonweight"], np.float32)[selected]
            allowed = field[selected] & np.isfinite(framed)
            composed = pre.copy()
            slab = source[arm][selected].copy()
            slab[allowed] = ((1. - weight[allowed]) * slab[allowed] + weight[allowed] * framed[allowed])
            composed[selected] = slab
            outside = ~field
            if not np.array_equal(composed[outside], pre[outside]):
                raise ValueError("Composed output changed outside the declared editable field")
            path = output / (arm + "_generated_mri.nii.gz")
            write_checked_nifti(path, composed, arrays["frame_affine"], np.float32)
            record["files"][path.name] = sha256(path)
            raw_path = output / (arm + "_raw_generated_slab.npz")
            raw_mapping = np.diag([crop["pixel_mm"], crop["pixel_mm"], 1., 1.])
            raw_mapping[:3, 3] = [crop["axes"][1]["start"] + .5 * crop["pixel_mm"] - .5,
                                  crop["axes"][0]["start"] + .5 * crop["pixel_mm"] - .5, indices[0]]
            np.savez_compressed(raw_path, image=decoded, frame_image=framed,
                                slice_indices=np.asarray(indices, np.int32), frame_affine=arrays["frame_affine"],
                                raw_grid_affine=arrays["frame_affine"] @ raw_mapping)
            record["files"][raw_path.name] = sha256(raw_path)
            record["arms"][arm] = {"status": "ENGINEERING_IMAGE_ONLY_REVIEW_REQUIRED",
                "seconds": time.perf_counter() - step_start, "peak_unet_allocated_gib": peak,
                "generated_slices": len(indices), "full_volume_generated": False,
                "outside_field_max_change": 0., "companion_mask_stream": "FREE_SAMPLED_DISCARDED_NOT_A_CAVITY_LABEL",
                "pre_latent_sha256": hashlib.sha256(z_pre.numpy().tobytes()).hexdigest(),
                "pre_label_fractions_sha256": hashlib.sha256(m_pre.numpy().tobytes()).hexdigest(),
                "source_init_sha256": hashlib.sha256(starts[arm].numpy().tobytes()).hexdigest()}
            print(f"{arm}: {len(indices)} slices generated; peak {peak:.2f} GiB", flush=True)
        record["status"] = "ENGINEERING_IMAGE_ONLY_REVIEW_REQUIRED"
    except Exception as exc:
        record.update(status="FAILED", reason=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        unet.cpu()
        vae.cpu()
        torch.cuda.empty_cache()
        record["seconds"] = time.perf_counter() - began
        _json(output / "record.json", record)
    return record
