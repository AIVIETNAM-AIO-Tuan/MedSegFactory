"""EXP034 observed TRAIN pilot. Bridge frozen EXP031 HR moments to EXP029 diffusion.

This cache contains POST targets for supervised fitting. Only zPRE and the six
maps enter C, with K_obs and the prompt bit explicitly oracle conditions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..msf3d import conditions as cond
from ..msf3d import vae031_grid as grid
from ..msf3d import vae031_run as V
from ..msf3d import weights as wt
from ..msf3d.geometry import ModelFrame
from ..msf3d.pipeline import CLIP_FILES
from ..msf3d.training import TrainCase
from ..msf3d.vae031_model import _read_rgb
from . import codec


def _hr_maps(inputs):
    """Exact 1x3x3 voxel fractions, aligned with the zero-padded triplets of the HR codec."""
    pre = inputs["pre_label"]
    pad, _ = grid._geometry(pre.shape[-2:])

    def pool(x):
        native = torch.as_tensor(x, dtype=torch.float32)
        if native.ndim != 3 or tuple(native.shape) != pre.shape:
            raise ValueError("Spatial maps must share the same model grid")
        # Z acts as batch. No merging of adjacent axial slices.
        return F.avg_pool2d(F.pad(native[:, None], pad), 3, stride=3)[:, 0]

    maps = torch.stack([pool(pre == k) for k in (1, 2, 3)] + [pool(inputs[k]) for k in ("K", "F", "alpha")])
    if not torch.isfinite(maps).all() or maps.min() < 0 or maps.max() > 1:
        raise ValueError("Invalid HR condition maps")
    return maps


def _moments(model, native, is_mask, chunk, device):
    """[4,Z,H,W] CPU posterior parameters before applying the SD latent scale."""
    encoded = V.codec.encode_label(native, V.RGB) if is_mask else V.codec.encode_image(native)
    x = torch.as_tensor(encoded, dtype=torch.float32, device=device).unsqueeze(0)
    depth, height, width = native.shape
    shape = (4, depth, (height + 2) // 3, (width + 2) // 3)
    outputs = [torch.empty(shape, dtype=torch.float32, device="cpu") for _ in range(2)]
    for start in range(0, depth, chunk):
        stop = min(start + chunk, depth)
        moments = model.moments(x, start, stop, is_mask=is_mask)
        for out, part in zip(outputs, moments, strict=True):
            if part.shape != (stop - start, 4, *shape[-2:]) or not torch.isfinite(part).all():
                raise ValueError(f"Invalid HR posterior at slices [{start}, {stop})")
            out[:, start:stop].copy_(part.transpose(0, 1))
    return outputs


def _contexts(p):
    """Use EXP029's pinned CLIP fetch alone. The UNet and original 3D VAE are not needed here."""
    src = p._fetch_clip()
    if (src.get("blocked") or src.get("transient") or src.get("repo") != wt.SD_REPO
            or src.get("revision") != wt.SD_REVISION or not src.get("licence")
            or set(src.get("files", {})) != set(CLIP_FILES)):
        raise V.R.IntegrityError(f"CLIP source verification failed: {src.get('reason', 'incomplete source')}")
    for name, digest in src["files"].items():
        if wt.file_sha256(src["paths"][name]) != digest:
            raise V.R.IntegrityError(f"CLIP hash mismatch for {name}")
    previous = p._sources
    try:
        p._sources = {"clip": src}
        tokenizer, _ = p._clip_models()
        tokens = cond.check_tokens(tokenizer, name=f"{wt.SD_REPO}@{wt.SD_REVISION}/tokenizer")
        contexts = {"empty": p._embed([""])[0]}
        for h in (0, 1):
            contexts["image", h], contexts["label", h] = p._embed(cond.prompts(h))
        for value in contexts.values():
            if value.shape != (cond.TOKENS, p.context_dim) or not torch.isfinite(value).all():
                raise ValueError("Invalid CLIP embedding")
        record = {k: src[k] for k in ("repo", "revision", "licence", "files")}
        return contexts, {**record, "token_sha256": tokens["sha256"]}
    finally:
        p._sources = previous
        p._release_clip()


def _frozen_ref(ref, frame):
    """Keep evaluation arrays on CPU and persist only the locked geometry needed by decode."""
    result = {key: torch.from_numpy(np.array(value, copy=True)) if isinstance(value, np.ndarray)
              else V.R.plain(value) for key, value in ref.items()}
    result["model_frame"] = V.R.plain(frame.record())
    return result


def restore_ref(ref):
    """Return the EXP029 evaluator's reference, including native affine, ROI and validity masks."""
    return {k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v for k, v in ref.items()}


def _pilot_case(backend, model, alias, chunk):
    locked, targets = backend.pipeline._case(alias)
    inputs = cond.observed_inputs(cond.CaseRefs(locked.pre_case, locked.geometry, targets))
    if inputs["path"] != "observed_train" or not inputs["oracle"]:
        raise V.R.IntegrityError("Expected an observed TRAIN case")
    values = {}
    for row, key, mask in (("pre", "pre_image", False), ("image", "target_image", False),
                           ("label", "target_ids", True)):
        print(f"HR cache {alias} {row} {inputs[key].shape}", flush=True)
        mean, logvar = _moments(model, inputs[key], mask, chunk, backend.device)
        if row == "pre":
            values["condition"] = cond.condition_stack(backend.scaling * mean, _hr_maps(inputs))
        else:
            values[row + "_mean"], values[row + "_logvar"] = mean, logvar
    case = TrainCase(alias=alias, h=int(inputs["h"]), **values)
    return vars(case), _frozen_ref(backend.reference(alias), locked.geometry.frame)


@torch.no_grad()
def make_cache(repo, data_root, codec_root, config, device):
    """Return a CPU weights_only-compatible cache. Never use this oracle cache for PRE-only inference."""
    backend = codec.make_backend(repo, data_root, device)
    chunk = config["codec_chunk"]
    print("HR cache verifying TRAIN and FIT22/CHECK2 identities", flush=True)
    lock, roles = V.cohort(backend, backend.cfg, backend.parent)
    meta = V.get(Path(codec_root) / "run.json")
    if (lock["lock_sha256"] != meta["cohort"] or roles != meta["roles"]
            or backend.scaling != float(backend.parent["models"]["scaling_factor"])):
        raise V.R.IntegrityError("Cache cohort, CHECK2 or scaling differs from frozen codec")
    model = codec.load_codec(repo, codec_root, config, device)
    cases, refs = {}, {}
    for alias in ("P1", "N1"):
        cases[alias], refs[alias] = _pilot_case(backend, model, alias, chunk)
        if tuple(cases[alias]["image_mean"].shape[1:]) != tuple(config["shapes"][alias]):
            raise V.R.IntegrityError(f"Wrong HR latent grid for {alias}")
        if refs[alias]["tr_alias"] != roles["pilot"][alias] or cases[alias]["h"] != int(alias == "P1"):
            raise V.R.IntegrityError(f"Wrong TRAIN pilot identity or presence for {alias}")
    del model
    print("HR cache checking CLIP revision, weights and prompt tokens", flush=True)
    contexts, clip = _contexts(backend.pipeline)
    return {"cases": cases, "contexts": contexts, "refs": refs, "scaling": backend.scaling, "clip": clip}


@torch.no_grad()
def decode(model, z_image, z_label, scaling, ref, device, chunk):
    """Unpacked [1,4,Z,H,W] latents -> image, IDs in source geometry and raw MRI out-of-range fraction."""
    if model.kind != "HR" or type(chunk) is not int or chunk < 1 or not np.isfinite(scaling) or scaling <= 0:
        raise ValueError("Expected HR codec, positive slice chunk and finite positive scaling")
    record = ref["model_frame"]
    frame = ModelFrame(tuple(record["source_shape_zyx"]), tuple(map(tuple, record["source_affine"])),
                       tuple(record["origin_zyx"]), tuple(record["shape_zyx"]))
    if (tuple(ref["pre"].shape) != frame.source_shape_zyx
            or not np.array_equal(np.asarray(ref["affine"]), frame.source_affine_array)
            or not np.array_equal(frame.affine, np.asarray(record["affine"]))):
        raise ValueError("Decoded frame differs from the reference")
    depth, height, width = frame.shape_zyx
    expected = (1, 4, depth, (height + 2) // 3, (width + 2) // 3)
    for latent in (z_image, z_label):
        if tuple(latent.shape) != expected or not latent.is_floating_point() or not torch.isfinite(latent).all():
            raise ValueError(f"Expected finite unpacked HR latent {expected}")
    outputs = []
    outside, total = 0, 0
    for is_mask, latent in enumerate((z_image, z_label)):
        native = np.empty(frame.shape_zyx, np.uint8 if is_mask else np.float32)
        for start in range(0, depth, chunk):
            stop = min(start + chunk, depth)
            z = latent[0, :, start:stop].transpose(0, 1).contiguous().to(device, torch.float32)
            raw = model.decode(z / scaling)
            if raw.shape[:2] != (stop - start, 3) or not torch.isfinite(raw).all():
                raise ValueError(f"Invalid HR decode at slices [{start}, {stop})")
            if not is_mask:
                outside += int(((raw < -1) | (raw > 1)).sum())
                total += raw.numel()
            back = grid.ids_back if is_mask else grid.image_back
            native[start:stop] = back(_read_rgb(raw, bool(is_mask)), (height, width)).cpu().numpy()
        outputs.append(frame.to_source(native, 0))
    return outputs[0], outputs[1], outside / total
