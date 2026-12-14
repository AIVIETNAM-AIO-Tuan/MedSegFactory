"""2D -> 3D weight transfer, strict loading, state hashes and source records of EXP-2026-029 (card §7).

Transfer rule (``inflate``): Linear, LayerNorm, GroupNorm weights and every bias are copied; a Conv2d 1x1 kernel becomes
Conv3d 1x1x1; a 3x3 kernel becomes ``W3[:, :, k] = W2 / 3`` for k = 0, 1, 2 (the response of ONE kernel at an interior
voxel of a volume that repeats the same plane along Z equals the 2D response; zero padding at the Z ends, stride-2 Z
downsampling and volume GroupNorm make the whole network NOT equivalent, card §7). Any other kernel shape, a missing or
unexpected key, or a shape that does not follow the rule is refused: nothing is ever loaded partially. The 14-channel
stem keeps the 4 noisy columns and adds exact zeros for columns 4:14 (320 x 10 x 27 = 86,400 values).

The author UNet checkpoint is MSF's 2D ``checkpoint-300.pth`` (diffusers-format keys of the vendored
``StableDiffusion/Our_UNet.py``, including ``attn3.to_q_mask`` etc.); the VAE is the SD 1.5 diffusers AutoencoderKL.
Both are 2D weights inflated to 3D, not volume-pretrained models.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import torch

MSF_REPO = "JohnWeck/StableDiffusion"
MSF_FILE = "checkpoint-300.pth"
MSF_SHA256 = "5d47436f90293afc145cd7f37a4972e53cd441e4697e3a9200414f09108921c7"
MSF_2D_TENSORS = 814
MSF_2D_JCA_TENSORS = 128
MSF_2D_PARAMETERS = 946_266_244
SD_REPO = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SD_REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
SD_VAE_FILES = ("vae/config.json", "vae/diffusion_pytorch_model.safetensors")
SD_UNET_CONFIG = "unet/config.json"
SD_VAE_SCALING_DEFAULT = 0.18215
NOISY_CHANNELS = 4
STEM_KEY = "conv_in.weight"
UNET_STATUS = "inflated_from_2d (MSF 2D author checkpoint; not trained on volumes)"
VAE_STATUS = "inflated_from_2d (not a volume-pretrained VAE)"
BLOCKED_WEIGHTS = "BLOCKED_WEIGHTS"


class WeightError(ValueError):
    """A transfer or load that would not be complete and exact."""


# ------------------------------------------------------------------------------------------------ inflate ----
def _inflate_conv(name, w2, shape3, expand_in):
    if len(shape3) != 5:
        raise WeightError(f"{name}: a Conv2d kernel {tuple(w2.shape)} needs a Conv3d target, got {shape3}")
    out2, in2, kh, kw = (int(s) for s in w2.shape)
    out3, in3, kz, ky, kx = shape3
    if (kh, kw) == (1, 1):
        if (kz, ky, kx) != (1, 1, 1):
            raise WeightError(f"{name}: 1x1 kernel must become 1x1x1, target {shape3}")
        w3 = w2.unsqueeze(2).clone()
    elif (kh, kw) == (3, 3):
        if (kz, ky, kx) != (3, 3, 3):
            raise WeightError(f"{name}: 3x3 kernel must become 3x3x3, target {shape3}")
        w3 = (w2 / 3).unsqueeze(2).expand(-1, -1, 3, -1, -1).clone()
    else:
        raise WeightError(f"{name}: kernel {kh}x{kw} has no transfer rule (only 1x1 and 3x3)")
    if out3 != out2:
        raise WeightError(f"{name}: output channels {out2} -> {out3}")
    if in3 == in2:
        return w3
    if name in expand_in and in3 > in2:
        pad = torch.zeros((out3, in3 - in2, kz, ky, kx), dtype=w3.dtype, device=w3.device)
        return torch.cat([w3, pad], dim=1)
    raise WeightError(f"{name}: input channels {in2} -> {in3} not allowed")


def inflate(sd2d, sd3d_shapes, *, expand_in=()):
    """The complete 3D state dict (in ``sd3d_shapes`` order) from a 2D one; refuses anything partial or unknown.

    ``sd3d_shapes`` maps every target name to its shape; ``expand_in`` lists the keys whose input channels may grow
    with exact zeros (the stem only)."""
    names2, names3 = set(sd2d), set(sd3d_shapes)
    missing, unexpected = sorted(names3 - names2), sorted(names2 - names3)
    if missing or unexpected:
        raise WeightError(f"Key sets differ: {len(missing)} missing (e.g. {missing[:3]}), {len(unexpected)} unexpected "
                          f"(e.g. {unexpected[:3]})")
    out = OrderedDict()
    for name, shape in sd3d_shapes.items():
        shape3 = tuple(int(s) for s in shape)
        w2 = sd2d[name]
        if not torch.is_tensor(w2):
            raise WeightError(f"{name}: not a tensor ({type(w2).__name__})")
        if w2.ndim == 4:
            w3 = _inflate_conv(name, w2, shape3, set(expand_in))
        elif w2.ndim > 4:
            raise WeightError(f"{name}: {w2.ndim}-D source tensor has no transfer rule")
        else:
            if tuple(w2.shape) != shape3:
                raise WeightError(f"{name}: shape {tuple(w2.shape)} -> {shape3} has no transfer rule")
            w3 = w2.clone()
        if tuple(w3.shape) != shape3:
            raise WeightError(f"{name}: inflated to {tuple(w3.shape)}, target {shape3}")
        out[name] = w3
    return out


def _shapes(model):
    return OrderedDict((k, tuple(v.shape)) for k, v in model.state_dict().items())


def transfer_unet(author_state_dict, in_channels, **unet_kwargs):
    """The UNet3D state dict (``in_channels`` 4 or 14, other UNet3D options as keywords) from the 2D author one."""
    from .unet import UNet3D

    in_channels = int(in_channels)
    stem = author_state_dict.get(STEM_KEY)
    if stem is None or stem.ndim != 4 or int(stem.shape[1]) != NOISY_CHANNELS:
        raise WeightError(f"The author stem must be a 4-channel Conv2d kernel, got "
                          f"{None if stem is None else tuple(stem.shape)}")
    if in_channels < NOISY_CHANNELS:
        raise WeightError(f"in_channels {in_channels} < {NOISY_CHANNELS} noisy channels")
    with torch.device("meta"):
        target = UNet3D(in_channels, **unet_kwargs)
    expand = (STEM_KEY,) if in_channels > NOISY_CHANNELS else ()
    return inflate(author_state_dict, _shapes(target), expand_in=expand)


def transfer_vae(vae2d_state_dict, **vae_kwargs):
    """The AutoencoderKL3D state dict from a diffusers AutoencoderKL state dict (current attention key names)."""
    from .vae import AutoencoderKL3D

    with torch.device("meta"):
        target = AutoencoderKL3D(**vae_kwargs)
    return inflate(vae2d_state_dict, _shapes(target))


def load_strict(model, state, *, assign=False):
    """Load ``state`` into ``model`` only if keys and shapes match exactly (no missing, no unexpected, no reshape)."""
    expected = model.state_dict()
    missing, unexpected = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
    mismatched = [k for k in expected if k in state and tuple(state[k].shape) != tuple(expected[k].shape)]
    if missing or unexpected or mismatched:
        raise WeightError(f"Strict load refused: {len(missing)} missing (e.g. {missing[:3]}), {len(unexpected)} "
                          f"unexpected (e.g. {unexpected[:3]}), {len(mismatched)} shape mismatches "
                          f"(e.g. {mismatched[:3]})")
    result = model.load_state_dict(state, strict=True, assign=assign)
    if result.missing_keys or result.unexpected_keys:
        raise WeightError(f"Strict load reported {result}")
    return count_report(state)


# ------------------------------------------------------------------------------------------------ hashes ----
def _tensor_bytes(t):
    t = t.detach()
    if t.device.type == "meta":
        raise WeightError("A meta tensor has no bytes to hash")
    t = t.to("cpu").contiguous()
    if t.dtype == torch.bfloat16:
        t = t.view(torch.int16)
    return t.numpy().tobytes()


def state_sha256(state_dict):
    """SHA-256 over the sorted names, each with dtype, shape and bytes (independent of insertion order)."""
    h = hashlib.sha256()
    for name in sorted(state_dict):
        t = state_dict[name]
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        h.update(str(t.dtype).encode())
        h.update(repr(tuple(t.shape)).encode())
        h.update(_tensor_bytes(t))
    return h.hexdigest()


def file_sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def count_report(state_dict):
    """Counts of a state dict: tensors, values, and the ``.attn3.`` (JCA) share."""
    jca = [k for k in state_dict if ".attn3." in k]
    return {"tensors": len(state_dict), "parameters": int(sum(int(v.numel()) for v in state_dict.values())),
            "attn3_tensors": len(jca), "attn3_parameters": int(sum(int(state_dict[k].numel()) for k in jca))}


_INT_VIEW = {torch.float64: torch.int64, torch.float32: torch.int32, torch.float16: torch.int16,
             torch.bfloat16: torch.int16}


def stem_zero_check(model, in_channels):
    """Bitwise check that ``conv_in.weight[:, 4:]`` is +0 everywhere (the new condition columns before training)."""
    w = model.conv_in.weight.detach()
    in_channels = int(in_channels)
    if int(w.shape[1]) != in_channels:
        raise WeightError(f"conv_in has {w.shape[1]} input channels, expected {in_channels}")
    cols = w[:, NOISY_CHANNELS:].contiguous()
    if cols.numel() == 0:
        return {"ok": True, "columns": [NOISY_CHANNELS, in_channels], "values": 0, "nonzero_bits": 0}
    bits = cols.view(_INT_VIEW[cols.dtype]) if cols.dtype in _INT_VIEW else cols
    nonzero = int((bits != 0).sum())
    return {"ok": nonzero == 0, "columns": [NOISY_CHANNELS, in_channels], "values": int(cols.numel()),
            "nonzero_bits": nonzero}


# ------------------------------------------------------------------------------------------------ sources ----
def vae_scaling(config):
    """``(scaling_factor, source)`` from a diffusers VAE config (SD 1.5's has none: the diffusers default)."""
    if "scaling_factor" in config:
        return float(config["scaling_factor"]), "config"
    return SD_VAE_SCALING_DEFAULT, "diffusers_default_absent_from_config"


def source_record(*, role, repo, revision, files, licence, config=None, status):
    """One provenance record: repo, immutable revision, file SHA-256 map, licence string, config and status."""
    record = {"role": role, "repo": repo, "revision": revision, "files": dict(files), "licence": licence,
              "config": config, "status": status}
    record["blocked"] = BLOCKED_WEIGHTS if (not licence or not repo or not revision or not files) else None
    return record


PERMANENT_SOURCE_ERRORS = ("RepositoryNotFoundError", "RevisionNotFoundError", "EntryNotFoundError",
                           "GatedRepoError", "DisabledRepoError")
RETRY_WAITS_S = (5.0, 20.0)  # three attempts in all, spaced out (slow calls to the Hub)


def is_transient(error):
    """A source error a later session may not meet again: network, timeout or HTTP 429 / 5xx. A missing repository,
    revision or file, a gated or disabled repository and any other HTTP status are permanent (BLOCKED_WEIGHTS)."""
    if type(error).__name__ in PERMANENT_SOURCE_ERRORS:
        return False
    status = getattr(getattr(error, "response", None), "status_code", None)
    if status is not None:
        return int(status) == 429 or int(status) >= 500
    return isinstance(error, (OSError, ConnectionError, TimeoutError))  # requests' errors are OSError


def with_retry(function, *, waits=RETRY_WAITS_S, sleep=time.sleep):
    """``function()`` with up to ``len(waits)`` retries of a transient error (``is_transient``), waiting between
    attempts; a permanent error or the last transient one is raised."""
    for attempt in range(len(waits) + 1):
        try:
            return function()
        except Exception as error:
            if attempt == len(waits) or not is_transient(error):
                raise
            sleep(waits[attempt])
    raise AssertionError("unreachable")


def failed_source(role, repo, revision, error):
    """The record of a source that could not be read: BLOCKED_WEIGHTS, and ``transient`` when a later session may
    succeed (the runner then stops the session before the weights lock instead of blocking the arms)."""
    return {"role": role, "repo": repo, "revision": revision, "blocked": BLOCKED_WEIGHTS,
            "reason": f"{type(error).__name__}: {error}", "transient": is_transient(error)}


def _licence(repo, revision=None):
    from huggingface_hub import model_info

    info = with_retry(lambda: model_info(repo, revision=revision, token=False))
    card = getattr(info, "card_data", None) or getattr(info, "cardData", None)
    licence = None
    if card is not None:
        licence = getattr(card, "license", None)
        if licence is None and hasattr(card, "get"):
            licence = card.get("license")
    return (str(licence) if licence else None), getattr(info, "sha", None)


def load_author_checkpoint(path, *, expected_sha256=MSF_SHA256):
    """The MSF 2D state dict (``torch.load(weights_only=True)``) after the file SHA-256 check."""
    digest = file_sha256(path)
    if digest != expected_sha256:
        raise WeightError(f"{Path(path).name} hashes to {digest[:12]}, expected {expected_sha256[:12]}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise WeightError(f"Expected a state dict, got {type(state).__name__}")
    return state


def vae2d_state_from_pretrained(path, **kwargs):
    """``(state_dict, raw_config)`` of a diffusers AutoencoderKL from a local folder or repo/subfolder.

    The state dict has the current key names (diffusers converts deprecated attention names at load); the config is
    the file as stored (``load_config``, no defaults filled in), so ``vae_scaling`` can tell a stored
    ``scaling_factor`` from the diffusers default."""
    from diffusers import AutoencoderKL

    raw = dict(AutoencoderKL.load_config(path, **kwargs))
    vae = AutoencoderKL.from_pretrained(path, **kwargs)
    return OrderedDict((k, v.detach().clone()) for k, v in vae.state_dict().items()), raw


def fetch_sources(cache_dir):
    """Colab only: download the MSF author checkpoint and the SD 1.5 VAE/UNet config at the pinned revision without
    credentials, hash them and read the licences. A path with a missing licence or source is ``BLOCKED_WEIGHTS``.
    Never called by tests."""
    from huggingface_hub import hf_hub_download

    cache = Path(cache_dir)
    out = {}
    try:
        msf_licence, msf_revision = _licence(MSF_REPO)
        path = with_retry(lambda: hf_hub_download(MSF_REPO, MSF_FILE, revision=msf_revision, token=False,
                                                  cache_dir=cache / "hub"))
        digest = file_sha256(path)
        rec = source_record(role="unet_2d_author", repo=MSF_REPO, revision=msf_revision, files={MSF_FILE: digest},
                            licence=msf_licence, status=UNET_STATUS)
        rec["path"] = str(path)
        if digest != MSF_SHA256:
            rec["blocked"] = BLOCKED_WEIGHTS
            rec["reason"] = f"SHA-256 {digest} != pinned {MSF_SHA256}"
        elif rec["blocked"]:
            rec["reason"] = "missing licence or source"
    except Exception as error:  # noqa: BLE001 - recorded; a transient one stops the session in the runner
        rec = failed_source("unet_2d_author", MSF_REPO, None, error)
    out["unet"] = rec
    try:
        sd_licence, _ = _licence(SD_REPO, SD_REVISION)
        files, paths = {}, {}
        for name in (*SD_VAE_FILES, SD_UNET_CONFIG):
            p = with_retry(lambda name=name: hf_hub_download(SD_REPO, name, revision=SD_REVISION, token=False,
                                                             cache_dir=cache / "hub"))
            files[name], paths[name] = file_sha256(p), str(p)
        config = json.loads(Path(paths["vae/config.json"]).read_text(encoding="utf-8"))
        scale, scale_source = vae_scaling(config)
        rec = source_record(role="vae_2d_sd15", repo=SD_REPO, revision=SD_REVISION, files=files, licence=sd_licence,
                            config=config, status=VAE_STATUS)
        rec.update({"paths": paths, "scaling_factor": scale, "scaling_factor_source": scale_source,
                    "vae_dir": str(Path(paths["vae/config.json"]).parent)})
        if rec["blocked"]:
            rec["reason"] = "missing licence or source"
    except Exception as error:  # noqa: BLE001 - recorded; a transient one stops the session in the runner
        rec = failed_source("vae_2d_sd15", SD_REPO, SD_REVISION, error)
    out["vae"] = rec
    return out
