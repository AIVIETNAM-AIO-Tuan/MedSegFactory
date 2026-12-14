"""EXP-2026-029 image and label codecs in 3D (card §3.1): the rules of ``rhuh_synthesis.codec`` with the channel axis
moved from -3 ([..., 3, H, W]) to -4 ([..., 3, Z, Y, X]); arrays are ``[3, Z, Y, X]`` or ``[B, 3, Z, Y, X]``.

Reuse: every encode/decode below calls the 2D function of ``rhuh_synthesis.codec`` on ``np.moveaxis`` views (decoding
in Z chunks, exact because both decoders act voxel by voxel across the three channels), so the 3D rule is the 2D rule:
- image: T1ce in [0, 1] repeated into three channels, x -> 2x - 1 (``codec.encode_image``); decode: each channel
  x / 2 + 0.5 clipped to [0, 1] (the MSF pipeline's clamp, ``Our_Pipe.py`` L564, as ``sampling.decode_images``), T1ce
  = mean of the three clipped channels; the raw channels are returned unclipped with the out-of-range share and the
  channel spread;
- ``scalar_id_over_max_rgb`` (``codec.encode_mask`` / ``decode_mask``, MSF reference): three copies of 2 ID / 3 - 1;
  decode clamps to [0, 1], skimage ``rgb2gray`` weights 0.2125 / 0.7154 / 0.0721, ``np.round(3 gray)`` (half to even),
  clip 0..3;
- ``class_separated_rgb`` (``codec.encode_mask_channels`` / ``decode_mask_channels``): channels ID1 / ID2 / ID3 = +1
  where present else -1, background all -1; decode clamps to [0, 1], the strongest channel wins when > 0.5 (strict),
  else ID0; exact ties go to the higher ID.

Additions (3D only): non-finite decoder output and out-of-range inputs are refused instead of passing silently.
``CODEC_SHA256[name]`` hashes the codec's name and rule text so a run can pin it; ``IMAGE_CODEC_SHA256`` likewise.
``format_round_trip`` is the card §8.1.2 control without the VAE: pad to the model grid, encode, decode, inverse.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .. import codec as C2D
from .geometry import ModelFrame

CHANNEL_AXIS = -4
LABEL_IDS = (0, 1, 2, 3)
IMAGE_TOLERANCE = 1e-6
DECODE_CHUNK = 16

IMAGE_RULE = ("t1ce in [0,1] repeated into 3 channels on axis -4, x -> 2x-1 (float32); decode: each channel x/2+0.5 "
              "clipped to [0,1], t1ce = mean of the 3 clipped channels; raw channels kept unclipped; out-of-range = "
              "share of raw channel values outside [-1,1]; spread = max-min over channels of x/2+0.5 before clipping")
CODEC_RULES = {
    "scalar_id_over_max_rgb": (
        "encode: 3 copies of 2*ID/3-1 on axis -4 (ID/max_id with max_id 3, [0,1] -> [-1,1], float32); decode: "
        "x/2+0.5 clipped to [0,1], gray = 0.2125 R + 0.7154 G + 0.0721 B (skimage rgb2gray), "
        "ID = clip(round_half_to_even(3*gray), 0, 3)"),
    "class_separated_rgb": (
        "encode: channels (ID1, ID2, ID3) on axis -4, +1 where the voxel has that ID else -1, background all -1 "
        "(float32); decode: x/2+0.5 clipped to [0,1]; the strongest channel wins if its value > 0.5 (strict) else ID0; "
        "exact ties go to the higher ID"),
}


def _rule_sha256(name, rule):
    text = json.dumps({"name": name, "rule": rule, "axis": CHANNEL_AXIS, "ids": list(LABEL_IDS)}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


CODEC_SHA256 = {name: _rule_sha256(name, rule) for name, rule in CODEC_RULES.items()}
IMAGE_CODEC_SHA256 = _rule_sha256("t1ce_repeat3", IMAGE_RULE)


def _codec(name):
    if name not in CODEC_RULES:
        raise ValueError(f"Unknown label codec {name!r}; known: {sorted(CODEC_RULES)}")
    return C2D.MASK_CODECS[name]


def _channels_first(array_2d_layout):
    """[..., Z, 3, Y, X] (the 2D layout per slice) -> [..., 3, Z, Y, X]."""
    return np.ascontiguousarray(np.moveaxis(array_2d_layout, -3, CHANNEL_AXIS))


def _raw(raw):
    raw = np.asarray(raw)
    if raw.ndim < 4 or raw.shape[CHANNEL_AXIS] != 3:
        raise ValueError(f"Expected [..., 3, Z, Y, X], got {tuple(raw.shape)}")
    if raw.dtype.kind != "f" or not np.isfinite(raw).all():
        raise ValueError("Decoder output must be finite floating point")
    return raw


def encode_image(image):
    """[..., Z, Y, X] T1ce in [0, 1] -> [..., 3, Z, Y, X] float32 in [-1, 1]."""
    image = np.asarray(image)
    if image.ndim < 3 or image.dtype.kind != "f":
        raise ValueError("The image must be a floating [..., Z, Y, X] volume")
    if not np.isfinite(image).all() or float(image.min()) < 0.0 or float(image.max()) > 1.0:
        raise ValueError("The image must be finite in [0, 1]")
    return _channels_first(C2D.encode_image(image))


def decode_image(raw, *, chunk=DECODE_CHUNK):
    """``[..., 3, Z, Y, X]`` decoder output -> dict: ``t1ce`` [..., Z, Y, X] float32 in [0, 1], ``raw`` (float32,
    unclipped), ``out_of_range_fraction`` (raw channel values outside [-1, 1]), per channel, and the channel spread
    (max - min of x / 2 + 0.5 over the three channels, before clipping): max and mean."""
    raw = _raw(raw)
    t1ce = np.empty(raw.shape[:-4] + raw.shape[-3:], np.float32)
    outside = np.zeros(3, np.int64)
    spread_max, spread_sum = 0.0, 0.0
    for z0 in range(0, raw.shape[-3], int(chunk)):
        part = np.asarray(raw[..., z0:z0 + int(chunk), :, :], np.float64)
        unit = part / 2.0 + 0.5
        t1ce[..., z0:z0 + int(chunk), :, :] = np.clip(unit, 0.0, 1.0).mean(axis=CHANNEL_AXIS)
        bad = (part < -1.0) | (part > 1.0)
        outside += np.moveaxis(bad, CHANNEL_AXIS, 0).reshape(3, -1).sum(axis=1)
        spread = unit.max(axis=CHANNEL_AXIS) - unit.min(axis=CHANNEL_AXIS)
        spread_max = max(spread_max, float(spread.max(initial=0.0)))
        spread_sum += float(spread.sum())
    per_channel = int(raw.size // 3)
    return {"t1ce": t1ce, "raw": np.asarray(raw, np.float32).copy(),
            "out_of_range_fraction": float(outside.sum() / raw.size),
            "out_of_range_fraction_per_channel": [float(v / per_channel) for v in outside],
            "channel_spread_max": spread_max, "channel_spread_mean": spread_sum / max(per_channel, 1),
            "rule_sha256": IMAGE_CODEC_SHA256}


def encode_label(ids, codec):
    """[..., Z, Y, X] integer IDs 0..3 -> [..., 3, Z, Y, X] float32 in [-1, 1] by the named codec."""
    ids = np.asarray(ids)
    if ids.ndim < 3 or ids.dtype.kind not in "iu":
        raise ValueError("The label must be an integer [..., Z, Y, X] volume")
    if not np.isin(ids, LABEL_IDS).all():
        raise ValueError("Label IDs must be 0, 1, 2 or 3")
    encode, _ = _codec(codec)
    return _channels_first(encode(ids))


def decode_label(raw, codec, *, chunk=DECODE_CHUNK):
    """``[..., 3, Z, Y, X]`` decoder output -> [..., Z, Y, X] uint8 IDs by the named codec (decoded in Z chunks)."""
    raw = _raw(raw)
    _, decode = _codec(codec)
    out = np.empty(raw.shape[:-4] + raw.shape[-3:], np.uint8)
    for z0 in range(0, raw.shape[-3], int(chunk)):
        part = np.moveaxis(raw[..., z0:z0 + int(chunk), :, :], CHANNEL_AXIS, -3)
        out[..., z0:z0 + int(chunk), :, :] = decode(part)
    return out


def format_round_trip(image, ids, frame, codec, *, image_fill=0.0, label_fill=0):
    """Card §8.1.2 without the VAE: source arrays -> model grid (pad/crop) -> encode -> decode -> source frame.

    ``ids_identical`` compares the whole source frame (a label voxel cut by the model grid fails it, and is counted);
    the image error is taken on the source voxels the model grid covers (the uncovered ones are reported, never
    scored). Passes when the IDs are voxel-identical and the image error is <= 1e-6."""
    if not isinstance(frame, ModelFrame):
        raise TypeError("format_round_trip needs the case's ModelFrame")
    image = np.asarray(image, np.float32)
    ids = np.asarray(ids)
    if image.shape != tuple(frame.source_shape_zyx) or ids.shape != image.shape:
        raise ValueError("The image and the IDs must be on the frame's source grid")
    model_image = frame.to_model(image, image_fill)
    model_ids = frame.to_model(ids, label_fill)
    decoded = decode_image(encode_image(model_image))
    decoded_ids = decode_label(encode_label(model_ids, codec), codec)
    back_image = frame.to_source(decoded["t1ce"], image_fill)
    back_ids = frame.to_source(decoded_ids.astype(ids.dtype), label_fill)
    covered = frame.covered_source()
    error = np.abs(back_image.astype(np.float64) - image.astype(np.float64))
    image_error = float(error[covered].max(initial=0.0))
    mismatched = back_ids != ids
    result = {"codec": codec, "codec_sha256": CODEC_SHA256[codec], "image_codec_sha256": IMAGE_CODEC_SHA256,
              "ids_identical": bool(not mismatched.any()), "id_mismatch_voxels": int(mismatched.sum()),
              "id_mismatch_by_source_id": {int(v): int((mismatched & (ids == v)).sum()) for v in LABEL_IDS},
              "model_grid_ids_identical": bool(np.array_equal(decoded_ids, model_ids.astype(np.uint8))),
              "image_max_error_covered": image_error,
              "label_voxels_outside_model_grid": int(((ids != label_fill) & ~covered).sum()),
              "image_voxels_outside_model_grid": int(((image != np.float32(image_fill)) & ~covered).sum()),
              "image_out_of_range_fraction": decoded["out_of_range_fraction"],
              "tolerance": IMAGE_TOLERANCE}
    result["pass"] = bool(result["ids_identical"] and image_error <= IMAGE_TOLERANCE)
    return result
