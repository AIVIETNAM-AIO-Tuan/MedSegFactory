"""Working grid of the selected representation (crop192_512_class_rgb).

Each patient's exported 1 mm frame arrays are mapped onto a 192 x 192 mm in-plane
crop centred on that patient's pre-op foreground (pre-op only, inference-safe),
sampled at 512 x 512 px (0.375 mm). Rules, fixed before any scoring:

- MRI forward: bilinear interpolation at crop-pixel centres; centres outside the
  frame's voxel-centre range sample 0, the normalized exterior value (the frame
  border is background, far from any brain).
- Labels forward: nearest neighbour (``representation.crop_forward``).
- Labels back to 1 mm: voxel-wise most frequent ID (``representation.crop_back``).
- MRI back to 1 mm: box average of the crop pixels whose centres fall in each
  voxel. Voxels the crop does not cover are NaN, i.e. no prediction: scoring
  treats them as missing, never as background.

Every axial slice is kept; only the in-plane grid changes.
"""

import numpy as np
from scipy import ndimage

from .representation import crop_back, crop_forward, make_crop_map

SELECTED = {"name": "crop192_512_class_rgb", "crop_mm": 192.0, "out_px": 512, "mask_codec": "class_separated_rgb"}


def crop_image(volume_zyx, crop):
    """``[Z, H, W]`` normalized MRI -> ``[Z, out_px, out_px]`` by bilinear sampling."""
    volume = np.asarray(volume_zyx, dtype=np.float32)
    (ay, ax) = crop["axes"]
    pixel = crop["pixel_mm"]
    # Pixel i centre in voxel-centre coordinates: start + (i + 0.5) * pixel - 0.5.
    matrix = np.diag([1.0, pixel, pixel])
    offset = [0.0, ay["start"] + 0.5 * pixel - 0.5, ax["start"] + 0.5 * pixel - 0.5]
    out_px = crop["out_px"]
    return ndimage.affine_transform(
        volume, matrix, offset=offset, output_shape=(volume.shape[0], out_px, out_px),
        order=1, mode="constant", cval=0.0, prefilter=False,
    ).astype(np.float32)


def image_back(slices, crop, frame_hw):
    """``[N, out_px, out_px]`` MRI -> ``[N, H, W]``: box average per voxel, NaN if uncovered."""
    slices = np.asarray(slices, dtype=np.float64)
    (ay, ax) = crop["axes"]
    height, width = frame_hw
    valid = ay["valid"][:, None] & ax["valid"][None, :]
    flat = (np.clip(ay["voxel"], 0, height - 1)[:, None] * width + np.clip(ax["voxel"], 0, width - 1)[None, :])[valid]
    counts = np.bincount(flat, minlength=height * width).reshape(height, width)
    out = np.full((len(slices), height, width), np.nan, dtype=np.float32)
    covered = counts > 0
    for n, image in enumerate(slices):
        sums = np.bincount(flat, weights=image[valid], minlength=height * width).reshape(height, width)
        out[n][covered] = (sums[covered] / counts[covered]).astype(np.float32)
    return out


def to_working_grid(arrays, *, crop_mm=SELECTED["crop_mm"], out_px=SELECTED["out_px"]):
    """Return ``(crop, grid_arrays)`` for one exported patient.

    ``grid_arrays`` holds ``pre_image``/``post_image`` (bilinear) and
    ``pre_label``/``label``/``pre_foreground`` (nearest) on the crop grid, plus
    the crop coverage counts. The crop comes from ``pre_foreground`` only.
    """
    crop = make_crop_map(arrays["pre_foreground"], crop_mm=crop_mm, out_px=out_px)
    labels = {name: crop_forward(np.asarray(arrays[name]), crop) for name in ("pre_label", "label")}
    grid = {
        "pre_image": np.clip(crop_image(arrays["pre_image"], crop), 0.0, 1.0),
        "post_image": np.clip(crop_image(arrays["post_image"], crop), 0.0, 1.0),
        "pre_label": labels["pre_label"].astype(np.uint8),
        "label": labels["label"].astype(np.uint8),
        "pre_foreground": crop_forward(np.asarray(arrays["pre_foreground"]).astype(np.uint8), crop).astype(bool),
        "excluded_foreground_voxels": crop["excluded_foreground_voxels"],
        "excluded_label_voxels": int(((np.asarray(arrays["label"]) > 0) & ~crop["covered_yx"][None]).sum()),
    }
    return crop, grid


def to_image_only_grid(arrays, *, crop_mm=SELECTED["crop_mm"], out_px=SELECTED["out_px"]):
    """``(crop, grid_arrays)`` of an export without a trusted post-op mask (EXP-2026-007 image-only items).

    The same rules as ``to_working_grid`` for ``pre_image``, ``post_image``, ``pre_label`` and ``pre_foreground``.
    No post-op label is read or produced: an export holding ``label`` is refused, and ``post_label_unverified`` is
    ignored.
    """
    if "label" in arrays:
        raise ValueError("An image-only export must not hold 'label'")
    crop = make_crop_map(arrays["pre_foreground"], crop_mm=crop_mm, out_px=out_px)
    grid = {
        "pre_image": np.clip(crop_image(arrays["pre_image"], crop), 0.0, 1.0),
        "post_image": np.clip(crop_image(arrays["post_image"], crop), 0.0, 1.0),
        "pre_label": crop_forward(np.asarray(arrays["pre_label"]), crop).astype(np.uint8),
        "pre_foreground": crop_forward(np.asarray(arrays["pre_foreground"]).astype(np.uint8), crop).astype(bool),
        "excluded_foreground_voxels": crop["excluded_foreground_voxels"],
    }
    return crop, grid


def labels_back(slices, crop, frame_hw):
    """Crop-grid labels -> 1 mm frame labels (preregistered most-frequent-ID rule)."""
    return crop_back(slices, crop, frame_hw)


# ----------------------------------------------------------------------------------------------------------------
# EXP-2026-019 Track C (R-crop128, R-crop96): a crop centred on the pre-op core. Additions only: every function
# above is unchanged.
# ----------------------------------------------------------------------------------------------------------------


def crop_map_at(pre_foreground_zyx, centre_yx, *, crop_mm, out_px):
    """A crop map with the structure of ``representation.make_crop_map``, centred at ``centre_yx``.

    ``centre_yx`` is in frame voxel-edge units (voxel ``k`` spans ``[k, k + 1)``). The pre-op foreground gives the
    frame size and the count of excluded foreground voxels only. With ``centre_yx`` equal to the foreground's
    bounding-box centre, the result equals ``make_crop_map(pre_foreground_zyx, crop_mm=..., out_px=...)`` exactly.
    """
    foreground = np.asarray(pre_foreground_zyx, bool)
    if foreground.ndim != 3:
        raise ValueError("pre_foreground_zyx must be [Z, Y, X]")
    if not foreground.any():
        raise ValueError("Empty pre-op foreground")
    if len(centre_yx) != 2 or not all(np.isfinite(float(c)) for c in centre_yx):
        raise ValueError("centre_yx must be two finite numbers")
    pixel = crop_mm / out_px
    crop = {"crop_mm": float(crop_mm), "out_px": int(out_px), "pixel_mm": float(pixel), "axes": []}
    for centre, size in zip(centre_yx, foreground.shape[1:]):
        start = float(centre) - crop_mm / 2.0
        centres = start + (np.arange(out_px) + 0.5) * pixel
        voxel = np.floor(centres).astype(np.int64)
        valid = (voxel >= 0) & (voxel < size)
        nearest = np.full(size, -1, dtype=np.int64)
        best = np.full(size, np.inf)
        for index in np.flatnonzero(valid):  # increasing index: lower index wins exact ties
            distance = abs(centres[index] - (voxel[index] + 0.5))
            if distance < best[voxel[index]]:
                best[voxel[index]], nearest[voxel[index]] = distance, index
        crop["axes"].append({"start": float(start), "voxel": voxel, "valid": valid, "nearest": nearest})
    covered = (crop["axes"][0]["nearest"] >= 0)[:, None] & (crop["axes"][1]["nearest"] >= 0)[None, :]
    crop["covered_yx"] = covered
    crop["excluded_foreground_voxels"] = int((foreground & ~covered[None]).sum())
    return crop


def core_centroid_yx(core_zyx):
    """In-plane centroid of a 3D core in frame voxel-edge units: the mean voxel index plus 0.5 on Y and X."""
    core = np.asarray(core_zyx, bool)
    if core.ndim != 3:
        raise ValueError("core_zyx must be [Z, Y, X]")
    if not core.any():
        raise ValueError("Empty core: no centre")
    _, rows, cols = np.nonzero(core)
    return float(rows.mean() + 0.5), float(cols.mean() + 0.5)


def core_centred_crop(core_zyx, pre_foreground_zyx, *, crop_mm, out_px):
    """``crop_map_at`` centred on the core's projected centroid (pre-op information only, inference-safe).

    For a scenario slab pass the slab's core; for a whole volume, the whole core. Both arrays must share Y and X."""
    core = np.asarray(core_zyx, bool)
    if core.shape[1:] != np.asarray(pre_foreground_zyx).shape[1:]:
        raise ValueError("core_zyx and pre_foreground_zyx differ in Y or X")
    crop = crop_map_at(pre_foreground_zyx, core_centroid_yx(core), crop_mm=crop_mm, out_px=out_px)
    crop["centre_yx"] = list(core_centroid_yx(core))
    return crop


def core_fit(core_zyx, crop, *, margin_mm, spacing_zyx=(1.0, 1.0, 1.0)):
    """Does the core dilated by ``margin_mm`` (3D Euclidean, in the given array) lie inside the crop's coverage?

    Returns ``{"margin_mm", "outside_voxels", "outside_pixels", "fits"}``: dilated voxels whose (Y, X) the crop does
    not cover, the same projected onto the plane, and whether there are none. Voxels beyond the array are unseen."""
    core = np.asarray(core_zyx, bool)
    if not core.any():
        raise ValueError("Empty core")
    distance = ndimage.distance_transform_edt(~core, sampling=[float(s) for s in spacing_zyx])
    dilated = distance <= float(margin_mm) + 1e-9
    covered = np.asarray(crop["covered_yx"], bool)
    outside_voxels = int((dilated & ~covered[None]).sum())
    outside_pixels = int((dilated.any(axis=0) & ~covered).sum())
    return {"margin_mm": float(margin_mm), "outside_voxels": outside_voxels, "outside_pixels": outside_pixels,
            "fits": outside_voxels == 0}
