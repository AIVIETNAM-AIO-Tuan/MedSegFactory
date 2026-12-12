"""Image and target-mask codecs for the frozen VAE.

Reference scalar codec of MedSegFactory (``ID / max_id`` in RGB): encoding
matches ``dataset/dataset.py`` (labels divided by ``max_id``, repeated into three
channels, normalized from [0, 1] to [-1, 1]; MRI in [0, 1] likewise). Decoding
matches ``medical_pipeline.py``: VAE output in [-1, 1] is denormalized and
clamped to [0, 1], converted with ``skimage.color.rgb2gray`` weights, multiplied
by ``max_id``, rounded and clipped. Intermediate IDs (e.g. ID 1 between 0 and 2)
therefore appear at blurred boundaries; they are measured, never remapped.

Class-separated RGB codec (a named fallback variant, preregistered 2026-11-03):
one channel per ID (R = ID 1, G = ID 2, B = ID 3), +1 where the class is present
and -1 elsewhere. Decoding denormalizes and clamps to [0, 1], takes the
strongest channel and returns its ID if that value exceeds 0.5, else
background; an exact tie between channels goes to the higher ID. No class lies
"between" two others, so ordinal boundary artifacts cannot arise.
"""

import numpy as np

RGB2GRAY = np.array([0.2125, 0.7154, 0.0721], dtype=np.float64)


def encode_image(image):
    """[..., H, W] MRI in [0, 1] -> [..., 3, H, W] float32 in [-1, 1]."""
    image = np.asarray(image, dtype=np.float32)
    return np.repeat(image[..., None, :, :], 3, axis=-3) * 2.0 - 1.0


def encode_mask(labels, max_id=3):
    """[..., H, W] integer labels -> [..., 3, H, W] float32 in [-1, 1]."""
    labels = np.asarray(labels)
    if labels.min(initial=0) < 0 or labels.max(initial=0) > max_id:
        raise ValueError(f"Labels outside 0..{max_id}")
    scaled = labels.astype(np.float32) / float(max_id)
    return np.repeat(scaled[..., None, :, :], 3, axis=-3) * 2.0 - 1.0


def decode_mask(decoded, max_id=3):
    """[..., 3, H, W] decoder output in [-1, 1] -> [..., H, W] uint8 IDs."""
    decoded = np.asarray(decoded, dtype=np.float64)
    if decoded.shape[-3] != 3:
        raise ValueError("Expected three channels on axis -3")
    unit = np.clip(decoded / 2.0 + 0.5, 0.0, 1.0)
    gray = np.tensordot(RGB2GRAY, np.moveaxis(unit, -3, 0), axes=1)
    return np.clip(np.round(gray * max_id), 0, max_id).astype(np.uint8)


CLASS_IDS = (1, 2, 3)


def encode_mask_channels(labels, ids=CLASS_IDS):
    """[..., H, W] labels -> [..., 3, H, W] float32, +1 where each ID is present, else -1."""
    labels = np.asarray(labels)
    if len(ids) != 3:
        raise ValueError("The class-separated RGB codec needs exactly three IDs")
    unexpected = np.setdiff1d(np.unique(labels), (0,) + tuple(ids))
    if unexpected.size:
        raise ValueError(f"Labels outside 0 and {tuple(ids)}: {unexpected.tolist()}")
    channels = np.stack([labels == label_id for label_id in ids], axis=-3).astype(np.float32)
    return channels * 2.0 - 1.0


def encode_soft_cavity_channels(labels, cavity_soft, ids=CLASS_IDS, cavity_id=1):
    """``encode_mask_channels`` with a graded cavity channel (EXP-2026-010): that ID's channel holds ``2p - 1``.

    ``cavity_soft`` is ``p`` in [0, 1] with the labels' shape. The labels must not use ``cavity_id`` (RHUH's post-op
    labels never use ID 1), and ``p`` must be 0 wherever a label is present: the expert's label is never overwritten.
    With ``p = 0`` everywhere the result equals ``encode_mask_channels(labels)``.
    """
    labels = np.asarray(labels)
    p = np.asarray(cavity_soft, dtype=np.float32)
    if p.shape != labels.shape:
        raise ValueError(f"cavity_soft {p.shape} and labels {labels.shape} differ in shape")
    if not np.isfinite(p).all() or p.min(initial=0.0) < 0.0 or p.max(initial=0.0) > 1.0:
        raise ValueError("cavity_soft must be finite and lie in [0, 1]")
    if (labels == cavity_id).any():
        raise ValueError(f"The labels already use the cavity ID {cavity_id}")
    if ((p > 0) & (labels != 0)).any():
        raise ValueError("A soft cavity value lies on a labelled voxel")
    channels = encode_mask_channels(labels, ids)
    channels[..., tuple(ids).index(cavity_id), :, :] = 2.0 * p - 1.0
    return channels


def decode_mask_channels(decoded, ids=CLASS_IDS, threshold=0.5):
    """[..., 3, H, W] decoder output in [-1, 1] -> [..., H, W] uint8 IDs.

    The strongest channel wins if its [0, 1] value exceeds ``threshold``; else
    background. Exact ties resolve to the higher ID.
    """
    decoded = np.asarray(decoded, dtype=np.float64)
    if decoded.shape[-3] != len(ids):
        raise ValueError(f"Expected {len(ids)} channels on axis -3")
    unit = np.clip(decoded / 2.0 + 0.5, 0.0, 1.0)
    reversed_channels = np.flip(unit, axis=-3)  # argmax keeps the first max -> highest ID on ties
    winner = (len(ids) - 1) - np.argmax(reversed_channels, axis=-3)
    strength = np.max(unit, axis=-3)
    id_lookup = np.asarray(ids, dtype=np.uint8)
    return np.where(strength > threshold, id_lookup[winner], 0).astype(np.uint8)


MASK_CODECS = {
    "scalar_id_over_max_rgb": (encode_mask, decode_mask),
    "class_separated_rgb": (encode_mask_channels, decode_mask_channels),
}


# ----------------------------------------------------------------------------------------------------------------
# EXP-2026-019 Track C (mask representation through the VAE). Additions only: every function above is unchanged.
# ----------------------------------------------------------------------------------------------------------------


def decode_mask_channels_per_class(decoded, thresholds, ids=CLASS_IDS):
    """[..., 3, H, W] decoder output in [-1, 1] -> [..., H, W] uint8 IDs, one threshold per class (R-thr).

    On the [0, 1] scale a class is a candidate where its channel exceeds its own threshold; among the candidates the
    strongest channel wins and an exact tie goes to the higher ID, as in ``decode_mask_channels``; no candidate gives
    background. With every threshold equal to ``t`` the result equals ``decode_mask_channels(decoded, ids, t)`` bit
    for bit. Thresholds must lie in [0, 1). Non-finite decoder output is refused (the card's stop condition: that
    unit failed), where ``decode_mask_channels`` would quietly give background.
    """
    decoded = np.asarray(decoded, dtype=np.float64)
    if decoded.shape[-3] != len(ids):
        raise ValueError(f"Expected {len(ids)} channels on axis -3")
    limits = np.asarray(thresholds, dtype=np.float64)
    if limits.shape != (len(ids),):
        raise ValueError(f"Expected {len(ids)} thresholds, got shape {limits.shape}")
    if not np.isfinite(limits).all() or limits.min() < 0.0 or limits.max() >= 1.0:
        raise ValueError("Every threshold must lie in [0, 1)")
    if not np.isfinite(decoded).all():
        raise ValueError("Non-finite decoder output")
    unit = np.clip(decoded / 2.0 + 0.5, 0.0, 1.0)
    candidate = unit > limits.reshape((len(ids), 1, 1))
    masked = np.where(candidate, unit, -1.0)  # a candidate is > its threshold >= 0, so -1 never wins
    reversed_channels = np.flip(masked, axis=-3)  # argmax keeps the first max -> highest ID on ties
    winner = (len(ids) - 1) - np.argmax(reversed_channels, axis=-3)
    id_lookup = np.asarray(ids, dtype=np.uint8)
    return np.where(candidate.any(axis=-3), id_lookup[winner], 0).astype(np.uint8)


def signed_distance_mm(mask_yx, pixel_mm):
    """Signed distance in mm of each pixel of one 2D mask to the class border, positive inside (R-sdf).

    The border lies on the pixel edges between inside and outside: an inside pixel holds ``(d_in - 0.5) * pixel_mm``
    with ``d_in`` its Euclidean distance in pixels to the nearest outside pixel centre, an outside pixel
    ``-(d_out - 0.5) * pixel_mm`` likewise, so the pixels on either side of the border hold +-0.5 pixel. Returns None
    for an empty mask and +inf everywhere for a mask that fills the slice.
    """
    from scipy import ndimage

    mask = np.asarray(mask_yx, bool)
    if mask.ndim != 2:
        raise ValueError("signed_distance_mm takes one 2D slice")
    if not pixel_mm > 0:
        raise ValueError("pixel_mm must be positive")
    if not mask.any():
        return None
    if mask.all():
        return np.full(mask.shape, np.inf)
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    return np.where(mask, inside - 0.5, -(outside - 0.5)) * float(pixel_mm)


def sdf_unit_threshold(tau_mm, bias_mm=0.0):
    """The [0, 1] decode threshold of an SDF code ``tanh((sdf + b) / tau)``: ``(1 + tanh(b / tau)) / 2``.

    ``b = 0`` gives 0.5, the threshold of ``decode_mask_channels``."""
    if not tau_mm > 0:
        raise ValueError("tau_mm must be positive")
    return float(0.5 * (1.0 + np.tanh(float(bias_mm) / float(tau_mm))))


def encode_mask_sdf(labels, *, pixel_mm, tau_mm, bias_mm=0.0, ids=CLASS_IDS):
    """[..., H, W] labels -> [..., 3, H, W] float32: each class channel ``tanh((sdf_mm + b) / tau)`` (R-sdf, R-sdf+).

    ``sdf_mm`` is ``signed_distance_mm`` of that class on that slice (positive inside). A class absent from a slice
    holds -1 everywhere on it; a class filling a slice holds +1. ``b > 0`` thickens every class by ``b`` mm before
    the VAE; ``decode_mask_sdf`` with the same ``b`` takes it off again.
    """
    labels = np.asarray(labels)
    if len(ids) != 3:
        raise ValueError("The class-separated RGB codec needs exactly three IDs")
    if labels.ndim < 2:
        raise ValueError("labels must be [..., H, W]")
    unexpected = np.setdiff1d(np.unique(labels), (0,) + tuple(ids))
    if unexpected.size:
        raise ValueError(f"Labels outside 0 and {tuple(ids)}: {unexpected.tolist()}")
    if not tau_mm > 0:
        raise ValueError("tau_mm must be positive")
    height, width = labels.shape[-2:]
    flat = labels.reshape((-1, height, width))
    out = np.full((flat.shape[0], len(ids), height, width), -1.0, dtype=np.float32)
    for n, one in enumerate(flat):
        for c, label_id in enumerate(ids):
            sdf = signed_distance_mm(one == label_id, pixel_mm)
            if sdf is not None:
                out[n, c] = np.tanh((sdf + float(bias_mm)) / float(tau_mm)).astype(np.float32)
    return out.reshape(labels.shape[:-2] + (len(ids), height, width))


def decode_mask_sdf(decoded, *, tau_mm, bias_mm=0.0, ids=CLASS_IDS):
    """[..., 3, H, W] decoder output -> [..., H, W] uint8 IDs for an SDF code: the strongest channel wins where its
    [0, 1] value exceeds ``sdf_unit_threshold(tau_mm, bias_mm)``, ties to the higher ID (``decode_mask_channels``
    with that threshold). Without the VAE, ``decode_mask_sdf(encode_mask_sdf(x))`` returns ``x``."""
    return decode_mask_channels(decoded, ids=ids, threshold=sdf_unit_threshold(tau_mm, bias_mm))
