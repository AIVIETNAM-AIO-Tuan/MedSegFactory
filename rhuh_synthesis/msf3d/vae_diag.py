"""EXP-2026-030 diagnostic readings of one VAE variant (card ``experiments/registry/EXP-2026-030.md`` §3.1-§3.3).

Pure numpy on CPU arrays, deterministic; no model, no GPU, no file read. Every output is a reconstruction of a real
scan (VAE encode -> decode), never a generated image. Thresholds come from the frozen configs (EXP030 ``probe`` and
``diagnostics.z_phase``, EXP029 ``codec_gate`` / ``capacity``); nothing here is tuned on the scores.

Inputs: ``ref`` is ``Pipeline.reference(alias)`` (source frame, RAS 1 mm: ``label``, ``valid``, ``F``, ``unknown`` = M,
``W``, ``level``, ``spacing``, ``roi``); ``frame`` the case's ``geometry.ModelFrame``; ``rule`` the parent codec rule
(``codec_rule(cfg029)``: ``codec_gate`` plus ``shell_mm`` and ``min_shell_voxels``, as ``run.codec_tables``).

Public API (contract names; extras are keyword-only or extra dict fields):

- ``codec_rule(cfg_parent)``: the parent rule dict above.
- ``region_masks(ref, frame)``: source-frame bool masks ``valid``, ``F``, ``outside_F`` = valid & ~F, ``M`` =
  ``metrics.unknown_of(ref)``; ``padding_model`` = model-grid voxels outside the source frame
  (``~frame.inside_source()``); extra ``covered_source`` (``frame.covered_source()``).
- ``image_readings(*, decoded_source, original_source, decoded_model, original_model, raw_model, ref, frame, rule)``:
  per region (valid, F, outside_F, M on the source frame; ``padding`` on the model grid) voxels, MAE, signed bias
  (decoded - original), PSNR on [0, 1] (``metrics.psnr``); ``edge_blur`` and ``z_profile`` on valid; cavity kappa / L
  (``metrics.cavity_reading_on``, original and decoded, None without W); D of every original ID3 piece and of the two
  landmark pieces (``metrics.piece_contrast`` on the 1-3 mm ID0 shell inside valid, ``KG.shell_of`` as
  ``metrics.landmark_reading``; NA under ``min_shell_voxels``) with ``metrics.contrast_check``; RAW clip shares per
  channel (below -1, above +1, outside) on valid mapped to the model grid and on the whole model grid, before any
  clipping. The source arrays must equal ``frame.to_source`` of the model arrays on the covered voxels (else
  ``DiagError``). Histograms are never re-matched.
- ``label_fields(raw_model, ref, frame, rule, *, rim_mm=None)`` (card §3.2.2): u = raw / 2 + 0.5 (float64, the codec's
  form; equal to (raw + 1) / 2), q = clip(u, 0, 1), b3 = q3 - max(0.5, q1, q2) (descriptive only). Summaries (n,
  mean, min, p50, max) of u3, q3, b3 on each original ID3 piece (26-connected, numbered on the original label in
  ``metrics.piece_masks`` order, whole piece), the ID0 rim 1 < d <= 3 mm around all ID3 inside valid, ID1 & valid
  (extra), ID2 & valid, ID0 & valid (background), and the whole valid of a negative case. Losses over the original
  ID3 voxels: decoded ID != 3 with q3 <= 0.5 versus q3 > 0.5 with another channel strictly stronger (the codec rule:
  the strongest channel wins when > 0.5, exact ties to the higher ID). The decoded IDs are
  ``codec.decode_label(raw, "class_separated_rgb")``; an independent re-implementation of the rule must agree on every
  model-grid voxel (else ``DiagError``). Only source voxels covered by the model grid are read (uncovered counted).
- ``z_fixtures(cfg_z)``, ``z_reading(original, decoded, fixture)``, ``z_table(round_trip_image, cfg_z)``: the Z-phase
  check (card §3.1 "Lưu ý Z"), geometry below.
- ``probe_decision(rows, probe_cfg, rule, *, p1_alias, n1_alias)`` (card §3.3).
- ``montage_before_after(path, original, decoded, ids_original, ids_decoded, centre, title)`` -> PNG SHA-256.

Z fixtures (choices the contract left open). A cube of side ``cube`` (multiple of 8) at ``background``; the fixture
voxels at ``amplitude`` (image space [0, 1]). Along the tested axis the fixture is ``pulse`` 1 voxel thick, ``slab``
2 voxels, ``block`` 3 voxels. Across it (the two other axes, Z-Y-X order): ``pulse`` and ``slab`` cover a centred
square plate of ``plate`` = 16 voxels (two latent cells; aligned to the 8-voxel cells for cubes 32 and 64), ``block``
covers 5 then 7 voxels (an asymmetric 3 x 5 x 7 block, the 3 along the tested axis), centred. Positions: phases
p = 0..phases-1 start at index 8j + p with 8j = 8 * floor(cube / 2 / 8) (the cell at the centre); edges ``low``
start at index 0 and ``high`` end at index cube - 1. Every axis in ``axes`` uses the same phases and edges. Reading:
the profile along the tested axis is the mean over the fixture's footprint on the two other axes; inside a window of
``window_vox`` = 8 voxels (one latent cell) on each side of the fixture (clipped to the cube), minus the background:
``amplitude_ratio`` = decoded peak / original peak, ``offset_vox`` = centroid of the positive part (decoded) - centroid
(original) (None when the decoded profile has no positive part), ``missed`` = ``amplitude_ratio`` < the config's
``miss_amplitude_ratio``. ``z_table`` reports every fixture and pooled counts per axis, never a best phase.

Probe decision (choices recorded): checks ``p1_image_mae_valid``, ``n1_image_mae_valid`` (<= ``image_mae_max``),
``p1_id3_dice`` (>= ``p1_id3_dice_min``), ``p1_pieces_matched`` (== ``p1_pieces_matched`` and P1 holds exactly that
many pieces; another piece count is a reference problem: not evaluable), ``p1_landmarks`` (the parent ``codec_gate``
landmark rule: None unless IDENTIFIED with both pieces evaluable, then all pass), ``n1_false_id3`` (scored whole-volume
false ID3 <= ``n1_false_id3_max``; M never counts). A decoded all-zero ID3 on a P1 that holds real rET fails
``p1_id3_dice`` even when the Dice is None (a measured quality failure, not missing data). A missing row, a non-finite
row or a row whose positivity contradicts its role makes that alias's checks not evaluable. Combination (Kleene, as
``metrics._all``): PROBE_PASS when every check passes; PROBE_FAIL when at least one check fails on a measured value
(a None elsewhere is reported but does not hide the failure); else PROBE_NOT_EVALUABLE. A probe threshold that differs
from the parent ``codec_gate`` value in ``rule`` raises ``ValueError`` (thresholds are never changed).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .. import k1_joint_refine_geometry as KG
from . import codec as CODEC
from . import export as EX
from . import metrics as MX
from .geometry import ModelFrame

DIAG_VERSION = "exp030-vae-diag-v1"
CLASS_SEPARATED = MX.CLASS_SEPARATED
THRESHOLD = 0.5
SOURCE_REGIONS = ("valid", "F", "outside_F", "M")
PROBE_PASS, PROBE_FAIL, PROBE_NOT_EVALUABLE = "PROBE_PASS", "PROBE_FAIL", "PROBE_NOT_EVALUABLE"
Z_AXES = ("Z", "Y", "X")
Z_THICKNESS = {"pulse": 1, "slab": 2, "block": 3}
Z_BLOCK_ACROSS = (5, 7)
Z_PLATE = 16
Z_WINDOW_VOX = 8
Z_CELL = 8
FIELD_RULE = ("u = raw/2 + 0.5 (= (raw+1)/2, float64), q = clip(u, 0, 1), b3 = q3 - max(0.5, q1, q2) (descriptive); "
              "decision: the strongest q > 0.5 wins, exact ties to the higher ID (codec class_separated_rgb)")
# probe key -> parent codec_gate key holding the same threshold (never changed, card §3.3 / §5)
_PROBE_PARENT = {"image_mae_max": "image_mae_max", "p1_id3_dice_min": "id3_dice_mean_min",
                 "n1_false_id3_max": "negative_false_id3_max"}


class DiagError(RuntimeError):
    """Inconsistent diagnostic inputs (source vs model arrays, or the label decision vs the codec)."""


# ------------------------------------------------------------------------------------------------ helpers ----
def codec_rule(cfg_parent):
    """The parent codec rule (as ``run.codec_tables``): ``codec_gate`` + ``capacity`` shell_mm / min_shell_voxels."""
    return {**cfg_parent["codec_gate"], "shell_mm": cfg_parent["capacity"]["shell_mm"],
            "min_shell_voxels": cfg_parent["capacity"]["min_shell_voxels"]}


def _frame(frame):
    if not isinstance(frame, ModelFrame):
        raise TypeError("A ModelFrame is required")
    return frame


def _array(value, shape, name, *, kind="f"):
    array = np.asarray(value)
    if tuple(array.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(array.shape)}")
    if kind == "f":
        if array.dtype.kind != "f":
            raise ValueError(f"{name} must be floating point")
        if not np.isfinite(array).all():
            raise FloatingPointError(f"{name} is not finite")
    elif kind == "b":
        array = array.astype(bool)
    return array


def _label(ref, shape):
    label = np.asarray(ref["label"])
    if tuple(label.shape) != tuple(shape) or not np.issubdtype(label.dtype, np.integer):
        raise ValueError(f"the reference label must be integer IDs of shape {tuple(shape)}")
    if label.size and (int(label.min()) < 0 or int(label.max()) > 3):
        raise ValueError("the reference label must hold IDs 0-3")
    return label


def _summary(values):
    v = np.asarray(values, np.float64).ravel()
    if not v.size:
        return {"n": 0, "mean": None, "min": None, "p50": None, "max": None}
    return {"n": int(v.size), "mean": float(v.mean()), "min": float(v.min()), "p50": float(np.median(v)),
            "max": float(v.max())}


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ regions ----
def region_masks(ref, frame):
    """Source-frame masks valid, F, outside_F, M and the model-grid padding (module docstring)."""
    frame = _frame(frame)
    shape = tuple(frame.source_shape_zyx)
    valid = _array(ref["valid"], shape, "valid", kind="b")
    edit = _array(ref["F"], shape, "F", kind="b")
    unknown = _array(MX.unknown_of(ref, valid), shape, "unknown (M)", kind="b")
    return {"valid": valid, "F": edit, "outside_F": valid & ~edit, "M": unknown,
            "padding_model": ~frame.inside_source(), "covered_source": frame.covered_source()}


def _region_reading(decoded, original, region):
    region = np.asarray(region, bool)
    n = int(region.sum())
    if not n:
        return {"voxels": 0, "mae": None, "bias": None, "psnr": None}
    diff = np.asarray(decoded, np.float64)[region] - np.asarray(original, np.float64)[region]
    return {"voxels": n, "mae": MX.mae(decoded, original, region), "bias": float(diff.mean()),
            "psnr": MX.psnr(decoded, original, region)}


def raw_clip_stats(raw_model, region=None):
    """Shares of raw decoder channel values below -1, above +1 and outside [-1, 1], per channel (before clipping),
    on ``region`` (model grid) or on the whole grid."""
    raw = np.asarray(raw_model)
    if raw.ndim != 4 or raw.shape[0] != 3:
        raise ValueError(f"raw must be [3, Z, Y, X], got {tuple(raw.shape)}")
    mask = np.ones(raw.shape[1:], bool) if region is None else np.asarray(region, bool)
    n = int(mask.sum())
    if not n:
        return {"voxels": 0, "below": None, "above": None, "outside": None, "outside_all_channels": None}
    below, above = [], []
    for c in range(3):
        values = raw[c][mask]
        below.append(int((values < -1.0).sum()))
        above.append(int((values > 1.0).sum()))
    outside = [b + a for b, a in zip(below, above)]
    return {"voxels": n, "below": [b / n for b in below], "above": [a / n for a in above],
            "outside": [o / n for o in outside], "outside_all_channels": sum(outside) / (3 * n)}


def _check_source_model(source, model, frame, covered, name):
    back = frame.to_source(np.asarray(model), 0)
    if not np.array_equal(np.asarray(back, np.float64)[covered], np.asarray(source, np.float64)[covered]):
        raise DiagError(f"{name}: the source-frame array is not frame.to_source of the model-grid array")


def _piece_readings(original, decoded, label, valid, spacing, rule, roi):
    """D (piece mean minus 1-3 mm ID0 shell mean inside valid) of every original ID3 piece, original and decoded."""
    masks, sizes = MX.piece_masks(label)
    background = valid & (label == 0)
    inner, outer = rule["shell_mm"]
    low, high = rule["contrast_ratio"]
    floor = int(rule["min_shell_voxels"])
    record, found = MX.landmark_pieces(label, roi)
    landmark_of = {}
    for size, mask in found.items():
        landmark_of[next(k for k, m in enumerate(masks) if np.array_equal(m, mask))] = int(size)
    rows = []
    for k, (mask, n) in enumerate(zip(masks, sizes)):
        shell = KG.shell_of(mask, background, spacing, inner_mm=inner, outer_mm=outer)
        enough = int(shell.sum()) >= floor
        d_orig = MX.piece_contrast(original, mask, shell) if enough else None
        d_dec = MX.piece_contrast(decoded, mask, shell) if enough else None
        rows.append({"piece": k + 1, "voxels": int(n), "voxels_in_valid": int((mask & valid).sum()),
                     "shell_voxels": int(shell.sum()), "shell_enough": bool(enough), "D_original": d_orig,
                     "D_decoded": d_dec, "contrast": MX.contrast_check(d_dec, d_orig, low, high),
                     "landmark": landmark_of.get(k)})
    pieces = {str(size): rows[k] for k, size in sorted(landmark_of.items(), key=lambda kv: kv[1])}
    return rows, {"status": record["status"], "reason": record.get("reason"), "pieces": pieces}


def image_readings(*, decoded_source, original_source, decoded_model, original_model, raw_model, ref, frame, rule):
    """Every §3.2.1 image reading of one round trip (module docstring)."""
    frame = _frame(frame)
    src, mdl = tuple(frame.source_shape_zyx), tuple(frame.shape_zyx)
    decoded_source = _array(decoded_source, src, "decoded_source")
    original_source = _array(original_source, src, "original_source")
    decoded_model = _array(decoded_model, mdl, "decoded_model")
    original_model = _array(original_model, mdl, "original_model")
    raw_model = _array(raw_model, (3, *mdl), "raw_model")
    masks = region_masks(ref, frame)
    covered = masks["covered_source"]
    _check_source_model(decoded_source, decoded_model, frame, covered, "decoded")
    _check_source_model(original_source, original_model, frame, covered, "original")
    label = _label(ref, src)
    valid, spacing = masks["valid"], ref["spacing"]
    regions = {}
    for name in SOURCE_REGIONS:
        reading = _region_reading(decoded_source, original_source, masks[name] & covered)
        reading["uncovered_voxels"] = int((masks[name] & ~covered).sum())
        regions[name] = reading
    regions["padding"] = {**_region_reading(decoded_model, original_model, masks["padding_model"]),
                          "grid": "model"}
    w = ref.get("W")
    level = ref["level"]
    pieces, landmarks = _piece_readings(original_source, decoded_source, label, valid, spacing, rule, ref.get("roi"))
    return {"version": DIAG_VERSION, "regions": regions, "mae_valid": regions["valid"]["mae"],
            "edge_blur": MX.edge_blur(original_source, decoded_source, label, valid),
            "z_profile": MX.z_profile(decoded_source, original_source, valid),
            "cavity": {"original": MX.cavity_reading_on(original_source, w, valid, label, level, spacing),
                       "decoded": MX.cavity_reading_on(decoded_source, w, valid, label, level, spacing)},
            "pieces": pieces, "landmarks": landmarks,
            "raw_clip": {"valid_model": raw_clip_stats(raw_model, frame.to_model(valid, False)),
                         "model_grid": raw_clip_stats(raw_model)},
            "M_in_valid_voxels": int((masks["M"] & valid).sum()),
            "histogram_matching": None}


# ------------------------------------------------------------------------------------------------- labels ----
def _decision(raw_model, chunk=16):
    """An independent implementation of the class_separated_rgb decision (float64, Z chunks)."""
    out = np.empty(raw_model.shape[1:], np.uint8)
    for z0 in range(0, raw_model.shape[1], int(chunk)):
        q = np.clip(np.asarray(raw_model[:, z0:z0 + int(chunk)], np.float64) / 2.0 + 0.5, 0.0, 1.0)
        q1, q2, q3 = q[0], q[1], q[2]
        top12 = np.maximum(q1, q2)
        winner = np.where(q3 >= top12, 3, np.where(q2 >= q1, 2, 1))
        out[z0:z0 + int(chunk)] = np.where(np.maximum(top12, q3) > THRESHOLD, winner, 0)
    return out


def _loss_counts(region, ids, q3, other_top):
    """Original-ID3 voxels of ``region``: kept, lost with q3 <= 0.5, lost with q3 > 0.5 (another channel wins)."""
    region = np.asarray(region, bool)
    kept = region & (ids == MX.RET_ID)
    lost = region & ~kept
    low = lost & (q3 <= THRESHOLD)
    other = lost & (q3 > THRESHOLD)
    return {"voxels": int(region.sum()), "kept": int(kept.sum()), "lost": int(lost.sum()),
            "lost_q3_le_half": int(low.sum()), "lost_other_channel_wins": int(other.sum()),
            "lost_q3_le_half_decoded_as": {str(k): int((low & (ids == k)).sum()) for k in (0, 1, 2)},
            "lost_other_channel_wins_by": {str(k): int((other & (ids == k)).sum()) for k in (1, 2)},
            "_other_not_stronger": int((other & ~(other_top > q3)).sum())}


def label_fields(raw_model, ref, frame, rule, *, rim_mm=None):
    """The continuous label fields before the ID decision and the loss split (module docstring, card §3.2.2)."""
    frame = _frame(frame)
    src, mdl = tuple(frame.source_shape_zyx), tuple(frame.shape_zyx)
    raw_model = _array(raw_model, (3, *mdl), "raw_model")
    label = _label(ref, src)
    valid = _array(ref["valid"], src, "valid", kind="b")
    spacing = ref["spacing"]
    ids_model = np.asarray(CODEC.decode_label(raw_model, CLASS_SEPARATED), np.uint8)
    mine = _decision(raw_model)
    if not np.array_equal(mine, ids_model):
        raise DiagError(f"label decision differs from codec.decode_label on {int((mine != ids_model).sum())} voxels")
    covered = frame.covered_source()
    raw = frame.to_source(raw_model, np.nan)  # uncovered source voxels: NaN, never read (masked by ``covered``)
    ids = frame.to_source(ids_model, 0)
    u3 = np.asarray(raw[2], np.float64) / 2.0 + 0.5
    q1, q2 = (np.clip(np.asarray(raw[c], np.float64) / 2.0 + 0.5, 0.0, 1.0) for c in (0, 1))
    q3 = np.clip(u3, 0.0, 1.0)
    del raw
    other_top = np.maximum(q1, q2)
    b3 = q3 - np.maximum(THRESHOLD, other_top)
    del q1, q2

    def fields(region):
        region = np.asarray(region, bool)
        inside = region & covered
        return {"voxels": int(region.sum()), "uncovered": int((region & ~covered).sum()), "u3": _summary(u3[inside]),
                "q3": _summary(q3[inside]), "b3": _summary(b3[inside])}

    masks, sizes = MX.piece_masks(label)
    pieces = []
    for k, (mask, n) in enumerate(zip(masks, sizes)):
        counts = _loss_counts(mask & covered, ids, q3, other_top)
        counts.pop("_other_not_stronger")
        pieces.append({"piece": k + 1, **fields(mask), "voxels_in_valid": int((mask & valid).sum()),
                       "losses": counts})
    ret = label == MX.RET_ID
    positive = bool(ret.any())
    inner, outer = rule["shell_mm"] if rim_mm is None else rim_mm
    rim = KG.shell_of(ret, valid & (label == 0), spacing, inner_mm=inner, outer_mm=outer) if positive else None
    losses = _loss_counts(ret & covered, ids, q3, other_top)
    if losses.pop("_other_not_stronger"):
        raise DiagError("a lost ID3 voxel with q3 > 0.5 has no strictly stronger channel")
    if losses["lost_q3_le_half"] + losses["lost_other_channel_wins"] != losses["lost"]:
        raise DiagError("the two loss counts do not add up to the lost ID3 voxels")
    in_valid = _loss_counts(ret & covered & valid, ids, q3, other_top)
    in_valid.pop("_other_not_stronger")
    losses.update(original_id3_voxels=int(ret.sum()), uncovered=int((ret & ~covered).sum()), in_valid=in_valid)
    return {"version": DIAG_VERSION, "codec": CLASS_SEPARATED, "codec_sha256": CODEC.CODEC_SHA256[CLASS_SEPARATED],
            "threshold": THRESHOLD, "fields_rule": FIELD_RULE, "decision_consistent": True, "positive": positive,
            "rim_mm": [float(inner), float(outer)],
            "regions": {"pieces": pieces, "rim": None if rim is None else fields(rim),
                        "id1": fields((label == MX.CAVITY_ID) & valid), "id2": fields((label == MX.OEDEMA_ID) & valid),
                        "background": fields((label == 0) & valid),
                        "valid_negative_case": None if positive else fields(valid)},
            "losses": losses,
            "decoded_counts_valid": {str(k): int(((ids == k) & valid).sum()) for k in (0, 1, 2, 3)}}


# ------------------------------------------------------------------------------------------------ Z phase ----
def _z_params(cfg_z):
    cube, phases = int(cfg_z["cube"]), int(cfg_z["phases"])
    names = list(cfg_z["fixtures"])
    axes = list(cfg_z["axes"])
    plate = int(cfg_z.get("plate", Z_PLATE))
    unknown = [n for n in names if n not in Z_THICKNESS] + [a for a in axes if a not in Z_AXES]
    if unknown:
        raise ValueError(f"Unknown Z fixtures or axes: {unknown}")
    base = Z_CELL * ((cube // 2) // Z_CELL)
    if cube % Z_CELL or phases < 1 or base + phases - 1 + max(Z_THICKNESS.values()) > cube or plate > cube \
            or max(Z_BLOCK_ACROSS) > cube:
        raise ValueError(f"Z fixtures: cube {cube} (a multiple of {Z_CELL}) is too small for {phases} phases")
    return {"cube": cube, "phases": phases, "fixtures": names, "axes": axes, "plate": plate, "base": base,
            "edges": bool(cfg_z.get("edges", True)), "background": float(cfg_z["background"]),
            "amplitude": float(cfg_z["amplitude"]), "miss": float(cfg_z["miss_amplitude_ratio"]),
            "window": int(cfg_z.get("window_vox", Z_WINDOW_VOX))}


def _iter_fixtures(cfg_z):
    p = _z_params(cfg_z)
    cube = p["cube"]
    for name in p["fixtures"]:
        thickness = Z_THICKNESS[name]
        for axis in p["axes"]:
            ax = Z_AXES.index(axis)
            across = Z_BLOCK_ACROSS if name == "block" else (p["plate"], p["plate"])
            spots = [(phase, None, p["base"] + phase) for phase in range(p["phases"])]
            if p["edges"]:
                spots += [(None, "low", 0), (None, "high", cube - thickness)]
            for phase, edge, start in spots:
                box, k = [], 0
                for a in range(3):
                    if a == ax:
                        box.append([start, start + thickness])
                    else:
                        extent = across[k]
                        k += 1
                        lo = (cube - extent) // 2
                        box.append([lo, lo + extent])
                array = np.full((cube, cube, cube), p["background"], np.float32)
                array[tuple(slice(lo, hi) for lo, hi in box)] = np.float32(p["amplitude"])
                label = f"p{phase}" if edge is None else f"edge_{edge}"
                yield {"name": f"{name}_{axis}_{label}", "fixture": name, "axis": axis, "phase": phase, "edge": edge,
                       "index": start if edge != "high" else cube - 1, "start": start, "stop": start + thickness,
                       "thickness": thickness, "box": box, "cube": cube, "background": p["background"],
                       "amplitude": p["amplitude"], "miss_amplitude_ratio": p["miss"], "window_vox": p["window"],
                       "array": array}


def z_fixtures(cfg_z):
    """Every Z-phase fixture (module docstring): ``{name, fixture, axis, phase, edge, index, start, stop, box, ...,
    array [cube, cube, cube] float32}``; phases and edges on every configured axis."""
    return list(_iter_fixtures(cfg_z))


def _profile(array, fixture, ax):
    sl = tuple(slice(lo, hi) for a, (lo, hi) in enumerate(fixture["box"]) if a != ax)
    moved = np.moveaxis(np.asarray(array, np.float64), ax, 0)
    return moved[(slice(None), *sl)].mean(axis=(1, 2))


def _centroid(index, weights):
    total = float(weights.sum())
    return None if total <= 0.0 else float((index * weights).sum() / total)


def z_reading(original, decoded, fixture):
    """The reading of one fixture's round trip (module docstring): offset, amplitude ratio, missed and profiles."""
    cube = int(fixture["cube"])
    original = _array(original, (cube, cube, cube), "original")
    decoded = _array(decoded, (cube, cube, cube), "decoded")
    ax = Z_AXES.index(fixture["axis"])
    bg = float(fixture["background"])
    lo = max(0, int(fixture["start"]) - int(fixture["window_vox"]))
    hi = min(cube, int(fixture["stop"]) + int(fixture["window_vox"]))
    index = np.arange(lo, hi, dtype=np.float64)
    po = _profile(original, fixture, ax)[lo:hi] - bg
    pd = _profile(decoded, fixture, ax)[lo:hi] - bg
    peak_o = float(po.max())
    if peak_o <= 0.0:
        raise ValueError(f"{fixture['name']}: the original has no positive part in its window")
    peak_d = float(pd.max())
    ratio = peak_d / peak_o
    c_o, c_d = _centroid(index, np.maximum(po, 0.0)), _centroid(index, np.maximum(pd, 0.0))
    window = [slice(lo, hi) if a == ax else slice(b0, b1) for a, (b0, b1) in enumerate(fixture["box"])]
    voxel_peak = float(np.asarray(decoded, np.float64)[tuple(window)].max()) - bg
    return {"name": fixture["name"], "fixture": fixture["fixture"], "axis": fixture["axis"],
            "phase": fixture["phase"], "edge": fixture["edge"], "index": int(fixture["index"]),
            "start": int(fixture["start"]), "stop": int(fixture["stop"]), "window": [lo, hi],
            "offset_vox": None if c_d is None else c_d - c_o, "centroid_original": c_o, "centroid_decoded": c_d,
            "peak_index_shift_vox": int(np.argmax(pd)) - int(np.argmax(po)),
            "amplitude_ratio": ratio, "voxel_peak_ratio": voxel_peak / peak_o,
            "missed": bool(ratio < float(fixture["miss_amplitude_ratio"])),
            "miss_amplitude_ratio": float(fixture["miss_amplitude_ratio"]),
            "mae_cube": float(np.abs(np.asarray(decoded, np.float64) - np.asarray(original, np.float64)).mean()),
            "profile_original": [float(v) for v in po + bg], "profile_decoded": [float(v) for v in pd + bg]}


def _pool(rows):
    phases = [r for r in rows if r["edge"] is None]
    edges = [r for r in rows if r["edge"] is not None]
    offsets = [abs(r["offset_vox"]) for r in rows if r["offset_vox"] is not None]
    return {"missed": sum(r["missed"] for r in rows), "total": len(rows),
            "missed_phases": sum(r["missed"] for r in phases), "phases": len(phases),
            "missed_edges": sum(r["missed"] for r in edges), "edges": len(edges),
            "max_abs_offset_vox": max(offsets) if offsets else None,
            "offset_not_defined": sum(r["offset_vox"] is None for r in rows),
            "min_amplitude_ratio": min((r["amplitude_ratio"] for r in rows), default=None)}


def z_table(round_trip_image, cfg_z):
    """Every fixture through ``round_trip_image`` (``[Z, Y, X]`` in [0, 1] -> decoded ``[Z, Y, X]`` in [0, 1]) and the
    pooled counts per axis and per fixture x axis (never a best phase)."""
    p = _z_params(cfg_z)
    rows = []
    for fixture in _iter_fixtures(cfg_z):
        decoded = np.asarray(round_trip_image(fixture["array"]))
        if decoded.shape != fixture["array"].shape:
            raise ValueError(f"{fixture['name']}: decoded shape {decoded.shape} != {fixture['array'].shape}")
        if not np.isfinite(decoded).all():
            raise FloatingPointError(f"{fixture['name']}: non-finite decoded image")
        rows.append(z_reading(fixture["array"], decoded, fixture))
    pooled = {axis: _pool([r for r in rows if r["axis"] == axis]) for axis in p["axes"]}
    by_fixture = {f"{name}/{axis}": _pool([r for r in rows if r["axis"] == axis and r["fixture"] == name])
                  for name in p["fixtures"] for axis in p["axes"]}
    return {"version": DIAG_VERSION, "cfg": dict(cfg_z),
            "geometry": {"base_index": p["base"], "plate": p["plate"], "block_across": list(Z_BLOCK_ACROSS),
                         "thickness": dict(Z_THICKNESS), "window_vox": p["window"]},
            "rows": rows, "pooled": pooled, "by_fixture": by_fixture, "all": _pool(rows),
            "rule": "every phase and edge reported; missed = amplitude_ratio < miss_amplitude_ratio; no best phase"}


# -------------------------------------------------------------------------------------------------- probe ----
def _check_thresholds(probe_cfg, rule):
    for key, parent in _PROBE_PARENT.items():
        if parent in rule and float(rule[parent]) != float(probe_cfg[key]):
            raise ValueError(f"probe {key} = {probe_cfg[key]} differs from the parent codec_gate {parent} = "
                             f"{rule[parent]} (thresholds are never changed)")


def _row_problem(row, positive, role):
    if row is None:
        return f"no {role} row"
    if not row.get("finite"):
        return f"{role}: non-finite decoded image"
    if bool(row.get("positive")) != positive:
        return f"{role}: the reference is {'negative' if positive else 'positive'}, the role needs the opposite"
    return None


def _landmark_pass(row):
    """The parent codec_gate landmark rule on one row: (pass, per-piece values)."""
    marks = row.get("landmarks")
    if marks is None or marks.get("status") != "IDENTIFIED":
        return None, {"status": None if marks is None else marks.get("status")}
    results = {size: p["pass"] for size, p in marks["pieces"].items()}
    values = list(results.values())
    ok = None if any(v is None for v in values) or len(values) != len(MX.LANDMARK_SIZES) else all(values)
    return ok, results


def probe_decision(rows, probe_cfg, rule, *, p1_alias, n1_alias):
    """Card §3.3 probe of one variant at mu / class_separated_rgb on the two CHECK2 rows (module docstring)."""
    _check_thresholds(probe_cfg, rule)
    by_alias = {}
    for row in rows:
        if row.get("alias") in by_alias:
            raise ValueError(f"two rows for {row.get('alias')}")
        by_alias[row.get("alias")] = row
    p1, n1 = by_alias.get(p1_alias), by_alias.get(n1_alias)
    p1_problem, n1_problem = _row_problem(p1, True, "P1"), _row_problem(n1, False, "N1")
    checks = {}

    def put(name, value, threshold, ok, **extra):
        checks[name] = {"value": value, "threshold": threshold, "pass": ok, **extra}

    def mae_check(name, row, problem):
        if problem:
            return put(name, None, probe_cfg["image_mae_max"], None, reason=problem)
        value = row["image"]["mae_valid"]
        put(name, value, probe_cfg["image_mae_max"],
            None if value is None else bool(value <= float(probe_cfg["image_mae_max"])))

    mae_check("p1_image_mae_valid", p1, p1_problem)
    mae_check("n1_image_mae_valid", n1, n1_problem)
    if p1_problem:
        for name, threshold in (("p1_id3_dice", probe_cfg["p1_id3_dice_min"]),
                                ("p1_pieces_matched", probe_cfg["p1_pieces_matched"]),
                                ("p1_landmarks", "both pass (parent codec_gate landmark rule)")):
            put(name, None, threshold, None, reason=p1_problem)
    else:
        dice = p1["id3_dice"]
        empty = float(p1["volumes_ml"]["3"]["decoded"]) == 0.0
        if dice is not None:
            put("p1_id3_dice", dice, probe_cfg["p1_id3_dice_min"], bool(dice >= float(probe_cfg["p1_id3_dice_min"])),
                decoded_id3_empty=empty)
        elif empty:
            put("p1_id3_dice", None, probe_cfg["p1_id3_dice_min"], False, decoded_id3_empty=True,
                note="decoded ID3 is empty on a case with real rET: a measured quality failure, not missing data")
        else:
            put("p1_id3_dice", None, probe_cfg["p1_id3_dice_min"], None, decoded_id3_empty=False,
                reason="no ID3 in valid in the reference or the reconstruction")
        pieces = p1["pieces"]
        matched = int(sum(bool(p["matched"]) for p in pieces))
        expected = int(probe_cfg["p1_pieces_matched"])
        if len(pieces) != expected:
            put("p1_pieces_matched", matched, expected, None, total=len(pieces),
                reason=f"P1 holds {len(pieces)} pieces, the config expects {expected}")
        else:
            put("p1_pieces_matched", matched, expected, bool(matched == expected), total=len(pieces))
        ok, per_piece = _landmark_pass(p1)
        put("p1_landmarks", per_piece, "both pass (parent codec_gate landmark rule)", ok,
            **({} if ok is not None else {"reason": "landmark pieces not identified or not evaluable"}))
    if n1_problem:
        put("n1_false_id3", None, probe_cfg["n1_false_id3_max"], None, reason=n1_problem)
    else:
        value = n1["false_id3_whole_volume"]
        put("n1_false_id3", value, probe_cfg["n1_false_id3_max"],
            None if value is None else bool(int(value) <= int(probe_cfg["n1_false_id3_max"])),
            raw=n1["false_id3"]["raw"], in_unknown=n1["false_id3"]["in_unknown"])
    failed = [name for name, c in checks.items() if c["pass"] is False]
    missing = [name for name, c in checks.items() if c["pass"] is None]
    decision = PROBE_FAIL if failed else (PROBE_NOT_EVALUABLE if missing else PROBE_PASS)
    reasons = [f"{name}: failed (value {checks[name]['value']}, threshold {checks[name]['threshold']})"
               for name in failed]
    reasons += [f"{name}: not evaluable ({checks[name].get('reason', 'missing value')})" for name in missing]
    return {"decision": decision, "checks": checks, "reasons": reasons, "failed": failed, "not_evaluable": missing,
            "aliases": {"P1": p1_alias, "N1": n1_alias}, "variant": probe_cfg.get("variant"),
            "mode": probe_cfg.get("mode"), "codec": probe_cfg.get("codec"), "version": DIAG_VERSION,
            "combination": "PASS if every check passes; FAIL if any measured check fails; else NOT_EVALUABLE"}


# ------------------------------------------------------------------------------------------------ montage ----
def montage_before_after(path, original, decoded, ids_original, ids_decoded, centre, title):
    """Two rows (original; reconstruction) x three planes through ``centre`` (Z, Y, X), window [0, 1], the label
    overlay of ``export.montage`` (None = no overlay); returns the PNG SHA-256. A title naming the output
    "generated" is refused (a VAE round trip is a reconstruction)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "generated" in str(title).lower():
        raise ValueError("A VAE round trip is a reconstruction: the title must not say 'generated'")
    original, decoded = np.asarray(original, np.float32), np.asarray(decoded, np.float32)
    if original.ndim != 3 or decoded.shape != original.shape:
        raise ValueError("original and decoded must be [Z, Y, X] of one shape")
    for ids in (ids_original, ids_decoded):
        if ids is not None and np.shape(ids) != original.shape:
            raise ValueError("ids must have the image shape")
    centre = [int(v) for v in centre]
    if len(centre) != 3 or any(not 0 <= c < n for c, n in zip(centre, original.shape)):
        raise ValueError(f"centre {centre} is outside {original.shape}")
    rows = (("original", original, ids_original), ("reconstruction", decoded, ids_decoded))
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), dpi=100)
    for r, (name, image, ids) in enumerate(rows):
        shown = EX.planes_of(image, centre)
        labels = None if ids is None else EX.planes_of(np.asarray(ids), centre)
        for col, plane in enumerate(EX.PLANES):
            ax = axes[r][col]
            ax.imshow(shown[plane], cmap="gray", vmin=EX.WINDOW[0], vmax=EX.WINDOW[1], origin="lower",
                      interpolation="nearest")
            if labels is not None:
                overlay = np.zeros((*labels[plane].shape, 4), np.float32)
                for k, colour in EX.ID_COLOURS.items():
                    overlay[labels[plane] == k] = (*colour, 0.55)
                ax.imshow(overlay, origin="lower", interpolation="nearest")
            ax.set_title(f"{name} · {plane}{' + ids' if labels is not None else ''}", fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(str(title), fontsize=12)
    fig.text(0.5, 0.01, "top: original scan; bottom: reconstruction (VAE encode -> decode of the same scan); ids: "
                        "1 cavity (blue), 2 oedema (yellow), 3 rET (red); window [0, 1]; planes through "
                        f"(Z, Y, X) = {tuple(centre)}", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial.png")
    fig.savefig(partial, format="png")
    plt.close(fig)
    partial.replace(path)
    return _sha256_file(path)
