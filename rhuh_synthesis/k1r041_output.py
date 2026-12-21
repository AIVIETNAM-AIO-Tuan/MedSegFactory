"""EXP041 TRAIN diagnostics and full PRE-grid synthetic exports. Arrays ZYX, affine XYZ → RAS mm."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi


def _grid(a, shape, name):
    a = np.asarray(a)
    if a.shape != shape or a.dtype.kind not in "buif" or not np.isfinite(a).all():
        raise ValueError(f"{name}: invalid ZYX grid or values")
    return a


def _binary(a, shape, name):
    a = _grid(a, shape, name)
    if a.dtype.kind != "b" and not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{name} must be binary")
    return a.astype(bool, copy=False)


def _pair(image, labels, edit):
    shape = np.shape(image)
    if len(shape) != 3 or min(shape) < 1:
        raise ValueError("Expected a nonempty ZYX volume")
    image = _grid(image, shape, "generated MRI")
    labels = _grid(labels, shape, "generated labels")
    edit = _binary(edit, shape, "edit")
    if labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() > 3:
        raise ValueError("Expected integer IDs 0,1,2,3")
    if np.any((labels != 0) & ~edit):
        raise ValueError("Generated labels outside edit")
    return image, labels, edit


def _reference(a, shape):
    a = _grid(a, shape, "POST labels")
    if a.dtype.kind not in "iu" or not np.isin(a, [0, 2, 3]).all():
        raise ValueError("Expert POST labels must have IDs 0,2,3 only")
    return a


def _ssim(images, post, omega, names=("ssim", "ssim_base", "ssim_pre")):
    """EXP014-style SSIM3D, full 7³ windows inside Omega. No padding, data range 1, N−1 covariance."""
    # A bounding box limits peak RAM. Full valid windows cannot depend on values beyond this box.
    box = ndi.find_objects(omega, max_label=1)[0]
    centres = None if box is None else ndi.minimum_filter(omega[box], size=7, mode="constant", cval=0)
    if centres is None or not centres.any():
        return {"ssim_centres": 0, **dict.fromkeys(names)}

    def mean(x):
        return ndi.uniform_filter(x, size=7, mode="constant")[centres]

    y = post[box].astype(np.float64)
    my = mean(y)
    factor = 343 / 342
    vy = (mean(y * y) - my * my) * factor
    result = {"ssim_centres": int(centres.sum())}
    for name, data in zip(names, images):
        x = data[box].astype(np.float64)
        mx = mean(x)
        vx = (mean(x * x) - mx * mx) * factor
        cov = (mean(x * y) - mx * my) * factor
        value = (2 * mx * my + 0.01**2) * (2 * cov + 0.03**2)
        value /= (mx * mx + my * my + 0.01**2) * (vx + vy + 0.03**2)
        result[name] = float(value.mean())
    return result


def _overlap(pred, truth, suffix):
    ng, nr = int(pred.sum()), int(truth.sum())
    hit = int(np.count_nonzero(pred & truth))
    return {f"dice{suffix}": 2 * hit / (ng + nr) if ng + nr else None,
            f"precision{suffix}": hit / ng if ng else None, f"recall{suffix}": hit / nr if nr else None}


def _fp_components(pred, truth):
    """Unmatched 26-components. Greedy one-to-one by largest overlap, then reference and prediction ID."""
    if not pred.any():
        return 0
    structure = np.ones((3, 3, 3), bool)
    gen, count = ndi.label(pred, structure)
    common = pred & truth
    if not common.any():
        return int(count)
    ref, _ = ndi.label(truth, structure)
    pairs, sizes = np.unique(np.stack([ref[common], gen[common]], axis=1), axis=0, return_counts=True)
    used_r, used_g = set(), set()
    for i in np.argsort(-sizes, kind="stable"):
        r, g = pairs[i]
        if r not in used_r and g not in used_g:
            used_r.add(r)
            used_g.add(g)
    return int(count - len(used_g))


def _contrast(image, base, labels, omega):
    """Generated ID3 vs its ID0 shell (1 < d <= 3 mm) on both images. Descriptive only."""
    box = ndi.find_objects(omega, max_label=1)[0]
    if box is None:
        return None, None
    region = omega[box]
    lesion = (labels[box] == 3) & region
    if not lesion.any():
        return None, None
    dist = ndi.distance_transform_edt(~lesion)
    rim = region & (labels[box] == 0) & (dist > 1) & (dist <= 3)
    if rim.sum() < 20:
        return None, None
    return tuple(float(x[box][lesion].mean(dtype=float) - x[box][rim].mean(dtype=float)) for x in (image, base))


def metrics(image, labels, base, pre, post, reference, soft, edit, valid):
    """TRAIN agreement, per 1-mm grid. rET includes valid missed volume outside F.

    MRI, expert edema and the weak cavity proxy use Omega = edit & valid. Compare Dice on
    positive cases separately from negatives. Missing denominators give None. All MAE and
    SSIM readings use the original intensities, even if the display clips to [0, 1].
    """
    image, labels, edit = _pair(image, labels, edit)
    shape = image.shape
    base, pre, post = (_grid(x, shape, n) for x, n in ((base, "base"), (pre, "PRE"), (post, "POST")))
    valid = _binary(valid, shape, "POST support")
    reference = _reference(reference, shape)
    soft = _grid(soft, shape, "cavity proxy")
    if soft.min() < 0 or soft.max() > 1:
        raise ValueError("Cavity proxy must be in [0,1]")
    if not np.array_equal(image[~edit], base[~edit]):
        raise ValueError("Generated MRI changed outside edit")
    omega = valid & edit
    row = _ssim((image, base, pre), post, omega)
    target = post[omega].astype(np.float64)
    for name, x in (("mae", image), ("mae_base", base), ("mae_pre", pre)):
        row[name] = float(np.mean(np.abs(x[omega] - target))) if target.size else None
    row["delta_mae"] = row["mae"] - row["mae_base"] if target.size else None
    row["outside_max"] = 0.0 if not edit.all() else None

    cavity = (soft >= 0.5) & (reference == 0) & omega
    edema = (reference == 2) & valid
    pred, truth = (labels == 3) & valid, (reference == 3) & valid
    row.update(_overlap((labels == 1) & omega, cavity, "1_weak"))
    row.update(_overlap((labels == 2) & omega, edema & edit, "2"))
    row.update(_overlap(pred, truth, "3"))
    row["coverage2"] = float((edema & edit).sum() / edema.sum()) if edema.any() else None
    row["fp3_ml"] = int((pred & ~truth).sum()) / 1000
    row["fp3_components"] = _fp_components(pred, truth)
    row["ref3_ml"] = int(truth.sum()) / 1000
    row["pred3_ml"] = int(pred.sum()) / 1000
    row["missed3_outside_ml"] = int((truth & ~edit).sum()) / 1000
    row["contrast3"], row["contrast3_base"] = _contrast(image, base, labels, omega)
    return row


def preview(path, image, labels, base, pre, post, reference, edit, title, *, base_only=False):
    """Three views at maximum F area, chosen independently of POST and generated content."""
    from PIL import Image, ImageDraw, ImageFont

    image, labels, edit = _pair(image, labels, edit)
    reference = _reference(reference, image.shape)
    base, pre, post = (_grid(x, image.shape, n) for x, n in ((base, "base"), (pre, "PRE"), (post, "POST")))
    # Never shrink a one-voxel ID3 on a full-frame preview.
    side = max(200, max(image.shape) + 4)
    canvas = Image.new("RGB", ((4 if base_only else 6) * side, 3 * side + 149), "#101824")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        font = ImageFont.load_default(size=15)

    def write(x, y, text, color="#ebf1ff"):
        draw.text((x, y), str(text), fill=color, font=font)

    columns = (("PRE + F", pre, None), ("K1", base, None), ("K1r", image, None),
               ("K1r + IDs", image, labels), ("POST", post, None), ("POST + IDs", post, reference))
    if base_only:
        columns = columns[:2] + columns[-2:]
    write(10, 5, title)
    for j, (name, _, _) in enumerate(columns):
        write(10 + j * side, 30, name, "#99ccef")
    for axis, view in enumerate(("Axial Z", "Coronal Y", "Sagittal X")):
        areas = edit.sum(axis=tuple(i for i in range(3) if i != axis))
        maxima = np.flatnonzero(areas == areas.max())
        idx = int(maxima[len(maxima) // 2])  # a tile entirely in F should show its middle, not its first slice
        y = 52 + axis * (side + 21)
        write(10, y, f"{view} = {idx}")
        roi = np.take(edit, idx, axis=axis)
        for j, (_, data, ids) in enumerate(columns):
            gray = np.rint(np.clip(np.take(data, idx, axis=axis), 0, 1) * 255).astype("u1")
            rgb = np.repeat(gray[..., None], 3, axis=-1)
            if j == 0:
                rgb[roi & ~ndi.binary_erosion(roi)] = (0, 244, 115)
            if ids is not None:
                section = np.take(ids, idx, axis=axis)
                for label, color in enumerate(((51, 115, 242), (250, 204, 38), (230, 38, 38)), start=1):
                    selected = section == label
                    rgb[selected] = np.rint(rgb[selected] * 0.35 + np.array(color) * 0.65)
            panel = Image.fromarray(np.flipud(rgb))
            scale = (side - 4) / max(panel.size)
            panel = panel.resize(tuple(max(1, round(scale * v)) for v in panel.size), Image.Resampling.NEAREST)
            canvas.paste(panel, (j * side + (side - panel.width) // 2, y + 20 + (side - panel.height) // 2))
    write(10, canvas.height - 25, "TRAIN   |   PRE support F in green   |   POST edema yellow, rET red" if base_only
          else "TRAIN   |   Green F   Blue synthetic cavity   Yellow edema   Red rET"
          "   |   Outside F unlabelled in K1r   |   Display [0,1]")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG")


_NIFTI = {"generated_mri": "generated_mri.nii.gz", "generated_mask": "generated_mask.nii.gz",
          "label_valid": "generated_valid.nii.gz"}


def _validate(data):
    """Full registered PRE volume. No cropped affine, silent reorientation or implicit resampling."""
    image, labels, edit = _pair(data["generated_mri"], data["generated_mask"], data["edit_mask"])
    if image.dtype != np.float32 or labels.dtype != np.uint8 or not edit.any():
        raise ValueError("Expected float32 MRI, uint8 IDs, and nonempty F")
    valid = _binary(data["label_valid"], image.shape, "label validity")
    coverage = _binary(data["coverage"], image.shape, "K1 coverage")
    if data["label_valid"].dtype != np.uint8 or not np.array_equal(valid, edit) or np.any(edit & ~coverage):
        raise ValueError("Label validity or K1 coverage disagrees with edit")
    affine = _grid(data["affine"], (4, 4), "affine")
    if not (np.allclose(affine[:3, :3], np.eye(3), atol=1e-6, rtol=0)
            and np.allclose(affine[3], (0, 0, 0, 1), atol=1e-9, rtol=0)):
        raise ValueError("Expected the aligned RAS 1 mm XYZ affine")
    if not (np.array_equal(data["original_shape"], image.shape)
            and np.array_equal(data["crop_origin"], (0, 0, 0)) and data["axis_order"].item() == "ZYX"
            and np.array_equal(data["spacing"], (1., 1., 1.))):
        raise ValueError("Expected full PRE grid metadata")
    for field in ("alias", "tag", "source_hash"):
        if data[field].dtype.kind != "U" or not data[field].item():
            raise ValueError(f"Missing {field}")
    for field in ("seed", "presence", "step"):
        if data[field].dtype.kind not in "iub" or data[field].item() < 0:
            raise ValueError(f"Invalid {field}")
    if data["presence"].item() not in (0, 1):
        raise ValueError("Expected presence 0 or 1")


def load_export(folder, *, verify_nifti=True):
    """Read arrays for rescore. Source identity and run hashes are verified separately by the runner."""
    folder = Path(folder)
    with np.load(folder / "generated.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    _validate(data)
    if verify_nifti:
        import nibabel as nib

        for key, name in _NIFTI.items():
            volume = nib.load(folder / name)
            a = data[key]
            if (volume.header.get_xyzt_units()[0] != "mm" or volume.shape != a.shape[::-1]
                    or volume.get_data_dtype() != a.dtype or not np.array_equal(np.asarray(volume.dataobj).T, a)):
                raise ValueError(f"{name}: bad NIfTI grid, type, units or values")
            for transform, code in (volume.get_sform(coded=True), volume.get_qform(coded=True)):
                if code != 2 or not np.allclose(transform, data["affine"], rtol=0, atol=2e-5):
                    raise ValueError(f"{name}: qform/sform mismatch")
    return data


def export(folder, image, labels, affine, edit, coverage, *, alias, seed, presence, tag, step, source_hash):
    """Write synthetic full-grid arrays and a Slicer pair plus its label validity in local staging."""
    from tempfile import TemporaryDirectory

    import nibabel as nib

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    outputs = (*_NIFTI.values(), "generated.npz")
    if any((folder / name).exists() for name in outputs):
        raise FileExistsError(f"Refusing to overwrite synthetic pairs in {folder}")
    image, labels, edit = _pair(image, labels, edit)
    data = {
        "generated_mri": image.astype(np.float32, copy=False), "generated_mask": labels.astype(np.uint8, copy=False),
        "edit_mask": edit, "label_valid": edit.astype(np.uint8), "coverage": _binary(coverage, image.shape, "coverage"),
        "affine": np.asarray(affine, np.float64), "spacing": np.ones(3), "axis_order": np.array("ZYX"),
        "crop_origin": np.zeros(3, np.int64), "original_shape": np.array(image.shape), "alias": np.asarray(alias),
        "presence": np.asarray(presence), "seed": np.asarray(seed), "tag": np.asarray(tag), "step": np.asarray(step),
        "source_hash": np.asarray(source_hash),
    }
    _validate(data)
    with TemporaryDirectory(dir=folder) as temp:
        temp = Path(temp)
        np.savez_compressed(temp / "generated.npz", **data)
        for key, filename in _NIFTI.items():
            volume = nib.Nifti1Image(data[key].transpose(2, 1, 0), data["affine"])
            volume.set_sform(data["affine"], code=2)
            volume.set_qform(data["affine"], code=2)
            volume.header.set_xyzt_units("mm")
            if key != "generated_mri":
                volume.header.set_intent("label")
            nib.save(volume, temp / filename)
        verified = load_export(temp)
        if any(not np.array_equal(data[k], verified[k]) for k in data):
            raise ValueError("Synthetic export round trip mismatch")
        for name in outputs:
            (temp / name).rename(folder / name)
