"""Bounded PRE-only T12 native/distributed alignment sensitivity.

Uses frozen pilot planes and projected common-brain masks. The original pilot
and its exported labels remain separate from this engineering sensitivity.
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from rhuh_qc.intensity import border_background
from rhuh_synthesis.brain_shift_audit import _checked
from rhuh_synthesis.brain_shift_native import (
    _unit_scale,
    head_support,
    native_reference,
)
from rhuh_synthesis.geometry import (
    RAS_TO_LPS,
    euler_to_matrix,
    lps_to_ras_matrix,
    resample_to_frame,
    sitk_image,
)
from rhuh_synthesis.manifest import file_sha256, write_once_json
from rhuh_synthesis.native_pilot_registration import _mask, _metric, rigid_transform
from rhuh_synthesis.scaffold_conditioning_io import write_checked_nifti


def affine_transform(matrix):
    values = np.asarray(matrix, float)
    if (values.shape != (4, 4) or not np.isfinite(values).all()
            or not np.allclose(values[3], (0, 0, 0, 1))
            or np.linalg.det(values[:3, :3]) <= 0):
        raise ValueError("A finite positive-determinant affine RAS matrix is required")
    lps = RAS_TO_LPS @ values @ RAS_TO_LPS
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(lps[:3, :3].ravel().tolist())
    transform.SetTranslation(lps[:3, 3].tolist())
    return transform


def perturbations(original, centre_ras):
    starts = [("original", np.asarray(original, float))]
    centre = np.asarray(centre_ras, float)
    for axis in range(3):
        others = [index for index in range(3) if index != axis]
        for sign in (-1, 1):
            angle = np.radians(sign * 3.)
            rotation = np.eye(3)
            a, b = others
            rotation[a, a] = rotation[b, b] = np.cos(angle)
            rotation[a, b], rotation[b, a] = -np.sin(angle), np.sin(angle)
            perturb = np.eye(4)
            perturb[:3, :3] = rotation
            perturb[:3, 3] = centre - rotation @ centre
            starts.append((f"axis_{axis}_{sign:+d}", original @ perturb))
    return starts


def affine_plausible(matrix):
    values = np.asarray(matrix, float)
    if values.shape != (4, 4) or not np.isfinite(values).all():
        return False
    scales = np.linalg.svd(values[:3, :3], compute_uv=False)
    return bool(np.linalg.det(values[:3, :3]) > 0 and np.all(scales >= .85) and np.all(scales <= 1.15))


def sample_original(image, shape, affine, pull, order=1):
    # resample_to_frame supports general affine maps and samples original voxels once.
    values, _ = resample_to_frame(np.asarray(image.dataobj), image.affine, shape, affine,
                                  order=order, fill=0, transform=pull)
    support, _ = resample_to_frame(np.ones(image.shape, np.float32), image.affine, shape, affine,
                                   order=1, fill=0, transform=pull)
    return values.transpose(2, 1, 0), support.transpose(2, 1, 0) > .999


def fit_masks(native, distributed, pathology, initial):
    fixed_ref, fixed_affine = native_reference(native, 2.)
    moving_ref, moving_affine = native_reference(distributed, 2.)
    fixed = sitk.Resample(sitk_image(native.get_fdata(dtype=np.float32), native.affine), fixed_ref,
                          sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0.)
    moving = sitk.Resample(sitk_image(distributed.get_fdata(dtype=np.float32), distributed.affine), moving_ref,
                           sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0.)
    background = border_background(np.asarray(distributed.dataobj))
    if background is None:
        raise ValueError("Distributed pre background is undefined")
    brain = nib.Nifti1Image((np.asarray(distributed.dataobj) != background).astype(np.uint8), distributed.affine)
    fixed_brain, _ = sample_original(brain, fixed_ref.GetSize(), fixed_affine, initial, order=0)
    moving_brain, _ = sample_original(brain, moving_ref.GetSize(), moving_affine, np.eye(4), order=0)
    fixed_pathology, _ = sample_original(pathology, fixed_ref.GetSize(), fixed_affine, initial, order=0)
    moving_pathology, _ = sample_original(pathology, moving_ref.GetSize(), moving_affine, np.eye(4), order=0)
    head = head_support(fixed)
    fixed_brain = fixed_brain.astype(bool) & sitk.GetArrayFromImage(head).astype(bool)
    fixed_far = ndimage.distance_transform_edt(fixed_brain, sampling=(2., 2., 2.)) > 3.
    if (fixed_pathology > 0).any():
        fixed_far &= ndimage.distance_transform_edt(fixed_pathology == 0, sampling=(2., 2., 2.)) > 10.
    moving_far = moving_brain.astype(bool)
    if (moving_pathology > 0).any():
        moving_far &= ndimage.distance_transform_edt(moving_pathology == 0, sampling=(2., 2., 2.)) > 10.
    xyz = np.indices(fixed_far.shape, dtype=float)[::-1]
    world = np.moveaxis(xyz, 0, -1) * 2 + fixed_affine[:3, 3]
    blocks = (np.floor(world / 32).sum(axis=-1).astype(int) % 2) == 0
    fit, heldout = fixed_far & blocks, fixed_far & ~blocks
    if min(fit.sum(), heldout.sum(), moving_far.sum()) < 1000:
        raise ValueError("Projected common brain has insufficient fit/heldout/moving far voxels")
    centre = np.argwhere(fixed_brain).mean(axis=0)[::-1] * 2 + fixed_affine[:3, 3]
    return (_unit_scale(fixed, _mask(fixed_brain, fixed)),
            _unit_scale(moving, _mask(moving_brain, moving)),
            {"fit": _mask(fit, fixed), "heldout": _mask(heldout, fixed),
             "moving": _mask(moving_far, moving), "brain": fixed_brain,
             "fixed_affine": fixed_affine, "centre": centre,
             "counts": {"fixed_projected_brain": int(fixed_brain.sum()), "fit": int(fit.sum()),
                        "heldout": int(heldout.sum()), "moving_far": int(moving_far.sum())}})


def optimize(fixed, moving, masks, initial, affine, deadline, seed):
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(32)
    method.SetMetricSamplingStrategy(method.RANDOM)
    method.SetMetricSamplingPercentage(.10, seed=seed)
    method.SetMetricFixedMask(masks["fit"])
    method.SetMetricMovingMask(masks["moving"])
    method.SetInterpolator(sitk.sitkLinear)
    method.SetShrinkFactorsPerLevel((4, 2, 1))
    method.SetSmoothingSigmasPerLevel((2, 1, 0))
    method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    method.SetOptimizerAsRegularStepGradientDescent(learningRate=1., minStep=.005,
        numberOfIterations=80, gradientMagnitudeTolerance=1e-6)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetInitialTransform(affine_transform(initial) if affine else rigid_transform(initial), inPlace=False)
    method.AddCommand(sitk.sitkIterationEvent,
                      lambda: method.StopRegistration() if time.perf_counter() >= deadline else None)
    result = method.Execute(fixed, moving)
    if result.GetName() == "CompositeTransform":
        result = result.GetBackTransform()
    transform = sitk.AffineTransform(result) if affine else sitk.Euler3DTransform(result)
    matrix = lps_to_ras_matrix(euler_to_matrix(transform))
    score = _metric(fixed, moving, masks["fit"], masks["moving"], transform)
    if score is None:
        raise RuntimeError("Fit metric is undefined")
    return matrix, score, method.GetOptimizerStopConditionDescription()


def arm_metrics(matrix, fixed, moving, masks, baseline):
    transform = affine_transform(matrix)
    fit_mi = _metric(fixed, moving, masks["fit"], masks["moving"], transform)
    heldout_mi = _metric(fixed, moving, masks["heldout"], masks["moving"], transform)
    # This proxy is anchored to the baseline projection and is not independent anatomy.
    moved = sitk.GetArrayFromImage(sitk.Resample(masks["moving"], fixed, transform,
                                  sitk.sitkNearestNeighbor, 0)).astype(bool)
    fixed_proxy = sitk.GetArrayFromImage(masks["fit"]).astype(bool) | sitk.GetArrayFromImage(masks["heldout"]).astype(bool)
    dice = 2 * np.count_nonzero(moved & fixed_proxy) / (moved.sum() + fixed_proxy.sum())
    points = np.argwhere(masks["brain"])[::8, ::-1] * 2 + masks["fixed_affine"][:3, 3]
    difference = points @ (matrix[:3, :3] - baseline[:3, :3]).T + matrix[:3, 3] - baseline[:3, 3]
    displacement = np.linalg.norm(difference, axis=1)
    u, scales, vh = np.linalg.svd(matrix[:3, :3])
    polar = u @ vh
    gram = matrix[:3, :3].T @ matrix[:3, :3]
    return {"fit_negative_MI": fit_mi, "heldout_negative_MI": heldout_mi,
            "far_proxy_overlap_dice": float(dice), "matrix_ras": matrix.tolist(),
            "inverse_matrix_ras": np.linalg.inv(matrix).tolist(), "determinant": float(np.linalg.det(matrix[:3, :3])),
            "singular_values": scales.tolist(), "gram_minus_identity": (gram - np.eye(3)).tolist(),
            "off_diagonal_gram_norm": float(np.linalg.norm(gram - np.diag(np.diag(gram)))),
            "polar_rotation_angle_deg": float(np.degrees(np.arccos(np.clip((np.trace(polar) - 1) / 2, -1, 1)))),
            "displacement_vs_original_mm": {"median": float(np.median(displacement)),
                "p95": float(np.percentile(displacement, 95)), "max": float(displacement.max())}}


def figures(output, images, label_maps, manifest, reference):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    crop_info = manifest["crop"]
    low, shape = crop_info["origin_full_zyx"], crop_info["shape_zyx"]
    crop = tuple(slice(a, a+b) for a, b in zip(low, shape, strict=True))
    centre = np.asarray(crop_info["centre_full_zyx"]) - low
    z, y, x = centre
    def planes(values):
        return values[z, ::-1, ::-1], values[::-1, y, ::-1], values[::-1, :, x]
    normalized = {}
    for name, image in images.items():
        values = image[reference]
        offset = float(np.median(values))
        spread = float(1.4826 * np.median(np.abs(values - offset)))
        if spread <= 0:
            raise ValueError("Display reference is constant")
        normalized[name] = ((image[crop] - offset) / spread).astype(np.float32)
    files = {}
    arms = list(label_maps)
    fig, axes = plt.subplots(len(arms), 3, figsize=(12, 3.4 * len(arms)), squeeze=False)
    for row, name in enumerate(arms):
        labels = label_maps[name][crop]
        for ax, view, all_path, core, plane in zip(axes[row], planes(normalized["native"]),
                planes(labels > 0), planes(np.isin(labels, (1, 3))), ("axial", "coronal", "sagittal"), strict=True):
            ax.imshow(view, cmap="gray", vmin=-3, vmax=3)
            for mask, colour in ((all_path, "cyan"), (core, "yellow")):
                if mask.any() and not mask.all():
                    ax.contour(mask.astype(float), levels=[.5], colors=colour, linewidths=.7)
            ax.set_title(name + " labels on native PRE | " + plane, fontsize=9)
            ax.axis("off")
    fig.suptitle("T12 fixed original pilot planes | Cyan pathology, yellow pre-core\n"
                 "Estimated label transfer; alignment review only")
    fig.tight_layout()
    fig.savefig(output / "native_label_overlay.png", dpi=120)
    plt.close(fig)
    files["native_label_overlay.png"] = file_sha256(output / "native_label_overlay.png")
    fig, axes = plt.subplots(len(images), 3, figsize=(12, 3.1 * len(images)), squeeze=False)
    for row, name in enumerate(images):
        for ax, view, plane in zip(axes[row], planes(normalized[name]), ("axial", "coronal", "sagittal"), strict=True):
            ax.imshow(view, cmap="gray", vmin=-3, vmax=3)
            ax.set_title(name + " PRE | " + plane, fontsize=9)
            ax.axis("off")
    fig.suptitle("T12 same original physical planes | MRI z [-3,3] | R screen-left in axial/coronal")
    fig.tight_layout()
    fig.savefig(output / "source_comparison.png", dpi=120)
    plt.close(fig)
    files["source_comparison.png"] = file_sha256(output / "source_comparison.png")
    return files


def run(data, pilot, output):
    repo = Path(__file__).resolve().parents[1]
    data, pilot, output = (Path(p).resolve() for p in (data, pilot, output))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh sensitivity run directory")
    record = _checked(pilot / "T12/report.json")
    source = _checked(pilot / "T12/distributed_source_private.json")
    parent = record["identity"]["parent_config"]
    directory = data / parent["dataset"]["nifti_subdir"] / source["private_patient"] / "0"
    native_path = pilot / "T12/native_original/pre_t1ce.nii.gz"
    distributed_path = directory / f"{source['private_patient']}_0_t1ce.nii.gz"
    label_path = directory / f"{source['private_patient']}_0_segmentations.nii.gz"
    original = np.asarray(record["registrations"]["pre_to_distributed"]["matrix_ras"])
    paths = [native_path, distributed_path, label_path, pilot / "T12/report.json", pilot / "T12/figure_manifest.json"]
    for path in (distributed_path, label_path):
        if file_sha256(path) != source["files"][path.relative_to(data).as_posix()]:
            raise ValueError("Frozen distributed PRE source differs")
    if file_sha256(native_path) != record["files"]["native_original/pre_t1ce.nii.gz"]:
        raise ValueError("Frozen native PRE export differs")
    config = {"case": "T12", "visit": "PRE_ONLY", "rigid_starts": 7, "perturbation_degrees": 3,
              "pivot": "baseline-projected fixed common-brain centroid", "rigid_budget_seconds": 90,
              "affine_budget_seconds": 90, "fixed_brain_erosion_mm": 3, "pathology_exclusion_mm": 10,
              "block_mm": 32, "selection": "full fit MI", "affine_singular_bounds": [.85, 1.15],
              "seed": 20261204, "frame": "frozen native_pilot_r1 T12 common frame and figure planes"}
    code_paths = [Path(__file__).resolve()]
    code_paths += [repo / "rhuh_synthesis" / name for name in
                   ("native_pilot_registration.py", "brain_shift_native.py", "geometry.py",
                    "manifest.py", "scaffold_conditioning_io.py")]
    identity = {"config": config, "source_sha256": {str(path.relative_to(data)): file_sha256(path) for path in paths},
                "code_sha256": {str(path.relative_to(repo)): file_sha256(path) for path in code_paths},
                "python": sys.version, "platform": platform.platform(),
                "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()}
    output.mkdir(parents=True, exist_ok=True)
    write_once_json(output / "config.json", config)
    write_once_json(output / "identity_private.json", identity)
    native, distributed, pathology = (nib.load(path) for path in (native_path, distributed_path, label_path))
    fixed, moving, masks = fit_masks(native, distributed, pathology, original)
    attempts, results = [], {"original_rigid": arm_metrics(original, fixed, moving, masks, original)}
    matrices = {"original_rigid": original}
    threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    try:
        deadline = time.perf_counter() + 90
        candidates = []
        for name, matrix in perturbations(original, masks["centre"]):
            if time.perf_counter() >= deadline:
                attempts.append({"start": name, "status": "NOT_ATTEMPTED_BUDGET"})
                continue
            start = time.perf_counter()
            try:
                fitted, score, stop = optimize(fixed, moving, masks, matrix, False, deadline, config["seed"])
                attempts.append({"start": name, "status": "OK", "fit_negative_MI": score,
                                 "matrix_ras": fitted.tolist(), "stop": stop, "seconds": time.perf_counter() - start})
                candidates.append((score, name, fitted))
            except RuntimeError as exc:
                attempts.append({"start": name, "status": "FAILED", "reason": str(exc)})
        if not candidates:
            raise RuntimeError("All common-brain rigid starts failed")
        _, selected, best = min(candidates, key=lambda item: item[0])
        matrices["common_brain_rigid"] = best
        results["common_brain_rigid"] = arm_metrics(best, fixed, moving, masks, original)
        results["common_brain_rigid"]["selected_start"] = selected
        affine_start = time.perf_counter()
        try:
            candidate, _, stop = optimize(fixed, moving, masks, best, True, affine_start + 90, config["seed"])
            results["common_brain_affine"] = arm_metrics(candidate, fixed, moving, masks, original)
            allowed = affine_plausible(candidate)
            results["common_brain_affine"].update(status="WITHIN_ENGINEERING_BOUNDS" if allowed else "REJECTED_AFFINE_BOUNDS",
                                                   stop=stop, seconds=time.perf_counter() - affine_start)
            if allowed:
                matrices["common_brain_affine"] = candidate
        except (RuntimeError, ValueError) as exc:
            results["common_brain_affine"] = {"status": "FAILED", "reason": str(exc)}
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    frame_affine = np.asarray(record["common_affine_xyz_to_RAS"])
    frame_shape = tuple(record["common_shape_xyz"])
    images, label_maps, files, replays = {}, {}, {}, {}
    images["native"], support = sample_original(native, frame_shape, frame_affine, np.eye(4))
    old_native = np.asarray(nib.load(pilot / "T12/common/native_pre_t1ce.nii.gz").dataobj).transpose(2, 1, 0)
    if not np.array_equal(images["native"], old_native):
        raise ValueError("Native reference replay differs from frozen pilot")
    reference = np.asarray(nib.load(pilot / "T12/common/far_reference.nii.gz").dataobj).transpose(2, 1, 0).astype(bool) & support
    for name, matrix in matrices.items():
        images[name], valid = sample_original(distributed, frame_shape, frame_affine, matrix)
        label_maps[name], _ = sample_original(pathology, frame_shape, frame_affine, matrix, order=0)
        if name == "original_rigid":
            frozen = np.asarray(nib.load(pilot / "T12/common/distributed_pre_t1ce.nii.gz").dataobj).transpose(2, 1, 0)
            if not np.array_equal(images[name], frozen):
                raise ValueError("Original rigid intensity replay differs from frozen pilot")
            frozen_labels = np.asarray(nib.load(pilot / "T12/common/pre_label_estimated.nii.gz").dataobj).transpose(2, 1, 0)
            if not np.array_equal(label_maps[name], frozen_labels):
                raise ValueError("Original rigid label replay differs from frozen pilot")
        if not np.isin(label_maps[name], (0, 1, 2, 3)).all():
            raise ValueError("Invalid transferred label IDs")
        for filename, volume, dtype in ((name + ".nii.gz", images[name], np.float32),
                                        (name + "_fov.nii.gz", valid, np.uint8),
                                        (name + "_label_estimated.nii.gz", label_maps[name], np.uint8)):
            files[filename] = write_checked_nifti(output / filename, volume, frame_affine, dtype)
        replays[name] = {"label_voxels": {str(key): int((label_maps[name] == key).sum()) for key in (1, 2, 3)},
                         "valid_voxels": int(valid.sum())}
        write_once_json(output / (name + "_transform.json"), results[name])
    manifest = _checked(pilot / "T12/figure_manifest.json")
    files.update(figures(output, images, label_maps, manifest, reference))
    report = {"identity": identity, "status": "PRE_ONLY_ALIGNMENT_SENSITIVITY_REVIEW_REQUIRED",
              "arms": results, "rigid_attempts": attempts, "mask_counts": masks["counts"],
              "export_counts": replays, "files": files,
              "limitations": ["Fixed brain support is projected with the original rigid and can inherit its bias",
                              "Pathology labels are estimated transfers", "Fixed original planes were retained",
                              "No postoperative image or clinical label approval enters this sensitivity"]}
    write_once_json(output / "report.json", report)
    print(json.dumps({"status": report["status"], "arms": list(results)}))
    return report


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset_root, args.pilot, args.output)


if __name__ == "__main__":
    main()
