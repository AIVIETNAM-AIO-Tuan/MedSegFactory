"""Readback of saved NIfTI geometry, ROI invariants and reported denominators."""
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage


def verify_saved_case(folder, record, config):
    """Recompute from published volumes, never trusting the producer's counts."""
    folder = Path(folder)
    checks, saved = 0, {}
    for role in ("pre", "post"):
        visit = record["visits"][role]
        shape, affine = tuple(visit["shape_xyz"]), np.asarray(visit["affine_xyz_to_ras_mm"])

        def load(name, binary=False, *, role=role, shape=shape, affine=affine):
            image = nib.load(folder / f"{role}_{name}.nii.gz")
            if (image.shape != shape or image.header.get_xyzt_units()[0] != "mm"
                    or not np.allclose(image.affine, affine, rtol=0, atol=1e-5)
                    or not np.allclose(image.get_qform(), affine, rtol=0, atol=1e-5)
                    or not np.allclose(image.get_sform(), affine, rtol=0, atol=1e-5)
                    or int(image.header["qform_code"]) != 2 or int(image.header["sform_code"]) != 2):
                raise ValueError("Saved-output geometry differs: " + name)
            values = np.asarray(image.dataobj)
            if not np.isfinite(values).all() or (binary and not np.isin(values, (0, 1)).all()):
                raise ValueError("Invalid saved-output values: " + name)
            return values.astype(bool) if binary else values

        load("reference_mri")
        raw, fov, envelope = (load(n, True) for n in ("raw_support", "source_fov", "outer_envelope"))
        label = load("known_pathology")
        if not np.isin(label, (0, 1, 2, 3)).all():
            raise ValueError("Saved integer pathology IDs differ")
        if int(raw.sum()) != visit["counts"]["support_voxels"]:
            raise ValueError("Saved support denominator differs")
        core = np.isin(label, (1, 3))
        if int(core.sum()) != visit["core_voxels"]:
            raise ValueError("Saved core denominator differs")
        coverage = None if not core.any() else float((core & raw).sum()/core.sum())
        if coverage != visit["core_coverage"]:
            raise ValueError("Saved core coverage differs")
        filled = ndimage.binary_fill_holes(raw, structure=np.ones((3, 3, 3), bool))
        if not np.array_equal(filled, envelope):
            raise ValueError("Saved envelope differs from declared hole-fill rule")
        spacing = np.linalg.norm(affine[:3, :3], axis=0)
        surface = envelope & ~ndimage.binary_erosion(envelope, border_value=0)
        expected_distance = ndimage.distance_transform_edt(~surface, sampling=spacing)
        if not np.allclose(load("distance_to_source_envelope_mm"), expected_distance, rtol=0, atol=1e-4):
            raise ValueError("Saved outer-envelope distance differs")
        lesion = np.isin(label, config["support"]["exclusion_ids"])
        for margin in config["support"]["remaining_margins_mm"]:
            key = f"{margin:g}mm"
            exclusion, roi = load("exclusion_"+key, True), load("remaining_"+key, True)
            expected = lesion if not lesion.any() or not margin else ndimage.distance_transform_edt(~lesion, sampling=spacing) <= margin
            if not np.array_equal(exclusion, expected) or not np.array_equal(roi, raw & fov & ~expected):
                raise ValueError("Saved ROI/exclusion differs: " + key)
            if int(roi.sum()) != visit["remaining"][key]["counts"]["roi_voxels"]:
                raise ValueError("Saved ROI denominator differs: " + key)
            checks += 3
        checks += 7
        saved[role] = {"raw": raw, "fov": fov, "label": label, "affine": affine,
                       "remaining10": load("remaining_10mm", True)}
    pair = record["paired_roi"]
    if pair["status"] != "NOT_AVAILABLE":
        arrays = []
        for name in ("intended", "requested", "available"):
            image = nib.load(folder / f"post_informed_pair_{name}.nii.gz")
            expected = record["visits"]["pre"]
            if (image.shape != tuple(expected["shape_xyz"])
                    or not np.allclose(image.affine, expected["affine_xyz_to_ras_mm"], rtol=0, atol=1e-5)):
                raise ValueError("Paired ROI PRE geometry differs")
            values = np.asarray(image.dataobj)
            if not np.isin(values, (0, 1)).all():
                raise ValueError("Paired ROI is not binary")
            arrays.append(values.astype(bool))
        intended, requested, available = arrays
        if (np.any(available & ~requested) or np.any(requested & ~intended)
                or int(intended.sum()) != pair["pre_intended_voxels"]
                or int(requested.sum()) != pair["requested_after_post_pathology_voxels"]
                or int(available.sum()) != pair["available_voxels"]):
            raise ValueError("Paired ROI containment/denominators differ")
        pre, post = saved["pre"], saved["post"]
        pull = np.asarray(pair["pull_ras"], float)
        mapping = np.linalg.inv(post["affine"]) @ pull @ pre["affine"]

        def sample(values, order):
            # Independent array-space derivation; no producer pair/geometry helper.
            values = ndimage.affine_transform(np.asarray(values, np.float32), mapping[:3, :3], mapping[:3, 3],
                output_shape=pre["raw"].shape, order=order, mode="constant", cval=0., prefilter=False)
            return values > (.999 if order else .5)

        lesion = np.isin(post["label"], config["support"]["exclusion_ids"])
        spacing = np.linalg.norm(post["affine"][:3, :3], axis=0)
        excluded = lesion if not lesion.any() else ndimage.distance_transform_edt(~lesion, sampling=spacing) <= 10.
        exclusion, post_fov, post_raw = sample(excluded, 0), sample(post["fov"], 1), sample(post["raw"], 0)
        expected_intended = pre["remaining10"]
        expected_requested = expected_intended & ~exclusion
        expected_available = expected_requested & post_fov & post_raw
        if any(not np.array_equal(a, b) for a, b in zip((intended, requested, available),
                    (expected_intended, expected_requested, expected_available), strict=True)):
            raise ValueError("Paired ROI independent physical-pull recomputation differs")
        n, r, count = int(intended.sum()), int(requested.sum()), int(available.sum())
        fraction = None if not r else 1. - count/r
        lost = None if not n else 1. - count/n
        status = ("NA_EMPTY_PRE_ROI" if not n else "NA_EMPTY_REQUESTED_ROI" if not r else
                  "COVERAGE_FAIL" if fraction > config["native_alignment"]["maximum_excluded_fraction"] else "REVIEW_REQUIRED")
        if (int((intended & exclusion).sum()) != pair["post_pathology_removed_voxels"]
                or int((requested & ~post_fov).sum()) != pair["post_fov_loss_voxels"]
                or int((requested & post_fov & ~post_raw).sum()) != pair["post_support_loss_after_fov_voxels"]
                or int((requested & ~post_raw).sum()) != pair["post_support_marginal_loss_voxels"]
                or fraction != pair["unavailable_fraction_of_requested"] or lost != pair["lost_fraction_of_pre_intended"]
                or status != pair["status"] or pair["condition_type"] != "POST_INFORMED_EVALUATION_ONLY"):
            raise ValueError("Paired ROI losses/coverage decision differ")
        checks += 10
    return {"status": "PASS", "checks": checks, "source": "SAVED_NIFTI_READBACK",
            "clinical_alignment": "NOT_VALIDATED"}
