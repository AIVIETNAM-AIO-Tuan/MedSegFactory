"""Saved parent outputs read on the CPU (D0a of EXP-2026-014-A1-GENERATOR-DIAGNOSTICS).

D0a runs before any model is loaded: no denoising, VAE or training. It asks how much the
saved I12 outputs (and the optional z-TV OFF/ON re-generations) changed the source inside F
where the initializer kept PRE (G), next to the PRE core and the fill ramp. PRE is the
reference, without POST validity. A change in G is a readout, not a violation: G is not a
region the scenario contract requires to stay unchanged.
"""
from pathlib import Path

import numpy as np

from . import generator_diagnostics_regions as GR
from . import text3d_review as R
from .working_grid import image_back

UNIT_FILES = ("generation.json", "geometry.json", "raw.npz", "composed.npz", "context.npz")
FAMILY_FILES = ("family.json", "family_geometry.npz")
_ARRAYS = {"raw.npz", "composed.npz", "context.npz"}


def unit_folder(alias, scenario, seed, variant=None):
    """Relative unit folder inside a parent run (``variant`` for the z-TV run)."""
    parts = ["generation", "I12", alias, scenario] + ([variant] if variant else []) + [f"seed{seed}"]
    return Path(*parts)


def load_unit(folder, family, row, *, source_sha256, command, seed):
    """``text3d_image_only_review._unit``'s binding checks, without the NIfTI readback.

    The NIfTI copies are not downloaded. The arrays they were written from are bound by the
    hashes in geometry.json, and generation.json must equal the completed report's row.
    Returns full-frame ``image`` (composed), ``raw_image`` (NaN outside U), ``validity`` and
    the raw crop grid.
    """
    folder = Path(folder)
    meta, geometry = R._read(folder / "generation.json"), R._read(folder / "geometry.json")
    if (meta != row or meta.get("status") != "COMPLETE" or meta.get("arm") != "I12"
            or meta.get("source_npz_sha256") != source_sha256 or meta.get("family_sha256") != family.sha256()
            or meta.get("command") != command or ("seed" in meta and meta["seed"] != seed)):
        raise ValueError("Parent unit command/source/family/report binding differs")
    if (geometry.get("array_axes") != "ZYX" or geometry.get("envelope_sha256") != family.sha256()
            or geometry.get("frame_shape_zyx") != list(family.core.shape)
            or geometry.get("slab_start") != family.start or geometry.get("slab_count") != family.slices
            or not np.array_equal(geometry["frame_affine_xyz_to_ras"], family.frame_affine)):
        raise ValueError("Parent unit frame/slab differs from the reconstructed PRE family")
    crop = family.crop
    mapping = np.diag([crop["pixel_mm"], crop["pixel_mm"], 1., 1.])
    mapping[:3, 3] = [crop["axes"][1]["start"] + .5 * crop["pixel_mm"] - .5,
                      crop["axes"][0]["start"] + .5 * crop["pixel_mm"] - .5, family.start]
    if not np.allclose(geometry["raw_grid_affine_xyz_to_ras"], family.frame_affine @ mapping, rtol=0, atol=1e-8):
        raise ValueError("Parent raw-grid affine differs from crop/slab")
    files = geometry.get("files", {})
    if set(files) != _ARRAYS:
        raise ValueError("Parent unit array hashes are incomplete")
    for name, digest in files.items():
        if R._sha(folder / name) != digest:
            raise ValueError("Parent unit array hash differs: " + name)
    with np.load(folder / "context.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["source"], family.source):
            raise ValueError("Parent saved initializer differs from the PRE-only family source")
    with np.load(folder / "raw.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"images"}:
            raise ValueError("Parent raw must hold MRI images only")
        raw_grid = archive["images"].copy()
    with np.load(folder / "composed.npz", allow_pickle=False) as archive:
        if set(archive.files) != {"image", "validity"}:
            raise ValueError("Parent composed must hold MRI and validity only")
        image, valid = archive["image"].copy(), archive["validity"].copy()
    shape = (family.slices, *family.core.shape[1:])
    if (raw_grid.dtype.kind != "f" or raw_grid.shape != (family.slices, crop["out_px"], crop["out_px"])
            or not np.isfinite(raw_grid).all() or image.shape != shape or valid.shape != shape
            or not np.isfinite(image).all() or not np.array_equal(valid.astype(bool), family.coverage[family.zs])):
        raise ValueError("Parent raw/composed shape/finite/U contract differs")
    full, validity = family.source.copy(), np.zeros(family.core.shape, bool)
    full[family.zs], validity[family.zs] = image, valid.astype(bool)
    raw = np.full(family.core.shape, np.nan, np.float32)
    raw[family.zs] = image_back(raw_grid, crop, family.core.shape[1:])
    return {"image": full, "raw_image": raw, "raw_grid": raw_grid, "validity": validity,
            "sampling": meta.get("saved", {}).get("sampling", {}), "batch": meta.get("batch"),
            "inputs": meta.get("inputs"),
            "bindings": {"geometry_sha256": R._sha(folder / "geometry.json"),
                         "generation_sha256": R._sha(folder / "generation.json"), "arrays": files,
                         "nifti": "NOT_DOWNLOADED_ARRAYS_BOUND_BY_GEOMETRY_HASHES"}}


def check_family(folder, family, scenarios):
    """The saved family JSON/NPZ equal the reconstructed PRE-only family (image-only review rule)."""
    from .text3d_image_only_review import _family_checks

    return _family_checks(Path(folder), family, scenarios)


def d0a_rows(case, units):
    """Raw and composed parent outputs against PRE on every fixed slab region.

    ``units`` maps ``(source, scenario)`` to a loaded unit or an error string. The fill
    initializer is read the same way as a no-model reference (exactly PRE in G).
    """
    family, arrays = case.family, case.arrays
    zs = family.zs
    pre = arrays["pre_image"][zs]
    valid = (family.support & family.coverage)[zs]
    regions = case.slab_regions
    rows = GR.Comparison(family.source[zs], pre, valid, family.levels).read_all(
        regions, case=case.alias, source="fill_initializer", scenario="all", view="reference", reference="PRE")
    for (source, scenario), unit in units.items():
        if isinstance(unit, str):
            rows.append({"case": case.alias, "source": source, "scenario": scenario, "view": "both",
                         "reference": "PRE", "region": "all", "status": "NA", "na_reason": unit})
            continue
        for view, key in (("raw", "raw_image"), ("composed", "image")):
            image = unit[key][zs]
            comparison = GR.Comparison(image, pre, valid, family.levels)
            for row in comparison.read_all(regions, case=case.alias, source=source, scenario=scenario,
                                           view=view, reference="PRE"):
                row["intensity"] = GR.intensity(image, regions[row["region"]])
                rows.append(row)
    return rows


def codec_rows(case, frames):
    """D1's FV0 (VAE of the fill source, no UNet) read as D0a reads the parent: raw and composed vs PRE."""
    family = case.family
    zs = family.zs
    pre = case.arrays["pre_image"][zs]
    valid = (family.support & family.coverage)[zs]
    raw = frames["FV0"][zs]
    rows = []
    for view, image in (("raw", raw), ("composed", GR.compose_slab(raw, family))):
        comparison = GR.Comparison(image, pre, valid, family.levels)
        for row in comparison.read_all(case.slab_regions, case=case.alias, source="FV0_codec_D1", scenario="none",
                                       view=view, reference="PRE"):
            row["intensity"] = GR.intensity(image, case.slab_regions[row["region"]])
            rows.append(row)
    return rows


def replay_variability(case, units):
    """I12 parent vs z-TV OFF (same checkpoint, recipe and seed): the re-generation spread."""
    family = case.family
    zs = family.zs
    rows = []
    for scenario in case.scenarios:
        parent, off = units.get(("I12", scenario)), units.get(("TV_off", scenario))
        if not isinstance(parent, dict) or not isinstance(off, dict):
            rows.append({"case": case.alias, "scenario": scenario, "status": "NA",
                         "na_reason": "parent or z-TV OFF unit unavailable"})
            continue
        difference = np.abs(parent["raw_grid"].astype(np.float64) - off["raw_grid"])
        comparison = GR.Comparison(off["raw_image"][zs], parent["raw_image"][zs],
                                   family.coverage[zs], family.levels, texture=False)
        row = {"case": case.alias, "scenario": scenario, "status": "MEASURED",
               "raw_grid_max_abs": float(difference.max()), "raw_grid_mean_abs": float(difference.mean()),
               "same_batch": parent["batch"] == off["batch"], "batch_parent": parent["batch"],
               "batch_tv_off": off["batch"],
               "reading": "re-generation spread under the same recipe; not a model effect"}
        row["regions"] = {name: comparison.read(mask)["mae"] for name, mask in case.slab_regions.items()}
        rows.append(row)
    return rows
