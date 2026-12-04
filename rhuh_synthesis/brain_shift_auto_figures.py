"""Saved-result figures for the automatic diagnostic; no fitting or scoring."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from matplotlib.figure import Figure

from .manifest import file_sha256, write_once_json


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def render_automatic_review(*, run_root, parent_root, native_root, figure_subdir="figures"):
    """Create new figures from completed immutable units and explicit sources."""
    root, parent, native = map(Path, (run_root, parent_root, native_root))
    if Path(figure_subdir).name != figure_subdir:
        raise ValueError("Figure directory must be a single child name")
    destination = root / figure_subdir
    destination.mkdir(parents=True, exist_ok=False)
    report = _read(root / "automatic_report.json")
    files = {}

    def save(fig, name):
        path = destination / name
        fig.savefig(path, dpi=140, facecolor="white")
        files[path.relative_to(root).as_posix()] = file_sha256(path)

    names = ["t1ce_ncc7", "t1ce_descriptor7", "t1ce_ncc11", "t1ce_ncc15", "t1_ncc7", "t1_descriptor7"]
    units = {name: _read(root / "automatic_units" / f"{name}.json") for name in names}
    fig = Figure(figsize=(14, 10), constrained_layout=True)
    axes = fig.subplots(2, 2)
    x = np.arange(len(names))
    for offset, region, color in ((-.18, "near", "#d36b27"), (.18, "far", "#24749b")):
        counts = [units[n]["record"]["counts"][region] for n in names]
        heights = [c["accepted"] / c["attempted"] if c["attempted"] else 0 for c in counts]
        axes[0, 0].bar(x + offset, heights, width=.36, label=region, color=color)
        for a, h, c in zip(x + offset, heights, counts, strict=True):
            axes[0, 0].text(a, h + .015, f"{c['accepted']}/{c['attempted']}", ha="center", fontsize=8)
    axes[0, 0].set_xticks(x, [n.replace("t1ce_", "CE ").replace("t1_", "T1 ") for n in names], rotation=25)
    axes[0, 0].set_ylim(0, 1.05)
    axes[0, 0].set_ylabel("Accepted / attempted")
    axes[0, 0].set_title("Coverage: rejection is not zero motion")
    axes[0, 0].legend()
    for i, name in enumerate(names[:2]):
        groups = units[name]["analysis"]["hemispheres"]["groups"]
        for j, region in enumerate(("near", "far_heldout")):
            item = groups[region]["left"]["rigid"]
            axes[0, 1].scatter(i * 3 + j, item["median_mm"], marker="o", color="#24749b", s=50)
            axes[0, 1].scatter(i * 3 + j, item["p90_mm"], marker="^", color="#d36b27", s=50)
            axes[0, 1].text(i * 3 + j, item["p90_mm"] + .15, f"n={item['n']}", ha="center", fontsize=9)
    axes[0, 1].set_xticks([0, 1, 3, 4], ["NCC near", "NCC far holdout", "Descriptor near", "Descriptor far holdout"], rotation=20)
    axes[0, 1].set_ylabel("Residual mm; circle=median, triangle=P90")
    axes[0, 1].set_title("Surgery-side proxy; different accepted subsets")
    a = {tuple(r["p_zyx"]): r for r in units[names[0]]["analysis"]["rows"] if r["region"] == "near"}
    b = {tuple(r["p_zyx"]): r for r in units[names[1]]["analysis"]["rows"] if r["region"] == "near"}
    for hemisphere, color in (("left", "#d36b27"), ("right", "#24749b")):
        keys = [k for k in sorted(a.keys() & b.keys()) if a[k]["hemisphere"] == hemisphere]
        axes[1, 0].scatter([a[k]["rigid_residual_norm_mm"] for k in keys],
                           [b[k]["rigid_residual_norm_mm"] for k in keys], color=color,
                           label=f"{hemisphere}, n={len(keys)}")
    axes[1, 0].plot([0, 7], [0, 7], color="gray", linestyle="--")
    axes[1, 0].set(xlabel="NCC residual mm", ylabel="Descriptor residual mm",
                   title="Same accepted near anchors; no biological ground truth")
    axes[1, 0].legend()
    bands = list(units[names[0]]["distance_coverage"])
    for i, name in enumerate(names[:2]):
        value = units[name]["distance_coverage"]
        axes[1, 1].bar(np.arange(len(bands)) + (i - .5) * .35,
                       [value[k]["accepted"] for k in bands], width=.35, label=name)
    axes[1, 1].set_xticks(np.arange(len(bands)), bands, rotation=15)
    axes[1, 1].set_ylabel("Accepted correspondences")
    axes[1, 1].set_title("Distance from preoperative core; raw attempted counts in JSON")
    axes[1, 1].legend()
    fig.suptitle("T12 automatic evidence | 1 patient | integer-voxel matches | T1 cross-check insufficient", fontsize=14)
    save(fig, "automatic_summary.png")

    pre_path = parent / "source_in_frame/pre_t1ce.nii.gz"
    post_path = parent / "source_in_frame/post_t1ce.nii.gz"
    pre = nib.load(pre_path).get_fdata(dtype=np.float32).transpose(2, 1, 0)
    post = nib.load(post_path).get_fdata(dtype=np.float32).transpose(2, 1, 0)
    fg_paths = [parent / "source_in_frame" / f"{role}_foreground.nii.gz" for role in ("pre", "post")]
    foregrounds = [nib.load(path).get_fdata().transpose(2, 1, 0) > 0 for path in fg_paths]
    windows = {}
    levels = [72, 80, 88]
    fig = Figure(figsize=(12, 8), constrained_layout=True)
    axes = fig.subplots(2, 3)
    for row, (name, image) in enumerate((("real pre-op", pre), ("registered real post-op", post))):
        # Distributed raw images have a nonzero negative background. A !=0
        # window wrongly includes it and saturates brain; use saved support.
        values = image[foregrounds[row]]
        median = float(np.median(values))
        mad = 1.4826 * float(np.median(np.abs(values - median)))
        low, high = median - 3 * mad, median + 3 * mad
        windows[name] = {"low": low, "high": high, "method": "source foreground median +/-3 robust MAD"}
        for col, z in enumerate(levels):
            axes[row, col].imshow(image[z, :, ::-1], origin="lower", cmap="gray", vmin=low, vmax=high)
            axes[row, col].set_title(f"{name} | axial index {z}")
            axes[row, col].set_axis_off()
    fig.suptitle("T12 raw intensities in historical frame | foreground median +/-3 MAD display\n"
                 "R screen-left; fixed levels; no synthetic MRI or cavity label", fontsize=13)
    save(fig, "processed_real_context.png")

    native_pre_path = native / "pre_native_common.nii.gz"
    native_post_path = native / "post_registered_native_common.nii.gz"
    native_pre = nib.load(native_pre_path).get_fdata(dtype=np.float32).transpose(2, 1, 0)
    native_post = nib.load(native_post_path).get_fdata(dtype=np.float32).transpose(2, 1, 0)
    support = nib.load(native / "pre_head_support_native_common.nii.gz").get_fdata().transpose(2, 1, 0) > 0
    occupied = np.flatnonzero(support.any(axis=(1, 2)))
    native_levels = np.rint(np.linspace(occupied[0] + .25 * np.ptp(occupied),
                                       occupied[0] + .85 * np.ptp(occupied), 8)).astype(int)
    fig = Figure(figsize=(18, 5.6), constrained_layout=True)
    axes = fig.subplots(2, 8)
    for row, (name, image) in enumerate((("pre", native_pre), ("post rigid", native_post))):
        low, high = np.percentile(image[image > 0], (1, 99))
        for col, z in enumerate(native_levels):
            axes[row, col].imshow(image[z, :, ::-1], origin="lower", cmap="gray", vmin=low, vmax=high)
            axes[row, col].set_title(f"{name} | z-index {z}", fontsize=9)
            axes[row, col].set_axis_off()
    fig.suptitle("Native 3D contrast candidates | 2 mm pre-reference | R screen-left\n"
                 "New whole-head rigid; exact distributed-source lineage unresolved; optimizer hit iteration cap", fontsize=12)
    save(fig, "native_axial_sweep.png")
    provenance = {"files": files, "source_hashes": {str(p): file_sha256(p) for p in (
        root / "automatic_report.json", pre_path, post_path, *fg_paths, native_pre_path, native_post_path)},
        "processed_display_windows": windows,
        "figure_module_sha256": file_sha256(__file__), "status": report["status"],
        "notes": "Saved-result visualization only; no new fitting or inferred tissue labels"}
    write_once_json(destination / "figures.json", provenance)
    return provenance
