"""Matched physical-plane QC from immutable support outputs; no fitting.

Arrays remain XYZ in their own source grids. Plane points are explicit RAS mm
in the PRE frame. The saved pull maps those points to POST source RAS once.
This is retrospective visualization, not anatomical landmark detection.
"""
import argparse
import csv
import html
import importlib.metadata
import io
import itertools
import json
import platform
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from .brain_support_sources import file_sha256

DEFAULT_CONFIG = "configs/experiments/EXP-2026-014-A1-MATCHED-PLANES.json"
VIEWS = {"axial": (2, 0, 1), "coronal": (1, 0, 2), "sagittal": (0, 1, 2)}
COLOURS = {1: "#24cfff", 2: "#ffbc35", 3: "#ff49db"}


def _matrix(value):
    matrix = np.asarray(value, float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
            or abs(np.linalg.det(matrix[:3, :3])) < 1e-10):
        raise ValueError("Invalid homogeneous physical affine/pull")
    return matrix


def _geometry(image):
    if len(image.shape) != 3 or min(image.shape) < 2:
        raise ValueError("MRI must have three XYZ axes of at least two voxels")
    affine = _matrix(image.affine)
    if image.header.get_xyzt_units()[0] != "mm":
        raise ValueError("Explicit mm units are required")
    qform, qcode = image.get_qform(coded=True)
    sform, scode = image.get_sform(coded=True)
    if qcode and scode and not np.allclose(qform, sform, rtol=0, atol=1e-4):
        raise ValueError("Conflicting qform/sform geometry")
    return affine


def _binary(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or not np.isin(array, (0, 1)).all():
        raise ValueError(name + " must be binary on the MRI XYZ grid")
    return array.astype(bool, copy=False)


def make_plane_grid(bounds_ras, centre_ras, view, *, spacing_mm=1., offset_mm=0.):
    """Explicit orthogonal plane; radiological R screen-left, equal mm scale."""
    bounds, centre = np.asarray(bounds_ras, float), np.asarray(centre_ras, float)
    if (view not in VIEWS or bounds.shape != (2, 3) or centre.shape != (3,)
            or not np.isfinite(bounds).all() or not np.isfinite(centre).all()
            or np.any(bounds[1] <= bounds[0]) or not np.isfinite(spacing_mm)
            or spacing_mm <= 0 or not np.isfinite(offset_mm)):
        raise ValueError("Invalid physical plane definition")
    normal, horizontal, vertical = VIEWS[view]
    axes = []
    for index in (horizontal, vertical):
        count = int(np.ceil((bounds[1, index]-bounds[0, index])/spacing_mm)) + 1
        if count > 2048:
            raise ValueError("Display plane exceeds bounded 2048-pixel axis")
        axes.append(bounds[0, index] + np.arange(count)*spacing_mm)
    if horizontal == 0:
        axes[0] = axes[0][::-1]
    h, v = np.meshgrid(*axes, indexing="xy")
    points = np.empty(h.shape + (3,), float)
    points[..., horizontal], points[..., vertical] = h, v
    points[..., normal] = centre[normal] + offset_mm
    direction = -1 if horizontal == 0 else 1
    extent = [axes[0][0]-direction*spacing_mm/2, axes[0][-1]+direction*spacing_mm/2,
              axes[1][0]-spacing_mm/2, axes[1][-1]+spacing_mm/2]
    return {"points_ras": points, "extent_mm": extent, "normal_axis": normal,
            "horizontal_axis": horizontal, "vertical_axis": vertical,
            "coordinate_mm": float(centre[normal]+offset_mm), "spacing_mm": float(spacing_mm)}


def sample_plane(image, label, exclusion, fov, support, grid, *, pull_ras=None):
    """Sample a common world plane through one own-grid MRI and its masks.

    Raw support is not FOV: zero-valued cavity/tissue remains observable.
    Conservative linear FOV prevents missing-source interpolation from being
    rendered as a valid dark cavity. No output is used as training geometry.
    """
    affine = _geometry(image)
    values = image.get_fdata(dtype=np.float32)
    labels = np.asarray(label)
    if labels.shape != image.shape or not np.isin(labels, (0, 1, 2, 3)).all():
        raise ValueError("Label must contain integer IDs0/1/2/3 on the MRI grid")
    masks = {name: _binary(data, image.shape, name) for name, data in
             (("exclusion", exclusion), ("fov", fov), ("support", support))}
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite MRI")
    points = np.asarray(grid["points_ras"], float)
    if points.ndim != 3 or points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError("Invalid RAS plane points")
    pull = np.eye(4) if pull_ras is None else _matrix(pull_ras)
    mapping = np.linalg.inv(affine) @ pull
    coords = nib.affines.apply_affine(mapping, points).transpose(2, 0, 1)
    upper = np.asarray(image.shape)[:, None, None]-1
    # Tolerate inverse-matrix roundoff only at exact source-centre boundaries.
    inside = np.all((coords >= -1e-6) & (coords <= upper+1e-6), axis=0)
    coordinates = np.clip(coords, 0., upper)

    def take(array, order):
        return ndimage.map_coordinates(np.asarray(array, np.float32), coordinates,
                                       order=order, mode="constant", cval=0., prefilter=False)

    valid = inside & (take(masks["fov"], 1) >= .999999)
    sampled = take(values, 1)
    sampled[~valid] = np.nan
    result = {"image": sampled, "label": np.where(valid, take(labels, 0), 0).astype(np.uint8),
              "valid": valid}
    for name in ("exclusion", "support"):
        result[name] = valid & (take(masks[name], 0) > .5)
    return result


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = ((json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False)+"\n")
            .encode("utf-8") if not isinstance(value, str) else value.encode("utf-8"))
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError("Immutable derived output differs; choose a new RUN_TAG: " + path.name)
    else:
        with path.open("xb") as stream:
            stream.write(data)


def _verify(folder, files):
    root = Path(folder).resolve()
    for name, digest in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_sha256(path) != digest:
            raise ValueError("Missing/changed bound source artifact: " + name)


def load_saved_case(source_run, alias, source_identity, identity_hash):
    """Use saved reference volumes only; never access original/raw inputs."""
    folder = Path(source_run) / "cases" / alias
    record = _read(folder / "record.json")
    if record.get("identity_sha256") != identity_hash or record.get("case") != alias:
        raise ValueError("Source case identity differs")
    if record.get("status") != "SUPPORT_REVIEW_REQUIRED":
        raise ValueError("Source case was not completed: " + str(record.get("status")))
    _verify(folder, record["files"])
    mode = source_identity["source_mode"]
    pair = record.get("paired_roi", {})
    if "pull_ras" not in pair:
        return {"status": "NOT_AVAILABLE", "reason": "No recorded accepted PRE-to-POST pull"}
    if pair.get("mapping") != "current_PRE_RAS_to_current_POST_RAS_pull":
        raise ValueError("Unknown paired transform direction")
    pull = _matrix(pair["pull_ras"])
    if mode == "export" and not np.allclose(pull, np.eye(4), rtol=0, atol=1e-8):
        raise ValueError("Export is already in PRE frame; refusing a second POST transform")
    if mode not in ("export", "original"):
        raise ValueError("Unknown source mode")
    visits = {}
    for role in ("pre", "post"):
        def load(name, role=role):
            key = role + "_" + name + ".nii.gz"
            if key not in record["files"]:
                raise ValueError("Unbound source volume: " + key)
            item = nib.load(folder / key)
            _geometry(item)
            return item

        image = load("reference_mri")
        role_record = record["visits"][role]
        if (list(image.shape) != role_record["shape_xyz"] or not np.allclose(
                image.affine, role_record["affine_xyz_to_ras_mm"], rtol=0, atol=1e-4)):
            raise ValueError("Saved reference geometry differs from its record")
        visit = {"image": image, "pull_ras": np.eye(4) if role == "pre" else pull}
        for key, name in (("label", "known_pathology"), ("exclusion", "exclusion_10mm"),
                          ("fov", "source_fov"), ("support", "raw_support")):
            item = load(name)
            if item.shape != image.shape or not np.allclose(item.affine, image.affine, rtol=0, atol=1e-5):
                raise ValueError("Label/mask geometry differs from MRI: " + name)
            visit[key] = np.asarray(item.dataobj)
        visits[role] = visit
    if mode == "export" and (visits["post"]["image"].shape != visits["pre"]["image"].shape
            or not np.allclose(visits["post"]["image"].affine, visits["pre"]["image"].affine,
                               rtol=0, atol=1e-5)):
        raise ValueError("Export PRE/POST do not share the recorded frame")
    return {"status": "READY", "visits": visits, "source_case_sha256": file_sha256(folder / "record.json"),
            "source_mode": mode}


def _centres_and_bounds(pre, config):
    image = pre["image"]
    _geometry(image)
    core = np.isin(pre["label"], config["core_ids"])
    support = _binary(pre["support"], image.shape, "PRE support")
    points = np.argwhere(core if core.any() else support)
    if not len(points):
        raise ValueError("No PRE core or support for display centre")
    centre = nib.affines.apply_affine(image.affine, points.mean(axis=0))
    corners = list(itertools.product(*[(0, n-1) for n in image.shape]))
    world = nib.affines.apply_affine(image.affine, corners)
    return centre, np.array([world.min(0), world.max(0)]), "PRE_CORE_IDS_1_3" if core.any() else "PRE_SUPPORT_EMPTY_CORE_FALLBACK"


def _window(visit, config):
    values = visit["image"].get_fdata(dtype=np.float32)
    support = _binary(visit["support"], values.shape, "source support")
    fov = _binary(visit["fov"], values.shape, "source FOV")
    selected = values[support & fov & np.isfinite(values)]
    if not len(selected):
        raise ValueError("Empty supported finite display window")
    low, high = np.percentile(selected, config["window_percentiles"])
    if high <= low:
        raise ValueError("No MRI display window spread")
    return [float(low), float(high)]


def render_matched(folder, alias, loaded, config):
    """Clean and contour views at identical physical planes and extents."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    folder = Path(folder)
    paths = [folder / "matched_mri.png", folder / "matched_labels.png"]
    if any(path.exists() for path in paths):
        raise FileExistsError("Partial derived case exists; preserve it and choose a new RUN_TAG")
    visits = loaded["visits"]
    centre, bounds, centre_source = _centres_and_bounds(visits["pre"], config)
    windows = {role: _window(visit, config) for role, visit in visits.items()}
    rows = len(config["offsets_mm"])*2
    figures = [plt.subplots(rows, 3, figsize=(12, rows*3.3)) for _ in paths]
    metadata = []
    try:
        for level, offset in enumerate(config["offsets_mm"]):
            for col, view in enumerate(VIEWS):
                grid = make_plane_grid(bounds, centre, view, spacing_mm=config["spacing_mm"], offset_mm=offset)
                plane_record = {k: v for k, v in grid.items() if k != "points_ras"}
                plane_record.update(view=view, offset_mm=offset, coverage={})
                for index, role in enumerate(("pre", "post")):
                    sample = sample_plane(**visits[role], grid=grid)
                    valid = sample["valid"]
                    plane_record["coverage"][role] = {"valid_pixels": int(valid.sum()),
                        "total_pixels": int(valid.size), "valid_fraction": float(valid.mean()),
                        "status": "NO_SOURCE_FOV" if not valid.any() else "AVAILABLE"}
                    low, high = windows[role]
                    shown = np.clip((sample["image"]-low)/(high-low), 0, 1)
                    title = (f"{role.upper()} | {view} | {'XYZ'[grid['normal_axis']]}={grid['coordinate_mm']:.2f} mm\n"
                             f"offset {offset:+g} mm | source FOV {valid.mean():.1%}")
                    for overlay, (_fig, axes) in enumerate(figures):
                        axis = axes[2*level+index, col]
                        axis.set_facecolor("#808080")
                        axis.imshow(np.ma.masked_invalid(shown), cmap="gray", origin="lower", vmin=0, vmax=1,
                                    extent=grid["extent_mm"], aspect="equal", interpolation="nearest")
                        if overlay:
                            for label_id in config["label_ids"]:
                                mask = sample["label"] == label_id
                                if mask.any() and not mask.all():
                                    axis.contour(np.ma.masked_where(~valid, mask), levels=[.5],
                                                 colors=[COLOURS[label_id]], linewidths=.8, corner_mask=False,
                                                 origin="lower", extent=grid["extent_mm"])
                            mask = sample["exclusion"]
                            if mask.any() and not mask.all():
                                axis.contour(np.ma.masked_where(~valid, mask), levels=[.5],
                                             colors=["#69ff73"], linewidths=.8, corner_mask=False,
                                             linestyles="dashed", origin="lower", extent=grid["extent_mm"])
                        h, v = grid["horizontal_axis"], grid["vertical_axis"]
                        # Contours must not autoscale beyond the exact shared world extent.
                        axis.set_xlim(grid["extent_mm"][:2])
                        axis.set_ylim(grid["extent_mm"][2:])
                        axis.set_xlabel(f"{'XYZ'[h]} (RAS mm)", fontsize=7)
                        axis.set_ylabel(f"{'XYZ'[v]} (RAS mm)", fontsize=7)
                        axis.tick_params(labelsize=6)
                        axis.set_title(title, fontsize=8)
                metadata.append(plane_record)
        for overlay, ((fig, _axes), path) in enumerate(zip(figures, paths, strict=True)):
            height = float(fig.get_figheight())
            fig.subplots_adjust(top=1.-1./height, bottom=.7/height, hspace=.48, wspace=.18)
            kind = "ORIGINAL ID contours + dashed 10mm exclusion" if overlay else "MRI without contours"
            fig.suptitle(f"{alias} | {kind} | R screen-left axial/coronal\n"
                         "Same physical planes; anatomical correspondence UNVERIFIED | gray = missing source FOV",
                         fontsize=10, y=1.-.1/height)
            if overlay:
                handles = [Line2D([0], [0], color=COLOURS[k], label=f"Original ID{k}") for k in config["label_ids"]]
                handles.append(Line2D([0], [0], color="#69ff73", linestyle="--", label="3D exclusion +10mm (not cavity truth)"))
                fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8)
            fig.savefig(path, dpi=110)
    finally:
        for fig, _axes in figures:
            plt.close(fig)
    return {"centre_ras_mm": centre.tolist(), "centre_source": centre_source,
            "bounds_ras_mm": bounds.tolist(), "planes": metadata, "windows_p1_p99": windows,
            "sources": {role: {"shape_xyz": list(visit["image"].shape),
                "affine_xyz_to_ras_mm": visit["image"].affine.tolist(),
                "pre_ras_to_source_ras_pull": np.asarray(visit["pull_ras"]).tolist()}
                for role, visit in visits.items()},
            "interpolation": {"mri": "LINEAR", "labels_exclusion": "NEAREST", "fov": "CONSERVATIVE_LINEAR"},
            "files": {p.name: file_sha256(p) for p in paths}}


def _code(repo):
    names = [Path(__file__), repo / "rhuh_synthesis/brain_support_sources.py",
             repo / "requirements-support-roi.txt"]
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True,
                                      stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        sha = "UNAVAILABLE"
    return {"git_sha": sha, "files": {str(p.relative_to(repo)).replace("\\", "/"): file_sha256(p) for p in names}}


def _report(output, identity_hash, records):
    rows = [{"case": alias, "status": r["status"], "reason": r.get("reason", ""),
             "centre_source": r.get("centre_source", "NA"), "source_mode": r.get("source_mode", "NA")}
            for alias, r in records.items()]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    _write(output / "summary.csv", buffer.getvalue())
    sections = []
    for alias, record in records.items():
        paths = [f"cases/{alias}/{name}" for name in ("matched_mri.png", "matched_labels.png")
                 if name in record.get("files", {})]
        images = "".join(f'<a href="{p}"><img src="{p}" loading="lazy" width="98%"></a>' for p in paths)
        sections.append(f"<h2>{alias}: {html.escape(record['status'])}</h2><p>{html.escape(record.get('reason',''))}</p>{images}")
    _write(output / "gallery.html", '<!doctype html><meta charset="utf-8"><title>Matched physical planes</title>'
        '<style>body{max-width:1300px;margin:auto;font:17px sans-serif}img{margin:15px 0}</style>'
        '<h1>Matched PRE-frame RAS planes</h1><p>Same coordinates do not establish homologous tissue. '
        'Gray = missing FOV; dashed green = known-pathology exclusion, not cavity truth.</p>' + "".join(sections))
    completed = sum(r["status"] == "MATCHED_PLANES_REVIEW_REQUIRED" for r in records.values())
    _write(output / "REPORT_vi.md", "# So sánh trên cùng mặt phẳng vật lý\n\n"
        f"Xuất hình {completed}/{len(records)} ca; đây là hoàn tất kỹ thuật, chưa xác nhận đúng giải phẫu.\n\n"
        "Mỗi cặp PRE/POST dùng cùng mặt phẳng RAS-mm và tỷ lệ. Mỗi mức thay đổi tọa độ pháp tuyến "
        "-10/0/+10 mm quanh tâm core PRE; ba hướng không nhất thiết giao cùng một điểm khi offset khác 0. "
        "MRI giữ cửa sổ riêng từng lần chụp, cố định qua các mặt phẳng.\n\n"
        "Xem matched_mri.png trước, rồi matched_labels.png: đường liền là từng ID nhãn gốc, nét đứt xanh "
        "là vùng loại trừ 3D 10 mm. Vùng xám thiếu FOV không phải khoang mổ. Không có nhãn cavity đầy đủ "
        "được xác nhận. PRE/POST đã ở frame PRE trong export; không register lần hai.\n\n"
        "Chưa lấy mốc giải phẫu, đo dịch chuyển hay kết luận brain shift. Nếu còn lệch nhãn, cần kiểm tra "
        "nguồn và căn chỉnh bằng mô còn tương ứng. Không ép tâm u PRE trùng tâm khoang POST.\n")
    report = {"identity_sha256": identity_hash, "planned": len(records), "completed": completed,
              "cases": records, "decision": "REVIEW_REQUIRED_NO_CLINICAL_PROMOTION",
              "landmarks": "NOT_EXTRACTED", "displacement_mm": "NOT_MEASURED",
              "clinical_validation": "NOT_PERFORMED", "confidence_intervals": "NOT_APPLICABLE_DISPLAY_QC"}
    _write(output / "report.json", report)
    return report


def run_review(source_run, output_dir, config_path=None):
    """Immutable derived run, preserving source bytes and every attempted case."""
    source, output = Path(source_run).resolve(), Path(output_dir).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Derived output must be separate from the source run")
    repo = Path(__file__).resolve().parents[1]
    config = _read(config_path or repo / DEFAULT_CONFIG)
    if (config["label_ids"] != [1, 2, 3] or config["core_ids"] != [1, 3]
            or config["exclusion_margin_mm"] != 10. or not config["cases"]
            or len(set(config["cases"])) != len(config["cases"])
            or not config["offsets_mm"] or len(config["offsets_mm"]) > 5):
        raise ValueError("Unsupported matched-plane config")
    source_identity = _read(source / "identity_private.json")
    source_hash = file_sha256(source / "identity_private.json")
    case_hashes = {}
    for alias in config["cases"]:
        if (alias not in source_identity["config"]["cases"] or not alias.isalnum()
                or alias not in source_identity["preflight"]["aliases"]):
            raise ValueError("Requested alias is outside the bound source cohort")
        path = source / "cases" / alias / "record.json"
        case_hashes[alias] = file_sha256(path) if path.is_file() else None
    code = _code(repo)
    context = output / "notebook_run.json"
    if context.exists():
        notebook = _read(context)
        if notebook.get("git_commit") != code["git_sha"] or notebook.get("source_mode") != source_identity["source_mode"]:
            raise ValueError("Derived notebook context differs from code/source mode")
    identity = {"schema": 1, "config": config, "source_identity_sha256": source_hash,
        "source_case_records_sha256": case_hashes, "source_mode": source_identity["source_mode"], "code": code,
        "packages": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "nibabel", "matplotlib")},
        "python": platform.python_version(), "purpose": "POST_INFORMED_DISPLAY_QC_ONLY"}
    output.mkdir(parents=True, exist_ok=True)
    target = output / "identity_private.json"
    if not target.exists() and any(p.name != "notebook_run.json" for p in output.iterdir()):
        raise FileExistsError("Nonempty derived run without identity; choose a new RUN_TAG")
    _write(target, identity)
    identity_hash = file_sha256(target)
    records = {}
    for alias in config["cases"]:
        folder = output / "cases" / alias
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "record.json"
        if path.exists():
            record = _read(path)
            if record["identity_sha256"] != identity_hash:
                raise ValueError("Derived case identity differs")
            _verify(folder, record.get("files", {}))
            # Source bytes must remain intact even when resuming saved figures.
            source_record = source / "cases" / alias / "record.json"
            if source_record.exists():
                _verify(source_record.parent, _read(source_record).get("files", {}))
        else:
            record = {"case": alias, "identity_sha256": identity_hash, "files": {}}
            try:
                loaded = load_saved_case(source, alias, source_identity, source_hash)
                if loaded["status"] != "READY":
                    record.update(status=loaded["status"], reason=loaded["reason"])
                else:
                    record.update(render_matched(folder, alias, loaded, config),
                                  status="MATCHED_PLANES_REVIEW_REQUIRED", source_mode=loaded["source_mode"],
                                  source_case_sha256=loaded["source_case_sha256"])
            except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
                record.update(status="FAILED", reason=f"{type(exc).__name__}: {exc}")
            _write(path, record)
        records[alias] = record
        print(f"{alias}: {record['status']}" + (": " + record["reason"] if record.get("reason") else ""), flush=True)
    report = _report(output, identity_hash, records)
    print(f"Matched physical-plane figures: {report['completed']}/{report['planned']}; {output}", flush=True)
    if report["completed"] != report["planned"]:
        raise RuntimeError("Incomplete matched-plane review; see every named case in report.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config")
    args = parser.parse_args()
    run_review(args.source_run, args.output, args.config)


if __name__ == "__main__":
    main()
