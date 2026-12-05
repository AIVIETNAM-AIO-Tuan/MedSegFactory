"""Bounded TRAIN-only, point-anchored synthetic cavity geometry demonstration.

The POST points are oracle engineering assumptions. No clinical cavity truth,
surviving-tissue displacement, physical collapse or PRE-only predictor is fitted.
"""
import argparse
import base64
import csv
import io
from pathlib import Path

import nibabel as nib
import numpy as np

from .brain_support_matched import make_plane_grid, sample_plane
from .brain_support_pilot import read_json, verify_files, write_json
from .brain_support_sources import file_sha256, load_case_sources
from .centroid_geometry import (
    centroid_ras,
    displacement_parameters,
    intervention_masks,
    point_coverage,
    translate_template,
)
from .scaffold import fill_value, ramp
from .scaffold_conditioning import edit_field
from .scaffold_conditioning_io import write_checked_nifti

CONFIG = "configs/experiments/EXP-2026-014-A1-CENTROID-PILOT.json"


def geometry_gate(template, record, coverage, ret_coverage, pre_support, cfg):
    """Frozen engineering rules; no point is selected or removed by scores."""
    outside = float((template & ~pre_support).sum()/template.sum()) if template.any() else None
    full = record.get("unclipped_reference_voxels", int(template.sum()))
    total_clip = 1.-float((template & pre_support).sum())/full if full else None
    ratio = record["retained_volume_ratio"]
    issues = []
    if coverage["denominator"] < 6 or coverage["observable"] != coverage["denominator"]:
        issues.append("MISSING_CHECK_POINTS_OR_FOV")
    if coverage["coverage"] is None or coverage["coverage"] < cfg["point_coverage_min"]:
        issues.append("POINT_COVERAGE")
    if ret_coverage is not None and ret_coverage < cfg["ret_coverage_min"]:
        issues.append("RET_COVERAGE")
    if not template.any() or ratio is None or not cfg["retained_volume_range"][0] <= ratio <= cfg["retained_volume_range"][1]:
        issues.append("TEMPLATE_VOLUME_OR_FRAME_CLIP")
    if record["centroid_error_mm"] is None or record["centroid_error_mm"] > cfg["centroid_error_max_mm"]:
        issues.append("CENTROID_APPLICATION")
    if total_clip is None or total_clip > cfg["max_clip_fraction"]:
        issues.append("PRE_SUPPORT_CLIP")
    return {"pass": not issues, "problems": issues, "template_outside_pre_support_fraction": outside,
            "total_unavailable_template_fraction": total_clip,
            "clip_denominator": "unclipped rasterized template before frame and PRE support intersections",
            "claim": "SPARSE_POINT_ENGINEERING_ELIGIBILITY_ONLY"}


def _save(folder, name, data, affine, dtype=np.uint8):
    path = folder / (name+".nii.gz")
    return path.name, write_checked_nifti(path, np.asarray(data), affine, dtype)


def _display(folder, alias, arrays, anchor, arm_masks, margin, geometry):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    affine = arrays["frame_affine"]
    centre = np.asarray(anchor["centre_ras_mm"])
    core_xyz = np.argwhere(np.isin(arrays["pre_label"], (1, 3))).mean(0)[::-1]
    pre_centre = nib.affines.apply_affine(affine, core_xyz)
    half = np.maximum(np.abs(centre-pre_centre)/2+45., [45.,45.,35.])
    middle = (centre+pre_centre)/2
    bounds = np.array([middle-half, middle+half])
    grid_masks = {key: value.transpose(2,1,0) for key,value in arm_masks.items()}
    pre_image = nib.Nifti1Image(arrays["pre_image"].transpose(2,1,0), affine)
    post_image = nib.Nifti1Image(arrays["post_image"].transpose(2,1,0), affine)
    for image in (pre_image, post_image): image.header.set_xyzt_units("mm")
    zero = np.zeros(pre_image.shape, bool)
    ones = np.ones(pre_image.shape, bool)
    rows = (("PRE source; original core cyan", pre_image, "ZERO"),
            ("Real POST; no contour", post_image, None),
            ("Real POST; ZERO / PLUS synthetic C_ref", post_image, "COMPARE"),
            (f"Real POST; R+ {margin:g}mm; sparse check points", post_image, "REGION"))
    fig, axes = plt.subplots(4,3,figsize=(13,14))
    fig.subplots_adjust(top=.91,bottom=.07,hspace=.35,wspace=.18)
    for row,(title,image,kind) in enumerate(rows):
        for col,view in enumerate(("axial","coronal","sagittal")):
            grid = make_plane_grid(bounds,centre,view,spacing_mm=1.)
            fov = ones if row == 0 else arrays["post_support"].transpose(2,1,0)
            result = sample_plane(image,np.zeros(image.shape,np.uint8),zero,fov,ones,grid)
            axis=axes[row,col]
            axis.set_facecolor("#808080")
            axis.imshow(np.ma.masked_invalid(result["image"]),cmap="gray",origin="lower",
                        extent=grid["extent_mm"],vmin=0,vmax=1,aspect="equal")
            contour_keys = (("ZERO","cyan"),) if kind == "ZERO" else (("ZERO","cyan"),("PLUS","magenta")) if kind == "COMPARE" else (("R_PLUS","lime"),) if kind == "REGION" else ()
            for key,colour in contour_keys:
                sampled = sample_plane(image,np.zeros(image.shape,np.uint8),grid_masks[key],fov,ones,grid)["exclusion"]
                if sampled.any() and not sampled.all():
                    axis.contour(np.ma.masked_where(~result["valid"],sampled),levels=[.5],colors=[colour],
                                 origin="lower",extent=grid["extent_mm"],corner_mask=False,linewidths=.8)
            h,v,n=grid["horizontal_axis"],grid["vertical_axis"],grid["normal_axis"]
            if row == 3:
                # Projected points are marked hollow; this is not a same-slice label.
                points=np.asarray(anchor["check_points_ras_mm"])
                axis.scatter(points[:,h],points[:,v],facecolors="none",edgecolors="#ffbb33",s=35)
            axis.plot(centre[h],centre[v],"r+",ms=9)
            axis.set_xlim(grid["extent_mm"][:2]); axis.set_ylim(grid["extent_mm"][2:])
            axis.set_title(f"{title}\n{view} | {'XYZ'[n]}={grid['coordinate_mm']:.1f}mm",fontsize=8)
            axis.tick_params(labelsize=7)
    vector=geometry["delta_ras_mm"]
    fig.suptitle(f"{alias} | ORACLE engineering centroid translation | delta RAS {np.round(vector,2).tolist()} mm\n"
                 "C_ref_geom is synthetic; points/centre unreviewed; no surrounding-tissue collapse model",fontsize=11)
    fig.legend(handles=[Line2D([0],[0],color=c,label=n) for c,n in
        (("cyan","Original PRE core"),("magenta","Translated synthetic C_ref"),("lime","Intervention R+"),
         ("red","Assumed POST centre"),("#ffbb33","Projected positive-check points"))],loc="lower center",ncol=3,fontsize=8)
    path=folder/"geometry_comparison.png"
    fig.savefig(path,dpi=130);plt.close(fig)
    return {path.name:file_sha256(path)}


def run_pilot(dataset_root, output_dir, *, repo_root=None, config_path=None):
    repo=Path(repo_root or Path(__file__).resolve().parents[1])
    root,output=Path(dataset_root).resolve(),Path(output_dir).resolve()
    cfg=read_json(config_path or repo/CONFIG)
    points_path=root/cfg["point_file"]
    points=read_json(points_path)
    if points.get("units") != "RAS_mm_IN_RECORDED_PRE_FRAME" or points.get("purpose") != "ORACLE_ENGINEERING_POST_CENTRE":
        raise ValueError("Unknown engineering point coordinates/purpose")
    for alias in cfg["cases"]:
        item=points["cases"][alias]
        if file_sha256(root/item["source_clean_figure"]) != item["source_clean_figure_sha256"]:
            raise ValueError("Point annotation source figure changed")
    source=root/cfg["source_support_run"]
    identity_source=read_json(source/"identity_private.json")
    preflight=identity_source["preflight"]
    if cfg["cases"] != ["T03","T12"] or any(c not in preflight["aliases"] for c in cfg["cases"]):
        raise ValueError("Pilot cohort differs from the approved TRAIN aliases")
    identity={"config":cfg,"points_sha256":file_sha256(points_path),
        "source_identity_sha256":file_sha256(source/"identity_private.json"),
        "descriptive_weak_reference_sha256":{alias:file_sha256(root/cfg["old_weak_reference_run"]/(alias+".npz"))
            for alias in cfg["cases"] if (root/cfg["old_weak_reference_run"]/(alias+".npz")).is_file()},
        "code":{name:file_sha256(repo/"rhuh_synthesis"/name) for name in ("centroid_geometry.py","centroid_pilot.py")},
        "condition":"ORACLE_ENGINEERING_POST_CENTRE","full_cavity_truth":"UNAVAILABLE"}
    output.mkdir(parents=True,exist_ok=True)
    path=output/"identity_private.json"
    if not path.exists() and any(output.iterdir()):raise FileExistsError("Use a fresh pilot RUN_TAG")
    write_json(path,identity)
    id_hash=file_sha256(path)
    records={}
    for alias in cfg["cases"]:
        folder=output/"cases"/alias;folder.mkdir(parents=True,exist_ok=True)
        completed=folder/"record.json"
        if completed.exists():
            record=read_json(completed)
            if record["identity_sha256"] != id_hash:raise ValueError("Case identity differs")
            verify_files(folder,record);records[alias]=record;continue
        print(alias+": load frozen TRAIN source and point assumptions",flush=True)
        loaded=load_case_sources(preflight,alias)
        if loaded["source_mode"] != "export":
            raise ValueError("This pilot requires the already aligned export source")
        case=preflight["cases"][alias]
        with np.load(case["paths"]["npz"],allow_pickle=False) as archive:
            arrays={key:archive[key] for key in archive.files}
        affine=arrays["frame_affine"]
        spacing=np.linalg.norm(affine[:3,:3],axis=0)[::-1]
        core=np.isin(arrays["pre_label"],(1,3))
        anchor=points["cases"][alias]
        displacement=displacement_parameters(centroid_ras(core,affine),anchor["centre_ras_mm"])
        delta=np.asarray(displacement["delta_ras_mm"])
        masks={};arm_records={};ret=arrays["label"]==3
        weak_path=root/cfg["old_weak_reference_run"]/(alias+".npz")
        old_weak=None
        if weak_path.is_file():
            with np.load(weak_path,allow_pickle=False) as weak_file:old_weak=weak_file["p"]>=.5
            if old_weak.shape != core.shape:raise ValueError("Old weak reference frame differs")
        for name,shift,q in (("ZERO",delta*0,1.),("PLUS",delta,1.),("REVERSE",-delta,1.),("PLUS_Q065",delta,cfg["secondary_q"])):
            template,transform=translate_template(core,affine,shift,q=q)
            masks[name]=template
            record={"transform":transform,"margins":{}}
            for margin in cfg["margins_mm"]:
                geometric=intervention_masks(template,spacing,margin,cfg["ramp_mm"])
                region=geometric["R"]
                actual=region & arrays["pre_foreground"]
                coverage_raw=point_coverage(region,affine,anchor["check_points_ras_mm"],arrays["post_support"],cfg["point_tolerance_mm"])
                coverage_actual=point_coverage(actual,affine,anchor["check_points_ras_mm"],arrays["post_support"],cfg["point_tolerance_mm"])
                ret_cov=None if not ret.any() else float((ret & actual).sum()/ret.sum())
                gate=geometry_gate(template,transform,coverage_actual,ret_cov,arrays["pre_foreground"],cfg)
                record["margins"][str(margin)]={"point_coverage_raw":coverage_raw,"point_coverage_actual":coverage_actual,
                    "ret_coverage":ret_cov,"R_raw_ml":float(region.sum()*np.prod(spacing)/1000),
                    "R_actual_ml":float(actual.sum()*np.prod(spacing)/1000),"generation_gate":gate,
                    "old_weak_C_ref_coverage":None if old_weak is None or not old_weak.any() else float((old_weak & region).sum()/old_weak.sum())}
            arm_records[name]=record
        passing=[m for m in cfg["margins_mm"] if arm_records["PLUS"]["margins"][str(m)]["generation_gate"]["pass"]]
        selected=passing[0] if passing else None
        display_margin=selected or cfg["margins_mm"][-1]
        regions={name:intervention_masks(mask,spacing,display_margin,cfg["ramp_mm"])["R"] for name,mask in masks.items()}
        union=np.logical_or.reduce([regions[name] for name in ("ZERO","PLUS","REVERSE")])
        field,weight,_=edit_field(union,arrays["pre_foreground"],spacing,cfg["ramp_mm"])
        mu=fill_value(arrays["pre_image"],arrays["pre_foreground"])
        brain=float(np.median(arrays["pre_image"][arrays["pre_foreground"]]))
        fill=mu+cfg["initial_fill_f"]*(brain-mu)
        starts={}
        for name in ("ZERO","PLUS"):
            w=ramp(masks[name],spacing)
            starts[name]=((1-w)*arrays["pre_image"]+w*fill).astype(np.float32)
        files={}
        for name,mask in masks.items():
            key,digest=_save(folder,name+"_C_ref_geom",mask,affine);files[key]=digest
        for name in ("ZERO","PLUS","REVERSE"):
            key,digest=_save(folder,name+"_R",regions[name],affine);files[key]=digest
        key,digest=_save(folder,"common_F",field,affine);files[key]=digest
        for name,start in starts.items():
            key,digest=_save(folder,name+"_start",start,affine,np.float32);files[key]=digest
        generation=dict(arrays,commonF=field,commonweight=weight)
        for name in ("ZERO","PLUS"):
            generation[name+"_core"]=masks[name]
            generation[name+"_R"]=regions[name] & arrays["pre_foreground"]
            generation[name+"_start"]=starts[name]
        gen_path=folder/"generation_inputs.npz"
        if gen_path.exists():raise FileExistsError("Partial generation input exists; new RUN_TAG required")
        np.savez_compressed(gen_path,**generation)
        files[gen_path.name]=file_sha256(gen_path)
        files.update(_display(folder,alias,arrays,anchor,dict(masks,R_PLUS=regions["PLUS"]),display_margin,displacement))
        record={"case":alias,"identity_sha256":id_hash,"condition":"ORACLE_ENGINEERING_POST_CENTRE",
            "displacement":displacement,"anchor":anchor,"arms":arm_records,"selected_margin_mm":selected,
            "display_margin_mm":display_margin,"eligible_for_generation":bool(passing),
            "status":"GEOMETRY_PILOT_ELIGIBLE" if passing else "GEOMETRY_PILOT_FAILED",
            "C_ref_definition":"SYNTHETIC_TRANSLATED_PRE_CORE_NOT_EXPERT_RC",
            "surrounding_tissue_collapse":"NOT_SIMULATED","files":files,
            "initialization":{"fill_f":cfg["initial_fill_f"],"mu":mu,"brain":brain,"fill":fill,
                "note":"Each arm fills its own synthetic template; PRE image/label conditions are unchanged"}}
        write_json(completed,record);records[alias]=record
        print(alias+": "+record["status"]+f"; delta {np.round(delta,2).tolist()}mm; margin {selected}",flush=True)
    rows=[]
    for alias,record in records.items():
        for arm,details in record["arms"].items():
            for margin,values in details["margins"].items():
                rows.append({"case":alias,"arm":arm,"margin_mm":margin,
                    "point_coverage":values["point_coverage_actual"]["coverage"],"point_observable":values["point_coverage_actual"]["observable"],
                    "ret_coverage":values["ret_coverage"],"R_ml":values["R_actual_ml"],
                    "template_clip_pre_fraction":values["generation_gate"]["template_outside_pre_support_fraction"],
                    "eligible":values["generation_gate"]["pass"],"problems":";".join(values["generation_gate"]["problems"])})
    buffer=io.StringIO(newline="");writer=csv.DictWriter(buffer,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/"coverage.csv").write_text(buffer.getvalue(),encoding="utf-8")
    sections=[]
    for alias,record in records.items():
        png=output/"cases"/alias/"geometry_comparison.png"
        data=base64.b64encode(png.read_bytes()).decode("ascii")
        sections.append(f'<h2>{alias}: {record["status"]}</h2><img style="width:100%" src="data:image/png;base64,{data}">')
    (output/"gallery_standalone.html").write_text('<!doctype html><meta charset="utf-8"><title>Centroid geometry pilot</title><body style="max-width:1400px;margin:auto;font:18px sans-serif"><h1>ORACLE engineering centroid pilot</h1><p>Synthetic C_ref; unreviewed point coverage only; not tissue motion or clinical cavity truth.</p>'+"".join(sections),encoding="utf-8")
    eligible=[alias for alias,record in records.items() if record["eligible_for_generation"]]
    report={"experiment":cfg["experiment"],"identity_sha256":id_hash,"planned":2,"completed":len(records),
        "eligible_for_generation":eligible,"cases":records,"generation_status":"NOT_RUN",
        "clinical_promotion":"NOT_EVALUATED","confidence_interval":"NOT_APPLICABLE_N2_ENGINEERING_POINTS"}
    write_json(output/"report.json",report)
    print(f"Geometry completed {len(records)}/2; eligible {eligible}",flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",required=True);parser.add_argument("--output",required=True)
    args=parser.parse_args();run_pilot(args.dataset_root,args.output)


if __name__ == "__main__":main()
