"""Per-arm review package and internal report (contract §8.1-§8.3; cards B6.6/B7.6 cell 8).

``LOCAL/<tag>/review/<session>/`` holds:

  review.json      identity and locks, aliases, preflight geometry/coverage, hashes, schedule, losses, D1, costs,
                   resume lineage, errors, scores, controls, pieces, the data index (every pair NPZ with its full
                   SHA-256 and expected keys) and the expert-review status (none yet)
  rows_<track>.csv the per person/seed rows of each scored track
  report.html      no external calls: choose person, seed, condition, plane, slice and label class; PRE, POST (oracle
                   only), RAW, EDIT, F and K outlines, IDs before and after the F limit; one fixed window [0, 1]
  img/             the PNG layers of report.html (grey panels and transparent class overlays)
  nifti/           MRI, IDs, label_valid and a JSON sidecar of P1 and N1 seed 11 (source frame)
  review-<session>.zip  everything above (small: no checkpoint, no cache, no full pair arrays)

The NPZ of every pair stay in the sealed oracle24/pre24 phases (one file per pair, full SHA-256 in its receipt);
the data index lists them so the full package allows rescoring. Every sample is shown, failed ones included; the
default view is P1 and N1 seed 11 and the worst-first table, never a selection of good images.
"""
from __future__ import annotations

import html
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np

from . import cache as CA
from . import config as C
from . import progress as PG

WINDOW = (0.0, 1.0)
CLASS_RGBA = {1: (51, 115, 242, 150), 2: (250, 204, 38, 140), 3: (230, 38, 38, 190)}
PLANES = ("axial", "coronal", "sagittal")
EXPECTED_KEYS = ["affine", "ids_roi", "label_valid", "raw_ids", "raw_image"]


def _png(array2d, path, *, rgba=None):
    """Write one PNG layer: grey uint8 from [0, 1], or a transparent colour mask where ``array2d`` is True."""
    from PIL import Image

    a = np.flipud(np.asarray(array2d))  # superior / anterior up
    if rgba is None:
        lo, hi = WINDOW
        grey = np.clip((a.astype(np.float32) - lo) / (hi - lo), 0, 1)
        Image.fromarray((grey * 255).round().astype(np.uint8), "L").save(path, optimize=True)
    else:
        out = np.zeros((*a.shape, 4), np.uint8)
        out[a.astype(bool)] = rgba
        Image.fromarray(out, "RGBA").save(path, optimize=True)
    return path.name


def _outline(mask2d):
    m = np.asarray(mask2d, bool)
    inner = m.copy()
    inner[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return m & ~inner


def _slices(f_mask, extra):
    """Slice indices per plane inside F's bounding box: the centre, or five evenly spaced for the default pairs."""
    idx = np.argwhere(np.asarray(f_mask, bool))
    lo, hi = idx.min(0), idx.max(0)
    out = {}
    for axis, plane in enumerate(PLANES):
        if extra:
            out[plane] = sorted({int(np.rint(v)) for v in np.linspace(lo[axis], hi[axis], 7)[1:-1]})
        else:
            out[plane] = [int((lo[axis] + hi[axis]) // 2)]
    return out


def _cut(array, plane, k):
    a = np.asarray(array)
    return {"axial": a[..., k, :, :], "coronal": a[..., :, k, :], "sagittal": a[..., :, :, k]}[plane]


def _layers(folder, stem, volumes, masks, planes):
    """PNG layers of one view for every plane/slice; returns {plane: {slice: {layer: file}}}."""
    out = {}
    for plane, ks in planes.items():
        for k in ks:
            row = out.setdefault(plane, {}).setdefault(str(k), {})
            for name, vol in volumes.items():
                row[name] = _png(_cut(vol, plane, k), folder / f"{stem}-{plane}{k}-{name}.png")
            for name, (vol, rgba, outline) in masks.items():
                m = _cut(vol, plane, k)
                row[name] = _png(_outline(m) if outline else m, folder / f"{stem}-{plane}{k}-{name}.png", rgba=rgba)
    return out


def _pairs(ctx, track):
    rows = []
    for receipt in CA.pair_receipts(ctx.dirs[track]):
        doc = ctx.get(receipt)
        npz = ctx.dirs[track] / receipt.name.replace(".json", ".npz")
        rows.append({"name": receipt.stem, "key": doc["key"], "npz": npz if npz.exists() else None,
                     "npz_sha256": doc["npz_sha256"], "audit_sha256": doc.get("audit_sha256"), "h": doc["h"],
                     "noise_matches_exp035": doc.get("noise_matches_exp035"), "receipt_sha256":
                     CA.file_sha256(receipt), "size": npz.stat().st_size if npz.exists() else None})
    return rows


def _records_summary(path):
    if not path.exists():
        return None
    records = json.loads(path.read_text(encoding="utf-8"))
    out, block = [], []
    for r in records:
        block.append(r)
        if r["update"] % 100 == 0 or r is records[-1]:
            means = {}
            for k in ("I", "M", "I_g", "M_g"):
                vals = [c[k] for x in block for c in x["cases"].values() if c.get(k) is not None]
                means[k] = float(np.mean(vals)) if vals else None
            peaks = [x.get("peak_reserved_gib") for x in block if x.get("peak_reserved_gib") is not None]
            out.append({"update": r["update"], **means, "seconds": float(sum(x["seconds"] for x in block)),
                        "peak_reserved_gib": max(peaks) if peaks else None})
            block = []
    visits = {}
    for r in records:
        for a in r["pair"]:
            visits[a] = visits.get(a, 0) + 1
    return {"updates": len(records), "per_100": out, "visits": dict(sorted(visits.items())),
            "train_seconds": float(sum(r["seconds"] for r in records)),
            "peak_reserved_gib": max((r.get("peak_reserved_gib") or 0) for r in records) if records else None,
            "gpu": sorted({r.get("gpu") for r in records if r.get("gpu")})}


def _errors(ctx):
    out = []
    for p in sorted(ctx.dirs["status"].glob("*.json")):
        doc = ctx.get(p)
        if doc.get("status") in ("FAILED", "BLOCKED", "MEMORY_LIMIT", "MEMORY_GUARD", "PAUSED"):
            out.append({"task": doc.get("task"), "session": doc.get("session"), "status": doc["status"],
                        "reason": (doc.get("reason") or "")[:500]})
    return out


def build(ctx):
    """Build the review of this arm from the files that exist; never trains, samples or edits a checkpoint."""
    folder = ctx.dirs["review"] / ctx.session
    img = folder / "img"
    img.mkdir(parents=True, exist_ok=True)
    say = ctx.say
    scores = {t: (ctx.get(ctx.dirs["score"] / f"{t}_scores.json") if (ctx.dirs["score"] / f"{t}_scores.json")
                  .exists() else None) for t in ("oracle24", "pre24")}
    verify = {t: (ctx.get(ctx.dirs["score"] / f"{t}_verify.json") if (ctx.dirs["score"] / f"{t}_verify.json")
                  .exists() else None) for t in ("oracle24", "pre24")}
    final = ctx.dirs["train"] / "final.json"
    final_receipt = ctx.get(final) if final.exists() else None
    preflight = ctx.dirs["run"] / "preflight.json"
    manifest = ctx.manifest() if ctx.layout.manifest.exists() else None
    pairs = {t: _pairs(ctx, t) for t in ("oracle24", "pre24")}
    status = {
        "train": "FINAL" if final_receipt else "NOT_FINAL",
        "oracle24": "NOT_SCORED" if scores["oracle24"] is None else scores["oracle24"]["rates"]["status"],
        "pre24": "PRE_NOT_RUN" if scores["pre24"] is None else scores["pre24"]["rates"]["status"],
        "verify_oracle24": None if verify["oracle24"] is None else verify["oracle24"]["status"],
        "verify_pre24": None if verify["pre24"] is None else verify["pre24"]["status"],
        "expert_review": "NOT_REVIEWED", "clinical_acceptance_rate": None}
    doc = {"version": "native24-review-v1", "tag": ctx.tag, "arm": ctx.arm, "session": ctx.session,
           "policy": ctx.cfg["policy"], "science_sha256": C.SCIENCE_SHA256,
           "science_lock": ctx.science_lock, "code_lock": ctx.code_lock, "metric_lock": ctx.metric_lock,
           "shared_lock": ctx.shared_lock, "package_lock": ctx.package_lock,
           "base_git": ctx.sci["base_git"], "status": status,
           "aliases": sorted(manifest["cases"]) if manifest else None,
           "history_alias": ctx.sci["data"]["history_alias"],
           "preflight": ctx.get(preflight) if preflight.exists() else None,
           "hashes": {"cache_manifest": CA.file_sha256(ctx.layout.manifest) if manifest else None,
                      "final": None if final_receipt is None else final_receipt["sha256"],
                      "schedule": ctx.sci["train"]["schedule_sha256"],
                      "init": ctx.get(ctx.dirs["train"] / "init.json") if (ctx.dirs["train"] / "init.json").exists()
                      else None},
           "train": _records_summary(ctx.dirs["train"] / "records.json"),
           "resume_lineage": None if final_receipt is None else final_receipt.get("lineage"),
           "d1": {f"{t}|{s}|{k}": v for (t, s, k), v in PG.d1_series(sorted(ctx.dirs["train"].glob("d1-*.json")))
                  .items()},
           "errors": _errors(ctx),
           "scores": {t: None if v is None else {k: v[k] for k in v if k != "rows"} for t, v in scores.items()},
           "scores_sha256": {t: CA.file_sha256(ctx.dirs["score"] / f"{t}_scores.json") if v is not None else None
                             for t, v in scores.items()},
           "verify": verify,
           "pieces": {a: e["summary"]["pieces"] for a, e in manifest["cases"].items()} if manifest else None,
           "data_index": {t: [{k: (str(v.name) if isinstance(v, Path) else v) for k, v in r.items()}
                              for r in rows] for t, rows in pairs.items()},
           "expected_npz_keys": EXPECTED_KEYS,
           "noise_matches_exp035": {r["name"]: r["noise_matches_exp035"] for r in pairs["oracle24"]
                                    if r["noise_matches_exp035"] is not None}}
    for track, v in scores.items():
        if v is not None:
            shutil.copyfile(ctx.dirs["score"] / f"{track}_rows.csv", folder / f"rows_{track}.csv")
    views = _views(ctx, pairs, img, say)
    doc["views"] = {"count": sum(len(v) for v in views.values())}
    ctx.put(folder / "review.json", doc)
    nifti = _nifti_defaults(ctx, pairs["oracle24"], folder / "nifti")
    (folder / "report.html").write_text(_html(ctx, doc, scores, views), encoding="utf-8", newline="\n")
    archive = folder / f"review-{ctx.session}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p != archive:
                z.write(p, p.relative_to(folder).as_posix())
    files = {f"{ctx.session}/review.json": folder / "review.json", f"{ctx.session}/{archive.name}": archive}
    ctx.publisher("review", files, "review", True)
    say(f"review {folder.name} | oracle24 {status['oracle24']} | pre24 {status['pre24']} | views "
        f"{doc['views']['count']} | NIfTI {len(nifti)} | zip {archive.stat().st_size / 2**20:.1f} MiB | expert "
        f"review: none yet")
    return {"status": "DONE", "review": str(folder), "zip": str(archive), "summary": status}


def _views(ctx, pairs, img, say):
    """Layers for every pair that is local: oracle24 (with POST) and pre24 (PRE-only, no POST anywhere)."""
    views = {"oracle24": {}, "pre24": {}}
    refs = {}
    for track in ("oracle24", "pre24"):
        for r in pairs[track]:
            if r["npz"] is None:
                continue
            alias = r["key"]["alias"]
            if track == "oracle24":
                if alias not in refs:
                    refs[alias] = CA.load_reference(ctx.layout, alias)
                ref = refs[alias]
                pre, f_mask, k_mask, alpha = ref["pre"], ref["F"], ref["K_obs"], ref["alpha"]
            else:  # PRE package only: no POST, W, K_obs or h_obs
                source = CA.load_npz(ctx.layout.pre(alias, "npz"))
                pre, f_mask, k_mask, alpha, ref = source["pre"], source["F"], source["K0"], source["alpha"], None
            arrays = CA.load_npz(r["npz"])
            hist = ctx.history(alias)
            default = track == "oracle24" and hist in ("P1", "N1") and r["key"]["seed_I"] == 11
            planes = _slices(f_mask, default)
            from .sample import edit_of

            edit = edit_of(arrays["raw_image"], pre, f_mask, alpha)
            volumes = {"PRE": pre, "RAW": arrays["raw_image"], "EDIT": edit}
            if track == "oracle24":
                volumes["POST"] = ref["post"]
            masks = {"F": (f_mask, (0, 255, 120, 255), True), "K": (k_mask, (255, 0, 255, 255), True)}
            for c, rgba in CLASS_RGBA.items():
                masks[f"raw{c}"] = (arrays["raw_ids"] == c, rgba, False)
                masks[f"roi{c}"] = (arrays["ids_roi"] == c, rgba, False)
            stem = f"{track}-{r['name']}"
            views[track][r["name"]] = {"alias": alias, "history": hist, "scenario": r["key"]["scenario"],
                                       "seeds": [r["key"]["seed_I"], r["key"]["seed_M"]],
                                       "layers": _layers(img, stem, volumes, masks, planes)}
        say(f"review images {track} | {len(views[track])} pair(s) local")
    return views


def _nifti_defaults(ctx, rows, folder):
    """P1 and N1 seed 11 as NIfTI (source frame; MRI float32, IDs and label_valid uint8) with a JSON sidecar."""
    from ..msf3d.export import _nifti

    out = []
    for r in rows:
        if r["npz"] is None or ctx.history(r["key"]["alias"]) not in ("P1", "N1") or r["key"]["seed_I"] != 11:
            continue
        arrays = CA.load_npz(r["npz"])
        affine = np.asarray(arrays["affine"], float)
        stem = f"{ctx.arm}_{ctx.history(r['key']['alias'])}_s11"
        sha = {name: _nifti(folder / f"{stem}_{name}.nii.gz", arrays[key], affine, labels=name != "mri")
               for name, key in (("mri", "raw_image"), ("ids_raw", "raw_ids"), ("ids_roi", "ids_roi"),
                                 ("label_valid", "label_valid"))}
        ctx.put(folder / f"{stem}.json", {"key": r["key"], "npz_sha256": r["npz_sha256"], "nifti_sha256": sha,
                                          "affine": affine.tolist(), "synthetic": True,
                                          "condition": "oracle (observed K, h)", "label_scope": "inside F only"})
        out.append(stem)
    return out


def _table(rows, cols):
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in cols) + "</tr>"
                   for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _html(ctx, doc, scores, views):
    o = scores["oracle24"]
    worst = []
    if o is not None and isinstance(o.get("versus_pre"), dict) and o["versus_pre"].get("d"):
        d = o["versus_pre"]["d"]
        for alias, v in sorted(d.items(), key=lambda kv: -(kv[1] if kv[1] is not None else -1e9)):
            rows = [r for r in o["rows"] if r["alias"] == alias]
            worst.append({"alias": alias, "history": ctx.history(alias), "d_MAE_vs_PRE": v,
                          "fit": sum(r.get("fit") is True for r in rows), "fit_safe": sum(r.get("fit_safe") is True
                                                                                          for r in rows),
                          "seeds": len(rows)})
    rates = "" if o is None else _table([o["rates"]], list(o["rates"]))
    vp = "" if o is None or not isinstance(o.get("versus_pre"), dict) else _table(
        [{k: o["versus_pre"].get(k) for k in ("status", "mean", "ci", "improved", "people", "worst", "best")}],
        ["status", "mean", "ci", "improved", "people", "worst", "best"])
    data = json.dumps(views)
    status = doc["status"]
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(ctx.tag)} review</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;color:#222}}table{{border-collapse:collapse;margin:8px 0}}
td,th{{border:1px solid #ccc;padding:3px 6px;font-size:12px}}.warn{{background:#fff3cd;padding:8px;border:1px solid
#e0c060}}.stack{{position:relative;display:inline-block;margin:4px}}.stack img{{position:absolute;left:0;top:0;
image-rendering:pixelated;width:256px}}.stack img.base{{position:relative}}.cap{{font-size:12px;text-align:center}}
</style></head><body>
<h2>{html.escape(ctx.arm)} · {html.escape(ctx.tag)} · session {html.escape(ctx.session)}</h2>
<p class="warn">Synthetic, scenario-conditioned images: not the patient's real outcome; generated labels are not
ground truth. No expert review yet; no clinical acceptance rate. Oracle conditions use the observed post-operative
K and h. Labels are valid inside F only (outside F is unlabelled, never negative). Window fixed to [0, 1].</p>
<p>Status: {html.escape(json.dumps(status))}</p>
<h3>oracle24 rates</h3>{rates}<h3>RAW MAE on Ω minus PRE-copy MAE (per person, mean of 3 seeds; negative favours
{html.escape(ctx.arm)})</h3>{vp}<h3>Worst first</h3>{_table(worst, ["alias", "history", "d_MAE_vs_PRE", "fit",
                                                                       "fit_safe", "seeds"])}
<h3>Viewer</h3>
<div>Condition <select id="track"></select> Pair <select id="pair"></select> Plane <select id="plane"></select>
Slice <select id="slice"></select> Label class <select id="cls"><option value="all">all</option><option>1</option>
<option>2</option><option>3</option><option value="none">none</option></select>
<label><input type="checkbox" id="outl" checked> F/K outlines</label></div>
<div id="panels"></div>
<script>
const V={data};
const T=document.getElementById('track'),P=document.getElementById('pair'),PL=document.getElementById('plane'),
S=document.getElementById('slice'),C=document.getElementById('cls'),O=document.getElementById('outl'),
D=document.getElementById('panels');
function opts(el,vals){{el.innerHTML='';for(const v of vals){{const o=document.createElement('option');o.value=v;
o.textContent=v;el.appendChild(o);}}}}
function pairs(){{const keys=Object.keys(V[T.value]||{{}});keys.sort((a,b)=>{{const A=V[T.value][a],B=V[T.value][b];
const d=(x)=>(['P1','N1'].includes(x.history)&&x.seeds[0]==11)?0:1;return d(A)-d(B)||a.localeCompare(b);}});
opts(P,keys);planes();}}
function planes(){{const v=V[T.value][P.value];if(!v){{D.innerHTML='no local pairs';return;}}
opts(PL,Object.keys(v.layers));slices();}}
function slices(){{const v=V[T.value][P.value];opts(S,Object.keys(v.layers[PL.value]));draw();}}
function stack(L,base,over){{let h='<div class="stack"><img class="base" src="img/'+L[base]+'">';
for(const o of over){{if(L[o])h+='<img src="img/'+L[o]+'">';}}return h+'<div class="cap">'+base+'</div></div>';}}
function draw(){{const v=V[T.value][P.value];const L=v.layers[PL.value][S.value];const cls=C.value;
const ids=(p)=>cls==='none'?[]:(cls==='all'?[p+'1',p+'2',p+'3']:[p+cls]);const ol=O.checked?['F','K']:[];
let h='<div>'+v.alias+' ('+v.history+') · '+v.scenario+' · seeds '+v.seeds.join('/')+'</div>';
h+=stack(L,'PRE',ol);if(L.POST)h+=stack(L,'POST',ol);h+=stack(L,'RAW',ol.concat(ids('raw')));
h+=stack(L,'EDIT',ol.concat(ids('roi')));D.innerHTML=h;}}
opts(T,Object.keys(V));T.onchange=pairs;P.onchange=planes;PL.onchange=slices;S.onchange=draw;C.onchange=draw;
O.onchange=draw;pairs();
</script>
<p>RAW shows the IDs before the F limit (raw); EDIT shows the IDs after it (ids_roi). F outline green, K outline
magenta; ID1 cavity blue, ID2 oedema yellow, ID3 rET red. Every local pair is listed, failed ones included.</p>
</body></html>"""
