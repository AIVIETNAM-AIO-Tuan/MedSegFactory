"""R2 scoring (card EXP044 §4, §5): metrics of one MRI background against POST, montages, the paired person bootstrap,
per-fold reports and the proposed decision. Only the scorer and the fold's own target builder read POST.

Arrays are ZYX on the RAS 1 mm PRE grid (axis 0 = z, 1 = y, 2 = x; identity rotation checked upstream).

  clean U   = U ∩ POST support minus (ID3 ∪ {d(ID3) <= 2 mm}), the primary domain (``CaseTargets.clean_u``).
  MAE_R(I)  = mean_R |I − POST|; E_W(I) = mean_W max(I − POST, 0); bias_W(I) = mean_W (I − POST); MAE_W (EXP043 §5.2).
  SSIM      = EXP014 SSIM3D of EXP041 (``k1r041_output._ssim``): full 7³ windows inside the domain, data range 1.
  g_a       = mean |I(v + e_a) − I(v)| over pairs with both ends in clean U; r_z = g_z / (0.5 (g_x + g_y) + 1e−6) and
              its error |r_z − r_z(POST)|; g_xy = 0.5 (g_x + g_y) with its ratio and signed difference to POST.
  seam      = mean |ΔI − ΔPOST| over 6-neighbour edges with one end in U and the other outside, both ends in A with
              POST support and outside the exclusion; NA without such an edge.
  contrast  = mean_W I − mean_rim I with rim = {1 < d(W) <= 3 mm} ∩ F minus (ID2 ∪ ID3 ∪ exclusion); NA under 20 rim
              voxels; reported with its signed difference to the POST contrast.
  ID3 part  = brightness of I on the excluded ID3 voxels inside U (mean, P95, max), reported apart; never called rET.
Primary per person: Δ = MAE_cleanU(OOF B) − MAE_cleanU(fill P) (lower is better).

Interpretations of the card (literal readings, no change of the science; listed in the report):
  * fill = P (the scaffold image the UNet starts from); SSIM of the decision is on clean U, SSIM on F is reported too.
  * "r_z error not increased" is judged against K1 (the card's question is fewer z-stripes than K1); OOF − fill of
    the same error is reported in the secondary paired table (researcher decision 2026-12-22).
  * "mean g_xy >= 80 % of POST" is the ratio of the person means (the mean of per-person ratios is reported too).
  * "only a constant background" = SD(B) <= 1e-4 on K0 ∩ clean U (where the fill itself is constant) for the whole
    set, concluded only when n_valid_OOF = n_SD = n_flat = 24; one measured non-flat person rules it out; anything
    else is undetermined. Each person's SD is reported beside the POST SD on the same domain (researcher decision
    2026-12-22: keep 1e-4, blur is read from g_xy, SSIM and gradients, not from a higher threshold).
  * REJECT "loses to fill on MAE and SSIM" uses the person means of the paired differences on clean U and is decided
    only with both paired denominators at 24.
  * Every ITERATE condition needs its own paired denominator at 24 (K1 conditions: K1 for all 24 persons); a smaller
    denominator never passes, and the missing aliases are printed. A REJECT rule that cannot be decided for lack of
    data gives INCONCLUSIVE, never REJECT.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from ..r12 import common as CM
from ..r12 import stats as ST

ROIS = ("clean_U", "U", "K0", "U_minus_K0", "W", "F", "W_in_U", "W_out_U")
EPS = 1e-6


# ------------------------------------------------------------------------------------------- metrics ----

def rois(x, t):
    sup = t.support
    return {"clean_U": t.clean_u, "U": x.U & sup, "K0": x.K0 & sup, "U_minus_K0": x.U & ~x.K0 & sup, "W": t.W,
            "F": x.F & sup, "W_in_U": t.W & x.U, "W_out_U": t.W & ~x.U}


def mae(img, post, roi):
    n = int(np.count_nonzero(roi))
    if not n:
        return None, 0
    return float(np.abs(img[roi].astype(np.float64) - post[roi]).mean()), n


def w_errors(img, post, w):
    n = int(np.count_nonzero(w))
    if not n:
        return {"E_W": None, "bias_W": None, "MAE_W": None, "n_W": 0}
    d = img[w].astype(np.float64) - post[w]
    return {"E_W": float(np.maximum(d, 0).mean()), "bias_W": float(d.mean()), "MAE_W": float(np.abs(d).mean()),
            "n_W": n}


def ssim(images, post, domain):
    """{name: SSIM or None} and the number of full-window centres (EXP041 ``_ssim``)."""
    from ..k1r041_output import _ssim

    names = [k for k, v in images.items() if v is not None]
    if not names:
        return {}, 0
    out = _ssim([images[k] for k in names], post, np.asarray(domain, bool), names=names)
    return {k: out[k] for k in names}, int(out["ssim_centres"])


def _pairs(axis):
    lo, hi = [slice(None)] * 3, [slice(None)] * 3
    lo[axis], hi[axis] = slice(0, -1), slice(1, None)
    return tuple(lo), tuple(hi)


def gradients(img, roi):
    out = {}
    for name, axis in (("z", 0), ("y", 1), ("x", 2)):
        lo, hi = _pairs(axis)
        both = roi[lo] & roi[hi]
        n = int(np.count_nonzero(both))
        out[f"g_{name}"] = float(np.abs(img[hi].astype(np.float64) - img[lo])[both].mean()) if n else None
        out[f"n_g{name}"] = n
    if out["g_x"] is None or out["g_y"] is None or out["g_z"] is None:
        out["g_xy"], out["r_z"] = None, None
    else:
        out["g_xy"] = 0.5 * (out["g_x"] + out["g_y"])
        out["r_z"] = out["g_z"] / (out["g_xy"] + EPS)
    return out


def seam_error(img, post, u, ok):
    errors = []
    for axis in range(3):
        lo, hi = _pairs(axis)
        edge = (u[lo] != u[hi]) & ok[lo] & ok[hi]
        if edge.any():
            di = img[hi].astype(np.float64) - img[lo]
            dp = post[hi].astype(np.float64) - post[lo]
            errors.append(np.abs(di - dp)[edge])
    if not errors:
        return None, 0
    e = np.concatenate(errors)
    return float(e.mean()), int(e.size)


def rim_mask(w, f, expert, excl, lo=1.0, hi=3.0, spacing=(1.0, 1.0, 1.0)):
    if not w.any():
        return np.zeros(w.shape, bool)
    d = ndimage.distance_transform_edt(~w, sampling=spacing)
    return (d > lo) & (d <= hi) & f & (expert != 2) & (expert != 3) & ~excl


def contrast(img, w, rim, minimum):
    nw, nr = int(np.count_nonzero(w)), int(np.count_nonzero(rim))
    if not nw or nr < minimum:
        return None, nw, nr
    return float(img[w].astype(np.float64).mean() - img[rim].astype(np.float64).mean()), nw, nr


def _num(v):
    return v is not None and isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v))


def _sub(a, b):
    return float(a) - float(b) if _num(a) and _num(b) else None


class PersonScorer:
    """POST-side quantities of one person computed once, then ``score(name, image)`` for each background."""

    def __init__(self, x, t, cfg_score, *, light=False):
        CM.require(x.alias == t.alias, f"Scorer: {x.alias} inputs with {t.alias} targets")
        self.x, self.t, self.cfg = x, t, cfg_score
        self.post = np.asarray(t.post, np.float32)
        self.rois = rois(x, t)
        self.k0_clean = x.K0 & t.clean_u
        self.post_sd_k0 = float(self.post[self.k0_clean].astype(np.float64).std()) if self.k0_clean.any() else None
        self.id3_u = (t.expert == 3) & x.U
        self.seam_ok = x.A & t.support & ~t.excl
        self.post_grad = gradients(self.post, t.clean_u)
        self.light = light
        if not light:
            lo, hi = cfg_score["rim_mm"]
            self.rim = rim_mask(t.W, x.F & t.support, t.expert, t.excl, lo, hi)
            self.post_contrast = contrast(self.post, t.W, self.rim, cfg_score["rim_min"])[0]

    def ssim(self, images):
        """{name: {"ssim_clean_U", "ssim_F"}} for all images at once (shared windows)."""
        out = {k: {} for k in images}
        for dom, mask in (("clean_U", self.t.clean_u), ("F", self.rois["F"])):
            values, centres = ssim(images, self.post, mask)
            for k in images:
                out[k][f"ssim_{dom}"] = values.get(k)
                out[k][f"ssim_centres_{dom}"] = centres
        return out

    def score(self, name, img):
        x, t, post = self.x, self.t, self.post
        img = np.asarray(img, np.float32)
        CM.require(img.shape == post.shape and np.isfinite(img).all(), f"{x.alias}/{name}: invalid image grid")
        row = {"image": name}
        for roi in ROIS:
            row[f"mae_{roi}"], row[f"n_{roi}"] = mae(img, post, self.rois[roi])
        row.update(w_errors(img, post, t.W))
        cu = t.clean_u
        row["sd_clean_U"] = float(img[cu].astype(np.float64).std()) if cu.any() else None
        row["sd_K0_clean"] = float(img[self.k0_clean].astype(np.float64).std()) if self.k0_clean.any() else None
        row["sd_K0_clean_post"] = self.post_sd_k0
        row["n_K0_clean"] = int(np.count_nonzero(self.k0_clean))
        g = gradients(img, cu)
        row.update(g)
        pg = self.post_grad
        row["r_z_error"] = abs(g["r_z"] - pg["r_z"]) if _num(g["r_z"]) and _num(pg["r_z"]) else None
        row["g_z_error"] = abs(g["g_z"] - pg["g_z"]) if _num(g["g_z"]) and _num(pg["g_z"]) else None
        row["g_xy_post"] = pg["g_xy"]
        row["g_xy_ratio"] = g["g_xy"] / pg["g_xy"] if _num(g["g_xy"]) and _num(pg["g_xy"]) and pg["g_xy"] > 0 else None
        row["g_xy_minus_post"] = _sub(g["g_xy"], pg["g_xy"])
        row["seam_error"], row["n_seam"] = seam_error(img, post, x.U, self.seam_ok)
        outside = ~x.U
        changed = img[outside] != x.pre[outside]
        row["outside_U_changed"] = int(np.count_nonzero(changed))
        row["outside_U_max_abs"] = float(np.abs(img[outside].astype(np.float64) - x.pre[outside]).max()) \
            if outside.any() else 0.0
        if not self.light:
            c, _, nr = contrast(img, t.W, self.rim, self.cfg["rim_min"])
            row["contrast_W_rim"], row["n_rim"] = c, nr
            row["contrast_minus_post"] = _sub(c, self.post_contrast)
            n3 = int(np.count_nonzero(self.id3_u))
            row["n_id3_U"] = n3
            v = img[self.id3_u].astype(np.float64) if n3 else None
            row["id3_U_mean"] = float(v.mean()) if n3 else None
            row["id3_U_p95"] = float(np.quantile(v, 0.95)) if n3 else None
            row["id3_U_max"] = float(v.max()) if n3 else None
        return row


# ------------------------------------------------------------------------------------------ montages ----

def _planes(u, margin=24):
    u = np.asarray(u, bool)
    if u.any():
        z, y, x = (int(np.argmax(u.sum(axis=a))) for a in ((1, 2), (0, 2), (0, 1)))
        idx = np.argwhere(u)
        lo, hi = idx.min(0), idx.max(0) + 1
    else:
        z, y, x = (s // 2 for s in u.shape)
        lo, hi = np.zeros(3, int), np.asarray(u.shape)
    lo = np.maximum(lo - margin, 0)
    hi = np.minimum(hi + margin, u.shape)
    return (z, y, x), lo, hi


def _cut(vol, plane, centre, lo, hi):
    z, y, x = centre
    if plane == "axial":
        return vol[z, lo[1]:hi[1], lo[2]:hi[2]]
    if plane == "coronal":
        return vol[lo[0]:hi[0], y, lo[2]:hi[2]]
    return vol[lo[0]:hi[0], lo[1]:hi[1], x]


def figure(path, blocks, columns, title, *, overlay=None, diff_max=0.5, panel=1.7, dpi=90):
    """One PNG. ``blocks`` = [(row label, x-like with U/K0, {column: volume or None})]; three planes per block chosen
    from the PRE-only U; MRI window [0, 1]; difference columns (name starting with '|') on a fixed [0, diff_max]
    scale. ``overlay`` adds a second row per plane with the U (yellow) and K0 (cyan) outlines."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    planes = ("axial", "coronal", "sagittal")
    nrows = len(blocks) * len(planes) * (2 if overlay else 1)
    fig = Figure(figsize=(panel * len(columns) + 0.6, panel * nrows + 0.8), dpi=dpi)
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, len(columns), squeeze=False)
    r = 0
    for label, x, vols in blocks:
        centre, lo, hi = _planes(x.U)
        for plane in planes:
            for layer in ((False, True) if overlay else (False,)):
                for c, col in enumerate(columns):
                    ax = axes[r, c]
                    ax.set_xticks([])
                    ax.set_yticks([])
                    vol = vols.get(col)
                    if r == 0:
                        ax.set_title(col, fontsize=8)
                    if c == 0:
                        ax.set_ylabel(f"{label}\n{plane}" + (" +viền" if layer else ""), fontsize=7)
                    if vol is None:
                        ax.text(0.5, 0.5, "NA", ha="center", va="center", fontsize=8, transform=ax.transAxes)
                        continue
                    img = _cut(vol, plane, centre, lo, hi)
                    diff = col.startswith("|")
                    ax.imshow(img, cmap="magma" if diff else "gray", vmin=0.0, vmax=diff_max if diff else 1.0,
                              origin="lower", interpolation="nearest")
                    if layer:
                        for mask, color in ((x.U, "yellow"), (x.K0, "cyan")):
                            m = _cut(np.asarray(mask, np.float32), plane, centre, lo, hi)
                            if 0 < m.sum() < m.size:
                                ax.contour(m, levels=[0.5], colors=color, linewidths=0.6)
                r += 1
    fig.suptitle(CM.mask(title), fontsize=9)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.01, top=1 - 0.5 / (panel * nrows + 0.8), wspace=0.03,
                        hspace=0.06)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.png")
    fig.savefig(tmp, format="png")
    tmp.replace(path)
    return path


# --------------------------------------------------------------------------------- summary/decision ----

def boot(values, strata, cfg_score):
    return ST.person_bootstrap(values, strata, draws=int(cfg_score["bootstrap"]), seed=int(cfg_score["seed"]))


def _mean_of(values):
    good = [float(v) for v in values.values() if _num(v)]
    return (float(np.mean(good)) if good else None), len(good)


def _missing(values, aliases):
    return [a for a in aliases if not _num(values.get(a))]


def _cond(name, value, threshold, n, test, extra=None, *, need, missing=()):
    """A condition passes only with a finite value AND its paired denominator ``n`` equal to ``need`` (24)."""
    ok = bool(_num(value) and n == need and test(value))
    return {"condition": name, "value": value, "threshold": threshold, "n": n, "need": need, "pass": ok,
            "missing": list(missing), **(extra or {})}


# Paired comparisons and their role: ITERATE condition, REJECT rule or secondary (reported only).
PAIRS = {"OOF-K1 mae_clean_U": ("OOF", "K1", "mae_clean_U", "ITERATE"),
         "OOF-K1 ssim_clean_U": ("OOF", "K1", "ssim_clean_U", "ITERATE"),
         "OOF-K1 MAE_W": ("OOF", "K1", "MAE_W", "ITERATE"),
         "OOF-K1 r_z_error": ("OOF", "K1", "r_z_error", "ITERATE"),
         "OOF-fill ssim_clean_U": ("OOF", "fill", "ssim_clean_U", "REJECT"),
         "OOF-fill r_z_error": ("OOF", "fill", "r_z_error", "phụ"),
         "OOF-PRE mae_clean_U": ("OOF", "PRE", "mae_clean_U", "phụ"),
         "FULL-K1 mae_clean_U": ("FULL", "K1", "mae_clean_U", "phụ"),
         "FULL-K1 ssim_clean_U": ("FULL", "K1", "ssim_clean_U", "phụ"),
         "FULL-fill mae_clean_U": ("FULL", "fill", "mae_clean_U", "phụ"),
         "FULL-OOF mae_clean_U": ("FULL", "OOF", "mae_clean_U", "phụ")}


def summarize(persons, cfg, folds, *, blocked=None):
    """``persons`` {alias: {"positive", "valid", "valid_full", "invalid", "rows": {image: row}}} → summary with the
    proposed decision. An invalid OOF (or FULL) unit gives NA in every comparison that uses it; every rule checks its
    own paired denominator (24) before it decides."""
    sc = cfg["score"]
    it = sc["iterate"]
    need = int(it["oof_valid"])
    aliases = sorted(persons)
    strata = {a: "positive" if persons[a]["positive"] else "negative" for a in aliases}
    validity = {"OOF": "valid", "OOF_raw": "valid", "FULL": "valid_full", "FULL_raw": "valid_full"}

    def val(a, image, key):
        if image in validity and not persons[a][validity[image]]:
            return None
        row = persons[a]["rows"].get(image)
        return None if row is None else row.get(key)

    def paired(img_a, img_b, key):
        return {a: _sub(val(a, img_a, key), val(a, img_b, key)) for a in aliases}

    delta = paired("OOF", "fill", "mae_clean_U")
    summary = {"n_persons": len(aliases), "need": need, "valid_oof": sum(bool(persons[a]["valid"]) for a in aliases),
               "valid_full": sum(bool(persons[a]["valid_full"]) for a in aliases),
               "invalid": {a: persons[a]["invalid"] for a in aliases if persons[a]["invalid"]},
               "invalid_oof": [a for a in aliases if not persons[a]["valid"]],
               "k1_available": sum(persons[a]["rows"].get("K1") is not None for a in aliases),
               "k1_missing": [a for a in aliases if persons[a]["rows"].get("K1") is None],
               "blocked": blocked}
    summary["primary"] = {"definition": "MAE_cleanU(OOF B) - MAE_cleanU(fill P)", "per_person": delta,
                          "bootstrap": boot(delta, strata, sc), "improved": ST.improved(delta),
                          "missing": _missing(delta, aliases)}
    summary["strata"] = {}
    for key in ("positive", "negative"):
        sub = {a: v for a, v in delta.items() if strata[a] == key}
        summary["strata"][key] = {"bootstrap": boot(sub, None, sc), "improved": ST.improved(sub)}
    summary["folds"] = {}
    for model, members in folds.items():
        sub = {a: delta[a] for a in members}
        summary["folds"][model] = {"members": list(members), "bootstrap": boot(sub, None, sc),
                                   "improved": ST.improved(sub)}
    summary["paired"] = {}
    for name, (a_img, b_img, key, role) in PAIRS.items():
        vals = paired(a_img, b_img, key)
        summary["paired"][name] = {"role": role, "per_person": vals, "missing": _missing(vals, aliases),
                                   "bootstrap": boot(vals, strata, sc), "describe": ST.describe(vals)}
    both = [a for a in aliases if _num(val(a, "OOF", "g_xy")) and _num(val(a, "OOF", "g_xy_post"))]
    g_oof = float(np.mean([val(a, "OOF", "g_xy") for a in both])) if both else None
    g_post = float(np.mean([val(a, "OOF", "g_xy_post") for a in both])) if both else None
    n_g = len(both)
    ratio = g_oof / g_post if _num(g_oof) and _num(g_post) and g_post > 0 else None
    ratio_mean, _ = _mean_of({a: val(a, "OOF", "g_xy_ratio") for a in aliases})
    summary["g_xy"] = {"mean_oof": g_oof, "mean_post": g_post, "ratio_of_means": ratio,
                       "mean_of_ratios": ratio_mean, "n": n_g, "missing": [a for a in aliases if a not in both]}
    summary["conditions"] = conditions(summary, it, need)
    summary["reject"] = reject(summary, persons, sc, need)
    summary["decision"] = decide(summary)
    summary["reasons"] = reasons(summary)
    worst = sorted(((v, a) for a, v in delta.items() if _num(v)), reverse=True)[:3]
    summary["worst"] = [{"alias": a, "delta": v} for v, a in worst]
    return summary


def conditions(summary, it, need):
    p = summary["primary"]
    b = p["bootstrap"]
    k1_all = summary["k1_available"] == summary["n_persons"] == need
    out = [_cond("OOF hợp lệ", summary["valid_oof"], f">= {it['oof_valid']}", summary["n_persons"],
                 lambda v: v >= it["oof_valid"], need=need, missing=summary["invalid_oof"]),
           _cond("Δ MAE chính trung bình", b["mean"], f"<= {it['delta_max']}", b["n"], lambda v: v <= it["delta_max"],
                 need=need, missing=p["missing"]),
           _cond("CI95 Δ không chạm 0", b["hi"], "< 0", b["n"], lambda v: v < 0, need=need, missing=p["missing"]),
           _cond("Số người cải thiện", p["improved"]["improved"], f">= {it['improved_min']}", p["improved"]["n"],
                 lambda v: v >= it["improved_min"], need=need, missing=p["missing"])]
    pr = summary["paired"]
    for name, key, thr, test in (
            ("MAE OOF − K1 (U sạch)", "OOF-K1 mae_clean_U", f"<= {it['mae_vs_k1']}", lambda v: v <= it["mae_vs_k1"]),
            ("SSIM OOF − K1 (U sạch)", "OOF-K1 ssim_clean_U", f">= -{it['ssim_vs_k1']}",
             lambda v: v >= -it["ssim_vs_k1"]),
            ("MAE_W OOF − K1", "OOF-K1 MAE_W", f"<= {it['mae_w_vs_k1']}", lambda v: v <= it["mae_w_vs_k1"]),
            ("Sai số r_z OOF − K1", "OOF-K1 r_z_error", "<= 0", lambda v: v <= 0)):
        bb = pr[key]["bootstrap"]
        out.append(_cond(name, bb["mean"], thr, bb["n"], lambda v, t=test: k1_all and t(v),
                         {"k1_complete": k1_all}, need=need, missing=pr[key]["missing"]))
    g = summary["g_xy"]
    out.append(_cond("g_xy OOF / POST", g["ratio_of_means"], f">= {it['gxy_ratio_min']}", g["n"],
                     lambda v: v >= it["gxy_ratio_min"], need=need, missing=g["missing"]))
    return out


def reject(summary, persons, sc, need):
    """The two REJECT rules, each True / False / None (None = not decidable with the data: never REJECT)."""
    aliases = sorted(persons)
    mae_d = summary["primary"]["bootstrap"]
    ssim_p = summary["paired"]["OOF-fill ssim_clean_U"]
    ssim_d = ssim_p["bootstrap"]
    loses_missing = sorted(set(summary["primary"]["missing"]) | set(ssim_p["missing"]))
    if len(aliases) == need and mae_d["n"] == need and ssim_d["n"] == need and _num(mae_d["mean"]) \
            and _num(ssim_d["mean"]):
        loses = bool(mae_d["mean"] > 0 and ssim_d["mean"] < 0)
    else:
        loses = None
    thr = float(sc["constant_sd"])
    valid = [a for a in aliases if persons[a]["valid"] and persons[a]["rows"].get("OOF") is not None]
    sd = {a: persons[a]["rows"]["OOF"].get("sd_K0_clean") for a in valid}
    measured = {a: float(v) for a, v in sd.items() if _num(v)}
    flat = sorted(a for a, v in measured.items() if v <= thr)
    not_flat = sorted(a for a in measured if a not in flat)
    if len(aliases) == len(valid) == len(measured) == len(flat) == need:
        constant = True
    elif not_flat:
        constant = False
    else:
        constant = None
    return {"loses_to_fill_on_mae_and_ssim": loses, "loses_n_mae": mae_d["n"], "loses_n_ssim": ssim_d["n"],
            "loses_missing": loses_missing, "constant_background": constant, "constant_sd": thr,
            "n_valid": len(valid), "n_sd": len(measured), "n_constant": len(flat), "flat": flat,
            "not_flat": not_flat, "sd_missing": [a for a in aliases if a not in measured]}


def decide(summary):
    if summary.get("blocked"):
        return "BLOCKED"
    rj = summary["reject"]
    if rj["loses_to_fill_on_mae_and_ssim"] is True or rj["constant_background"] is True:
        return "REJECT"
    # ITERATE also needs both REJECT rules decided (False): an undecidable REJECT rule leaves the result open.
    if all(c["pass"] for c in summary["conditions"]) and rj["loses_to_fill_on_mae_and_ssim"] is False \
            and rj["constant_background"] is False:
        return "ITERATE"
    return "INCONCLUSIVE"


def reasons(summary):
    """Why the decision is what it is: each failing condition with n / need and the aliases without a value."""
    out = []
    if summary.get("blocked"):
        out.append(f"BLOCKED: {summary['blocked']}")
    rj = summary["reject"]
    need = summary["need"]
    if rj["loses_to_fill_on_mae_and_ssim"] is True:
        out.append("OOF thua fill cả MAE và SSIM trên U sạch (24/24 ghép)")
    elif rj["loses_to_fill_on_mae_and_ssim"] is None:
        out.append(f"chưa xét được 'thua fill cả MAE và SSIM': n MAE {rj['loses_n_mae']}/{need}, n SSIM "
                   f"{rj['loses_n_ssim']}/{need}, thiếu {rj['loses_missing']}")
    if rj["constant_background"] is True:
        out.append(f"nền hằng: SD(B) ≤ {rj['constant_sd']:g} trên K0 ∩ U sạch ở {rj['n_constant']}/{need} người")
    elif rj["constant_background"] is None:
        out.append(f"chưa xét được 'nền hằng': hợp lệ {rj['n_valid']}, có SD {rj['n_sd']}, phẳng {rj['n_constant']} "
                   f"(cần {need}/{need}/{need}), thiếu SD {rj['sd_missing']}")
    for c in summary["conditions"]:
        if not c["pass"]:
            out.append(f"{c['condition']}: giá trị {c['value']}, n {c['n']}/{c['need']}"
                       + (f", thiếu {c['missing']}" if c["missing"] else ""))
    return out


# ------------------------------------------------------------------------------------------- tables ----

def _ci(b):
    return None if b.get("lo") is None else f"[{b['lo']:+.4f}; {b['hi']:+.4f}]"


def report_tables(result):
    """[(title, rows)] of a score record (also used to show a sealed score read-only)."""
    s = result["summary"]
    persons = result["persons"]
    per = []
    for a in sorted(persons):
        p = persons[a]
        rows = p["rows"]

        def g(img, key, rows=rows):
            r = rows.get(img)
            return None if r is None else r.get(key)

        per.append({"alias": a, "fold": p["fold"], "dương": p["positive"], "OOF hợp lệ": p["valid"],
                    "FULL hợp lệ": p["valid_full"], "n U sạch": g("fill", "n_clean_U"),
                    "MAE fill": g("fill", "mae_clean_U"), "MAE PRE": g("PRE", "mae_clean_U"),
                    "MAE K1": g("K1", "mae_clean_U"), "MAE OOF": g("OOF", "mae_clean_U"),
                    "MAE OOF B_raw": g("OOF_raw", "mae_clean_U"), "MAE FULL": g("FULL", "mae_clean_U"),
                    "Δ OOF−fill": s["primary"]["per_person"].get(a),
                    "SSIM fill": g("fill", "ssim_clean_U"), "SSIM K1": g("K1", "ssim_clean_U"),
                    "SSIM OOF": g("OOF", "ssim_clean_U"), "SSIM FULL": g("FULL", "ssim_clean_U"),
                    "MAE_W K1": g("K1", "MAE_W"), "MAE_W OOF": g("OOF", "MAE_W"), "E_W OOF": g("OOF", "E_W"),
                    "bias_W OOF": g("OOF", "bias_W"), "sai số r_z K1": g("K1", "r_z_error"),
                    "sai số r_z OOF": g("OOF", "r_z_error"), "g_xy/POST OOF": g("OOF", "g_xy_ratio"),
                    "đường ghép OOF": g("OOF", "seam_error"), "tương phản W−vành OOF−POST": g("OOF",
                                                                                            "contrast_minus_post"),
                    "SD OOF K0": g("OOF", "sd_K0_clean"), "SD POST K0": g("fill", "sd_K0_clean_post"),
                    "phẳng (SD ≤ ngưỡng)": (None if g("OOF", "sd_K0_clean") is None or not p["valid"]
                                            else a in s["reject"].get("flat", [])),
                    "sai số r_z fill": g("fill", "r_z_error"), "clip OOF": g("OOF", "clip_rate"),
                    "đổi ngoài U OOF": g("OOF", "outside_U_changed"), "ID3 trong U: TB OOF": g("OOF", "id3_U_mean"),
                    "ID3 trong U: max OOF": g("OOF", "id3_U_max")})
    tables = [("Theo người · U sạch = U ∩ support trừ ID3 và vành 2 mm · Δ âm: OOF tốt hơn fill", per)]
    b = s["primary"]["bootstrap"]
    head = [{"nhóm": "tất cả", "n": b["n"], "NA": b["na"], "Δ TB": b["mean"], "CI95": _ci(b),
             "cải thiện": f"{s['primary']['improved']['improved']}/{s['primary']['improved']['n']}"}]
    for key, v in s["strata"].items():
        bb = v["bootstrap"]
        head.append({"nhóm": key, "n": bb["n"], "NA": bb["na"], "Δ TB": bb["mean"], "CI95": _ci(bb),
                     "cải thiện": f"{v['improved']['improved']}/{v['improved']['n']}"})
    for key, v in s["folds"].items():
        bb = v["bootstrap"]
        head.append({"nhóm": f"fold {key}", "n": bb["n"], "NA": bb["na"], "Δ TB": bb["mean"], "CI95": _ci(bb),
                     "cải thiện": f"{v['improved']['improved']}/{v['improved']['n']}"})
    tables.append((("Điểm chính Δ = MAE_U sạch(OOF) − MAE_U sạch(fill) · bootstrap ghép theo người 5.000 lần, "
                    "phân tầng 7/17 (khoảng mô tả: người cùng fold dùng chung mô hình)"), head))
    paired = [{"so sánh": k, "vai trò": v.get("role"), "n": v["bootstrap"]["n"], "TB": v["bootstrap"]["mean"],
               "CI95": _ci(v["bootstrap"]), "min": v["describe"]["min"], "max": v["describe"]["max"],
               "thiếu": ", ".join(v.get("missing", []))} for k, v in s["paired"].items()]
    g = s["g_xy"]
    paired.append({"so sánh": "g_xy OOF / POST (tỷ số trung bình)", "n": g["n"], "TB": g["ratio_of_means"],
                   "CI95": None, "min": None, "max": None})
    tables.append((("So sánh ghép theo người (OOF so K1 chỉ mô tả: K1 đã học cả 24 người; FULL so K1 là khớp trên "
                    "người đã thấy)"), paired))
    tables.append(("Điều kiện ITERATE (NA không bao giờ đạt)",
                   [{"điều kiện": c["condition"], "giá trị": c["value"], "ngưỡng": c["threshold"], "n": c["n"],
                     "cần n": c.get("need"), "đạt": c["pass"], "thiếu": ", ".join(c.get("missing", []))}
                    for c in s["conditions"]]))
    rj = s["reject"]
    tables.append(("Quyết định đề xuất (không bao giờ PROMOTE)",
                   [{"thua fill cả MAE và SSIM": rj["loses_to_fill_on_mae_and_ssim"],
                     "nền hằng": (f"{rj['constant_background']} (phẳng {rj['n_constant']} / có SD {rj['n_sd']} / "
                                  f"hợp lệ {rj['n_valid']})"),
                     "OOF hợp lệ": s["valid_oof"], "FULL hợp lệ": s["valid_full"], "K1 có": s["k1_available"],
                     "BLOCKED": s.get("blocked"), "đề xuất": s["decision"],
                     "lý do": "; ".join(s.get("reasons", []))}]))
    if s["invalid"]:
        tables.append(("Đơn vị không hợp lệ (ngoài U bị đổi, lẫn fold, sai nguồn hoặc tệp hỏng)",
                       [{"alias": a, "lý do": "; ".join(f"{k}: {', '.join(v)}" for k, v in r.items())}
                        for a, r in s["invalid"].items()]))
    tables.append(("K1 EXP041 (chỉ để so sánh) · " + str(result.get("k1_status")), result.get("k1", [])))
    tables.append(("Ca tệ nhất theo Δ (Δ lớn nhất)", s["worst"]))
    return tables
