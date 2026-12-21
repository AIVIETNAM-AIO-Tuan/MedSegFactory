"""R1 scoring and the decision of card EXP043 §5 (recomputed from the SAVED files with the EXP041 scoring code).

Per person and output: ``k1r041_output.metrics`` (SSIM 7³ fully in Omega, MAE, Dice ID1 weak / ID2 / ID3, FP mL and
components, contrast to the 1-3 mm ID0 shell on I and on B) plus the §5.2 readings on W: E_W = mean_W max(I - POST, 0),
the signed mean, MAE_W, P95 of the positive residual, SD and in-plane / Z gradient magnitude (so darkening or
flattening is not rewarded), MAE on K0, U and the alpha boundary band. Primary: Δ = E_W(R1, H0) - E_W(R0, H0) per
person, mean over people with a stratified person bootstrap (5,000, seed 2026, 7/17). The observed h is chosen AFTER
both h were generated (TRAIN reference). Piece recall: one-to-one 26-connected matching by overlap (descending), then
reference ID, then generated ID, over the 14 reference pieces (pieces cut by F kept; ID3 outside F = FN).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from ..r12 import stats as ST

STRUCTURE = np.ones((3, 3, 3), bool)


def _mean(x):
    x = np.asarray(x, np.float64)
    return float(x.mean()) if x.size else None


def w_readings(image, post, w, base):
    if not w.any():
        return {k: None for k in ("E_W", "signed_W", "MAE_W", "P95_W", "sd_W", "sd_W_post", "grad_xy_W",
                                  "grad_xy_W_post", "grad_z_W", "grad_z_W_post", "change_vs_base_W")}
    r = image[w].astype(np.float64) - post[w]
    pos = np.maximum(r, 0)

    def grads(v):
        gz, gy, gx = np.gradient(v.astype(np.float64))
        return float(np.hypot(gy, gx)[w].mean()), float(np.abs(gz)[w].mean())

    gi, gp = grads(image), grads(post)
    return {"E_W": float(pos.mean()), "signed_W": float(r.mean()), "MAE_W": float(np.abs(r).mean()),
            "P95_W": float(np.percentile(pos, 95)), "sd_W": float(image[w].std()), "sd_W_post": float(post[w].std()),
            "grad_xy_W": gi[0], "grad_xy_W_post": gp[0], "grad_z_W": gi[1], "grad_z_W_post": gp[1],
            "change_vs_base_W": float(np.abs(image[w].astype(np.float64) - base[w]).mean())}


def region_mae(image, post, mask):
    return float(np.abs(image[mask].astype(np.float64) - post[mask]).mean()) if mask.any() else None


def piece_match(labels, expert, support):
    """One-to-one matching of 26-connected ID3 pieces (§5.2). Returns recall over reference pieces and the rows."""
    ref, nr = ndimage.label((expert == 3), STRUCTURE)
    gen, ng = ndimage.label((labels == 3) & support, STRUCTURE)
    if nr == 0:
        return {"pieces": 0, "matched": 0, "recall": None, "rows": []}
    both = (ref > 0) & (gen > 0)
    pairs, sizes = (np.unique(np.stack([ref[both], gen[both]], 1), axis=0, return_counts=True)
                    if both.any() else (np.zeros((0, 2), int), np.zeros(0, int)))
    order = sorted(range(len(sizes)), key=lambda i: (-int(sizes[i]), int(pairs[i][0]), int(pairs[i][1])))
    used_r, used_g, rows = set(), set(), {}
    for i in order:
        r, g = int(pairs[i][0]), int(pairs[i][1])
        if r in used_r or g in used_g:
            continue
        used_r.add(r)
        used_g.add(g)
        rows[r] = {"overlap": int(sizes[i]), "gen": g}
    sizes_r = np.bincount(ref.ravel(), minlength=nr + 1)
    out = [{"piece": r, "voxels": int(sizes_r[r]), "matched": r in rows, **rows.get(r, {})} for r in range(1, nr + 1)]
    return {"pieces": nr, "matched": len(rows), "recall": len(rows) / nr, "rows": out, "generated_pieces": int(ng)}


def score_output(image, labels, ref, *, clip=False):
    """All per-output readings; ``ref`` = dict(base, pre, post, expert, soft, F, support, W, K0, U, alpha)."""
    from ..k1r041_output import metrics

    img = np.clip(image, 0, 1).astype(np.float32) if clip else image
    base = ref["base"]
    if clip:
        base_c = np.clip(base, 0, 1).astype(np.float32)
        img = np.where(ref["F"], img, base_c).astype(np.float32)
        base = base_c
    m = metrics(img, labels, base, ref["pre"], ref["post"], ref["expert"], ref["soft"], ref["F"], ref["support"])
    omega = ref["F"] & ref["support"]
    m.update(w_readings(img, ref["post"], ref["W"], base))
    band = (ref["alpha"] > 0) & (ref["alpha"] < 1) & omega
    m.update(mae_K0=region_mae(img, ref["post"], ref["K0"] & omega), mae_U=region_mae(img, ref["post"],
                                                                                        ref["U"] & omega),
             mae_band=region_mae(img, ref["post"], band),
             outside_F_max=float(np.abs(img[~ref["F"]] - base[~ref["F"]]).max()) if (~ref["F"]).any() else 0.0,
             id3_voxels=int((labels == 3).sum()), finite=bool(np.isfinite(img).all()))
    m["pieces"] = piece_match(labels, ref["expert"], ref["support"])
    return m


def k1_readings(ref):
    """The same W and Omega readings on the K1 background itself (E_W(K1), MAE_W(K1), SSIM/MAE Omega of K1)."""
    from ..k1r041_output import _ssim

    omega = ref["F"] & ref["support"]
    base = ref["base"]
    out = w_readings(base, ref["post"], ref["W"], base)
    out.update(_ssim((base,), ref["post"], omega, names=("ssim",)))
    out["mae"] = region_mae(base, ref["post"], omega)
    return out


def response(img0, lab0, img1, lab1, ref):
    """MRI H1 - H0 at the NEW ID3 (ID3 with h=1 that was not ID3 with h=0, inside F) and on the rest of W."""
    f = ref["F"]
    gained = (lab1 == 3) & (lab0 != 3) & f
    rest = ref["W"] & ~gained
    d = img1.astype(np.float64) - img0
    new = float(d[gained].mean()) if gained.any() else None
    other = float(d[rest].mean()) if rest.any() else None
    return {"new_id3_voxels": int(gained.sum()), "dMRI_new": new, "dMRI_W_rest": other,
            "determined": new is not None and other is not None,
            "new_above_W": None if new is None or other is None else bool(new > other)}


def scenario_reading(labels, image, image_h0, ref, voxel_mm, direction_vectors):
    """D scenarios: pieces, largest diameter, projections of (largest piece centroid - K0 centroid) in mm."""
    lab, n = ndimage.label((labels == 3) & ref["F"], STRUCTURE)
    out = {"pieces": int(n)}
    if n == 0:
        return {**out, "largest_diameter_mm": None, "projections_mm": None, "missed": True,
                "dMRI_piece_vs_H0": None, "dMRI_W_rest_vs_H0": None}
    sizes = np.bincount(lab.ravel())[1:]
    k = int(np.flatnonzero(sizes == sizes.max())[0]) + 1
    piece = lab == k
    centroid = np.argwhere(piece).mean(0)
    origin = np.argwhere(ref["K0"]).mean(0)
    offset = (centroid - origin) * np.asarray(voxel_mm, float)
    proj = {name: float(offset @ np.asarray(v, float)) for name, v in direction_vectors.items()}
    d = image.astype(np.float64) - image_h0
    rest = ref["W"] & ~piece
    return {**out, "largest_voxels": int(sizes.max()), "largest_diameter_mm": float((6 * sizes.max() / math.pi)
                                                                                    ** (1 / 3)),
            "offset_zyx_mm": [float(v) for v in offset], "projections_mm": proj, "missed": False,
            "inside_F": bool(not (piece & ~ref["F"]).any()),
            "dMRI_piece_vs_H0": float(d[piece].mean()), "dMRI_W_rest_vs_H0": float(d[rest].mean()) if rest.any()
            else None}


def pairing_check(images, labels, ref):
    """Matched vs swapped masks between seeds of one person/scenario: contrast to the ID0 shell with the own mask vs
    the mean over the other seeds' masks. Returns rows with ``matched_higher`` (None = not determined)."""
    from ..k1r041_output import _contrast

    omega = ref["F"] & ref["support"]
    seeds = sorted(images)
    rows = []
    for s in seeds:
        own, _ = _contrast(images[s], ref["base"], labels[s], omega)
        others = [_contrast(images[s], ref["base"], labels[o], omega)[0] for o in seeds if o != s]
        others = [v for v in others if v is not None]
        swapped = float(np.mean(others)) if others else None
        rows.append({"seed": s, "own": own, "swapped": swapped,
                     "matched_higher": None if own is None or swapped is None else bool(own > swapped)})
    return rows


# ------------------------------------------------------------------------------------------- decision ----

ROSTER = tuple(f"TR{i:02d}" for i in range(1, 25))
# Readings §5.3 needs from every person of a stratum before any decision (ITERATE or REJECT) is drawn.
REQUIRED = {"all": ("delta", "delta_clip", "E_W_R1_H0", "E_W_R0_H0", "MAE_W_R1_H0", "MAE_W_K1", "ssim_R1_obs",
                    "ssim_K1", "mae_R1_obs", "mae_K1", "h_separates"),
            "positive": ("dice3_R1_obs", "dice3_R0_obs", "piece_recall_R1", "piece_recall_R0"),
            "negative": ("fp3_ml_R1_H0", "fp3_ml_R0_H0")}


def missing_readings(people, n_positive):
    """{reading: [aliases]} of the §5.3 readings that are missing (absent people count as missing everywhere)."""
    out = {}
    absent = [a for a in ROSTER if a not in people]
    if absent:
        out["người"] = absent
    strata = {a: ("positive" if r.get("h_obs") else "negative") for a, r in people.items()}
    if sum(v == "positive" for v in strata.values()) != n_positive:
        out["số người dương"] = [f"{sum(v == 'positive' for v in strata.values())} ≠ {n_positive}"]
    for group, keys in REQUIRED.items():
        for key in keys:
            lack = [a for a, r in sorted(people.items()) if (group == "all" or strata[a] == group)
                    and r.get(key) is None]
            if lack or absent:
                out[key] = lack + absent
    return out


def r0_complete(people):
    """R0 is paired only when BOTH h of R0 were read and scored for every person of the roster."""
    return all(a in people and {"H0", "H1"} <= set(people[a].get("R0_scored", ())) for a in ROSTER)


def _at_least(hits, unknown, need):
    """Tri-state of 'hits >= need' when ``unknown`` more persons could still be hits (None = not determined)."""
    if hits >= need:
        return True
    return False if hits + unknown < need else None


def _majority(true, determined, unknown, min_cases):
    """Tri-state of 'determined >= min_cases and true > determined / 2' when ``unknown`` persons are not read yet
    (each could become determined either way or stay undetermined)."""
    if determined >= min_cases and true > (determined + unknown) / 2:
        return True
    if determined + unknown < min_cases or true + unknown <= (determined + unknown) / 2:
        return False
    return None


def control_benefit(people, it):
    """The locked control conditions of §5.3: ID3 separates H1 > H0 in >= 18/24, and the MRI response at the new ID3
    is above the rest of W in the majority of the determined persons with >= 12 determined. Each is True/False/None
    (None: missing H0/H1 pairs leave it open). The benefit exists when either holds, is absent when both fail, and is
    undetermined otherwise (REJECT then becomes INCONCLUSIVE)."""
    sep_known = [r["h_separates"] for r in people.values() if r.get("h_separates") is not None]
    sep_unknown = len(ROSTER) - len(sep_known)
    separation = _at_least(sum(bool(v) for v in sep_known), sep_unknown, it["h_separation_min"])
    read = [r for r in people.values() if r.get("response_determined") is not None]
    det = [r for r in read if r["response_determined"]]
    response = _majority(sum(bool(r.get("response_new_above_W")) for r in det), len(det), len(ROSTER) - len(read),
                         it["response_min_cases"])
    benefit = True if (separation is True or response is True) else (
        False if (separation is False and response is False) else None)
    return {"separation": separation, "response": response, "benefit": benefit,
            "h_separates": f"{sum(bool(v) for v in sep_known)}/{len(sep_known)} (chưa đọc {sep_unknown})",
            "response_determined": len(det), "response_new_above_W": sum(bool(r.get("response_new_above_W"))
                                                                          for r in det)}


def decide(people, cfg, *, main_complete, r0_complete, invalid_units):
    """§5.3. ``people`` {alias: row with h_obs and the per-model readings}. Returns the decision and every check.

    Both ITERATE and REJECT need the complete main table first: 48/48 valid main pairs, R0 paired for both h of all
    24, no invalid unit and every required reading present (``REQUIRED``). Otherwise the decision is INCONCLUSIVE with
    the missing readings and aliases. Auxiliary pairs, seeds 22/33 and D scenarios never enter this decision."""
    it = cfg["score"]["iterate"]
    n_positive = len(cfg["data"]["positive"])
    strata = {a: ("positive" if r["h_obs"] else "negative") for a, r in people.items()}
    delta = {a: r.get("delta") for a, r in people.items()}
    boot = ST.person_bootstrap(delta, strata, draws=int(cfg["score"]["bootstrap"]), seed=int(cfg["score"]["seed"]))
    better = ST.improved(delta, lower_is_better=True)
    delta_clip = {a: r.get("delta_clip") for a, r in people.items()}
    boot_clip = ST.person_bootstrap(delta_clip, strata, draws=int(cfg["score"]["bootstrap"]),
                                    seed=int(cfg["score"]["seed"]))

    def mean_of(key, which=None):
        vals = [r[key] for a, r in people.items() if r.get(key) is not None and (which is None or strata[a] == which)]
        return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

    mae_w_r1, n1 = mean_of("MAE_W_R1_H0")
    mae_w_k1, _ = mean_of("MAE_W_K1")
    ssim_r1, _ = mean_of("ssim_R1_obs")
    ssim_k1, _ = mean_of("ssim_K1")
    mae_r1, _ = mean_of("mae_R1_obs")
    mae_k1, _ = mean_of("mae_K1")
    dice_r1, nd = mean_of("dice3_R1_obs", "positive")
    dice_r0, _ = mean_of("dice3_R0_obs", "positive")
    rec_r1, _ = mean_of("piece_recall_R1", "positive")
    rec_r0, _ = mean_of("piece_recall_R0", "positive")
    fp_r1, _ = mean_of("fp3_ml_R1_H0", "negative")
    fp_r0, _ = mean_of("fp3_ml_R0_H0", "negative")
    control = control_benefit(people, it)
    w_count = sum(1 for r in people.values() if r.get("E_W_R1_H0") is not None)
    missing = missing_readings(people, n_positive)
    complete = bool(main_complete) and bool(r0_complete) and not invalid_units and not missing

    def le(a, b, tol=0.0):
        return None if a is None or b is None else bool(a <= b + tol)

    checks = {
        "48/48 cặp chính hợp lệ": bool(main_complete), "R0 ghép đủ (cả H0 và H1)": bool(r0_complete),
        "số đo bắt buộc đủ mẫu số": not missing,
        "W đo được đủ 24": w_count == len(people) == 24,
        "TB Δ ≤ −0,03": None if boot["mean"] is None else bool(boot["mean"] <= it["delta_max"]),
        "giảm ở ≥16/24": better["improved"] >= it["improved_min"],
        "MAE_W H0 ≤ K1 + 0,02": le(mae_w_r1, mae_w_k1, it["mae_w_vs_k1"]),
        "SSIM h khớp ≥ K1 − 0,01": le(ssim_k1, ssim_r1, it["ssim_mae_vs_k1"]),
        "MAE Ω h khớp ≤ K1 + 0,01": le(mae_r1, mae_k1, it["ssim_mae_vs_k1"]),
        "Dice rET ≥ R0 + 0,02": None if dice_r1 is None or dice_r0 is None else bool(dice_r1 >= dice_r0
                                                                                       + it["dice_gain_vs_r0"]),
        "recall mảnh không giảm": le(rec_r0, rec_r1),
        "FP H0 17 âm không tăng": le(fp_r1, fp_r0),
        "ID3 H1>H0 ở ≥18/24": control["separation"],
        "đáp ứng MRI ID3 mới > W còn lại (đa số, ≥12 ca)": control["response"],
    }
    summary = {"delta": boot, "delta_clip": boot_clip, "improved": better, "MAE_W_R1_H0": mae_w_r1,
               "MAE_W_K1": mae_w_k1, "ssim_R1_obs": ssim_r1, "ssim_K1": ssim_k1, "mae_R1_obs": mae_r1,
               "mae_K1": mae_k1, "dice3_R1_obs": dice_r1, "dice3_R0_obs": dice_r0, "n_dice": nd,
               "piece_recall_R1": rec_r1, "piece_recall_R0": rec_r0, "fp3_ml_R1_H0_neg": fp_r1, "fp3_ml_R0_H0_neg": fp_r0,
               "control": control, "n_W": w_count, "n_r1_h0": n1, "missing": missing, "complete": complete}
    reasons = []
    if invalid_units:
        reasons.append(f"{len(invalid_units)} đơn vị vô hiệu: {sorted(invalid_units)}")
    if missing:
        reasons.append("thiếu số đo bắt buộc: " + "; ".join(f"{k} ({len(v)}: {v})" for k, v in missing.items()))
    ci_cross = boot["lo"] is not None and boot["lo"] < 0 < boot["hi"]
    clip_flip = (boot["mean"] is not None and boot_clip["mean"] is not None
                 and np.sign(boot["mean"]) != np.sign(boot_clip["mean"]))
    w_and_dice_worse = (complete and boot["mean"] is not None and boot["mean"] > 0 and dice_r1 is not None
                        and dice_r0 is not None and dice_r1 < dice_r0)
    if complete and all(v is True for v in checks.values()) and not ci_cross and not clip_flip:
        decision = "ITERATE"
    elif w_and_dice_worse and control["benefit"] is False:
        decision = "REJECT"
        reasons.append("W và Dice cùng tệ hơn R0 ở trung bình, cả hai điều kiện điều khiển §5.3 đều không đạt")
    else:
        decision = "INCONCLUSIVE"
        if not complete:
            reasons.append("bảng chính chưa đủ mẫu số: không kết luận ITERATE hay REJECT")
        if w_and_dice_worse:
            reasons.append("W và Dice cùng tệ hơn R0 nhưng " + ("có lợi ích điều khiển (đánh đổi)" if control["benefit"]
                                                             else "lợi ích điều khiển chưa xác định"))
        if ci_cross:
            reasons.append("CI 95% của Δ chính bao cả lợi và hại")
        if clip_flip:
            reasons.append("Δ đổi dấu khi cắt [0,1] hai bên")
        failed = [k for k, v in checks.items() if v is not True]
        if failed:
            reasons.append("chưa đạt / thiếu mẫu số: " + "; ".join(failed))
    return {"decision": decision, "checks": checks, "summary": summary, "reasons": reasons,
            "note": "Ngưỡng kỹ thuật mới để quyết định bước kế, chưa có ý nghĩa lâm sàng; không PROMOTE, không mở "
                    "DEV/TEST. REJECT 'hai luồng sụp hoàn toàn' cần xem ảnh, không tự động. Lợi ích điều khiển = một "
                    "trong hai điều kiện điều khiển §5.3 đạt; REJECT chỉ khi cả hai được xác định là không đạt."}
