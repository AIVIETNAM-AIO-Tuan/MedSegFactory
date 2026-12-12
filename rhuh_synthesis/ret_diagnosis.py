"""EXP-2026-019 Track A (session 1): why K1's image does not follow a residual-tumour (ID 3) label.

Card ``experiments/registry/EXP-2026-019.md`` (rev 3: Codex's two review rounds built in); settings
``configs/experiments/EXP-2026-019_trackA.json``. This module holds the CPU part: inputs (the control mask, slice
lists, regions, levels), the readouts and the frozen rule tables of D0-D4 and of the (a)/(b) reading. The Colab runner
is ``ret_diagnosis_run``.

- D0 splits r2's arm T into its prompt and mask parts: T_np keeps mask T and takes C's prompts.
- D1 adds mask contrast guidance against M_no3 (mask T with ID 3 set to 0), w in {4, 12} (``sampling``'s six rows).
  Under PARITY_DRIFT (phase P) D0 and D1 compare with the session's own T (T_w1) and C (C_rep) at the same seeds.
- D2 restores real post-op slices around their rET with the real label R or with N (R with ID 3 set to 0) fixed.
  Two states per case and start (C19-R2-03): the signal retention (R_KEPT / R_LOST, N_KEPT) picks the main start;
  LABEL_USED needs the label response, R_KEPT and the rim contrast. NA (a rim under 20 valid voxels, k_rt <= 0, a
  failed codec check) is never a negative: every count rule is evaluated with all NA cases as LABEL_USED and as not.
- D3 reads a mask from a fixed image (``sampling``'s ``fixed_image``) with empty prompts and the case's PRE channels.
  It needs no soft cavity (C19-R2-02).
- D4 (optional) restores pre-op slices with K1 and K1+E4 under E4's row conventions.

Every rule reads top down and the first matching row wins; BLOCKED, INCOMPLETE and INCONCLUSIVE come first. A case
whose value is missing (NA) is never counted as a negative: a label that could change with the missing cases is
INCONCLUSIVE. Synthetic scenario masks are conditions, not labels; real labels are expert (ID 2, ID 3) or rule-derived
(the soft cavity, ID 1). Nothing here names a patient; readings are screening diagnostics, not clinical findings.
"""
import json
import math
from pathlib import Path

import numpy as np

CONFIG = "configs/experiments/EXP-2026-019_trackA.json"
VERSION = "ret-diagnosis-trackA-rev3"
CAVITY_ID, OEDEMA_ID, RET_ID = 1, 2, 3
TAGS = ("INFERENCE_ONLY", "SCREENING_DIAGNOSTIC", "DEVELOPMENT_AND_TRAINING_CASES", "SYNTHETIC_SCENARIO_MASKS",
        "REAL_LABELS_EXPERT_OR_RULE_DERIVED", "NOT_CLINICALLY_VALIDATED")
STATUSES = ("BLOCKED", "INCOMPLETE", "INCONCLUSIVE")
PHASES = ("G", "V", "P", "D0", "D1", "D2", "D3", "D4")
D0_LABELS = ("BOTH", "PROMPT_GREYS", "MASK_GREYS", "NEITHER", "MIXED")
D1_LABELS = ("AMPLIFIES", "GLOBAL_SWITCH", "WEAK_DOSE", "NO_RESPONSE", "MIXED")
D2_RETENTION = ("R_KEPT", "R_LOST")
D2_NA = ("codec", "rim", "k_rt", "missing")  # why a D2 case is NA (never a negative)
D2_LABELS = ("LABEL_RESPONSE_TRAIN_AND_DEV", "LABEL_RESPONSE_TRAIN_ONLY", "LOW_LABEL_RESPONSE_IN_THIS_TEST",
             "LABEL_RESPONSE_TRAIN", "MIXED")
D3_LABELS = ("READS_RET", "READS_TRAIN_ONLY", "NO_READ", "MIXED")
D4_LABELS = ("CONTEXT_GATED", "PATH_WEAK_EVERYWHERE", "MIXED")


# ------------------------------------------------------------------------------------------------ config ----

def load_config(repo_root="."):
    cfg = json.loads((Path(repo_root) / CONFIG).read_text(encoding="utf-8"))
    validate_config(cfg)
    return cfg


def validate_config(cfg):
    """The frozen settings this module reads; refuses a config that would change a preregistered value."""
    if cfg.get("experiment") != "EXP-2026-019" or cfg.get("track") != "A" or cfg.get("version") != VERSION:
        raise ValueError("Not the EXP-2026-019 Track A config of this code version")
    if cfg["seeds"] != [11, 22, 33] or cfg["d2"]["seeds"] != [11, 22] or cfg["d3"]["seed"] != 11:
        raise ValueError("The seeds differ from the card's")
    if sorted(cfg["cases_pi"]) != ["V2", "V3", "V4", "V6", "V7"]:
        raise ValueError("n_Pi differs from the card's (V2, V3, V4, V6, V7)")
    if sorted(cfg["d1"]["weights"]) != [4, 12]:
        raise ValueError("D1's weights differ from the card's (4, 12)")
    d2 = cfg["d2"]
    if d2["t_starts"] != [401, 601, 801] or d2["t_main"] != 601 or d2["t_kept"] != 801 or d2["t_lost"] != 401:
        raise ValueError("D2's starts differ from the card's")
    if (d2["switch_cases"], d2["rim_min_voxels"], d2["rim_ratio"], d2["train_min"], d2["train_low_max"]) != (
            4, 20, 0.5, 5, 2):
        raise ValueError("D2's counts, rim floor or rim ratio differ from the card's")
    if not math.isclose(cfg["parent"]["calibration"]["delta"], 0.87216, abs_tol=0.0):
        raise ValueError("delta differs from calibration_v1's 0.87216")
    for key in ("block_p99_f", "flag_p99_f"):
        if not 0 < cfg["parity"][key] <= 0.10:
            raise ValueError(f"parity.{key} out of range")
    return cfg


def plan_summary(repo_root="."):
    """The planned units by phase from the frozen config (CPU, for the notebook and the command line)."""
    cfg = load_config(repo_root)
    n_pi, seeds = len(cfg["cases_pi"]), len(cfg["seeds"])
    d2, d3, d4 = cfg["d2"], cfg["d3"], cfg["d4"]
    d2_cases = d2["train_cases"] + d2["dev_cases"]
    return {"experiment": cfg["experiment"], "track": cfg["track"], "version": cfg["version"],
            "units": {"P": n_pi, "P_drift_extra": n_pi * seeds * len(cfg["parity"]["drift_arms"]) - n_pi,
                      "D0": n_pi * seeds, "D1": n_pi * seeds * len(cfg["d1"]["weights"]),
                      "D2_at_most": d2_cases * len(d2["t_starts"]) * len(d2["seeds"]) * 2,
                      "D3": d2_cases + d3["non_ret_cases"] + 7, "D4_if_E4": d4["cases"] * len(d4["seeds"]) * 2 * 2},
            "seeds": cfg["seeds"], "delta": delta(cfg), "estimates": cfg["estimates"]}


def delta(cfg):
    return float(cfg["parent"]["calibration"]["delta"])


# ------------------------------------------------------------------------------------------- the masks ----

def control_mask(mask_t):
    """M_no3: the scenario mask T with ID 3 set to background (0); every other voxel unchanged."""
    mask = np.asarray(mask_t)
    if mask.dtype.kind not in "iu":
        raise ValueError(f"A label map must hold integer IDs, got {mask.dtype}")
    return np.where(mask == RET_ID, 0, mask).astype(np.uint8)


def without_ret(label):
    """N (or N_pre): a label map with ID 3 set to background, as ``control_mask``."""
    return control_mask(label)


def largest_slices(area, k):
    """The ``k`` slice indices with the largest positive ``area`` (ties: the smaller index first), in slice order.

    Fewer than ``k`` slices with a positive area return them all (the caller records the shortfall)."""
    area = np.asarray(area)
    if area.ndim != 1:
        raise ValueError("area must be one value per slice")
    ranked = sorted((int(z) for z in np.flatnonzero(area > 0)), key=lambda z: (-int(area[z]), z))
    return sorted(ranked[: int(k)])


def ret_area(label):
    return (np.asarray(label) == RET_ID).sum(axis=(1, 2))


def core_area(pre_label):
    """The pre-op core (IDs 1 and 3, as ``cavity_targets``) per slice."""
    return np.isin(np.asarray(pre_label), (CAVITY_ID, RET_ID)).sum(axis=(1, 2))


def slice_list(kind, label_or_pre_label, k):
    """``(slices, areas)`` of one case for a D2/D3/D4 set: ``ret`` (post-op ID 3), ``core`` (pre-op core) or
    ``pre_ret`` (pre-op ID 3)."""
    area = {"ret": ret_area, "core": core_area, "pre_ret": ret_area}[kind](label_or_pre_label)
    slices = largest_slices(area, k)
    return slices, [int(area[z]) for z in slices]


# ----------------------------------------------------------------------------------------- the regions ----

def dilated(mask, spacing, radius_mm):
    from .evaluation import physical_dilation

    return physical_dilation(np.asarray(mask, bool), spacing, radius_mm)


def ret_region(label, valid, spacing, dilate_mm):
    """U_r: the real rET dilated by ``dilate_mm`` in 3D, inside the valid post-op voxels."""
    return dilated(np.asarray(label) == RET_ID, spacing, dilate_mm) & np.asarray(valid, bool)


def rim_region(label, valid, spacing, inner_mm, outer_mm):
    """The 1-3 mm rim around the rET: within ``outer_mm`` and beyond ``inner_mm``, inside the valid voxels, without
    any labelled voxel (the lesion, the oedema)."""
    ret = np.asarray(label) == RET_ID
    ring = dilated(ret, spacing, outer_mm) & ~dilated(ret, spacing, inner_mm)
    return ring & np.asarray(valid, bool) & (np.asarray(label) == 0)


def post_valid(arrays):
    return np.asarray(arrays["post_foreground"], bool) & np.asarray(arrays["post_support"], bool)


def levels_post(arrays):
    """The real post-op image's own level ``(mu, brain)``: the 10th percentile above 0 and the median of the valid
    post-op voxels (``residual_test.post_levels``, the session-0 convention)."""
    from .residual_test import post_levels

    return post_levels(arrays)


def levels_pre(arrays):
    """The pre-op image's own level ``(mu, brain)`` (``residual_test.pre_levels``)."""
    from .residual_test import pre_levels

    return pre_levels(arrays)


def to_f(values, levels):
    mu, brain = levels
    if not brain > mu:
        raise ValueError("The brain level must lie above mu")
    return (np.asarray(values, np.float64) - mu) / (brain - mu)


def _median(values, region):
    region = np.asarray(region, bool)
    if not region.any():
        return None
    picked = np.asarray(values, np.float64)[region]
    if not np.isfinite(picked).all():
        raise FloatingPointError("A non-finite value inside a readout region")
    return float(np.median(picked))


# ------------------------------------------------------------------------------------ D2 / D4 readouts ----

def slice_readouts(f_image, lesion, rim):
    """Per slice of a ``[N, H, W]`` f image: ``{"m": median over the lesion voxels, "rim": median over the rim,
    "k": m - rim}`` (None where a region is empty)."""
    out = []
    for z in range(len(f_image)):
        m = _median(f_image[z], lesion[z])
        r = _median(f_image[z], rim[z]) if rim is not None else None
        out.append({"m": m, "rim": r, "k": None if m is None or r is None else m - r})
    return out


def _pooled_median(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def d2_case_values(r_units, n_units, round_trip):
    """One case at one start: ``r_units``/``n_units`` map seed -> ``slice_readouts`` of R/N; ``round_trip`` the
    slice readouts of the real image through the VAE. Paired by slice and seed.

    c = median over (slice, seed) of m_R - m_N; m_X, k_X = medians over (slice, seed); m_rt, k_rt over slices.
    A missing slice value (an empty region) leaves that pair out; no pair at all gives None."""
    seeds = sorted(r_units)
    if sorted(n_units) != seeds:
        raise ValueError("R and N must share their seeds")
    pairs, m_r, m_n, k_r, k_n = [], [], [], [], []
    for seed in seeds:
        r_slices, n_slices = r_units[seed], n_units[seed]
        if len(r_slices) != len(n_slices) or len(r_slices) != len(round_trip):
            raise ValueError("R, N and the round trip must hold the same slices")
        for r, n in zip(r_slices, n_slices):
            if r["m"] is not None and n["m"] is not None:
                pairs.append(r["m"] - n["m"])
            m_r.append(r["m"])
            m_n.append(n["m"])
            k_r.append(r["k"])
            k_n.append(n["k"])
    return {"c": _pooled_median(pairs), "m_R": _pooled_median(m_r), "m_N": _pooled_median(m_n),
            "k_R": _pooled_median(k_r), "k_N": _pooled_median(k_n),
            "m_rt": _pooled_median([s["m"] for s in round_trip]), "k_rt": _pooled_median([s["k"] for s in round_trip]),
            "pairs": len(pairs)}


def paired_c(r_units, n_units):
    """D4's c_pre (and D2's c without the reference): the median over (slice, seed) of m_R - m_N, from
    ``slice_readouts`` of R and N per seed; ``(c, pairs)``, c None without a pair."""
    if sorted(r_units) != sorted(n_units):
        raise ValueError("R and N must share their seeds")
    pairs = []
    for seed in sorted(r_units):
        if len(r_units[seed]) != len(n_units[seed]):
            raise ValueError("R and N must hold the same slices")
        pairs += [r["m"] - n["m"] for r, n in zip(r_units[seed], n_units[seed])
                  if r["m"] is not None and n["m"] is not None]
    return _pooled_median(pairs), len(pairs)


def d2_case_state(values, d, *, rim_voxels, codec_pass=True, rim_min_voxels=20, rim_ratio=0.5):
    """One case at one start (card rev 3, C19-R2-03), two states computed apart:

    - signal retention (absolute): ``retention`` R_KEPT when m_R >= m_rt - d, else R_LOST; ``n_kept`` when
      m_N >= m_rt - d (the rET stays bright without its label);
    - label response: ``label_response`` when c >= d;
    - ``label_used``: c >= d and R_KEPT and k_R >= ``rim_ratio`` * k_rt (True / False), or None with ``na`` naming
      why: ``codec`` (phase V failed, locked before sampling), ``rim`` (fewer than ``rim_min_voxels`` valid rim
      voxels over the case's slices), ``k_rt`` (k_rt <= 0 or none), ``missing`` (a value it needs is missing).

    NA is never a negative. A state that its values do not give is None."""
    out = {"retention": None, "n_kept": None, "label_response": None, "label_used": None, "na": None,
           "rim_voxels": rim_voxels}
    if not codec_pass:
        out["na"] = "codec"
        return out
    keys = ("c", "m_R", "m_N", "m_rt", "k_R", "k_rt")
    c, m_r, m_n, m_rt, k_r, k_rt = (None if values is None else values.get(key) for key in keys)
    if m_rt is not None and m_r is not None:
        out["retention"] = "R_KEPT" if m_r >= m_rt - d else "R_LOST"
    if m_rt is not None and m_n is not None:
        out["n_kept"] = bool(m_n >= m_rt - d)
    if c is not None:
        out["label_response"] = bool(c >= d)
    if rim_voxels is None or rim_voxels < rim_min_voxels:
        out["na"] = "rim"
    elif k_rt is None or k_rt <= 0:
        out["na"] = "k_rt"
    elif out["label_response"] is False or out["retention"] == "R_LOST":
        out["label_used"] = False
    elif out["label_response"] is None or out["retention"] is None or k_r is None:
        out["na"] = "missing"
    else:
        out["label_used"] = bool(k_r >= rim_ratio * k_rt)
    return out


def d2_main_t(train_states_601, cfg):
    """The main start from the retention state only (locked rule): 601; 801 when at least 4 of 7 in-sample cases
    are N_KEPT at 601 (too little noise to test); 401 when at least 4 are R_LOST at 601; both: 601 with the flag
    T_SELECTION_CONFLICT. An NA case (or one without the state) counts on neither side. Returns ``(t, flags)``."""
    rule = cfg["d2"]
    counted = [s for s in train_states_601.values() if s is not None and s["na"] is None]
    kept = sum(s["n_kept"] is True for s in counted) >= rule["switch_cases"]
    lost = sum(s["retention"] == "R_LOST" for s in counted) >= rule["switch_cases"]
    if kept and lost:
        return rule["t_main"], ["T_SELECTION_CONFLICT"]
    if kept:
        return rule["t_kept"], []
    if lost:
        return rule["t_lost"], []
    return rule["t_main"], []


def _d2_table(train_used, dev_used, cfg, dev_blocked):
    """The card's D2 table for one count of LABEL_USED cases (no NA left); first match wins."""
    rule = cfg["d2"]
    if dev_blocked:
        if train_used >= rule["train_min"]:
            return "LABEL_RESPONSE_TRAIN"
        if train_used <= rule["train_low_max"]:
            return "LOW_LABEL_RESPONSE_IN_THIS_TEST"
        return "MIXED"
    if train_used >= rule["train_min"] and dev_used == rule["dev_cases"]:
        return "LABEL_RESPONSE_TRAIN_AND_DEV"
    if train_used >= rule["train_min"] and dev_used == 0:
        return "LABEL_RESPONSE_TRAIN_ONLY"
    if train_used <= rule["train_low_max"]:
        return "LOW_LABEL_RESPONSE_IN_THIS_TEST"
    return "MIXED"


def d2_reading(train, dev, cfg, *, dev_blocked=False, status=None):
    """D2's label at the main start. ``train``/``dev`` map case -> ``label_used`` (True, False, or None for NA).

    The table is evaluated twice, every NA case as LABEL_USED and then as not; different labels give INCONCLUSIVE
    with the flag NA_SENSITIVE. A dev case absent from ``dev`` (not NA: missing) gives INCONCLUSIVE, never 0/2.
    ``dev_blocked`` (no reproducible soft cavity for the validation cases) leaves the three train-only labels.
    ``labels_over_na_counts`` lists, for the report only, every label some split of the NA cases would give."""
    out = {"label": status, "flags": [], "na_as_used": None, "na_as_not": None, "labels_over_na_counts": None}
    if status:
        return out
    rule = cfg["d2"]
    if len(train) != rule["train_cases"] or (not dev_blocked and len(dev) != rule["dev_cases"]):
        out.update(label="INCONCLUSIVE", flags=["MISSING_CASE"])
        return out
    groups = [list(train.values()), [] if dev_blocked else list(dev.values())]
    used = [sum(v is True for v in group) for group in groups]
    na = [sum(v is None for v in group) for group in groups]
    as_used = _d2_table(used[0] + na[0], used[1] + na[1], cfg, dev_blocked)
    as_not = _d2_table(used[0], used[1], cfg, dev_blocked)
    out.update(na_as_used=as_used, na_as_not=as_not,
               labels_over_na_counts=sorted({_d2_table(used[0] + a, used[1] + b, cfg, dev_blocked)
                                             for a in range(na[0] + 1) for b in range(na[1] + 1)}))
    if as_used != as_not:
        out.update(label="INCONCLUSIVE", flags=["NA_SENSITIVE"])
    else:
        out["label"] = as_used
    return out


def d2_label(train, dev, cfg, *, dev_blocked=False, status=None):
    """The label alone of ``d2_reading``."""
    return d2_reading(train, dev, cfg, dev_blocked=dev_blocked, status=status)["label"]


# ---------------------------------------------------------------------------------------------------- D3 ----

def pooled_dice(read, truth):
    """Dice of two boolean stacks pooled over all their voxels; None when both are empty."""
    read, truth = np.asarray(read, bool), np.asarray(truth, bool)
    total = int(read.sum()) + int(truth.sum())
    return None if total == 0 else 2.0 * int((read & truth).sum()) / total


def spurious_ml(read_labels, voxel_ml, region=None):
    """Per slice, the read ID-3 volume (ml) on slices whose real label holds no ID 3 (inside ``region``)."""
    read = np.asarray(read_labels) == RET_ID
    if region is not None:
        read = read & np.asarray(region, bool)
    return [round(float(s.sum()) * voxel_ml, 6) for s in read]


def d3_label(train, dev, spurious, cfg, *, status=None):
    """D3's label. ``train``/``dev`` map case -> pooled ID-3 Dice or None (missing); ``spurious`` the read ID-3 ml of
    every non-rET slice (None when that set is incomplete). Every selected case counts (the VAE check only splits
    the report), and D3 needs no soft cavity, so the dev part runs whatever happens to D2's (C19-R2-02). A missing
    case is never a failed read: a label that the missing train cases could change is INCONCLUSIVE, and once the
    train part reaches its count a missing dev case gives INCONCLUSIVE, never 0/2 (as D2's rule)."""
    if status:
        return status
    rule = cfg["d3"]
    if len(train) != rule["train_cases"]:
        return "INCONCLUSIVE"
    reads = sum(v is not None and v >= rule["dice_min"] for v in train.values())
    missing = sum(v is None for v in train.values())
    if reads + missing <= rule["train_low_max"]:
        return "NO_READ"
    if reads < rule["train_min"]:
        could_flip = reads + missing >= rule["train_min"] or reads <= rule["train_low_max"]
        return "INCONCLUSIVE" if missing and could_flip else "MIXED"
    if len(dev) != rule["dev_cases"] or any(v is None for v in dev.values()):
        return "INCONCLUSIVE"
    if sum(v >= rule["dice_min"] for v in dev.values()) < rule["dev_cases"]:
        return "READS_TRAIN_ONLY"
    if spurious is None or not len(spurious):
        return "INCONCLUSIVE"
    return "READS_RET" if float(np.median(spurious)) <= rule["spurious_max_ml"] else "MIXED"


# ---------------------------------------------------------------------------------------------------- D0 ----

def _get(units, arm, seed, *path):
    value = units.get((arm, int(seed)))
    for key in path:
        if value is None:
            return None
        value = value.get(key)
    return value


def _mean(values):
    """The seed mean, or None when a seed lacks the value (card 017's pooling)."""
    if not values or any(v is None for v in values):
        return None
    return float(np.mean(values))


def _diff(a, b):
    return None if a is None or b is None else a - b


def _lift(own, own_ctrl, base, base_ctrl):
    """Card 017's local lift of one seed: (own - base) on Pi minus the positive part of the same on Pi_ctrl."""
    g, gc = _diff(own, base), _diff(own_ctrl, base_ctrl)
    return None if g is None or gc is None else g - max(gc, 0.0)


def d0_values(units, seeds):
    """One case: ``units`` maps (arm, seed) -> ``skeleton_fixes.unit_metrics`` for arms T and C (r2's; under
    PARITY_DRIFT this session's T_w1 and C_rep, passed under the names T and C) and T_np (this run). Conditional
    effects on Kc_T, paired by seed: prompt = L_T - L_T_np, mask = L_T_np - L_C; the same for m(Pi) and for each
    arm's local lift over C (card 017's Delta_Pi - max(Delta_ctrl, 0))."""
    pick = lambda arm, *path: [_get(units, arm, s, *path) for s in seeds]
    level = {arm: pick(arm, "medians", "Kc_T") for arm in ("T", "T_np", "C")}
    m_pi = {arm: pick(arm, "labels", "m_pi") for arm in ("T", "T_np", "C")}
    ctrl = {arm: pick(arm, "medians", "Pi_ctrl") for arm in ("T", "T_np", "C")}
    lift = {arm: [_lift(a, b, c, d) for a, b, c, d in zip(m_pi[arm], ctrl[arm], m_pi["C"], ctrl["C"])]
            for arm in ("T", "T_np")}
    return {"L_T": _mean(level["T"]), "L_T_np": _mean(level["T_np"]), "L_C": _mean(level["C"]),
            "prompt_effect": _mean([_diff(a, b) for a, b in zip(level["T"], level["T_np"])]),
            "mask_effect": _mean([_diff(a, b) for a, b in zip(level["T_np"], level["C"])]),
            "m_pi_T": _mean(m_pi["T"]), "m_pi_T_np": _mean(m_pi["T_np"]), "m_pi_C": _mean(m_pi["C"]),
            "m_pi_prompt_effect": _mean([_diff(a, b) for a, b in zip(m_pi["T"], m_pi["T_np"])]),
            "m_pi_mask_effect": _mean([_diff(a, b) for a, b in zip(m_pi["T_np"], m_pi["C"])]),
            "lift_T": _mean(lift["T"]), "lift_T_np": _mean(lift["T_np"])}


def d0_label(rows, cfg, *, status=None):
    """D0 on n_Pi = 5, k = 4 (``rows``: case -> ``d0_values``)."""
    if status:
        return status
    rule = cfg["d0"]
    usable = [r for r in rows.values() if r.get("prompt_effect") is not None and r.get("mask_effect") is not None]
    if len(rows) != rule["n"] or len(usable) != rule["n"]:
        return "INCONCLUSIVE"
    t, k = rule["threshold_f"], rule["k"]
    prompt = [r["prompt_effect"] > t for r in usable]
    mask = [r["mask_effect"] > t for r in usable]
    if sum(a and b for a, b in zip(prompt, mask)) >= k:
        return "BOTH"
    if sum(prompt) >= k:
        return "PROMPT_GREYS"
    if sum(mask) >= k:
        return "MASK_GREYS"
    if not any(prompt) and not any(mask):
        return "NEITHER"
    return "MIXED"


# ---------------------------------------------------------------------------------------------------- D1 ----

def d1_values(units, base, control, seeds, cfg):
    """One case at one w: ``units`` maps seed -> metrics of T_w, ``base`` seed -> metrics of the paired T (r2's, or
    T_w1 under PARITY_DRIFT), ``control`` seed -> metrics of the paired C (r2's, or C_rep under PARITY_DRIFT). Per
    seed, then the seed mean:
    g = m_Tw(Pi) - m_T(Pi), g_ctrl on Pi_ctrl, l = g - max(g_ctrl, 0), c = L_Tw - L_T on Kc_T."""
    def per(source, *path):
        out = []
        for seed in seeds:
            value = source.get(seed)
            for key in path:
                value = None if value is None else value.get(key)
            out.append(value)
        return out

    m_w, m_t = per(units, "labels", "m_pi"), per(base, "labels", "m_pi")
    c_w, c_t = per(units, "medians", "Pi_ctrl"), per(base, "medians", "Pi_ctrl")
    l_w, l_t, l_c = per(units, "medians", "Kc_T"), per(base, "medians", "Kc_T"), per(control, "medians", "Kc_T")
    g = [_diff(a, b) for a, b in zip(m_w, m_t)]
    g_ctrl = [_diff(a, b) for a, b in zip(c_w, c_t)]
    local = [None if a is None or b is None else a - max(b, 0.0) for a, b in zip(g, g_ctrl)]
    level, versus_c = _mean(l_w), _mean([_diff(a, b) for a, b in zip(l_w, l_c)])
    guard = cfg["d1"]["guard"]
    return {"m_Tw": _mean(m_w), "g": _mean(g), "g_ctrl": _mean(g_ctrl), "l": _mean(local),
            "c": _mean([_diff(a, b) for a, b in zip(l_w, l_t)]), "L_Tw": level, "L_Tw_minus_C": versus_c,
            "keeps_cavity_vs_C": (level is not None and versus_c is not None and level <= guard["level_f"]
                                  and versus_c <= guard["delta_f"]),
            "b3": _mean(per(units, "labels", "b3")),
            "u_bright_delta_ml": _mean([_diff(a, b) for a, b in zip(per(units, "labels", "u_bright_ml"),
                                                                    per(base, "labels", "u_bright_ml"))]),
            "saturated_share_max": max((v for v in per(units, "saturated_share") if v is not None), default=None),
            "m_Tw_by_seed": m_w}


def d1_label(rows, cfg, *, status=None):
    """D1 over n_Pi (``rows``: case -> {w: ``d1_values``}); the first matching row wins."""
    if status:
        return status
    rule = cfg["d1"]
    k, weights = rule["k"], sorted(rule["weights"])
    low, high = weights[0], weights[-1]
    needed = ("m_Tw", "l", "c")
    usable = {case: r for case, r in rows.items()
              if all(w in r and all(r[w].get(key) is not None for key in needed) for w in weights)}
    if len(rows) != rule["n"] or len(usable) != rule["n"]:
        return "INCONCLUSIVE"
    a = rule["amplify"]
    for w in weights:
        if sum(r[w]["m_Tw"] >= a["m_min_f"] and r[w]["l"] >= a["local_min_f"] and r[w]["c"] <= a["cavity_max_f"]
               for r in usable.values()) >= k:
            return "AMPLIFIES"
    s = rule["global_switch"]
    if sum(r[high]["c"] > s["cavity_min_f"] and r[high]["l"] < s["local_max_f"] for r in usable.values()) >= k:
        return "GLOBAL_SWITCH"
    if sum(r[high]["l"] >= rule["weak_dose"]["local_min_f"] and r[high]["l"] > r[low]["l"]
           for r in usable.values()) >= k:
        return "WEAK_DOSE"
    if sum(r[high]["l"] < rule["no_response"]["local_max_f"] for r in usable.values()) >= k:
        return "NO_RESPONSE"
    return "MIXED"


def d1_flags(rows, cfg):
    """OVERBRIGHT, NEW_BRIGHT and SATURATED (flags only; they never change the label)."""
    flags = cfg["d1"]["flags"]
    over = sorted({case for case, r in rows.items() for w, v in r.items()
                   if v.get("m_Tw") is not None and v["m_Tw"] > flags["overbright_f"]})
    new = {}
    for w in sorted(cfg["d1"]["weights"]):
        hit = sorted(case for case, r in rows.items() if w in r and r[w].get("u_bright_delta_ml") is not None
                     and r[w]["u_bright_delta_ml"] >= flags["new_bright_ml"])
        if len(hit) >= flags["new_bright_cases"]:
            new[str(w)] = hit
    saturated = sorted({case for case, r in rows.items() for w, v in r.items()
                        if v.get("saturated_share_max") is not None
                        and v["saturated_share_max"] > flags["saturated_share"]})
    return {"OVERBRIGHT": over, "NEW_BRIGHT": new, "SATURATED": saturated}


def saturated_share(image, region):
    """The share of ``region`` voxels at the ceiling of the image range (value 1 after the uint16 storage)."""
    region = np.asarray(region, bool)
    if not region.any():
        return None
    values = np.asarray(image, np.float64)[region]
    return float((values >= 1.0 - 0.5 / 65535.0).mean())


# ---------------------------------------------------------------------------------------------------- D4 ----

def d4_label(c_pre, cfg, *, status=None):
    """D4 on the 6 validation cases (``c_pre``: case -> K1+E4's c_pre or None)."""
    if status:
        return status
    rule, d = cfg["d4"], delta(cfg)
    if len(c_pre) != rule["cases"]:
        return "INCONCLUSIVE"
    above = sum(v is not None and v >= d for v in c_pre.values())
    below = sum(v is not None and v < d for v in c_pre.values())
    missing = sum(v is None for v in c_pre.values())
    if above >= rule["min_cases"]:
        return "CONTEXT_GATED"
    if below >= rule["min_cases"]:
        return "PATH_WEAK_EVERYWHERE"
    return "INCONCLUSIVE" if missing else "MIXED"


# ------------------------------------------------------------------------------------ the (a)/(b) reading ----

READINGS = {
    "a": "leans (a): a response to ID 3, only weak",
    "a_slight": "leans slightly (a): a response, not enough",
    "b": "leans (b): no general response to rET on the cavity wall seen",
    "scenario": "leans scenario mismatch: a response on real cavities, not on skeleton cavities",
    "mixed": "MIXED: read case by case",
}


def combined(d1, d2):
    """The card's (a)/(b) table: a suggestion for the next step, not a causal conclusion. A BLOCKED, INCOMPLETE or
    INCONCLUSIVE input passes through; anything the table does not list is MIXED."""
    for value in (d1, d2):
        if value in STATUSES:
            return {"reading": value, "key": None}
    if d1 == "AMPLIFIES" and d2 in ("LABEL_RESPONSE_TRAIN_AND_DEV", "LABEL_RESPONSE_TRAIN_ONLY"):
        key = "a"
    elif d1 == "WEAK_DOSE":
        key = "a_slight"
    elif d1 in ("NO_RESPONSE", "GLOBAL_SWITCH") and d2 in ("LABEL_RESPONSE_TRAIN_ONLY",
                                                          "LOW_LABEL_RESPONSE_IN_THIS_TEST"):
        key = "b"
    elif d1 in ("NO_RESPONSE", "GLOBAL_SWITCH") and d2 == "LABEL_RESPONSE_TRAIN_AND_DEV":
        key = "scenario"
    else:
        key = "mixed"
    return {"reading": READINGS[key], "key": key}


# --------------------------------------------------------------------------------- parity, VAE, statuses ----

def p99_abs(a, b, region):
    """P99 of |a - b| over ``region`` (phase P, both in f); None for an empty region; raises on a non-finite value."""
    region = np.asarray(region, bool)
    if not region.any():
        return None
    delta = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))[region]
    if not np.isfinite(delta).all():
        raise FloatingPointError("A non-finite value inside the parity region")
    return float(np.percentile(delta, 99))


def parity_decision(p99_by_case, cfg):
    """Phase P: the largest per-case P99 |delta f| of T_w1 against r2's T. Above ``block_p99_f`` D0 and D1 are
    BLOCKED; above ``flag_p99_f`` PARITY_DRIFT (C19-R2-01: the session regenerates T_w1 and C at every seed, and D0
    and D1 compare with these same-session, same-seed units only). A missing case blocks."""
    rule = cfg["parity"]
    if len(p99_by_case) != len(cfg["cases_pi"]) or any(v is None for v in p99_by_case.values()):
        return {"status": "BLOCKED", "max_p99_f": None, "why": "a case lacks its parity value"}
    worst = max(p99_by_case.values())
    status = ("BLOCKED" if worst > rule["block_p99_f"] else "PARITY_DRIFT" if worst > rule["flag_p99_f"] else "PASS")
    return {"status": status, "max_p99_f": float(worst), "by_case": dict(sorted(p99_by_case.items()))}


def codec_check(requested_r, decoded_r, decoded_n, cfg):
    """Phase V for one D2 case (selected slices, working grid): ID-3 Dice of R pooled over the slices >= 0.8, and
    the ID-3 that N decodes anywhere on them <= 5% of R's rET area (the stricter reading of session 0's rule, whose
    in-piece share is reported too)."""
    rule = cfg["vae"]
    ret = np.asarray(requested_r) == RET_ID
    dice = pooled_dice(np.asarray(decoded_r) == RET_ID, ret)
    area = int(ret.sum())
    spurious = int((np.asarray(decoded_n) == RET_ID).sum())
    share = None if area == 0 else spurious / area
    in_piece = None if area == 0 else float((np.asarray(decoded_n) == RET_ID)[ret].mean())
    ok = dice is not None and dice >= rule["id3_dice_min"] and share is not None and share <= rule["n_spurious_max"]
    return {"R_id3_dice": dice, "rET_pixels": area, "N_id3_pixels": spurious, "N_spurious_share": share,
            "N_in_piece_share": in_piece, "pass": bool(ok)}


def unit_status(planned, completed):
    """``"BLOCKED"`` when a planned unit failed, ``"INCOMPLETE"`` when one has not run, else None. ``completed``
    maps a unit key to its status."""
    states = [completed.get(key) for key in planned]
    if any(s == "FAILED" for s in states):
        return "BLOCKED"
    if any(s != "COMPLETE" for s in states):
        return "INCOMPLETE"
    return None


def denominators(attempted, codec_pass, na):
    """``{"attempted", "codec_pass", "na"}`` with the case lists behind them (never a bare count)."""
    return {"attempted": len(attempted), "codec_pass": len(codec_pass), "na": len(na),
            "cases": {"attempted": sorted(attempted), "codec_pass": sorted(codec_pass), "na": sorted(na)}}
