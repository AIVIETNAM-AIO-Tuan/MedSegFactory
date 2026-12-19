"""EXP031 §2/§5. Descriptive TRAIN summaries and paired patient contrasts.

Each input table contains one case reading per person in one posterior mode.
The caller evaluates completeness and the V gate. A missing experiment arm
contributes no comparison. Never pool modes or slices as independent cases.
"""

import math

import numpy as np

SEED = 20261214
RESAMPLES = 20_000
CONTRASTS = (
    ("D2_A0", "D2_F"), ("HR_F", "D2_F"),
    *((f"{path}_{loss}", f"D2_{loss}") for path in ("HR", "Z3") for loss in ("A0", "A1")),
    *((f"{path}_A1", f"{path}_A0") for path in ("D2", "HR", "Z3")),
)


def _mean(values):
    present = [float(v) for v in values if v is not None]
    if not all(map(math.isfinite, present)):
        raise ValueError("Non-finite case metric")
    return math.fsum(present) / len(present) if present else None


def _dice(row):
    # As in metrics.codec_gate, positives with undefined Dice contribute zero.
    if not row["positive"]:
        return None
    return 0.0 if row["id3_dice"] is None else row["id3_dice"]


def _summary(rows):
    tp, fp, fn = (sum(int(r["counts"][key]) for r in rows) for key in ("tp", "fp", "fn"))
    z = [r["image"].get("z_profile", {}) for r in rows]
    pieces = [p for r in rows for p in r.get("pieces", [])]
    positive = sum(bool(r["positive"]) for r in rows)
    return {
        "n": len(rows), "positive": positive, "negative": len(rows) - positive,
        "id3_dice": _mean(_dice(r) for r in rows),
        "id1_dice": _mean(r.get("id1_dice") for r in rows),
        "id2_dice": _mean(r.get("id2_dice") for r in rows),
        "image_mae_valid": _mean(r["image"]["mae_valid"] for r in rows),
        "z_profile": {key: _mean(v.get(key) for v in z)
                      for key in ("mean_abs_deviation", "max_abs_deviation")},
        "z_mae": _mean(r["image"].get("z_mae") for r in rows),
        "kappa": _mean((r.get("cavity", {}).get("decoded") or {}).get("kappa") for r in rows),
        "tp": tp, "fp": fp, "fn": fn,
        "fp_negative": sum(int(r["counts"]["fp"]) for r in rows if not r["positive"]),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "volume_ratio": (tp + fp) / (tp + fn) if tp + fn else None,
        "pieces": len(pieces), "matched": sum(bool(p["matched"]) for p in pieces),
        "merges": sum(int(r.get("piece_counts", {}).get("merges", 0)) for r in rows),
        "splits": sum(int(r.get("piece_counts", {}).get("splits", 0)) for r in rows),
    }


def _paired(a, b, metric):
    # Align the people before resampling. Use the same patient draws for equal n.
    diffs = []
    for alias in sorted(a):
        if a[alias]["positive"] != b[alias]["positive"]:
            raise ValueError("Patient positivity changed between arms")
        x, y = metric(a[alias]), metric(b[alias])
        if x is not None and y is not None:
            diffs.append(float(x) - float(y))
    n = len(diffs)
    mean = _mean(diffs)
    ci = None
    if n >= 2:
        draws = np.random.default_rng(SEED).integers(n, size=(RESAMPLES, n))
        samples = np.asarray(diffs)[draws].mean(axis=1)
        ci = np.quantile(samples, [0.025, 0.975]).tolist()
    return {"n": n, "mean": mean, "ci": ci}


def summarize(tables, roles):
    """Return JSON-ready arithmetic means by stratum and within-mode paired CIs.

    tables[arm][mode] is a list of metrics.codec_case_reading rows with
    counts={tp, fp, fn} on the full grid excluding unknown voxels. roles is
    the EXP030 role map. Precision, recall and volume ratio pool voxel counts.
    Z statistics average per-patient summaries with equal patient weights.
    """
    groups = {name: sorted(roles[name]) for name in ("FIT22", "CHECK2")}
    groups["pooled"] = sorted(groups["FIT22"] + groups["CHECK2"])
    if len(set(groups["pooled"])) != len(groups["pooled"]):
        raise ValueError("Duplicate alias in role map")
    arms, index, paired = {}, {}, {}
    for arm, modes in tables.items():
        arms[arm] = {}
        for mode, rows in modes.items():
            cases = {row["alias"]: row for row in rows}
            if len(cases) != len(rows) or sorted(cases) != groups["pooled"]:
                raise ValueError(f"Expected one row per locked person in {arm}/{mode}")
            index[arm, mode] = cases
            arms[arm][mode] = {name: _summary([cases[k] for k in cohort]) for name, cohort in groups.items()}

    for a, b in CONTRASTS:
        for mode in sorted(tables.get(a, {}).keys() & tables.get(b, {}).keys()):
            left, right = index[a, mode], index[b, mode]
            paired.setdefault(f"{a}-{b}", {})[mode] = {
                "id3_dice": _paired(left, right, _dice),
                "image_mae_valid": _paired(left, right, lambda r: r["image"]["mae_valid"]),
                "fp": _paired(left, right, lambda r: r["counts"]["fp"]),
            }
    return {
        "arms": arms, "paired": paired,
        "bootstrap": {"seed": SEED, "resamples": RESAMPLES, "ci_level": 0.95,
                      "method": "Exploratory percentile CI of mean patient differences, first minus second, "
                                "pooled TRAIN per mode. Dice uses positive people only. FP is voxels per person. "
                                "No CI for fewer than two people."},
    }
