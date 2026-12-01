"""EXP-2026-011 session 0 r2: the residual sized as a share k of the whole pre-op core (redesign (b)).

The card's section "Session 0 r2" holds the design; the settings are ``configs/experiments/EXP-2026-011_r2.json`` over
the ``session0`` block of ``EXP-2026-011.json``. Everything is session 0's (``residual_test``): the slab, the level
start, the arms, the seeds, the cavity value, the VAE-check limits, the readouts, delta and the R/N rule. Two things
change:

- the residual volume is ``k`` x the whole pre-op core (IDs 1 and 3), on the frozen grid; the same seed grows nested
  pieces, so a larger ``k`` holds the smaller one's pieces;
- a patient that cannot carry a share (fewer than ``min_piece_voxels`` piece voxels inside the slab and the support, or
  a failed VAE check of R and N at that share) is NA for that share instead of blocking the session. A reading needs
  ``min_patients`` patients from both cohorts.

Part A samples k = 3% (R, N), arm B for every patient (the replay of ``test_r1``) and arm A08 for V1; part B samples
1% and 8% (R, N). Scenario pieces are synthetic labels, never ground truth, and nothing here names a patient.
"""
import numpy as np

from .codec import CLASS_IDS, decode_mask_channels
from .controls import frame_spacing
from .residual_test import (ARM_NAMES, ARMS, CAVITY_ID, ENHANCING_ID, _dice, _f, add_soft_sources, composed_image,
                            decoded_masks, image_readouts, pre_levels, readout_regions, reference_readouts,
                            replay_problems, rn_decision, session_inputs, session_problems)
from .scaffold import core_mask

RESIDUAL_ARMS = ("R", "N")


def share_name(k):
    """``k03`` for 3%: the share's tag in stack names and records."""
    pct = 100.0 * float(k)
    if abs(pct - round(pct)) > 1e-9 or not 0 < round(pct) < 100:
        raise ValueError(f"The share {k} is not a whole percentage")
    return f"k{int(round(pct)):02d}"


def core_ml(arrays):
    """The whole pre-op core (IDs 1 and 3) in ml, on the frame's spacing."""
    voxel_ml = float(np.prod(frame_spacing(arrays["frame_affine"]))) / 1000.0
    return float(core_mask(arrays["pre_label"]).sum()) * voxel_ml


# ------------------------------------------------------------------------------------------------ inputs ----

def share_inputs(arrays, s0, r2, d2, rank, k):
    """``residual_test.session_inputs`` with the residual volume set to ``k`` x the whole pre-op core.

    The pieces are seeded inside the slab with seed ``scenario_seed_base + rank`` (as r1) and grown to the target.
    ``inputs["share"]`` records the share, the core and the target volume.
    """
    rs = r2["residual_scenario"]
    if k not in rs["k_grid"]:
        raise ValueError(f"The share {k} is not on the frozen grid {rs['k_grid']}")
    if rs["seed_region"] != "slab":
        raise ValueError("Session 0 seeds the pieces inside the slab")
    core = core_ml(arrays)
    if not core > 0:
        raise ValueError("The patient has no pre-op core")
    test_cfg = dict(s0, residual_scenario={"scenario_seed_base": rs["scenario_seed_base"], "n_pieces": rs["n_pieces"],
                                           "volume_ml": float(k) * core})
    inputs = session_inputs(arrays, test_cfg, d2, rank, cavity_value=s0["cavity_value"], ring_mm=s0["ring_mm"])
    inputs["share"] = {"k": float(k), "name": share_name(k), "core_ml": core, "target_ml": float(k) * core}
    return inputs


# ------------------------------------------------------------------------------------------- VAE check ----

def split_vae_check(vae, sampler, sources, rule, parts, *, batch=8):
    """Session 0's VAE check with the same limits, split into the parts an arm needs.

    ``parts`` holds ``"cavity"`` (A08: the ID-1 channel's mean absolute error against p) and/or ``"residual"`` (R and
    N: Dice of R's decoded ID 3 against the pieces, N's false ID 3 on the pieces, R's ID-1 error). Both parts together
    give the numbers and the verdict of ``residual_test.vae_check``.
    """
    id1 = tuple(CLASS_IDS).index(CAVITY_ID)
    names = (["A08"] if "cavity" in parts else []) + (["R", "N"] if "residual" in parts else [])
    decoded = {name: decoded_masks(vae, sampler.mask_sources[f"soft_{name}"], batch=batch) for name in names}

    def id1_mae(name):
        p = np.asarray(sources[name][1])
        unit = np.clip(decoded[name][:, id1] / 2.0 + 0.5, 0.0, 1.0)
        return None if not (p > 0).any() else float(np.abs(unit[p > 0] - p[p > 0]).mean())

    out = {}
    if "cavity" in parts:
        mae = id1_mae("A08")
        out["cavity"] = {"A08_id1_mae": mae, "pass": bool(mae is not None and mae <= rule["id1_mae_max"])}
    if "residual" in parts:
        labels = {name: decode_mask_channels(decoded[name]) for name in ("R", "N")}
        pieces = np.asarray(sources["R"][0]) == ENHANCING_ID
        row = {"pieces_grid_pixels": int(pieces.sum()), "R_id3_dice": _dice(labels["R"] == ENHANCING_ID, pieces),
               "N_false_id3_share": None if not pieces.any() else float((labels["N"] == ENHANCING_ID)[pieces].mean()),
               "R_id1_mae": id1_mae("R")}
        row["pass"] = bool(row["R_id3_dice"] is not None and row["R_id3_dice"] >= rule["id3_dice_min"]
                           and row["N_false_id3_share"] is not None
                           and row["N_false_id3_share"] <= rule["n_false_id3_max"]
                           and row["R_id1_mae"] is not None and row["R_id1_mae"] <= rule["id1_mae_max"])
        out["residual"] = row
    return out


# ---------------------------------------------------------------------------------------------- the run ----

def stack_name(tag, share, arm, seed):
    """R and N depend on the share; A08 and B do not (B is ``test_r1``'s arm, A08 has no pieces)."""
    return f"{tag}_{share}_{arm}_seed{seed}.npz" if arm in RESIDUAL_ARMS else f"{tag}_{arm}_seed{seed}.npz"


def run_share(arrays, inputs, *, models, text_config, seeds, starts, batch, cfg, stack_dir, tag, arms,
              min_piece_voxels, progress=None):
    """One patient at one share: the checks, then every runnable arm and seed, each image saved, with its readouts.

    R and N are NA (not sampled) below ``min_piece_voxels`` piece voxels inside the support, or when their VAE check
    fails; A08 is NA when its own check fails; B always runs. Returns ``{"share", "pieces_voxels", "vae_check", "na",
    "references", "seeds"}``.
    """
    from pathlib import Path

    from .e_eval import _sample
    from .localized_wiring import SlabSampler
    from .pilot import save_stack

    unknown = set(arms) - set(ARM_NAMES)
    if unknown:
        raise ValueError(f"Unknown arms {sorted(unknown)}")
    say = progress or (lambda *_: None)
    m = models
    if m["codec"] != "class_separated_rgb":
        raise ValueError("The soft cavity channel is defined for the class-separated codec only")
    sampler = SlabSampler(inputs, arrays, vae=m["vae"], encode_text=m["encode_text"], text_config=text_config,
                          codec=m["codec"], crop_mm=m["crop_mm"], out_px=m["out_px"], device=m["device"], batch=batch)
    sources = add_soft_sources(sampler, inputs, m["vae"], batch=batch)
    regions = readout_regions(sampler, arrays, inputs, cfg["false_bright"]["stable_mm"])
    pieces_voxels = int(regions["pieces"].sum())
    share = inputs["share"]["name"]
    na, parts = {}, []
    if set(RESIDUAL_ARMS) & set(arms):
        if pieces_voxels < min_piece_voxels:
            na["residual"] = f"{pieces_voxels} piece voxels inside the slab and the support (< {min_piece_voxels})"
        else:
            parts.append("residual")
    if "A08" in arms:
        parts.append("cavity")
    check = split_vae_check(m["vae"], sampler, sources, cfg["vae_check"], parts, batch=batch) if parts else {}
    if "residual" in check and not check["residual"]["pass"]:
        na["residual"] = "the VAE check of R and N failed"
    if "cavity" in check and not check["cavity"]["pass"]:
        na["cavity"] = "the VAE check of A08 failed"
    runnable = [arm for arm in ARM_NAMES if arm in arms
                and not (arm in RESIDUAL_ARMS and "residual" in na) and not (arm == "A08" and "cavity" in na)]
    out = {"share": inputs["share"], "pieces_voxels": pieces_voxels, "vae_check": check, "na": na,
           "arms": runnable, "references": reference_readouts(arrays, inputs, regions, cfg), "seeds": {}}
    say(f"{share}: {pieces_voxels} piece voxels; checks {check}; NA {na or 'none'}; sampling {runnable}")
    levels = pre_levels(arrays)
    for seed in seeds:
        row = {"batch_pairs": {}}
        for arm in runnable:
            result, batch = _sample(sampler, ARMS[arm], seed, unet=m["unet"], scheduler=m["scheduler"], starts=starts,
                                    num_inference_steps=m["num_inference_steps"], guidance_scale=m["guidance_scale"],
                                    batch=batch, label=arm)
            save_stack(Path(stack_dir) / stack_name(tag, share, arm, seed), result["images"], result["masks"])
            row[arm] = image_readouts(composed_image(sampler, inputs, result["images"]), levels, regions, cfg,
                                      inputs["spacing"])
            row["batch_pairs"][arm] = batch
        out["seeds"][str(seed)] = row
        if runnable:
            say(f"{share} seed {seed}: " + ", ".join(f"{arm} core {row[arm]['core']:.4f}" for arm in runnable))
    return out


# --------------------------------------------------------------------------------------------- decisions ----

def share_reading(patients, share, s0, r2, seeds):
    """The R/N reading at one share over ``patients`` (``{label: {"cohort", "level", "shares": {name: run}}}``).

    NA patients are listed with their reasons. BLOCKED when a patient that is not NA lacks a seed, an arm or a finite
    value; NA when fewer than ``min_patients`` patients, or not both cohorts, have a value; otherwise r1's rule
    (``residual_test.rn_decision``) on the patients with a value.
    """
    reading_rule = r2["reading"]
    na, usable = {}, {}
    for label, entry in sorted(patients.items()):
        run = entry["shares"].get(share)
        if run is None:
            na[label] = "not sampled at this share"
        elif "residual" in run["na"]:
            na[label] = run["na"]["residual"]
        else:
            usable[label] = {"cohort": entry["cohort"], "level": entry["level"], "pieces_voxels": run["pieces_voxels"],
                             "vae_check": {"pass": run["vae_check"]["residual"]["pass"]}, "seeds": run["seeds"]}
    out = {"share": share, "na": na, "n": len(usable)}
    problems = session_problems({"patients": usable}, seeds, s0, arms=RESIDUAL_ARMS)
    if problems:
        return dict(out, decision="BLOCKED", reason="; ".join(problems))
    cohorts = {entry["cohort"] for entry in usable.values()}
    if len(usable) < reading_rule["min_patients"] or (reading_rule["both_cohorts"] and len(cohorts) < 2):
        return dict(out, decision="NA", reason=f"{len(usable)} patients with a value, cohorts {sorted(cohorts)}")
    return dict(out, **rn_decision({"patients": usable}, s0, seeds))


def b_replay(patients, items, test_record, s0, seeds):
    """Arm B of every patient against ``test_r1``'s K1 arm B (r1's replay check); problems include a missing B."""
    rows, missing = {}, []
    for label, entry in sorted(patients.items()):
        run = entry["shares"].get(entry["b_share"])
        seeds_run = {} if run is None else run["seeds"]
        for seed in seeds:
            if "B" not in seeds_run.get(str(seed), {}):
                missing.append(f"{label} seed {seed}: arm B missing")
        rows[label] = {"seeds": {s: {"B": row["B"]} for s, row in seeds_run.items() if "B" in row}}
    if missing:
        return missing, None
    return replay_problems({"items": items, "patients": rows}, test_record, s0["replay_tolerance"])


def part_a_decision(patients, items, test_record, s0, r2, seeds):
    """Part A's decision for part 1 (E4), by the card: the replay, then the reading at the primary share.

    PASS: E4 is not trained. FAIL: part 1 is frozen and run. INCONCLUSIVE: part 1 is also run. NA at the primary share,
    a failed replay, a missing arm or a non-finite value: BLOCKED.
    """
    primary = share_name(r2["residual_scenario"]["primary_k"])
    replay, largest = b_replay(patients, items, test_record, s0, seeds)
    reading = share_reading(patients, primary, s0, r2, seeds)
    if replay:
        decision, reason = "BLOCKED", "the replay of test_r1's arm B: " + "; ".join(replay)
    elif reading["decision"] in ("BLOCKED", "NA"):
        decision, reason = "BLOCKED", f"the reading at {primary}: {reading['decision']} ({reading.get('reason')})"
    else:
        decision, reason = reading["decision"], None
    part1 = {"PASS": "not trained", "FAIL": "frozen and run", "INCONCLUSIVE": "also run"}.get(decision, "blocked")
    return {"decision": decision, "reason": reason, "part1_e4": part1, "primary_share": primary,
            "replay": {"problems": replay, "largest_gap": largest}, "readings": {primary: reading}}


def part_b_readings(patients, s0, r2, seeds):
    """Part B's readings at the other shares: the dose response, which decides nothing."""
    primary = share_name(r2["residual_scenario"]["primary_k"])
    names = [share_name(k) for k in r2["residual_scenario"]["k_grid"] if share_name(k) != primary]
    return {name: share_reading(patients, name, s0, r2, seeds) for name in names}


def cavity_values(entry, level, seeds):
    """B - A08 at the core (f units), mean over seeds; None if a seed lacks either arm."""
    values = []
    for seed in seeds:
        row = entry["seeds"].get(str(seed), {})
        if "A08" not in row or "B" not in row:
            return None
        values.append(_f(row["B"]["core"], level) - _f(row["A08"]["core"], level))
    return float(np.mean(values))


def later_record(r1_record, part_a_patients, v1_label="V1"):
    """r1's patients with V1 (BLOCKED in r1, never sampled) replaced by part A's A08 and B at the primary share.

    Every arm and readout of V2 to V7 is r1's own; only A08, B and the references are read from it later.
    """
    patients = {label: entry for label, entry in r1_record["patients"].items() if label != v1_label}
    entry = part_a_patients[v1_label]
    run = entry["shares"][entry["b_share"]]
    if "cavity" in run["na"]:
        return {"patients": patients, "excluded": {v1_label: run["na"]["cavity"]}}
    seeds = {s: {arm: row[arm] for arm in ("A08", "B")} for s, row in run["seeds"].items()}
    patients[v1_label] = {"cohort": entry["cohort"], "level": entry["level"], "seeds": seeds,
                          "references": run["references"]}
    return {"patients": patients, "excluded": {}}


def later_readings(r1_record, part_a_patients, test_record, s0, seeds, v1_label="V1"):
    """Read after part B's readings are written (card): Gate 1, the false-bright check and B - A08 over r1's V2 to V7
    plus part A's V1. Descriptive; decides nothing about E4. The bright reference is the calibration r1 recomputed.

    r1's own rule applies to that calibration (``residual_test.calibration_matches``: delta, the two medians and the
    counts within 1e-4 of the frozen values). Its values hash may differ from the frozen one by last-digit rounding
    between machines, as r1 printed ("values hash DIFFERENT (recorded)"); that is recorded, not refused."""
    from .residual_test import calibration_matches, calibration_values_sha256, false_bright_reading, gate1_reading

    cal = r1_record["calibration"]
    problems = calibration_matches(cal, s0["calibration"])
    if problems:
        raise ValueError(f"r1's calibration differs from the frozen one: {problems}")
    values_sha256, frozen_sha256 = calibration_values_sha256(cal), s0["calibration"]["values_sha256"]
    check = {"matches": True, "values_sha256": values_sha256, "frozen_values_sha256": frozen_sha256,
             "hash_equal": values_sha256 == frozen_sha256}
    merged = later_record(r1_record, part_a_patients, v1_label)
    record = {"patients": merged["patients"]}
    test_k1 = test_record["results"]["K1"]["patients"]
    cavity, ratios = {}, {}
    for label, entry in sorted(merged["patients"].items()):
        value = cavity_values(entry, entry["level"], seeds)
        cavity[label] = value
        hard = np.mean([_f(v["B"], entry["level"]) - _f(v["A"], entry["level"])
                        for v in test_k1[label]["seeds"].values()])
        ratios[label] = None if value is None or not hard else float(value / hard)
    usable = [v for v in cavity.values() if v is not None]
    return {"patients": sorted(merged["patients"]), "excluded": merged["excluded"], "calibration_check": check,
            "gate1": gate1_reading(record, s0, seeds),
            "false_bright": false_bright_reading(record, cal["bright_reference"]["values"], s0, seeds),
            "cavity_at_08": {"b_minus_a08": cavity, "mean_b_minus_a08": float(np.mean(usable)) if usable else None,
                             "ratio_to_test_r1": ratios}}


__all__ = ["RESIDUAL_ARMS", "b_replay", "cavity_values", "core_ml", "later_readings", "later_record",
           "part_a_decision", "part_b_readings", "run_share", "share_inputs", "share_name", "share_reading",
           "split_vae_check", "stack_name"]
