"""Fixed plan of EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2 (card §4, §8-§12, §16).

CPU only and model-free: the versioned config contract, the P1 condition list, the trajectory units
of P2/P3/P4/P5, the pre-registered comparisons, the P1 intervention selection rule, the budget
ledger and the figure levels fixed from PRE. Nothing here reads an output to choose a threshold;
every threshold comes from the config, which ``load_config`` checks against the card.

Unit "templates" name one sampling recipe (initializer, anchor, edit field, t, schedule, noise, CFG,
z-TV, condition intervention, weights); ``instantiate`` binds a template to a case and a seed.
"""
import copy
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import generator_diagnosis_r2_decision as DE
from . import generator_diagnosis_r2_regions as RR

CONFIG = "configs/experiments/EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2.json"
VERSION = "generator-diagnosis-r2-v1"
BUNDLE_SHA256 = "76145a026134267e3cdd4c78a0121bd36466645e6ce07b0a0a1d82dbe9ab20c8"
SALT = "EXP014-DIAG-R2-20261207|"
P2_ARMS = {"B-FP": ("FILL", "PRE"), "B-FO": ("FILL", "POST_VALID"), "B-FR": ("FILL", "RELEASE"),
           "B-OP": ("ORACLE", "PRE"), "B-OO": ("ORACLE", "POST_VALID"), "B-OR": ("ORACLE", "RELEASE")}
CODE = {"FILL": "F", "ORACLE": "O"}
TRAIN_ARMS = ("T0", "T1", "T2", "T3", "U0", "U1")
BUDGET_LINES = ("p2_p3_seed11", "p2_sealed", "floor_replay", "p4_endpoint", "seed_check", "bridge", "replication")
FULL_VOLUME_LINES = ("p2_p3_seed11", "p2_sealed", "p4_endpoint", "seed_check", "bridge", "replication")

REGISTERED = (
    (("version",), VERSION),
    (("experiment",), "EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2"),
    (("scope",), "TRAIN_DIAGNOSTIC_BOUNDED_UPDATES_NOT_PRODUCTION"),
    (("parent", "experiment"), "EXP-2026-014-A1-IMAGE-ONLY"),
    (("parent", "run_tag"), "image_only_r2"),
    (("parent", "drive_run"), ["EXP-2026-014", "image_only"]),
    (("parent", "checkpoint_step"), 500),
    (("parent", "tv_run_tag"), "image_only_tv_r2"),
    (("parent", "tv_drive_run"), ["EXP-2026-014", "image_only_ztv"]),
    (("parent", "tv_config"), "configs/experiments/EXP-2026-014-A1-IMAGE-ONLY-TV.json"),
    (("parent", "k1_drive_run"), ["EXP-2026-010", "train"]),
    (("parent", "r1_run_tag"), "generator_diagnostics_r1"),
    (("parent", "r1_drive_run"), ["EXP-2026-014", "generator_diagnostics"]),
    (("parent", "r1_backend_commit"), "4195cf380fffd8d726623ffa46c13214284a8f2f"),
    (("parent", "bundle_sha256"), BUNDLE_SHA256),
    (("output", "drive_run"), ["EXP-2026-014", "generator_diagnosis_r2"]),
    (("pilots",), ["T16", "T15"]),
    (("cohort", "train_cases"), 24), (("cohort", "salt"), SALT), (("cohort", "per_group"), 3),
    (("cohort", "total"), 6), (("cohort", "minimum"), 4), (("cohort", "eligible_anchor_status"), "PLACED"),
    (("regions", "cell"), 8), (("regions", "band_edges_mm"), [3.0, 6.0, 12.0]),
    (("regions", "f_small_margin_mm"), 5.0), (("regions", "min_voxels"), 500),
    (("defaults", "seed"), 11), (("defaults", "rho"), 0.9), (("defaults", "t_start"), 501),
    (("defaults", "num_inference_steps"), 50), (("defaults", "expected_suffix_steps"), 26),
    (("defaults", "guidance"), 1.0), (("defaults", "batch"), 2), (("defaults", "z_tv"), "OFF"),
    (("seeds", "screen"), 11), (("seeds", "sealed"), [22, 33]), (("seeds", "all"), [11, 22, 33]),
    (("tolerances", "known_noise_relative_l2"), 1e-05), (("tolerances", "parity_relative_l2"), 1e-05),
    (("tolerances", "parity_max_abs"), 1e-05), (("tolerances", "preserve_max_abs"), 1e-06),
    (("tolerances", "baseline_mae_min"), 1e-08),
    (("floor", "multiplier"), 5.0), (("floor", "replay_arms"), ["B-FP", "B-OP"]),
    (("effects", "mae_relative_reduction"), 0.1), (("effects", "ssim3d_gain"), 0.03),
    (("effects", "guard_relative_increase"), 0.05), (("effects", "condition_outside_edit"), 0.05),
    (("effects", "f_small_distinct_max_kept"), 0.95),
    (("p1", "quantiles"), [0.2, 0.4, 0.6, 0.8]), (("p1", "slices_per_case"), 16), (("p1", "band_mm"), 6.0),
    (("p1", "slice_salt"), SALT + "P1-SLICES|"), (("p1", "cells"), ["F-P", "O-P", "F-O", "O-O"]),
    (("p1", "timesteps"), [501, 301]), (("p1", "seeds"), [11, 22, 33]), (("p1", "rho"), 0.9),
    (("p1", "guidance"), 1.0), (("p1", "iid_timestep"), 501), (("p1", "sample_cell"), "O-O"),
    (("p1", "sample_timestep"), 501), (("p1", "intervention_cell"), "O-O"),
    (("p1", "intervention_timesteps"), [301, 501]),
    (("p1", "interventions"), ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]),
    (("p1", "c4_shift_ras_mm"), [10.0, 0.0, 0.0]), (("p1", "donor_salt"), SALT + "DONOR|"),
    (("p1", "p3_interventions_max"), 2), (("p1", "max_conditions"), 174),
    (("p2", "arms"), {arm: list(value) for arm, value in P2_ARMS.items()}),
    (("p2", "sealed_arms"), ["B-FP", "B-OP"]), (("p2", "compute_sealed_early"), False),
    (("p3", "t_starts"), [101, 301]), (("p3", "schedule_steps"), 100), (("p3", "rho"), 0.0),
    (("p3", "guidance"), 7.5), (("p3", "tv_support_options"), ["SCENARIO_ZERO_PRE_ONLY", "R_TRAIN_ORACLE"]),
    (("p3", "f_small"), True),
    (("p4", "precision"), "auto_bf16_else_fp32"), (("p4", "lr"), 1e-05), (("p4", "weight_decay"), 0.01),
    (("p4", "a", "timesteps"), [101, 301, 501]), (("p4", "a", "eval_seeds"), [701, 702, 703]),
    (("p4", "a", "gradient_seed"), 701), (("p4", "a", "chunk"), 2), (("p4", "a", "k1_converted"), True),
    (("p4", "b", "updates"), 200), (("p4", "b", "checkpoints"), [0, 50, 100, 200]),
    (("p4", "b", "quantiles"), [0.2, 0.4, 0.6, 0.8]), (("p4", "b", "timestep"), 501),
    (("p4", "b", "microbatch"), 2), (("p4", "b", "fit_reduction"), 0.9),
    (("p4", "b", "noise_stream"), SALT + "P4B|noise|"),
    (("p4", "train", "updates"), 500), (("p4", "train", "checkpoints"), [0, 250, 500]),
    (("p4", "train", "effective_batch"), 20), (("p4", "train", "microbatch"), 2),
    (("p4", "train", "positive_probability"), 0.5), (("p4", "train", "draw_stream"), SALT + "P4|train|"),
    (("p4", "train", "t3_low"), 101), (("p4", "train", "t3_high"), 501),
    (("p4", "train", "t1_coefficients"), [0.5, 0.25, 0.25]),
    (("p4", "arms_c"), ["T0", "T1", "T2", "T3"]), (("p4", "arms_d"), ["U0", "U1"]),
    (("p4", "endpoint"), {"inits": ["FILL", "ORACLE"], "anchor": "PRE", "seed": 11}),
    (("p5", "bootstrap_resamples"), 10000), (("p5", "bootstrap_seed"), 20261207), (("p5", "seeds"), [11, 22, 33]),
    (("budget", "p1_forward_conditions"), 174), (("budget", "p2_p3_seed11"), 46), (("budget", "p2_sealed"), 8),
    (("budget", "floor_replay"), 4), (("budget", "p4_updates"), 3200), (("budget", "p4_endpoint"), 24),
    (("budget", "seed_check"), 16), (("budget", "bridge"), 4), (("budget", "replication"), 72),
    (("budget", "full_volume_total"), 170),
    (("precision", "inference"), "fp32"), (("precision", "training"), "auto_bf16_else_fp32"),
    (("claims",), {"pre_only": False, "clinical_validation": False, "promotion": False,
                   "production_training": False}),
)


def _get(cfg, path):
    value = cfg
    for key in path:
        value = value[key]
    return value


def check_config(cfg):
    """Names of every registered value that differs (an empty list is a pass)."""
    wrong = []
    for path, expected in REGISTERED:
        try:
            value = _get(cfg, path)
        except (KeyError, TypeError):
            wrong.append("/".join(path) + " (missing)")
            continue
        if value != expected:
            wrong.append("/".join(path))
    if cfg.get("p3", {}).get("tv_support") not in cfg.get("p3", {}).get("tv_support_options", ()):
        wrong.append("p3/tv_support")
    budget = cfg.get("budget", {})
    if sum(budget.get(line, 0) for line in FULL_VOLUME_LINES) != budget.get("full_volume_total"):
        wrong.append("budget/full_volume_total (sum)")
    return wrong


def load_config(repo_root="."):
    """The registered R2 recipe; any other value is refused (thresholds never change after outputs)."""
    cfg = json.loads((Path(repo_root) / CONFIG).read_text(encoding="utf-8"))
    wrong = check_config(cfg)
    if wrong:
        raise ValueError("Generator-diagnosis R2 config differs from the registered card: " + ", ".join(wrong))
    return cfg


def parent_bindings(cfg, parent_cfg, training):
    """The R2 defaults and P4 recipe must be the parent's own; returns the bound checks or raises."""
    g, t, geometry = parent_cfg["generation"], parent_cfg["training"], parent_cfg["geometry"]
    d, p4 = cfg["defaults"], cfg["p4"]
    checks = {"seed": d["seed"] == g["seed"], "rho": d["rho"] == g["rho"], "t_start": d["t_start"] == g["t_start"],
              "num_inference_steps": d["num_inference_steps"] == g["num_inference_steps"],
              "batch": d["batch"] == g["batch"], "cell": cfg["regions"]["cell"] == geometry["cell"],
              "pilots": set(cfg["pilots"]) == set(g["patients"]) == set(g["command_text"]),
              "scenarios": g["scenario_ids"] == ["zero", "requested"],
              "family_magnitudes": g["initial_family_magnitudes_mm"] == [3, 6, 10],
              "lr": p4["lr"] == t["lr"], "weight_decay": p4["weight_decay"] == t["weight_decay"],
              "effective_batch": p4["train"]["effective_batch"] == t["effective_batch"]
                                 == t["microbatch"] * t["accumulation"],
              "microbatch": p4["train"]["microbatch"] == t["microbatch"],
              "positive_probability": p4["train"]["positive_probability"] == t["positive_probability"],
              "precision": p4["precision"] == t["precision"] == cfg["precision"]["training"],
              "image_loss_weight": t.get("image_loss_weight") == .5,
              "draws": training.get("draws") == t["steps"] * t["accumulation"] * t["microbatch"]}
    if not all(checks.values()):
        raise ValueError("R2 recipe differs from the parent I12 run: " + ", ".join(k for k, v in checks.items() if not v))
    return checks


def commands_by_flag(parent_cfg):
    """The parent's own +10 mm superior command per rET flag (pilots), reused for every other TRAIN case."""
    g = parent_cfg["generation"]
    out = {}
    for alias, request in g["patients"].items():
        out[int(request["ret_flag"])] = g["command_text"][alias]
    if set(out) != {0, 1}:
        raise ValueError("The parent pilots must hold one rET-positive and one rET-negative command")
    return out


def case_config(parent_cfg, alias, flag):
    """Parent config with this case's flag and command (same schema); pilots keep the parent's own entry."""
    g = parent_cfg["generation"]
    if alias in g["patients"]:
        return parent_cfg
    cfg = copy.deepcopy(parent_cfg)
    cfg["generation"]["patients"][alias] = {"ret_flag": int(flag)}
    cfg["generation"]["command_text"][alias] = commands_by_flag(parent_cfg)[int(flag)]
    return cfg


# ---------------------------------------------------------------------------------------------- P1 ----

def p1_conditions(cfg, alias):
    """P1 forward conditions of one case (card §8.2-8.4): factorial AR, iid at t501, POST sample, C0-C7.

    C0 at the intervention cell reuses the factorial condition of the same (t, seed): ``reuse`` holds its id.
    """
    p1 = cfg["p1"]
    rows, factorial = [], {}

    def spec(cell, t, seed, rho, target, intervention, family, **extra):
        noise = "AR" if rho else "iid"
        cid = f"{cell}_t{t}_s{seed}_{noise}_{target}_{intervention}"
        return dict(id=cid, case=alias, cell=cell, timestep=int(t), seed=int(seed), rho=float(rho), target=target,
                    intervention=intervention, family=family, guidance=float(p1["guidance"]), **extra)

    for t in p1["timesteps"]:
        for seed in p1["seeds"]:
            for cell in p1["cells"]:
                row = spec(cell, t, seed, p1["rho"], "mean", "C0", "factorial")
                factorial[(t, seed, cell)] = row["id"]
                rows.append(row)
    for seed in p1["seeds"]:
        for cell in p1["cells"]:
            rows.append(spec(cell, p1["iid_timestep"], seed, 0.0, "mean", "C0", "iid"))
    for seed in p1["seeds"]:
        rows.append(spec(p1["sample_cell"], p1["sample_timestep"], seed, p1["rho"], "sample", "C0", "sample"))
    for t in p1["intervention_timesteps"]:
        for seed in p1["seeds"]:
            for code in p1["interventions"]:
                if code == "C0":
                    row = spec(p1["intervention_cell"], t, seed, p1["rho"], "mean", "C0", "intervention",
                               reuse=factorial[(t, seed, p1["intervention_cell"])])
                    row["id"] += "_reuse"
                else:
                    row = spec(p1["intervention_cell"], t, seed, p1["rho"], "mean", code, "intervention")
                rows.append(row)
    return rows


def _latent(record, region, key="x0_mse"):
    for row in record.get("rows", ()):
        if row.get("space") == "latent" and row.get("region") == region:
            value = row.get(key)
            return None if value is None or not math.isfinite(value) else float(value)
    return None


def _image(record, region, key):
    for row in record.get("rows", ()):
        if row.get("space") == "image" and row.get("region") == region:
            value = row.get(key)
            return None if value is None or not math.isfinite(value) else float(value)
    return None


def choose_interventions(records, cfg):
    """Locked P3-C choice (card §8.4): median relative x0-MSE change in C vs C0 over (case, t, seed);
    one improvement and one degradation at most, ties by ID. Contradictory/OOD codes keep their kind."""
    p1 = cfg["p1"]
    base, changes = {}, {}
    for record in records:
        if (record.get("status") == "COMPLETE" and record.get("family") == "factorial"
                and record.get("cell") == p1["intervention_cell"]
                and record.get("timestep") in p1["intervention_timesteps"]):
            base[(record["case"], record["timestep"], record["seed"])] = _latent(record, "C")
    for record in records:
        if record.get("status") != "COMPLETE" or record.get("family") != "intervention":
            continue
        code = record.get("intervention")
        if code == "C0":
            continue
        reference = base.get((record["case"], record["timestep"], record["seed"]))
        value = _latent(record, "C")
        if reference is None or value is None or reference <= 0:
            continue
        changes.setdefault(code, []).append((value - reference) / reference)
    medians = {code: float(np.median(values)) for code, values in sorted(changes.items())}
    better = sorted((value, code) for code, value in medians.items() if value < 0)
    worse = sorted((-value, code) for code, value in medians.items() if value > 0)
    selected = []
    if better:
        selected.append({"code": better[0][1], "role": "largest_improvement", "median_relative_change": better[0][0]})
    if worse:
        selected.append({"code": worse[0][1], "role": "largest_degradation", "median_relative_change": -worse[0][0]})
    selected = selected[:int(p1["p3_interventions_max"])]
    expected = {code for code in p1["interventions"] if code != "C0"}
    return {"selected": selected, "medians": medians, "pairs": {code: len(values) for code, values in changes.items()},
            "missing_codes": sorted(expected - set(medians)),
            "rule": "median relative x0-MSE change in C (latent, vs the C0 factorial O-O condition of the same "
                    "case/t/seed); one improvement and one degradation at most; ties by ID; fixed before P3",
            "kinds": {code: intervention_kind(code) for code in sorted(expected)}}


def intervention_kind(code):
    """Only the empty prompt (the training text-dropout path) may be a deployable candidate (card §12.1)."""
    return DE.DEPLOYABLE if code == "C1" else DE.OOD


def p1_effects(records, cfg):
    """Main effects and the init x outside-context interaction per (case, noise, t, seed, metric) (card §8.2).

    Effects are differences of error metrics (lower = better): ``initializer = O-P - F-P``,
    ``outside_after_oracle = O-O - O-P``, ``outside_after_fill = F-O - F-P`` and
    ``interaction = (O-O - O-P) - (F-O - F-P)``. Two TRAIN cases: descriptive, no significance.
    """
    metrics = (("latent", "C", "x0_mse_vs_V0"), ("latent", "G_O", "x0_mse_vs_V0"),
               ("latent", "Eband_0-3mm", "x0_mse_vs_V0"), ("latent", "outside_F", "x0_mse_vs_V0"),
               ("image", "C", "mae"), ("image", "G_O", "mae"), ("image", "C", "grad_yx_err_total"))
    table = {}
    for record in records:
        if record.get("status") != "COMPLETE" or record.get("family") not in ("factorial", "iid"):
            continue
        key = (record["case"], record["noise"], record["timestep"], record["seed"])
        table.setdefault(key, {})[record["cell"]] = record
    rows = []
    for (case, noise, t, seed), cells in sorted(table.items()):
        for space, region, metric in metrics:
            reader = _latent if space == "latent" else _image
            value = {cell: reader(cells[cell], region, metric) if cell in cells else None
                     for cell in ("F-P", "O-P", "F-O", "O-O")}
            diff = lambda a, b, value=value: None if value[a] is None or value[b] is None else value[a] - value[b]
            row = {"case": case, "noise": noise, "timestep": t, "seed": seed, "space": space, "region": region,
                   "metric": metric, **{f"value_{cell}": v for cell, v in value.items()},
                   "initializer_O-P_minus_F-P": diff("O-P", "F-P"),
                   "outside_after_oracle_O-O_minus_O-P": diff("O-O", "O-P"),
                   "outside_after_fill_F-O_minus_F-P": diff("F-O", "F-P")}
            a, b = row["outside_after_oracle_O-O_minus_O-P"], row["outside_after_fill_F-O_minus_F-P"]
            row["interaction"] = None if a is None or b is None else a - b
            rows.append(row)
    return rows


def p1_context_label(effect_rows):
    """Descriptive one-step context reading for the ledger (no floor exists for one-step P1 rows)."""
    values = [row["outside_after_oracle_O-O_minus_O-P"] for row in effect_rows
              if row["space"] == "latent" and row["region"] == "C" and row["noise"] == "AR"
              and row["outside_after_oracle_O-O_minus_O-P"] is not None]
    if not values:
        return "NOT_RUN"
    negative = sum(v < 0 for v in values)
    return (f"DESCRIPTIVE: O-O minus O-P x0-MSE(C) median {float(np.median(values)):.4g}; "
            f"{negative}/{len(values)} case/t/seed rows lower with POST outside context")


def p1_sample_vs_mean(records, cfg):
    """O-O at the sample timestep: POST posterior sample target vs mean, both scored against V0."""
    p1 = cfg["p1"]
    mean, sample = {}, {}
    for record in records:
        if record.get("status") != "COMPLETE" or record.get("cell") != p1["sample_cell"]:
            continue
        if record.get("timestep") != p1["sample_timestep"] or record.get("noise") != "AR":
            continue
        key = (record["case"], record["seed"])
        if record.get("family") == "factorial":
            mean[key] = record
        elif record.get("family") == "sample":
            sample[key] = record
    rows = []
    for key in sorted(set(mean) & set(sample)):
        for region in ("C", "G_O"):
            a, b = _latent(mean[key], region, "x0_mse_vs_V0"), _latent(sample[key], region, "x0_mse_vs_V0")
            rows.append({"case": key[0], "seed": key[1], "region": region, "mean_target_x0_mse_vs_V0": a,
                         "sample_target_x0_mse_vs_V0": b,
                         "sample_minus_mean": None if a is None or b is None else b - a})
    return rows


# -------------------------------------------------------------------------------------- unit templates ----

def _template(name, cfg, *, init, anchor, field="F", t_start=None, steps=None, rho=None, guidance=None, tv="OFF",
              intervention="C0", weights="I12", condition="TRAIN_OBSERVED"):
    d = cfg["defaults"]
    return {"name": name, "init": init, "anchor": anchor, "field": field,
            "t_start": int(d["t_start"] if t_start is None else t_start),
            "steps": int(d["num_inference_steps"] if steps is None else steps),
            "rho": float(d["rho"] if rho is None else rho),
            "guidance": float(d["guidance"] if guidance is None else guidance), "tv": tv,
            "intervention": intervention, "weights": weights, "condition": condition}


def track(template):
    """FILL or ORACLE restoration track of a template (the oracle initializer may use O or O_small)."""
    return "FILL" if template["init"] == "FILL" else "ORACLE"


def templates(cfg, selection=None, arms=TRAIN_ARMS):
    """Every named recipe of P2, P3 and the P4 endpoints (card §9, §10, §11.5)."""
    p3 = cfg["p3"]
    out = {name: _template(name, cfg, init=init, anchor=anchor) for name, (init, anchor) in P2_ARMS.items()}
    for init in ("FILL", "ORACLE"):
        c = CODE[init]
        for t in p3["t_starts"]:
            out[f"P3-T{t}-{c}"] = _template(f"P3-T{t}-{c}", cfg, init=init, anchor="PRE", t_start=t)
        steps = p3["schedule_steps"]
        out[f"P3-S{steps}-{c}"] = _template(f"P3-S{steps}-{c}", cfg, init=init, anchor="PRE", steps=steps)
        out[f"P3-N-{c}"] = _template(f"P3-N-{c}", cfg, init=init, anchor="PRE", rho=p3["rho"])
        out[f"P3-CFG-{c}"] = _template(f"P3-CFG-{c}", cfg, init=init, anchor="PRE", guidance=p3["guidance"])
        out[f"P3-TV-{c}"] = _template(f"P3-TV-{c}", cfg, init=init, anchor="PRE", tv="ON")
        for arm in arms:
            out[f"{arm}-{c}"] = _template(f"{arm}-{c}", cfg, init=init, anchor="PRE", weights=arm)
    out["P3-F-FILL-small"] = _template("P3-F-FILL-small", cfg, init="FILL", anchor="PRE", field="F_small")
    out["P3-F-ORACLE-small"] = _template("P3-F-ORACLE-small", cfg, init="ORACLE_SMALL", anchor="PRE", field="F_small")
    out["P3-F-ORACLE-wide"] = _template("P3-F-ORACLE-wide", cfg, init="ORACLE_SMALL", anchor="PRE", field="F")
    for item in (selection or {}).get("selected", ()):
        code = item["code"]
        out[f"P3-C-{code}-O"] = _template(f"P3-C-{code}-O", cfg, init="ORACLE", anchor="PRE", intervention=code)
        # FILL twin: never run in P3 (oracle-init only, card §10); only the seed check, the PRE-only
        # bridge and replication of a deployable intervention (C1) use it
        out[f"P3-C-{code}-F"] = _template(f"P3-C-{code}-F", cfg, init="FILL", anchor="PRE", intervention=code)
    return out


def instantiate(template, phase, alias, seed, budget, *, condition=None, replay=0, tag=""):
    """One unit spec (no tensors): a template bound to a case, a seed and a budget line."""
    unit = dict(template)
    unit["condition"] = condition or template["condition"]
    name = template["name"] + (f"_{tag}" if tag else "") + (f"_replay{replay + 1}" if replay else "")
    name += f"_s{int(seed)}" + ("_DZ" if unit["condition"] == "DEPLOYED_ZERO" else "")
    unit.update(key=f"{phase}/{alias}/{name}", unit=name, phase=phase, case=alias, seed=int(seed),
                replay=int(replay), budget=budget)
    return unit


def p2_units(cfg, pilots):
    t = templates(cfg)
    seed = cfg["seeds"]["screen"]
    out = [instantiate(t[arm], "P2", alias, seed, "p2_p3_seed11") for alias in pilots for arm in P2_ARMS]
    out += [instantiate(t[arm], "P2", alias, seed, "floor_replay", replay=1)
            for alias in pilots for arm in cfg["floor"]["replay_arms"]]
    return out


def p3_units(cfg, pilots, selection, *, field_distinct=None):
    """P3 units (seed 11). Cases whose F_small is not distinct get no P3-F units (reported, not shrunk)."""
    t = templates(cfg, selection)
    seed, p3 = cfg["seeds"]["screen"], cfg["p3"]
    names = []
    for c in ("F", "O"):
        names += [f"P3-T{v}-{c}" for v in p3["t_starts"]]
        names += [f"P3-S{p3['schedule_steps']}-{c}", f"P3-N-{c}", f"P3-CFG-{c}", f"P3-TV-{c}"]
    out = []
    for alias in pilots:
        for name in names:
            out.append(instantiate(t[name], "P3", alias, seed, "p2_p3_seed11"))
        if (field_distinct or {}).get(alias, True):
            for name in ("P3-F-FILL-small", "P3-F-ORACLE-small", "P3-F-ORACLE-wide"):
                out.append(instantiate(t[name], "P3", alias, seed, "p2_p3_seed11"))
        for item in (selection or {}).get("selected", ()):
            out.append(instantiate(t[f"P3-C-{item['code']}-O"], "P3", alias, seed, "p2_p3_seed11"))
    return out


def p4_endpoint_units(cfg, pilots, arm):
    t = templates(cfg)
    seed = cfg["p4"]["endpoint"]["seed"]
    return [instantiate(t[f"{arm}-{CODE[init]}"], "P4", alias, seed, "p4_endpoint")
            for alias in pilots for init in cfg["p4"]["endpoint"]["inits"]]


# -------------------------------------------------------------------------------------------- comparisons ----

def comparisons(cfg, selection=None, *, tv_support=None, arms=TRAIN_ARMS):
    """Pre-registered comparisons: primary pair, optional FILL-track guard pair, ROIs and kind (card §9-§12)."""
    p3 = cfg["p3"]
    tv_support = tv_support or p3["tv_support"]
    out = []

    def add(cid, kind, pair, fill=None, primary="C", guard="G_O", note=""):
        out.append({"id": cid, "kind": kind, "pair": pair, "fill_pair": fill, "primary": primary, "guard": guard,
                    "note": note})

    mech = DE.MECHANISM
    add("B-OO_vs_B-OP", mech, ("B-OO", "B-OP"), note="POST-valid outside context vs PRE anchor (oracle)")
    add("B-FO_vs_B-FP", mech, ("B-FO", "B-FP"), note="POST outside context with the fill initializer")
    add("B-OR_vs_B-OP", mech, ("B-OR", "B-OP"), note="RELEASE vs PRE anchor (oracle init)")
    add("B-FR_vs_B-FP", mech, ("B-FR", "B-FP"), note="RELEASE vs PRE anchor (fill init)")
    add("B-OP_vs_B-FP", mech, ("B-OP", "B-FP"), note="oracle vs fill initializer")
    for v in p3["t_starts"]:
        add(f"P3-T{v}_vs_B", mech, (f"P3-T{v}-O", "B-OP"), (f"P3-T{v}-F", "B-FP"),
            note="a lower start keeps the initializer; not a fix (card §10.1, §13)")
    steps = p3["schedule_steps"]
    add(f"P3-S{steps}_vs_B", DE.DEPLOYABLE, (f"P3-S{steps}-O", "B-OP"), (f"P3-S{steps}-F", "B-FP"))
    add("P3-N_vs_B", DE.DEPLOYABLE, ("P3-N-O", "B-OP"), ("P3-N-F", "B-FP"))
    add("P3-CFG_vs_B", DE.DEPLOYABLE, ("P3-CFG-O", "B-OP"), ("P3-CFG-F", "B-FP"))
    add("P3-TV_vs_B", DE.DEPLOYABLE if tv_support == "SCENARIO_ZERO_PRE_ONLY" else mech, ("P3-TV-O", "B-OP"),
        ("P3-TV-F", "B-FP"), note=f"z-TV support {tv_support}")
    add("P3-F_ORACLE_small_vs_wide", DE.DEPLOYABLE, ("P3-F-ORACLE-small", "P3-F-ORACLE-wide"),
        ("P3-F-FILL-small", "B-FP"), primary="C_small", guard="G_small",
        note="common O_small initializer; common editable C/G readouts")
    add("P3-F_FILL_small_vs_B-FP", mech, ("P3-F-FILL-small", "B-FP"), primary="C_small", guard="G_small",
        note="FILL track of F_small (guard partner of the oracle pair)")
    for item in (selection or {}).get("selected", ()):
        code = item["code"]
        kind = intervention_kind(code)
        add(f"P3-C-{code}_vs_B", kind, (f"P3-C-{code}-O", "B-OP"),
            (f"P3-C-{code}-F", "B-FP") if kind == DE.DEPLOYABLE else None,
            note=f"P1-selected intervention ({item['role']}); oracle-init only at seed 11 (card §10)")
    for arm, reference in (("T1", "T0"), ("T2", "T0"), ("T3", "T0"), ("U1", "U0")):
        if arm in arms and reference in arms:
            add(f"{arm}_vs_{reference}", DE.DEPLOYABLE, (f"{arm}-O", f"{reference}-O"), (f"{arm}-F", f"{reference}-F"),
                note="matched restart from I12 step 500; same draws/compute")
    if "T0" in arms:
        add("T0_vs_parent", DE.DEPLOYABLE, ("T0-O", "B-OP"), ("T0-F", "B-FP"),
            note="cohort 24->18, optimizer reset and +500 updates together; not 'more steps only'")
    return out


def fill_guard_ok(row):
    """False when the FILL-track partner fails a guard (the PRE-fill track got worse); None/True otherwise."""
    if not row:
        return None
    flags = [row.get(key) for key in ("guard_G_mae", "guard_C_gradient", "guard_outside_F")]
    return not any(flag is False for flag in flags)


def floors_for(floors, alias, pair_templates):
    """Numeric floor table of a pair: its track's replay floors; a FILL-vs-ORACLE pair takes the max."""
    tracks = {track(template) for template in pair_templates}
    tables = [floors.get((alias, name), {}) for name in sorted(tracks)]
    if len(tables) == 1:
        return tables[0]
    keys = set().union(*tables)
    merged = {}
    for key in keys:
        values = [table.get(key) for table in tables]
        merged[key] = None if any(v is None for v in values) else max(values)
    return merged


def _flags(cand, ref):
    """Run-condition differences of a pair that the numeric floor does not cover (reported, not hidden)."""
    get = lambda unit, key: (unit or {}).get(key)
    return {"batch_candidate": get(cand, "batch"), "batch_reference": get(ref, "batch"),
            "batch_mismatch": None if not cand or not ref else get(cand, "batch") != get(ref, "batch"),
            "device_mismatch": None if not cand or not ref else get(cand, "device") != get(ref, "device")}


def pair_effects(pair, lookup, floors, cfg, aliases, temps, *, seed, condition="TRAIN_OBSERVED", primary="C",
                 guard="G_O", screen_only=True, gates=None):
    """``{alias: effect row}`` of one candidate/reference pair; ``lookup(alias, name, seed, condition)``.

    ``gates`` {alias: reason} replaces a pilot's row by a not-eligible label (never a rescue).
    A pilot whose two units were never run (both lookups None) is left out and listed as NOT_RUN.
    """
    rows, not_run = {}, []
    for alias in aliases:
        if (gates or {}).get(alias):
            rows[alias] = {"label": gates[alias], "direction": None, "gate": gates[alias]}
            continue
        cand, ref = (lookup(alias, name, seed, condition) for name in pair)
        if cand is None and ref is None:
            not_run.append(alias)
            continue
        table = floors_for(floors, alias, [temps[name] for name in pair])
        row = DE.effect(cand, ref, table, cfg["effects"], primary=primary, guard=guard, screen_only=screen_only,
                        tolerances=cfg["tolerances"])
        row.update(_flags(cand, ref), candidate_status=(cand or {}).get("status", "NOT_RUN"),
                   reference_status=(ref or {}).get("status", "NOT_RUN"))
        rows[alias] = row
    return rows, not_run


def evaluate_comparison(spec, lookup, floors, cfg, pilots, temps, *, seed, screen_only=True, gates=None,
                        runtime=None, floor_source="P2 replay of B-FP/B-OP (same track, this runtime)"):
    """Per-pilot effects of one comparison at one seed (TRAIN_OBSERVED tracks), with its FILL-track guard."""
    pilots_rows, missing = pair_effects(spec["pair"], lookup, floors, cfg, pilots, temps, seed=seed,
                                        primary=spec["primary"], guard=spec["guard"], screen_only=screen_only,
                                        gates=gates)
    fill_rows, fill_missing = ({}, list(pilots)) if not spec.get("fill_pair") else pair_effects(
        spec["fill_pair"], lookup, floors, cfg, pilots, temps, seed=seed, primary=spec["primary"],
        guard=spec["guard"], screen_only=screen_only, gates=gates)
    for alias in missing:
        pilots_rows[alias] = {"label": "NOT_RUN", "direction": None}
    gated = bool(gates) and all((gates or {}).get(alias) for alias in pilots)
    kind = "NOT_ELIGIBLE" if gated else spec["kind"]
    out = DE.comparison(spec["id"], kind, pilots_rows, changes=3 if spec["id"] == "T0_vs_parent" else 1,
                        runtime_s=runtime, candidate_arm=spec["pair"][0], reference_arm=spec["pair"][1],
                        note=spec.get("note", ""))
    out.update(seed=int(seed), pair=list(spec["pair"]), fill_pair=list(spec["fill_pair"] or []),
               fill_track=fill_rows, fill_track_not_run=fill_missing if spec.get("fill_pair") else [],
               primary=spec["primary"], guard=spec["guard"], floor_source=floor_source, gates=gates or {},
               fill_guard=(None if not fill_rows else
                           all(fill_guard_ok(row) is not False for row in fill_rows.values())))
    return out


def freeze_record(seed11, specs):
    """``DE.freeze`` over the seed-11 comparisons plus the locked pair, FILL pair and ROIs of the choice."""
    fill_guards = {c["id"]: c.get("fill_guard") for c in seed11}
    record = DE.freeze(seed11, fill_guards=fill_guards)
    spec = next((s for s in specs if s["id"] == record.get("candidate")), None)
    record.update(pair=list(spec["pair"]) if spec else [], fill_pair=list(spec["fill_pair"] or []) if spec else [],
                  primary=spec["primary"] if spec else None, guard=spec["guard"] if spec else None,
                  fill_guards=fill_guards,
                  lock="written before any seed-22/33 or confirmation output exists (card §6.3, §12.1)")
    return record


# ----------------------------------------------------------------------------------------------- P5 units ----

def seed_check_units(cfg, pilots, freeze, selection=None):
    """Seeds 22/33 of the sealed baselines (always) and of the frozen pair (card §6.3, §12.1)."""
    temps = templates(cfg, selection)
    sealed = cfg["seeds"]["sealed"]
    units = [instantiate(temps[arm], "P5", alias, seed, "p2_sealed")
             for alias in pilots for arm in cfg["p2"]["sealed_arms"] for seed in sealed]
    have = {unit["key"] for unit in units}
    pair = freeze.get("pair") or ()
    fill = freeze.get("fill_pair") or ()
    for name in [*pair, *fill]:
        for alias in pilots:
            for seed in sealed:
                unit = instantiate(temps[name], "P5", alias, seed, "seed_check")
                if unit["key"] not in have:
                    units.append(unit)
                    have.add(unit["key"])
    return units


def bridge_units(cfg, pilots, freeze, selection=None):
    """PRE-only bridge: the FILL pair under DEPLOYED_ZERO at seed 11 (deployable candidates only)."""
    if freeze.get("kind") != DE.DEPLOYABLE or not freeze.get("fill_pair"):
        return []
    temps = templates(cfg, selection)
    seed = cfg["seeds"]["screen"]
    return [instantiate(temps[name], "P5", alias, seed, "bridge", condition="DEPLOYED_ZERO")
            for alias in pilots for name in freeze["fill_pair"]]


def replication_units(cfg, cases, freeze, selection=None):
    """Confirmation cases x seeds x methods x tracks (card §12.2): 72 deployable, 36 mechanism-only."""
    temps = templates(cfg, selection)
    out = []
    tracks = [("pair", "TRAIN_OBSERVED")]
    if freeze.get("kind") == DE.DEPLOYABLE and freeze.get("fill_pair"):
        tracks.append(("fill_pair", "DEPLOYED_ZERO"))
    for alias in cases:
        for seed in cfg["p5"]["seeds"]:
            for field, condition in tracks:
                for name in freeze.get(field) or ():
                    out.append(instantiate(temps[name], "P5R", alias, seed, "replication", condition=condition))
    return out


# --------------------------------------------------------------------------------------------- budget ----

def budget_status(units, cfg, *, updates=0):
    """Attempted full-volume trajectories per line (failed ones count; NA/reused do not) vs the caps."""
    counts = Counter(unit["budget"] for unit in units if unit.get("status") in ("COMPLETE", "FAILED"))
    caps = cfg["budget"]
    rows = [{"line": line, "attempted": int(counts.get(line, 0)), "cap": caps[line],
             "within_cap": counts.get(line, 0) <= caps[line]} for line in BUDGET_LINES]
    total = sum(counts.get(line, 0) for line in FULL_VOLUME_LINES)
    rows.append({"line": "full_volume_total", "attempted": int(total), "cap": caps["full_volume_total"],
                 "within_cap": total <= caps["full_volume_total"]})
    rows.append({"line": "p4_updates", "attempted": int(updates), "cap": caps["p4_updates"],
                 "within_cap": updates <= caps["p4_updates"]})
    return rows


def check_budget(units, cfg, line, extra=1):
    """Raise before a new trajectory would exceed its line or the 170 full-volume total."""
    counts = Counter(unit["budget"] for unit in units if unit.get("status") in ("COMPLETE", "FAILED", "RUNNING"))
    caps = cfg["budget"]
    if counts.get(line, 0) + extra > caps[line]:
        raise RuntimeError(f"BUDGET_STOP: {line} would exceed its cap {caps[line]}")
    if line in FULL_VOLUME_LINES:
        total = sum(counts.get(name, 0) for name in FULL_VOLUME_LINES) + extra
        if total > caps["full_volume_total"]:
            raise RuntimeError(f"BUDGET_STOP: the full-volume total would exceed {caps['full_volume_total']}")


# -------------------------------------------------------------------------------------------- figures ----

def axial_levels(case, quantiles=(.25, .5, .75)):
    """Global z of the PRE-core slices at fixed quantiles (round half up), chosen from PRE before outputs."""
    zs = np.flatnonzero(np.asarray(case.family.core, bool).any(axis=(1, 2)))
    if not zs.size:
        return []
    return sorted({int(zs[RR.round_half_up(q * (len(zs) - 1))]) for q in quantiles})


def seed_variation(records, metrics=("mae", "ssim3d", "grad_err_total"), regions=("C", "G_O")):
    """Mean, sample SD, min, max and range over sampling seeds per (case, arm, region, metric) (card §6.3)."""
    groups = {}
    for record in records:
        if record.get("status") != "COMPLETE":
            continue
        for row in record["rows"]:
            if row.get("view") == "raw" and row.get("reference") == "V0" and row.get("region") in regions:
                for metric in metrics:
                    value = row.get(metric)
                    if value is not None and math.isfinite(value):
                        key = (record["case"], record["template"], row["region"], metric)
                        groups.setdefault(key, {})[record["seed"]] = float(value)
    rows = []
    for (case, arm, region, metric), values in sorted(groups.items()):
        array = np.asarray([values[s] for s in sorted(values)], float)
        rows.append({"case": case, "arm": arm, "region": region, "metric": metric, "seeds": sorted(values),
                     "n": int(array.size), "mean": float(array.mean()),
                     "sample_sd": float(array.std(ddof=1)) if array.size > 1 else None,
                     "min": float(array.min()), "max": float(array.max()), "range": float(array.max() - array.min()),
                     "reading": "sampling-seed spread of one model; not patients or training runs"})
    return rows
