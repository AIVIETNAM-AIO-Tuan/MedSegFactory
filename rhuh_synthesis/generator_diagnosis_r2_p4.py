"""P4 of EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2 (card §11): bounded learning diagnostics on the GPU.

P4-A audits the loss and gradients of the I12 step-500 weights (and of K1 after the same image-only
conversion) on the fixed P1 tuple, with no optimizer step. P4-B fits one fixed 8-slice tuple
(<= 200 updates). P4-C (T0-T3) and P4-D (U0/U1) each restart from the same I12 step-500 weights
with a new AdamW over the parent's trainable tensors: 500 updates on the 18 adaptation cases only
(confirmation cases never enter a draw); their endpoints are scored with the P2 trajectory recipe.

The launcher's UNet is reused (one copy on the GPU); I12 is reloaded strictly, hash checked, after
every training. Every row is a TRAIN diagnostic, never a production model or a PRE-only result.
"""
import gc
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import generator_diagnosis_r2_decision as DE
from . import generator_diagnosis_r2_launch as L
from . import generator_diagnosis_r2_learning as LE
from . import generator_diagnosis_r2_plan as PL
from . import generator_diagnosis_r2_regions as RR
from . import generator_diagnostics_regions as GR
from . import scaffold_conditioning as SC

OOM = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
PARTITION = ("core", "G", "rest")
TUPLE_ROIS = ("C", "G_O", "outside_F")
ARMS = LE.ARMS_C + LE.ARMS_D
OBJECTIVES = {"T0": "parent .5 MSE, parent sampler and timesteps",
              "T1": "ROI-balanced .5 (.5 core + .25 G + .25 rest); empty core -> parent loss",
              "T2": "parent loss; half of the draws restricted to PRE-core slices",
              "T3": "parent loss; half of the timesteps from U[101, 501]",
              "U0": "loss on O; clean = POST target in V cells, PRE fill elsewhere (noisy boundary context)",
              "U1": "loss on O; clean = POST target in O cells only, PRE fill outside the edit"}


def _precision():
    return "bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "fp32"


def _complete(state, name):
    return state.arms.get(name, {}).get("status") == "COMPLETE"


def summary_of(state):
    """P4 labels for the cause ledger and the decision draft (card §11, §13), from the arm records."""
    arms = state.arms
    c = [arm for arm in LE.ARMS_C if _complete(state, arm)]
    d = [arm for arm in LE.ARMS_D if _complete(state, arm)]
    return {"A": arms["P4-A"].get("label") if _complete(state, "P4-A") else None,
            "B": arms["P4-B"].get("label") if _complete(state, "P4-B") else None,
            "C": "COMPLETE:" + ",".join(c) if c else None, "D": "COMPLETE:" + ",".join(d) if d else None,
            "updates": int(sum(int(record.get("updates_done", 0)) for record in arms.values())),
            "gates": state.locks.get("p4_gates"),
            "status": {name: record.get("status") for name, record in sorted(arms.items())}}


# ------------------------------------------------------------------------------------------------- gates ----

def gates(state):
    """Card §11 gates from the seed-11 comparisons (P2/P3).

    C: P0 passed and no deployable P3 arm reached SCREEN_SIGNAL. D: in addition, an outside-context arm
    (B-OO vs B-OP or B-FO vs B-FP) moved some pilot beyond its numeric floor. A and B always run.
    """
    table = L.comparisons(state)
    p3 = state.status["P3"].get("status") == "COMPLETE"
    p0 = state.status["P0"].get("pass") is True
    deployable = sorted(cid for cid, c in table.items() if c["kind"] == DE.DEPLOYABLE
                        and not cid.startswith(("T", "U")) and c["pilot_label"] == "SCREEN_SIGNAL")
    context = sorted(cid for cid in ("B-OO_vs_B-OP", "B-FO_vs_B-FP")
                     if any(row.get("label") in L.BEYOND_FLOOR for row in table.get(cid, {}).get("pilots", {}).values()))
    run_c = p0 and p3 and not deployable
    run_d = run_c and bool(context)
    return {"p0_pass": p0, "p3_complete": p3, "deployable_screen_signal": deployable,
            "context_beyond_floor": context, "C": run_c, "D": run_d,
            "recommended_arms": [*(LE.ARMS_C if run_c else ()), *(LE.ARMS_D if run_d else ())],
            "labels_seed11": {cid: c["pilot_label"] for cid, c in table.items()},
            "rule": "A/B always; C if P0 passed and no deployable P3 SCREEN_SIGNAL; D if also an outside-context "
                    "arm is beyond its numeric floor for a pilot (card §11)"}


def _gates_locked(state):
    """Gates locked once P3 is complete (published before any C/D update); recomputed before that."""
    if "p4_gates" in state.locks:
        return state.locks["p4_gates"]
    record = gates(state)
    if record["p3_complete"]:
        path = L._write_json(state, "p4/gates.json", record)
        L._done(state, "lock", "p4_gates", path, "LOCKED")
        state.locks["p4_gates"] = record
        state.publish([path, state.output / "completed.jsonl"])
    return record


# -------------------------------------------------------------------------------------------- fixed tuples ----

def _views(state):
    """Pilot views for ``LE.fixed_batch``: V1 = the fixed POST posterior sample zS; ROI and partition weights."""
    views = {}
    for alias in state.pilots:
        case = state.cases[alias]
        fractions, status = LE.partition_fractions(case.family.core, case.full_regions["G"], case.family,
                                                   cell=state.cfg["regions"]["cell"])
        if fractions is None:
            raise ValueError(f"{alias}: core/G partition overlaps ({status})")
        rois = {name: case.r2.latent_rois[name] for name in TUPLE_ROIS}
        rois.update({name: fractions[:, index] for index, name in enumerate(PARTITION)})
        views[alias] = SimpleNamespace(family=case.family, engine=case.engine, V1=case.r2.zS,
                                       train_sdf=case.train_sdf, train_flag=case.train_flag, latent_rois=rois)
    return views


def tuple_batch(state):
    """The P4-A tuple: the pilots' P1 slices (fixed before outputs), TRAIN_OBSERVED SDF, correct prompt."""
    if "p4_tuple" not in state.cache:
        slices = {alias: [int(z) for z in state.cases[alias].r2.p1_slices] for alias in state.pilots}
        state.cache["p4_tuple"] = LE.fixed_batch(_views(state), slices, scale_weights=None,
                                                 text_of=lambda prompt: state.text[prompt])
    return state.cache["p4_tuple"]


def b_slices(case, quantiles):
    """P4-B: PRE-core slices of the family slab at fixed quantiles (round half up), from PRE inputs only."""
    family = case.family
    zs = [z for z in range(family.zs.start, family.zs.stop) if np.asarray(family.core[z]).any()]
    if not zs:
        return []
    return sorted({zs[RR.round_half_up(q * (len(zs) - 1))] for q in quantiles})


def fit_batches(state):
    """P4-B tuple: evaluation batch, training batch (fixed noise per slice, t = 501) and the noise."""
    b = state.cfg["p4"]["b"]
    slices = {alias: b_slices(state.cases[alias], b["quantiles"]) for alias in state.pilots}
    evaluation = LE.fixed_batch(_views(state), slices, scale_weights=None, text_of=lambda prompt: state.text[prompt])
    shape = tuple(evaluation["clean"].shape[1:])
    noise = torch.stack([torch.randn(shape, generator=torch.Generator().manual_seed(
        LE.keyed_seed(b["noise_stream"], alias, z)), dtype=torch.float32) for alias, z in evaluation["index"]])
    train = {key: evaluation[key] for key in ("clean", "z_pre", "m_pre", "sdf", "text")}
    train.update(noise=noise, timesteps=torch.full((len(noise),), int(b["timestep"]), dtype=torch.long))
    return slices, evaluation, train, noise


def _join_exposure(state, rows):
    index = {}
    for alias in state.pilots:
        for row in getattr(state.cases[alias], "exposure_rows", None) or []:
            index[(row.get("case"), int(row.get("z", -1)))] = row
    for row in rows:
        exposure = index.get((row["case"], int(row["z"])), {})
        row.update(k1_group=exposure.get("k1_group"), i12_group=exposure.get("i12_group"))
    return rows


def _core_share(contributions, timestep, stage):
    values = [row["eps_core_contribution"] / row["eps_whole_from_partition"] for row in contributions
              if row["stage"] == stage and row["timestep"] == timestep and row.get("eps_core_contribution") is not None
              and row.get("eps_whole_from_partition")]
    return float(np.median(values)) if values else None


# ------------------------------------------------------------------------------------------- model state ----

def _alphas(state):
    """CPU copy of the DDPM ``alphas_cumprod`` for the fixed-tuple readouts, which build ``z_t`` on the CPU.

    diffusers 0.40 ``add_noise`` reassigns the scheduler's own ``alphas_cumprod`` to the samples' device, so
    after any P4-B or arm update it lives on cuda; r1 captured it there and every arm failed at its first
    evaluation (a cuda 0-dim scale times the CPU tuple). The copy has the same float32 values.
    """
    return torch.as_tensor(state.models["noise_scheduler"].alphas_cumprod).detach().cpu()


def _restart(state):
    """Fresh I12 step-500 weights, the parent's trainable flags, gradient checkpointing and a new AdamW."""
    from .text3d_gpu_run import _enable_training_checkpointing

    L.ensure_weights(state, "I12", force=True)
    unet = state.unet
    for name, parameter in unet.named_parameters():
        parameter.requires_grad_(state.train_flags[name])
    checkpointing = _enable_training_checkpointing(unet)
    p4 = state.cfg["p4"]
    optimizer = torch.optim.AdamW((p for p in unet.parameters() if p.requires_grad), lr=p4["lr"],
                                  weight_decay=p4["weight_decay"])
    state.resident = None  # the weights change from here on; any use reloads first
    return optimizer, checkpointing


def _stop_training(state, optimizer):
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    for parameter in state.unet.parameters():
        parameter.grad = None
    state.unet.eval().requires_grad_(False)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _log_updates(path):
    path = Path(path)
    if not path.is_file():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip() and json.loads(line).get("finite") is not False and "objective" in json.loads(line))


def _record_failure(state, name, error, *, updates_done=0):
    trace = L._failure(state, f"P4_{name}", error)
    record = {"arm": name, "status": "FAILED", "error": f"{type(error).__name__}: {error}"[:500],
              "traceback": L._rel(state, trace), "out_of_memory": L._oom(error), "updates_done": int(updates_done)}
    path = L._write_json(state, f"p4/{name}/record.json", record)
    L._done(state, "arm", name, path, "FAILED")
    state.arms[name] = record
    if record["out_of_memory"]:
        state.blocked = f"OUT_OF_MEMORY_AT_MICROBATCH_1 in P4 {name}"
    state.publish([trace, path, state.output / "completed.jsonl"])
    state.say(f"P4 {name}: FAILED ({type(error).__name__}); traceback in {record['traceback']}")
    return record


def _save(state, name, record, files):
    path = L._write_json(state, f"p4/{name}/record.json", record)
    L._done(state, "arm", name, path, record["status"])
    state.arms[name] = record
    state.publish(files + [path, state.output / "completed.jsonl"])
    return path


# ------------------------------------------------------------------------------------------------ P4-A ----

def run_a(state):
    """Loss/gradient audit on the fixed tuple (card §11.2): I12 and the K1-converted control; no optimizer."""
    from . import scaffold_conditioning_experiment as X
    from .pilot import release_maps_during_forward
    from .text3d_image_only_model import convert_image_only

    a = state.cfg["p4"]["a"]
    began = time.perf_counter()
    L.ensure_weights(state, "I12")
    unet, alphas = state.unet, _alphas(state)
    batch = tuple_batch(state)
    evaluate = lambda stage: LE.evaluate(unet, batch, alphas, timesteps=a["timesteps"], seeds=a["eval_seeds"],
                                         chunk=a["chunk"], stage=stage)
    gradients, cosines, audits = [], [], {}
    with release_maps_during_forward(unet):
        rows = evaluate("I12")
        for timestep in a["timesteps"]:
            part, pairs, record = LE.gradient_audit(unet, batch, alphas, timestep=timestep, seed=a["gradient_seed"],
                                                    partition=PARTITION, chunk=a["chunk"])
            gradients += [dict(row, weights="I12") for row in part]
            cosines += pairs
            audits[str(timestep)] = record
        k1 = {"status": "NOT_REQUESTED"}
        if a["k1_converted"]:
            state.say("P4-A: K1 after the same image-only conversion (architecture control, CPU build)")
            control = X.build_unet(state.make_unet4, state.k1["path"], state.k1["sha256"], 12,
                                   device=torch.device("cpu")).float()
            conversion = convert_image_only(control)
            unet.load_state_dict(control.state_dict(), strict=True)
            del control
            gc.collect()
            state.resident = "K1_CONVERTED"
            unet.eval().requires_grad_(False)
            rows += evaluate("K1_converted")
            k1 = {"status": "COMPLETE", "conversion": conversion,
                  "reading": "K1 weights, same conversion and tuple: what 500 I12 updates changed on these slices"}
            L.ensure_weights(state, "I12", force=True)
    _join_exposure(state, rows)
    summary = LE.summarize(rows)
    contributions = LE.contributions(rows, PARTITION)
    share = {str(t): _core_share(contributions, t, "I12") for t in a["timesteps"]}
    label = "AUDIT_COMPLETE: core share of the whole-crop epsilon loss " + ", ".join(
        f"t{t} {value:.3f}" if value is not None else f"t{t} NA" for t, value in share.items())
    files = [L._write_csv(state, "p4/P4-A/rows.csv", rows), L._write_csv(state, "p4/P4-A/summary.csv", summary),
             L._write_csv(state, "p4/P4-A/contributions.csv", contributions),
             L._write_csv(state, "p4/P4-A/gradients.csv", gradients), L._write_csv(state, "p4/P4-A/cosines.csv", cosines)]
    record = {"arm": "P4-A", "status": "COMPLETE", "label": label, "updates_done": 0, "optimizer_steps": 0,
              "tuple_index": batch["index"], "tuple_sha256": batch["sha256"], "core_share_eps": share,
              "gradient_audits": audits, "k1_control": k1, "rows": rows, "summary": summary,
              "contributions": contributions, "gradients": gradients, "cosines": cosines,
              "seconds": time.perf_counter() - began,
              "reading": "TRAIN tuple with the POST posterior sample: what the loss and gradients see, per ROI"}
    _save(state, "P4-A", record, files)
    state.say(f"P4-A: {label}")
    return record


# ------------------------------------------------------------------------------------------------ P4-B ----

def run_b(state):
    """Fixed-tuple fit (card §11.3): <= 200 updates from I12 step 500, text dropout off, fixed noise and t."""
    from .e_series import state_dict_sha256
    from .pilot import release_maps_during_forward

    b, a = state.cfg["p4"]["b"], state.cfg["p4"]["a"]
    began = time.perf_counter()
    slices, evaluation, train, noise = fit_batches(state)
    alphas = _alphas(state)
    i12_state = state.training["checkpoints"]["500"].get("state_sha256")
    curves, log = [], []

    def evaluate_at(step):
        with release_maps_during_forward(state.unet):
            fit = LE.evaluate(state.unet, evaluation, alphas, timesteps=[b["timestep"]], seeds=[0],
                              chunk=b["microbatch"], stage="B_fit", noise=noise)
            fresh = LE.evaluate(state.unet, evaluation, alphas, timesteps=a["timesteps"], seeds=a["eval_seeds"],
                                chunk=b["microbatch"], stage="B_fresh")
        for row in fit + fresh:
            row["step"] = step
        curves.extend(fit + fresh)
        return {"fit_x0_mse_whole_mean": float(np.mean([row["x0_mse_whole"] for row in fit])),
                "fit_eps_mse_whole_mean": float(np.mean([row["eps_mse_whole"] for row in fit]))}

    microbatch, attempts = b["microbatch"], []
    while True:
        optimizer = None
        try:
            optimizer, _ = _restart(state)
            curves.clear()
            log.clear()
            with release_maps_during_forward(state.unet):
                results = LE.fit_tuple(state.unet, optimizer, state.models["noise_scheduler"], train,
                                       updates=b["updates"], checkpoints=[c for c in b["checkpoints"] if c > 0],
                                       microbatch=microbatch, precision=_precision(), evaluate_at=evaluate_at, log=log)
            changed = state_dict_sha256(state.unet) != i12_state if i12_state else None
            break
        except OOM as error:
            attempts.append({"microbatch": microbatch, "error": f"{type(error).__name__}"})
            if microbatch <= 1:
                raise
            microbatch = 1
            state.say("P4-B: out of memory; restarting the fit from I12 at microbatch 1 (same tuple and noise)")
        finally:
            _stop_training(state, optimizer)
    L.ensure_weights(state, "I12", force=True)
    start, end = results[0]["fit_x0_mse_whole_mean"], results[b["updates"]]["fit_x0_mse_whole_mean"]
    label = LE.fit_label(start, end, b["fit_reduction"], finite=all(row.get("finite") for row in log),
                         changed=bool(changed) if changed is not None else True)
    files = [L._write_csv(state, "p4/P4-B/curves.csv", curves), L._write_csv(state, "p4/P4-B/log.csv", log)]
    record = {"arm": "P4-B", "status": "COMPLETE", "label": label, "updates": b["updates"],
              "updates_done": len(log), "slices": slices, "tuple_index": evaluation["index"],
              "tuple_sha256": evaluation["sha256"], "start_fit_x0_mse": start, "end_fit_x0_mse": end,
              "reduction": (start - end) / start if start else None, "required_reduction": b["fit_reduction"],
              "checkpoints": results, "weights_changed": changed, "precision": _precision(),
              "microbatch": microbatch, "oom_attempts": attempts, "curves": curves,
              "seconds": time.perf_counter() - began,
              "reading": "a fit of 8 fixed TRAIN slices (fixed noise, t, target, prompt): capacity, not generalization"}
    _save(state, "P4-B", record, files)
    state.say(f"P4-B: {label} (fit x0-MSE {start:.4g} -> {end:.4g})")
    return record


# ---------------------------------------------------------------------------------------- adaptation data ----

def adaptation_data(state):
    """Training fields of the 18 adaptation cases (card §11.1): the parent cache recipe + family fields."""
    from .text3d_image_only_run import ImageSampler

    if "p4_data" in state.cache:
        return state.cache["p4_data"]
    cohort, cfg = state.cohort, state.cfg
    aliases = list(cohort["adaptation"])
    if set(aliases) & set(cohort["confirmation"]) or len(aliases) + cohort["n_confirmation"] != cfg["cohort"]["train_cases"]:
        raise ValueError("Adaptation cases overlap the confirmation cases or miss TRAIN cases")
    vae, encode = state.models["vae"], state.models["encode_text"]
    data, rows = {}, []
    began = time.perf_counter()
    for alias in aliases:
        state.say(f"P4 data {alias}: training cache (all Z), training SDF, pools, T1 fractions, U fields")
        arrays = L._source_arrays(state, alias)
        flag = L._flag_of(state, alias)
        case = state.cases.get(alias) or L._r1_case(state, alias, arrays)
        engine = getattr(case, "engine", None) or ImageSampler(case.family, arrays, vae=vae, encode_text=encode,
                                                               batch=cfg["defaults"]["batch"])
        record = LE.adaptation_record(alias, arrays, vae=vae, cfg_geometry=state.parent_cfg["geometry"],
                                      anchor=state.anchors[alias], sdf_cfg=state.parent_cfg, flag=flag,
                                      prompt=SC.global_prompts(flag)[0])
        if not GR.crop_equal(record.pop("crop"), case.family.crop):
            raise ValueError(f"{alias}: training crop differs from the family crop")
        LE.add_family_fields(record, case.family, case.full_regions, case.post_valid, engine.source,
                             cell=cfg["regions"]["cell"])
        if record["prompt"] not in state.text:
            raise ValueError(f"{alias}: training prompt has no cached text embedding")
        data[alias] = record
        rows.append({"case": alias, "flag": flag, "slices": record["slices"],
                     "positive_pool": len(record["pools"]["positive"]), "negative_pool": len(record["pools"]["negative"]),
                     "core_slices": len(record["core_slices"]), "eligible_U_slices": len(record["eligible_U"]),
                     "U_positive": len(record["pools_U"]["positive"]), "U_negative": len(record["pools_U"]["negative"]),
                     "fractions_status": record["fractions_status"], "sdf_status": record["spatial"].get("status"),
                     "pilot": alias in state.pilots})
        del arrays, engine, case
        gc.collect()
    hashes = LE.data_hash(data)
    for row in rows:
        row["data_sha256"] = hashes[row["case"]]
    blocked = {"U": LE.u_blocked(data), "T1": sorted(a for a, r in data.items() if r.get("fractions") is None)}
    path = L._write_json(state, "p4/data.json", {"cases": rows, "blocked": blocked, "seconds": time.perf_counter() - began,
                                                 "confirmation_excluded": cohort["confirmation"],
                                                 "rule": "18 adaptation cases (pilots included); confirmation cases "
                                                         "never enter a draw"})
    state.publish([path])
    state.cache["p4_data"] = data
    state.cache["p4_blocked"] = blocked
    return data


# ---------------------------------------------------------------------------------------------- C/D arms ----

def run_arm(state, arm, data, *, microbatch):
    """One T/U arm: restart from I12 step 500, 0->250->500 keyed updates, evaluations, endpoint weights."""
    from .e_series import state_dict_sha256
    from .generator_diagnostics_gpu import noise_terms
    from .pilot import release_maps_during_forward
    from .text3d_gpu_run import _weights

    p4, cfg = state.cfg["p4"], state.cfg
    t, a = p4["train"], p4["a"]
    alphas = _alphas(state)
    batch = tuple_batch(state)
    shape = tuple(next(iter(data.values()))["z_pre"].shape[1:])
    draws = LE.KeyedDraws(t["draw_stream"], shape)
    digest, expected = LE.expected_draws(arm, data, draws, t["updates"], t["effective_batch"])
    log = L._unique(state, state.output / "p4" / arm / "train_log.jsonl")
    log.parent.mkdir(parents=True, exist_ok=True)
    state.say(f"P4 {arm}: {OBJECTIVES[arm]}; 0->{t['updates']} updates from I12 step 500 (new AdamW)")
    began = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    optimizer, tally, used, rows, start = None, {}, microbatch, [], 0
    try:
        optimizer, checkpointing = _restart(state)
        with release_maps_during_forward(state.unet):
            for stop in [c for c in sorted(t["checkpoints"]) if c > 0]:
                tally, used = LE.train_arm(arm, state.unet, optimizer, state.models["noise_scheduler"], data, draws,
                                           start=start, stop=stop, effective=t["effective_batch"], microbatch=used,
                                           precision=_precision(), scale=float(state.models["vae"].config.scaling_factor),
                                           text=state.text, log_path=log, tally_total=tally, say=state.say,
                                           error=OOM)
                rows += LE.evaluate(state.unet, batch, alphas, timesteps=a["timesteps"], seeds=a["eval_seeds"],
                                    chunk=a["chunk"], stage=f"{arm}_{stop}")
                start = stop
        _stop_training(state, optimizer)
        optimizer = None
        upload = bool(p4["upload_endpoint_weights"])
        folder = (state.output if upload else state.output.parent / f"{state.run_tag}_local_weights") / "p4" / arm
        folder.mkdir(parents=True, exist_ok=True)
        path = L._unique(state, folder / f"unet_{arm}_step{t['updates']:06d}.pt")
        info = _weights(path, state.unet)
        s, r, _ = noise_terms(alphas, 501)
        eps = torch.randn(batch["clean"][:2].shape, generator=torch.Generator().manual_seed(a["gradient_seed"]))
        noisy = s * batch["clean"][:2] + r * eps
        with release_maps_during_forward(state.unet):
            first = LE.predict(state.unet, batch, noisy, 501, 2)
    except Exception:
        _stop_training(state, optimizer)
        raise
    weights = {"relative": L._rel(state, path) if upload else None, "local": str(path), "sha256": info["sha256"],
               "state_sha256": info["state_sha256"], "bytes": path.stat().st_size, "uploaded_to_drive": upload}
    record = {"arm": arm, "status": "COMPLETE", "objective": OBJECTIVES[arm], "updates": t["updates"],
              "updates_done": _log_updates(log), "weights": weights, "draws_sha256": digest,
              "draws_match_expected": tally == expected, "tally": tally, "expected_tally": expected,
              "microbatch_start": microbatch, "microbatch_end": used, "precision": _precision(),
              "gradient_checkpointing": checkpointing, "seconds": time.perf_counter() - began,
              "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
              "eval_rows": rows, "log": L._rel(state, log), "cases": sorted(data),
              "data_sha256": LE.data_hash(data),
              "reading": "bounded TRAIN diagnostic restart; endpoints scored on the pilots (TRAIN cases)"}
    state.arms[arm] = record
    L.ensure_weights(state, arm, force=True)  # strict reload from the saved file, hash checked
    with release_maps_during_forward(state.unet):
        second = LE.predict(state.unet, batch, noisy, 501, 2)
    record["reload"] = {"state_sha256_equal": state_dict_sha256(state.unet) == info["state_sha256"],
                        "forward_max_abs": float((first - second).abs().max()),
                        "forward_bitwise_equal": bool(torch.equal(first, second))}
    record["reload"]["pass"] = (record["reload"]["state_sha256_equal"]
                                and record["reload"]["forward_max_abs"] <= cfg["tolerances"]["parity_max_abs"])
    if not record["reload"]["pass"]:
        record["status"] = "FAILED_RELOAD_CHECK"
    files = [log, L._write_csv(state, f"p4/{arm}/eval_rows.csv", rows)] + ([path] if upload else [])
    _save(state, arm, record, files)
    state.say(f"P4 {arm}: {record['status']} in {record['seconds'] / 60:.0f} min; weights "
              f"{weights['bytes'] / 2**30:.2f} GiB" + (" (uploading to Drive)" if upload else " (local only)"))
    return record


def run_endpoints(state, arm):
    """Four endpoint trajectories of a completed arm (FILL/ORACLE x 2 pilots, PRE anchor, seed 11)."""
    units = PL.p4_endpoint_units(state.cfg, state.pilots, arm)
    for alias in state.pilots:
        L.run_units(state, state.cases[alias], [u for u in units if u["case"] == alias], label=f"P4-{arm}")


def _blocked_arm(state, arm, reason):
    record = {"arm": arm, "status": "BLOCKED", "reason": reason, "updates_done": 0}
    _save(state, arm, record, [])
    state.say(f"P4 {arm}: BLOCKED ({reason})")


def run_learning(state, arms=None):
    """P4 (card §11): A and B, then the gated C/D arms, or exactly ``arms`` (a recorded researcher override)."""
    from . import generator_diagnosis_r2_report as REP

    L._require(state)
    began = time.perf_counter()
    cfg, p4 = state.cfg, state.cfg["p4"]
    gate = _gates_locked(state)
    recommended = list(gate["recommended_arms"])
    requested = recommended if arms is None else [str(arm) for arm in arms]
    unknown = [arm for arm in requested if arm not in ARMS]
    if unknown:
        raise ValueError(f"Unknown P4 arms {unknown}; allowed {list(ARMS)}")
    call = {"requested": requested, "recommended": recommended, "gates": gate,
            "decision": "CARD_GATES" if arms is None or requested == recommended else "RESEARCHER_OVERRIDE"}
    files = [L._write_json(state, "p4/call.json", call)]
    state.publish(files)
    state.say(f"P4 gates: C {gate['C']}, D {gate['D']}; arms {requested or 'none'} ({call['decision']})")
    for name, work in (("P4-A", run_a), ("P4-B", run_b)):
        if not p4["run_a_and_b"] or _complete(state, name) or name in state.arms or state.blocked:
            continue
        try:
            work(state)
        except Exception as error:  # noqa: BLE001 - recorded with traceback; later parts still run
            _record_failure(state, name, error, updates_done=0)
            L.ensure_weights(state, "I12", force=True)
    pending = [arm for arm in requested if arm not in state.arms]
    data = adaptation_data(state) if pending and not state.blocked else None
    blocked = state.cache.get("p4_blocked", {"U": [], "T1": []})
    for arm in requested:
        if state.blocked:
            break
        if arm in state.arms and not _complete(state, arm):
            state.say(f"P4 {arm}: already {state.arms[arm]['status']}; kept (a rerun needs a new RUN_TAG)")
            continue
        if not _complete(state, arm):
            if arm in LE.ARMS_D and blocked["U"]:
                _blocked_arm(state, arm, "U_BLOCKED_NO_O_CELLS: " + ",".join(blocked["U"]))
                continue
            if arm == "T1" and blocked["T1"]:
                _blocked_arm(state, arm, "T1_BLOCKED_CORE_G_OVERLAP: " + ",".join(blocked["T1"]))
                continue
            used = summary_of(state)["updates"]
            if used + p4["train"]["updates"] > cfg["budget"]["p4_updates"]:
                state.say(f"P4 {arm}: BUDGET_STOP ({used} of {cfg['budget']['p4_updates']} updates used)")
                break
            try:
                run_arm(state, arm, data, microbatch=state.cache.get("p4_microbatch", p4["train"]["microbatch"]))
                state.cache["p4_microbatch"] = state.arms[arm]["microbatch_end"]
            except Exception as error:  # noqa: BLE001 - recorded with traceback, never a fake arm
                log = sorted((state.output / "p4" / arm).glob("train_log*.jsonl"))
                _record_failure(state, arm, error, updates_done=_log_updates(log[-1]) if log else 0)
                L.ensure_weights(state, "I12", force=True)
                continue
        if _complete(state, arm):
            run_endpoints(state, arm)
    if state.resident != "I12" and not state.blocked:
        L.ensure_weights(state, "I12", force=True)
    summary = summary_of(state)
    status = {"status": "BLOCKED" if state.blocked else "COMPLETE", "A": summary["A"], "B": summary["B"],
              "C": summary["C"], "D": summary["D"], "updates": summary["updates"],
              "updates_cap": cfg["budget"]["p4_updates"], "arms": summary["status"], "decision": call["decision"]}
    path = L._phase_done(state, "P4", status)
    state.figures["P4"] = REP.p4_figures(state)
    state.publish([path] + [Path(f["path"]) for f in state.figures["P4"]] + [state.output / "completed.jsonl"])
    state.timings["P4"] = state.timings.get("P4", 0.0) + time.perf_counter() - began
    REP.show_phase(state, "P4")
    return status
