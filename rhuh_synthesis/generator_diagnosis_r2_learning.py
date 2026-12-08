"""P4 learning diagnostics of EXP-2026-014-A1-GENERATOR-DIAGNOSIS-R2 (card §11).

Bounded TRAIN diagnostics, never a production model: P4-A audits losses and gradients without any
optimizer step; P4-B fits a fixed 8-slice tuple (<= 200 updates); P4-C runs T0-T3 and P4-D U0/U1
(500 updates each), every arm restarted from the same I12 step-500 weights with a new AdamW and
only the 18 adaptation cases. Random draws are keyed by ``(update, global_draw_slot)`` in named
streams, built before the microbatch split, so arms that keep the sampler share their draws and an
OOM retry with a smaller microbatch cannot change them. Evaluation uses its own seeds (701-703) and
never consumes training randomness.

Losses (per slice, then the batch mean): parent ``.5 mean(err^2)``; T1 ROI-balanced
``.5 sum_r a_r MSE_r`` with ``MSE_r = sum(w_r err^2) / (4 sum w_r)``; U0/U1 ``.5 sum(O err^2) /
(4 sum O)`` where only cells forward-noised from the POST target carry loss.
"""
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import generator_diagnostics_regions as GR
from . import scaffold_conditioning as SC
from .training import text_dropout

ARMS_C = ("T0", "T1", "T2", "T3")
ARMS_D = ("U0", "U1")
PROBES = ("conv_in_noisy", "conv_in_pre", "conv_in_mask", "conv_in_sdf", "down_block_0", "mid_block", "conv_out")


def keyed_seed(stream, *parts):
    """Seed of one named draw; independent of microbatch, arm order and evaluation."""
    return int(hashlib.sha256((stream + "|".join(str(p) for p in parts)).encode()).hexdigest()[:15], 16)


def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# --------------------------------------------------------------------------------------------- draws ----

class KeyedDraws:
    """Uniforms, prompt dropout and tensors of slot ``(update, slot)``; the same in every arm."""

    def __init__(self, stream, shape):
        self.stream, self.shape = stream, tuple(shape)

    def uniforms(self, update, slot):
        rng = np.random.default_rng(keyed_seed(self.stream + "uniforms|", update, slot))
        values = rng.random(6)
        return dict(zip(("patient", "pool", "slice", "mode", "t", "select"), (float(v) for v in values)))

    def dropout(self, update, slot):
        """Parent rule: ``rng.integers(1)`` then one ``text_dropout`` draw; True drops the image prompt."""
        rng = np.random.default_rng(keyed_seed(self.stream + "dropout|", update, slot))
        rng.integers(1)
        return bool(text_dropout(rng)[0])

    def tensors(self, update, slot):
        make = lambda name: torch.randn(self.shape, generator=torch.Generator().manual_seed(
            keyed_seed(self.stream + name, update, slot)), dtype=torch.float32)
        return make("posterior|"), make("noise|")


def _index(u, n):
    return min(int(u * n), n - 1)


def draw_item(kind, data, patients, u, *, probability=.5):
    """``(alias, z, pool)`` of one draw: parent patient/pool rule; T2 mixes core slices; U uses eligible pools."""
    alias = patients[_index(u["patient"], len(patients))]
    pools = data[alias]["pools_U"] if kind in ARMS_D else data[alias]["pools"]
    if pools["positive"] and pools["negative"]:
        name = "positive" if u["pool"] < probability else "negative"
    else:
        name = "positive" if pools["positive"] else "negative"
    candidates = pools[name]
    if kind == "T2" and u["mode"] < .5:
        core = [z for z in candidates if z in data[alias]["core_slices"]]
        candidates = core or candidates
    return alias, int(candidates[_index(u["slice"], len(candidates))]), name


def timestep_of(kind, u, *, train_timesteps=1000, low=101, high=501):
    """Parent: uniform 0..999. T3: 50% uniform 0..999, 50% uniform low..high inclusive."""
    if kind == "T3" and u["select"] >= .5:
        return low + _index(u["t"], high - low + 1)
    return _index(u["t"], train_timesteps)


def plan_update(kind, data, patients, draws, update, effective, *, dropout=True, probability=.5):
    """All draws of one update before any microbatch split."""
    items = []
    for slot in range(effective):
        u = draws.uniforms(update, slot)
        alias, z, pool = draw_item(kind, data, patients, u, probability=probability)
        items.append({"alias": alias, "z": z, "pool": pool, "t": timestep_of(kind, u),
                      "drop": draws.dropout(update, slot) if dropout else False, "slot": slot})
    return items


# ---------------------------------------------------------------------------------------------- losses ----

def parent_loss(prediction, noise):
    """Per-slice ``.5 * mean(err^2)`` (the parent's coefficient), float32."""
    return .5 * ((prediction.float() - noise.float()) ** 2).mean(dim=(1, 2, 3))


def roi_balanced_loss(prediction, noise, fractions, coefficients=(.5, .25, .25)):
    """T1: per slice ``.5 * sum_r a_r MSE_r`` over the core/G/rest partition; empty core -> parent loss.

    ``fractions`` [N,3,h,w] are area fractions (core, G, rest) summing to 1 per cell. Coefficients of
    empty ROIs are set to 0 and the rest renormalized to 1. Returns ``(loss [N], fallback [N] bool)``.
    """
    error = ((prediction.float() - noise.float()) ** 2).sum(dim=1)  # sum over 4 channels
    w = fractions.float().to(error.device)
    totals = w.sum(dim=(2, 3))  # [N,3]
    mse = (w * error[:, None]).sum(dim=(2, 3)) / (4 * totals.clamp_min(1e-12))
    a = torch.as_tensor(coefficients, dtype=torch.float32, device=error.device)[None].expand_as(totals).clone()
    a = torch.where(totals > 0, a, torch.zeros_like(a))
    a = a / a.sum(dim=1, keepdim=True).clamp_min(1e-12)
    balanced = .5 * (a * torch.where(totals > 0, mse, torch.zeros_like(mse))).sum(dim=1)
    fallback = totals[:, 0] <= 0
    return torch.where(fallback, parent_loss(prediction, noise), balanced), fallback


def masked_loss(prediction, noise, mask):
    """U0/U1: per slice ``.5 * sum(O err^2) / (4 sum O)``; slices without O cells are refused."""
    mask = mask.float().to(prediction.device)[:, None]
    if bool((mask.sum(dim=(1, 2, 3)) <= 0).any()):
        raise ValueError("A U-arm slice without O cells reached the loss")
    error = (prediction.float() - noise.float()) ** 2
    return .5 * (mask * error).sum(dim=(1, 2, 3)) / (4 * mask.sum(dim=(1, 2, 3)))


def true_residual(x_t, clean, alphas_cumprod, timesteps):
    """The epsilon that relates ``x_t`` to ``clean``; equals the sampled noise only where x_t was noised from clean."""
    a = torch.as_tensor(alphas_cumprod, dtype=torch.float32)[timesteps.cpu()].to(x_t.device).reshape(-1, 1, 1, 1)
    return (x_t - a.sqrt() * clean) / (1 - a).sqrt()


# ---------------------------------------------------------------------------------------------- batches ----

def build_batch(kind, items, data, draws, update, *, scale, text):
    """CPU tensors of planned draws: clean target, noise, timesteps, conditions, loss masks/fractions."""
    fields = {key: [] for key in ("clean", "noise", "z_pre", "m_pre", "sdf", "text", "mask", "fractions")}
    timesteps = []
    for item in items:
        row = data[item["alias"]]
        z = item["z"]
        posterior, noise = draws.tensors(update, item["slot"])
        sample = (row["image_mean"][z] + torch.exp(.5 * row["image_logvar"][z]) * posterior) * scale
        if kind in ARMS_D:
            local = row["slab_index"][z]
            zA = row["zA"][local]
            V = torch.as_tensor(row["V"][local])[None]
            O = torch.as_tensor(row["O"][local])[None]
            clean = torch.where(V if kind == "U0" else O, sample, zA)
            fields["mask"].append(O[0])
        else:
            clean = sample
        fields["clean"].append(clean)
        fields["noise"].append(noise)
        for key in ("z_pre", "m_pre", "sdf"):
            fields[key].append(row[key][z])
        fields["text"].append(text["" if item["drop"] else row["prompt"]])
        if kind == "T1":
            fields["fractions"].append(torch.as_tensor(row["fractions"][z]))
        timesteps.append(item["t"])
    batch = {key: torch.stack(value) for key, value in fields.items() if value}
    batch["timesteps"] = torch.as_tensor(timesteps, dtype=torch.long)
    return batch


def chunk_loss(kind, unet, noise_scheduler, batch, rows, *, effective, precision):
    """Loss of one microbatch, divided so that the sum over chunks is the batch mean."""
    from .text3d_image_only_model import _prediction, _stack

    reference = next(unet.parameters())
    device = reference.device
    take = lambda key: batch[key][rows].to(device=device, dtype=reference.dtype)
    clean, noise = take("clean"), take("noise")
    timesteps = batch["timesteps"][rows].to(device)
    noisy = noise_scheduler.add_noise(clean, noise, timesteps)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
        prediction = _prediction(unet, _stack(noisy, take("z_pre"), take("m_pre"), take("sdf")), timesteps,
                                 take("text"), noise.shape)
    common = parent_loss(prediction, noise)
    fallback = torch.zeros(len(common), dtype=torch.bool)
    if kind == "T1":
        losses, fallback = roi_balanced_loss(prediction, noise, batch["fractions"][rows])
    elif kind in ARMS_D:
        losses = masked_loss(prediction, noise, batch["mask"][rows])
    else:
        losses = common
    if not bool(torch.isfinite(losses).all()):
        raise FloatingPointError(f"Non-finite {kind} loss")
    return losses.sum() / effective, {"objective": losses.detach().float().cpu(), "parent": common.detach().float().cpu(),
                                      "fallback": fallback.cpu()}


def run_update(kind, unet, optimizer, noise_scheduler, batch, *, microbatch, precision):
    """One optimizer update over the planned batch; returns the log row (no clipping, as the parent)."""
    effective = len(batch["timesteps"])
    optimizer.zero_grad(set_to_none=True)
    objective, common, fallback = [], [], []
    for start in range(0, effective, microbatch):
        loss, parts = chunk_loss(kind, unet, noise_scheduler, batch, slice(start, min(start + microbatch, effective)),
                                 effective=effective, precision=precision)
        loss.backward()
        objective.append(parts["objective"])
        common.append(parts["parent"])
        fallback.append(parts["fallback"])
    gradients = [p.grad.detach() for p in unet.parameters() if p.grad is not None]
    if not gradients:
        raise FloatingPointError(f"No {kind} gradients")
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
    if not bool(torch.isfinite(norm)):
        raise FloatingPointError(f"Non-finite {kind} gradients")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    objective, common = torch.cat(objective), torch.cat(common)
    return {"objective": float(objective.mean()), "parent_objective": float(common.mean()),
            "gradient_norm": float(norm), "t1_core_empty_fallback": int(torch.cat(fallback).sum()),
            "finite": True}


def tally(items, data):
    """Actual exposure of planned draws: flags, pools, core slices, rET pixels and timesteps."""
    out = {"draws": 0, "by_flag": {"0": 0, "1": 0}, "by_pool": {"positive": 0, "negative": 0},
           "core_slice_draws": 0, "ret_pixels": 0, "slices_with_ret": 0, "dropped_image_prompt": 0,
           "t_low_101_501": 0, "by_case": {}}
    for item in items:
        row = data[item["alias"]]
        out["draws"] += 1
        out["by_flag"][str(row["flag"])] += 1
        out["by_pool"][item["pool"]] += 1
        out["core_slice_draws"] += int(item["z"] in row["core_slices"])
        ret = int(row["ret"][item["z"]])
        out["ret_pixels"] += ret
        out["slices_with_ret"] += int(ret > 0)
        out["dropped_image_prompt"] += int(item["drop"])
        out["t_low_101_501"] += int(101 <= item["t"] <= 501)
        out["by_case"][item["alias"]] = out["by_case"].get(item["alias"], 0) + 1
    return out


def merge_tally(total, part):
    for key, value in part.items():
        if isinstance(value, dict):
            target = total.setdefault(key, {})
            for name, count in value.items():
                target[name] = target.get(name, 0) + count
        else:
            total[key] = total.get(key, 0) + value
    return total


# ------------------------------------------------------------------------------------ fixed evaluation ----

def fixed_batch(cases, slices, *, scale_weights, text_of):
    """Fixed diagnostic tuple of the pilots' P1 slices: V1 target, PRE/SDF conditions, prompt, ROI weights.

    ``cases`` map alias -> case with ``engine``, ``V1`` (scaled posterior sample [L,4,h,w]),
    ``train_sdf``, ``train_flag`` and ``latent_rois`` {name: [L,h,w] weights}. ``slices`` map alias -> global z.
    """
    rows = {key: [] for key in ("clean", "z_pre", "m_pre", "sdf", "text")}
    weights, index = {}, []
    for alias in sorted(slices):
        case = cases[alias]
        local = [z - case.family.zs.start for z in slices[alias]]
        rows["clean"].append(case.V1[local])
        rows["z_pre"].append(case.engine.z_pre[local])
        rows["m_pre"].append(case.engine.m_pre[local])
        rows["sdf"].append(torch.as_tensor(case.train_sdf[local]))
        prompt = text_of(SC.global_prompts(case.train_flag)[0])
        rows["text"].append(prompt[None].expand(len(local), -1, -1))
        for name, value in case.latent_rois.items():
            weights.setdefault(name, []).append(np.asarray(value)[local])
        index += [(alias, int(z)) for z in slices[alias]]
    batch = {key: torch.cat(value).float() for key, value in rows.items()}
    batch["weights"] = {name: np.concatenate(value) for name, value in weights.items()}
    batch["index"] = index
    batch["sha256"] = {key: hashlib.sha256(np.ascontiguousarray(value.numpy()).tobytes()).hexdigest()
                       for key, value in batch.items() if torch.is_tensor(value)}
    del scale_weights
    return batch


@torch.no_grad()
def predict(unet, batch, noisy, timestep, chunk):
    """Single-row (conditional prompt) epsilon, fp32 eval, as the training objective sees the tuple."""
    from .text3d_image_only_model import _prediction, _stack

    reference = next(unet.parameters())
    outputs = []
    t = torch.tensor(int(timestep), dtype=torch.long, device=reference.device)
    for start in range(0, len(noisy), chunk):
        rows = slice(start, min(start + chunk, len(noisy)))
        to = lambda value, rows=rows: value[rows].to(device=reference.device, dtype=reference.dtype)
        outputs.append(_prediction(unet, _stack(to(noisy), to(batch["z_pre"]), to(batch["m_pre"]), to(batch["sdf"])),
                                   t, to(batch["text"]), noisy[rows].shape).float().cpu())
    return torch.cat(outputs)


def evaluate(unet, batch, alphas_cumprod, *, timesteps, seeds, chunk=2, stage="", noise=None):
    """Fixed-tuple readout: whole-crop and ROI epsilon/x0 MSE per slice; mode/flags restored afterwards.

    ``noise`` (optional) fixes one tensor for every (t, seed) pair, as the P4-B fit tuple.
    """
    from .generator_diagnostics_gpu import noise_terms

    alphas_cumprod = torch.as_tensor(alphas_cumprod).detach().cpu()  # the readout is CPU; the scheduler's may be cuda
    was_training = unet.training
    unet.eval()
    rows = []
    try:
        clean = batch["clean"]
        for timestep in timesteps:
            s, r, _ = noise_terms(alphas_cumprod, timestep)
            for seed in seeds:
                eps = noise if noise is not None else torch.randn(
                    clean.shape, generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float32)
                z_t = s * clean + r * eps
                eps_hat = predict(unet, batch, z_t, timestep, chunk)
                x0 = (z_t - r * eps_hat) / s
                eps_err = ((eps_hat - eps) ** 2).mean(dim=1).numpy()
                x0_err = ((x0 - clean) ** 2).mean(dim=1).numpy()
                for n, (alias, z) in enumerate(batch["index"]):
                    row = {"stage": stage, "case": alias, "z": z, "timestep": int(timestep), "seed": int(seed),
                           "eps_mse_whole": float(eps_err[n].mean()), "x0_mse_whole": float(x0_err[n].mean())}
                    for name, weight in batch["weights"].items():
                        total = float(weight[n].sum())
                        row[f"eps_mse_{name}"] = float((weight[n] * eps_err[n]).sum() / total) if total > 0 else None
                        row[f"x0_mse_{name}"] = float((weight[n] * x0_err[n]).sum() / total) if total > 0 else None
                        row[f"weight_{name}"] = total
                    rows.append(row)
    finally:
        unet.train(was_training)
    return rows


def summarize(rows, keys=("eps_mse_whole", "x0_mse_whole")):
    """Median and p95 per (stage, case, timestep) over slices and seeds; never one number across t."""
    groups = {}
    for row in rows:
        groups.setdefault((row["stage"], row["case"], row["timestep"]), []).append(row)
    out = []
    for (stage, case, timestep), members in sorted(groups.items()):
        entry = {"stage": stage, "case": case, "timestep": timestep, "rows": len(members)}
        names = sorted({key for row in members for key in row if key.startswith(("eps_mse_", "x0_mse_"))}
                       | set(keys))
        for key in names:
            values = np.asarray([row[key] for row in members if row.get(key) is not None], float)
            entry[f"{key}_median"] = float(np.median(values)) if values.size else None
            entry[f"{key}_p95"] = float(np.percentile(values, 95)) if values.size else None
        out.append(entry)
    return out


def contributions(rows, partition=("core", "G", "rest")):
    """``n_ROI / n_all x MSE_ROI`` of a non-overlapping partition per (stage, case, t, seed); sums to whole."""
    out = []
    groups = {}
    for row in rows:
        groups.setdefault((row["stage"], row["case"], row["timestep"], row["seed"]), []).append(row)
    for key, members in sorted(groups.items()):
        entry = dict(zip(("stage", "case", "timestep", "seed"), key))
        for metric in ("eps", "x0"):
            total = sum(row[f"weight_{name}"] for row in members for name in partition)
            whole = 0.0
            for name in partition:
                weight = sum(row[f"weight_{name}"] for row in members)
                value = (sum(row[f"weight_{name}"] * row[f"{metric}_mse_{name}"] for row in members
                             if row[f"{metric}_mse_{name}"] is not None) / weight) if weight > 0 else None
                share = weight / total if total > 0 else None
                entry[f"{metric}_{name}_fraction"] = share
                entry[f"{metric}_{name}_mse"] = value
                entry[f"{metric}_{name}_contribution"] = None if value is None else share * value
                whole += 0.0 if value is None else share * value
            entry[f"{metric}_whole_from_partition"] = whole
        out.append(entry)
    return out


# --------------------------------------------------------------------------------------- gradient audit ----

def probe_tensors(unet):
    """Named probe parameters; conv_in columns split into noisy/PRE/mask/SDF input channels."""
    blocks = {"down_block_0": list(unet.down_blocks[0].parameters()), "mid_block": list(unet.mid_block.parameters()),
              "conv_out": list(unet.conv_out.parameters())}
    return unet.conv_in, blocks


def _probe_gradients(unet):
    conv_in, blocks = probe_tensors(unet)
    grad = conv_in.weight.grad
    out = {"conv_in_noisy": grad[:, 0:4].flatten(), "conv_in_pre": grad[:, 4:8].flatten(),
           "conv_in_mask": grad[:, 8:11].flatten(), "conv_in_sdf": grad[:, 11:12].flatten()}
    for name, parameters in blocks.items():
        out[name] = torch.cat([p.grad.flatten() for p in parameters if p.grad is not None])
    return {name: value.detach().float().cpu().clone() for name, value in out.items()}


def gradient_audit(unet, batch, alphas_cumprod, *, timestep, seed, partition=("core", "G", "rest"), chunk=2):
    """Per-ROI backward without an optimizer: normalized ROI loss and its whole-crop contribution.

    Only the probe parameters get ``requires_grad``; train/eval mode and every flag are restored.
    Returns ``(rows, cosines, record)``.
    """
    from .generator_diagnostics_gpu import noise_terms
    from .text3d_image_only_model import _prediction, _stack

    flags = {name: p.requires_grad for name, p in unet.named_parameters()}
    was_training = unet.training
    conv_in, blocks = probe_tensors(unet)
    probe = [conv_in.weight] + [p for parameters in blocks.values() for p in parameters]
    probe_ids = {id(p) for p in probe}
    rows, vectors = [], {}
    s, r, _ = noise_terms(torch.as_tensor(alphas_cumprod).detach().cpu(), timestep)  # CPU z_t, see evaluate
    clean = batch["clean"]
    eps = torch.randn(clean.shape, generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float32)
    z_t = s * clean + r * eps
    reference = next(unet.parameters())
    try:
        unet.eval()
        unet.requires_grad_(False)
        for p in probe:
            p.requires_grad_(True)
        weights = {name: torch.as_tensor(batch["weights"][name], dtype=torch.float32) for name in partition}
        total = sum(float(w.sum()) for w in weights.values())
        objectives = {f"{name}_normalized": (name, float(weights[name].sum())) for name in partition}
        objectives.update({f"{name}_contribution": (name, total) for name in partition})
        objectives["whole"] = (None, total)
        for objective, (name, denominator) in objectives.items():
            unet.zero_grad(set_to_none=True)
            if denominator <= 0:
                rows.append({"objective": objective, "status": "NA", "na_reason": "empty_roi"})
                continue
            value = 0.0
            for start in range(0, len(z_t), chunk):
                rows_slice = slice(start, min(start + chunk, len(z_t)))
                to = lambda v, rows_slice=rows_slice: v[rows_slice].to(device=reference.device, dtype=reference.dtype)
                t = torch.tensor(int(timestep), dtype=torch.long, device=reference.device)
                with torch.enable_grad():
                    pred = _prediction(unet, _stack(to(z_t), to(batch["z_pre"]), to(batch["m_pre"]), to(batch["sdf"])),
                                       t, to(batch["text"]), z_t[rows_slice].shape)
                    error = ((pred.float() - to(eps).float()) ** 2).sum(dim=1)
                    weight = (torch.ones_like(error) if name is None
                              else weights[name][rows_slice].to(error.device))
                    loss = .5 * (weight * error).sum() / (4 * denominator)
                    loss.backward()
                value += float(loss.detach())
            grads = _probe_gradients(unet)
            vectors[objective] = grads
            row = {"objective": objective, "status": "COMPLETE", "loss": value, "timestep": int(timestep),
                   "seed": int(seed)}
            for probe_name, vector in grads.items():
                row[f"norm_{probe_name}"] = float(torch.linalg.vector_norm(vector))
                row[f"finite_{probe_name}"] = bool(torch.isfinite(vector).all())
            rows.append(row)
        unet.zero_grad(set_to_none=True)
    finally:
        for name, p in unet.named_parameters():
            p.requires_grad_(flags[name])
            p.grad = None
        unet.train(was_training)
    cosines = []
    names = sorted(vectors)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            row = {"a": a, "b": b, "timestep": int(timestep)}
            for probe_name in PROBES:
                u, v = vectors[a][probe_name], vectors[b][probe_name]
                denom = float(torch.linalg.vector_norm(u) * torch.linalg.vector_norm(v))
                row[probe_name] = float(torch.dot(u, v)) / denom if denom > 0 else None
            cosines.append(row)
    restored = all(p.requires_grad == flags[name] for name, p in unet.named_parameters())
    record = {"probe_parameters": int(sum(p.numel() for p in probe)), "probe_ids": len(probe_ids),
              "flags_restored": restored, "mode_restored": unet.training == was_training, "optimizer": None,
              "optimizer_steps": 0, "objectives": sorted(objectives),
              "reading": "normalized ROI loss and whole-crop contribution have different scales; compare within kind"}
    if not restored:
        raise RuntimeError("Gradient audit did not restore requires_grad flags")
    return rows, cosines, record


# ------------------------------------------------------------------------------------------ fixed fit ----

def fit_tuple(unet, optimizer, noise_scheduler, tuple_batch, *, updates, checkpoints, microbatch, precision,
              evaluate_at, log):
    """P4-B: the same tuple (fixed noise, t, target, prompt) every update; text dropout OFF.

    ``evaluate_at(step)`` is called at every checkpoint (step 0 before any update). The UNet is put in
    training mode for the updates (as the parent's ``train_steps``); ``evaluate`` switches to eval and back.
    """
    results = {0: evaluate_at(0)}
    unet.train()
    for step in range(1, updates + 1):
        row = run_update("T0", unet, optimizer, noise_scheduler, tuple_batch, microbatch=microbatch,
                         precision=precision)
        row["step"] = step
        log.append(row)
        if step in checkpoints:
            results[step] = evaluate_at(step)
    return results


def fit_label(start, end, reduction, *, finite=True, changed=True):
    """FIT_SIGNAL when the fit-tuple x0-MSE falls by >= ``reduction`` of step 0; else BOUNDED_FIT_FAILURE."""
    if start is None or end is None or not math.isfinite(start) or not math.isfinite(end):
        return "NA"
    ok = finite and changed and start > 0 and (start - end) / start >= reduction
    return "FIT_SIGNAL" if ok else "BOUNDED_FIT_FAILURE"


# ------------------------------------------------------------------------------------ adaptation data ----

def adaptation_record(alias, arrays, *, vae, cfg_geometry, anchor, sdf_cfg, flag, prompt, batch=8):
    """Training-cache fields of one adaptation case (full export Z, training crop), as the parent cache."""
    from .text3d_gpu_data import _training_sdf
    from .training import build_image_only_cache
    from .working_grid import to_working_grid

    reference = next(vae.parameters())
    crop, grid = to_working_grid(arrays, crop_mm=cfg_geometry["crop_mm"], out_px=cfg_geometry["out_px"])
    one = build_image_only_cache({alias: {key: grid[key] for key in ("pre_image", "pre_label", "post_image")}},
                                 vae, lambda texts: torch.zeros((len(texts), 1, 1)), cohort="RHUH", batch=batch,
                                 device=reference.device)["patients"][alias]
    latent, spatial = _training_sdf(arrays, anchor, crop, sdf_cfg)
    ret = (grid["label"] == SC.RET_ID).sum(axis=(1, 2))
    core = np.isin(grid["pre_label"], (1, 3))
    record = {key: one[key] for key in ("z_pre", "m_pre", "image_mean", "image_logvar")}
    record.update(sdf=torch.from_numpy(np.ascontiguousarray(latent, np.float32)), flag=int(flag), prompt=prompt,
                  slices=int(one["slices"]), ret=[int(v) for v in ret],
                  pools={"positive": [z for z, v in enumerate(ret) if v > 0],
                         "negative": [z for z, v in enumerate(ret) if v == 0]},
                  core_slices={int(z) for z in np.flatnonzero(core.any(axis=(1, 2)))},
                  spatial=spatial, crop=crop, core_grid=core)
    return record


def _partition(core_f, g_f):
    """``[N,3,h,w]`` core/G/rest fractions, or ``(None, status)`` when core and G overlap (a contract defect)."""
    overlap = core_f + g_f > 1 + 1e-6
    if overlap.any():
        return None, f"OVERLAP_CORE_G_CELLS_{int(overlap.sum())}"
    rest = np.clip(1.0 - core_f - g_f, 0.0, 1.0)
    return np.stack([core_f, g_f, rest], axis=1).astype(np.float32), "OK"


def partition_fractions(core_frame, g_frame, family, *, cell=8):
    """Core/G/rest area fractions per latent cell of the family slab (pilots: the P4-A partition).

    Same definition as the T1 fractions of an adaptation case: core = PRE IDs 1/3, G = the fixed r1 G
    region, rest = 1 - core - G; nearest-neighbour crop as the sampler. Returns ``(fractions, status)``.
    """
    core_f = GR.blocks(GR.to_grid(core_frame, family), cell, "mean").astype(np.float32)
    g_f = GR.blocks(GR.to_grid(g_frame, family), cell, "mean").astype(np.float32)
    return _partition(core_f, g_f)


def add_family_fields(record, family, case_regions, post_valid, source_latent, *, cell=8):
    """T1 fractions (core/G/rest over the whole crop and Z) and U fields (E, V, O, zA) on the family slab.

    A core/G overlap leaves ``fractions`` None with ``fractions_status`` (T1 is then blocked for review,
    never silently repaired); the U fields do not depend on it.
    """
    core = record.pop("core_grid")
    z_count = record["slices"]
    h, w = core.shape[1] // cell, core.shape[2] // cell
    core_f = GR.blocks(core, cell, "mean").astype(np.float32)
    g_f = np.zeros((z_count, h, w), np.float32)
    g_f[family.zs] = GR.blocks(GR.to_grid(case_regions["G"], family), cell, "mean")
    record["fractions"], record["fractions_status"] = _partition(core_f, g_f)
    E = GR.edit_cells(family, cell)
    V = GR.blocks(GR.to_grid(post_valid, family), cell, "all")
    record.update(E=E, V=V, O=E & V, zA=source_latent.float(), slab_start=family.zs.start,
                  slab_index={family.zs.start + i: i for i in range(family.slices)})
    eligible = [family.zs.start + i for i in np.flatnonzero((E & V).any(axis=(1, 2)))]
    record["pools_U"] = {name: [z for z in values if z in set(eligible)] for name, values in record["pools"].items()}
    record["eligible_U"] = eligible
    return record


def data_hash(data):
    """Hash of every tensor/array field that enters a loss or a draw, per case."""
    out = {}
    for alias, row in sorted(data.items()):
        digest = hashlib.sha256()
        for key in sorted(row):
            value = row[key]
            if torch.is_tensor(value):
                digest.update(key.encode() + np.ascontiguousarray(value.numpy()).tobytes())
            elif isinstance(value, np.ndarray):
                digest.update(key.encode() + np.ascontiguousarray(value).tobytes())
            elif key in ("pools", "pools_U", "ret", "flag", "prompt", "slices"):
                digest.update(key.encode() + json.dumps(value, sort_keys=True).encode())
            elif key == "core_slices":
                digest.update(key.encode() + json.dumps(sorted(value)).encode())
        out[alias] = digest.hexdigest()
    return out


def u_blocked(data):
    """Adaptation cases without any slice holding O cells: the U pair is BLOCKED for review (no silent drop)."""
    return sorted(alias for alias, row in data.items() if not row.get("eligible_U"))


# -------------------------------------------------------------------------------------------- arm runner ----

def train_arm(kind, unet, optimizer, noise_scheduler, data, draws, *, start, stop, effective, microbatch, precision,
              scale, text, log_path, tally_total, say=print, report_every=50, error=None):
    """Updates ``start+1 .. stop`` of one arm; appends a JSON line per update.

    An out-of-memory error (``error``) retries the same planned update at microbatch 1: the draws are keyed
    by ``(update, slot)``, so the effective batch and its samples do not change. Returns
    ``(tally_total, microbatch)`` so matched arms can use the same microbatch afterwards.
    """
    patients = sorted(data)
    unet.train()
    began = time.perf_counter()
    for update in range(start + 1, stop + 1):
        items = plan_update(kind, data, patients, draws, update, effective)
        batch = build_batch(kind, items, data, draws, update, scale=scale, text=text)
        while True:
            try:
                row = run_update(kind, unet, optimizer, noise_scheduler, batch, microbatch=microbatch,
                                 precision=precision)
                break
            except FloatingPointError:
                with Path(log_path).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"update": update, "finite": False}) + "\n")
                raise
            except Exception as failure:  # broad on purpose: only the out-of-memory type is retried
                if error is None or not isinstance(failure, error) or microbatch <= 1:
                    raise
                optimizer.zero_grad(set_to_none=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                say(f"{kind}: out of memory at update {update} with microbatch {microbatch}; retrying the same "
                    "planned update at microbatch 1")
                microbatch = 1
        part = tally(items, data)
        merge_tally(tally_total, part)
        row.update(update=update, items_sha256=_json_sha(items), microbatch=microbatch)
        with Path(log_path).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        if update % report_every == 0 or update == stop:
            say(f"{kind}: update {update}/{stop}, objective {row['objective']:.5f}, "
                f"{(time.perf_counter() - began) / (update - start):.2f}s/update")
    return tally_total, microbatch


def expected_draws(kind, data, draws, updates, effective):
    """Replay the planned draws without a model: digest and tally before any training."""
    patients = sorted(data)
    digest, total = hashlib.sha256(), {}
    for update in range(1, updates + 1):
        items = plan_update(kind, data, patients, draws, update, effective)
        digest.update(json.dumps(items, sort_keys=True).encode())
        merge_tally(total, tally(items, data))
    return digest.hexdigest(), total


def copy_state(unet):
    return {key: value.detach().cpu().clone() for key, value in unet.state_dict().items()}


def state_equal(a, b):
    return set(a) == set(b) and all(torch.equal(a[key], b[key]) for key in a)


def parameter_change(before, unet):
    after = unet.state_dict()
    changed = sum(int(not torch.equal(before[key], after[key].detach().cpu())) for key in before)
    return {"tensors_changed": changed, "tensors": len(before)}


def clone_optimizer_settings(optimizer):
    return copy.deepcopy({key: value for key, value in optimizer.defaults.items()})
