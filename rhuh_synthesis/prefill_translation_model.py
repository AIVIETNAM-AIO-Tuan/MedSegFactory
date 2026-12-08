"""Model contracts of EXP-2026-015 (card §5, §6, §12, §13): one-pass noise-conditioned translation on I12.

Every arm uses the same objective at the fixed timestep t = 501 of the parent DDPM schedule:

    x = a Z + b eps,  h = UNet([x | condition | PRE label fractions | edit-mask fraction], 501, text("")),
    Y_hat = (x - b h) / a,  loss = .5 sum_{4 ch, O} (Y_hat - Y)^2 / (4 count(O)) per slice, batch mean.

``a = sqrt(alpha_bar[501])`` and ``b = sqrt(1 - alpha_bar[501])`` come from an immutable float32 CPU copy of
the scheduler table taken before any ``add_noise`` call (diffusers 0.40 moves the scheduler's own table to
the samples' device). The equivalent head target is ``h* = (x - a Y) / b``: ``eps`` inside O for arm A and
``eps + (a/b)(S - Y)`` for B/C/D. ``h = eps`` returns the source; ``h = 0`` returns ``S + (b/a) eps``. There
is no CFG, no second (unconditional) row, no clamp inside the loss and no scheduler step: one conditional
forward per slice in training, monitoring and generation.

Training draws are keyed by ``(update, global draw slot)`` in a named stream, planned before the
microbatch split, so every arm sees the same cases, slices and noise and an out-of-memory retry with a
smaller microbatch cannot change them.
"""
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import generator_diagnosis_r2_learning as LE
from .prefill_translation_data import ARMS, LAYOUT

TIMESTEP = 501
EDIT_COLUMN = 11
READOUTS = ("TRAIN_INPUT", "GENERATION_INPUT")


# ------------------------------------------------------------------------------------------ coefficients ----

def frozen_alphas(scheduler):
    """Immutable float32 CPU copy of ``alphas_cumprod``; take it once, before the first ``add_noise``."""
    value = torch.as_tensor(scheduler.alphas_cumprod).detach().to(device="cpu", dtype=torch.float32).clone()
    value.requires_grad_(False)
    return value


def table_sha256(alphas):
    return hashlib.sha256(np.ascontiguousarray(torch.as_tensor(alphas).numpy()).tobytes()).hexdigest()


def coefficients(alphas, timestep=TIMESTEP, *, reference=None, tolerance=1e-6):
    """float32 ``(a, b)`` 0-dim CPU tensors of ``timestep`` and a record; refuses a non-CPU or non-float32 table.

    ``reference`` = float64 ``(alpha_bar, a, b)`` recomputed from the beta schedule; the float32 values must
    agree within ``tolerance``.
    """
    alphas = torch.as_tensor(alphas)
    if alphas.device.type != "cpu" or alphas.dtype != torch.float32:
        raise ValueError("Noise coefficients need the frozen float32 CPU alpha table, not the scheduler's own")
    alpha = alphas[int(timestep)].clone()
    a, b = alpha.sqrt(), (1 - alpha).sqrt()
    record = {"timestep": int(timestep), "alpha_bar_float32": float(alpha), "a_float32": float(a),
              "b_float32": float(b), "snr": float(alpha / (1 - alpha)), "table_sha256": table_sha256(alphas)}
    if reference is not None:
        alpha_bar, a64, b64 = reference
        record.update(alpha_bar_float64=alpha_bar, a_float64=a64, b_float64=b64,
                      a_abs_difference=abs(float(a) - a64), b_abs_difference=abs(float(b) - b64))
        if record["a_abs_difference"] > tolerance or record["b_abs_difference"] > tolerance:
            raise ValueError(f"Scheduler coefficients differ from the registered schedule: {record}")
    return a, b, record


# ----------------------------------------------------------------------------------------- arms / inputs ----

def train_source(arm, S, Y, O):
    """Clean source Z of the training state ``[N,4,h,w]``: A = Y in O cells and S elsewhere; B, C, D = S."""
    if arm == "A":
        return torch.where(torch.as_tensor(O, dtype=torch.bool, device=S.device)[:, None], Y, S)
    if arm in ("B", "C", "D"):
        return S
    raise ValueError(f"Unknown arm {arm}")


def condition_of(arm, P, S):
    """Clean image condition: A/B = PRE latent P, C = PRE-fill latent S, D = zeros (train and generate alike)."""
    if arm in ("A", "B"):
        return P
    if arm == "C":
        return S
    if arm == "D":
        return torch.zeros_like(P)
    raise ValueError(f"Unknown arm {arm}")


def pack_inputs(noisy, condition, label_fractions, edit_fraction):
    """``[N,12]`` = noisy 4 | condition 4 | PRE label fractions 3 | edit-mask fraction 1 (card §5)."""
    parts = (noisy, condition, label_fractions, edit_fraction)
    n, _, h, w = noisy.shape
    for (name, channels), value in zip(LAYOUT, parts):
        if tuple(value.shape) != (n, channels, h, w):
            raise ValueError(f"{name}: expected {(n, channels, h, w)}, got {tuple(value.shape)}")
    return torch.cat([value.to(device=noisy.device, dtype=noisy.dtype) for value in parts], dim=1)


def head(unet, inputs, embeddings, timestep=TIMESTEP):
    """One conditional forward ``h`` [N,4,h,w] at ``timestep`` (shape and finiteness checked)."""
    from .text3d_image_only_model import _prediction

    timesteps = torch.full((len(inputs),), int(timestep), dtype=torch.long, device=inputs.device)
    return _prediction(unet, inputs, timesteps, embeddings, (len(inputs), 4, *inputs.shape[2:]))


def reconstruct(x, h, a, b):
    """``Y_hat = (x - b h) / a``; no clamp."""
    return (x - b * h) / a


def head_target(x, Y, a, b):
    """Analytic ``h* = (x - a Y) / b``: the head output whose reconstruction is exactly ``Y``."""
    return (x - a * Y) / b


def masked_loss(Y_hat, Y, O):
    """Per slice ``.5 * sum_{4 ch, O} (Y_hat - Y)^2 / (4 count(O))``; a slice without O cells is refused."""
    mask = torch.as_tensor(O, device=Y_hat.device).float()[:, None]
    counts = mask.sum(dim=(1, 2, 3))
    if bool((counts <= 0).any()):
        raise ValueError("A slice without O cells reached the loss")
    error = (Y_hat.float() - Y.float().to(Y_hat.device)) ** 2
    return .5 * (mask * error).sum(dim=(1, 2, 3)) / (4 * counts)


def zero_edit_column(unet, column=EDIT_COLUMN):
    """Zero the conv_in input column of the edit-mask slot (the legacy SDF slot) before the common-init hash."""
    weight = unet.conv_in.weight
    if weight.ndim != 4 or weight.shape[1] != 12 or not 0 <= column < 12:
        raise ValueError(f"conv_in must take 12 input channels, got {tuple(weight.shape)}")
    before = float(weight[:, column].detach().abs().max())
    with torch.no_grad():
        weight[:, column].zero_()
    return {"column": int(column), "max_abs_before": before, "conv_in_shape": list(weight.shape),
            "reading": "zero initial contribution of the new edit-mask channel; it still receives gradients"}


def state_sha256(unet):
    from .e_series import state_dict_sha256

    return state_dict_sha256(unet)


# ------------------------------------------------------------------------------------------------- draws ----

class Draws:
    """Keyed uniforms and noise of draw slot ``(update, slot)``; the same in every arm and microbatch."""

    def __init__(self, stream, shape):
        self.stream, self.shape = str(stream), tuple(shape)

    def uniforms(self, update, slot):
        rng = np.random.default_rng(LE.keyed_seed(self.stream + "uniforms|", update, slot))
        return dict(zip(("patient", "pool", "slice"), (float(v) for v in rng.random(3))))

    def noise(self, update, slot):
        generator = torch.Generator().manual_seed(LE.keyed_seed(self.stream + "noise|", update, slot))
        return torch.randn(self.shape, generator=generator, dtype=torch.float32)


def _index(u, n):
    return min(int(u * n), n - 1)


def draw_item(data, patients, u, *, probability=.5):
    """``(alias, z, pool)``: patient uniform, then the rET-balanced pool of eligible slices (parent rule)."""
    alias = patients[_index(u["patient"], len(patients))]
    pools = data[alias]["pools"]
    if pools["positive"] and pools["negative"]:
        name = "positive" if u["pool"] < probability else "negative"
    else:
        name = "positive" if pools["positive"] else "negative"
    candidates = pools[name]
    return alias, int(candidates[_index(u["slice"], len(candidates))]), name


def plan_update(data, patients, draws, update, effective, *, probability=.5):
    """All draws of one update, before any microbatch split."""
    items = []
    for slot in range(effective):
        alias, z, pool = draw_item(data, patients, draws.uniforms(update, slot), probability=probability)
        items.append({"alias": alias, "z": z, "pool": pool, "slot": slot})
    return items


def expected_draws(data, draws, updates, effective, *, probability=.5):
    """Replay the planned draws without a model: digest and per-case/pool tally, before training."""
    patients, digest, tally = sorted(data), hashlib.sha256(), {}
    for update in range(1, updates + 1):
        items = plan_update(data, patients, draws, update, effective, probability=probability)
        digest.update(json.dumps(items, sort_keys=True).encode())
        _tally(tally, items)
    return digest.hexdigest(), tally


def _tally(total, items):
    for item in items:
        for key in (f"case|{item['alias']}", f"pool|{item['pool']}"):
            total[key] = total.get(key, 0) + 1
    total["draws"] = total.get("draws", 0) + len(items)
    return total


def _take(row, key, z):
    return row[key][z - row["start"]]


def build_batch(arm, items, data, draws, update):
    """CPU tensors of planned draws: arm source Z, target Y, loss cells O, conditions and keyed noise."""
    fields = {key: [] for key in ("Z", "Y", "O", "condition", "labels", "edit", "noise")}
    for item in items:
        row, z = data[item["alias"]], item["z"]
        P, S, Y = (_take(row, key, z)[None] for key in ("P", "S", "Y"))
        O = torch.as_tensor(_take(row, "O", z))[None]
        fields["Z"].append(train_source(arm, S, Y, O)[0])
        fields["Y"].append(Y[0])
        fields["O"].append(O[0])
        fields["condition"].append(condition_of(arm, P, S)[0])
        fields["labels"].append(_take(row, "labels", z))
        fields["edit"].append(torch.as_tensor(_take(row, "edit", z))[None])
        fields["noise"].append(draws.noise(update, item["slot"]))
    return {key: torch.stack([torch.as_tensor(v) for v in value]) for key, value in fields.items()}


# ---------------------------------------------------------------------------------------------- updates ----

def chunk_loss(unet, batch, rows, *, a, b, embedding, effective, precision):
    """Loss of one microbatch, divided so that the sum over chunks is the effective-batch mean."""
    reference = next(unet.parameters())
    device = reference.device
    take = lambda key: batch[key][rows].to(device=device, dtype=torch.float32)
    a, b = a.to(device), b.to(device)
    x = a * take("Z") + b * take("noise")
    inputs = pack_inputs(x, take("condition"), take("labels"), take("edit")).to(reference.dtype)
    states = embedding.to(device=device, dtype=reference.dtype)[None].expand(len(x), -1, -1)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
        h = head(unet, inputs, states)
    losses = masked_loss(reconstruct(x, h.float(), a, b), take("Y"), batch["O"][rows].to(device))
    if not bool(torch.isfinite(losses).all()):
        raise FloatingPointError("Non-finite reconstruction loss")
    return losses.sum() / effective, losses.detach().float().cpu()


def run_update(unet, optimizer, batch, *, microbatch, precision, a, b, embedding):
    """One optimizer update over the planned batch (no clipping, as the parent); returns the log row."""
    effective = len(batch["Z"])
    optimizer.zero_grad(set_to_none=True)
    losses = []
    for start in range(0, effective, microbatch):
        loss, parts = chunk_loss(unet, batch, slice(start, min(start + microbatch, effective)), a=a, b=b,
                                 embedding=embedding, effective=effective, precision=precision)
        loss.backward()
        losses.append(parts)
    gradients = [p.grad.detach() for p in unet.parameters() if p.grad is not None]
    if not gradients:
        raise FloatingPointError("No gradients")
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(gradients)))
    if not bool(torch.isfinite(norm)):
        raise FloatingPointError("Non-finite gradients")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    losses = torch.cat(losses)
    return {"loss": float(losses.mean()), "loss_min": float(losses.min()), "loss_max": float(losses.max()),
            "gradient_norm": float(norm), "finite": True}


def train_arm(arm, unet, optimizer, data, draws, *, start, stop, effective, microbatch, precision, a, b, embedding,
              probability, log_path, ledger, say=print, report_every=50, error=None):
    """Updates ``start+1 .. stop`` of one arm, one JSON line per update; an OOM retries at microbatch 1.

    ``ledger`` (dict) keeps the running draw digest/tally and the count of successful updates. Returns the
    microbatch in use at the end.
    """
    patients = sorted(data)
    unet.train()
    began = time.perf_counter()
    digest = ledger.setdefault("digest", hashlib.sha256())
    for update in range(start + 1, stop + 1):
        items = plan_update(data, patients, draws, update, effective, probability=probability)
        batch = build_batch(arm, items, data, draws, update)
        while True:
            try:
                row = run_update(unet, optimizer, batch, microbatch=microbatch, precision=precision, a=a, b=b,
                                 embedding=embedding)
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
                say(f"{arm}: out of memory at update {update} with microbatch {microbatch}; retrying the same "
                    "planned update at microbatch 1 (effective batch and draws unchanged)")
                microbatch = 1
        digest.update(json.dumps(items, sort_keys=True).encode())
        _tally(ledger.setdefault("tally", {}), items)
        ledger["updates"] = ledger.get("updates", 0) + 1
        row.update(update=update, items_sha256=LE._json_sha(items), microbatch=microbatch)
        with Path(log_path).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        if update % report_every == 0 or update == stop:
            say(f"{arm}: update {update}/{stop}, loss {row['loss']:.5f}, "
                f"{(time.perf_counter() - began) / (update - start):.2f}s/update")
    return microbatch


# ---------------------------------------------------------------------------------------------- monitor ----

def monitor_batch(data, slices, seeds, stream):
    """Fixed tuple: per case the locked monitor slices x seeds; keyed noise per (case, z, seed)."""
    rows = {key: [] for key in ("P", "S", "Y", "O", "labels", "edit", "noise")}
    index = []
    for alias in sorted(slices):
        row = data[alias]
        for z in slices[alias]:
            for seed in seeds:
                for key in ("P", "S", "Y", "labels"):
                    rows[key].append(torch.as_tensor(_take(row, key, z)).float())
                rows["O"].append(torch.as_tensor(_take(row, "O", z)))
                rows["edit"].append(torch.as_tensor(_take(row, "edit", z))[None].float())
                generator = torch.Generator().manual_seed(LE.keyed_seed(stream, alias, z, seed))
                rows["noise"].append(torch.randn(tuple(rows["P"][-1].shape), generator=generator, dtype=torch.float32))
                index.append((alias, int(z), int(seed)))
    batch = {key: torch.stack(value) for key, value in rows.items()}
    batch["index"] = index
    return batch


@torch.no_grad()
def monitor(unet, batch, arm, *, a, b, embedding, chunk=2, stage=""):
    """Reconstruction loss on O of the fixed tuple: TRAIN_INPUT (the arm's own source) and GENERATION_INPUT (S).

    fp32 eval; the UNet's mode is restored afterwards. POST enters only as the scoring target Y.
    """
    was_training = unet.training
    unet.eval()
    reference = next(unet.parameters())
    device = reference.device
    rows = []
    try:
        for readout in READOUTS:
            for start in range(0, len(batch["S"]), chunk):
                part = slice(start, min(start + chunk, len(batch["S"])))
                take = lambda key, part=part: batch[key][part].to(device=device, dtype=torch.float32)
                S, P, Y, O = take("S"), take("P"), take("Y"), batch["O"][part].to(device)
                Z = train_source(arm, S, Y, O) if readout == "TRAIN_INPUT" else S
                x = a.to(device) * Z + b.to(device) * take("noise")
                inputs = pack_inputs(x, condition_of(arm, P, S), take("labels"), take("edit")).to(reference.dtype)
                states = embedding.to(device=device, dtype=reference.dtype)[None].expand(len(x), -1, -1)
                h = head(unet, inputs, states).float()
                losses = masked_loss(reconstruct(x, h, a.to(device), b.to(device)), Y, O).cpu()
                for n, value in enumerate(losses):
                    alias, z, seed = batch["index"][start + n]
                    rows.append({"stage": stage, "arm": arm, "readout": readout, "case": alias, "z": z,
                                 "seed": seed, "loss": float(value)})
    finally:
        unet.train(was_training)
    return rows


def adaptation(rows_250, rows_500, floor=1e-8):
    """``r = (L_250 - L_500) / max(L_250, floor)`` of the mean GENERATION_INPUT monitor loss.

    Rows of the first (250) and the endpoint (500) monitor; an empty readout is a bug and raises."""
    def mean(rows, name):
        losses = [r["loss"] for r in rows if r["readout"] == "GENERATION_INPUT"]
        if not losses or not all(math.isfinite(v) for v in losses):
            raise ValueError(f"No finite GENERATION_INPUT monitor loss at {name}")
        return float(np.mean(losses))

    l250, l500 = mean(rows_250, "L_250"), mean(rows_500, "L_500")
    return {"L_250": l250, "L_500": l500, "r": (l250 - l500) / max(l250, floor)}


def adaptation_flag(r_by_arm, *, r_D_min=.2, r_B_max=.05):
    """``D_STILL_ADAPTING`` when ``r_D >= r_D_min`` and ``r_B <= r_B_max`` (card §12); otherwise None."""
    r_D, r_B = r_by_arm.get("D"), r_by_arm.get("B")
    if r_D is None or r_B is None:
        return None
    return "D_STILL_ADAPTING" if r_D >= r_D_min and r_B <= r_B_max else None


# ------------------------------------------------------------------------------------------- generation ----

def generation_noise(stream, alias, seed, shape):
    """iid standard normal ``[L,4,h,w]`` of one (case, seed): rho = 0, the same in every arm."""
    generator = torch.Generator().manual_seed(LE.keyed_seed(stream, alias, seed))
    return torch.randn(tuple(shape), generator=generator, dtype=torch.float32)


@torch.no_grad()
def translate(unet, *, source, condition, labels, edit, noise, a, b, embedding, batch=2):
    """One conditional forward per slice at t = 501 from ``x = a S + b eps``; returns ``Y_hat`` [L,4,h,w] CPU fp32."""
    reference = next(unet.parameters())
    device = reference.device
    outputs = []
    for start in range(0, len(source), batch):
        rows = slice(start, min(start + batch, len(source)))
        take = lambda value, rows=rows: torch.as_tensor(value)[rows].to(device=device, dtype=torch.float32)
        x = a.to(device) * take(source) + b.to(device) * take(noise)
        inputs = pack_inputs(x, take(condition), take(labels), take(edit)).to(reference.dtype)
        states = embedding.to(device=device, dtype=reference.dtype)[None].expand(len(x), -1, -1)
        h = head(unet, inputs, states).float()
        outputs.append(reconstruct(x, h, a.to(device), b.to(device)).cpu())
    return torch.cat(outputs)


@torch.no_grad()
def encode_mean(vae, grid, batch):
    """Scaled posterior MEAN ``s * meanEnc`` of a ``[L,H,W]`` grid already clipped to [0, 1]."""
    from .generator_diagnostics_gpu import encode_posterior

    mean, _ = encode_posterior(vae, grid, batch)
    return mean * float(vae.config.scaling_factor)


@torch.no_grad()
def decode_unclipped(vae, latents, batch):
    """VAE decode of ``latents / s``, ``x / 2 + 0.5``, mean over channels, NO clamp; plus range statistics.

    Non-finite values are returned as they are (the caller fails the unit); statistics count them.
    """
    scale = float(vae.config.scaling_factor)
    reference = next(vae.parameters())
    images = []
    low, high, below, above, count, nonfinite = math.inf, -math.inf, 0, 0, 0, 0
    for start in range(0, len(latents), batch):
        chunk = torch.as_tensor(latents[start:start + batch])
        decoded = vae.decode(chunk.to(device=reference.device, dtype=reference.dtype) / scale).sample.float()
        values = (decoded / 2.0 + 0.5).mean(dim=1)
        finite = torch.isfinite(values)
        nonfinite += int((~finite).sum())
        if bool(finite.any()):
            kept = values[finite]
            low, high = min(low, float(kept.min())), max(high, float(kept.max()))
            below += int((kept < 0).sum())
            above += int((kept > 1).sum())
            count += kept.numel()
        images.append(values.cpu().numpy().astype(np.float32))
    stats = {"rule": "(decode(latents / s) / 2 + 0.5).mean(channels); unclipped", "values": count,
             "min": low if count else None, "max": high if count else None,
             "fraction_below_0": below / count if count else None,
             "fraction_above_1": above / count if count else None, "nonfinite": nonfinite}
    return np.concatenate(images), stats


# --------------------------------------------------------------------------------------- sanity checks ----

def analytic_checks(S, Y, O, noise, a, b, *, P=None):
    """float64 algebra on real latents (card §17 items 4 and 9): h* recovers Y in every arm, the sampled-noise
    counterexample returns S, ``h = eps`` returns S and ``h = 0`` returns ``S + (b/a) eps``."""
    S, Y, noise = (torch.as_tensor(v).double() for v in (S, Y, noise))
    O = torch.as_tensor(O, dtype=torch.bool)
    a, b = float(a), float(b)
    out = {}
    for arm in ARMS:
        Z = train_source(arm, S, Y, O)
        x = a * Z + b * noise
        out[f"{arm}_hstar_reconstruction_max_abs"] = float((reconstruct(x, head_target(x, Y, a, b), a, b) - Y).abs().max())
        if arm == "A":
            inside = O[:, None].expand_as(x)
            out["A_hstar_equals_eps_in_O_max_abs"] = float((head_target(x, Y, a, b) - noise)[inside].abs().max())
        else:
            expected = noise + (a / b) * (S - Y)
            out[f"{arm}_hstar_formula_max_abs"] = float((head_target(x, Y, a, b) - expected).abs().max())
    x = a * S + b * noise
    out["sampled_noise_counterexample_returns_S_max_abs"] = float((reconstruct(x, noise, a, b) - S).abs().max())
    out["noop_h_eps_returns_S_max_abs"] = out["sampled_noise_counterexample_returns_S_max_abs"]
    out["h_zero_returns_S_plus_b_over_a_eps_max_abs"] = float(
        (reconstruct(x, torch.zeros_like(x), a, b) - (S + (b / a) * noise)).abs().max())
    out["pass"] = all(value < 1e-9 for key, value in out.items() if key.endswith("max_abs"))
    if P is not None:
        out["D_condition_is_zero"] = bool((condition_of("D", torch.as_tensor(P), torch.as_tensor(S)) == 0).all())
    return out


def next_update_exact(make_model, batch, *, a, b, embedding, lr, weight_decay, microbatch=2):
    """CPU determinism of the checkpoint contract on a small model: after one update, an in-memory copy of model,
    optimizer and RNG continues with a second update bitwise equal to the original's second update."""
    def optimizer_of(model):
        return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr, weight_decay=weight_decay)

    with torch.random.fork_rng(devices=[]):  # the run's global RNG is left as it was
        return _next_update_exact(make_model, optimizer_of, batch, a=a, b=b, embedding=embedding, microbatch=microbatch)


def _next_update_exact(make_model, optimizer_of, batch, *, a, b, embedding, microbatch):
    torch.manual_seed(0)
    model = make_model()
    model.train()
    optimizer = optimizer_of(model)
    run = lambda m, o: run_update(m, o, batch, microbatch=microbatch, precision="fp32", a=a, b=b, embedding=embedding)
    first = run(model, optimizer)
    saved = {"model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(optimizer.state_dict()),
             "rng": torch.get_rng_state()}
    second = run(model, optimizer)
    after = {k: v.detach().clone() for k, v in model.state_dict().items()}
    copy_model = make_model()
    copy_model.load_state_dict(saved["model"])
    copy_model.train()
    copy_optimizer = optimizer_of(copy_model)
    copy_optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["rng"])
    replay = run(copy_model, copy_optimizer)
    equal = all(torch.equal(after[k], v) for k, v in copy_model.state_dict().items())
    return {"first_loss": first["loss"], "second_loss": second["loss"], "replayed_loss": replay["loss"],
            "state_bitwise_equal": bool(equal), "loss_bitwise_equal": second["loss"] == replay["loss"],
            "pass": bool(equal and second["loss"] == replay["loss"])}
