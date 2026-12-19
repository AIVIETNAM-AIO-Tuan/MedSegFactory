"""EXP034 TRAIN-only codec. HR_A1 reconstruction plus whole-subject ID3 Tversky.

The 031 and 032 packages are frozen. Their checkpoint and case writers operate
only on the local phase directory. The outer runner handles durable snapshots.
"""
from __future__ import annotations

import gc
import time
from pathlib import Path

import torch

from ..msf3d import rng
from ..msf3d import vae031_fit as baseline
from ..msf3d import vae031_run as V
from ..msf3d import vae_fit as VF
from ..msf3d.vae031_grid import spread_weights, upsample
from ..vae032 import fit as aux032
from ..vae032 import run as parent

ARM = "HR_A1_TVERSKY"


def _design(repo, config):
    aux, spec, base, original, digest = parent.configuration(Path(repo))
    chunk = config["codec_chunk"]
    if (config["experiment"] != "EXP-2026-034" or config.get("codec", ARM) != ARM
            or type(chunk) is not int or chunk < 1):
        raise ValueError("Expect EXP034 and a positive integer codec_chunk")
    return (aux["loss"], spec, base, original,
            V.R.config_sha256([digest, V.normalized_hash(Path(__file__)), config]))


def make_backend(repo, data_root, device):
    """Reuse the TRAIN lock and frame logic without loading model weights."""
    _, _, base, original, _ = parent.configuration(Path(repo))
    data_root = Path(data_root).absolute()
    home = data_root.parents[1]
    bundle = home / original["data"]["soft_cavity_bundle"]["path"]
    if not bundle.is_file():
        bundle = home / "qc/text3d_gpu_inputs_20261205_r1/text3d_gpu_inputs_20261205_r1.zip"
    if not bundle.is_file():
        raise FileNotFoundError("Expected EXP029 soft cavity bundle")
    return V.Vae030Backend(base, original, repo_root=Path(repo), data_root=data_root, device=device,
                           bundle_path=bundle, case_cache=1)


def _factory(base, device):
    return parent.source(base, device, None, Path("/content/exp034_hf"))


def _precision(device):
    return torch.bfloat16 if torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported() else None


def _fit_mask(model, row, cfg_fit, loss_cfg, update, chunk, autocast_dtype):
    """Stream HR decoder activations, keeping A1 and native volume measures distinct."""
    x = row["x"].to(next(model.parameters()))
    depth = x.size(2)
    if not (x.abs() == 1).all() or ((x[0] > 0).sum(0) > 1).any():
        raise VF.DataError("Expected class-separated RGB mask in {-1,+1}")
    weights = baseline.voxel_weights(row, "A1", device=x.device, dtype=x.dtype)
    valid = torch.as_tensor(row["domain"], device=x.device, dtype=x.dtype)
    n = int(valid.sum())
    n_positive = int(((x[0, 2] > 0) & (valid > 0)).sum())
    beta = float(cfg_fit["kl_weight"])
    factor = float(cfg_fit["row_weights"]["mask"])
    strength = float(loss_cfg["weight"])
    noise = None

    def forward(start, stop):
        # Reuse one CPU draw, including when replaying the positive mask.
        nonlocal noise
        target = upsample(x[0, :, start:stop].transpose(0, 1), is_mask=True)
        with VF._autocast(x.device, autocast_dtype):
            mu, lv = model.moments(x, start, stop, is_mask=True)
        mu, lv = mu.to(x.dtype), lv.to(x.dtype)
        if mu.shape != lv.shape or mu.ndim != 4 or mu.shape[0] != stop - start:
            raise VF.DataError("Invalid HR mask posterior shape")
        if noise is None:
            noise = VF.draw_xi((depth, *mu.shape[1:]), update, "mask")
        xi = noise[start:stop].to(mu)
        if mu.shape != xi.shape:
            raise VF.DataError("Mask latent grid changed between chunks")
        z = mu + torch.exp(lv / 2) * xi
        with VF._autocast(x.device, autocast_dtype):
            decoded = model.decode(z)
        raw = decoded.to(x.dtype)
        if raw.shape != target.shape:
            raise VF.DataError("Mask decoder and target grids differ")
        logits = aux032.ret_logits(raw, loss_cfg["logit_scale"])
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"update {update}: non-finite ID3 logit")
        return raw, target, logits, mu, lv

    spans = [(i, min(i + chunk, depth)) for i in range(0, depth, chunk)]
    totals = x.new_zeros(3)
    counts = None
    if n_positive:
        # Obtain dT/d(TP,FP,FN) once for the entire subject, never per chunk.
        counts = x.new_zeros(3)
        with torch.no_grad():
            for start, stop in spans:
                _, target, t, _, _ = forward(start, stop)
                counts += aux032._counts(t, target[:, 2] > 0, spread_weights(valid[start:stop]))
        counts.requires_grad_()
        value = aux032._tversky(counts, loss_cfg["tversky"])
        slope = torch.autograd.grad(value, counts)[0]
        totals[2] = value.detach()
        replay = x.new_zeros(3)

    for start, stop in spans:
        raw, target, t, mu, lv = forward(start, stop)
        r = ((raw - target).abs().mean(1) * spread_weights(weights[start:stop])).sum()
        k = VF.kl_term(mu, lv) * ((stop - start) / depth)
        totals[:2] += torch.stack((r.detach(), k.detach()))
        mass = spread_weights(valid[start:stop])
        if counts is not None:
            part = aux032._counts(t, target[:, 2] > 0, mass)
            replay += part.detach()
            aux = torch.dot(slope, part)  # gradient only, not the reported objective
        else:
            aux = (torch.sigmoid(t) * mass).sum() / n
            totals[2] += aux.detach()
        (factor * (r + beta * k + strength * aux)).backward()

    if counts is not None and not torch.allclose(counts.detach(), replay):
        raise VF.DataError("Tversky mask replay changed its whole-volume statistics")
    if not torch.isfinite(totals).all():
        raise FloatingPointError(f"update {update}: non-finite mask loss")
    r, k, aux = totals.tolist()
    return {"R": r, "K": k, "L": r + beta * k + strength * aux, "weight": factor, "aux": aux,
            "aux_weight": strength, "domain_voxels": n, "valid_id3_voxels": n_positive,
            "soft_counts": None if counts is None else dict(zip(("tp", "fp", "fn"), counts.detach().tolist())),
            "mask_passes": 2 if counts is not None else 1, "xi_sha256": rng.tensor_sha256(noise)}


def train_step(model, optimizer, rows, *, cfg_fit, loss_cfg, update, chunk, autocast_dtype=None):
    """One subject, three rows, one clip and one optimizer step."""
    started = time.perf_counter()
    if model.kind != "HR" or type(chunk) is not int or chunk < 1:
        raise ValueError("Expected HR model and positive slice chunk")
    VF._check_trainable(model)
    VF._check_rows(rows, "A1")
    for name in VF.ROWS:
        VF._check_input(rows[name], name, update)
        if rows[name]["x"].shape != rows["pre"]["x"].shape:
            raise VF.DataError("PRE, POST and mask must share the native grid")
    held = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if held != {id(p) for p in model.parameters()}:
        raise ValueError("Optimizer must hold exactly this model's parameters")

    clip = float(cfg_fit["clip_norm"])
    optimizer.zero_grad(set_to_none=True)
    try:
        records = {name: baseline._fit_row(model, rows[name], name, "A1", cfg_fit, update, chunk, autocast_dtype)
                   for name in ("pre", "post")}
        records["mask"] = _fit_mask(model, rows["mask"], cfg_fit, loss_cfg, update, chunk, autocast_dtype)
        missing = [key for key, p in model.named_parameters() if p.grad is None]
        if missing:
            raise VF.DataError(f"Missing gradient at update {update}: {missing[:3]}")
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True))
        optimizer.step()
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise
    return {"update": int(update), "arm": ARM, "rows": records,
            "loss": sum(v["L"] * v["weight"] for v in records.values()),
            "grad_norm": norm, "clip_norm": clip, "clipped": norm > clip, "steps": 1,
            "lr": float(optimizer.param_groups[0]["lr"]), "seconds": time.perf_counter() - started}


def profile_codec(repo, config, device):
    """Two disposable updates on the largest registered grid, including warm AdamW state."""
    loss_cfg, spec, base, _, _ = _design(repo, config)
    shape = max(spec["profile_shapes"], key=lambda s: s[0] * s[1] * s[2])
    cuda = torch.device(device).type == "cuda"
    dtype = _precision(device)
    print(f"{ARM} synthetic profile {shape}, chunk {config['codec_chunk']}", flush=True)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    rows = aux032.synthetic_rows(shape)
    # The real loader places all three inputs on device before train_step.
    for row in rows.values():
        row["x"] = row["x"].to(device)
    del row
    model = _factory(base, device)("HR")
    opt = V._prepare_training(model, base)
    updates = []
    for i in (1, 2):
        print(f"{ARM} synthetic update {i}/2", flush=True)
        V._sync(device)
        start = time.monotonic()
        rec = train_step(model, opt, rows, cfg_fit=base["fit"], loss_cfg=loss_cfg, update=i,
                         chunk=config["codec_chunk"], autocast_dtype=dtype)
        V._sync(device)
        updates.append({"loss": rec["loss"], "seconds": time.monotonic() - start})
        print(f"{ARM} {i}/2 {updates[-1]}", flush=True)
    result = {"arm": ARM, "shape": shape, "chunk": config["codec_chunk"], "updates": updates,
              "seconds": sum(item["seconds"] for item in updates), "autocast": str(dtype),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
              "free_bytes": torch.cuda.mem_get_info(device)[0] if cuda else None}
    del opt, model, rows
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    return result


def _check_history(records, schedule, plan, final):
    if (len(records) > plan["updates"] or len(records) % plan["checkpoint_every"]
            or final != (len(records) == plan["updates"])
            or any(row["arm"] != ARM or row["update"] != i or row["steps"] != 1
                   or row["alias"] != schedule[i - 1][-1] for i, row in enumerate(records, 1))):
        raise V.R.IntegrityError("EXP034 checkpoint contradicts the frozen FIT22 history")


def _fit(backend, base, folder, identity, make, chunk, dtype, loss_cfg, persist):
    roles, plan = identity["roles"], base["fit"]
    order = [tuple(s) for s in backend.fit_schedule()]
    if (order != VF.update_schedule(roles["FIT22"], plan["epochs"], seed=plan["seed"])
            or len(order) != plan["updates"] or set(roles["FIT22"]).intersection(roles["CHECK2"])):
        raise V.R.IntegrityError("Invalid FIT22 schedule or CHECK2 leak")
    model = make("HR")
    opt = V._prepare_training(model, base)
    records, final = V.restore_checkpoint(folder, identity=identity, model=model, optimizer=opt)
    _check_history(records, order, plan, final)
    if not final and any((folder / name).exists() for name in ("history.json", "identity.json", *V.MODES)):
        raise V.R.IntegrityError("Final codec outputs exist without a final checkpoint")
    if records:
        print(f"{ARM} verified checkpoint {len(records)}/{len(order)} final={final}", flush=True)
    for update, epoch, alias in order[len(records):]:
        rec = train_step(model, opt, backend.fit_rows(alias), cfg_fit=plan, loss_cfg=loss_cfg,
                         update=update, chunk=chunk, autocast_dtype=dtype)
        records.append(dict(rec, alias=alias))
        print(f"{ARM} epoch {epoch}/{plan['epochs']} update {update}/{len(order)} {alias} "
              f"loss {rec['loss']:.6f} mask aux {rec['rows']['mask']['aux']:.6f} "
              f"grad {rec['grad_norm']:.4f} {rec['seconds']:.1f}s", flush=True)
        if update % plan["checkpoint_every"] == 0 or update == len(order):
            V.save_checkpoint(folder, identity=identity, model=model, optimizer=opt,
                              records=records, final=update == len(order))
            print(f"{ARM} checkpoint {update}/{len(order)} saved locally", flush=True)
            persist()
    del opt, model
    gc.collect()
    model = make("HR")
    saved, final = V.restore_checkpoint(folder, identity=identity, model=model, optimizer=None)
    if not final or saved != records:
        raise V.R.IntegrityError("EXP034 final checkpoint did not reload")
    V.put(folder / "history.json", saved)
    return model.eval().requires_grad_(False)


def _evaluate(backend, model, folder, identity, original, formats, chunk, persist):
    roles = identity["roles"]
    state_hash = V.weights.state_sha256(model.state_dict())
    V.put(folder / "identity.json", {**identity, "state_sha256": state_hash})
    tables = {mode: [] for mode in V.MODES}
    rule = V.parent.codec_rule(original)
    changed = False
    for index, alias in enumerate(roles["CHECK2"] + roles["FIT22"], 1):
        for mode in V.MODES:
            reused = (folder / mode / f"{alias}.json").exists()
            row = V._case(folder, model, backend, alias, mode, chunk, rule, roles, state_hash)
            changed |= not reused
            tables[mode].append(row)
            done = sum(map(len, tables.values()))
            print(f"{ARM} V {done}/96 {alias} {mode} {'verified' if reused else 'saved'} "
                  f"ID3={row['id3_dice']}", flush=True)
        if changed and index in (6, 12, 18):
            persist()
            changed = False
    result = V.decide(tables, original, roles, formats)
    document = dict(result, tables=tables, state_sha256=state_hash, identity=identity)
    V.put(folder.parent / "decision.json", document)
    print(ARM, result["decision"]["decision"], flush=True)
    persist()
    return document


def run_codec(repo, data_root, root, config, device, persist):
    """FIT22 only. Resume committed epochs, then reuse verified reconstruction receipts."""
    root, inputs = Path(root).resolve(), Path(data_root).resolve()
    if (root.is_relative_to(inputs) or inputs.is_relative_to(root)
            or any(p.startswith(("EXP-2026-031", "EXP-2026-032")) for p in root.parts)):
        raise V.R.IntegrityError("Use a separate EXP034 codec directory")
    loss_cfg, _, base, original, digest = _design(repo, config)
    if (root / "run.json").exists() and V.get(root / "run.json")["design"] != digest:
        raise V.R.IntegrityError("Codec design changed on resume")
    print(f"{ARM} checking TRAIN lock and 24 references", flush=True)
    backend = make_backend(repo, data_root, device)
    lock, roles = V.cohort(backend, base, original)
    meta = {"experiment": config["experiment"], "design": digest, "cohort": lock["lock_sha256"],
            "roles": roles, "source": base["vae_source"]["files"]}
    V.put(root / "run.json", meta)
    dtype = _precision(device)
    name = torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else "cpu"
    sessions = root / "sessions"
    cross = any(V.get(p)["device"] != name for p in sessions.glob("*.json"))
    print(ARM, name, "CROSS_DEVICE" if cross else "", flush=True)
    V.put(sessions / f"{time.time_ns()}.json", {"device": name, "cross_device": cross,
                                              "torch": str(torch.__version__), "autocast": str(dtype)})
    formats = []
    for i, alias in enumerate(lock["aliases"], 1):
        formats.append(dict(backend.format_round_trip(V.RGB, alias), alias=alias))
        print(f"{ARM} F0 {i}/24", flush=True)
    if len(formats) != 24 or not V.mx.format_gate(formats, original["codec_gate"]["format_image_max_error"])["pass"]:
        raise V.R.IntegrityError("EXP034 F0 failed before VAE")
    folder = root / ARM
    identity = {**meta, "arm": ARM}
    chunk = config["codec_chunk"]
    model = _fit(backend, base, folder, identity, _factory(base, device), chunk, dtype, loss_cfg, persist)
    return _evaluate(backend, model, folder, identity, original, formats, chunk, persist)


def load_codec(repo, root, config, device):
    """Load only the frozen, fully scored and passing HR model for diffusion."""
    root = Path(root)
    _, _, base, _, digest = _design(repo, config)
    meta = V.get(root / "run.json")
    result = V.get(root / "decision.json")
    identity = {**meta, "arm": ARM}
    folder = root / ARM
    if (meta["design"] != digest or meta["experiment"] != config["experiment"]
            or meta["source"] != base["vae_source"]["files"] or result["identity"] != identity
            or result["decision"]["decision"] != "CODEC_PASS"
            or V.get(folder / "identity.json") != {**identity, "state_sha256": result["state_sha256"]}):
        raise V.R.IntegrityError("EXP034 requires CODEC_PASS on the matching frozen HR weights")
    model = _factory(base, device)("HR")
    records, final = V.restore_checkpoint(folder, identity=identity, model=model, optimizer=None)
    plan = base["fit"]
    schedule = VF.update_schedule(meta["roles"]["FIT22"], plan["epochs"], seed=plan["seed"])
    _check_history(records, schedule, plan, final)
    if (not final or V.get(folder / "history.json") != records
            or V.weights.state_sha256(model.state_dict()) != result["state_sha256"]):
        raise V.R.IntegrityError("EXP034 codec and V weights differ")
    return model.eval().requires_grad_(False)
