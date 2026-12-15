"""EXP-2026-030 §4: adaptation of the shared AutoencoderKL3D (card §4.1-§4.3), testable on the CPU.

One update = one FIT22 person, three independent rows in the fixed order ``pre``, ``post``, ``mask`` (PRE T1ce image,
POST T1ce image, POST label in ``class_separated_rgb``), each passed alone through the SAME encoder and decoder
(no channel mixing, no row sees another row; the rows share weights only). Per row ``h``:

- ``mean, logvar = encode_moments_train(vae, X_h)`` (the dense path of ``vae.encode_moments``, logvar clamped to
  [-30, 20], walked module by module with optional activation checkpointing);
- ``xi = rng.normal(mean.shape[1:], "EXP-2026-030", "vae_fit_xi", update, h)`` (named CPU stream, then the device;
  the arm is not a name, so A0 and A1 draw the same ``xi``); ``z = mean + exp(logvar / 2) * xi``;
- ``Y = decode_train(vae, z)``: raw decoder output, never clipped, no scale 0.18215, no DDPM noise;
- ``e = voxel_error(Y, X)`` (mean over the 3 channels of ``|Y - X|``), ``R_h = row_objective(e, domain_h, arm, ...)``
  (A0: G; A1: G on PRE, ``(G + B) / 2`` on POST image and POST label), ``K_h = kl_term(mean, logvar)``;
- ``L_h = R_h + kl_weight * K_h``; ``(row_weight_h * L_h).backward()``; the row's graph is freed before the next row.

Then ONE ``clip_grad_norm_(clip_norm)`` over the accumulated gradient and ONE ``optimizer.step()``. Master weights
are fp32 (fp64 is accepted for CPU tests only); bf16 autocast (``autocast_dtype``) wraps only the encoder and decoder
calls; moments are cast back to the parameter dtype, and ``z``, the losses, the KL and every reduction run in fp32.

Public names (contract of the three EXP030 implementers; optional keywords marked *):

- ``encode_moments_train(vae, x, *, checkpoint=True) -> (mean, logvar)``;
  ``decode_train(vae, z, *, checkpoint=True) -> y``.
- ``kl_term(mean, logvar)``, ``voxel_error(y, x)``.
- ``class_regions(ids_model, valid_model) -> dict`` (numpy): ``ID0``, ``ID1``, ``ID2`` bool masks (& valid),
  ``ID3_pieces`` (list of bool masks: the 26-connected components of the ORIGINAL ``ids == 3`` on the whole model grid,
  ``metrics.piece_masks`` order, each & valid; only pieces with a non-empty valid part), ``record`` (JSON-safe counts:
  every piece with whole and valid voxels and a ``missing`` flag, class voxels outside valid).
- ``row_objective(err, domain, *, arm, regions=None) -> (R, record)``.
- ``fit_update(vae, optimizer, rows, *, arm, cfg_fit, update, autocast_dtype=None, checkpoint=True,
  stream*="vae_fit_xi") -> record``; ``accumulate_rows(...)`` (*: the three rows and their backward passes without
  the clip and the step; ``fit_update`` calls it).
- ``make_optimizer(vae, cfg_fit)``, ``train_mode(vae)``, ``epoch_order(aliases, epoch, *, seed)``,
  ``update_schedule(aliases, epochs, *, seed)``.
- ``train_fit(vae, optimizer, get_rows, start_update, stop_update, *, arm, cfg_fit, schedule, checkpoint_cb,
  autocast_dtype=None, checkpoint*=True, forbidden*=(), say*=None) -> records``.
- ``frozen_copy(state_dict, **vae_kwargs)``.
- ``profile_fit(make_vae, shapes_zyx, cfg_fit, *, device, autocast_dtype, measure_checkpoint=True, arm*="A1",
  checkpoint*=True, forbid*=None, tmp_dir*=None, shape_counts*=None) -> record``; ``synthetic_rows(shape_zyx)`` (*).
- ``draw_xi(shape, update, row, *, stream="vae_fit_xi")`` (*), ``DataError`` (*).

Choices made where the contract leaves room (also in the implementer's report):

1. ``DataError`` subclasses ``run.IntegrityError``: an empty loss domain, bad ids, non-bool masks, shape mismatches,
   non-finite or out-of-range inputs are hard stops, never read as a bad VAE.
2. Checkpoint segments: encoder ``conv_in``, every ResNet, every downsampler, the middle ResNet / attention / ResNet,
   then the tail ``conv_norm_out -> SiLU -> conv_out -> quant_conv``; decoder head ``post_quant_conv -> conv_in``
   (one segment, latent sized), middle, every ResNet and upsampler, tail ``conv_norm_out -> SiLU -> conv_out``.
   The segment inputs stay alive (full resolution at the first and last levels); everything else is recomputed.
   Inside a segment GroupNorm (full-volume statistics) -> SiLU -> conv and the upsampling conv run in Z slabs with
   their halo (``vae_slab_grad``, ``SLAB_VOXELS``): under autocast the dense path holds several full-volume fp32
   copies at once (9 GiB each at 256 channels) and ran out of memory on an 80-GB A100 (r1, 2026-12-15).
3. ``row_objective`` intersects every class region with the row's loss domain (the domain is authoritative) and
   records the region voxels outside it; a piece with no voxel in the domain is counted missing (never replaced).
   Under A0 the class numbers and B are recorded as DESCRIPTIVE values (computed without gradient, not in R) when
   regions are given, so A0 and A1 can be read on the same numbers.
4. The PRE row never takes regions (A1: PRE uses G): regions on ``rows["pre"]`` are refused; A1 refuses POST rows
   without regions (it would silently fall back to G).
5. A non-finite gradient is detected after each row's backward (the cumulative norm), so the error names the row;
   the clip's total norm is checked again before the step. On any such error the gradients are cleared and neither
   the parameters nor the optimizer state change.
6. Epochs are 1-based; ``epoch_order`` sorts the aliases, then ``torch.randperm`` with the CPU generator of the stream
   ("EXP-2026-030", "vae_fit_order", seed, epoch). The schedule should be stored by the caller (torch versions may
   change ``randperm``).
7. ``profile_fit`` uses its own noise stream ("vae_profile_xi", update 1) so no profile draw equals a fit draw;
   times of the first row kinds include warm-up, the full ``fit_update`` is measured after them.
8. The moment-level gradient split (``moment_grad_norm`` total from ``retain_grad`` vs ``moment_grad_norm_kl`` from the
   analytic KL derivative, both times the row weight) answers "Kiểm riêng norm gradient và phần đóng góp của K".

By construction the two attention key biases (``*.mid_block.attentions.0.to_k.bias``) get a zero gradient: a constant
added to every key shifts all logits of a query equally and the softmax is invariant to it. Numerically they show
rounding-level values (~1e-19); every other tensor gets a finite non-zero gradient (CPU test).
"""
from __future__ import annotations

import contextlib
import gc
import os
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

from . import metrics as MX
from . import rng
from . import vae_slab_grad as SG
from . import weights as WT
from .run import IntegrityError
from .vae import LOGVAR_RANGE, AutoencoderKL3D

STREAM_ROOT = "EXP-2026-030"
XI_STREAM = "vae_fit_xi"
ORDER_STREAM = "vae_fit_order"
PROFILE_STREAM = "vae_profile"
PROFILE_XI_STREAM = "vae_profile_xi"
ROWS = ("pre", "post", "mask")
REGION_ROWS = ("post", "mask")
ARMS = ("A0", "A1")
CLASSES = ("ID0", "ID1", "ID2")
LABEL_IDS = (0, 1, 2, 3)
MASTER_DTYPES = (torch.float32, torch.float64)
SLAB_VOXELS = 786432  # output voxels per Z slab of the checkpointed path (16 planes of 256 x 192); memory only


class DataError(IntegrityError):
    """A data problem of a fit row (empty loss domain, bad ids or masks, bad input): a hard stop."""


# ------------------------------------------------------------------------------------------------ helpers ----
def _acc(*dtypes):
    return torch.float64 if any(d == torch.float64 for d in dtypes) else torch.float32


def _param(vae):
    p = next(vae.parameters())
    return p.device, p.dtype


def _autocast(device, dtype):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=torch.device(device).type, dtype=dtype)


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _segment(function, x, checkpoint):
    if checkpoint:
        return torch.utils.checkpoint.checkpoint(function, x, use_reentrant=False)
    return function(x)


def _dense_only(vae):
    chunked = [name for name, m in vae.named_modules() if getattr(m, "chunk_voxels", None) is not None]
    if chunked:
        raise ValueError(f"Training needs the dense VAE path (chunk_voxels None); set on {chunked[:3]}")


def _check_trainable(vae):
    _dense_only(vae)
    _, dtype = _param(vae)
    if dtype not in MASTER_DTYPES:
        raise ValueError(f"Master weights must be float32 (float64 for CPU tests), got {dtype}")
    frozen = [n for n, p in vae.named_parameters() if not p.requires_grad]
    if not vae.training or frozen:
        raise ValueError(f"Call train_mode(vae) first (training={vae.training}, frozen tensors {frozen[:3]})")


def _grad_norm(params):
    grads = [p.grad.detach() for p in params if p.grad is not None]
    if not grads:
        return torch.zeros(())
    acc = _acc(*(g.dtype for g in grads))
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.to(acc), 2.0) for g in grads]), 2.0)


def _mask_on(mask, like, what):
    """``mask`` (numpy or torch bool, shape of ``like``) as a torch bool tensor on ``like``'s device."""
    if isinstance(mask, np.ndarray):
        if mask.dtype != np.bool_:
            raise DataError(f"{what} must be a bool mask, got {mask.dtype}")
        mask = torch.tensor(mask)
    elif not torch.is_tensor(mask) or mask.dtype != torch.bool:
        raise DataError(f"{what} must be a bool mask, got {getattr(mask, 'dtype', type(mask).__name__)}")
    if tuple(mask.shape) != tuple(like.shape):
        raise DataError(f"{what} has shape {tuple(mask.shape)}, the error map {tuple(like.shape)}")
    return mask.to(like.device)


def draw_xi(shape, update, row, *, stream=XI_STREAM):
    """The posterior noise of one row of one update: CPU float32 from ("EXP-2026-030", stream, update, row)."""
    if isinstance(update, bool) or not isinstance(update, int):
        raise TypeError(f"update must be an int, got {type(update).__name__}")
    return rng.normal(tuple(int(s) for s in shape), STREAM_ROOT, str(stream), int(update), str(row))


# ------------------------------------------------------------------------------------------ dense network ----
def _resnet(block, h, checkpoint):
    if not checkpoint:
        return block(h)
    return _segment(lambda t: SG.resnet(block, t, SLAB_VOXELS), h, True)


def _upsample(block, h, checkpoint):
    if not checkpoint:
        return block(h)
    return _segment(lambda t: SG.upsample_conv(block.conv, t, SLAB_VOXELS), h, True)


def _norm_act_conv(norm, conv, h, checkpoint):
    return SG.norm_act_conv(norm, conv, h, SLAB_VOXELS) if checkpoint else conv(F.silu(norm(h)))


def _mid(block, h, checkpoint):
    h = _resnet(block.resnets[0], h, checkpoint)
    h = _segment(block.attentions[0], h, checkpoint)
    return _resnet(block.resnets[1], h, checkpoint)


def encode_moments_train(vae, x, *, checkpoint=True):
    """``(mean, logvar)`` of ``x`` [B, 3, Z, Y, X]: the dense ``vae.encode_moments`` walked module by module.

    With ``checkpoint`` every segment (see the module docstring) runs under ``torch.utils.checkpoint`` (non-reentrant),
    activations recomputed in the backward pass, and every GroupNorm -> SiLU -> conv and upsampling conv is evaluated
    in Z slabs (``vae_slab_grad``): the dense result up to floating-point summation order."""
    _dense_only(vae)
    vae._check(x, vae.in_channels, "VAE input")
    if any(int(s) % vae.factor for s in x.shape[2:]):
        raise ValueError(f"VAE input {tuple(x.shape[2:])} is not a multiple of {vae.factor} on every axis")
    enc = vae.encoder

    def tail(h):
        return vae.quant_conv(_norm_act_conv(enc.conv_norm_out, enc.conv_out, h, checkpoint))

    h = _segment(enc.conv_in, x, checkpoint)
    for block in enc.down_blocks:
        for resnet in block.resnets:
            h = _resnet(resnet, h, checkpoint)
        if block.downsamplers is not None:
            h = _segment(block.downsamplers[0], h, checkpoint)
    h = _mid(enc.mid_block, h, checkpoint)
    mean, logvar = torch.chunk(_segment(tail, h, checkpoint), 2, dim=1)
    return mean, torch.clamp(logvar, *LOGVAR_RANGE)


def decode_train(vae, z, *, checkpoint=True):
    """``y`` [B, 3, 8d, 8h, 8w] from ``z`` [B, 4, d, h, w]: the dense ``vae.decode`` walked module by module (no scale,
    raw output, never clipped)."""
    _dense_only(vae)
    vae._check(z, vae.latent_channels, "VAE latent")
    dec = vae.decoder

    def head(t):
        return dec.conv_in(vae.post_quant_conv(t))

    def tail(t):
        return _norm_act_conv(dec.conv_norm_out, dec.conv_out, t, checkpoint)

    h = _segment(head, z, checkpoint)
    h = _mid(dec.mid_block, h, checkpoint)
    for block in dec.up_blocks:
        for resnet in block.resnets:
            h = _resnet(resnet, h, checkpoint)
        if block.upsamplers is not None:
            h = _upsample(block.upsamplers[0], h, checkpoint)
    return _segment(tail, h, checkpoint)


# ------------------------------------------------------------------------------------------------ losses ----
def kl_term(mean, logvar):
    """``mean(0.5 (mean^2 + exp(logvar) - 1 - logvar))`` over the whole tensor, in fp32 (fp64 for fp64 input)."""
    if tuple(mean.shape) != tuple(logvar.shape):
        raise ValueError(f"mean {tuple(mean.shape)} and logvar {tuple(logvar.shape)} differ in shape")
    acc = _acc(mean.dtype, logvar.dtype)
    m, lv = mean.to(acc), logvar.to(acc)
    return (0.5 * (m * m + torch.exp(lv) - 1.0 - lv)).mean()


def voxel_error(y, x):
    """``e = mean over the 3 channels of |y - x|`` -> [Z, Y, X] in fp32 (fp64 for fp64 input).

    ``y`` and ``x`` are [3, Z, Y, X] or [1, 3, Z, Y, X] of one shape (``y`` the raw, unclipped decoder output)."""
    if tuple(y.shape) != tuple(x.shape):
        raise ValueError(f"Output {tuple(y.shape)} and target {tuple(x.shape)} differ in shape")
    if y.ndim == 5:
        if y.shape[0] != 1:
            raise ValueError(f"One row at a time, got batch {y.shape[0]}")
        y, x = y[0], x[0]
    if y.ndim != 4 or y.shape[0] != 3:
        raise ValueError(f"Expected [3, Z, Y, X], got {tuple(y.shape)}")
    acc = _acc(y.dtype, x.dtype)
    return (y.to(acc) - x.to(acc)).abs().mean(dim=0)


def class_regions(ids_model, valid_model):
    """Class regions of one POST label on the model grid, computed before training (numpy, card §4.2 A1).

    ``ID0`` / ``ID1`` / ``ID2`` = (ids == k) & valid; ``ID3_pieces`` = the 26-connected components of the ORIGINAL
    ``ids == 3`` on the whole model grid (``metrics.piece_masks``: component locked first), each & valid; a piece whose
    valid part is empty is listed as missing in ``record["pieces"]`` (counted, never replaced, never a negative)."""
    ids = np.asarray(ids_model)
    valid = np.asarray(valid_model)
    if ids.ndim != 3 or valid.shape != ids.shape:
        raise DataError(f"ids {ids.shape} and valid {valid.shape} must be one [Z, Y, X] grid")
    if valid.dtype != np.bool_:
        raise DataError(f"valid must be a bool mask, got {valid.dtype}")
    if not np.issubdtype(ids.dtype, np.integer):
        raise DataError(f"ids must be integers, got {ids.dtype}")
    lo, hi = int(ids.min()), int(ids.max())
    if lo < LABEL_IDS[0] or hi > LABEL_IDS[-1]:
        raise DataError(f"ids outside {LABEL_IDS}: range [{lo}, {hi}]")
    out = {name: (ids == k) & valid for k, name in enumerate(CLASSES)}
    masks, sizes = MX.piece_masks(ids)
    pieces, kept = [], []
    for k, (mask, size) in enumerate(zip(masks, sizes, strict=True), start=1):
        part = mask & valid
        n = int(part.sum())
        pieces.append({"piece": k, "voxels": int(size), "valid_voxels": n, "missing": n == 0})
        if n:
            kept.append(part)
    out["ID3_pieces"] = kept
    out["record"] = {
        "shape": [int(s) for s in ids.shape], "valid_voxels": int(valid.sum()),
        "voxels": {**{name: int(out[name].sum()) for name in CLASSES},
                   "ID3": int(sum(p["valid_voxels"] for p in pieces))},
        "outside_valid": {f"ID{k}": int(((ids == k) & ~valid).sum()) for k in (1, 2, 3)},
        "pieces": pieces, "pieces_total": len(pieces), "pieces_present": len(kept),
        "pieces_missing": sum(p["missing"] for p in pieces),
        "rule": "26-connected components of the original ids == 3 on the whole model grid (metrics.piece_masks), "
                "then & valid; empty valid part = missing"}
    return out


def _class_numbers(err, dom, regions):
    """The A1 numbers on ``err``: R on each present ID0 / ID1 / ID2 region and one ID3 number (plain mean over the
    present pieces of R on each piece). Every region is intersected with the loss domain ``dom``."""
    numbers, classes, outside = [], {}, 0
    for name in CLASSES:
        region = _mask_on(regions[name], err, f"region {name}")
        outside += int((region & ~dom).sum())
        mask = region & dom
        voxels = int(mask.sum())
        if voxels:
            r = err[mask].mean()
            numbers.append(r)
            classes[name] = {"R": float(r.detach()), "voxels": voxels}
        else:
            classes[name] = {"R": None, "voxels": 0}
    record = regions.get("record") or {}
    missing_valid = int(record.get("pieces_missing", 0))
    piece_r, piece_voxels, missing_domain = [], [], 0
    for k, piece in enumerate(regions.get("ID3_pieces") or []):
        region = _mask_on(piece, err, f"ID3 piece {k}")
        outside += int((region & ~dom).sum())
        mask = region & dom
        voxels = int(mask.sum())
        if not voxels:
            missing_domain += 1
            continue
        piece_r.append(err[mask].mean())
        piece_voxels.append(voxels)
    id3 = torch.stack(piece_r).mean() if piece_r else None
    if id3 is not None:
        numbers.append(id3)
    total = int(record.get("pieces_total", len(regions.get("ID3_pieces") or []) + missing_valid))
    classes["ID3"] = {"R": None if id3 is None else float(id3.detach()), "pieces_total": total,
                      "pieces_used": len(piece_r),
                      "pieces_missing": missing_valid + missing_domain, "pieces_missing_valid": missing_valid,
                      "pieces_missing_domain": missing_domain, "piece_R": [float(r.detach()) for r in piece_r],
                      "piece_voxels": piece_voxels}
    if not numbers:
        raise DataError("No class region has a voxel inside the loss domain")
    covered = sum(classes[n]["voxels"] for n in CLASSES) + sum(piece_voxels)
    return numbers, classes, outside, int(dom.sum()) - covered


def row_objective(err, domain, *, arm, regions=None):
    """``(R, record)`` of one row (card §4.2). ``G`` = mean of ``err`` on ``domain`` (empty -> DataError).

    A0: ``R = G``. A1 with ``regions`` (POST image and POST label rows): ``B`` = plain mean of the present class numbers
    (ID0, ID1, ID2 on region & domain; one ID3 number = plain mean over the present pieces of the mean error on each
    piece & domain; a negative case adds no ID3 number), ``R = (G + B) / 2``. A1 without regions (PRE row): ``R = G``.
    Under A0 with regions the class numbers and B are recorded as descriptive values only (no gradient, not in R)."""
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r} (expected one of {ARMS})")
    if err.ndim != 3:
        raise ValueError(f"The error map must be [Z, Y, X], got {tuple(err.shape)}")
    dom = _mask_on(domain, err, "loss domain")
    n = int(dom.sum())
    if n == 0:
        raise DataError("Empty loss domain")
    g = err[dom].mean()
    record = {"arm": arm, "objective": "G", "G": float(g.detach()), "B": None, "domain_voxels": n, "classes": None,
              "class_numbers_in_loss": False}
    if regions is None:
        return g, record
    if arm == "A0":
        with torch.no_grad():
            numbers, classes, outside, uncovered = _class_numbers(err.detach(), dom, regions)
            b = torch.stack(numbers).mean()
        record.update(B=float(b), classes=classes, region_voxels_outside_domain=outside,
                      domain_voxels_without_class=uncovered, class_numbers=len(numbers))
        return g, record
    numbers, classes, outside, uncovered = _class_numbers(err, dom, regions)
    b = torch.stack(numbers).mean()
    record.update(objective="(G+B)/2", B=float(b.detach()), classes=classes, class_numbers_in_loss=True,
                  region_voxels_outside_domain=outside, domain_voxels_without_class=uncovered,
                  class_numbers=len(numbers))
    return (g + b) / 2, record


# ---------------------------------------------------------------------------------------------- one update ----
def _check_rows(rows, arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm {arm!r} (expected one of {ARMS})")
    if not isinstance(rows, dict) or set(rows) != set(ROWS):
        got = sorted(rows) if isinstance(rows, dict) else type(rows).__name__
        raise ValueError(f"rows must have exactly the keys {ROWS}, got {got}")
    for name in ROWS:
        row = rows[name]
        if "x" not in row or "domain" not in row:
            raise ValueError(f"Row {name} needs 'x' and 'domain'")
    if rows["pre"].get("regions") is not None:
        raise ValueError("The PRE row takes no class regions (card §4.2: PRE uses G under both arms)")
    if arm == "A1":
        lacking = [name for name in REGION_ROWS if rows[name].get("regions") is None]
        if lacking:
            raise ValueError(f"A1 needs class regions on the rows {lacking}")


def _check_input(row, name, update):
    """Data checks of one row before any compute (on the row's own device): x [1, 3, Z, Y, X] floating, finite,
    inside [-1, 1]; domain a bool mask of shape [Z, Y, X]. Any failure is a DataError."""
    x = row["x"]
    if not torch.is_tensor(x):
        raise DataError(f"update {update}, row {name}: x must be a torch tensor")
    if x.ndim != 5 or tuple(x.shape[:2]) != (1, 3):
        raise DataError(f"update {update}, row {name}: x must be [1, 3, Z, Y, X], got {tuple(x.shape)}")
    if not x.is_floating_point():
        raise DataError(f"update {update}, row {name}: x must be floating point, got {x.dtype}")
    if not bool(torch.isfinite(x).all()):
        raise DataError(f"update {update}, row {name}: non-finite input")
    lo, hi = float(x.min()), float(x.max())
    if lo < -1.0 or hi > 1.0:
        raise DataError(f"update {update}, row {name}: input outside [-1, 1] ({lo}, {hi})")
    domain = row["domain"]
    if torch.is_tensor(domain):
        is_bool = domain.dtype == torch.bool
    else:
        is_bool = isinstance(domain, np.ndarray) and domain.dtype == np.bool_
    if not is_bool:
        raise DataError(f"update {update}, row {name}: the domain must be a bool mask, got "
                        f"{getattr(domain, 'dtype', type(domain).__name__)}")
    if tuple(domain.shape) != tuple(x.shape[2:]):
        raise DataError(f"update {update}, row {name}: domain {tuple(domain.shape)} vs x {tuple(x.shape[2:])}")


def _row_forward(vae, row, name, *, arm, cfg_fit, update, autocast_dtype, checkpoint, stream):
    """Forward one row through the loss. Returns ``(L_h, info, (mean, logvar), xi)`` (moments in the master dtype)."""
    device, dtype = _param(vae)
    x = row["x"].to(device=device, dtype=dtype)
    with _autocast(device, autocast_dtype):
        mean, logvar = encode_moments_train(vae, x, checkpoint=checkpoint)
    mean, logvar = mean.to(dtype), logvar.to(dtype)
    if mean.requires_grad:
        mean.retain_grad()
        logvar.retain_grad()
    xi = draw_xi(mean.shape[1:], update, name, stream=stream)
    z = mean + torch.exp(logvar / 2) * xi.to(device=device, dtype=dtype).unsqueeze(0)
    with _autocast(device, autocast_dtype):
        y = decode_train(vae, z, checkpoint=checkpoint)
    err = voxel_error(y, x)
    with torch.no_grad():
        out_of_range = float(((y < -1.0) | (y > 1.0)).float().mean())
    regions = None if name == "pre" else row.get("regions")
    r, objective = row_objective(err, row["domain"], arm=arm, regions=regions)
    k = kl_term(mean, logvar)
    kl_weight = float(cfg_fit["kl_weight"])
    loss = r + kl_weight * k
    lv, kv = float(loss.detach()), float(k.detach())
    info = {"L": lv, "R": float(r.detach()), "K": kv, "kl_weighted": kl_weight * kv,
            "kl_share": (kl_weight * kv / lv) if lv else None, "objective": objective,
            "raw_out_of_range_fraction": out_of_range, "latent_shape": [int(s) for s in mean.shape[1:]],
            "xi_sha256": rng.tensor_sha256(xi)}
    return loss, info, (mean, logvar), xi


def _moment_grads(mean, logvar, weight, kl_weight):
    """Moment-level gradient norms after the row's backward: total (retained) and the KL part (analytic)."""
    with torch.no_grad():
        if mean.grad is None or logvar.grad is None:
            return {"moment_grad_norm": None, "moment_grad_norm_kl": None}
        acc = _acc(mean.dtype)
        total = torch.sqrt(mean.grad.to(acc).square().sum() + logvar.grad.to(acc).square().sum())
        n = mean.numel()
        m, lv = mean.detach().to(acc), logvar.detach().to(acc)
        kl = weight * kl_weight * torch.sqrt((m / n).square().sum() + (0.5 * (torch.exp(lv) - 1.0) / n).square().sum())
        return {"moment_grad_norm": float(total), "moment_grad_norm_kl": float(kl)}


def accumulate_rows(vae, rows, *, arm, cfg_fit, update, autocast_dtype=None, checkpoint=True, stream=XI_STREAM):
    """``zero_grad`` then the three rows in order pre, post, mask, each ``(row_weight * L_h).backward()``.

    No clip, no step (``fit_update`` adds them). The three rows' data are checked before any compute (DataError).
    A non-finite ``L_h`` raises FloatingPointError before its backward; a non-finite cumulative gradient raises after
    the row that produced it. Any error clears the gradients (the parameters were never changed here)."""
    _check_rows(rows, arm)
    _check_trainable(vae)
    for name in ROWS:
        _check_input(rows[name], name, update)
    weights = {name: float(cfg_fit["row_weights"][name]) for name in ROWS}
    kl_weight = float(cfg_fit["kl_weight"])
    params = list(vae.parameters())
    vae.zero_grad(set_to_none=True)
    per_row, total = {}, 0.0
    try:
        for name in ROWS:
            started = time.perf_counter()
            loss, info, (mean, logvar), _ = _row_forward(vae, rows[name], name, arm=arm, cfg_fit=cfg_fit,
                                                         update=update, autocast_dtype=autocast_dtype,
                                                         checkpoint=checkpoint, stream=stream)
            if not bool(torch.isfinite(loss.detach())):
                raise FloatingPointError(f"update {update}, row {name}: non-finite loss (R {info['R']}, "
                                         f"K {info['K']})")
            (weights[name] * loss).backward()
            cumulative = _grad_norm(params)
            if not bool(torch.isfinite(cumulative)):
                raise FloatingPointError(f"update {update}, row {name}: non-finite gradient after this row's "
                                         f"backward")
            info.update(_moment_grads(mean, logvar, weights[name], kl_weight))
            info.update(weight=weights[name], grad_norm_cumulative=float(cumulative),
                        seconds=time.perf_counter() - started)
            per_row[name] = info
            total += weights[name] * info["L"]
            del loss, mean, logvar
    except BaseException:
        vae.zero_grad(set_to_none=True)
        raise
    missing = [n for n, p in vae.named_parameters() if p.grad is None]
    return {"update": int(update), "arm": arm, "loss": total, "rows": per_row, "params_without_grad": missing,
            "finite": {"loss": True, "grad": True}}


def fit_update(vae, optimizer, rows, *, arm, cfg_fit, update, autocast_dtype=None, checkpoint=True,
               stream=XI_STREAM):
    """One person, one AdamW step (card §4.1-§4.3): ``accumulate_rows``, then ONE global-norm clip at
    ``cfg_fit["clip_norm"]`` and ONE ``optimizer.step()``. A non-finite loss or gradient raises FloatingPointError
    (with the update and the row) before the step: parameters and optimizer state unchanged. The optimizer must hold
    exactly ``vae``'s parameters (ValueError otherwise)."""
    started = time.perf_counter()
    held = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if held != {id(p) for p in vae.parameters()}:
        raise ValueError("The optimizer does not hold exactly this model's parameters (another arm or instance?)")
    record = accumulate_rows(vae, rows, arm=arm, cfg_fit=cfg_fit, update=update, autocast_dtype=autocast_dtype,
                             checkpoint=checkpoint, stream=stream)
    clip = float(cfg_fit["clip_norm"])
    params = [p for p in vae.parameters() if p.grad is not None]
    norm = torch.nn.utils.clip_grad_norm_(params, max_norm=clip, norm_type=2.0)
    if not bool(torch.isfinite(norm)):
        vae.zero_grad(set_to_none=True)
        raise FloatingPointError(f"update {update}, rows all: non-finite total gradient norm before the step")
    optimizer.step()
    norm = float(norm)
    record.update(grad_norm=norm, clip_norm=clip, clipped=norm > clip, steps=1,
                  lr=float(optimizer.param_groups[0]["lr"]), autocast=None if autocast_dtype is None
                  else str(autocast_dtype), activation_checkpoint=bool(checkpoint), stream=stream,
                  seconds=time.perf_counter() - started)
    return record


# ----------------------------------------------------------------------------------------- loop and state ----
def make_optimizer(vae, cfg_fit):
    """AdamW exactly as ``cfg_fit["optimizer"]`` (lr 1e-5, betas (0.9, 0.999), eps 1e-8, weight decay 0.01)."""
    cfg = cfg_fit["optimizer"]
    if cfg.get("name") != "AdamW":
        raise ValueError(f"Only AdamW is planned, got {cfg.get('name')!r}")
    betas = tuple(float(b) for b in cfg["betas"])
    if len(betas) != 2:
        raise ValueError(f"betas must be two numbers, got {cfg['betas']}")
    return torch.optim.AdamW(list(vae.parameters()), lr=float(cfg["lr"]), betas=betas, eps=float(cfg["eps"]),
                             weight_decay=float(cfg["weight_decay"]))


def train_mode(vae):
    """The model reserved for adaptation: dense path (chunk_voxels None), ``train()``, every parameter trainable."""
    _, dtype = _param(vae)
    if dtype not in MASTER_DTYPES:
        raise ValueError(f"Master weights must be float32 (float64 for CPU tests), got {dtype}")
    vae.chunk_voxels = None
    vae.train()
    vae.requires_grad_(True)
    return vae


def _aliases(aliases):
    names = list(aliases)
    if not names:
        raise ValueError("No alias to order")
    if any(not isinstance(a, str) for a in names):
        raise TypeError("Aliases are strings")
    if len(set(names)) != len(names):
        raise ValueError("Duplicate aliases")
    return sorted(names)


def epoch_order(aliases, epoch, *, seed):
    """The order of one epoch: the sorted aliases permuted by the stream ("EXP-2026-030", "vae_fit_order", seed,
    epoch) - without replacement, reproducible, independent of the input order."""
    for value, what in ((epoch, "epoch"), (seed, "seed")):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{what} must be an int")
    names = _aliases(aliases)
    perm = torch.randperm(len(names), generator=rng.generator(STREAM_ROOT, ORDER_STREAM, int(seed), int(epoch)))
    return [names[int(i)] for i in perm]


def update_schedule(aliases, epochs, *, seed):
    """``[(update, epoch, alias)]``: updates 1-based and consecutive, epochs 1..epochs, one ``epoch_order`` each."""
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"epochs must be a positive int, got {epochs!r}")
    schedule, update = [], 0
    for epoch in range(1, epochs + 1):
        for alias in epoch_order(aliases, epoch, seed=seed):
            update += 1
            schedule.append((update, epoch, alias))
    return schedule


def _check_schedule(schedule):
    entries = [tuple(e) for e in schedule]
    if not entries or [int(e[0]) for e in entries] != list(range(1, len(entries) + 1)):
        raise ValueError("The schedule must list updates 1..N in order")
    return entries


def train_fit(vae, optimizer, get_rows, start_update, stop_update, *, arm, cfg_fit, schedule, checkpoint_cb,
              autocast_dtype=None, checkpoint=True, forbidden=(), say=None):
    """Updates ``start_update + 1 .. stop_update`` (1-based, inclusive) of ``schedule``.

    ``get_rows(alias)`` returns the row dict of ``fit_update`` (the caller refuses CHECK2 aliases; ``forbidden`` is a
    second guard: IntegrityError). ``checkpoint_cb(update, records)`` runs after every update (None: no callback).
    Every draw derives from the update number, so a replay from any saved state (model + optimizer) is identical."""
    entries = _check_schedule(schedule)
    if not 0 <= int(start_update) < int(stop_update) <= len(entries):
        raise ValueError(f"Need 0 <= start ({start_update}) < stop ({stop_update}) <= {len(entries)}")
    blocked = set(forbidden or ())
    train_mode(vae)
    records = []
    for update in range(int(start_update) + 1, int(stop_update) + 1):
        _, epoch, alias = entries[update - 1]
        if alias in blocked:
            raise IntegrityError(f"update {update}: alias {alias} must never enter the fit loader")
        rows = get_rows(alias)
        record = fit_update(vae, optimizer, rows, arm=arm, cfg_fit=cfg_fit, update=update,
                            autocast_dtype=autocast_dtype, checkpoint=checkpoint)
        record.update(epoch=int(epoch), alias=alias)
        del rows
        records.append(record)
        if checkpoint_cb is not None:
            checkpoint_cb(update, records)
        if say is not None:
            say(f"{arm} update {update}/{len(entries)} (epoch {epoch}, {alias}): loss {record['loss']:.5f}, "
                f"grad norm {record['grad_norm']:.4f} ({record['seconds']:.2f} s)")
    return records


def frozen_copy(state_dict, **vae_kwargs):
    """A NEW AutoencoderKL3D with ``state_dict`` loaded strictly (``weights.load_strict``), ``freeze()``d (eval, no
    parameter requires a gradient); the loaded tensors must hash like ``state_dict`` (no silent cast)."""
    vae = AutoencoderKL3D(**vae_kwargs)
    WT.load_strict(vae, state_dict)
    vae.freeze()
    if vae.training or any(p.requires_grad for p in vae.parameters()):
        raise IntegrityError("The frozen copy still trains or requires a gradient")
    if WT.state_sha256(vae.state_dict()) != WT.state_sha256(state_dict):
        raise IntegrityError("The frozen copy differs from the state it was loaded from (dtype or value cast)")
    return vae


# ------------------------------------------------------------------------------------------------ profile ----
def synthetic_rows(shape_zyx, *, name=PROFILE_STREAM):
    """Synthetic rows (no patient data) on one model grid: inputs uniform in [-1, 1] from named CPU streams, a box
    domain (one-eighth margin), class regions from a synthetic label (ID1 / ID2 boxes and two ID3 pieces)."""
    shape = tuple(int(s) for s in shape_zyx)
    if len(shape) != 3 or min(shape) < 8:
        raise ValueError(f"shape_zyx must be three sizes >= 8, got {shape_zyx}")
    domain = np.zeros(shape, bool)
    lo = [max(1, s // 8) for s in shape]
    domain[lo[0]:shape[0] - lo[0], lo[1]:shape[1] - lo[1], lo[2]:shape[2] - lo[2]] = True
    ids = np.zeros(shape, np.uint8)
    c = [s // 2 for s in shape]
    q = [max(1, s // 8) for s in shape]
    ids[c[0] - q[0]:c[0], c[1] - q[1]:c[1] + q[1], c[2] - q[2]:c[2] + q[2]] = 1
    ids[c[0]:c[0] + q[0], c[1] - q[1]:c[1] + q[1], c[2] - q[2]:c[2] + q[2]] = 2
    ids[c[0] + q[0], c[1], c[2]] = 3
    ids[c[0] - q[0] - 2, c[1] - 1:c[1] + 1, c[2]] = 3
    regions = class_regions(ids, domain)
    rows = {}
    for row in ROWS:
        g = rng.generator(STREAM_ROOT, str(name), "x", row, *shape)
        x = torch.rand((1, 3, *shape), generator=g, dtype=torch.float32) * 2.0 - 1.0
        rows[row] = {"x": x.clamp_(-1.0, 1.0), "domain": torch.from_numpy(domain.copy()),
                     "regions": None if row == "pre" else regions}
    return rows


def _peak_cpu_bytes():
    """``(bytes, source)``: the process peak RSS if the platform reports it, else the current RSS, else None."""
    try:
        import resource

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return peak * 1024, "resource.ru_maxrss (KiB on Linux)"
    except (ImportError, AttributeError, ValueError, OSError):
        pass
    try:
        import psutil

        info = psutil.Process().memory_info()
        if getattr(info, "peak_wset", None):
            return int(info.peak_wset), "psutil.peak_wset"
        return int(info.rss), "psutil.rss (current, not peak)"
    except Exception:  # noqa: BLE001 - optional measure only
        return None, None


def _refuse_shared(vae, forbid):
    if forbid is None:
        return
    if vae is forbid:
        raise IntegrityError("make_vae() returned the real model; the profile needs a disposable copy")
    real = {(p.device, p.data_ptr()) for p in forbid.parameters()}
    if any((p.device, p.data_ptr()) in real for p in vae.parameters()):
        raise IntegrityError("The profile model shares parameter storage with the real model")


def _measure(device, function):
    cuda = torch.device(device).type == "cuda"
    _sync(device)
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    out = function()
    _sync(device)
    seconds = time.perf_counter() - started
    peak = int(torch.cuda.max_memory_allocated(device)) if cuda else None
    return out, {"seconds": round(seconds, 4), "peak_gpu_bytes": peak}


def _profile_shape(vae, optimizer, shape, cfg_fit, *, device, autocast_dtype, arm, checkpoint, measure_checkpoint,
                   tmp_dir):
    rows = synthetic_rows(shape)
    weights = {name: float(cfg_fit["row_weights"][name]) for name in ROWS}
    out = {"model_shape_zyx": list(shape), "latent_shape_zyx": [s // vae.factor for s in shape], "rows": {}}
    vae.zero_grad(set_to_none=True)
    for name in ROWS:
        def forward(name=name):
            return _row_forward(vae, rows[name], name, arm=arm, cfg_fit=cfg_fit, update=1,
                                autocast_dtype=autocast_dtype, checkpoint=checkpoint, stream=PROFILE_XI_STREAM)[0]

        loss, fwd = _measure(device, forward)
        _, bwd = _measure(device, lambda loss=loss, name=name: (weights[name] * loss).backward())
        out["rows"][name] = {"forward": fwd, "backward": bwd, "loss_finite": bool(torch.isfinite(loss.detach()))}
        del loss

    def clip_and_step():
        params = [p for p in vae.parameters() if p.grad is not None]
        torch.nn.utils.clip_grad_norm_(params, max_norm=float(cfg_fit["clip_norm"]))
        optimizer.step()

    _, out["adamw_step"] = _measure(device, clip_and_step)
    record, out["fit_update"] = _measure(device, lambda: fit_update(
        vae, optimizer, rows, arm=arm, cfg_fit=cfg_fit, update=1, autocast_dtype=autocast_dtype,
        checkpoint=checkpoint, stream=PROFILE_XI_STREAM))
    out["fit_update"]["loss"] = record["loss"]
    out["fit_update"]["grad_norm"] = record["grad_norm"]
    if measure_checkpoint:
        with tempfile.TemporaryDirectory(dir=tmp_dir) as folder:
            path = os.path.join(folder, "profile_checkpoint.pt")
            _, write = _measure(device, lambda: torch.save({"model": vae.state_dict(),
                                                            "optimizer": optimizer.state_dict()}, path))
            size = os.path.getsize(path)
            _, read = _measure(device, lambda: torch.load(path, map_location="cpu", weights_only=True))
        out["checkpoint"] = {"write_seconds": write["seconds"], "read_seconds": read["seconds"], "bytes": int(size),
                             "content": "model + optimizer state dicts (torch.save), read back on the CPU"}
    else:
        out["checkpoint"] = None
    peaks = [v["peak_gpu_bytes"] for v in (*(r[k] for r in out["rows"].values() for k in ("forward", "backward")),
                                           out["adamw_step"], out["fit_update"])]
    out["peak_gpu_bytes"] = None if any(p is None for p in peaks) else max(peaks)
    out["peak_cpu_bytes"], out["peak_cpu_source"] = _peak_cpu_bytes()
    return out


def profile_fit(make_vae, shapes_zyx, cfg_fit, *, device, autocast_dtype, measure_checkpoint=True, arm="A1",
                checkpoint=True, forbid=None, tmp_dir=None, shape_counts=None):
    """Time and memory of the adaptation on THIS device with synthetic data only (card §4.3 profile).

    Per shape a disposable model from ``make_vae()`` (never the real initial object; ``forbid`` = the real model is
    refused by identity or shared storage) and a fresh optimizer: forward / backward of each row kind, clip + AdamW
    step, one full ``fit_update``, peak GPU bytes (None off CUDA), peak CPU bytes (None if unavailable), checkpoint
    write / read seconds and bytes (temporary file, removed). An out-of-memory error propagates.
    ``shape_counts`` ({"192x192x192": 18, ...}) adds a per-epoch and per-arm estimate weighted by the FIT22 shapes."""
    device = torch.device(device)
    record = {"device": {"type": device.type, "name": torch.cuda.get_device_name(device) if device.type == "cuda"
                         else "cpu", "torch": torch.__version__},
              "arm": arm, "activation_checkpoint": bool(checkpoint),
              "slab_voxels": SLAB_VOXELS if checkpoint else None,
              "autocast": None if autocast_dtype is None else str(autocast_dtype),
              "data": "synthetic only (named CPU streams), disposable model copy", "shapes": {}}
    for shape in shapes_zyx:
        shape = tuple(int(s) for s in shape)
        key = "x".join(str(s) for s in shape)
        vae = optimizer = None
        try:
            vae = make_vae()
            _refuse_shared(vae, forbid)
            vae = train_mode(vae.to(device))
            _refuse_shared(vae, forbid)
            optimizer = make_optimizer(vae, cfg_fit)
            row = _profile_shape(vae, optimizer, shape, cfg_fit, device=device, autocast_dtype=autocast_dtype,
                                 arm=arm, checkpoint=checkpoint, measure_checkpoint=measure_checkpoint,
                                 tmp_dir=tmp_dir)
            row["parameters"] = int(sum(p.numel() for p in vae.parameters()))
            record["shapes"][key] = row
        finally:
            del vae, optimizer
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    record["estimate"] = _estimate(record["shapes"], cfg_fit, shape_counts)
    return record


def _estimate(shapes, cfg_fit, shape_counts):
    per_update = {k: v["fit_update"]["seconds"] for k, v in shapes.items()}
    updates, epochs = int(cfg_fit["updates"]), int(cfg_fit["epochs"])
    ckpt = [v["checkpoint"]["write_seconds"] for v in shapes.values() if v.get("checkpoint")]
    out = {"seconds_per_update_by_shape": per_update, "updates_per_arm": updates, "epochs": epochs,
           "upper_bound_seconds_per_arm": round(updates * max(per_update.values()) + epochs * max(ckpt or [0.0]), 1)
           if per_update else None,
           "checkpoint_bytes": max((v["checkpoint"]["bytes"] for v in shapes.values() if v.get("checkpoint")),
                                   default=None),
           "note": "measured on synthetic inputs after one warm-up pass per row kind; V scoring after the fit is not "
                   "included; an estimate, not a commitment"}
    if shape_counts:
        missing = sorted(set(shape_counts) - set(per_update))
        if missing:
            raise ValueError(f"shape_counts names unmeasured shapes {missing}")
        epoch_seconds = sum(int(n) * per_update[k] for k, n in shape_counts.items())
        out["seconds_per_epoch"] = round(epoch_seconds, 1)
        out["seconds_per_arm"] = round(epochs * epoch_seconds + epochs * max(ckpt or [0.0]), 1)
        out["shape_counts"] = {k: int(n) for k, n in shape_counts.items()}
    return out
