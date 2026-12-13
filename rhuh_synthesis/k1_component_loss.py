"""EXP-2026-021 (card ``experiments/registry/EXP-2026-021.md``, A1, A1.1, A5 and A6): the refiner variants of each
revision and their losses, on the 020 refiner, lock, draws and budget.

Variants (card table A1; J3 is r2's, card A5.1; J4 is r3's, card A6.3), the "mode" is what the 020 core understands:

======== ====== ==================== ===================================================== =========
variant  mode   mask loss            image loss                                            revisions
======== ====== ==================== ===================================================== =========
R0       read   CE0 (020)            residual locked at 0                                  r1, r2
J0       joint  CE0 (020)            MSE (020)                                             r1, r2
R1       read   CEbal                residual locked at 0                                  r1, r2
J1       joint  CEbal                MSE (020)                                             r1, r2
J2       joint  CEbal                MSE (020) + 0.10 Lcontrast                            r1, r2, r3
J3       joint  CEbal                MSE (020) + 0.10 Lcontrast, shell mean detached       r2, r3
J4       joint  CEbal                MSE (020) + 0.10 Lcontrast, half the shell gradient   r3
======== ====== ==================== ===================================================== =========

J4 (card A6.3) changes only the backward pass through the shell mean m: ``m_eff = m.detach() + 0.5 (m - m.detach())``,
so D and the loss keep J2's value at the same tensors; with e = D_hat - D_ref, each piece voxel gets 2e/(|H| |c|) and
each shell voxel -2 g e/(|H| |shell|) from Lcontrast before its coefficient, g = 1 (J2), 0 (J3) or 0.5 (J4). From r3 on
a spec states g as ``shell_gradient`` next to ``detach_shell``; the two must agree (``detach_shell`` exactly when
g = 0). g = 1 and g = 0 take J2's and J3's own expressions, so those variants compute as before.

``k1_021_revisions`` holds the single table of which variants a revision (config version) trains, in what order,
which are candidates and controls, the selection order, the comparators and the expected unit counts; the loss, the
runner and the evaluator all read it (card A5.2 item 4 and the implementation note in A5.3). J3 differs from J2 only in the
backward pass of Lcontrast: ``d_hat = mean_piece - mean_shell.detach()``, so D, every term and the loss have the same
value at the same tensors, the piece voxels get the same gradient and the shell voxels get none from this term (MSE
and the shared parameters still reach the shell).

With both coefficients off (R0, J0) the loss is the 020 function's own value
(``k1_joint_refine_model.refiner_loss``), so R0 and J0 reproduce 020's loss, gradients and optimizer updates bit for
bit on the same device (card: "Khi tắt cả hai hệ số gọi nguyên hàm loss cũ để so bitwise").

- b is a case of the batch, R_b = F_b ∩ valid_b, n_b = |R_b| > 0, N = Σ n_b; e = -Σ_c y_c log softmax_c (fp32), the
  020 per-voxel CE on the 020 soft targets.
- CE0 = Σ_b Σ_{R_b} e / N, 020's pooled mean.
- C_b: the expert ID 3 components of the case (26-connected on the frame) that are complete in the patch and lie
  entirely in valid and in the alpha = 1 core; never filtered by brightness, prediction or size. w_b = w when C_b is
  not empty, else 0. CEbal = Σ_b (n_b / N) [(1 - w_b) mean_{R_b}(e) + w_b mean_{c ∈ C_b} mean_c(e)].
- MSE = Σ_b Σ_{R_b} (r_hat - r*)^2 / N, 020's pooled mean, r* = 1_F (POST - B).
- X_hat = condition[:, 0] + condition[:, 3] * r_hat[:, 0] (B + alpha r_hat), D_c(X) = mean_c(X) - mean_shell(c)(X),
  Lcontrast = mean over every (b, c ∈ H_b) of [D_c(X_hat) - D_c(POST)]^2. H_b: the case's contrast-eligible
  components (``k1_joint_refine_geometry.reference_components``) whose whole shell lies in the valid alpha = 1 core;
  every component weighs the same; an empty H gives a zero that keeps the graph.

Selectors and POST are train-only and detached; they never enter the network's forward. Every batch tensor is
[batch, Z, Y, X] (no squeeze of the batch axis, no [batch, batch, ...] broadcast). Nothing here reads files or names
a patient.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from .joint_pixel3d import cosine_schedule
from .k1_021_revisions import (
    REVISIONS,
    SHELL_GRADIENT,
    VARIANT_TABLE,
    VERSION_R1,
    revision_spec,
)
from .k1_joint_refine_model import TrainingDraws, refiner_loss

VARIANTS = REVISIONS[VERSION_R1]["order"]  # r1's variants (the default revision of every function below)
HEADS = ("image_head", "mask_head")


def variant_spec(variant, *, piece_weight, contrast_weight, version=VERSION_R1):
    """``{"variant", "mode", "piece_weight", "contrast_weight", "detach_shell"}`` of a variant of ``version``'s
    revision: R0/J0 get 0 and 0, R1/J1 w and 0, J2, J3 and J4 w and lambda; only J3 detaches the shell mean. From r3
    on the spec also states the number ``shell_gradient`` (1, 0 or 0.5 with Lcontrast, None without). A variant
    outside the revision (J3 in r1, J4 in r2) is refused."""
    roles = revision_spec(version)
    order = roles["order"]
    if variant not in order:
        raise ValueError(f"variant must be one of {order} in {roles['revision']}")
    for name, value in (("piece_weight", piece_weight), ("contrast_weight", contrast_weight)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number")
    if not 0.0 < float(piece_weight) < 1.0 or float(contrast_weight) <= 0.0:
        raise ValueError("piece_weight must lie in (0, 1) and contrast_weight must be positive")
    row = VARIANT_TABLE[variant]
    spec = {"variant": variant, "mode": row["mode"],
            "piece_weight": float(piece_weight) if row["mask_loss"] == "CEbal" else 0.0,
            "contrast_weight": float(contrast_weight) if row["contrast"] else 0.0,
            "detach_shell": bool(row["detach_shell"])}
    if "shell_gradient_factor" in roles:  # r3 on (card A6.3): the number g; r1 and r2 keep their stored form
        factor = roles["shell_gradient_factor"].get(variant)
        if row["contrast"] and (factor is None or float(factor) != SHELL_GRADIENT[variant]):
            raise ValueError(f"{variant}: the revision's shell gradient differs from the variant table")
        spec["shell_gradient"] = float(factor) if row["contrast"] else None
    check_spec(spec)
    return spec


def shell_factor(detach_shell=False, shell_gradient=None):
    """The factor g of the direct gradient through the shell mean from a spec's two fields (card A6.3): without a
    number, 0 when ``detach_shell`` and 1 otherwise (r1, r2). A number must be finite, in [0, 1], not a bool, and
    agree with ``detach_shell`` (True exactly when g = 0); anything else is refused."""
    if not isinstance(detach_shell, bool):
        raise TypeError("detach_shell must be a bool")
    if shell_gradient is None:
        return 0.0 if detach_shell else 1.0
    if (isinstance(shell_gradient, bool) or not isinstance(shell_gradient, (int, float))
            or not math.isfinite(float(shell_gradient)) or not 0.0 <= float(shell_gradient) <= 1.0):
        raise ValueError("shell_gradient must be a finite number in [0, 1] (not a bool)")
    if detach_shell != (float(shell_gradient) == 0.0):
        raise ValueError("detach_shell and shell_gradient disagree (detach_shell is True exactly when g = 0)")
    return float(shell_gradient)


def check_spec(spec):
    """A loss spec's own consistency (also for another experiment's arms, EXP-2026-025): the mode, the two weights
    and the shell gradient; returns g. Contrast-free specs may not state a shell gradient."""
    if spec.get("mode") not in ("read", "joint"):
        raise ValueError("a spec's mode must be read or joint")
    for name in ("piece_weight", "contrast_weight"):
        value = spec.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"a spec's {name} must be a finite number")
    g = shell_factor(spec.get("detach_shell", False), spec.get("shell_gradient"))
    if float(spec["contrast_weight"]) == 0.0 and (spec.get("shell_gradient") is not None or spec.get("detach_shell")):
        raise ValueError("a spec without Lcontrast states no shell gradient")
    return g


# --------------------------------------------------------------------------------------------- selectors ----

@dataclass(frozen=True)
class Selectors:
    """Train-only selectors of a batch, one entry per row: the CE pieces C_b and the contrast pieces H_b with their
    shells, as [Z, Y, X] bool tensors."""

    pieces: tuple
    contrast_pieces: tuple
    contrast_shells: tuple

    def __post_init__(self):
        rows = len(self.pieces)
        if len(self.contrast_pieces) != rows or len(self.contrast_shells) != rows:
            raise ValueError("Every selector needs one entry per batch row")
        for row in range(rows):
            if len(self.contrast_pieces[row]) != len(self.contrast_shells[row]):
                raise ValueError("Every contrast piece needs its shell")

    def __len__(self):
        return len(self.pieces)

    def to(self, device):
        def move(group):
            return tuple(tuple(mask.to(device) for mask in row) for row in group)

        return Selectors(move(self.pieces), move(self.contrast_pieces), move(self.contrast_shells))

    @staticmethod
    def concat(*parts):
        """The selectors of a batch made by concatenating cases in this order (the order of ``torch.cat``)."""
        return Selectors(tuple(row for part in parts for row in part.pieces),
                         tuple(row for part in parts for row in part.contrast_pieces),
                         tuple(row for part in parts for row in part.contrast_shells))

    def counts(self):
        return {"pieces": [len(row) for row in self.pieces], "contrast_pieces": [len(row) for row in self.contrast_pieces]}


def case_selectors(components, component_masks, shells, alpha, valid):
    """``(arrays, record)`` of one case from phase G's reference components (rows, masks and shells in row order).

    - C (CE pieces): complete in the patch, entirely in the alpha = 1 core and in valid (the card's rule; no filter on
      brightness, prediction or size).
    - H (contrast pieces): eligible by ``reference_components`` (complete, in the core, >= 20 shell voxels,
      |POST contrast| >= 0.05) and with the whole shell in valid ∩ alpha = 1; an eligible component whose shell
      leaves the core is listed in ``h_excluded`` (the card: train H only when the whole shell lies in the core).
    ``arrays`` = {"pieces": [...], "contrast_pieces": [...], "contrast_shells": [...]} as bool arrays."""
    alpha = np.asarray(alpha, np.float32)
    valid = np.asarray(valid, bool)
    core = (alpha >= 1.0) & valid
    pieces, h_pieces, h_shells, rows, excluded = [], [], [], [], []
    if not (len(components) == len(component_masks) == len(shells)):
        raise ValueError("components, masks and shells must be in the same row order")
    for meta, mask, shell in zip(components, component_masks, shells):
        mask, shell = np.asarray(mask, bool), np.asarray(shell, bool)
        if mask.shape != alpha.shape or shell.shape != alpha.shape:
            raise ValueError("A component or shell is not on the patch grid")
        in_core = bool(mask.any() and core[mask].all())
        is_piece = bool(meta["complete"] and in_core)
        shell_in_core = bool(shell.any() and core[shell].all())
        in_h = bool(meta["eligible"] and shell_in_core)
        if is_piece:
            pieces.append(mask)
        if in_h:
            h_pieces.append(mask)
            h_shells.append(shell)
        elif meta["eligible"]:
            excluded.append({"component": meta["component"], "because": "SHELL_LEAVES_VALID_CORE",
                             "shell_voxels": int(shell.sum()), "shell_voxels_outside_core": int((shell & ~core).sum())})
        rows.append({"component": meta["component"], "voxels": int(mask.sum()), "complete": bool(meta["complete"]),
                     "in_valid_core": in_core, "ce_piece": is_piece, "eligible": bool(meta["eligible"]),
                     "shell_voxels": int(shell.sum()), "shell_in_valid_core": shell_in_core, "contrast_piece": in_h})
    record = {"components": rows, "ce_pieces": [r["component"] for r in rows if r["ce_piece"]],
              "ce_piece_voxels": [r["voxels"] for r in rows if r["ce_piece"]],
              "contrast_pieces": [r["component"] for r in rows if r["contrast_piece"]],
              "contrast_shell_voxels": [r["shell_voxels"] for r in rows if r["contrast_piece"]],
              "h_excluded": excluded}
    return {"pieces": pieces, "contrast_pieces": h_pieces, "contrast_shells": h_shells}, record


def selectors_of(arrays, device=None):
    """One case's ``Selectors`` (a batch row) from ``case_selectors`` arrays."""
    def group(name):
        return (tuple(torch.from_numpy(np.ascontiguousarray(m, bool)).to(device) for m in arrays[name]),)

    return Selectors(group("pieces"), group("contrast_pieces"), group("contrast_shells"))


def selectors_sha256(arrays):
    """SHA-256 of a case's selector masks (names, order, shapes and bytes)."""
    digest = hashlib.sha256()
    for name in ("pieces", "contrast_pieces", "contrast_shells"):
        for index, mask in enumerate(arrays[name]):
            value = np.ascontiguousarray(np.asarray(mask, bool))
            digest.update(f"{name}|{index}|{value.shape}|".encode())
            digest.update(value.tobytes())
    return digest.hexdigest()


# -------------------------------------------------------------------------------------------- reducers ----

def _batch_volume(tensor, name):
    if not torch.is_tensor(tensor) or tensor.ndim != 4:
        raise ValueError(f"{name} must be a [batch, Z, Y, X] tensor")


def _mask(mask, like, name):
    if not torch.is_tensor(mask) or mask.dtype != torch.bool or tuple(mask.shape) != tuple(like.shape):
        raise ValueError(f"{name} must be a bool [Z, Y, X] tensor on the case's grid")
    if not bool(mask.any()):
        raise ValueError(f"{name} is empty")
    return mask.to(like.device)


def balanced_ce(ce, region, pieces, *, piece_weight):
    """CE0 and CEbal from the per-voxel error ``ce`` [batch, Z, Y, X], the region R [batch, Z, Y, X] (bool) and the
    pieces C_b (one sequence of [Z, Y, X] bool masks per row, each inside R_b).

    Returns ``{"ce0", "cebal", "per_case", "per_piece", "n", "N"}`` (tensors; ``per_case`` mean_{R_b}(e),
    ``per_piece`` the piece means per row). ``piece_weight`` = 0 gives CEbal = CE0 up to rounding."""
    _batch_volume(ce, "ce")
    if not torch.is_tensor(region) or region.dtype != torch.bool or region.shape != ce.shape:
        raise ValueError("region must be a bool tensor shaped like ce")
    if len(pieces) != ce.shape[0]:
        raise ValueError("pieces must hold one entry per batch row")
    weight = float(piece_weight)
    if not 0.0 <= weight < 1.0:
        raise ValueError("piece_weight must lie in [0, 1)")
    n = region.flatten(1).sum(dim=1)
    if bool((n <= 0).any()):
        raise ValueError("Every case needs a positive n_b = |F ∩ valid|")
    total = n.sum()
    terms, per_case, per_piece = [], [], []
    for b in range(ce.shape[0]):
        error, inside = ce[b], region[b]
        mean_r = error[inside].mean()
        means = []
        for index, piece in enumerate(pieces[b]):
            piece = _mask(piece, error, f"piece {index} of row {b}")
            if bool((piece & ~inside).any()):
                raise ValueError(f"piece {index} of row {b} leaves F ∩ valid")
            means.append(error[piece].mean())
        if means:
            term = (1.0 - weight) * mean_r + weight * torch.stack(means).mean()
        else:
            term = mean_r
        terms.append(n[b].to(ce.dtype) / total.to(ce.dtype) * term)
        per_case.append(mean_r)
        per_piece.append(means)
    return {"ce0": ce[region].mean(), "cebal": torch.stack(terms).sum(), "per_case": per_case,
            "per_piece": per_piece, "n": n, "N": total}


def contrast_reduce(d_hat, d_ref):
    """Lcontrast from paired signed contrasts: mean of (d_hat - d_ref)^2 (1-D tensors of equal length >= 1)."""
    if d_hat.ndim != 1 or d_hat.shape != d_ref.shape or d_hat.numel() < 1:
        raise ValueError("d_hat and d_ref must be equal 1-D tensors with at least one pair")
    return (d_hat - d_ref).square().mean()


def composed_image(condition, residual):
    """X_hat [batch, Z, Y, X] = condition[:, 0] + condition[:, 3] * residual[:, 0] (B + alpha r_hat)."""
    if (not torch.is_tensor(condition) or condition.ndim != 5 or condition.shape[1] != 4 or not torch.is_tensor(residual)
            or residual.ndim != 5 or residual.shape[1] != 1 or residual.shape[0] != condition.shape[0]
            or residual.shape[2:] != condition.shape[2:]):
        raise ValueError("condition must be [batch, 4, Z, Y, X] and residual [batch, 1, Z, Y, X] on the same grid")
    return condition[:, 0] + condition[:, 3] * residual[:, 0]


def contrast_loss(x_hat, post, contrast_pieces, contrast_shells, *, detach_shell=False, shell_gradient=None):
    """``{"value", "terms"}``: Lcontrast over every (row, component) of H, each component weighing the same, D_c(POST)
    detached; ``terms`` lists (row, index, d_hat, d_ref). An empty H gives ``x_hat.sum() * 0`` (zero gradient, graph
    kept). ``x_hat`` and ``post`` are [batch, Z, Y, X]; a row's term depends on that row only.

    ``detach_shell`` (J3, card A5.1) detaches the shell mean of X_hat: the values are those of the default (J2) at
    the same tensors; the piece voxels get the same gradient and the shell voxels none from this loss.
    ``shell_gradient`` (card A6.3, r3 on) states the factor g as a number, checked against ``detach_shell``
    (``shell_factor``): g = 1 is J2's expression, g = 0 J3's, and 0 < g < 1 uses m.detach() + g (m - m.detach())
    (J4: 0.5), so every g gives the same values and the shell voxels get g times J2's gradient."""
    g = shell_factor(detach_shell, shell_gradient)
    _batch_volume(x_hat, "X_hat")
    if not torch.is_tensor(post) or tuple(post.shape) != tuple(x_hat.shape):
        raise ValueError("POST must be [batch, Z, Y, X] like X_hat")
    if len(contrast_pieces) != x_hat.shape[0] or len(contrast_shells) != x_hat.shape[0]:
        raise ValueError("The contrast selectors must hold one entry per batch row")
    d_hat, d_ref, terms = [], [], []
    for b in range(x_hat.shape[0]):
        if len(contrast_pieces[b]) != len(contrast_shells[b]):
            raise ValueError(f"row {b}: every contrast piece needs its shell")
        for index, (piece, shell) in enumerate(zip(contrast_pieces[b], contrast_shells[b])):
            piece = _mask(piece, x_hat[b], f"contrast piece {index} of row {b}")
            shell = _mask(shell, x_hat[b], f"shell {index} of row {b}")
            if bool((piece & shell).any()):
                raise ValueError(f"row {b}: a shell overlaps its piece")
            if g == 0.0:
                d_hat.append(x_hat[b][piece].mean() - x_hat[b][shell].mean().detach())
            elif g == 1.0:
                d_hat.append(x_hat[b][piece].mean() - x_hat[b][shell].mean())
            else:
                m = x_hat[b][shell].mean()
                d_hat.append(x_hat[b][piece].mean() - (m.detach() + g * (m - m.detach())))
            d_ref.append((post[b][piece].mean() - post[b][shell].mean()).detach())
            terms.append((b, index))
    if not d_hat:
        return {"value": x_hat.sum() * 0.0, "terms": []}
    d_hat = torch.stack(d_hat)
    d_ref = torch.stack(d_ref).to(d_hat)
    return {"value": contrast_reduce(d_hat, d_ref),
            "terms": [{"row": b, "index": i, "d_hat": d_hat[k], "d_ref": d_ref[k]} for k, (b, i) in enumerate(terms)]}


# ------------------------------------------------------------------------------------------- the loss ----

def variant_loss(model, batch, *, alphas, timesteps, noise, spec, log_piece_weight=None):
    """``{"loss", "mask_ce", "residual_mse", "outputs", "balanced", "contrast"}`` for one batch and variant.

    ``batch`` holds the 020 fields (condition, presence, residual, mask, valid, edit, scaffold) plus the train-only
    ``post`` [batch, Z, Y, X] and ``selectors`` (``Selectors``). R0/J0 return the 020 function's loss tensor itself.
    ``log_piece_weight`` only changes what ``loss_parts`` logs, never the loss."""
    mode, weight, lam = spec["mode"], float(spec["piece_weight"]), float(spec["contrast_weight"])
    out = refiner_loss(model, batch["condition"], batch["presence"], batch["residual"], batch["mask"], batch["valid"],
                       batch["edit"], batch["scaffold"], alphas=alphas, timesteps=timesteps, noise=noise, arm=mode,
                       return_outputs=True)
    selectors = batch["selectors"]
    if len(selectors) != batch["condition"].shape[0]:
        raise ValueError("The selectors must hold one entry per batch row")
    balanced = contrast = None
    if weight == 0.0 and lam == 0.0:
        loss = out["loss"]
    else:
        balanced = balanced_ce(out["outputs"]["ce"], out["outputs"]["region"], selectors.pieces, piece_weight=weight)
        loss = balanced["cebal"] if mode == "read" else out["residual_mse"] + balanced["cebal"]
        if lam > 0.0:
            x_hat = composed_image(batch["condition"], out["outputs"]["residual"])
            contrast = contrast_loss(x_hat, batch["post"], selectors.contrast_pieces, selectors.contrast_shells,
                                     detach_shell=bool(spec.get("detach_shell", False)),
                                     shell_gradient=spec.get("shell_gradient"))
            loss = loss + lam * contrast["value"]
    return {"loss": loss, "mask_ce": out["mask_ce"], "residual_mse": out["residual_mse"], "outputs": out["outputs"],
            "balanced": balanced, "contrast": contrast,
            "log_piece_weight": float(spec["piece_weight"] if log_piece_weight is None else log_piece_weight)}


def _float(value):
    return None if value is None else float(value.detach()) if torch.is_tensor(value) else float(value)


@torch.no_grad()
def loss_parts(result, batch, spec):
    """The card's logged parts of one update (floats, detached): CE0, CEbal (at the logged w), CE per case and per
    piece, MSE in the alpha = 1 core and in the band (joint modes), Lcontrast before and after its coefficient (logged
    for every variant from the model's own r_hat) and its per-component contrasts."""
    outputs = result["outputs"]
    logged = balanced_ce(outputs["ce"].detach(), outputs["region"], batch["selectors"].pieces,
                         piece_weight=result["log_piece_weight"])
    alpha = batch["condition"][:, 3]
    region = outputs["region"]
    parts = {"loss": _float(result["loss"]), "ce0": _float(result["mask_ce"]), "cebal_logged": _float(logged["cebal"]),
             "cebal_logged_piece_weight": result["log_piece_weight"],
             "ce_per_case": [_float(v) for v in logged["per_case"]],
             "ce_per_piece": [[_float(v) for v in row] for row in logged["per_piece"]],
             "residual_mse": None, "residual_mse_core": None, "residual_mse_band": None}
    if spec["mode"] == "joint":
        error = (outputs["residual"][:, 0].float() - batch["residual"][:, 0].float()).square()
        core, band = region & (alpha >= 1.0), region & (alpha < 1.0)
        parts.update(residual_mse=_float(result["residual_mse"]),
                     residual_mse_core=_float(error[core].mean()) if bool(core.any()) else None,
                     residual_mse_band=_float(error[band].mean()) if bool(band.any()) else None)
    x_hat = composed_image(batch["condition"], outputs["residual"].detach())
    contrast = contrast_loss(x_hat, batch["post"], batch["selectors"].contrast_pieces,
                             batch["selectors"].contrast_shells)
    parts.update(contrast=_float(contrast["value"]) if contrast["terms"] else None,
                 contrast_weighted=_float(spec["contrast_weight"] * contrast["value"]) if contrast["terms"] else None,
                 contrast_terms=[{"row": t["row"], "index": t["index"], "d_hat": _float(t["d_hat"]),
                                  "d_ref": _float(t["d_ref"])} for t in contrast["terms"]])
    return parts


def gradient_norms(model):
    """L2 norms of the gradients before clipping: each head and the trunk (every other parameter); parameters
    without a gradient (the image head of a read variant) count as 0 and are counted."""
    groups = {"image_head": [], "mask_head": [], "trunk": []}
    missing = {"image_head": 0, "mask_head": 0, "trunk": 0}
    for name, parameter in model.named_parameters():
        group = next((head for head in HEADS if f".{head}." in f".{name}"), "trunk")
        if parameter.grad is None:
            missing[group] += 1
        else:
            groups[group].append(parameter.grad.detach().float().norm())
    return {name: float(torch.stack(values).norm()) if values else 0.0 for name, values in groups.items()} | {
        "parameters_without_gradient": missing}


def update_draw_digest(digest, choice, timesteps, noise):
    """Add one update's draws (base choice, timesteps, noise; CPU tensors) to the draw-stream SHA-256."""
    for tensor in (choice, timesteps, noise):
        value = np.ascontiguousarray(tensor.detach().cpu().numpy())
        digest.update(f"{value.dtype.str}|{value.shape}|".encode())
        digest.update(value.tobytes())


def train_variant(model, batch_of, *, spec, updates, seed, learning_rate, weight_decay, grad_clip, timesteps, shape,
                  device, n_bases, log_piece_weight, log=None, log_every=100):
    """Train one variant for ``updates`` AdamW steps; the 020 loop (``train_refiner``) with the variant's loss, the
    draw-stream hash and the logged parts. The order of draws, batch, zero_grad, loss, backward, clip and step is
    020's, and nothing random is added, so R0/J0 updates equal 020's bit for bit on the same device.

    Returns ``(optimizer, rows, seconds, draw_sha256)``."""
    alphas = cosine_schedule(timesteps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    draws = TrainingDraws(seed, n_bases=n_bases, timesteps=timesteps, shape=shape)
    digest = hashlib.sha256()
    rows, started = [], time.perf_counter()
    model.train()
    for step in range(1, int(updates) + 1):
        choice, t, noise = draws.next()
        update_draw_digest(digest, choice, t, noise)
        batch = batch_of(choice)
        optimizer.zero_grad(set_to_none=True)
        result = variant_loss(model, batch, alphas=alphas, timesteps=t.to(device), noise=noise.to(device), spec=spec,
                              log_piece_weight=log_piece_weight)
        if not bool(torch.isfinite(result["loss"])):
            raise FloatingPointError(f"{spec['variant']}: non-finite loss at update {step}")
        result["loss"].backward()
        logging = step == 1 or step % int(log_every) == 0 or step == int(updates)
        norms = gradient_norms(model) if logging else None
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip), error_if_nonfinite=True)
        optimizer.step()
        if logging:
            row = {"update": step, **loss_parts(result, batch, spec), "grad_norm_total_before_clip": float(norm),
                   "grad_norms_before_clip": norms, "base_choice": choice.tolist(), "timesteps": t.tolist(),
                   "seconds": time.perf_counter() - started}
            rows.append(row)
            if log is not None:
                log(row)
    model.eval()
    return optimizer, rows, time.perf_counter() - started, digest.hexdigest()
