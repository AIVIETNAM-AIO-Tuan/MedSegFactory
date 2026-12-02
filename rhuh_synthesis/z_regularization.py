"""EXP-2026-013 A + B: noise correlated along z (A) and a per-step latent z-TV (B) for localized DDIM editing.

The card's section "Đề xuất A + B, 2026-12-03" holds the design; the frozen settings are
``configs/experiments/EXP-2026-013_ab.json``. This module holds the pieces that act on tensors and masks only; it
reads no post-op image, label or rating.

- ``ar1_noise`` (A, card section 5): the sampler's base noise filtered along the slice axis, image and mask rows
  separately, ``e_0 = eta_0``, ``e_s = rho e_{s-1} + sqrt(1 - rho^2) eta_s``. ``rho = 0`` returns the input tensor.
- ``tv_region``, ``tv_cells``, ``tv_edges`` (section 6.2): where the TV may act. Frame voxels of the pre-op core
  eroded by 1 mm, inside the pre-op coverage, with edit weight 1, outside the protection around scenario pieces; a
  latent cell is eligible only when all 8 x 8 of its model-grid pixels are; an edge joins two eligible cells of
  consecutive real slices.
- ``channel_scale`` (section 6.3): ``sigma_c = max(IQR_c / 1.349, floor)`` per latent channel over an equal number of
  valid cells per training patient.
- ``tv_prox`` (section 6.3): the proximal map of the weighted first-difference TV along z, by primal-dual iterations
  (tau = sigma, extrapolation 1), stopping at a relative primal-dual gap; per channel, cells without an edge returned
  exactly.
- ``x0_from_eps``, ``eps_from_x0`` and ``TVStep`` (section 6.4): the clean-latent prediction of DDIM, its proximal
  correction and the epsilon that reproduces it, handed to the scheduler's own step.

This is a conceptual adaptation of DiffusionMBIR's per-step z-TV (Chung et al., CVPR 2023) to localized DDIM editing,
not a reproduction: there is no measurement term.
"""

import math
import operator
import time

import numpy as np
import torch
from scipy import ndimage

from .evaluation import physical_dilation
from .representation import crop_forward

IQR_TO_SD = 1.349
STATUS_SOLVED = "SOLVED"
STATUS_NO_EDGES = "NO_ELIGIBLE_TV_EDGES"
STATUS_FAILED = "SOLVER_FAILURE"
NEGATIVE_GAP_TOLERANCE = 1e-6  # relative; a smaller negative gap is float32 rounding (recorded, clamped to 0)


class SolverFailure(RuntimeError):
    """The prox did not reach its gap within the iteration cap: the run is a technical failure (card 6.3)."""


# --------------------------------------------------------------------------------------------- A: noise ----

def check_rho(rho):
    """A finite correlation in [0, 1], as a float."""
    if isinstance(rho, bool) or not isinstance(rho, (int, float)):
        raise TypeError(f"noise_rho must be a number, got {type(rho).__name__}")
    rho = float(rho)
    if not math.isfinite(rho) or not 0.0 <= rho <= 1.0:
        raise ValueError(f"noise_rho must lie in [0, 1], got {rho}")
    return rho


def check_slices(slice_indices):
    """The physical slice indices of one patient's sequence: integers, strictly consecutive. Returns them as a list."""
    indices = [operator.index(i) for i in slice_indices]
    if not indices:
        raise ValueError("The slice list is empty")
    if any(b - a != 1 for a, b in zip(indices, indices[1:])):
        raise ValueError("The slices are not consecutive in order: AR(1) noise and z-TV need one unbroken sequence")
    return indices


def ar1_noise(eta, rho, slice_indices=None):
    """Base noise ``[2L, C, h, w]`` (rows ``:L`` image, ``L:`` mask) correlated along the slices with ``rho``.

    ``rho = 0`` returns ``eta`` itself (no arithmetic, no copy). Otherwise each stream is filtered on its own from its
    first slice, ``e_0 = eta_0``, so every slice keeps a standard normal marginal in exact arithmetic and the lag-d
    correlation is ``rho ** d``. ``slice_indices``, if given, must be the sequence's consecutive physical slices.
    """
    rho = check_rho(rho)
    if not torch.is_tensor(eta) or eta.ndim != 4 or eta.shape[0] % 2 or not eta.is_floating_point():
        raise ValueError("eta must be a floating tensor [2L, C, h, w]")
    length = eta.shape[0] // 2
    if slice_indices is not None and len(check_slices(slice_indices)) != length:
        raise ValueError(f"{len(slice_indices)} slice indices for {length} slices")
    if rho == 0.0:
        return eta
    keep, fresh = rho, math.sqrt(1.0 - rho * rho)
    out = torch.empty_like(eta)
    for first in (0, length):
        previous = eta[first]
        out[first] = previous
        for s in range(1, length):
            previous = keep * previous + fresh * eta[first + s]
            out[first + s] = previous
    return out


# ------------------------------------------------------------------------------------ B: where TV may act ----

def tv_region(core, pre_valid, weight, spacing, *, erode_mm, protect=None, protect_mm=0.0):
    """Frame voxels where the TV may act: the core eroded by ``erode_mm`` (physical distance to the nearest voxel
    outside the core above ``erode_mm``), inside ``pre_valid`` (pre-op coverage and foreground), with edit weight 1,
    and farther than ``protect_mm`` from ``protect`` (scenario pieces). Pre-op and scenario inputs only."""
    core = np.asarray(core, bool)
    pre_valid, weight = np.asarray(pre_valid, bool), np.asarray(weight)
    if core.shape != pre_valid.shape or core.shape != weight.shape:
        raise ValueError("core, pre_valid and weight must share one shape")
    region = (ndimage.distance_transform_edt(core, sampling=spacing) > erode_mm) if core.any() else core.copy()
    region &= pre_valid & (weight == 1.0)
    if protect is not None:
        protect = np.asarray(protect, bool)
        if protect.shape != core.shape:
            raise ValueError("protect must share the core's shape")
        if protect.any():
            region &= ~physical_dilation(protect, spacing, protect_mm)
    return region


def tv_cells(region, crop, cell=8):
    """Latent cells ``[L, h, w]`` whose ``cell x cell`` model-grid pixels all lie in the frame ``region``."""
    grid = crop_forward(np.asarray(region, np.uint8), crop).astype(bool)
    length, height, width = grid.shape
    if height % cell or width % cell:
        raise ValueError(f"The grid {height} x {width} is not divisible by the cell {cell}")
    return grid.reshape(length, height // cell, cell, width // cell, cell).all(axis=(2, 4))


def tv_edges(cells, slice_indices):
    """Edges ``[L-1, h, w]``: both cells eligible, on consecutive physical slices (checked), never first to last."""
    cells = np.asarray(cells, bool)
    if len(check_slices(slice_indices)) != len(cells):
        raise ValueError("One slice index per slice of the cells is needed")
    if len(cells) < 2:
        return np.zeros((0,) + cells.shape[1:], bool)
    return cells[1:] & cells[:-1]


# --------------------------------------------------------------------------------------- B: train scale ----

def valid_cells(valid_grid, cell=8):
    """Cells ``[L, h, w]`` whose pixels all lie in ``valid_grid`` [L, H, W] (the all-pixel rule of section 6.2)."""
    grid = np.asarray(valid_grid, bool)
    length, height, width = grid.shape
    return grid.reshape(length, height // cell, cell, width // cell, cell).all(axis=(2, 4))


def channel_scale(latents_by_patient, cells_by_patient, *, max_cells, seed, floor):
    """``sigma_c = max(IQR_c / 1.349, floor)`` over latent cells pooled from every training patient.

    ``latents_by_patient``: ``{patient: [L, C, h, w]}`` posterior-mean latents (times the scaling factor, the
    sampler's space); ``cells_by_patient``: ``{patient: [L, h, w]}`` valid cells. Each patient gives ``N = min(max_cells,
    fewest valid cells of any patient)`` cells drawn without replacement, patients in sorted order, one generator.
    Returns ``{"sigma": [C], "cells_per_patient": N, "patients": n, "valid_cells": {patient: count}}``.
    """
    patients = sorted(latents_by_patient)
    if not patients or set(patients) != set(cells_by_patient):
        raise ValueError("Latents and cells must cover the same, non-empty set of patients")
    counts = {p: int(np.asarray(cells_by_patient[p], bool).sum()) for p in patients}
    n = min(int(max_cells), min(counts.values()))
    if n < 1:
        raise ValueError("A training patient has no valid latent cell")
    rng = np.random.default_rng(seed)
    pooled = []
    for p in patients:
        latents = np.asarray(latents_by_patient[p], np.float64)
        cells = np.asarray(cells_by_patient[p], bool)
        if latents.ndim != 4 or latents.shape[0] != cells.shape[0] or latents.shape[2:] != cells.shape[1:]:
            raise ValueError(f"Latents {latents.shape} do not match cells {cells.shape}")
        values = np.moveaxis(latents, 1, -1)[cells]  # [count, C]
        pooled.append(values[rng.choice(len(values), size=n, replace=False)])
    pooled = np.concatenate(pooled)
    if not np.isfinite(pooled).all():
        raise FloatingPointError("Non-finite training latents")
    q1, q3 = np.percentile(pooled, [25, 75], axis=0)
    sigma = np.maximum((q3 - q1) / IQR_TO_SD, floor)
    return {"sigma": [float(v) for v in sigma], "cells_per_patient": n, "patients": len(patients),
            "valid_cells": counts}


# ------------------------------------------------------------------------------------------- B: the prox ----

def _diff(u, edges):
    return (u[1:] - u[:-1]) * edges


def _diff_t(p, length):
    out = torch.zeros((length,) + tuple(p.shape[1:]), dtype=p.dtype, device=p.device)
    out[:-1] -= p
    out[1:] += p
    return out


def _objectives(u, a, p, edges, weight):
    u64, a64, p64 = u.double(), a.double(), p.double()
    e64 = edges.double()
    primal = 0.5 * float(((u64 - a64) ** 2).sum()) + float((weight * _diff(u64, e64).abs()).sum())
    dual = float((_diff(a64, e64) * p64).sum()) - 0.5 * float((_diff_t(p64, len(a64)) ** 2).sum())
    return primal, dual


def tv_prox(a, edges, weight, *, tau, sigma, theta, max_iterations, tolerance):
    """``argmin_u 0.5 ||u - a||^2 + sum_e weight |(D u)_e|`` for one channel, ``a`` [L, h, w], ``edges`` [L-1, h, w].

    ``D`` is the forward difference along the first axis on the valid edges only. Chambolle-Pock iterations from
    ``u = a``, ``p = 0``; stop when ``(P - Q) / max(1, |P|, |Q|) <= tolerance``. Cells without an edge are returned
    exactly. Returns ``(u, info)``; ``info["status"]`` is SOLVED, NO_ELIGIBLE_TV_EDGES (identity) or SOLVER_FAILURE
    (the cap was reached; ``u`` is the last iterate and must not be scored). A clearly negative gap raises.
    """
    if not torch.is_tensor(a) or a.ndim != 3 or not a.is_floating_point():
        raise ValueError("a must be a floating tensor [L, h, w]")
    edges = torch.as_tensor(edges, device=a.device)
    if edges.dtype != torch.bool or tuple(edges.shape) != (a.shape[0] - 1,) + tuple(a.shape[1:]):
        raise ValueError(f"edges must be boolean [L-1, h, w] for a {tuple(a.shape)}")
    if not bool(torch.isfinite(a).all()):
        raise FloatingPointError("Non-finite input to the TV prox")
    weight = float(weight)
    if not (math.isfinite(weight) and weight > 0.0):
        raise ValueError("The TV weight must be finite and > 0; a zero strength is the path without TV")
    count = int(edges.sum())
    if count == 0:
        return a, {"status": STATUS_NO_EDGES, "iterations": 0, "edges": 0, "gap": 0.0, "relative_gap": 0.0,
                   "gap_clamped": False, "primal": 0.0, "dual": 0.0, "primal_at_input": 0.0}
    mask = edges.to(a.dtype)
    touched = torch.zeros(a.shape, dtype=torch.bool, device=a.device)
    touched[1:] |= edges
    touched[:-1] |= edges
    u, p = a.clone(), torch.zeros(edges.shape, dtype=a.dtype, device=a.device)
    u_bar = u.clone()
    primal_at_input, _ = _objectives(a, a, p, mask, weight)
    if primal_at_input == 0.0:  # no jump on any edge: the input is the minimizer (P = Q = 0)
        return a, {"status": STATUS_SOLVED, "iterations": 0, "edges": count, "gap": 0.0, "relative_gap": 0.0,
                   "gap_clamped": False, "primal": 0.0, "dual": 0.0, "primal_at_input": 0.0}
    status, iterations, primal, dual, relative = STATUS_FAILED, max_iterations, None, None, None
    for k in range(1, max_iterations + 1):
        p = torch.clamp(p + sigma * _diff(u_bar, mask), -weight, weight) * mask
        u_next = (u - tau * _diff_t(p, len(a)) + tau * a) / (1.0 + tau)
        u_bar = u_next + theta * (u_next - u)
        u = u_next
        primal, dual = _objectives(u, a, p, mask, weight)
        relative = (primal - dual) / max(1.0, abs(primal), abs(dual))
        if relative <= tolerance:
            status, iterations = STATUS_SOLVED, k
            break
    if relative < -NEGATIVE_GAP_TOLERANCE:
        raise ArithmeticError(f"The primal-dual gap is clearly negative ({relative:.3e}): a solver error")
    clamped = relative < 0
    u = torch.where(touched, u, a)
    if status == STATUS_SOLVED and primal > primal_at_input + tolerance * max(1.0, abs(primal_at_input)):
        raise ArithmeticError("The TV objective rose above its value at the input")
    return u, {"status": status, "iterations": iterations, "edges": count, "gap": max(primal - dual, 0.0),
               "relative_gap": max(relative, 0.0), "gap_clamped": bool(clamped), "primal": primal, "dual": dual,
               "primal_at_input": primal_at_input}


# ------------------------------------------------------------------------------------------- B: DDIM ----

def x0_from_eps(x_t, eps, alpha):
    """DDIM's clean prediction for epsilon prediction: ``(x_t - sqrt(1 - a) eps) / sqrt(a)``."""
    return (x_t - torch.sqrt(1.0 - alpha) * eps) / torch.sqrt(alpha)


def eps_from_x0(x_t, x0, alpha):
    """The epsilon that makes DDIM predict ``x0``: ``(x_t - sqrt(a) x0) / sqrt(1 - a)``."""
    return (x_t - torch.sqrt(alpha) * x0) / torch.sqrt(1.0 - alpha)


def scaled_prox(x0, edges, sigma, weight, solver):
    """The prox of every channel of ``x0`` [L, C, h, w] in the scaled latent: ``sigma * prox(x0 / sigma)``.

    Float32 arithmetic. Returns ``(x0_tilde, infos per channel)``; cells without an edge keep ``x0`` exactly.
    """
    x32 = x0.float()
    scale = torch.as_tensor([float(s) for s in sigma], dtype=torch.float32, device=x32.device)[None, :, None, None]
    if scale.shape[1] != x32.shape[1] or not bool((scale > 0).all()):
        raise ValueError("One positive scale per latent channel is needed")
    edges = torch.as_tensor(edges, device=x32.device)
    scaled = x32 / scale
    out, infos = scaled.clone(), []
    for c in range(x32.shape[1]):
        u, info = tv_prox(scaled[:, c], edges, weight, **solver)
        out[:, c] = u
        infos.append(info)
    touched = torch.zeros((x32.shape[0],) + tuple(x32.shape[2:]), dtype=torch.bool, device=x32.device)
    touched[1:] |= edges
    touched[:-1] |= edges
    return torch.where(touched[:, None], out * scale, x32), infos


def combined_status(infos):
    if any(i["status"] == STATUS_FAILED for i in infos):
        return STATUS_FAILED
    if all(i["status"] == STATUS_NO_EDGES for i in infos):
        return STATUS_NO_EDGES
    return STATUS_SOLVED


def final_tv(latents, cells, edges, sigma, lam, *, solver, h0_mm=1.0, dz_mm=1.0):
    """The P-controls (card section 7): the z-TV applied once to finished image latents [L, C, h, w], with B's
    support, scale and solver. Returns ``(latents', record)``; ``record["status"]`` as ``tv_prox``'s."""
    lam = float(lam)
    if not math.isfinite(lam) or lam <= 0.0:
        raise ValueError("final_tv needs lam > 0")
    if not math.isclose(float(dz_mm), 1.0):
        raise ValueError("The first version asserts a 1-mm slice spacing (card section 5)")
    cells, edges = np.asarray(cells, bool), np.asarray(edges, bool)
    if edges.shape != (max(len(cells) - 1, 0),) + cells.shape[1:] or (edges & ~(cells[1:] & cells[:-1])).any():
        raise ValueError("edges must be [L-1, h, w] and join TV cells only")
    if cells.shape != (latents.shape[0],) + tuple(latents.shape[2:]):
        raise ValueError("The TV cells do not match the latents")
    out, infos = scaled_prox(latents, torch.as_tensor(edges), sigma, lam * float(h0_mm) / float(dz_mm), solver)
    return out, {"status": combined_status(infos), "channels": infos, "lam": lam, "edges": int(edges.sum()),
                 "cells": int(cells.sum()), "solver": dict(solver),
                 "max_change": float((out - latents.float()).abs().max())}


class TVStep:
    """Section 6.3-6.4 for one sequence: ``step(x_t, eps, t, scheduler)`` returns ``(eps', info)``.

    ``cells`` [L, h, w] and ``edges`` [L-1, h, w] (``tv_cells``, ``tv_edges``); ``sigma`` the four channel scales;
    ``lam`` the TV strength in the scaled latent; ``dz_mm`` the slice spacing (the weight is ``lam * h0 / dz``). The
    image latent is divided by ``sigma``, each channel goes through ``tv_prox``, and the result is multiplied back.
    Outside the touched cells epsilon is returned unchanged. All arithmetic is float32; the returned epsilon is cast
    back to the input dtype. ``lam = 0`` is refused: the caller takes the path without TV.
    """

    def __init__(self, cells, edges, sigma, lam, *, solver, h0_mm=1.0, dz_mm=1.0):
        lam = float(lam)
        if not math.isfinite(lam) or lam <= 0.0:
            raise ValueError("TVStep needs lam > 0; lam = 0 is the path without TV")
        if not math.isclose(float(dz_mm), 1.0):
            raise ValueError("The first version asserts a 1-mm slice spacing (card section 5)")
        self.cells = torch.as_tensor(np.asarray(cells, bool))
        self.edges = torch.as_tensor(np.asarray(edges, bool))
        if tuple(self.edges.shape) != (max(len(self.cells) - 1, 0),) + tuple(self.cells.shape[1:]):
            raise ValueError("edges must be [L-1, h, w] for cells [L, h, w]")
        if bool((self.edges & ~(self.cells[1:] & self.cells[:-1])).any()):
            raise ValueError("An edge joins a cell outside the TV support")
        self.sigma = torch.tensor([float(s) for s in sigma], dtype=torch.float32)
        if self.sigma.ndim != 1 or not bool((self.sigma > 0).all()):
            raise ValueError("sigma must hold positive channel scales")
        self.lam, self.weight = lam, lam * float(h0_mm) / float(dz_mm)
        self.solver = dict(solver)
        self.log = []

    def step(self, x_t, eps, t, scheduler):
        length, channels = x_t.shape[:2]
        if tuple(self.cells.shape) != (length,) + tuple(x_t.shape[2:]) or len(self.sigma) != channels:
            raise ValueError("The TV support or scale does not match the latents")
        device = x_t.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        began = time.perf_counter()
        alpha = scheduler.alphas_cumprod[int(t)].to(device=device, dtype=torch.float32)
        x32, e32 = x_t.float(), eps.float()
        x0 = x0_from_eps(x32, e32, alpha)
        edges = self.edges.to(device)
        x0_tilde, infos = scaled_prox(x0, edges, self.sigma.tolist(), self.weight, self.solver)
        eps_star = eps_from_x0(x32, x0_tilde, alpha)
        touched = torch.zeros((length,) + tuple(x_t.shape[2:]), dtype=torch.bool, device=device)
        touched[1:] |= edges
        touched[:-1] |= edges
        new = torch.where(touched[:, None], eps_star, e32)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        record = {"t": int(t), "channels": infos, "status": combined_status(infos),
                  "max_change_x0": float((x0_tilde - x0).abs().max()),
                  "solver_seconds": time.perf_counter() - began}
        self.log.append(record)
        if record["status"] == STATUS_FAILED:  # card 6.3: an unsolved prox is a technical failure, never scored
            raise SolverFailure(f"The z-TV prox reached its cap of {self.solver['max_iterations']} iterations at "
                                f"timestep {int(t)} without the required gap")
        return new.to(eps.dtype), record

    def summary(self):
        """Steps, failures, the largest iteration count and gap over the run."""
        channels = [c for r in self.log for c in r["channels"]]
        return {"steps": len(self.log), "failed_steps": sum(r["status"] == STATUS_FAILED for r in self.log),
                "no_edge_steps": sum(r["status"] == STATUS_NO_EDGES for r in self.log),
                "max_iterations": max((c["iterations"] for c in channels), default=0),
                "max_relative_gap": max((c["relative_gap"] for c in channels), default=0.0),
                "solver_seconds": float(sum(r["solver_seconds"] for r in self.log)),
                "edges": int(self.edges.sum()), "cells": int(self.cells.sum()), "lam": self.lam,
                "solver": self.solver}
