"""EXP-2026-020 rev 2 (card ``experiments/registry/EXP-2026-020.md``, "Bộ tinh chỉnh"): the local joint refiner.

- Trunk: the pilot's ``joint_pixel3d.JointPixelUNet`` (widths 16/32/64), unchanged, with 4 condition channels (K1
  base, PRE, K_oracle, alpha) and the presence scalar. Its image head predicts the CLEAN signed residual r0 (not
  noise) and starts at zero, so before training every trajectory returns r0 = 0 and the base exactly; its mask head
  predicts clean logits of the 4 classes.
- State: 5 channels, the residual and the 4 class probabilities, each with its own Gaussian noise
  (``joint_pixel3d.q_sample``, cosine schedule of 100 steps).
- Trajectory lock outside F (C20-R2-03), one rule in training and in sampling (``lock_outside``): before every model
  call the residual state outside F is q(0, t, eps_r) and the mask state outside F is q(onehot(scaffold), t, eps_m),
  with eps the trajectory's own fixed draw (training: the update's noise; sampling: the seed's initial noise).
- Targets: the residual 1_F (POST - base) (not divided by alpha); the mask one-hot on the expert's ID 2 / ID 3,
  [1 - p, p, 0, 0] on the expert's valid background (p = K1's soft cavity).
- Loss: MSE of r0 and soft cross-entropy, both means over F ∩ valid (pooled over the batch), 1 : 1; expert ID 3
  outside F is outside the loss (never turned into background). D-read: cross-entropy only, and the residual channel
  is pure noise q(0, t, eps) everywhere in training and in sampling.
- Sampling: 50 DDIM steps from noise; the noise of each step is derived from the state and the clean prediction;
  the final step returns the clean predictions (outside F set to residual 0 and the scaffold one-hot, the lock at
  t = 0); the mask is argmax'd only there. Every state and prediction is checked finite at every step. r0 is not
  clamped.
- ``compose``: I = base + alpha r0 (outside F exactly the base); labels inside F from the refiner, the scaffold outside.

Tensors are [B, C, Z, Y, X]. Nothing here reads files or names a patient.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .joint_pixel3d import (
    JOINT_CHANNELS,
    NUM_CLASSES,
    JointPixelUNet,
    cosine_schedule,
    q_sample,
)

CONDITION_CHANNELS = 4
CONDITIONS = ("k1_base", "pre", "k_oracle", "alpha")
ARMS = ("read", "joint")


class JointRefiner(nn.Module):
    """The pilot trunk with a zero-initialised clean-residual head. ``forward`` returns ``residual`` (r0) and
    ``mask_logits``."""

    def __init__(self, width=16, condition_channels=CONDITION_CHANNELS, presence_channels=1):
        super().__init__()
        self.trunk = JointPixelUNet(base_channels=width, condition_channels=condition_channels,
                                    presence_channels=presence_channels)
        nn.init.zeros_(self.trunk.image_head.weight)
        nn.init.zeros_(self.trunk.image_head.bias)
        self.condition_channels = int(condition_channels)
        self.config = dict(self.trunk.config)

    def forward(self, state, timesteps, condition, presence):
        out = self.trunk(state, timesteps, condition, presence)
        return {"residual": out["image_epsilon"], "mask_logits": out["mask_logits"]}


def build_refiner(width, *, seed):
    """A refiner on the CPU whose initial weights depend on ``seed`` only (the same start for D-read and D-joint);
    the caller's CPU random state is restored and no CUDA state is touched."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(seed))
        return JointRefiner(width=width)


def parameter_count(model):
    return int(sum(p.numel() for p in model.parameters()))


def state_sha256(model):
    """SHA-256 over the names, dtypes, shapes and bytes of the model's state dict (CPU copies)."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        array = np.ascontiguousarray(value.detach().cpu().numpy())
        digest.update(f"{name}|{array.dtype.str}|{array.shape}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


# ------------------------------------------------------------------------------------------------ inputs ----

def condition_stack(base, pre, k_oracle, alpha):
    """[4, Z, Y, X] float32: K1 base, PRE, K_oracle (0/1), alpha; every channel finite."""
    arrays = [np.asarray(base, np.float32), np.asarray(pre, np.float32), np.asarray(k_oracle, bool).astype(np.float32),
              np.asarray(alpha, np.float32)]
    arrays = [a[0] if a.ndim == 4 and a.shape[0] == 1 else a for a in arrays]
    shape = arrays[0].shape
    if len(shape) != 3 or any(a.shape != shape for a in arrays):
        raise ValueError("The conditions must share one [Z, Y, X] patch")
    stack = np.stack(arrays)
    if not np.isfinite(stack).all():
        raise ValueError("A condition holds a non-finite value (the K1 base must be finite on the patch)")
    return stack


def residual_target(post, base, edit, valid):
    """The clean residual 1_F (POST - base) on F ∩ valid and 0 elsewhere (not divided by alpha), [1, Z, Y, X]
    float32 (F lies inside valid)."""
    post = np.asarray(post, np.float32)
    post = post[0] if post.ndim == 4 else post
    region = np.asarray(edit, bool) & np.asarray(valid, bool)
    target = np.where(region, post - np.asarray(base, np.float32), 0.0).astype(np.float32)
    return target[None]


def mask_target(label, p, valid):
    """[4, Z, Y, X] float32 soft targets: one-hot on expert ID 2 / ID 3, [1 - p, p, 0, 0] on the expert's background;
    off valid the background one-hot (excluded from the loss). The export has no ID 1."""
    label, p, valid = np.asarray(label), np.asarray(p, np.float32), np.asarray(valid, bool)
    if label.shape != p.shape or label.shape != valid.shape:
        raise ValueError("label, p and valid must share the patch")
    if np.isin(label, (1,)).any():
        raise ValueError("The expert export must not hold ID 1")
    if not np.isin(label, (0, 2, 3)).all():
        raise ValueError("Expert labels must be IDs 0, 2, 3")
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("p must be finite in [0, 1]")
    target = np.zeros((NUM_CLASSES, *label.shape), np.float32)
    background = (label == 0) & valid
    target[0] = np.where(background, 1.0 - p, 0.0)
    target[1] = np.where(background, p, 0.0)
    target[2] = (label == 2) & valid
    target[3] = (label == 3) & valid
    target[0][~valid] = 1.0
    return target


def scaffold_onehot(scaffold):
    """[4, Z, Y, X] float32 one-hot of the scaffold mask (IDs 0 and 1 only): the lock's clean mask state outside F."""
    scaffold = np.asarray(scaffold)
    if scaffold.ndim != 3 or not np.isin(scaffold, (0, 1)).all():
        raise ValueError("The scaffold mask must be a [Z, Y, X] volume of IDs 0 and 1")
    onehot = np.zeros((NUM_CLASSES, *scaffold.shape), np.float32)
    for index in range(NUM_CLASSES):
        onehot[index] = scaffold == index
    return onehot


def _alpha_of(alphas, timesteps, like):
    return alphas.to(device=like.device, dtype=like.dtype)[timesteps.to(like.device)].view(-1, 1, 1, 1, 1)


def lock_outside(state, alpha, edit, scaffold, epsilon, *, arm):
    """The trajectory lock (C20-R2-03): outside F the residual channel is q(0, t, eps_r) = sqrt(1 - a) eps_r and the
    mask channels are q(onehot(scaffold), t, eps_m); D-read's residual channel is q(0, t, eps_r) everywhere.

    ``alpha`` is the cumulative alpha of each batch row ([B, 1, 1, 1, 1] or a scalar), ``edit`` [B, Z, Y, X] bool,
    ``scaffold`` [B, 4, Z, Y, X] one-hot, ``epsilon`` the trajectory's fixed [B, 5, Z, Y, X] draw."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if epsilon.shape != state.shape or scaffold.shape[1] != NUM_CLASSES or scaffold.shape[2:] != state.shape[2:]:
        raise ValueError("The lock needs the state's noise and a 4-class scaffold on the same grid")
    alpha = torch.as_tensor(alpha, dtype=state.dtype, device=state.device)
    clean = torch.cat((torch.zeros_like(state[:, :1]), scaffold.to(state)), dim=1)
    locked = alpha.sqrt() * clean + (1.0 - alpha).sqrt() * epsilon.to(state)
    inside = edit.bool().to(state.device)[:, None]
    out = torch.where(inside, state, locked)
    if arm == "read":
        out = torch.cat((locked[:, :1], out[:, 1:]), dim=1)
    return out


# -------------------------------------------------------------------------------------------------- loss ----

def refiner_loss(model, condition, presence, residual, mask, valid, edit, scaffold, *, alphas, timesteps, noise, arm,
                 return_outputs=False):
    """``{"loss", "residual_mse", "mask_ce"}`` for one batch. ``valid`` and ``edit`` are [B, Z, Y, X] bool, ``scaffold``
    the [B, 4, Z, Y, X] scaffold one-hot, ``noise`` the update's [B, 5, Z, Y, X] draw.

    The noisy state is q(clean, t, noise) with the lock applied (``lock_outside``, the sampler's rule): the clean
    residual is 1_F (POST - base) for D-joint and 0 for D-read, the clean mask is the target inside F and the scaffold
    one-hot outside F. D-joint: MSE of r0 + soft CE, both means over F ∩ valid, 1 : 1. D-read: soft CE only.

    ``return_outputs`` (EXP-2026-021) adds ``"outputs"``: the per-voxel CE [B, Z, Y, X] (with its graph), the region
    F ∩ valid, the residual prediction r0 and the mask logits. The three values above are computed exactly as without
    it (the same tensors, the same order), so the 020 loss and its gradients do not change."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    valid, edit = valid.bool(), edit.bool()
    region = valid & edit
    if not bool(region.any()):
        raise ValueError("No voxel of F ∩ valid in the batch")
    inside = edit[:, None]
    clean_residual = torch.where(inside, residual, torch.zeros_like(residual)) if arm == "joint" else (
        torch.zeros_like(residual))
    clean = torch.cat((clean_residual, torch.where(inside, mask, scaffold.to(mask))), dim=1)
    noisy = q_sample(clean, timesteps, alphas, noise)
    noisy = lock_outside(noisy, _alpha_of(alphas, timesteps, noisy), edit, scaffold, noise, arm=arm)
    if not bool(torch.isfinite(noisy).all()):
        raise FloatingPointError("A noisy training state is not finite")
    out = model(noisy, timesteps, condition, presence)
    r0, logits = out["residual"], out["mask_logits"]
    if not bool(torch.isfinite(r0).all()) or not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("A refiner head is not finite")
    ce = -(mask * F.log_softmax(logits.float(), dim=1)).sum(dim=1)
    mask_ce = ce[region].mean()
    result = {"mask_ce": mask_ce}
    if arm == "joint":
        residual_mse = (r0[:, 0].float() - residual[:, 0].float()).square()[region].mean()
        result["residual_mse"] = residual_mse
        result["loss"] = residual_mse + mask_ce
    else:
        result["residual_mse"] = torch.zeros((), device=mask_ce.device)
        result["loss"] = mask_ce
    if return_outputs:
        result["outputs"] = {"ce": ce, "region": region, "residual": r0, "mask_logits": logits}
    return result


# ------------------------------------------------------------------------------------------------- DDIM ----

def ddim_x0_step(state, r0, probabilities, *, alpha, previous_alpha):
    """One DDIM step from clean predictions: eps = (x_t - sqrt(a) x0) / sqrt(1 - a), next = sqrt(a') x0 + sqrt(1 - a')
    eps. With ``previous_alpha = 1`` the next state is the clean prediction itself."""
    clean = torch.cat((r0, probabilities), dim=1)
    alpha = torch.as_tensor(alpha, dtype=state.dtype, device=state.device)
    previous_alpha = torch.as_tensor(previous_alpha, dtype=state.dtype, device=state.device)
    if not (0 < float(alpha) < 1 and float(alpha) <= float(previous_alpha) <= 1):
        raise ValueError("DDIM alpha must satisfy 0 < alpha <= previous_alpha <= 1, alpha < 1")
    if float(previous_alpha) == 1.0:
        return clean
    epsilon = (state - alpha.sqrt() * clean) / (1.0 - alpha).sqrt()
    return previous_alpha.sqrt() * clean + (1.0 - previous_alpha).sqrt() * epsilon


def _finite(name, tensor, step):
    if not bool(torch.isfinite(tensor).all()):
        raise FloatingPointError(f"Non-finite {name} at sampling step {step}")


@torch.no_grad()
def refine_sample(model, condition, presence, edit, scaffold, *, alphas, steps, initial_noise, arm, trace_steps=None):
    """``{"residual", "mask_probs", "labels", "steps_checked"}`` from ``steps`` DDIM steps (the pilot's time table).

    The initial noise is the trajectory's fixed eps: the start state, and the eps of the lock before every model call.
    Every locked state, prediction and next state is checked finite. After the final step the state outside F is the
    lock at t = 0 (residual 0, scaffold one-hot). D-read forces r0 = 0, so its image is the base.

    ``trace_steps`` (EXP-2026-021, read only): 1-based step numbers; the result then holds ``"trace"``, one entry per
    listed step with the step, its real timestep and CPU float32 copies of the clean predictions of that step (the r0
    the trajectory used and the softmax of the logits). Copies only: the trajectory is the same with or without it."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}")
    if model.training:
        raise ValueError("Sampling needs model.eval()")
    traced = None
    if trace_steps is not None:
        traced = sorted({int(s) for s in trace_steps})
        if not traced or traced[0] < 1 or traced[-1] > int(steps):
            raise ValueError("trace_steps must be 1-based step numbers within the sampled steps")
    shape = (condition.shape[0], JOINT_CHANNELS, *condition.shape[2:])
    if tuple(initial_noise.shape) != shape or initial_noise.dtype != condition.dtype:
        raise ValueError("initial_noise must match the joint state")
    table = alphas.to(device=condition.device, dtype=condition.dtype)
    steps = int(steps)
    if not 2 <= steps <= len(table):
        raise ValueError("steps must lie in [2, schedule length]")
    timetable = torch.linspace(len(table) - 1, 0, steps).round().long().tolist()
    epsilon = initial_noise.to(condition.device)
    scaffold = scaffold.to(condition)
    edit = edit.bool().to(condition.device)
    state = epsilon.clone()
    trace = []
    for index, timestep in enumerate(timetable):
        state = lock_outside(state, table[timestep], edit, scaffold, epsilon, arm=arm)
        _finite("locked state", state, index)
        t = torch.full((shape[0],), timestep, dtype=torch.long, device=condition.device)
        out = model(state, t, condition, presence)
        _finite("residual prediction", out["residual"], index)
        _finite("mask logits", out["mask_logits"], index)
        r0 = out["residual"] if arm == "joint" else torch.zeros_like(out["residual"])
        probabilities = out["mask_logits"].softmax(dim=1)
        if traced is not None and index + 1 in traced:
            trace.append({"step": index + 1, "timestep": int(timestep),
                          "residual": r0.detach().float().cpu().clone(),
                          "mask_probs": probabilities.detach().float().cpu().clone()})
        previous = table[timetable[index + 1]] if index + 1 < steps else table.new_tensor(1.0)
        state = ddim_x0_step(state, r0, probabilities, alpha=table[timestep], previous_alpha=previous)
        _finite("next state", state, index)
    state = lock_outside(state, table.new_tensor(1.0), edit, scaffold, epsilon, arm=arm)
    _finite("final state", state, steps)
    residual, probabilities = state[:, :1], state[:, 1:]
    result = {"residual": residual, "mask_probs": probabilities, "labels": probabilities.argmax(dim=1),
              "steps_checked": steps}
    if traced is not None:
        if [entry["step"] for entry in trace] != traced:
            raise ValueError(f"trace steps {traced} were not all reached")
        result["trace"] = trace
    return result


def initial_noise(seed, shape):
    """The sampling draw of a seed: CPU ``torch.Generator(seed)``, ``randn([1, 5, Z, Y, X])`` (device independent)."""
    return torch.randn((1, JOINT_CHANNELS, *shape), generator=torch.Generator().manual_seed(int(seed)))


# ----------------------------------------------------------------------------------------------- outputs ----

def compose(base, residual, alpha, edit, scaffold, labels):
    """``(image, labels)``: I = base + alpha r0 inside F and exactly the base outside; labels from the refiner inside F
    and the scaffold mask outside (no ID 3 outside F). Nothing is clamped."""
    base = np.asarray(base, np.float32)
    residual = np.asarray(residual, np.float32)
    residual = residual[0] if residual.ndim == 4 else residual
    alpha, edit = np.asarray(alpha, np.float32), np.asarray(edit, bool)
    image = np.where(edit, base + alpha * residual, base).astype(np.float32)
    out = np.where(edit, np.asarray(labels), np.asarray(scaffold)).astype(np.uint8)
    return image, out


# -------------------------------------------------------------------------------------------- training ----

class TrainingDraws:
    """The training draws of one seed, made on the CPU in a fixed order (identical for D-read and D-joint and on
    every GPU): per update the base seed index of each case, the two timesteps and the [2, 5, Z, Y, X] noise."""

    def __init__(self, seed, *, n_bases, timesteps, shape):
        self.generator = torch.Generator().manual_seed(int(seed))
        self.n_bases, self.timesteps, self.shape = int(n_bases), int(timesteps), tuple(shape)

    def next(self):
        choice = torch.randint(0, self.n_bases, (2,), generator=self.generator)
        t = torch.randint(0, self.timesteps, (2,), generator=self.generator)
        noise = torch.randn((2, JOINT_CHANNELS, *self.shape), generator=self.generator)
        return choice, t, noise


def train_refiner(model, batch_of, *, arm, updates, seed, learning_rate, weight_decay, grad_clip, timesteps, shape,
                  device, n_bases, log=None, log_every=100):
    """Train one arm for ``updates`` AdamW steps. ``batch_of(choice)`` returns the tensors of one batch (P1 with base
    ``choice[0]``, N1 with base ``choice[1]``) on ``device``. Returns the optimizer, the log rows and the seconds."""
    import time

    alphas = cosine_schedule(timesteps).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    draws = TrainingDraws(seed, n_bases=n_bases, timesteps=timesteps, shape=shape)
    rows, started = [], time.perf_counter()
    model.train()
    for step in range(1, int(updates) + 1):
        choice, t, noise = draws.next()
        batch = batch_of(choice)
        optimizer.zero_grad(set_to_none=True)
        loss = refiner_loss(model, batch["condition"], batch["presence"], batch["residual"], batch["mask"],
                            batch["valid"], batch["edit"], batch["scaffold"], alphas=alphas, timesteps=t.to(device),
                            noise=noise.to(device), arm=arm)
        if not bool(torch.isfinite(loss["loss"])):
            raise FloatingPointError(f"{arm}: non-finite loss at update {step}")
        loss["loss"].backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip), error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % int(log_every) == 0 or step == int(updates):
            row = {"update": step, **{k: float(v.detach()) for k, v in loss.items()}, "grad_norm": float(norm),
                   "base_choice": choice.tolist(), "timesteps": t.tolist(), "seconds": time.perf_counter() - started}
            rows.append(row)
            if log is not None:
                log(row)
    model.eval()
    return optimizer, rows, time.perf_counter() - started


def save_checkpoint(path, model, optimizer, *, step, arm, identity):
    """Write a new checkpoint (never replaces one) and return its SHA-256."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path}: a checkpoint is never rewritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": None if optimizer is None else optimizer.state_dict(),
                "step": int(step), "arm": arm, "config": model.config, "identity": identity}, buffer)
    path.write_bytes(buffer.getvalue())
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def load_checkpoint(path, *, width, device):
    """A refiner reloaded from ``path`` (eval mode) and the checkpoint's metadata."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    model = JointRefiner(width=width).to(device)
    model.load_state_dict(payload["model"])
    return model.eval(), {k: payload[k] for k in ("step", "arm", "config", "identity")}


def same_weights(a, b):
    """True when two models hold bit-identical state dicts."""
    left, right = a.state_dict(), b.state_dict()
    return left.keys() == right.keys() and all(torch.equal(left[k].cpu(), right[k].cpu()) for k in left)
