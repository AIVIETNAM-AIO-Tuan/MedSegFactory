"""The diffusion schedule of EXP-2026-029 (card §5.3, §6.2; spec ``diffusion``), written to equal diffusers exactly.

- DDPM (training): T = 1000, ``scaled_linear`` betas = ``linspace(sqrt(0.00085), sqrt(0.012), 1000, float32) ** 2``,
  ``alphas_cumprod = cumprod(1 - betas)`` in float32 (diffusers ``DDPMScheduler``), epsilon prediction.
  ``add_noise(z0, eps, t)`` per row: ``sqrt(abar_t) * z0 + sqrt(1 - abar_t) * eps`` with ``abar`` cast to the
  sample dtype first, the same operation order as ``DDPMScheduler.add_noise``.
- DDIM (sampling): 50 steps, spacing "leading", ``steps_offset`` 1 -> timesteps [981, 961, ..., 1]; eta 0;
  ``clip_sample`` False; ``set_alpha_to_one`` False (the last step uses ``alphas_cumprod[0]``); the same scalar
  arithmetic as ``DDIMScheduler.step`` (0-d float32 scalars, then the sample dtype).

No randomness here: the noise comes from ``rng`` named streams. Both streams use the same clock at sampling.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

T = 1000
BETA_START = 0.00085
BETA_END = 0.012
BETA_SCHEDULE = "scaled_linear"
PREDICTION = "epsilon"
DDIM_STEPS = 50
STEPS_OFFSET = 1
SPACING = "leading"
ETA = 0.0


class Schedule:
    """DDPM ``add_noise`` and DDIM ``ddim_step`` / ``x0_of``, equal to the diffusers schedulers set up as the card."""

    def __init__(self, num_train_timesteps=T, beta_start=BETA_START, beta_end=BETA_END, steps_offset=STEPS_OFFSET,
                 set_alpha_to_one=False):
        self.num_train_timesteps = int(num_train_timesteps)
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)
        self.steps_offset = int(steps_offset)
        self.set_alpha_to_one = bool(set_alpha_to_one)
        self.betas = torch.linspace(self.beta_start ** 0.5, self.beta_end ** 0.5, self.num_train_timesteps,
                                    dtype=torch.float32) ** 2
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.final_alpha_cumprod = torch.tensor(1.0) if self.set_alpha_to_one else self.alphas_cumprod[0]

    # ------------------------------------------------------------------------------------------- training ----
    def add_noise(self, z0, eps, t):
        """``z_t`` of ``z0`` with noise ``eps`` at timesteps ``t`` (one per row: [B] tensor, or an int for all)."""
        if z0.shape != eps.shape:
            raise ValueError(f"z0 {tuple(z0.shape)} and eps {tuple(eps.shape)} differ")
        t = torch.as_tensor(t, dtype=torch.int64)
        if t.ndim == 0:
            t = t.expand(z0.shape[0])
        if t.ndim != 1 or t.shape[0] != z0.shape[0]:
            raise ValueError(f"t must hold one timestep per row ({z0.shape[0]}), got shape {tuple(t.shape)}")
        self._check_t(t)
        alphas_cumprod = self.alphas_cumprod.to(device=z0.device).to(dtype=z0.dtype)
        t = t.to(z0.device)
        sqrt_alpha_prod = (alphas_cumprod[t] ** 0.5).flatten()
        while sqrt_alpha_prod.ndim < z0.ndim:
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
        sqrt_one_minus_alpha_prod = ((1 - alphas_cumprod[t]) ** 0.5).flatten()
        while sqrt_one_minus_alpha_prod.ndim < z0.ndim:
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
        return sqrt_alpha_prod * z0 + sqrt_one_minus_alpha_prod * eps

    # ------------------------------------------------------------------------------------------- sampling ----
    def ddim_timesteps(self, steps=DDIM_STEPS):
        """The "leading" DDIM timesteps with the offset: for 50 steps ``[981, 961, ..., 1]``."""
        steps = int(steps)
        if not 1 <= steps <= self.num_train_timesteps:
            raise ValueError(f"steps must be in 1..{self.num_train_timesteps}, got {steps}")
        ratio = self.num_train_timesteps // steps
        out = (np.arange(0, steps) * ratio).round()[::-1].copy().astype(np.int64) + self.steps_offset
        return [int(v) for v in out]

    def prev_timestep(self, t, steps=DDIM_STEPS):
        """diffusers' ``prev_timestep = t - T // steps`` (negative at the last step -> the final alpha)."""
        return int(t) - self.num_train_timesteps // int(steps)

    def _check_t(self, t):
        if t.numel() and (int(t.min()) < 0 or int(t.max()) >= self.num_train_timesteps):
            raise ValueError(f"timesteps must lie in 0..{self.num_train_timesteps - 1}")

    def _alpha(self, t):
        t = int(t)
        if not 0 <= t < self.num_train_timesteps:
            raise ValueError(f"timestep {t} outside 0..{self.num_train_timesteps - 1}")
        return self.alphas_cumprod[t]

    def _alpha_prev(self, t_prev):
        if t_prev is None or int(t_prev) < 0:
            return self.final_alpha_cumprod
        return self._alpha(t_prev)

    def x0_of(self, z_t, eps, t):
        """The DDIM ``pred_original_sample`` (epsilon prediction): ``(z_t - sqrt(1-abar_t) eps) / sqrt(abar_t)``."""
        alpha_prod_t = self._alpha(t)
        beta_prod_t = 1 - alpha_prod_t
        return (z_t - beta_prod_t ** 0.5 * eps) / alpha_prod_t ** 0.5

    def ddim_step(self, z_t, eps, t, t_prev):
        """One deterministic DDIM step (eta 0, no clipping) from ``t`` to ``t_prev`` (None / negative = final)."""
        alpha_prod_t = self._alpha(t)
        alpha_prod_t_prev = self._alpha_prev(t_prev)
        beta_prod_t = 1 - alpha_prod_t
        pred_original_sample = (z_t - beta_prod_t ** 0.5 * eps) / alpha_prod_t ** 0.5
        std_dev_t = ETA * self._variance(alpha_prod_t, alpha_prod_t_prev) ** 0.5
        pred_sample_direction = (1 - alpha_prod_t_prev - std_dev_t ** 2) ** 0.5 * eps
        return alpha_prod_t_prev ** 0.5 * pred_original_sample + pred_sample_direction

    @staticmethod
    def _variance(alpha_prod_t, alpha_prod_t_prev):
        beta_prod_t = 1 - alpha_prod_t
        beta_prod_t_prev = 1 - alpha_prod_t_prev
        return (beta_prod_t_prev / beta_prod_t) * (1 - alpha_prod_t / alpha_prod_t_prev)

    def record(self, steps=DDIM_STEPS):
        """JSON-safe description, with the SHA-256 of the float32 ``alphas_cumprod`` bytes."""
        ac = self.alphas_cumprod.contiguous().numpy()
        return {"num_train_timesteps": self.num_train_timesteps, "beta_schedule": BETA_SCHEDULE,
                "beta_start": self.beta_start, "beta_end": self.beta_end, "prediction_type": PREDICTION,
                "sampler": "DDIM", "steps": int(steps), "timestep_spacing": SPACING, "steps_offset": self.steps_offset,
                "eta": ETA, "clip_sample": False, "set_alpha_to_one": self.set_alpha_to_one,
                "timesteps": self.ddim_timesteps(steps),
                "alphas_cumprod_sha256": hashlib.sha256(ac.tobytes()).hexdigest()}
