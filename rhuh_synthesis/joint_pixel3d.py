"""EXP-2026-018: small joint voxel-grid MRI/categorical-label diffusion.

The five-channel noisy state is MRI in [0, 1] plus a four-class one-hot mask,
each perturbed with independent Gaussian noise. A shared 3D trunk predicts
image epsilon and clean mask logits. Sampling derives mask epsilon from the
softmax clean prediction and keeps the state continuous until the final argmax.
There is no VAE, target image, target mask or fixed-mask composition at inference.
Inputs use [B, C, Z, Y, X]; physical-grid/data checks belong to the data module.
This is a capacity pilot, not a validated clinical generator.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

NUM_CLASSES = 4
JOINT_CHANNELS = 1 + NUM_CLASSES


def _integer(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    value = operator.index(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _floating_volume(value: torch.Tensor, name: str, channels: int) -> None:
    if (not torch.is_tensor(value) or value.ndim != 5 or not value.is_floating_point()
            or value.shape[1] != channels or not all(value.shape)):
        raise ValueError(f"{name} must be a nonempty floating tensor [B, {channels}, Z, Y, X]")


def _same_grid(value: torch.Tensor, reference: torch.Tensor, name: str) -> None:
    if value.shape[0] != reference.shape[0] or value.shape[2:] != reference.shape[2:]:
        raise ValueError(f"{name} must share the batch and spatial grid")
    if value.device != reference.device or value.dtype != reference.dtype:
        raise ValueError(f"{name} must share the device and dtype")


def _timesteps(timesteps: torch.Tensor, batch: int, length: int | None = None) -> None:
    if (not torch.is_tensor(timesteps) or timesteps.shape != (batch,)
            or timesteps.dtype not in (torch.int32, torch.int64)):
        raise ValueError("timesteps must be integer [B]")
    if bool((timesteps < 0).any()) or (length is not None and bool((timesteps >= length).any())):
        raise ValueError("timesteps lie outside the schedule")


def _groups(channels: int) -> int:
    return next(g for g in (8, 4, 2, 1) if channels % g == 0)


class _Block(nn.Module):
    def __init__(self, incoming: int, outgoing: int, embedding: int):
        super().__init__()
        self.conv1 = nn.Conv3d(incoming, outgoing, 3, padding=1)
        self.norm1 = nn.GroupNorm(_groups(outgoing), outgoing)
        self.time = nn.Linear(embedding, outgoing)
        self.conv2 = nn.Conv3d(outgoing, outgoing, 3, padding=1)
        self.norm2 = nn.GroupNorm(_groups(outgoing), outgoing)
        self.skip = nn.Identity() if incoming == outgoing else nn.Conv3d(incoming, outgoing, 1)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        h = self.norm1(self.conv1(x)) + self.time(embedding)[:, :, None, None, None]
        h = self.norm2(self.conv2(F.silu(h)))
        return F.silu(h + self.skip(x))


class JointPixelUNet(nn.Module):
    """Shared native-grid 3D U-Net with separate image-noise and mask-logit heads.

    ``condition`` contains PRE intensity and coarse PRE support in the pilot.
    ``presence`` is the requested rET-presence scalar, not a target-derived
    inference input. ``config`` can reconstruct the architecture for reload.
    """

    def __init__(self, base_channels: int = 16, condition_channels: int = 2, presence_channels: int = 1):
        super().__init__()
        width = _integer(base_channels, "base_channels", 4)
        self.condition_channels = _integer(condition_channels, "condition_channels")
        self.presence_channels = _integer(presence_channels, "presence_channels")
        self.config = {"base_channels": width, "condition_channels": self.condition_channels,
                       "presence_channels": self.presence_channels}
        embedding = 4 * width
        self.embedding_channels = embedding
        self.time_mlp = nn.Sequential(nn.Linear(embedding, embedding), nn.SiLU(), nn.Linear(embedding, embedding))
        self.presence_mlp = nn.Linear(self.presence_channels, embedding)
        self.stem = nn.Conv3d(JOINT_CHANNELS + self.condition_channels, width, 3, padding=1)
        self.enc1 = _Block(width, width, embedding)
        self.down1 = nn.Conv3d(width, 2 * width, 3, stride=2, padding=1)
        self.enc2 = _Block(2 * width, 2 * width, embedding)
        self.down2 = nn.Conv3d(2 * width, 4 * width, 3, stride=2, padding=1)
        self.middle = _Block(4 * width, 4 * width, embedding)
        self.up2 = nn.Conv3d(4 * width, 2 * width, 1)
        self.dec2 = _Block(4 * width, 2 * width, embedding)
        self.up1 = nn.Conv3d(2 * width, width, 1)
        self.dec1 = _Block(2 * width, width, embedding)
        self.image_head = nn.Conv3d(width, 1, 1)
        self.mask_head = nn.Conv3d(width, NUM_CLASSES, 1)

    def _embedding(self, timesteps: torch.Tensor, presence: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        half = self.embedding_channels // 2
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(half, device=timesteps.device) / max(half - 1, 1))
        angles = timesteps.float()[:, None] * frequencies[None]
        encoded = torch.cat((angles.sin(), angles.cos()), dim=1).to(dtype=dtype)
        return self.time_mlp(encoded) + self.presence_mlp(presence)

    def forward(self, noisy: torch.Tensor, timesteps: torch.Tensor, condition: torch.Tensor,
                presence: torch.Tensor) -> dict[str, torch.Tensor]:
        _floating_volume(noisy, "noisy", JOINT_CHANNELS)
        _floating_volume(condition, "condition", self.condition_channels)
        _same_grid(condition, noisy, "condition")
        _timesteps(timesteps, noisy.shape[0])
        if timesteps.device != noisy.device:
            raise ValueError("timesteps must share the state device")
        if min(noisy.shape[2:]) < 4:
            raise ValueError("Each spatial dimension must be at least 4 voxels")
        if (not torch.is_tensor(presence) or presence.shape != (noisy.shape[0], self.presence_channels)
                or presence.device != noisy.device or presence.dtype != noisy.dtype):
            raise ValueError("presence must be floating [B, presence_channels] on the state device/dtype")
        embedding = self._embedding(timesteps, presence, noisy.dtype)
        x1 = self.enc1(self.stem(torch.cat((noisy, condition), dim=1)), embedding)
        x2 = self.enc2(self.down1(x1), embedding)
        x3 = self.middle(self.down2(x2), embedding)
        h = self.up2(F.interpolate(x3, size=x2.shape[2:], mode="trilinear", align_corners=False))
        h = self.dec2(torch.cat((h, x2), dim=1), embedding)
        h = self.up1(F.interpolate(h, size=x1.shape[2:], mode="trilinear", align_corners=False))
        h = self.dec1(torch.cat((h, x1), dim=1), embedding)
        return {"image_epsilon": self.image_head(h), "mask_logits": self.mask_head(h)}


def cosine_schedule(timesteps: int = 100, *, device: torch.device | str | None = None,
                    dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Cumulative alpha for a cosine schedule (s=0.008, beta capped at 0.999).

    Index zero is the first nonzero-noise training state. The final cumulative
    alpha is positive, so Gaussian initialization approximates its marginal.
    """
    length = _integer(timesteps, "timesteps", 2)
    if not dtype.is_floating_point:
        raise ValueError("The schedule dtype must be floating")
    grid = torch.linspace(0.0, 1.0, length + 1, dtype=torch.float64)
    cumulative = torch.cos((grid + 0.008) / 1.008 * math.pi / 2).square()
    cumulative = cumulative / cumulative[0]
    betas = (1.0 - cumulative[1:] / cumulative[:-1]).clamp(max=0.999)
    return (1.0 - betas).cumprod(0).to(device=device, dtype=dtype)


def _schedule(alphas: torch.Tensor) -> None:
    if (not torch.is_tensor(alphas) or alphas.ndim != 1 or len(alphas) < 2 or not alphas.is_floating_point()
            or not bool(torch.isfinite(alphas).all()) or bool(((alphas <= 0) | (alphas >= 1)).any())
            or not bool((alphas[:-1] > alphas[1:]).all())):
        raise ValueError("alphas must be finite, strictly decreasing cumulative alpha in (0, 1)")


def joint_target(image: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Concatenate normalized MRI and literal categorical one-hot channels.

    No ordinal label values enter the diffusion state. Labels are [B,Z,Y,X]
    integer IDs 0..3, including tiny and empty ID3 cases without special casing.
    """
    _floating_volume(image, "image", 1)
    if not bool(torch.isfinite(image).all()) or bool(((image < 0) | (image > 1)).any()):
        raise ValueError("image must be finite in [0, 1]")
    if (not torch.is_tensor(labels) or labels.shape != (image.shape[0], *image.shape[2:])
            or labels.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
            or labels.device != image.device):
        raise ValueError("labels must be integer [B,Z,Y,X] on the image device")
    if bool(((labels < 0) | (labels >= NUM_CLASSES)).any()):
        raise ValueError("labels must contain IDs 0..3")
    onehot = F.one_hot(labels.long(), NUM_CLASSES).movedim(-1, 1).to(dtype=image.dtype)
    return torch.cat((image, onehot), dim=1)


def q_sample(clean: torch.Tensor, timesteps: torch.Tensor, alphas: torch.Tensor,
             noise: torch.Tensor) -> torch.Tensor:
    """Forward Gaussian process with an explicit, caller-owned independent draw."""
    _floating_volume(clean, "clean", JOINT_CHANNELS)
    _schedule(alphas)
    _timesteps(timesteps, clean.shape[0], len(alphas))
    if (not torch.is_tensor(noise) or noise.shape != clean.shape or noise.device != clean.device
            or noise.dtype != clean.dtype or not bool(torch.isfinite(noise).all())):
        raise ValueError("noise must be a finite tensor with the clean state's shape/device/dtype")
    alpha = alphas.to(device=clean.device, dtype=clean.dtype)[timesteps.to(clean.device)].view(-1, 1, 1, 1, 1)
    return alpha.sqrt() * clean + (1.0 - alpha).sqrt() * noise


def training_loss(model: nn.Module, image: torch.Tensor, labels: torch.Tensor, condition: torch.Tensor,
                  presence: torch.Tensor, *, alphas: torch.Tensor, timesteps: torch.Tensor,
                  noise: torch.Tensor, valid: torch.Tensor | None = None,
                  class_weights: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    """Image epsilon MSE + normalized clean-mask categorical cross entropy.

    Each loss has coefficient one. The valid mask is [B,1,Z,Y,X] bool. Fixed
    TRAIN-derived class weights normalize CE by their sum over valid targets;
    no held-out or per-batch class-frequency estimate is made here.
    """
    clean = joint_target(image, labels)
    noisy = q_sample(clean, timesteps, alphas, noise)
    if valid is None:
        valid = torch.ones_like(image, dtype=torch.bool)
    if not torch.is_tensor(valid) or valid.shape != image.shape or valid.dtype != torch.bool or valid.device != image.device:
        raise ValueError("valid must be bool with the image's shape/device")
    if not bool(valid.any()):
        raise ValueError("At least one valid voxel is required")
    weights = torch.ones(NUM_CLASSES, dtype=torch.float32, device=image.device) if class_weights is None else class_weights
    if (not torch.is_tensor(weights) or weights.shape != (NUM_CLASSES,) or not weights.is_floating_point()
            or weights.device != image.device or not bool(torch.isfinite(weights).all()) or bool((weights <= 0).any())):
        raise ValueError("class_weights must be four finite positive weights on the image device")
    prediction = model(noisy, timesteps.to(image.device), condition, presence)
    epsilon, logits = prediction["image_epsilon"], prediction["mask_logits"]
    if epsilon.shape != image.shape or logits.shape != clean[:, 1:].shape:
        raise ValueError("The two model heads have incorrect shapes")
    if not bool(torch.isfinite(epsilon).all()) or not bool(torch.isfinite(logits).all()):
        raise FloatingPointError("A model head contains non-finite values")
    image_mse = (epsilon.float() - noise[:, :1].float()).square()[valid].mean()
    target = labels.long()
    ce = F.cross_entropy(logits.float(), target, weight=weights.float(), reduction="none")
    voxel_weights = weights.float()[target]
    mask_valid = valid[:, 0]
    mask_ce = ce[mask_valid].sum() / voxel_weights[mask_valid].sum()
    return {"loss": image_mse + mask_ce, "image_mse": image_mse, "mask_ce": mask_ce}


def ddim_step(state: torch.Tensor, image_epsilon: torch.Tensor, mask_logits: torch.Tensor, *,
              alpha: torch.Tensor, previous_alpha: torch.Tensor, clip_image: bool = True) -> dict[str, torch.Tensor]:
    """One deterministic DDIM update with clean categorical-mask prediction.

    ``previous_alpha=1`` returns the clean predictions at the final step.
    Image clipping recomputes epsilon so the DDIM identity remains consistent.
    Mask channels stay continuous; no threshold/argmax occurs in this update.
    """
    if not isinstance(clip_image, bool):
        raise TypeError("clip_image must be bool")
    _floating_volume(state, "state", JOINT_CHANNELS)
    _floating_volume(image_epsilon, "image_epsilon", 1)
    _floating_volume(mask_logits, "mask_logits", NUM_CLASSES)
    _same_grid(image_epsilon, state, "image_epsilon")
    _same_grid(mask_logits, state, "mask_logits")
    alpha = torch.as_tensor(alpha, device=state.device, dtype=state.dtype)
    previous_alpha = torch.as_tensor(previous_alpha, device=state.device, dtype=state.dtype)
    if (alpha.numel() != 1 or previous_alpha.numel() != 1 or not bool(torch.isfinite(alpha))
            or not bool(torch.isfinite(previous_alpha)) or not 0 < float(alpha) < 1
            or not float(alpha) <= float(previous_alpha) <= 1):
        raise ValueError("DDIM alpha must satisfy 0 < alpha <= previous_alpha <= 1, alpha < 1")
    image_x0 = (state[:, :1] - (1.0 - alpha).sqrt() * image_epsilon) / alpha.sqrt()
    if clip_image:
        image_x0 = image_x0.clamp(0.0, 1.0)
        image_epsilon = (state[:, :1] - alpha.sqrt() * image_x0) / (1.0 - alpha).sqrt()
    probabilities = mask_logits.softmax(dim=1)
    mask_epsilon = (state[:, 1:] - alpha.sqrt() * probabilities) / (1.0 - alpha).sqrt()
    clean = torch.cat((image_x0, probabilities), dim=1)
    epsilon = torch.cat((image_epsilon, mask_epsilon), dim=1)
    next_state = previous_alpha.sqrt() * clean + (1.0 - previous_alpha).sqrt() * epsilon
    return {"state": next_state, "image_x0": image_x0, "mask_probs": probabilities}


@torch.no_grad()
def ddim_sample(model: nn.Module, condition: torch.Tensor, presence: torch.Tensor, *, alphas: torch.Tensor,
                steps: int = 50, generator: torch.Generator | None = None,
                initial_noise: torch.Tensor | None = None, clip_image: bool = True,
                callback: Callable[[int, int, torch.Tensor], None] | None = None) -> dict[str, torch.Tensor]:
    """Generate both modalities from Gaussian noise, conditioned only on PRE/scenario.

    The caller supplies an eval-mode model. Shape/device/dtype come from PRE
    ``condition``. ``initial_noise`` is an optional reproducibility draw, never
    a clean initialization or a target. No inputs or model modes are mutated.
    ``callback(index,timestep,state)`` receives a detached COPY after each step.
    The final image is clipped for export; probabilities are not hard labels.
    """
    _floating_volume(condition, "condition", getattr(model, "condition_channels", 2))
    if not bool(torch.isfinite(condition).all()):
        raise ValueError("condition must be finite")
    _schedule(alphas)
    steps = _integer(steps, "steps", 2)
    if steps > len(alphas):
        raise ValueError("steps must not exceed the training schedule length")
    if not isinstance(clip_image, bool):
        raise TypeError("clip_image must be bool")
    if model.training:
        raise ValueError("Sampling requires model.eval()")
    shape = (condition.shape[0], JOINT_CHANNELS, *condition.shape[2:])
    if initial_noise is None:
        state = torch.randn(shape, device=condition.device, dtype=condition.dtype, generator=generator)
    else:
        if (not torch.is_tensor(initial_noise) or tuple(initial_noise.shape) != shape
                or initial_noise.device != condition.device or initial_noise.dtype != condition.dtype
                or not bool(torch.isfinite(initial_noise).all())):
            raise ValueError("initial_noise must match the joint state's shape/device/dtype and be finite")
        state = initial_noise.clone()
    table = alphas.to(device=condition.device, dtype=condition.dtype)
    timetable = torch.linspace(len(table) - 1, 0, steps).round().long().tolist()
    for index, timestep in enumerate(timetable):
        t = torch.full((shape[0],), timestep, dtype=torch.long, device=condition.device)
        prediction = model(state, t, condition, presence)
        result = ddim_step(state, prediction["image_epsilon"], prediction["mask_logits"], alpha=table[timestep],
                           previous_alpha=table[timetable[index + 1]] if index + 1 < steps else table.new_tensor(1.0),
                           clip_image=clip_image)
        state = result["state"]
        if not bool(torch.isfinite(state).all()):
            raise FloatingPointError(f"Non-finite joint diffusion state at timestep {timestep}")
        if callback is not None:
            callback(index, timestep, state.detach().clone())
    return {"image": result["image_x0"].clamp(0.0, 1.0), "mask_probs": result["mask_probs"],
            "labels": result["mask_probs"].argmax(dim=1), "continuous_state": state}
