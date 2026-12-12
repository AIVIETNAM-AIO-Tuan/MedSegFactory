"""Two-stream classifier-free-guidance sampler for the spatially conditioned UNet.

Adapted from the released ``StableDiffusion/Our_Pipe.py`` denoising loop
(~lines 913-990) with the prompt ordering of ``medical_pipeline.py``
(~lines 179-209):

- Initial noise has ``latent_channels`` (4) channels per stream: one draw of
  shape [2B, 4, h, w] (rows ``:B`` image, ``B:`` mask, as the reference
  ``prepare_latents`` followed by ``chunk(2)``) times
  ``scheduler.init_noise_sigma``. The expanded ``unet.config.in_channels``
  (11) is never used to allocate noise.
- Model rows per step are ``[image (text), image (uncond), mask (text),
  mask (uncond)]``. ``scheduler.scale_model_input`` sees only these noisy
  4-channel latents; the clean ``z_pre``/``m_pre`` are appended afterwards to
  every row block and are never noised, scaled or updated. The JCA
  ``chunk(2)`` thus sees images first and masks second, and pairs each image
  row with the mask row of the same text branch.
- ``encoder_hidden_states = cat([image_cond, image_uncond, mask_cond, mask_uncond])``.
- Guidance per stream: ``uncond + scale * (cond - uncond)``.
- ONE ``scheduler.step`` per timestep on ``cat([image, mask])``, split
  afterwards. The reference calls ``step`` once per stream, which is equivalent
  only for schedulers whose ``step`` keeps no per-call state (true for the
  reference DDIM). Step-index or multistep schedulers would advance twice per
  timestep under the reference loop; the joint call keeps both streams on one
  schedule.

Decoding and the mask codec live elsewhere; this module returns latents only.

Localized editing (EXP-2026-008, D1) is optional: ``sample_pairs(..., edit=LocalizedEdit(...))``. Without ``edit``
the sampler runs exactly as described above.

- The run starts at ``edit.t_start`` from the source latents noised with the stored ``edit.base_noise`` (the formula
  of ``scheduler.add_noise``, computed without changing the scheduler's state; see ``_noised``). Without
  ``t_start`` it starts from ``base_noise * init_noise_sigma`` at the first
  timestep, as the plain sampler does.
- Before each model call, latents outside the latent support of the image region (image rows) and the mask region
  (mask rows) are replaced by the source latents noised to the current timestep with the same base noise. After the
  last step they are replaced by the clean source latents.
- With ``edit.fixed_mask``, the mask rows hold the source mask latent noised to timestep 0 with the stored mask
  noise, as training noises a row at timestep 0 (noise coefficient about 0.029), and those rows get timestep 0.
  Training draws each row's timestep separately (``model.training_loss``), so a nearly clean mask row next to a
  noisier image row also occurs in training; this justifies testing the fixed mask, not its effect. The scheduler
  still takes one joint step on both streams, and the mask rows are then reset. The returned mask is the clean
  source mask latent.
- With ``edit.mask_release_t`` as well (EXP-2026-017 arm J), the mask is fixed as above until that timestep. At the
  start of its step, once, the mask rows are set to the source mask noised to that timestep with the stored mask
  noise (no new noise; the scheduler is not restarted), and the image latents stay as the previous step left them.
  From there on the run is the free mask stream: mask rows at the image's timestep, anchored outside the mask region,
  the clean source mask there after the last step; the returned mask is the generated one.
- Localized editing runs with the frozen DDIM configuration only (``model.reference_ddim_scheduler``, epsilon
  prediction), the configuration it is tested with. Its source latents and base noise must be finite floating-point
  tensors, and non-finite output latents stop the run, so that the final composition cannot hide them.

Two modes of EXP-2026-019 (Track A), off by default; ``sample_pairs`` runs them, ``sample_sequence`` refuses them:

- Mask contrast guidance (D1): with ``edit.fixed_mask``, ``edit.contrast_mask`` (the clean latent of a control mask,
  e.g. the scenario mask without ID 3) and ``edit.contrast_weight`` w other than 1, each step runs six rows
  ``[image (text), image (uncond), image (text); mask (text), mask (uncond), control (text)]`` in ONE model call
  (``_guided_eps_contrast``): the JCA ``chunk(2)`` then pairs the third image row with the control mask row. The
  control row is the control mask noised to timestep 0 with the stored mask noise, at timestep 0, like the fixed
  mask; the third image row shares the image latents, conditions and text of the first. The image epsilon is
  ``uncond + scale * (text - uncond) + (w - 1) * (text - control)``; the mask epsilon is the usual one. With w = 1 the
  control mask is checked but not used: the four-row path runs unchanged.
- Fixed image (D3, reading): with ``edit.fixed_image``, the image rows hold the source image latent noised to
  timestep 0 with the stored image noise, at timestep 0, at every step, and are never updated
  (``_guided_eps_reading``); the mask rows start from the stored mask noise at the first timestep and denoise as the
  free mask stream does. The returned image is the clean source image latent.
"""

import inspect
import math
import operator
from dataclasses import dataclass
from typing import Optional

import torch
from diffusers import DDIMScheduler
from diffusers.utils.torch_utils import randn_tensor

from .model import _check_generator, _check_unet_io, scheduler_mismatches, stack_unet_input

__all__ = ["LocalizedEdit", "latent_support", "sample_pairs", "sample_sequence"]


@dataclass(frozen=True)
class LocalizedEdit:
    """Inputs of the localized sampler. Latents are scaled by the VAE scaling factor, like the sampler's own.

    - ``source_image`` [B, C, h, w]: e.g. the scaffold's posterior-mean latent.
    - ``source_mask`` [B, C, h, w]: the clean latent of the start mask; with ``fixed_mask``, of the scenario mask.
    - ``base_noise`` [2B, C, h, w]: rows ``:B`` image, ``B:`` mask. Stored, so that arms can share it.
    - ``image_region``, ``mask_region`` [B, 1, h, w] bool: latent supports of the edit regions (``latent_support``).
    - ``t_start``: one of the scheduler's timesteps, or None to start from noise at the first one.
    - ``fixed_mask``: the mask rows hold ``source_mask`` noised to timestep 0 (with ``base_noise[B:]``), at
      timestep 0, throughout; the returned mask is ``source_mask``.
    - ``mask_release_t`` (with ``fixed_mask`` only): a timestep of the run after its first one, where the fixed mask
      is released once and denoises with the image from then on (module docstring). None keeps every earlier run
      unchanged.
    - ``contrast_mask`` [B, C, h, w] and ``contrast_weight`` (EXP-2026-019 D1, with ``fixed_mask`` only): the clean
      latent of the control mask and the weight w of the mask contrast guidance (module docstring). w = 1 (default)
      runs the four-row path; another w needs ``contrast_mask``.
    - ``fixed_image`` (EXP-2026-019 D3): the image rows hold ``source_image`` noised to timestep 0 (with
      ``base_noise[:B]``), at timestep 0, throughout; the mask rows start from ``base_noise[B:]`` (``t_start`` None)
      and denoise. Not with ``fixed_mask``, ``mask_release_t`` or ``contrast_mask``.

    The fields after ``fixed_mask`` come last and default off, so that positional constructions of the earlier fields
    keep their meaning.
    """

    source_image: torch.Tensor
    source_mask: torch.Tensor
    base_noise: torch.Tensor
    image_region: torch.Tensor
    mask_region: torch.Tensor
    t_start: Optional[int] = None
    fixed_mask: bool = False
    mask_release_t: int | None = None
    contrast_mask: torch.Tensor | None = None
    contrast_weight: float = 1.0
    fixed_image: bool = False


def latent_support(region, cell=8):
    """Latent cells that a pixel region touches: [B, H, W] bool -> [B, 1, H / cell, W / cell] bool tensor."""
    region = torch.as_tensor(region)
    if region.dtype != torch.bool or region.ndim != 3:
        raise ValueError("region must be a boolean [B, H, W] array or tensor")
    cell = operator.index(cell)
    batch, height, width = region.shape
    if cell < 1 or height % cell or width % cell:
        raise ValueError(f"H={height} and W={width} must both be divisible by cell={cell}")
    blocks = region.reshape(batch, height // cell, cell, width // cell, cell)
    return blocks.any(dim=4).any(dim=2)[:, None]


def _checked_edit(edit, shape, device, dtype):
    """``edit``'s tensors on the latents' device and dtype, after shape checks."""
    if not isinstance(edit, LocalizedEdit):
        raise TypeError(f"edit must be a LocalizedEdit, got {type(edit).__name__}")
    batch, channels, height, width = shape
    expected = {
        "source_image": (batch, channels, height, width),
        "source_mask": (batch, channels, height, width),
        "base_noise": (2 * batch, channels, height, width),
        "image_region": (batch, 1, height, width),
        "mask_region": (batch, 1, height, width),
    }
    for name, wanted in expected.items():
        tensor = getattr(edit, name)
        if not torch.is_tensor(tensor) or tuple(tensor.shape) != wanted:
            raise ValueError(f"edit.{name} must be a tensor shaped {wanted}")
    for name in ("image_region", "mask_region"):
        if getattr(edit, name).dtype != torch.bool:
            raise ValueError(f"edit.{name} must be boolean")
    for name in ("source_image", "source_mask", "base_noise"):
        tensor = getattr(edit, name)
        if not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"edit.{name} must be a finite floating-point tensor")
    checked = {
        "source_image": edit.source_image.to(device=device, dtype=dtype),
        "source_mask": edit.source_mask.to(device=device, dtype=dtype),
        "base_noise": edit.base_noise.to(device=device, dtype=dtype),
        "image_region": edit.image_region.to(device=device),
        "mask_region": edit.mask_region.to(device=device),
    }
    if edit.contrast_mask is not None:  # EXP-2026-019 D1
        tensor = edit.contrast_mask
        if not torch.is_tensor(tensor) or tuple(tensor.shape) != (batch, channels, height, width):
            raise ValueError(f"edit.contrast_mask must be a tensor shaped {(batch, channels, height, width)}")
        if not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
            raise ValueError("edit.contrast_mask must be a finite floating-point tensor")
        checked["contrast_mask"] = tensor.to(device=device, dtype=dtype)
    return checked


def _edit_modes(edit):
    """``(contrast weight or None, fixed image)`` of an edit, after the checks of EXP-2026-019's fields.

    The weight is returned only when the six-row path runs (a control mask and w other than 1); w = 1 keeps the
    four-row path. The modes exclude each other and the release (module docstring).
    """
    weight = edit.contrast_weight
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight):
        raise TypeError("contrast_weight must be a finite real number")
    if weight < 1:
        raise ValueError(f"contrast_weight must be >= 1 (1 runs the four-row path), got {weight}")
    if not isinstance(edit.fixed_image, bool):
        raise TypeError("fixed_image must be a bool")
    if edit.contrast_mask is not None:
        if not edit.fixed_mask:
            raise ValueError("contrast_mask guides against a fixed control mask: set fixed_mask as well")
        if edit.mask_release_t is not None:
            raise ValueError("contrast_mask does not combine with mask_release_t")
    elif weight != 1:
        raise ValueError("A contrast_weight other than 1 needs contrast_mask")
    if edit.fixed_image:
        if edit.fixed_mask or edit.mask_release_t is not None or edit.contrast_mask is not None:
            raise ValueError("fixed_image reads a mask from noise: not with fixed_mask, mask_release_t or contrast_mask")
        if edit.t_start is not None:
            raise ValueError("fixed_image starts the mask rows from noise: t_start must be None")
    contrast = float(weight) if edit.contrast_mask is not None and weight != 1 else None
    return contrast, edit.fixed_image


def _noised(scheduler, clean, noise, timestep):
    """``scheduler.add_noise`` at one timestep, with the same formula but without its side effect.

    diffusers' DDIM ``add_noise`` moves ``scheduler.alphas_cumprod`` to the samples' device in place. Every later
    ``scheduler.step`` then does its scalar arithmetic on that device instead of the CPU, so a run's result depended on
    whether a localized run had used the same scheduler before. The first D2 run on a GPU showed this (EXP-2026-008).
    """
    alphas = scheduler.alphas_cumprod.to(dtype=clean.dtype)  # a copy; the scheduler's own tensor stays where it is
    index = torch.tensor([int(timestep)])
    shape = (-1,) + (1,) * (clean.ndim - 1)
    signal = (alphas[index] ** 0.5).reshape(shape).to(clean.device)
    spread = ((1 - alphas[index]) ** 0.5).reshape(shape).to(clean.device)
    return signal * clean + spread * noise


def _start_index(timesteps, t_start):
    if t_start is None:
        return 0
    hits = (timesteps == operator.index(t_start)).nonzero().flatten()
    if not len(hits):
        raise ValueError(f"t_start={t_start} is not one of the scheduler's timesteps {timesteps.tolist()}")
    return int(hits[0])


def _release_t(edit, timesteps):
    """``edit.mask_release_t`` checked against the run's ``timesteps`` (already cut at ``t_start``), or None.

    It needs ``fixed_mask`` and must be one of these timesteps after the first, so that the release happens exactly
    once, at the start of a step, with at least one fixed step before it.
    """
    if edit.mask_release_t is None:
        return None
    if not edit.fixed_mask:
        raise ValueError("mask_release_t releases a fixed mask: set fixed_mask as well")
    if isinstance(edit.mask_release_t, bool):
        raise TypeError("mask_release_t must be an integer timestep, not a bool")
    release = operator.index(edit.mask_release_t)
    hits = (timesteps == release).nonzero().flatten()
    if not len(hits):
        raise ValueError(f"mask_release_t={release} is not one of the run's timesteps {timesteps.tolist()}")
    if int(hits[0]) == 0:
        raise ValueError(f"mask_release_t={release} is the run's first timestep: no fixed step would come before it")
    return release


@torch.no_grad()
def sample_pairs(
    unet,
    scheduler,
    z_pre,
    m_pre,
    image_cond_emb,
    image_uncond_emb,
    mask_cond_emb,
    mask_uncond_emb,
    *,
    num_inference_steps=50,
    guidance_scale=7.5,
    generator=None,
    latent_channels=4,
    initial_latents=None,
    edit=None,
):
    """Generate B paired (post-op image, mask) latents conditioned on pre-op inputs.

    ``z_pre`` [B, 4, h, w] and ``m_pre`` [B, 3, h, w] are the clean pre-op
    conditions, kept identical in the text-conditional and unconditional
    branches; the four text embeddings are [B, tokens, dim] each. The latent
    dtype follows the text embeddings and the device follows ``z_pre`` (as the
    reference uses ``prompt_embeds.dtype``). ``generator`` (optional
    ``torch.Generator``) draws the initial noise and is forwarded, with
    ``eta=0.0``, to ``scheduler.step`` when its signature accepts them, as the
    reference ``prepare_extra_step_kwargs`` does. ``initial_latents``
    [2B, latent_channels, h, w] (rows ``:B`` image, ``B:`` mask), if given,
    replace ``noise * init_noise_sigma`` as the latents entering the first
    timestep, and no initial noise is drawn.

    ``edit`` (optional ``LocalizedEdit``) turns on localized editing, as described in the module docstring; it
    cannot be combined with ``initial_latents``, and no initial noise is drawn. Without it, nothing changes.

    ``scheduler.set_timesteps`` resets and ``scheduler.step`` advances the
    passed scheduler, as in a diffusers pipeline; tensor inputs are never
    modified. Runs under ``torch.no_grad``; the caller chooses ``unet`` mode.

    Returns ``(image_latents, mask_latents)``, each [B, latent_channels, h, w],
    still scaled by the VAE scaling factor and undecoded.
    """
    _check_generator(generator)
    if not torch.is_tensor(z_pre) or z_pre.ndim != 4 or z_pre.shape[0] < 1:
        raise ValueError("z_pre must be a 4D tensor [B >= 1, C, h, w]")
    batch, _, height, width = z_pre.shape
    if (
        not torch.is_tensor(m_pre)
        or m_pre.ndim != 4
        or m_pre.shape[0] != batch
        or tuple(m_pre.shape[2:]) != (height, width)
    ):
        raise ValueError(f"m_pre must be a 4D tensor [B={batch}, C, {height}, {width}]")
    embeddings = (image_cond_emb, image_uncond_emb, mask_cond_emb, mask_uncond_emb)
    for emb in embeddings:
        if not torch.is_tensor(emb) or emb.ndim != 3 or emb.shape != image_cond_emb.shape:
            raise ValueError("The four text embeddings must be tensors sharing one shape [B, tokens, dim]")
    if image_cond_emb.shape[0] != batch:
        raise ValueError(f"Text embeddings have batch {image_cond_emb.shape[0]}; conditions have {batch}")
    latent_channels = operator.index(latent_channels)
    if latent_channels < 1:
        raise ValueError(f"latent_channels must be >= 1, got {latent_channels}")
    num_inference_steps = operator.index(num_inference_steps)
    if num_inference_steps < 1:
        raise ValueError(f"num_inference_steps must be >= 1, got {num_inference_steps}")
    _check_unet_io(unet, latent_channels + z_pre.shape[1] + m_pre.shape[1], latent_channels)
    if getattr(unet.config, "time_cond_proj_dim", None) is not None:
        raise ValueError("Guidance-embedding UNets (time_cond_proj_dim set) are not supported")

    device = z_pre.device
    dtype = image_cond_emb.dtype
    encoder_hidden_states = torch.cat(embeddings, dim=0)
    # Conditions for one stream's two row blocks (text, uncond).
    z_rows = torch.cat([z_pre, z_pre], dim=0)
    m_rows = torch.cat([m_pre, m_pre], dim=0)

    scheduler.set_timesteps(num_inference_steps, device=device)
    shape = (2 * batch, latent_channels, height, width)
    timesteps = scheduler.timesteps
    release = None
    contrast, reading = None, False  # EXP-2026-019's modes, off unless the edit sets them
    if edit is not None:
        if initial_latents is not None:
            raise ValueError("Pass either initial_latents or edit, not both")
        if not isinstance(scheduler, DDIMScheduler):
            raise ValueError("Localized editing runs with the frozen DDIMScheduler only")
        mismatches = scheduler_mismatches(scheduler)
        if mismatches:
            raise ValueError(f"Localized editing runs with the frozen DDIM configuration only; differs in {mismatches}")
        local = _checked_edit(edit, (batch, latent_channels, height, width), device, dtype)
        contrast, reading = _edit_modes(edit)
        timesteps = timesteps[_start_index(timesteps, edit.t_start):]
        release = _release_t(edit, timesteps)
        source = torch.cat([local["source_image"], local["source_mask"]], dim=0)
        if edit.t_start is None:
            latents = local["base_noise"] * scheduler.init_noise_sigma
        else:
            latents = _noised(scheduler, source, local["base_noise"], timesteps[0])
        if edit.fixed_mask:  # the scenario mask at timestep 0, noised as training noises a row there
            fixed_rows = _noised(scheduler, local["source_mask"], local["base_noise"][batch:], 0)
        if contrast is not None:  # D1: the control mask at timestep 0 with the same stored mask noise
            contrast_rows = _noised(scheduler, local["contrast_mask"], local["base_noise"][batch:], 0)
            contrast_states = torch.cat([image_cond_emb, image_uncond_emb, image_cond_emb,
                                         mask_cond_emb, mask_uncond_emb, mask_cond_emb], dim=0)
            contrast_z = torch.cat([z_pre, z_pre, z_pre], dim=0)
            contrast_m = torch.cat([m_pre, m_pre, m_pre], dim=0)
        if reading:  # D3: the image at timestep 0 with the stored image noise, never updated
            image_rows = _noised(scheduler, local["source_image"], local["base_noise"][:batch], 0)
    elif initial_latents is None:
        latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        latents = latents * scheduler.init_noise_sigma
    elif not torch.is_tensor(initial_latents) or tuple(initial_latents.shape) != shape:
        raise ValueError(f"initial_latents must be a tensor shaped {shape}")
    else:
        latents = initial_latents.to(device=device, dtype=dtype)
    image_latents, mask_latents = latents[:batch], latents[batch:]
    step_kwargs = _extra_step_kwargs(scheduler, generator)
    fixed = edit is not None and edit.fixed_mask

    for t in timesteps:
        if edit is not None:  # outside the regions, the source noised to this timestep with the same noise
            anchor = _noised(scheduler, source, local["base_noise"], t)
            image_latents = torch.where(local["image_region"], image_latents, anchor[:batch])
            if fixed and release is not None and int(t) == release:
                # Released here, once: the mask rows become the source mask noised to t with the stored mask noise
                # (``anchor``'s mask half); the image latents stay as the previous step left them.
                fixed = False
                mask_latents = anchor[batch:]
            if fixed:
                mask_latents = fixed_rows
            else:
                mask_latents = torch.where(local["mask_region"], mask_latents, anchor[batch:])
            if reading:
                image_latents = image_rows
        if contrast is not None:
            image_pred, mask_pred = _guided_eps_contrast(unet, scheduler, t, image_latents, fixed_rows, contrast_rows,
                                                         contrast_z, contrast_m, contrast_states, guidance_scale,
                                                         contrast)
        elif reading:
            image_pred, mask_pred = _guided_eps_reading(unet, scheduler, t, image_rows, mask_latents, z_rows, m_rows,
                                                        encoder_hidden_states, guidance_scale)
        else:
            image_pred, mask_pred = _guided_eps(unet, scheduler, t, image_latents, mask_latents, z_rows, m_rows,
                                                encoder_hidden_states, guidance_scale, fixed_rows if fixed else None)
        stepped = scheduler.step(
            torch.cat([image_pred, mask_pred], dim=0),
            t,
            torch.cat([image_latents, mask_latents], dim=0),
            **step_kwargs,
            return_dict=False,
        )[0]
        image_latents, mask_latents = stepped[:batch], stepped[batch:]
        if fixed:
            mask_latents = fixed_rows
        if reading:
            image_latents = image_rows
    if edit is not None:  # after the last step, the clean source outside the regions
        if reading:  # the image was never sampled: the clean source image latent
            image_latents = local["source_image"]
        else:
            image_latents = torch.where(local["image_region"], image_latents, local["source_image"])
        if fixed:
            mask_latents = local["source_mask"]
        else:
            mask_latents = torch.where(local["mask_region"], mask_latents, local["source_mask"])
        if not (bool(torch.isfinite(image_latents).all()) and bool(torch.isfinite(mask_latents).all())):
            raise FloatingPointError("Localized sampling produced non-finite latents")
    return image_latents, mask_latents


def _guided_eps(unet, scheduler, t, image_latents, mask_latents, z_rows, m_rows, encoder_hidden_states,
                guidance_scale, fixed_rows=None):
    """One model call at timestep ``t`` and the guidance of both streams: ``(image epsilon, mask epsilon)``.

    Rows ``[image (text), image (uncond), mask (text), mask (uncond)]``; with ``fixed_rows`` the mask rows are those
    rows at timestep 0, never scaled (DDIM's ``scale_model_input`` is the identity anyway). ``sample_pairs`` and
    ``sample_sequence`` share it, so both make the same arithmetic for the same rows.
    """
    batch = image_latents.shape[0]
    noisy = torch.cat([image_latents, image_latents, mask_latents, mask_latents], dim=0)
    noisy = scheduler.scale_model_input(noisy, t)
    unet_t = t
    if fixed_rows is not None:
        noisy = torch.cat([noisy[: 2 * batch], fixed_rows, fixed_rows], dim=0)
        unet_t = torch.cat([t.expand(2 * batch), torch.zeros(2 * batch, dtype=t.dtype, device=t.device)])
    model_input = stack_unet_input(noisy[: 2 * batch], noisy[2 * batch :], z_rows, m_rows)
    noise_pred = unet(model_input, unet_t, encoder_hidden_states=encoder_hidden_states, return_dict=False)[0]
    image_text, image_uncond, mask_text, mask_uncond = noise_pred.chunk(4, dim=0)
    return (image_uncond + guidance_scale * (image_text - image_uncond),
            mask_uncond + guidance_scale * (mask_text - mask_uncond))


def _guided_eps_contrast(unet, scheduler, t, image_latents, fixed_rows, contrast_rows, z_rows, m_rows,
                         encoder_hidden_states, guidance_scale, weight):
    """EXP-2026-019 D1: one six-row model call and the mask contrast guidance: ``(image epsilon, mask epsilon)``.

    Rows ``[image (text), image (uncond), image (text); mask (text), mask (uncond), control (text)]``: three image
    rows of the same latents at timestep ``t``, then the fixed mask rows and the control mask rows at timestep 0, never
    scaled (as ``_guided_eps`` does with ``fixed_rows``). ``z_rows``/``m_rows`` hold the conditions three times and
    ``encoder_hidden_states`` the six embeddings in row order, so the JCA ``chunk(2)`` pairs image row ``i`` with
    mask row ``i``. The image epsilon is ``uncond + scale * (text - uncond) + (weight - 1) * (text - control)``.
    """
    batch = image_latents.shape[0]
    noisy = torch.cat([image_latents, image_latents, image_latents, fixed_rows, fixed_rows, contrast_rows], dim=0)
    noisy = scheduler.scale_model_input(noisy, t)
    noisy = torch.cat([noisy[: 3 * batch], fixed_rows, fixed_rows, contrast_rows], dim=0)
    unet_t = torch.cat([t.expand(3 * batch), torch.zeros(3 * batch, dtype=t.dtype, device=t.device)])
    model_input = stack_unet_input(noisy[: 3 * batch], noisy[3 * batch :], z_rows, m_rows)
    noise_pred = unet(model_input, unet_t, encoder_hidden_states=encoder_hidden_states, return_dict=False)[0]
    image_text, image_uncond, image_control, mask_text, mask_uncond, _ = noise_pred.chunk(6, dim=0)
    return (image_uncond + guidance_scale * (image_text - image_uncond) + (weight - 1.0) * (image_text - image_control),
            mask_uncond + guidance_scale * (mask_text - mask_uncond))


def _guided_eps_reading(unet, scheduler, t, image_rows, mask_latents, z_rows, m_rows, encoder_hidden_states,
                        guidance_scale):
    """EXP-2026-019 D3: one model call with the image rows fixed at timestep 0: ``(image epsilon, mask epsilon)``.

    Rows ``[image (text), image (uncond), mask (text), mask (uncond)]`` as in ``_guided_eps``; the image rows are
    ``image_rows`` at timestep 0, never scaled, and the mask rows the current mask latents at ``t``. The image epsilon
    is returned for the joint scheduler step only: the caller resets the image rows after it.
    """
    batch = image_rows.shape[0]
    noisy = torch.cat([image_rows, image_rows, mask_latents, mask_latents], dim=0)
    noisy = scheduler.scale_model_input(noisy, t)
    noisy = torch.cat([image_rows, image_rows, noisy[2 * batch :]], dim=0)
    unet_t = torch.cat([torch.zeros(2 * batch, dtype=t.dtype, device=t.device), t.expand(2 * batch)])
    model_input = stack_unet_input(noisy[: 2 * batch], noisy[2 * batch :], z_rows, m_rows)
    noise_pred = unet(model_input, unet_t, encoder_hidden_states=encoder_hidden_states, return_dict=False)[0]
    image_text, image_uncond, mask_text, mask_uncond = noise_pred.chunk(4, dim=0)
    return (image_uncond + guidance_scale * (image_text - image_uncond),
            mask_uncond + guidance_scale * (mask_text - mask_uncond))


def _check_conditions(unet, z_pre, m_pre, embeddings, latent_channels, num_inference_steps):
    """The checks ``sample_pairs`` and ``sample_sequence`` share; returns ``(batch, height, width)``."""
    if not torch.is_tensor(z_pre) or z_pre.ndim != 4 or z_pre.shape[0] < 1:
        raise ValueError("z_pre must be a 4D tensor [B >= 1, C, h, w]")
    batch, _, height, width = z_pre.shape
    if (not torch.is_tensor(m_pre) or m_pre.ndim != 4 or m_pre.shape[0] != batch
            or tuple(m_pre.shape[2:]) != (height, width)):
        raise ValueError(f"m_pre must be a 4D tensor [B={batch}, C, {height}, {width}]")
    first = embeddings[0]
    for emb in embeddings:
        if not torch.is_tensor(emb) or emb.ndim != 3 or emb.shape != first.shape:
            raise ValueError("The four text embeddings must be tensors sharing one shape [B, tokens, dim]")
    if first.shape[0] != batch:
        raise ValueError(f"Text embeddings have batch {first.shape[0]}; conditions have {batch}")
    if latent_channels < 1:
        raise ValueError(f"latent_channels must be >= 1, got {latent_channels}")
    if num_inference_steps < 1:
        raise ValueError(f"num_inference_steps must be >= 1, got {num_inference_steps}")
    _check_unet_io(unet, latent_channels + z_pre.shape[1] + m_pre.shape[1], latent_channels)
    if getattr(unet.config, "time_cond_proj_dim", None) is not None:
        raise ValueError("Guidance-embedding UNets (time_cond_proj_dim set) are not supported")
    return batch, height, width


@torch.no_grad()
def sample_sequence(
    unet,
    scheduler,
    z_pre,
    m_pre,
    image_cond_emb,
    image_uncond_emb,
    mask_cond_emb,
    mask_uncond_emb,
    *,
    edit,
    batch,
    num_inference_steps=50,
    guidance_scale=7.5,
    latent_channels=4,
    tv=None,
):
    """Localized sampling of one whole sequence of ``L`` slices, timestep by timestep (EXP-2026-013 B).

    ``sample_pairs`` runs each chunk of slices through every timestep before the next chunk starts. Here every
    timestep first runs the model over all ``L`` slices, ``batch`` slices per call, with the rows, anchoring and
    guidance of ``sample_pairs`` (``_guided_eps``); then ``tv.step(image_latents, image_epsilon, t, scheduler)``, if
    given, returns a corrected image epsilon for the whole sequence (``z_regularization.TVStep``); then one
    ``scheduler.step`` moves all ``L`` slices to the next timestep. Mask epsilon is never corrected. Without ``tv``
    each slice gets the arithmetic of ``sample_pairs``, so the result does not depend on ``batch`` (the forced-zero
    parity test). All inputs cover the whole sequence: ``z_pre`` [L, 4, h, w], the embeddings [L, tokens, dim] and
    ``edit`` (a ``LocalizedEdit`` of ``L`` slices). Returns ``(image_latents, mask_latents)``, each [L, 4, h, w].
    """
    embeddings = (image_cond_emb, image_uncond_emb, mask_cond_emb, mask_uncond_emb)
    latent_channels = operator.index(latent_channels)
    num_inference_steps = operator.index(num_inference_steps)
    length, height, width = _check_conditions(unet, z_pre, m_pre, embeddings, latent_channels, num_inference_steps)
    batch = operator.index(batch)
    if batch < 1:
        raise ValueError(f"batch must be >= 1, got {batch}")
    if edit is None:
        raise ValueError("sample_sequence runs localized editing only: pass a LocalizedEdit")
    if not isinstance(scheduler, DDIMScheduler):
        raise ValueError("Localized editing runs with the frozen DDIMScheduler only")
    mismatches = scheduler_mismatches(scheduler)
    if mismatches:
        raise ValueError(f"Localized editing runs with the frozen DDIM configuration only; differs in {mismatches}")
    device, dtype = z_pre.device, image_cond_emb.dtype
    local = _checked_edit(edit, (length, latent_channels, height, width), device, dtype)
    if _edit_modes(edit) != (None, False) or edit.contrast_mask is not None:
        raise ValueError("sample_sequence runs neither the mask contrast guidance nor fixed_image: use sample_pairs")
    scheduler.set_timesteps(num_inference_steps, device=device)
    timesteps = scheduler.timesteps[_start_index(scheduler.timesteps, edit.t_start):]
    source = torch.cat([local["source_image"], local["source_mask"]], dim=0)
    if edit.t_start is None:
        latents = local["base_noise"] * scheduler.init_noise_sigma
    else:
        latents = _noised(scheduler, source, local["base_noise"], timesteps[0])
    fixed = edit.fixed_mask
    release = _release_t(edit, timesteps)
    fixed_rows = _noised(scheduler, local["source_mask"], local["base_noise"][length:], 0) if fixed else None
    image_latents, mask_latents = latents[:length], latents[length:]
    step_kwargs = _extra_step_kwargs(scheduler, None)
    chunks = [slice(start, min(start + batch, length)) for start in range(0, length, batch)]

    for t in timesteps:
        anchor = _noised(scheduler, source, local["base_noise"], t)
        image_latents = torch.where(local["image_region"], image_latents, anchor[:length])
        if fixed and release is not None and int(t) == release:  # released once, as in ``sample_pairs``
            fixed = False
            mask_latents = anchor[length:]
        if fixed:
            mask_latents = fixed_rows
        else:
            mask_latents = torch.where(local["mask_region"], mask_latents, anchor[length:])
        image_parts, mask_parts = [], []
        for rows in chunks:
            states = torch.cat([emb[rows] for emb in embeddings], dim=0)
            z_rows = torch.cat([z_pre[rows], z_pre[rows]], dim=0)
            m_rows = torch.cat([m_pre[rows], m_pre[rows]], dim=0)
            image_eps, mask_eps = _guided_eps(unet, scheduler, t, image_latents[rows], mask_latents[rows], z_rows,
                                              m_rows, states, guidance_scale,
                                              fixed_rows[rows] if fixed else None)
            image_parts.append(image_eps)
            mask_parts.append(mask_eps)
        image_eps, mask_eps = torch.cat(image_parts), torch.cat(mask_parts)
        if tv is not None:
            image_eps, _ = tv.step(image_latents, image_eps, t, scheduler)
        stepped = scheduler.step(torch.cat([image_eps, mask_eps], dim=0), t,
                                 torch.cat([image_latents, mask_latents], dim=0), **step_kwargs, return_dict=False)[0]
        image_latents, mask_latents = stepped[:length], stepped[length:]
        if fixed:
            mask_latents = fixed_rows
    image_latents = torch.where(local["image_region"], image_latents, local["source_image"])
    if fixed:
        mask_latents = local["source_mask"]
    else:
        mask_latents = torch.where(local["mask_region"], mask_latents, local["source_mask"])
    if not (bool(torch.isfinite(image_latents).all()) and bool(torch.isfinite(mask_latents).all())):
        raise FloatingPointError("Localized sampling produced non-finite latents")
    return image_latents, mask_latents


def _extra_step_kwargs(scheduler, generator, eta=0.0):
    """Mirror the reference ``prepare_extra_step_kwargs`` (Our_Pipe.py ~569-584)."""
    accepted = set(inspect.signature(scheduler.step).parameters)
    kwargs = {}
    if "eta" in accepted:
        kwargs["eta"] = eta
    if "generator" in accepted:
        kwargs["generator"] = generator
    return kwargs


@torch.no_grad()
def decode_pair(vae, image_latents, mask_latents, *, mask_codec="scalar_id_over_max_rgb"):
    """Decode sampled latents to ``(images [B, H, W] float32 in [0, 1], masks [B, H, W] uint8)``.

    Latents are divided by the VAE scaling factor before decoding. MRI is the
    mean of the three decoded channels after mapping to [0, 1] and clamping
    (the image stream encodes grayscale repeated into RGB). Masks use the named
    codec in ``codec.MASK_CODECS``; no class is remapped or deleted afterwards.
    """
    from .codec import MASK_CODECS

    if mask_codec not in MASK_CODECS:
        raise ValueError(f"Unknown mask codec {mask_codec!r}")
    scale = float(vae.config.scaling_factor)
    reference = next(vae.parameters())
    images = decode_images(vae, image_latents)
    masks = vae.decode(mask_latents.to(device=reference.device, dtype=reference.dtype) / scale).sample
    return images, MASK_CODECS[mask_codec][1](masks.float().cpu().numpy())


@torch.no_grad()
def decode_images(vae, image_latents):
    """Decode image latents to ``[B, H, W]`` float32 in [0, 1], as ``decode_pair`` does for its images.

    The latents may be on any device: they are moved to the VAE's device and dtype first.
    """
    scale = float(vae.config.scaling_factor)
    reference = next(vae.parameters())
    images = vae.decode(image_latents.to(device=reference.device, dtype=reference.dtype) / scale).sample.float()
    return ((images / 2.0 + 0.5).clamp(0.0, 1.0)).mean(dim=1).cpu().numpy().astype("float32")
