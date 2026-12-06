"""Image-only continuation of the warmed MSF UNet (EXP-2026-014-A1-IMAGE-ONLY).

The historical transformer adds the attn3 result outside its dual_attention
conditional. Preserve that branch but replace its contribution by exact zero;
merely clearing the flag would accidentally reuse the preceding attention.
This module does not load weights, construct mask latents, or decode labels.
"""

import math
import operator

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from diffusers.utils.torch_utils import randn_tensor
from torch import nn

from StableDiffusion.Our_Attention import Attention, DualAttnProcessor
from StableDiffusion.Our_AttnBlock import BasicTransformerBlock

from .model import _check_generator, _check_unet_io, scheduler_mismatches
from .sampling import _extra_step_kwargs, _noised, _start_index

__all__ = ["assert_image_only", "convert_image_only", "image_only_training_loss", "sample_image_only"]


class ZeroJointAttention(nn.Module):
    """Parameter-free zero contribution at the historical JCA residual site."""

    def forward(self, hidden_states, **kwargs):
        return torch.zeros_like(hidden_states)


def _blocks(unet):
    return [(name, module) for name, module in unet.named_modules()
            if isinstance(module, BasicTransformerBlock) or hasattr(module, "attn3")]


def _channels(unet):
    _check_unet_io(unet, 12, 4)
    if getattr(unet.config, "time_cond_proj_dim", None) is not None:
        raise ValueError("Image-only CFG does not support guidance-embedding UNets")


def convert_image_only(unet):
    """Convert in place AFTER K1 loading and 12-channel expansion, then audit.

    All JCA sites are validated before any replacement. For a compact-checkpoint
    reload, build/warmstart the original architecture, convert, then strict-load
    the image-only state dict. Converting twice is an error, not a hidden no-op.
    """
    _channels(unet)
    sites = []
    for name, block in _blocks(unet):
        if not isinstance(block, BasicTransformerBlock):
            raise TypeError(f"Unexpected attn3 owner {name}: {type(block).__name__}")
        if not getattr(block, "dual_attention", False) or not hasattr(block, "attn3"):
            raise ValueError(f"Unexpected inactive/missing JCA branch at {name}")
        attention = block.attn3
        if (not isinstance(attention, Attention)
                or not isinstance(getattr(attention, "processor", None), DualAttnProcessor)
                or not all(hasattr(attention, key) for key in ("to_q_mask", "to_k_mask", "to_v_mask"))):
            raise ValueError(f"Unexpected JCA module/processor at {name}.attn3")
        sites.append((name, block, attention))
    if not sites:
        raise ValueError("No verified vendored JCA blocks found")
    allowed = {id(attention) for _, _, attention in sites}
    if any(isinstance(getattr(module, "processor", None), DualAttnProcessor) and id(module) not in allowed
           for module in unet.modules()):
        raise ValueError("DualAttnProcessor found outside a verified attn3 site")
    total_before = sum(parameter.numel() for parameter in unet.parameters())
    removed = sum(parameter.numel() for _, _, attention in sites for parameter in attention.parameters())
    for _, block, attention in sites:
        # Clear cached tensors before dropping the historical processor/module.
        for key in ("img_attn_map", "mask_attn_map"):
            if hasattr(attention.processor, key):
                setattr(attention.processor, key, None)
        block.attn3 = ZeroJointAttention().train(attention.training)
    audit = assert_image_only(unet)
    audit.update({"conversion": "verified_attn3_zero_residual", "removed_parameters": removed,
                  "parameters_before": total_before,
                  "parameters_after": sum(parameter.numel() for parameter in unet.parameters()),
                  "sites": [name + ".attn3" for name, _, _ in sites]})
    return audit


def assert_image_only(unet):
    """Reject an unconverted, partially converted, or unexpectedly changed UNet."""
    _channels(unet)
    blocks = _blocks(unet)
    if not blocks:
        raise ValueError("No converted image-only transformer blocks found")
    for name, block in blocks:
        if (not isinstance(block, BasicTransformerBlock) or getattr(block, "dual_attention", None) is not True
                or not isinstance(getattr(block, "attn3", None), ZeroJointAttention)):
            raise ValueError(f"Image-only JCA replacement is missing/invalid at {name}")
    for name, module in unet.named_modules():
        if isinstance(getattr(module, "processor", None), DualAttnProcessor):
            raise TypeError(f"Historical JCA processor remains at {name}")
        if any(hasattr(module, key) for key in ("to_q_mask", "to_k_mask", "to_v_mask")):
            raise ValueError(f"Historical mask attention projections remain at {name}")
        if isinstance(module, ZeroJointAttention) and (list(module.parameters()) or list(module.buffers())):
            raise ValueError(f"Zero attention at {name} must have no parameters/buffers")
    if any(".attn3." in name for name in unet.state_dict()):
        raise ValueError("Image-only state dict unexpectedly contains JCA state")
    return {"image_only": True, "zero_joint_attention_modules": len(blocks),
            "mask_attention_parameters": 0, "in_channels": 12, "out_channels": 4,
            "dual_attention_branch_retained": True}


def _float4(name, value, channels, batch=None, grid=None):
    if (not torch.is_tensor(value) or value.ndim != 4 or not value.is_floating_point()
            or value.shape[0] < 1 or value.shape[1] != channels):
        raise ValueError(f"{name} must be a floating [B>=1, {channels}, h, w] tensor")
    if batch is not None and (value.shape[0] != batch or tuple(value.shape[2:]) != tuple(grid)):
        raise ValueError(f"{name} must share batch {batch} and grid {tuple(grid)}")
    if min(value.shape[2:]) < 1 or not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} must have a nonempty grid and finite values")


def _conditions(z_pre, m_pre, sdf):
    _float4("z_pre", z_pre, 4)
    batch, _, height, width = z_pre.shape
    _float4("m_pre", m_pre, 3, batch, (height, width))
    _float4("sdf", sdf, 1, batch, (height, width))
    return batch, height, width


def _embedding(name, value, batch):
    if (not torch.is_tensor(value) or not value.is_floating_point() or value.ndim != 3
            or value.shape[0] != batch or min(value.shape[1:]) < 1 or not bool(torch.isfinite(value).all())):
        raise ValueError(f"{name} must be finite floating [B={batch}, tokens, dim]")


def _stack(noisy, z_pre, m_pre, sdf):
    return torch.cat([noisy, *(value.to(device=noisy.device, dtype=noisy.dtype)
                               for value in (z_pre, m_pre, sdf))], dim=1)


def _prediction(unet, inputs, timesteps, embeddings, expected):
    value = unet(inputs, timesteps, encoder_hidden_states=embeddings, return_dict=False)[0]
    if tuple(value.shape) != tuple(expected):
        raise ValueError(f"Image-only UNet output {tuple(value.shape)} differs from {tuple(expected)}")
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError("Image-only UNet produced non-finite epsilon")
    return value


def image_only_training_loss(unet, noise_scheduler, *, clean_image, z_pre, m_pre, sdf,
                             encoder_hidden_states, generator=None):
    """One B-row image epsilon objective; no mask latent or target is accepted.

    clean_image is the scaled real POST VAE posterior sample supplied by the
    caller. The image coefficient remains one half of mean epsilon MSE, as in
    the historical joint objective. image_mse is detached logging evidence.
    """
    assert_image_only(unet)
    _check_generator(generator)
    batch, height, width = _conditions(z_pre, m_pre, sdf)
    _float4("clean_image", clean_image, 4, batch, (height, width))
    _embedding("encoder_hidden_states", encoder_hidden_states, batch)
    if getattr(noise_scheduler.config, "prediction_type", "epsilon") != "epsilon":
        raise ValueError("Image-only objective requires epsilon prediction")
    noise = randn_tensor(clean_image.shape, generator=generator, device=clean_image.device, dtype=clean_image.dtype)
    draw_device = generator.device if generator is not None else clean_image.device
    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (batch,),
                              generator=generator, device=draw_device).to(clean_image.device).long()
    noisy = noise_scheduler.add_noise(clean_image, noise, timesteps)
    prediction = _prediction(unet, _stack(noisy, z_pre, m_pre, sdf), timesteps,
                             encoder_hidden_states.to(device=clean_image.device), noise.shape)
    image_mse = F.mse_loss(prediction.float(), noise.float(), reduction="mean")
    loss = .5 * image_mse
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Image-only diffusion loss is not finite")
    return {"loss": loss, "image_mse": image_mse.detach()}


@torch.no_grad()
def sample_image_only(unet, scheduler, *, source, z_pre, m_pre, sdf, noise, edit_region,
                      embeddings_cond, embeddings_uncond, start_timestep=501,
                      num_inference_steps=50, guidance_scale=7.5, batch_size=2):
    """Image-only sequence DDIM: one scheduler step per timestep, 2B CFG rows.

    source/noise have [L,4,h,w]; edit_region is boolean [L,1,h,w]. z_pre sets
    the device and conditional embeddings set the latent dtype, matching the
    historical sampler. Only noisy image latents are scaled; clean PRE/SDF
    conditions are concatenated afterward. No mask half-batch is constructed.
    """
    assert_image_only(unet)
    length, height, width = _conditions(z_pre, m_pre, sdf)
    for name, value in (("source", source), ("noise", noise)):
        _float4(name, value, 4, length, (height, width))
    if (not torch.is_tensor(edit_region) or edit_region.dtype != torch.bool
            or tuple(edit_region.shape) != (length, 1, height, width)):
        raise ValueError("edit_region must be boolean [L,1,h,w] on the latent grid")
    for name, value in (("embeddings_cond", embeddings_cond), ("embeddings_uncond", embeddings_uncond)):
        _embedding(name, value, length)
    if embeddings_cond.shape != embeddings_uncond.shape:
        raise ValueError("Conditional/unconditional embeddings must have identical shapes")
    if isinstance(batch_size, bool) or isinstance(num_inference_steps, bool):
        raise TypeError("Batch size and inference-step count must be positive integers")
    batch_size, num_inference_steps = operator.index(batch_size), operator.index(num_inference_steps)
    if batch_size < 1 or num_inference_steps < 1 or not math.isfinite(guidance_scale):
        raise ValueError("Batch/step counts must be positive and guidance must be finite")
    if not isinstance(scheduler, DDIMScheduler) or scheduler_mismatches(scheduler):
        raise ValueError("Image-only editing requires the frozen DDIM scheduler configuration")
    device, dtype = z_pre.device, embeddings_cond.dtype
    source, noise = [value.to(device=device, dtype=dtype) for value in (source, noise)]
    z_pre, m_pre, sdf = [value.to(device=device, dtype=dtype) for value in (z_pre, m_pre, sdf)]
    conditional, unconditional = [value.to(device=device, dtype=dtype)
                                  for value in (embeddings_cond, embeddings_uncond)]
    region = edit_region.to(device=device)
    if start_timestep is not None:
        if isinstance(start_timestep, bool):
            raise TypeError("start_timestep must be an integer scheduler timestep or None")
        start_timestep = operator.index(start_timestep)
    scheduler.set_timesteps(num_inference_steps, device=device)
    offset = _start_index(scheduler.timesteps, start_timestep)
    timesteps = scheduler.timesteps[offset:]
    latents = (noise * scheduler.init_noise_sigma if start_timestep is None
               else _noised(scheduler, source, noise, timesteps[0]))
    step_kwargs = _extra_step_kwargs(scheduler, None)
    chunks = [slice(start, min(start + batch_size, length)) for start in range(0, length, batch_size)]
    for timestep in timesteps:
        latents = torch.where(region, latents, _noised(scheduler, source, noise, timestep))
        predictions = []
        for rows in chunks:
            current = latents[rows]
            cfg_noisy = scheduler.scale_model_input(torch.cat([current, current]), timestep)
            inputs = _stack(cfg_noisy, *(torch.cat([value[rows], value[rows]])
                                         for value in (z_pre, m_pre, sdf)))
            states = torch.cat([conditional[rows], unconditional[rows]])
            predicted = _prediction(unet, inputs, timestep, states, cfg_noisy.shape)
            cond, uncond = predicted.chunk(2)
            predictions.append(uncond + guidance_scale * (cond - uncond))
        epsilon = torch.cat(predictions)
        latents = scheduler.step(epsilon, timestep, latents, **step_kwargs, return_dict=False)[0]
        if not bool(torch.isfinite(latents).all()):
            raise FloatingPointError(f"Image-only sampling produced non-finite latents at {int(timestep)}")
    latents = torch.where(region, latents, source)
    outside = ~region.expand_as(latents)
    outside_max = float((latents-source).abs()[outside].max()) if bool(outside.any()) else 0.0
    metadata = {"image_only": True, "mask_stream": False, "cfg_row_order": ["image_cond", "image_uncond"],
                "sequence_length": length, "batch_size": batch_size, "start_timestep": start_timestep,
                "configured_inference_steps": num_inference_steps, "schedule_prefix_skipped": offset,
                "actual_denoising_steps": len(timesteps), "timesteps": [int(t) for t in timesteps],
                "guidance_scale": float(guidance_scale), "same_noise_source_anchoring": True,
                "z_tv": False, "outside_region_max_abs": outside_max}
    return latents, metadata
