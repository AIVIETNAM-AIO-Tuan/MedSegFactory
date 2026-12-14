"""EXP-2026-029: MedSegFactory 3D (card ``experiments/registry/EXP-2026-029.md``, spec ``docs/msf3d/architecture.json``).

A full 3D adaptation of the MSF pipeline: one shared AutoencoderKL3D, frozen CLIP text, one UNet3D for both streams with
16 global joint cross-attention (JCA) sites, DDPM training on epsilon, DDIM sampling with classifier-free guidance.
Isolated from the earlier K1 runners. Nothing in this package prints or stores a patient ID.
"""
