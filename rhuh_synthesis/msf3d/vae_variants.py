"""EXP-2026-030 VAE variants (card ``experiments/registry/EXP-2026-030.md`` §3.1): the fixed 3D initialisations of
the SD 1.5 AutoencoderKL and the 2D slice-wise control. CPU or GPU; no download, no data.

Variants (texts in ``RULES`` are the config's ``variants`` block verbatim; a test compares them):

- ``B3D``: ``weights.transfer_vae`` unchanged (the r1 rule: every 3^3 kernel = three copies of W2 / 3); the state is
  the very dict that function returns (byte-identical by construction).
- ``C1``: B3D, except every stride-1 3^3 Conv3d weight becomes zeros with the middle Z plane (``weight[:, :, 1]``)
  exactly W2 (the 2D kernel, not W2 / 3). The three stride-2 downsamplers keep W2 / 3.
- ``C2``: C1, and the three stride-2 downsamplers (``encoder.down_blocks.{0,1,2}.downsamplers.0.conv``) also middle
  plane only (a diagnostic of the sampling, never a diffusion candidate).
- ``D2D``: the source 2D ``AutoencoderKL`` on every axial slice (``SliceVae2D``), same 1 mm grid, no resize.

The encoder and the decoder follow the same rule (the upsampler convs are stride-1 3^3 kernels, so C1 changes them).
1^3 kernels (``conv_shortcut``, ``quant_conv``, ``post_quant_conv``), every bias, GroupNorm and the attention are the
B3D tensors. ``weights.inflate`` / ``_inflate_conv`` / ``transfer_unet`` are not touched: the middle-plane rule is
applied here, on a copy of the B3D dict. Before rewriting a kernel the B3D tensor is checked to be W2 / 3 on its three
planes (else ``WeightError``: the base would not be the r1 rule).

The conv table is built from the real modules (``named_modules``, every ``nn.Conv3d``; a meta model is enough), in the
state-dict order of the ``.weight`` keys (checked). Kinds: ``k3_s1`` (3^3, stride 1), ``k3_s2`` (3^3, stride 2),
``k1`` (1^3, stride 1); any other kernel, stride, dilation, grouping or string padding is refused.

Public API (contract names; optional extras are keyword-only):

- ``VARIANTS_3D``, ``RULES``, ``CHANGED_KINDS``, ``KINDS``, ``MIDDLE_PLANE``.
- ``conv_table(vae) -> list[dict]``: per conv ``name``, ``kernel``, ``stride``, ``padding``, ``kind``; extra fields
  ``weight`` (state key), ``bias`` (bool), ``in_channels``, ``out_channels``, ``parent`` (class of the owning module)
  and ``explicit_pad`` (the downsampler's (0, 1) zero pad on Z, Y, X, else None).
- ``table_sha256(table)``: SHA-256 of the canonical JSON of a table.
- ``variant_state(state2d, variant, **vae_kwargs) -> OrderedDict``.
- ``variant_record(variant, state3d, table, *, rule=None, base_state=None) -> dict``: ``variant``, ``rule``,
  ``table_sha256``, ``state_sha256``, ``counts``, ``changed_tensors`` (the weight keys the rule rewrites, table order);
  extras ``version``, ``status``, ``middle_plane``, ``changed_kinds``, ``structure_check`` (the state itself is checked:
  rewritten kernels have exact-zero outer planes, the others three equal planes; a violation raises ``WeightError``),
  ``conv_table``; with ``base_state`` (the B3D dict) also ``measured_changed_tensors`` (bitwise differences) and
  ``measured_matches_rule``. ``rule`` (e.g. the config text) must equal ``RULES[variant]`` when given.
- ``SliceVae2D(vae2d, *, slice_batch=8)``: ``round_trip(x)`` and ``record()`` (``status`` "2d_slicewise",
  ``slice_batch``; extras ``variant``, ``rule``, ``factor``, ``state_sha256_2d``).
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict

import torch
from torch import nn

from . import weights as WT
from .vae import AutoencoderKL3D, VaeDownsample3D

VARIANT_VERSION = "exp030-vae-variants-v1"
VARIANTS_3D = ("B3D", "C1", "C2")
KINDS = ("k3_s1", "k3_s2", "k1")
MIDDLE_PLANE = 1
CHANGED_KINDS = {"B3D": (), "C1": ("k3_s1",), "C2": ("k3_s1", "k3_s2")}
D2D_STATUS = "2d_slicewise"
RULES = {
    "B3D": "r1 rule: every 3^3 kernel = three copies of W2/3 (weights.transfer_vae unchanged)",
    "C1": ("B3D, except every stride-1 3^3 kernel puts W2 on the middle Z plane, the other two planes 0; the three "
           "stride-2 downsamplers keep W2/3"),
    "C2": ("C1, and the three stride-2 downsamplers also put W2 on the middle Z plane (diagnostic of the sampling "
           "only)"),
    "D2D": "the source 2D AutoencoderKL on every axial slice at 1 mm, no resize, slices stacked on the same axis",
}

_KIND_OF = {((3, 3, 3), (1, 1, 1)): "k3_s1", ((3, 3, 3), (2, 2, 2)): "k3_s2", ((1, 1, 1), (1, 1, 1)): "k1"}
_INT_VIEW = {torch.float64: torch.int64, torch.float32: torch.int32, torch.float16: torch.int16,
             torch.bfloat16: torch.int16}


def _check_variant(variant):
    if variant not in VARIANTS_3D:
        raise ValueError(f"Unknown 3D VAE variant {variant!r}; known: {list(VARIANTS_3D)} (D2D is SliceVae2D)")
    return variant


# ------------------------------------------------------------------------------------------------ table ----
def conv_table(vae):
    """Every ``nn.Conv3d`` of an AutoencoderKL3D (meta or real), in state-dict order (module docstring)."""
    if not isinstance(vae, nn.Module):
        raise TypeError(f"conv_table needs an nn.Module, got {type(vae).__name__}")
    modules = dict(vae.named_modules())
    rows = []
    for name, module in vae.named_modules():
        if not isinstance(module, nn.Conv3d):
            continue
        kernel = tuple(int(v) for v in module.kernel_size)
        stride = tuple(int(v) for v in module.stride)
        if isinstance(module.padding, str) or tuple(module.dilation) != (1, 1, 1) or module.groups != 1:
            raise WT.WeightError(f"{name}: only numeric padding, dilation 1 and groups 1 have a variant rule")
        kind = _KIND_OF.get((kernel, stride))
        if kind is None:
            raise WT.WeightError(f"{name}: kernel {kernel} stride {stride} has no variant rule (only 3^3 s1/s2, 1^3)")
        parent = modules[name.rsplit(".", 1)[0]] if "." in name else vae
        rows.append({"name": name, "kernel": list(kernel), "stride": list(stride),
                     "padding": [int(v) for v in module.padding], "kind": kind, "weight": f"{name}.weight",
                     "bias": module.bias is not None, "in_channels": int(module.in_channels),
                     "out_channels": int(module.out_channels), "parent": type(parent).__name__,
                     "explicit_pad": ([list(p) for p in VaeDownsample3D.PADS] if isinstance(parent, VaeDownsample3D)
                                      else None)})
    if not rows:
        raise WT.WeightError("The module holds no Conv3d")
    wanted = {row["weight"] for row in rows}
    order = [key for key in vae.state_dict() if key in wanted]
    if order != [row["weight"] for row in rows]:
        raise WT.WeightError("The Conv3d modules are not in state-dict order")
    return rows


def table_sha256(table):
    """SHA-256 of the canonical JSON (sorted keys, compact) of a conv table."""
    text = json.dumps(table, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _counts(table):
    return {kind: sum(row["kind"] == kind for row in table) for kind in KINDS}


def _changed(table, variant):
    kinds = CHANGED_KINDS[_check_variant(variant)]
    return [row["weight"] for row in table if row["kind"] in kinds]


# ------------------------------------------------------------------------------------------------ states ----
def _check_b3d_kernel(key, w2, w3):
    if not torch.is_tensor(w2) or w2.ndim != 4 or tuple(w2.shape[2:]) != (3, 3):
        raise WT.WeightError(f"{key}: the 2D source is not a 3x3 Conv2d kernel")
    if tuple(w3.shape) != (*w2.shape[:2], 3, 3, 3):
        raise WT.WeightError(f"{key}: B3D shape {tuple(w3.shape)} does not inflate {tuple(w2.shape)}")
    third = w2 / 3
    if not all(torch.equal(w3[:, :, k], third) for k in range(3)):
        raise WT.WeightError(f"{key}: the B3D kernel is not W2 / 3 on its three Z planes (not the r1 rule)")


def variant_state(state2d, variant, **vae_kwargs):
    """The AutoencoderKL3D state dict of a 3D variant (module docstring) from the diffusers AutoencoderKL one."""
    _check_variant(variant)
    base = WT.transfer_vae(state2d, **vae_kwargs)
    if variant == "B3D":
        return base
    with torch.device("meta"):
        target = AutoencoderKL3D(**vae_kwargs)
    out = OrderedDict(base)
    for key in _changed(conv_table(target), variant):
        w2, w3 = state2d[key], base[key]
        _check_b3d_kernel(key, w2, w3)
        middle = torch.zeros_like(w3)
        middle[:, :, MIDDLE_PLANE] = w2
        out[key] = middle
    return out


def _bits_zero(t):
    t = t.detach().contiguous()
    return bool((t.view(_INT_VIEW[t.dtype]) == 0).all()) if t.dtype in _INT_VIEW else bool((t == 0).all())


def _structure(variant, state3d, table):
    """Rewritten kernels: planes 0 and 2 are +0 bitwise; other 3^3 kernels: three equal planes (B3D)."""
    changed = set(_changed(table, variant))
    violations = []
    for row in table:
        if row["kind"] == "k1":
            continue
        w = state3d[row["weight"]].detach()
        if row["weight"] in changed:
            ok = _bits_zero(w[:, :, 0]) and _bits_zero(w[:, :, 2])
        else:
            ok = torch.equal(w[:, :, 0], w[:, :, 1]) and torch.equal(w[:, :, 1], w[:, :, 2])
        if not ok:
            violations.append(row["weight"])
    return {"pass": not violations, "violations": violations,
            "rule": "rewritten kernels: Z planes 0 and 2 exact +0; other 3^3 kernels: three equal Z planes"}


def variant_record(variant, state3d, table, *, rule=None, base_state=None):
    """The record of one 3D variant's state (module docstring); refuses a state that breaks its own rule."""
    _check_variant(variant)
    if rule is not None and rule != RULES[variant]:
        raise WT.WeightError(f"{variant}: the given rule text differs from the implemented rule")
    missing = [row["weight"] for row in table if row["weight"] not in state3d]
    if missing:
        raise WT.WeightError(f"{variant}: the state lacks conv weights of the table (e.g. {missing[:3]})")
    structure = _structure(variant, state3d, table)
    if not structure["pass"]:
        raise WT.WeightError(f"{variant}: kernels break the variant rule (e.g. {structure['violations'][:3]})")
    changed = _changed(table, variant)
    record = {"variant": variant, "version": VARIANT_VERSION, "rule": RULES[variant], "status": WT.VAE_STATUS,
              "table_sha256": table_sha256(table), "state_sha256": WT.state_sha256(state3d),
              "counts": _counts(table), "changed_kinds": list(CHANGED_KINDS[variant]), "changed_tensors": changed,
              "middle_plane": MIDDLE_PLANE, "structure_check": structure, "conv_table": table}
    if base_state is not None:
        if set(base_state) != set(state3d):
            raise WT.WeightError(f"{variant}: the base state has other keys")
        measured = [key for key in state3d if not torch.equal(state3d[key], base_state[key])]
        record["measured_changed_tensors"] = measured
        record["measured_matches_rule"] = measured == changed
    return record


# ---------------------------------------------------------------------------------------------------- D2D ----
class SliceVae2D:
    """The D2D control: a diffusers ``AutoencoderKL`` (2D) applied to every axial slice of a ``[3, Z, Y, X]`` volume.

    ``round_trip(x)``: ``x`` float torch (or numpy) ``[3, Z, Y, X]`` in [-1, 1]; the Z slices go as a batch
    ``[b, 3, Y, X]`` (``slice_batch`` at a time) to the VAE's device and dtype, ``encode`` -> posterior mean (no
    sampling, no scale) -> ``decode``; returns the raw, unclipped output as a CPU float32 torch tensor
    ``[3, Z, Y, X]`` (same resolution, no resize, slices back on the same axis). ``no_grad``; the wrapped module is put
    in eval mode. A non-finite output raises ``FloatingPointError``."""

    def __init__(self, vae2d, *, slice_batch=8):
        if not (isinstance(vae2d, nn.Module) and hasattr(vae2d, "encode") and hasattr(vae2d, "decode")):
            raise TypeError("SliceVae2D wraps a diffusers AutoencoderKL (2D)")
        slice_batch = int(slice_batch)
        if slice_batch < 1:
            raise ValueError(f"slice_batch must be >= 1, got {slice_batch}")
        self.vae = vae2d.eval()
        self.slice_batch = slice_batch
        widths = getattr(getattr(vae2d, "config", None), "block_out_channels", None)
        self.factor = 2 ** (len(widths) - 1) if widths else 8
        self._state_sha256 = None

    def _param(self):
        return next(self.vae.parameters())

    @torch.no_grad()
    def round_trip(self, x):
        x = torch.as_tensor(x)
        if x.ndim != 4 or int(x.shape[0]) != 3 or not x.is_floating_point():
            raise ValueError(f"D2D input must be a float [3, Z, Y, X] volume, got {tuple(x.shape)} {x.dtype}")
        if not torch.isfinite(x).all():
            raise ValueError("D2D input must be finite")
        _, depth, height, width = (int(s) for s in x.shape)
        if height % self.factor or width % self.factor:
            raise ValueError(f"Y, X = {height}, {width} must be multiples of {self.factor} (no resize)")
        param = self._param()
        out = torch.empty((3, depth, height, width), dtype=torch.float32)
        for z0 in range(0, depth, self.slice_batch):
            z1 = min(depth, z0 + self.slice_batch)
            batch = x[:, z0:z1].permute(1, 0, 2, 3).contiguous().to(device=param.device, dtype=param.dtype)
            mean = self.vae.encode(batch).latent_dist.mean
            decoded = self.vae.decode(mean).sample
            if tuple(decoded.shape) != tuple(batch.shape):
                raise ValueError(f"D2D decoded {tuple(decoded.shape)} for input {tuple(batch.shape)}")
            out[:, z0:z1] = decoded.permute(1, 0, 2, 3).float().cpu()
        if not torch.isfinite(out).all():
            raise FloatingPointError("D2D: non-finite decoder output")
        return out

    def record(self):
        if self._state_sha256 is None:
            self._state_sha256 = WT.state_sha256(self.vae.state_dict())
        return {"status": D2D_STATUS, "slice_batch": self.slice_batch, "variant": "D2D", "rule": RULES["D2D"],
                "version": VARIANT_VERSION, "factor": self.factor, "state_sha256_2d": self._state_sha256,
                "posterior": "mean", "scale_applied": False, "resize": None, "axis": "Z (axial slices as batch)"}
