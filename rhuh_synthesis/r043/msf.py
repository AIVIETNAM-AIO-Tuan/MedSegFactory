"""EXP-2026-043 R1 · the MSF 2D UNet with HYBRID16 joint cross-attention (card §3.1-§3.2, runtime §3.3).

What this module does, and only this:

* ``load_msf_unet``: the MSF author checkpoint ``checkpoint-300.pth`` loaded strictly into the vendored
  ``StableDiffusion.Our_UNet.UNet2DConditionModel`` built from the SD 1.5 ``unet/config.json`` at the pinned revision
  (814 tensors, 128 ``attn3`` tensors, 946,266,244 parameters). Colab only; tests build tiny configs.
* ``expand_input``: ``conv_in`` 4 -> 34 with the pin's ``rhuh_synthesis.model.expand_conv_in`` (first four input
  columns and the bias unchanged, the 30 new columns exactly zero): 946,352,644 parameters for the real config.
* ``Hybrid16``: SDPA processors on the 16 JCA sites (``attn3``) and on every self (``attn1``) and text (``attn2``)
  attention, and a row-trimming forward on the 16 ``Transformer2DModel`` blocks. No attention probabilities are kept
  (the original ``DualAttnProcessor`` stores ``mask_attn_map`` / ``img_attn_map``; it is never used for training).
* ``run``: one UNet call on ``[2N, C, Y, X]`` rows (all N image rows first, then the N label rows; pair i is rows i and
  N + i) with the true latent height Y (64 or 86); Y is padded at the high side to a multiple of 8 and the output is
  cropped back to Y.
* ``equivalence_check``: the source check of card §3.1 (same attention receptive field on both sides).
* ``enable_checkpointing``: non-reentrant activation checkpointing of the vendored code.

JCA math (``StableDiffusion/Our_Attention.py`` ``DualAttnProcessor.__call__``, kept exactly; only the kernel is SDPA):
``TI = attend(Q = to_q(label rows), K = to_k(image rows), V = to_v(image rows))``;
``TM = attend(Q = to_q_mask(TI, before to_out), K = to_k_mask(label rows), V = to_v_mask(label rows))``;
output rows ``cat[TI, TM]`` -> ``to_out[0]`` -> ``to_out[1]``, then ``residual_connection`` and
``rescale_output_factor`` as in the original. Heads, head split and ``attn.scale`` (dim_head ** -0.5) are the
original's. ``Our_AttnBlock.BasicTransformerBlock.forward`` then adds it to ``norm3`` output:
``N' = attn3(N) + N``; ``H_out = H + FF(N')``. This module does not change the block.

HYBRID16 (card §3.2): D0/D1/D2/MID/U1/U2/U3 hold 2/2/2/1/3/3/3 JCA. The 10 sites of D0, D1, U2 and U3 are LOCAL:
non-overlapping 8 x 8-token windows at the site's own level, no wrap, the EXP034 partition rule (``intervals``):
with shift 0 the windows are [0, 8), [8, 16), ...; with shift 4 they are [0, 4), [4, 12), ...; the last window ends at
the edge (edge windows are smaller). The 6 sites of D2, MID and U1 are GLOBAL (the whole slice at their level).
Self-attention stays whole-slice and the text cross-attention stays per row (the original ``AttnProcessor2_0``).

INTERPRETATION (lead's reading of "dịch 0/4 xen kẽ theo thứ tự site local", recorded, not a measured fact): the
shift alternates 0, 4, 0, 4, ... over the 10 local sites in forward order as ONE counter (D0.0 0, D0.1 4, D1.0 0,
D1.1 4, U2.0 0, U2.1 4, U2.2 0, U3.0 4, U3.1 0, U3.2 4). EXP034 (3D) restarted the alternation at every stage, which
would give U3 0/4/0 instead. ``SHIFT_RULE`` names the rule used.

Padding (card §3.1: "Chỉ UNet pad phía cao Y đến 88 rồi bỏ trước loss và cập nhật"): the zero rows added by ``run``
reach the convolutions and ResNet GroupNorms (inherent to padding). Every ``Transformer2DModel`` runs only on its
valid rows (level l: ceil(Y / 2**l) of the padded rows; a partly covered coarse row stays valid), so its GroupNorm
statistics, self, text and JCA attention never see a padded token, and its padded rows pass through unchanged
(the residual identity, as hybrid034 ``_ValidTransformer``). No window ever contains a padded token, so no key mask is
needed and nothing can be NaN from an empty softmax.

Switches (card §5.1 diagnostics): ``bypass`` zeroes the attn3 output of all 16 sites AFTER the ``to_out`` projection,
before the block adds it (``dual_attention`` stays on; the input is never returned as the message). ``local_off``
zeroes the 10 local sites only and ``global_off`` the 6 global ones. The switch state and the row grid travel with
each call (``cross_attention_kwargs["r043"]``), so a non-reentrant checkpoint recomputes exactly the forward it saved.
"""
from __future__ import annotations

import contextlib
import functools
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

KEY = "r043"  # the cross_attention_kwargs entry that carries one call's grid, mode and switches
WINDOW = 8  # tokens per window side at the site's own level (card §3.2)
SHIFT = 4  # = WINDOW // 2
SHIFT_RULE = "one 0/4 alternation over the 10 local sites in forward order (lead's interpretation)"
LATENT_MULTIPLE = 8  # three 2x downsamplings: padded Y and X must divide by 8
CHANNELS = 34  # conv_in width of R1 (card §3.2 table)
MSF_TENSORS = 814
MSF_ATTN3_TENSORS = 128
MSF_PARAMETERS = 946_266_244
R1_PARAMETERS = 946_352_644  # MSF_PARAMETERS + 30 x 320 x 3 x 3
MODES = ("hybrid", "global")
SWITCHES = ("bypass", "local_off", "global_off")

# (stage, module prefix, level, transformers, kind) in forward order: D0, D1, D2, MID, U1, U2, U3
_STAGES = (("D0", "down_blocks.0", 0, 2, "local"), ("D1", "down_blocks.1", 1, 2, "local"),
           ("D2", "down_blocks.2", 2, 2, "global"), ("MID", "mid_block", 3, 1, "global"),
           ("U1", "up_blocks.1", 2, 3, "global"), ("U2", "up_blocks.2", 1, 3, "local"),
           ("U3", "up_blocks.3", 0, 3, "local"))


class MSFError(ValueError):
    """A load, layout or call that would not reproduce the locked MSF source exactly."""


def _require(test, message):
    if not test:
        raise MSFError(message)


@dataclass(frozen=True)
class Site:
    index: int  # 0..15 in forward order
    stage: str  # D0, D1, D2, MID, U1, U2, U3
    transformer: str  # module path of the Transformer2DModel, e.g. "down_blocks.0.attentions.0"
    path: str  # module path of the JCA Attention, e.g. "down_blocks.0.attentions.0.transformer_blocks.0.attn3"
    kind: str  # "local" or "global"
    level: int  # 0..3 (latent / 2**level)
    shift: int  # 0 or 4 for local sites; 0 for global sites


def _sites():
    out, local = [], 0
    for stage, prefix, level, count, kind in _STAGES:
        for i in range(count):
            shift = 0
            if kind == "local":
                shift = SHIFT if local % 2 else 0
                local += 1
            transformer = f"{prefix}.attentions.{i}"
            out.append(Site(len(out), stage, transformer, f"{transformer}.transformer_blocks.0.attn3", kind, level,
                            shift))
    return tuple(out)


SITES = _sites()


@dataclass(frozen=True)
class Rows:
    """The latent row grid of one call at level 0: ``valid`` true rows (64 or 86), ``padded`` rows after the high-side
    pad (a multiple of 8) and ``width`` columns (a multiple of 8)."""

    valid: int
    padded: int
    width: int

    def __post_init__(self):
        _require(all(type(v) is int for v in (self.valid, self.padded, self.width)), "Rows takes integers")
        _require(self.padded % LATENT_MULTIPLE == 0 and self.width % LATENT_MULTIPLE == 0 and self.width > 0,
                 f"padded rows {self.padded} and width {self.width} must be positive multiples of {LATENT_MULTIPLE}")
        _require(0 < self.valid <= self.padded and self.padded - self.valid < LATENT_MULTIPLE,
                 f"{self.valid} valid rows do not fit {self.padded} padded rows")

    def at(self, level):
        """``(valid, padded, width)`` at ``level``: a partly covered coarse row stays valid (ceil)."""
        f = 2 ** int(level)
        return (self.valid + f - 1) // f, self.padded // f, self.width // f


@dataclass(frozen=True)
class Call:
    """What one UNet call needs below the UNet: its row grid, the attention mode and the zeroed sites."""

    rows: Rows
    mode: str
    off: frozenset

    def __post_init__(self):
        _require(self.mode in MODES, f"mode must be one of {MODES}")
        _require(isinstance(self.off, frozenset) and all(0 <= i < len(SITES) for i in self.off),
                 "off must be a frozenset of site indices")


# ------------------------------------------------------------------------------------------- windows ----

def intervals(length, window=WINDOW, shift=0):
    """Non-cyclic partition of ``range(length)`` (EXP034 ``_intervals`` with an explicit shift): with shift 0 the
    windows are [0, w), [w, 2w), ...; with shift s > 0 the first is [0, s), then [s, s + w), ...; the last window ends
    at ``length`` (no wrap). A length not above ``window`` is a single window."""
    length, window, shift = int(length), int(window), int(shift)
    _require(length > 0 and window > 0 and 0 <= shift < window, "invalid window partition request")
    if length <= window:
        return ((0, length),)
    starts = ([0] if shift else []) + list(range(shift, length, window))
    return tuple(zip(starts, [*starts[1:], length], strict=True))


@functools.lru_cache(maxsize=64)
def window_plan(height, width, window=WINDOW, shift=0):
    """``(order, inverse, groups)`` of one local site on a ``height x width`` token grid (row-major tokens):
    ``order`` lists the tokens window after window, windows of equal size together (ascending size), ``inverse`` puts
    them back and ``groups`` is ``((tokens per window, number of windows), ...)`` in that order. CPU int64 tensors,
    created outside inference mode so a plan first built in a no-grad sampler is still valid in training."""
    with torch.inference_mode(False):
        index = np.arange(int(height) * int(width), dtype=np.int64).reshape(int(height), int(width))
        by_size = defaultdict(list)
        for y0, y1 in intervals(height, window, shift):
            for x0, x1 in intervals(width, window, shift):
                patch = index[y0:y1, x0:x1].reshape(-1)
                by_size[patch.size].append(patch)
        order, groups = [], []
        for size in sorted(by_size):
            order.extend(by_size[size])
            groups.append((int(size), len(by_size[size])))
        order = np.concatenate(order)
        inverse = np.empty_like(order)
        inverse[order] = np.arange(order.size, dtype=np.int64)
        return torch.from_numpy(order), torch.from_numpy(inverse), tuple(groups)


@functools.lru_cache(maxsize=128)
def _device_plan(height, width, window, shift, device):
    order, inverse, groups = window_plan(height, width, window, shift)
    with torch.inference_mode(False):
        return order.to(device), inverse.to(device), groups


# ----------------------------------------------------------------------------------------- attention ----

def _attend(q, k, v, heads, scale, groups, upcast):
    """SDPA over windows: ``q, k, v`` are ``[rows, tokens, heads * d]`` in window order; one call per window size."""
    rows, tokens, inner = q.shape
    _require(inner % heads == 0 and sum(s * c for s, c in groups) == tokens, "token groups do not cover the rows")
    d = inner // heads
    out, start = [], 0
    for size, count in groups:
        stop = start + size * count

        def split(x, start=start, stop=stop, size=size, count=count):
            return x[:, start:stop].reshape(rows * count, size, heads, d).transpose(1, 2)

        qs, ks, vs = split(q), split(k), split(v)
        if upcast:
            qs, ks, vs = qs.float(), ks.float(), vs.float()
        y = F.scaled_dot_product_attention(qs, ks, vs, dropout_p=0.0, is_causal=False, scale=scale)
        out.append(y.to(q.dtype).transpose(1, 2).reshape(rows, count * size, inner))
        start = stop
    return out[0] if len(out) == 1 else torch.cat(out, dim=1)


def joint_attention(attn, hidden_states, plan=None):
    """The JCA message of ``attn`` (an MSF ``Attention`` with ``to_q_mask`` etc.) on ``[2N, S, C]`` rows, after
    ``to_out``; ``plan`` (``window_plan`` on the device) limits both attentions to windows, None = whole slice."""
    _require(hidden_states.ndim == 3 and hidden_states.shape[0] % 2 == 0 and hidden_states.shape[0] > 0,
             "JCA takes [2N, tokens, channels] rows: N image rows, then N label rows")
    img, msk = hidden_states.chunk(2, dim=0)
    if plan is None:
        groups = ((hidden_states.shape[1], 1),)
    else:
        order, inverse, groups = plan
        img, msk = img.index_select(1, order), msk.index_select(1, order)
    upcast = bool(attn.upcast_attention or attn.upcast_softmax)
    ti = _attend(attn.to_q(msk), attn.to_k(img), attn.to_v(img), attn.heads, attn.scale, groups, upcast)
    tm = _attend(attn.to_q_mask(ti), attn.to_k_mask(msk), attn.to_v_mask(msk), attn.heads, attn.scale, groups,
                 upcast)
    out = attn.to_out[1](attn.to_out[0](torch.cat([ti, tm], dim=0)))
    return out if plan is None else out.index_select(1, inverse)


class JointProcessor:
    """SDPA JCA processor of one site (no stored attention maps)."""

    def __init__(self, site, window=WINDOW):
        self.site, self.window = site, int(window)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, r043=None):
        site = self.site
        _require(encoder_hidden_states is None, f"{site.path}: JCA takes no encoder states")
        _require(attention_mask is None, f"{site.path}: attention masks are not supported (MSF passes None)")
        _require(attn.spatial_norm is None and attn.group_norm is None, f"{site.path}: unexpected attention norms")
        _require(hidden_states.ndim == 3, f"{site.path}: expected [rows, tokens, channels]")
        _require(r043 is None or isinstance(r043, Call), f"{site.path}: {KEY} must be a Call")
        residual = hidden_states
        if r043 is not None and site.index in r043.off:
            out = torch.zeros_like(hidden_states)  # the projected message, zeroed before the block's residual
        else:
            plan = None
            if site.kind == "local" and (r043 is None or r043.mode == "hybrid"):
                _require(r043 is not None, f"{site.path}: a local JCA site needs the row grid; call r043.msf.run")
                valid, _, width = r043.rows.at(site.level)
                _require(hidden_states.shape[1] == valid * width,
                         f"{site.path}: {hidden_states.shape[1]} tokens, expected {valid} x {width} at level "
                         f"{site.level}")
                plan = _device_plan(valid, width, self.window, site.shift, hidden_states.device)
            out = joint_attention(attn, hidden_states, plan)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


# ----------------------------------------------------------------------------- vendored classes (lazy) ----

@functools.lru_cache(maxsize=1)
def _pin():
    from StableDiffusion import Our_Attention as OA
    from StableDiffusion import Our_Transformer as OT
    from StableDiffusion import Our_UNet as OU

    return OA, OT, OU


@functools.lru_cache(maxsize=1)
def _text_processor_class():
    base = _pin()[0].AttnProcessor2_0

    class TextSDPA(base):
        """The vendored ``AttnProcessor2_0`` (self and text attention, SDPA, no maps), unchanged math; it only
        accepts the per-call ``r043`` entry so ``Attention.forward`` passes it on without a warning."""

        def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None,
                     r043=None):
            return super().__call__(attn, hidden_states, encoder_hidden_states=encoder_hidden_states,
                                    attention_mask=attention_mask, temb=temb)

    return TextSDPA


@functools.lru_cache(maxsize=1)
def _valid_transformer_class():
    _, OT, _ = _pin()
    base, output = OT.Transformer2DModel, OT.Transformer2DModelOutput

    class ValidRowsTransformer(base):
        """The vendored ``Transformer2DModel`` run on the valid rows of its level only; padded rows pass through."""

        def forward(self, hidden_states, encoder_hidden_states=None, timestep=None, added_cond_kwargs=None,
                    class_labels=None, cross_attention_kwargs=None, attention_mask=None,
                    encoder_attention_mask=None, return_dict=True):
            call = (cross_attention_kwargs or {}).get(KEY)
            _require(call is None or isinstance(call, Call), f"{KEY} must be a Call")

            def inner(x):
                return super(ValidRowsTransformer, self).forward(
                    x, encoder_hidden_states=encoder_hidden_states, timestep=timestep,
                    added_cond_kwargs=added_cond_kwargs, class_labels=class_labels,
                    cross_attention_kwargs=cross_attention_kwargs, attention_mask=attention_mask,
                    encoder_attention_mask=encoder_attention_mask, return_dict=False)[0]

            if call is None:
                out = inner(hidden_states)
            else:
                valid, padded, width = call.rows.at(self._r043_level)
                _require(hidden_states.ndim == 4 and tuple(hidden_states.shape[-2:]) == (padded, width),
                         f"level {self._r043_level}: got {tuple(hidden_states.shape)}, expected rows {padded} x "
                         f"{width}")
                _require(attention_mask is None, "spatial attention masks are not supported with trimmed rows")
                if valid == padded:
                    out = inner(hidden_states)
                else:
                    kept = inner(hidden_states[:, :, :valid])
                    out = torch.cat([kept, hidden_states[:, :, valid:].to(kept.dtype)], dim=2)
            return output(sample=out) if return_dict else (out,)

    return ValidRowsTransformer


def _drop_maps(processor):
    for name in ("mask_attn_map", "img_attn_map"):
        if hasattr(processor, name):
            delattr(processor, name)


def resolve_sites(unet):
    """``[(Site, transformer module, attn3 module), ...]`` after checking the 16-site MSF layout of ``unet``."""
    OA, OT, _ = _pin()
    found = []
    for site in SITES:
        try:
            transformer = unet.get_submodule(site.transformer)
            attn = unet.get_submodule(site.path)
        except AttributeError as error:
            raise MSFError(f"{site.path} is missing: not the 16-site MSF UNet") from error
        _require(isinstance(transformer, OT.Transformer2DModel), f"{site.transformer} is not a Transformer2DModel")
        _require(len(transformer.transformer_blocks) == 1 and transformer.transformer_blocks[0].dual_attention,
                 f"{site.transformer}: expected one block with dual attention")
        _require(isinstance(attn, OA.Attention) and all(hasattr(attn, n) for n in ("to_q_mask", "to_k_mask",
                                                                                   "to_v_mask")),
                 f"{site.path} is not an MSF JCA attention")
        found.append((site, transformer, attn))
    all_transformers = [n for n, m in unet.named_modules() if isinstance(m, OT.Transformer2DModel)]
    _require(sorted(all_transformers) == sorted(s.transformer for s in SITES),
             f"expected exactly the 16 MSF transformers, found {len(all_transformers)}")
    jca = [n for n, m in unet.named_modules() if isinstance(m, OA.Attention) and hasattr(m, "to_q_mask")]
    _require(sorted(jca) == sorted(s.path for s in SITES), f"expected 16 JCA attentions, found {len(jca)}")
    return found


class Hybrid16:
    """Install HYBRID16 on one MSF UNet (in place; parameters and state-dict names unchanged)."""

    def __init__(self, unet, *, window=WINDOW):
        _require(getattr(unet, "_r043_hybrid", None) is None, "HYBRID16 is already installed on this UNet")
        _require(type(window) is int and window > SHIFT, "window must be an integer above the shift")
        self.unet, self.window = unet, window
        self.mode = "hybrid"
        self.bypass = self.local_off = self.global_off = False
        self._sites = resolve_sites(unet)
        self._originals = {}
        self.installed = False
        self.install()
        unet._r043_hybrid = self

    # -- processors ----------------------------------------------------------------------------------------
    def _attentions(self):
        OA = _pin()[0]
        jca = {s.path for s in SITES}
        return [(name, m, name in jca) for name, m in self.unet.named_modules() if isinstance(m, OA.Attention)]

    def install(self):
        """SDPA processors everywhere, row trimming on the 16 transformers. Idempotent."""
        if self.installed:
            return self
        text = _text_processor_class()
        by_path = {s.path: s for s in SITES}
        for name, attn, is_jca in self._attentions():
            original = attn.processor
            _drop_maps(original)
            self._originals.setdefault(name, original)
            attn.set_processor(JointProcessor(by_path[name], self.window) if is_jca else text())
        valid_class = _valid_transformer_class()
        for site, transformer, _ in self._sites:
            transformer._r043_level = site.level
            transformer.__class__ = valid_class
        self.installed = True
        return self

    def uninstall(self):
        """Back to the vendored processors (``DualAttnProcessor`` on attn3, without stale maps) and classes."""
        if not self.installed:
            return self
        _, OT, _ = _pin()
        for name, attn, _ in self._attentions():
            original = self._originals[name]
            _drop_maps(original)
            attn.set_processor(original)
        for _, transformer, _ in self._sites:
            transformer.__class__ = OT.Transformer2DModel
        self.installed = False
        return self

    # -- per-call state --------------------------------------------------------------------------------------
    def set_mode(self, mode):
        _require(mode in MODES, f"mode must be one of {MODES}")
        self.mode = mode
        return self

    def is_off(self, site):
        return self.bypass or (self.local_off and site.kind == "local") or (self.global_off and site.kind == "global")

    def call(self, rows):
        _require(self.installed, "HYBRID16 is not installed")
        return Call(rows=rows, mode=self.mode, off=frozenset(s.index for s in SITES if self.is_off(s)))

    @contextlib.contextmanager
    def switched(self, **flags):
        """Temporarily set ``bypass`` / ``local_off`` / ``global_off`` (diagnostics; restored on exit)."""
        _require(set(flags) <= set(SWITCHES), f"switches are {SWITCHES}")
        old = {k: getattr(self, k) for k in SWITCHES}
        try:
            for k, v in flags.items():
                setattr(self, k, bool(v))
            yield self
        finally:
            for k, v in old.items():
                setattr(self, k, v)

    @contextlib.contextmanager
    def mode_as(self, mode):
        old = self.mode
        try:
            yield self.set_mode(mode)
        finally:
            self.mode = old

    def record(self):
        return {"window": self.window, "shift": SHIFT, "shift_rule": SHIFT_RULE, "mode": self.mode,
                "switches": {k: bool(getattr(self, k)) for k in SWITCHES},
                "sites": [{"index": s.index, "stage": s.stage, "path": s.path, "kind": s.kind, "level": s.level,
                           "shift": s.shift} for s in SITES],
                "local": sum(s.kind == "local" for s in SITES), "global": sum(s.kind == "global" for s in SITES)}


def run(unet, hybrid, sample, timesteps, contexts):
    """ε for ``[2N, C, Y, X]`` rows (N image rows, then N label rows) with the true latent height Y; ``contexts`` is
    ``[2N, tokens, dim]`` in the same row order. Y is padded with zeros at the high side to a multiple of 8, every
    transformer sees its valid rows only, and the output is cropped back to ``[2N, out, Y, X]``."""
    _require(hybrid is not None and hybrid.unet is unet and hybrid.installed, "run needs the installed HYBRID16")
    _require(sample.ndim == 4 and sample.shape[0] > 0 and sample.shape[0] % 2 == 0,
             "sample must be [2N, C, Y, X] with N image rows then N label rows")
    _require(contexts.ndim == 3 and contexts.shape[0] == sample.shape[0], "one text context per row")
    rows, _, height, width = sample.shape
    _require(width % LATENT_MULTIPLE == 0, f"latent width {width} must be a multiple of {LATENT_MULTIPLE}")
    pad = (-height) % LATENT_MULTIPLE
    x = F.pad(sample, (0, 0, 0, pad)) if pad else sample
    call = hybrid.call(Rows(int(height), int(height + pad), int(width)))
    out = unet(x, timesteps, encoder_hidden_states=contexts, cross_attention_kwargs={KEY: call},
               return_dict=False)[0]
    _require(out.shape[0] == rows and out.shape[-2:] == x.shape[-2:], "UNet output grid differs from its input")
    return out[:, :, :height]


@torch.no_grad()
def equivalence_check(unet, sample, timesteps, contexts):
    """Card §3.1 source check: max |difference| between the vendored processors (``DualAttnProcessor`` on attn3,
    ``AttnProcessor2_0`` on attn1/attn2, no trimming) and this module's SDPA processors with all 16 JCA sites
    whole-slice, on the same weights and inputs. ``sample`` needs Y and X multiples of 8 (nothing to trim), so both
    sides have the same receptive field. The UNet is left exactly as it was (installed or not, same mode)."""
    _require(sample.shape[-2] % LATENT_MULTIPLE == 0 and sample.shape[-1] % LATENT_MULTIPLE == 0,
             "the source check takes an unpadded latent grid")
    hybrid = getattr(unet, "_r043_hybrid", None)
    fresh = hybrid is None
    if fresh:
        hybrid = Hybrid16(unet)
    was_installed, was_mode = hybrid.installed, hybrid.mode
    try:
        hybrid.uninstall()
        reference = unet(sample, timesteps, encoder_hidden_states=contexts, return_dict=False)[0]
        hybrid.install()
        with hybrid.mode_as("global"), hybrid.switched(bypass=False, local_off=False, global_off=False):
            ours = run(unet, hybrid, sample, timesteps, contexts)
    finally:
        for name, attn, _ in hybrid._attentions():
            _drop_maps(attn.processor)
            _drop_maps(hybrid._originals.get(name))
        if fresh:
            hybrid.uninstall()
            del unet._r043_hybrid
        elif was_installed:
            hybrid.install()
        else:
            hybrid.uninstall()
        hybrid.mode = was_mode
    _require(reference.shape == ours.shape, "the two forward passes returned different shapes")
    return float((ours.float() - reference.float()).abs().max())


# ----------------------------------------------------------------------------------------- the model ----

def count_report(unet):
    """Tensors of the state dict, its ``.attn3.`` tensors and the parameter count."""
    state = unet.state_dict()
    return {"tensors": len(state), "attn3_tensors": sum(".attn3." in k for k in state),
            "parameters": int(sum(p.numel() for p in unet.parameters()))}


def build_unet(config):
    """``Our_UNet.UNet2DConditionModel.from_config(config)`` (random init; load weights strictly afterwards)."""
    return _pin()[2].UNet2DConditionModel.from_config(dict(config))


def load_msf_unet(hf_dir, device="cpu", *, expected_sha256, licence_required=True):
    """Colab only (network): the MSF author checkpoint and the SD 1.5 UNet config at the pinned revision, without
    credentials; the checkpoint SHA-256 must equal ``expected_sha256`` (EXP037 ``science.parent.msf_sha256``, which
    must also equal the pin's ``msf3d.weights.MSF_SHA256``); strict load into the vendored UNet; 814 tensors, 128
    attn3 tensors and 946,266,244 parameters. Licences are recorded; a missing one stops (BLOCKED_WEIGHTS, the EXP029
    source policy). Returns ``(unet on device, FP32, eval mode, record)``. Never called by CPU tests."""
    from huggingface_hub import hf_hub_download

    from ..msf3d import weights as WT

    _require(isinstance(expected_sha256, str) and len(expected_sha256) == 64, "expected_sha256 must be a SHA-256")
    _require(expected_sha256 == WT.MSF_SHA256, "the configured MSF SHA-256 differs from the pin's lock")
    cache = Path(hf_dir) / "hub"
    msf_licence, msf_revision = WT._licence(WT.MSF_REPO)
    sd_licence, _ = WT._licence(WT.SD_REPO, WT.SD_REVISION)
    if licence_required and not (msf_licence and sd_licence):
        raise MSFError(f"{WT.BLOCKED_WEIGHTS}: missing licence (MSF {msf_licence!r}, SD 1.5 {sd_licence!r})")
    checkpoint = WT.with_retry(lambda: hf_hub_download(WT.MSF_REPO, WT.MSF_FILE, revision=msf_revision, token=False,
                                                       cache_dir=cache))
    config_path = WT.with_retry(lambda: hf_hub_download(WT.SD_REPO, WT.SD_UNET_CONFIG, revision=WT.SD_REVISION,
                                                        token=False, cache_dir=cache))
    state = WT.load_author_checkpoint(checkpoint, expected_sha256=expected_sha256)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    unet = build_unet(config)
    loaded = WT.load_strict(unet, state)
    del state
    counts = count_report(unet)
    _require(loaded["tensors"] == counts["tensors"] == MSF_TENSORS
             and loaded["attn3_tensors"] == counts["attn3_tensors"] == MSF_ATTN3_TENSORS
             and counts["parameters"] == MSF_PARAMETERS,
             f"MSF source counts differ: checkpoint {loaded}, model {counts}")
    record = {"repo": WT.MSF_REPO, "revision": msf_revision, "file": WT.MSF_FILE, "sha256": expected_sha256,
              "licence": msf_licence, "sd_repo": WT.SD_REPO, "sd_revision": WT.SD_REVISION,
              "sd_unet_config": WT.SD_UNET_CONFIG, "sd_unet_config_sha256": WT.file_sha256(config_path),
              "sd_licence": sd_licence, **counts}
    return unet.to(device=device, dtype=torch.float32).eval(), record


def expand_input(unet, channels=CHANNELS):
    """``conv_in`` widened to ``channels`` inputs with the pin's ``expand_conv_in`` (columns ``[:old]`` and the bias
    copied, the new columns exactly zero); checks the parameter count old + (channels - old) x out x kh x kw."""
    from ..model import expand_conv_in

    old = unet.conv_in
    before = int(sum(p.numel() for p in unet.parameters()))
    weight = old.weight.detach().clone()
    bias = None if old.bias is None else old.bias.detach().clone()
    current = int(old.in_channels)
    expand_conv_in(unet, int(channels))
    new = unet.conv_in
    added = (int(channels) - current) * new.out_channels * math.prod(new.kernel_size)
    after = int(sum(p.numel() for p in unet.parameters()))
    _require(after == before + added, f"conv_in widening added {after - before} parameters, expected {added}")
    if new.weight.device.type != "meta":
        _require(torch.equal(new.weight[:, :current], weight) and (bias is None or torch.equal(new.bias, bias)),
                 "conv_in widening changed the source columns or bias")
        tail = new.weight[:, current:]
        _require(bool((tail == 0).all()) and not bool(torch.signbit(tail).any()),
                 "the new conv_in columns are not exactly +0")
    return unet


def enable_checkpointing(unet):
    """Non-reentrant activation checkpointing (the vendored blocks call ``torch.utils.checkpoint`` with
    ``use_reentrant=False`` when ``training and gradient_checkpointing``). Set directly on every submodule with the
    attribute: diffusers 0.40 ``enable_gradient_checkpointing`` calls ``_set_gradient_checkpointing(enable=...,
    gradient_checkpointing_func=...)``, which the vendored ``Our_UNet._set_gradient_checkpointing(module, value)``
    refuses (TypeError; checked in the tests). Returns the names that were set."""
    names = [name for name, module in unet.named_modules() if hasattr(module, "gradient_checkpointing")]
    _require(names, "no module of this UNet supports gradient checkpointing")
    for name in names:
        unet.get_submodule(name).gradient_checkpointing = True
    return names
