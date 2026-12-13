"""EXP-2026-025 (card ``experiments/registry/EXP-2026-025.md`` §4): the two-stream refiner of arms S2 and X2.

- External API of ``k1_joint_refine_model.JointRefiner``: ``forward(state, timesteps, condition, presence)`` with the
  5-channel state [r_t, m_t(4)] and the 4 condition channels c = [B, PRE, K, alpha]; it returns ``{"residual",
  "mask_logits"}``. The heads keep their names (``trunk.image_head``, ``trunk.mask_head``, so
  ``k1_component_loss.gradient_norms`` groups them as before) and the image head starts at zero (020).
- Before the stem each case becomes two rows: the image row [r_t, 0, 0, 0, 0, c] and the mask row [0, m_t, c]. The
  zeros only pad the rows to the shared 9-channel stem; they do not stand for a background label. All image rows come
  first, then all mask rows, the people in the same order in both halves; t, the presence h and c are duplicated in
  that order. The trunk is the pilot's ``JointPixelUNet`` (widths 16/32/64, GroupNorm per row, skips within a row);
  ``features`` calls its modules in the order of ``JointPixelUNet.forward`` up to ``dec1`` (``joint_pixel3d`` is not
  changed). Nothing pools across rows or people. The rows are split again before the block: I (image rows) and M
  (mask rows), 16 features per voxel.
- One block after ``dec1`` (1 mm), before both heads, at every call: one shared LayerNorm(16, eps 1e-5), i = LN(I),
  m = LN(M); two heads of 8 dimensions, scale 1/sqrt(8); attention of every voxel over its 3x3x3 neighbourhood in
  the same row, the voxel itself included, indices kept in the grid: no wrap, no padding token in the softmax
  (out-of-grid neighbours are excluded, so a corner sees 8 voxels, an edge 12, a face 18, the interior 27). Six
  bias-free Linear(16, 16) Q_I, K_I, V_I, Q_M, K_M, V_M and one shared W_out Linear(16, 16) with bias; no dropout, no
  new position embedding, no attention mask from POST labels or valid.

  ======== ====================================== ===========================================================
  arm      image message T_I                      mask message T_M
  ======== ====================================== ===========================================================
  S2       A_I(query i, key/value i)              A_M(query m, key/value m)
  X2       A_I(query m, key/value i), first       A_M(query T_I, key/value m), T_I the merged heads before W_out
  ======== ====================================== ===========================================================

  I' = I + W_out(T_I), M' = M + W_out(T_M); r0 = image_head(I'), logits = mask_head(M'). X2 follows the order of
  MedSegFactory's code (``StableDiffusion/Our_Attention.py`` lines 867-941: the image query from the mask hidden
  states, the mask query from the image attention result before ``to_out``, one shared ``to_out``); nothing is
  detached. A conceptual adaptation to 3-D features at 1 mm: no 2-D JCA weight enters the block.
- The queries are processed in chunks of the flattened ZYX axis (``chunk`` voxels, locked in the config for both
  arms); every chunk reads its neighbours across the chunk border from the whole row; no patch x patch matrix is
  built. The neighbours are slices of the row (no scatter), so the backward pass adds no atomic operation.
- Initialisation (card §4.2): the trunk and the heads by the old path (``build_refiner(width, seed)``), then the block
  built in a forked CPU random state seeded with 2026 and re-drawn from its own CPU generator (seed 2026): Xavier
  uniform (gain 1) of Q_I, K_I, V_I, Q_M, K_M, V_M in that order, LayerNorm weight 1 and bias 0, W_out weight and bias
  0, so S2 and X2 start with the same forward. The caller's random state is left as it was. 16 wide: 492,213 +
  6 x 256 + (256 + 16) + 2 x 16 = 494,053 parameters.

Tensors are [B, C, Z, Y, X]. Nothing here reads files or names a patient.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .joint_pixel3d import (
    JOINT_CHANNELS,
    NUM_CLASSES,
    _floating_volume,
    _same_grid,
    _timesteps,
)
from .k1_joint_refine_model import build_refiner

ARCHITECTURE_ID = "k1-025-two-stream-local-attention-v1"
OLD_ARCHITECTURE_ID = "k1-020-joint-refiner"  # the 020 refiner of R0, J0, R1, J1, J2 (one row per case)
ROUTINGS = ("self", "joint")
ROUTING_OF_ARM = {"S2": "self", "X2": "joint"}
QUERY_SOURCES = {
    "self": {"image_query": "i", "image_key_value": "i", "mask_query": "m", "mask_key_value": "m"},
    "joint": {"image_query": "m", "image_key_value": "i", "mask_query": "T_I (merged heads, before W_out)",
              "mask_key_value": "m"}}
ORDER = {"self": "T_I = A_I(i, i) and T_M = A_M(m, m); I' = I + W_out(T_I), M' = M + W_out(T_M)",
         "joint": ("T_I = A_I(m, i) first, then T_M = A_M(T_I, m) with T_I before W_out; I' = I + W_out(T_I), "
                   "M' = M + W_out(T_M); no detach")}
NEIGHBOURHOOD = (3, 3, 3)
HEADS = 2
LAYERNORM_EPS = 1e-5
BLOCK_SEED = 2026
QUERY_CHUNK = 4096
OFFSETS = tuple((dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
PROJECTIONS = ("q_image", "k_image", "v_image", "q_mask", "k_mask", "v_mask")  # the card's init order


def local_attention(query, key, value, *, heads=HEADS, chunk=QUERY_CHUNK):
    """Multi-head attention of every voxel over its 3x3x3 neighbourhood in the same batch row.

    ``query``, ``key`` and ``value`` are [B, C, Z, Y, X] with C = heads x dim; the result is the merged heads
    [B, C, Z, Y, X] (before any output projection). Per head the scores are q . k / sqrt(dim) and the softmax runs over
    the neighbours inside the grid only. The queries are taken in chunks of ``chunk`` voxels of the flattened ZYX
    axis; the keys and values of a chunk are read from the whole row, across the chunk border."""
    if query.ndim != 5 or key.shape != query.shape or value.shape != query.shape:
        raise ValueError("query, key and value must share one [B, C, Z, Y, X] shape")
    if isinstance(chunk, bool) or int(chunk) != chunk or int(chunk) < 1:
        raise ValueError("chunk must be a positive integer")
    batch, channels, depth, height, width = query.shape
    if channels % int(heads):
        raise ValueError("the channels must split into the heads")
    dim, chunk = channels // int(heads), int(chunk)
    count, plane = depth * height * width, height * width
    pad = plane + width + 1  # the largest flat shift of a 3x3x3 neighbour
    q = query.reshape(batch, heads, dim, count)
    k = F.pad(key.reshape(batch, heads, dim, count), (pad, pad))
    v = F.pad(value.reshape(batch, heads, dim, count), (pad, pad))
    shifts = [dz * plane + dy * width + dx for dz, dy, dx in OFFSETS]
    scale = 1.0 / math.sqrt(dim)
    out = []
    for start in range(0, count, chunk):
        stop = min(count, start + chunk)
        index = torch.arange(start, stop, device=query.device)
        zz, yy, xx = index // plane, (index // width) % height, index % width
        inside = torch.stack([(zz + dz >= 0) & (zz + dz < depth) & (yy + dy >= 0) & (yy + dy < height)
                              & (xx + dx >= 0) & (xx + dx < width) for dz, dy, dx in OFFSETS], dim=-1)
        keys = torch.stack([k[..., pad + start + s: pad + stop + s] for s in shifts], dim=-1)
        values = torch.stack([v[..., pad + start + s: pad + stop + s] for s in shifts], dim=-1)
        scores = (q[..., start:stop, None] * keys).sum(dim=2) * scale  # [B, heads, chunk, 27]
        weights = scores.masked_fill(~inside, float("-inf")).softmax(dim=-1)
        out.append((weights[:, :, None] * values).sum(dim=-1))  # [B, heads, dim, chunk]
    return torch.cat(out, dim=-1).reshape(batch, channels, depth, height, width)


def _channels_last(module, x):
    """A per-voxel module (Linear, LayerNorm) on the channel axis of [B, C, Z, Y, X]."""
    return module(x.movedim(1, -1)).movedim(-1, 1)


class LocalJointAttention(nn.Module):
    """The block after ``dec1``: S2's self-attention per stream (``routing="self"``) or X2's MSF-order joint
    cross-attention (``routing="joint"``); the same tensors, names and creation order for both."""

    def __init__(self, channels=16, *, heads=HEADS, routing="self", chunk=QUERY_CHUNK):
        super().__init__()
        if routing not in ROUTINGS:
            raise ValueError(f"routing must be one of {ROUTINGS}")
        if channels % heads:
            raise ValueError("the channels must split into the heads")
        self.channels, self.heads, self.routing, self.chunk = int(channels), int(heads), routing, int(chunk)
        self.norm = nn.LayerNorm(self.channels, eps=LAYERNORM_EPS)
        self.q_image = nn.Linear(self.channels, self.channels, bias=False)
        self.k_image = nn.Linear(self.channels, self.channels, bias=False)
        self.v_image = nn.Linear(self.channels, self.channels, bias=False)
        self.q_mask = nn.Linear(self.channels, self.channels, bias=False)
        self.k_mask = nn.Linear(self.channels, self.channels, bias=False)
        self.v_mask = nn.Linear(self.channels, self.channels, bias=False)
        self.out = nn.Linear(self.channels, self.channels)

    def _attend(self, query, key, value):
        return local_attention(query, key, value, heads=self.heads, chunk=self.chunk)

    def messages(self, image, mask):
        """``(T_I, T_M)``: the merged-head messages before W_out."""
        i, m = _channels_last(self.norm, image), _channels_last(self.norm, mask)
        if self.routing == "self":
            t_image = self._attend(_channels_last(self.q_image, i), _channels_last(self.k_image, i),
                                   _channels_last(self.v_image, i))
            t_mask = self._attend(_channels_last(self.q_mask, m), _channels_last(self.k_mask, m),
                                  _channels_last(self.v_mask, m))
        else:
            t_image = self._attend(_channels_last(self.q_image, m), _channels_last(self.k_image, i),
                                   _channels_last(self.v_image, i))
            t_mask = self._attend(_channels_last(self.q_mask, t_image), _channels_last(self.k_mask, m),
                                  _channels_last(self.v_mask, m))
        return t_image, t_mask

    def forward(self, image, mask):
        if image.shape != mask.shape or image.ndim != 5 or image.shape[1] != self.channels:
            raise ValueError("I and M must be [B, channels, Z, Y, X] of one shape")
        t_image, t_mask = self.messages(image, mask)
        return image + _channels_last(self.out, t_image), mask + _channels_last(self.out, t_mask)


def initialise_block(block, *, seed=BLOCK_SEED):
    """Card §4.2: Xavier uniform (gain 1) of the six projections in the order Q_I, K_I, V_I, Q_M, K_M, V_M from one CPU
    generator seeded with ``seed``; LayerNorm weight 1 and bias 0; W_out weight and bias 0."""
    generator = torch.Generator().manual_seed(int(seed))
    with torch.no_grad():
        for name in PROJECTIONS:
            weight = getattr(block, name).weight
            bound = math.sqrt(6.0 / (weight.shape[0] + weight.shape[1]))
            draw = torch.empty(weight.shape, dtype=torch.float32).uniform_(-bound, bound, generator=generator)
            weight.copy_(draw.to(dtype=weight.dtype, device=weight.device))
        block.norm.weight.fill_(1.0)
        block.norm.bias.zero_()
        block.out.weight.zero_()
        block.out.bias.zero_()
    return block


class TwoStreamRefiner(nn.Module):
    """``trunk`` is a ``JointPixelUNet`` (with its two heads) and ``block`` a ``LocalJointAttention`` of the trunk's
    width. ``forward`` keeps ``JointRefiner``'s API."""

    def __init__(self, trunk, block):
        super().__init__()
        if block.channels != int(trunk.config["base_channels"]):
            raise ValueError("the block's channels must be the trunk's width")
        self.trunk = trunk
        self.block = block
        self.condition_channels = int(trunk.condition_channels)
        self.config = {**trunk.config, "architecture_id": ARCHITECTURE_ID, "routing": block.routing,
                       "query_sources": dict(QUERY_SOURCES[block.routing]), "order": ORDER[block.routing],
                       "block_after": "dec1", "neighbourhood": list(NEIGHBOURHOOD), "heads": block.heads,
                       "head_dim": block.channels // block.heads, "layernorm_eps": LAYERNORM_EPS,
                       "query_chunk_voxels": block.chunk}

    def rows(self, state, timesteps, condition, presence):
        """``(rows, t, h)``: the stacked trunk input [2B, 9, Z, Y, X] (image rows [r_t, 0, 0, 0, 0, c], then mask rows
        [0, m_t, c]) with t and h duplicated in that order. Checks the inputs as ``JointPixelUNet.forward`` does."""
        _floating_volume(state, "state", JOINT_CHANNELS)
        _floating_volume(condition, "condition", self.condition_channels)
        _same_grid(condition, state, "condition")
        _timesteps(timesteps, state.shape[0])
        if timesteps.device != state.device:
            raise ValueError("timesteps must share the state device")
        if min(state.shape[2:]) < 4:
            raise ValueError("Each spatial dimension must be at least 4 voxels")
        channels = self.trunk.presence_channels
        if (not torch.is_tensor(presence) or presence.shape != (state.shape[0], channels)
                or presence.device != state.device or presence.dtype != state.dtype):
            raise ValueError("presence must be floating [B, presence_channels] on the state device/dtype")
        batch, grid = state.shape[0], state.shape[2:]
        image_rows = torch.cat((state[:, :1], state.new_zeros((batch, NUM_CLASSES, *grid)), condition), dim=1)
        mask_rows = torch.cat((state.new_zeros((batch, 1, *grid)), state[:, 1:], condition), dim=1)
        return (torch.cat((image_rows, mask_rows), dim=0), torch.cat((timesteps, timesteps)),
                torch.cat((presence, presence)))

    def features(self, rows, timesteps, presence):
        """The ``dec1`` features of the stacked rows: ``JointPixelUNet.forward``'s modules in its order, no heads."""
        trunk = self.trunk
        embedding = trunk._embedding(timesteps, presence, rows.dtype)
        x1 = trunk.enc1(trunk.stem(rows), embedding)
        x2 = trunk.enc2(trunk.down1(x1), embedding)
        x3 = trunk.middle(trunk.down2(x2), embedding)
        h = trunk.up2(F.interpolate(x3, size=x2.shape[2:], mode="trilinear", align_corners=False))
        h = trunk.dec2(torch.cat((h, x2), dim=1), embedding)
        h = trunk.up1(F.interpolate(h, size=x1.shape[2:], mode="trilinear", align_corners=False))
        return trunk.dec1(torch.cat((h, x1), dim=1), embedding)

    def forward(self, state, timesteps, condition, presence):
        rows, t, h = self.rows(state, timesteps, condition, presence)
        features = self.features(rows, t, h)
        batch = state.shape[0]
        image, mask = self.block(features[:batch], features[batch:])
        return {"residual": self.trunk.image_head(image), "mask_logits": self.trunk.mask_head(mask)}


def routing_of(arm):
    if arm not in ROUTING_OF_ARM:
        raise ValueError(f"{arm!r} is not a two-stream arm ({sorted(ROUTING_OF_ARM)})")
    return ROUTING_OF_ARM[arm]


def build_two_stream(arm, width=16, *, seed, block_seed=BLOCK_SEED, chunk=QUERY_CHUNK):
    """S2 or X2 on the CPU: the trunk and heads of ``build_refiner(width, seed=seed)``, then the block (card §4.2);
    the caller's CPU random state is restored and no CUDA state is touched."""
    routing = routing_of(arm)
    base = build_refiner(width, seed=seed)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(block_seed))
        block = LocalJointAttention(width, heads=HEADS, routing=routing, chunk=chunk)
    initialise_block(block, seed=block_seed)
    return TwoStreamRefiner(base.trunk, block)


def tensors_sha256(model, prefix=""):
    """SHA-256 over the names, dtypes, shapes and bytes of the state-dict entries whose names start with ``prefix``
    (``k1_joint_refine_model.state_sha256``'s rule; with the empty prefix it is that function)."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if not name.startswith(prefix):
            continue
        array = np.ascontiguousarray(value.detach().cpu().numpy())
        digest.update(f"{name}|{array.dtype.str}|{array.shape}|".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def shared_sha256(model):
    """The trunk and its two heads (every ``trunk.*`` tensor): the same in both families at the start."""
    return tensors_sha256(model, "trunk.")


def block_sha256(model):
    return tensors_sha256(model, "block.")
