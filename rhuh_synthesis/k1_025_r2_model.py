"""EXP-2026-025 r2 (card ``experiments/registry/EXP-2026-025.md`` §9): the two-stream refiner with three local
attention blocks, after ``enc2`` (2 mm), after ``middle`` (4 mm) and after ``dec1`` (1 mm).

- Everything of r1's two-stream refiner (``k1_025_model``, unchanged and imported here) is kept: the external API of
  ``JointRefiner`` (``forward(state, timesteps, condition, presence)`` with the 5-channel state and the 4 condition
  channels, returning ``{"residual", "mask_logits"}``), the rows [all image rows, then all mask rows, the people in the
  same order in both halves] through the pilot's ``JointPixelUNet`` trunk (16/32/64, GroupNorm per row, skips within a
  row), the heads and their names, and ``LocalJointAttention`` itself (3x3x3 sliding neighbourhood of grid cells, the
  voxel included, out-of-grid neighbours left out of the softmax, one shared LayerNorm and one shared output
  projection, six bias-free Q/K/V projections, 2 heads, scale 1/sqrt(C/2), queries in chunks with their neighbours
  read across the chunk border).
- Card §9.2: before each block the stacked [image rows, mask rows] are split in two halves of the same people order,
  both are updated and they are put back in that order. Positions and shapes for one stream (no batch axis):

  ======== ================= ========= ========== ==========================================================
  position C x Z x Y x X     grid step dim / head the updated tensor is used by
  ======== ================= ========= ========== ==========================================================
  enc2     32 x 8 x 24 x 24  2 mm      16         both ``down2`` and the skip into ``dec2`` (the same tensor)
  middle   64 x 4 x 12 x 12  4 mm      32         the interpolation and ``up2``
  dec1     16 x 16 x 48 x 48 1 mm      8          the two heads (as r1)
  ======== ================= ========= ========== ==========================================================

  The neighbourhood is 3x3x3 cells of each grid, not 3 mm at every position. No stride, interpolation, t, h,
  GroupNorm, enc1 skip or head changes; the three blocks run once per call, so at every DDIM step.
- Routing per arm (``S`` = r1's ``self``: A_I(i, i), A_M(m, m); ``J`` = r1's ``joint``, MSF's order: T_I = A_I(m, i)
  first, then T_M = A_M(T_I, m) with T_I before W_out, nothing detached):

  ===== ====== ====== ======
  arm   enc2   middle dec1
  ===== ====== ====== ======
  SSS   S      S      S       the mandatory negative control (same parameters and number of attention operations)
  SSJ   S      S      J       the main control: exchange only late
  JJJ   J      J      J       the multi-level exchange
  ===== ====== ====== ======

- Initialisation (card §9.2): the trunk and heads by the old path (``build_refiner(width, seed)``), then the blocks
  in the table's order enc2, middle, dec1, created in a forked CPU random state seeded with 2026 (the caller's random
  state, hence the sampling draws, is left as it was) and each re-drawn by ``initialise_block`` from its own CPU
  generator seeded with 2026 (Q_I, K_I, V_I, Q_M, K_M, V_M Xavier uniform gain 1 in r1's order; LayerNorm 1/0; W_out
  and its bias 0). The three arms therefore start from the same tensors (whole model and each block), and the trunk
  with its heads hashes as the old family's whole 020 refiner. 16 wide: 492,213 + (7 x 32^2 + 3 x 32) +
  (7 x 64^2 + 3 x 64) + (7 x 16^2 + 3 x 16) = 492,213 + 7,264 + 28,864 + 1,840 = 530,181 parameters.

Tensors are [B, C, Z, Y, X]. Nothing here reads files or names a patient.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .k1_025_model import (
    BLOCK_SEED,
    HEADS,
    LAYERNORM_EPS,
    NEIGHBOURHOOD,
    ORDER,
    QUERY_CHUNK,
    QUERY_SOURCES,
    LocalJointAttention,
    TwoStreamRefiner,
    initialise_block,
    tensors_sha256,
)
from .k1_joint_refine_model import build_refiner

ARCHITECTURE_ID = "k1-025-r2-three-block-local-attention-v1"
POSITIONS = ("enc2", "middle", "dec1")  # creation order and order of use
WIDTH_FACTOR = {"enc2": 2, "middle": 4, "dec1": 1}  # channels = factor x trunk width
GRID_STEP_MM = {"enc2": 2, "middle": 4, "dec1": 1}
USED_BY = {"enc2": "down2 and the skip into dec2 (the same updated tensor)",
           "middle": "the trilinear interpolation and up2", "dec1": "the image and mask heads"}
LETTERS = {"S": "self", "J": "joint"}
ARMS = ("SSS", "SSJ", "JJJ")
ROUTING_OF_ARM = {arm: dict(zip(POSITIONS, (LETTERS[c] for c in arm))) for arm in ARMS}


def routing_of(arm):
    """``{position: "self" | "joint"}`` of a three-block arm."""
    if arm not in ROUTING_OF_ARM:
        raise ValueError(f"{arm!r} is not a three-block arm ({list(ARMS)})")
    return dict(ROUTING_OF_ARM[arm])


def channels_of(width):
    return {position: int(width) * WIDTH_FACTOR[position] for position in POSITIONS}


def block_config(position, block):
    """What a checkpoint records of one block."""
    return {"position": position, "channels": block.channels, "heads": block.heads,
            "head_dim": block.channels // block.heads, "grid_step_mm": GRID_STEP_MM[position],
            "routing": block.routing, "query_sources": dict(QUERY_SOURCES[block.routing]),
            "order": ORDER[block.routing], "used_by": USED_BY[position], "query_chunk_voxels": block.chunk}


class ThreeBlockRefiner(nn.Module):
    """``trunk`` is a ``JointPixelUNet`` (with its two heads); ``blocks`` maps enc2, middle and dec1 to a
    ``LocalJointAttention`` of 2x, 4x and 1x the trunk's width. ``forward`` keeps ``JointRefiner``'s API."""

    rows = TwoStreamRefiner.rows  # r1's row stacking and input checks (uses only ``trunk`` and ``condition_channels``)

    def __init__(self, trunk, blocks):
        super().__init__()
        if tuple(blocks) != POSITIONS:
            raise ValueError(f"the blocks must be given in the order {POSITIONS}")
        wanted = channels_of(trunk.config["base_channels"])
        for position, block in blocks.items():
            if not isinstance(block, LocalJointAttention) or block.channels != wanted[position]:
                raise ValueError(f"the {position} block must be a LocalJointAttention of {wanted[position]} channels")
        self.trunk = trunk
        self.blocks = nn.ModuleDict(blocks)
        self.condition_channels = int(trunk.condition_channels)
        routing = {position: block.routing for position, block in blocks.items()}
        self.config = {**trunk.config, "architecture_id": ARCHITECTURE_ID, "positions": list(POSITIONS),
                       "routing": routing, "blocks": {p: block_config(p, b) for p, b in blocks.items()},
                       "neighbourhood": list(NEIGHBOURHOOD), "layernorm_eps": LAYERNORM_EPS,
                       "split": "image rows then mask rows, the same people order; split before and joined after "
                                "every block"}

    def exchange(self, position, x, batch):
        """Split the stacked rows into the image and mask halves, update both with the block, join them back."""
        image, mask = self.blocks[position](x[:batch], x[batch:])
        return torch.cat((image, mask), dim=0)

    def features(self, rows, timesteps, presence, batch):
        """The trunk's modules in ``JointPixelUNet.forward``'s order with the enc2 and middle blocks in place; returns
        the dec1 features of the stacked rows (before the dec1 block)."""
        trunk = self.trunk
        embedding = trunk._embedding(timesteps, presence, rows.dtype)
        x1 = trunk.enc1(trunk.stem(rows), embedding)
        x2 = self.exchange("enc2", trunk.enc2(trunk.down1(x1), embedding), batch)  # used by down2 and the skip
        x3 = self.exchange("middle", trunk.middle(trunk.down2(x2), embedding), batch)
        h = trunk.up2(F.interpolate(x3, size=x2.shape[2:], mode="trilinear", align_corners=False))
        h = trunk.dec2(torch.cat((h, x2), dim=1), embedding)
        h = trunk.up1(F.interpolate(h, size=x1.shape[2:], mode="trilinear", align_corners=False))
        return trunk.dec1(torch.cat((h, x1), dim=1), embedding)

    def forward(self, state, timesteps, condition, presence):
        rows, t, h = self.rows(state, timesteps, condition, presence)
        batch = state.shape[0]
        features = self.features(rows, t, h, batch)
        image, mask = self.blocks["dec1"](features[:batch], features[batch:])
        return {"residual": self.trunk.image_head(image), "mask_logits": self.trunk.mask_head(mask)}


def build_three_block(arm, width=16, *, seed, block_seed=BLOCK_SEED, chunk=QUERY_CHUNK):
    """SSS, SSJ or JJJ on the CPU: the trunk and heads of ``build_refiner(width, seed=seed)``, then the three blocks
    (card §9.2); the caller's CPU random state is restored and no CUDA state is touched."""
    routing = routing_of(arm)
    base = build_refiner(width, seed=seed)
    channels = channels_of(width)
    blocks = {}
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(block_seed))
        for position in POSITIONS:
            blocks[position] = LocalJointAttention(channels[position], heads=HEADS, routing=routing[position],
                                                   chunk=chunk)
    for position in POSITIONS:
        initialise_block(blocks[position], seed=block_seed)
    return ThreeBlockRefiner(base.trunk, blocks)


def shared_sha256(model):
    """The trunk with its two heads (every ``trunk.*`` tensor)."""
    return tensors_sha256(model, "trunk.")


def block_sha256(model, position):
    return tensors_sha256(model, f"blocks.{position}.")


def blocks_sha256(model):
    """``{position: hash}`` of the three blocks."""
    return {position: block_sha256(model, position) for position in POSITIONS}
