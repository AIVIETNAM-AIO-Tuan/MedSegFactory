"""Attention of the EXP-2026-029 UNet3D/VAE3D (card §4.1, §7; spec ``unet.jca``).

Every attention here is GLOBAL over the tokens it is given: one softmax over ALL keys of the same volume (row, scale).
The only optimisation allowed is ``sdpa_chunked``: the QUERY axis may be split into chunks, each chunk still sees every
key and value, so the result is the same algebra (card §7 "chia theo query với nguyên bộ K,V").

- ``Attention``: diffusers ``Attention`` + ``AttnProcessor2_0`` as used for ``attn1`` (self) and ``attn2`` (text) of the
  SD 1.5 BasicTransformerBlock. State-dict names ``to_q, to_k, to_v, to_out.0`` (``to_out`` = [Linear, Dropout(0)]).
- ``JointAttention``: MSF ``attn3`` with ``DualAttnProcessor`` (``StableDiffusion/Our_Attention.py`` L806-941).
  Rows ``[R, T, C]`` with R even; rows ``k`` and ``k + R/2`` form one image/label pair (I first, M second).
  ``joint`` (FULL16): ``TI = attn(Q_I(M), K_I(I), V_I(I))`` with merged heads and NOT through ``W_out``;
  ``TM = attn(Q_M(TI), K_M(M), V_M(M))``; ``J = W_out(cat_batch(TI, TM))``.
  ``self`` (SELF16, capacity-matched negative control): ``TI = attn(Q_I(I), K_I(I), V_I(I))``,
  ``TM = attn(Q_M(M), K_M(M), V_M(M))``, same ``W_out``: no information crosses rows in the forward pass.
  Scale ``1/sqrt(d)``, dropout 0, no detach, no mask.

A JCA call is appended to a call log shared with the owning UNet3D (``call_log``), so a forward can be checked to run
the 16 sites exactly once each, in order 1..16 (``UNet3D.last_jca_calls``).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

JCA_MODES = ("joint", "self")


def sdpa_chunked(q, k, v, *, chunk=None):
    """Exact scaled-dot-product attention of ``q, k, v`` ``[R, heads, N, d]`` (keys ``[R, heads, M, d]``).

    Softmax over ALL keys, scale ``1/sqrt(d)``, dropout 0. ``chunk`` (None = one call) splits only the QUERY axis;
    every chunk attends to the full ``k, v``. Keys are never split, windowed or dropped."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"sdpa_chunked expects [R, heads, N, d] tensors, got {tuple(q.shape)}, {tuple(k.shape)}, "
                         f"{tuple(v.shape)}")
    if k.shape[:2] != q.shape[:2] or v.shape[:3] != k.shape[:3] or k.shape[-1] != q.shape[-1]:
        raise ValueError(f"Mismatched attention shapes q {tuple(q.shape)}, k {tuple(k.shape)}, v {tuple(v.shape)}")
    if chunk is not None:
        chunk = int(chunk)
        if chunk < 1:
            raise ValueError(f"query chunk must be >= 1, got {chunk}")
    if chunk is None or chunk >= q.shape[2]:
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
    parts = [F.scaled_dot_product_attention(part, k, v, dropout_p=0.0) for part in q.split(chunk, dim=2)]
    return torch.cat(parts, dim=2)


def split_heads(x, heads):
    """``[R, N, heads*d] -> [R, heads, N, d]`` (diffusers ``view(R, -1, heads, d).transpose(1, 2)``)."""
    r, n, c = x.shape
    if c % heads:
        raise ValueError(f"{c} channels do not split into {heads} heads")
    return x.view(r, n, heads, c // heads).transpose(1, 2)


def merge_heads(x):
    """``[R, heads, N, d] -> [R, N, heads*d]`` (diffusers ``transpose(1, 2).reshape(R, -1, heads*d)``)."""
    r, h, n, d = x.shape
    return x.transpose(1, 2).reshape(r, n, h * d)


class Attention(nn.Module):
    """diffusers ``Attention`` with ``AttnProcessor2_0`` (no norm, no residual, no mask), names ``to_q, to_k, to_v,
    to_out.0``. ``cross_dim`` None = self-attention (keys/values from the queries' own tokens)."""

    def __init__(self, query_dim, heads, dim_head, cross_dim=None, bias=False, out_bias=True):
        super().__init__()
        inner = int(heads) * int(dim_head)
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.is_cross = cross_dim is not None
        kv_dim = int(cross_dim) if cross_dim is not None else int(query_dim)
        self.to_q = nn.Linear(query_dim, inner, bias=bias)
        self.to_k = nn.Linear(kv_dim, inner, bias=bias)
        self.to_v = nn.Linear(kv_dim, inner, bias=bias)
        self.to_out = nn.ModuleList([nn.Linear(inner, query_dim, bias=out_bias), nn.Dropout(0.0)])
        self.query_chunk = None

    def forward(self, x, context=None):
        if self.is_cross and context is None:
            raise ValueError("Text attention needs its context rows")
        source = x if context is None else context
        if source.shape[0] != x.shape[0]:
            raise ValueError(f"Context rows {source.shape[0]} != token rows {x.shape[0]}")
        q = split_heads(self.to_q(x), self.heads)
        k = split_heads(self.to_k(source), self.heads)
        v = split_heads(self.to_v(source), self.heads)
        out = merge_heads(sdpa_chunked(q, k, v, chunk=self.query_chunk)).to(q.dtype)
        return self.to_out[1](self.to_out[0](out))


class JointAttention(nn.Module):
    """MSF ``attn3`` (``DualAttnProcessor``) on ``[R, T, C]`` rows: I = first R/2 rows, M = last R/2 rows."""

    def __init__(self, dim, heads, mode="joint"):
        super().__init__()
        dim, heads = int(dim), int(heads)
        if dim % heads:
            raise ValueError(f"{dim} channels do not split into {heads} heads")
        self.heads = heads
        self.dim_head = dim // heads
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_q_mask = nn.Linear(dim, dim, bias=False)
        self.to_k_mask = nn.Linear(dim, dim, bias=False)
        self.to_v_mask = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=True), nn.Dropout(0.0)])
        self.mode = mode
        self.query_chunk = None
        self.site = None          # the source key, set by the owning UNet3D
        self.call_log = None      # a plain list shared with the owning UNet3D (not a Module)
        self.calls = 0            # every call, including activation-checkpoint recomputation

    @property
    def mode(self):
        return self._mode

    @mode.setter
    def mode(self, value):
        if value not in JCA_MODES:
            raise ValueError(f"JCA mode must be one of {JCA_MODES}, got {value!r}")
        self._mode = value

    def _attend(self, q, k, v):
        out = sdpa_chunked(split_heads(q, self.heads), split_heads(k, self.heads), split_heads(v, self.heads),
                           chunk=self.query_chunk)
        return merge_heads(out).to(q.dtype)

    def forward(self, n):
        if n.ndim != 3:
            raise ValueError(f"JCA expects [R, T, C] tokens, got {tuple(n.shape)}")
        if n.shape[0] % 2 or n.shape[0] == 0:
            raise ValueError(f"JCA needs an even number of rows (I first, M second), got {n.shape[0]}")
        self.calls += 1
        if self.call_log is not None:
            self.call_log.append(self.site)
        img, msk = n.chunk(2, dim=0)
        if self._mode == "joint":
            ti = self._attend(self.to_q(msk), self.to_k(img), self.to_v(img))
            tm = self._attend(self.to_q_mask(ti), self.to_k_mask(msk), self.to_v_mask(msk))
        else:
            ti = self._attend(self.to_q(img), self.to_k(img), self.to_v(img))
            tm = self._attend(self.to_q_mask(msk), self.to_k_mask(msk), self.to_v_mask(msk))
        return self.to_out[1](self.to_out[0](torch.cat([ti, tm], dim=0)))
