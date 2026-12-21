"""R1 sampling (card EXP043 §3.2, §3.4): DDIM 50 steps of the pinned ``reference_ddim_scheduler`` on a 3-slice
context, PRE inputs only.

Per chain (one person, one request, one seed): a base noise field eps0 per stream and slice (``schedule.noise_slice``;
the same for every request of that person and seed). Start: eps0 in the cells g of the ACTIVE slices; everywhere else
q(anchor, 981, eps0) with anchor = z_B (image) / z_bg (label). Each step reads the three slices of every active slice
from ONE snapshot taken at the start of the step, writes the scheduler's ``prev_sample`` into the next buffer, and
swaps only after every active slice of every chain was updated; cells outside g of the active slices and all other
slices are set to q(anchor, t_prev, eps0) (the same eps0 every step), after the last step to the clean anchor. The
scheduler output is used as is; x0_hat (``pred_original_sample``) is kept separately at the requested steps. The
order of the sweep and the batch size do not change the result beyond floating-point reassociation (tested).

Outputs are decoded slice by slice: MRI = HR image read (clip [0, 1], pre-clip excess measured) → RAW, I = B +
alpha·(RAW - B) in F and B outside (alpha once, in pixels); labels = HR vote inside F, ID0 outside with validity false.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from ..r12 import common as CM
from . import codec as K
from . import condition as RCN
from . import schedule as S


def scheduler(cfg):
    from ..model import reference_ddim_scheduler, scheduler_mismatches

    sch = reference_ddim_scheduler()
    CM.require(not scheduler_mismatches(sch), "The DDIM scheduler differs from the pin")
    sch.set_timesteps(int(cfg["diffusion"]["ddim_steps"]))
    steps = [int(t) for t in sch.timesteps]
    CM.require(steps[0] == 981 and steps[-1] == 1 and len(steps) == 50, f"Unexpected DDIM timesteps {steps[:3]}…")
    return sch


def ddim_check(sch, seed=4301, shape=(2, 4, 8, 8)):
    """§3.4.4: one DDIM step with the TRUE eps equals q at the next timestep (the last step uses the final alpha
    abar_0, set_alpha_to_one False), FP32, every step. Returns the max |error| and its step."""
    gen = torch.Generator().manual_seed(seed)
    z0 = torch.randn(shape, generator=gen)
    eps = torch.randn(shape, generator=gen)
    ac = sch.alphas_cumprod.float()
    final = sch.final_alpha_cumprod.float()
    worst, where = 0.0, None
    steps = [int(t) for t in sch.timesteps]
    for i, t in enumerate(steps):
        x_t = ac[t].sqrt() * z0 + (1 - ac[t]).sqrt() * eps
        out = sch.step(eps, t, x_t, eta=0.0, return_dict=True)
        a_prev = ac[steps[i + 1]] if i + 1 < len(steps) else final
        expected = a_prev.sqrt() * z0 + (1 - a_prev).sqrt() * eps
        err = float((out.prev_sample - expected).abs().max())
        if err > worst:
            worst, where = err, t
    return {"max_abs": worst, "step_t": where, "final_alpha": float(final), "steps": len(steps)}


def q(anchor, alpha_bar, eps0):
    return alpha_bar ** 0.5 * anchor + (1 - alpha_bar) ** 0.5 * eps0


@dataclass
class Chain:
    person: object                 # cache.Person
    name: str                      # H0, H1, D_Y, D_X, D_L or a control label
    request: dict
    contexts: tuple                # (image [77, 768], label [77, 768])
    prior: torch.Tensor            # [band, h, w]
    seed: int
    active: list                   # absolute z updated by the model (F slices, or a preview window ∩ F)
    eps0: dict = field(default=None, repr=False)     # {"image", "label"}: [4, band, h, w] (default: noise fields)
    keep: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        p = self.person
        f = set(p.f_slices)
        CM.require(self.active and all(z in f for z in self.active), f"{p.alias}: active slices must be F slices")
        self.active = sorted(int(z) for z in self.active)
        if self.eps0 is None:
            zs = range(p.lo, p.hi)
            self.eps0 = {s: S.noise_slices(self.seed, p.alias, s, zs, p.latent_hw) for s in ("image", "label")}
        self.static = RCN.static_columns(p.z_b, p.z_pre, p.maps, self.prior, self.request)
        idx = torch.tensor([p.index(z) for z in self.active])
        self.active_mask = torch.zeros(p.g.shape, dtype=torch.bool)
        self.active_mask[idx] = p.g[idx]


class Sampler:
    def __init__(self, net, cfg, device, *, batch=1, say=None):
        self.net, self.cfg, self.device = net, cfg, device
        self.batch = int(batch)
        self.sch = scheduler(cfg)
        self.steps = [int(t) for t in self.sch.timesteps]
        self.ac = self.sch.alphas_cumprod.float()
        self.final = self.sch.final_alpha_cumprod.float()
        self.say = say or (lambda *_: None)

    def alpha(self, i):
        """abar at step index i (i = len(steps) → the final alpha)."""
        return self.final if i >= len(self.steps) else self.ac[self.steps[i]]

    def _fixed(self, chain, i):
        """The anchored state of every cell at step index i (clean anchor after the last step)."""
        p = chain.person
        a = self.alpha(i)
        if i > len(self.steps):
            raise ValueError("step index out of range")
        if i == len(self.steps):
            return {"image": p.z_b, "label": p.z_bg}
        return {"image": q(p.z_b, a, chain.eps0["image"]), "label": q(p.z_bg, a, chain.eps0["label"])}

    def init(self, chain):
        fixed = self._fixed(chain, 0)
        m = chain.active_mask[None]
        return {s: torch.where(m, chain.eps0[s], fixed[s]).to(self.device) for s in ("image", "label")}

    @torch.no_grad()
    def run(self, chains, *, keep_steps=(), order=None, progress=None):
        """Run the chains in lockstep (one latent shape). Returns {chain index: final states}; x0_hat and states of
        ``keep_steps`` (1-based step numbers) are stored in ``chain.keep``."""
        CM.require(len({tuple(c.person.latent_hw) for c in chains}) == 1, "One latent shape per sampler call")
        CM.require(not self.net.training, "Sampling needs eval mode")
        states = [self.init(c) for c in chains]
        work = [(ci, z) for ci, c in enumerate(chains) for z in c.active]
        if order is not None:
            work = [work[i] for i in order]
        for i, t in enumerate(self.steps):
            snapshot = states
            nxt = [{s: v.clone() for s, v in st.items()} for st in states]
            x0_keep = [{} for _ in chains]
            for start in range(0, len(work), self.batch):
                part = work[start:start + self.batch]
                rows, ctx_img, ctx_lab, cur = [], [], [], []
                for ci, z in part:
                    c, st = chains[ci], snapshot[ci]
                    p = c.person
                    k, lo, hi = p.index(z), p.index(z - 1), p.index(z + 1)
                    static = c.static[:, k].to(self.device)
                    rows.append([torch.cat([st[s][:, k], st[s][:, lo], st[s][:, hi], static]) for s in ("image",
                                                                                                          "label")])
                    ctx_img.append(c.contexts[0])
                    ctx_lab.append(c.contexts[1])
                    cur.append(torch.stack([st["image"][:, k], st["label"][:, k]]))
                n = len(part)
                sample = torch.stack([r[0] for r in rows] + [r[1] for r in rows])
                contexts = torch.stack(ctx_img + ctx_lab).to(self.device)
                tt = torch.full((n,), t, dtype=torch.long)
                eps = self.net(sample, tt, contexts, self.device)
                x = torch.stack([torch.stack([cur[j][0] for j in range(n)]), torch.stack([cur[j][1] for j in range(n)])])
                e = torch.stack([eps[:n], eps[n:]])
                out = self.sch.step(e.reshape(2 * n, *e.shape[2:]), t, x.reshape(2 * n, *x.shape[2:]), eta=0.0,
                                    return_dict=True)
                prev = out.prev_sample.reshape(2, n, *e.shape[2:])
                x0 = out.pred_original_sample.reshape(2, n, *e.shape[2:])
                for j, (ci, z) in enumerate(part):
                    k = chains[ci].person.index(z)
                    nxt[ci]["image"][:, k] = prev[0, j]
                    nxt[ci]["label"][:, k] = prev[1, j]
                    if (i + 1) in keep_steps:
                        x0_keep[ci][z] = (x0[0, j].float().cpu(), x0[1, j].float().cpu())
            for ci, c in enumerate(chains):
                fixed = self._fixed(c, i + 1)
                m = c.active_mask[None].to(self.device)
                for s in ("image", "label"):
                    nxt[ci][s] = torch.where(m, nxt[ci][s], fixed[s].to(self.device))
                if (i + 1) in keep_steps:
                    c.keep[i + 1] = {"x0": x0_keep[ci], "state": {s: nxt[ci][s].float().cpu() for s in nxt[ci]}}
            states = nxt
            if progress:
                progress(i + 1, len(self.steps))
        return states


# ------------------------------------------------------------------------------------------- decoding ----

def x0_clean(chain, x0_slices):
    """{z: (img, lab)} latents with the clean anchors outside g (for x0_hat previews)."""
    p = chain.person
    out = {}
    for z, (img, lab) in x0_slices.items():
        k = p.index(z)
        g = p.g[k][None]
        out[z] = (torch.where(g, img, p.z_b[:, k]), torch.where(g, lab, p.z_bg[:, k]))
    return out


@torch.no_grad()
def decode(codec, chain, states, cfg, device, *, slices=None):
    """Decoded model-grid RAW (clipped unit MRI) and label IDs of the active slices; pre-clip excess."""
    p = chain.person
    zs = chain.active if slices is None else sorted(slices)
    idx = [p.index(z) for z in zs]
    scaling = float(cfg["diffusion"]["scaling"])
    chunk = int(cfg["model"]["codec_chunk"])
    raw, excess = K.decode_slices(codec, states["image"][:, idx].float().cpu(), p.hw, scaling, device, chunk, False)
    ids, _ = K.decode_slices(codec, states["label"][:, idx].float().cpu(), p.hw, scaling, device, chunk, True)
    return {"slices": zs, "raw": raw, "ids": ids, "excess": excess}


def compose(item, base, decoded):
    """Source-grid output of one chain: I = B + alpha·(RAW - B) in F, B outside; labels in F, 0 outside.
    ``item`` is the r12 PreItem (frame, F, alpha); ``base`` the verified K1 background."""
    frame = item.frame
    shape = tuple(frame.shape_zyx)
    raw_m = np.zeros(shape, np.float32)
    ids_m = np.zeros(shape, np.uint8)
    raw_m[decoded["slices"]] = decoded["raw"]
    ids_m[decoded["slices"]] = decoded["ids"]
    f = item.F
    f_m = frame.to_model(f, False)
    CM.require(set(np.flatnonzero(f_m.any(axis=(1, 2))).tolist()) <= set(decoded["slices"]),
               f"{item.alias}: an F slice was not decoded")
    raw = frame.to_source(raw_m, np.float32(0))
    ids = frame.to_source(ids_m, 0)
    base = np.asarray(base, np.float32)
    alpha = item.alpha
    image = base.copy()
    image[f] = base[f] + alpha[f] * (raw[f] - base[f])
    labels = np.where(f, ids, 0).astype(np.uint8)
    CM.require(np.isfinite(image).all() and np.array_equal(image[~f], base[~f]), f"{item.alias}: output changed "
                                                                                 "outside F or is not finite")
    return image.astype(np.float32), labels, raw


def raw_vs_base(raw, base, f):
    """RAW error against the K1 background inside F (the B round trip is reported separately)."""
    d = raw[f] - np.asarray(base, np.float32)[f]
    return {"mae": float(np.abs(d).mean()), "mean": float(d.mean())}
