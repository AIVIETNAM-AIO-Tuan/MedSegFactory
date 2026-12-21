"""R1 cheap diagnostic interventions (card EXP043 §5.1). Diagnostics only: never used to choose an architecture or to
read a causal effect of training.

Four fixed people (TR01, TR02, TR09, TR15), the slice with the largest PRE K0 area (ties: lowest z), t = 981 and 501,
the observed h (ORACLE: both sides use the same q(TRAIN target, t)). Readings are RMS changes inside g of x0_hat
(latent, both rows) and, after decoding, of the MRI I and of the label channel read (class_separated_rgb units) on
the F pixels of the slice.

  noise_image / noise_label  replace the noise field inside g of ONE stream (centre and both neighbours), keep the
                             other stream: self change and cross change (image→label, label→image)
  bypass                     16 JCA outputs zeroed after the projection (``Hybrid16.switched(bypass=True)``): the
                             cross change of the noise swaps must fall to machine precision
  local_off / global_off     10 local / 6 global sites zeroed: change of both rows and the cross change under the switch
  prompt_swap                H0 and H1 texts exchanged, the h channel kept
  h_swap                     the h channel flipped, the texts kept
  cue_off_D_Y                D_Y request with the wall prior (column 26) set to 0; texts and constants of D_Y kept
                             (INTERPRETATION of "xóa cue giữ D_Y", recorded)
  neighbour_swap             columns z-1 and z+1 exchanged on both rows
"""
from __future__ import annotations

import numpy as np
import torch

from ..r12 import common as CM
from . import cache as C
from . import condition as RCN
from . import config as RC
from . import schedule as S

ALT_SEED = 911


class Probe:
    """One person/slice/t state and the readers of an intervention."""

    def __init__(self, net, codec, sched, person, target, contexts, cfg, device, z, t, seed=11):
        self.net, self.codec, self.sched, self.p, self.cfg, self.device = net, codec, sched, person, cfg, device
        self.tt, self.arr, self.rec = target
        self.contexts = contexts
        self.z, self.t = int(z), int(t)
        self.a = sched.alphas_cumprod[self.t]
        p = person
        self.zs = [min(max(v, 0), p.depth - 1) for v in (z, z - 1, z + 1)]
        self.ks = [p.index(v) for v in self.zs]
        self.g3 = torch.stack([p.g[k] for k in self.ks])
        self.eps = {s: S.noise_slices(seed, p.alias, s, self.zs, p.latent_hw) for s in ("image", "label")}
        self.alt = {s: S.noise_slices(ALT_SEED, p.alias, s, self.zs, p.latent_hw) for s in ("image", "label")}
        self.k = self.ks[0]
        self.row = p.row_of[self.z]
        self.f = p.arrays["F"][self.row]

    def state(self, swap=None):
        out = {}
        for s, key in (("image", "z_image"), ("label", "z_label")):
            e = self.eps[s]
            if swap == s:
                e = torch.where(self.g3[None], self.alt[s], e)
            out[s] = self.a.sqrt() * self.tt[key][:, self.ks] + (1 - self.a).sqrt() * e
        return out

    def rows(self, state, request, prior):
        p = self.p
        const = RCN.constants(request)[:, None, None].expand(7, *p.latent_hw)
        static = torch.cat([p.z_b[:, self.k], p.z_pre[:, self.k], p.maps[:, self.k], prior[self.k][None], const])
        return torch.stack([torch.cat([state[s][:, 0], state[s][:, 1], state[s][:, 2], static])
                            for s in ("image", "label")])

    @torch.no_grad()
    def x0(self, rows, ctx_pair, state):
        pred = self.net(rows, torch.tensor([self.t]), torch.stack(ctx_pair), self.device)
        x_t = torch.stack([state["image"][:, 0], state["label"][:, 0]]).to(pred.device)
        x0 = self.sched.x0_of(x_t, pred, self.t)
        g = self.p.g[self.k].to(pred.device)
        anchor = torch.stack([self.p.z_b[:, self.k], self.p.z_bg[:, self.k]]).to(pred.device)
        return torch.where(g[None, None], x0, anchor)

    @torch.no_grad()
    def decoded(self, x0):
        from ..msf3d import vae031_grid as grid

        scaling = float(self.cfg["diffusion"]["scaling"])
        raw = self.codec.decode((x0 / scaling).float().to(self.device))
        unit = (raw.float() * 0.5 + 0.5).clamp(0, 1)
        image = grid.image_back(unit[0:1].mean(1), tuple(self.p.hw))[0].cpu().numpy()
        label = grid.image_back(unit[1], tuple(self.p.hw)).cpu().numpy()
        b = self.p.arrays["B"][self.row]
        return b + self.p.arrays["alpha"][self.row] * (image - b), label

    def change(self, a, b):
        g = self.p.g[self.k].to(a.device)
        d = (a - b).square().mean(dim=1)
        ia, la = self.decoded(a)
        ib, lb = self.decoded(b)
        f = self.f
        return {"latent_rms_image": float(d[0][g].mean().sqrt()), "latent_rms_label": float(d[1][g].mean().sqrt()),
                "I_rms_F": float(np.sqrt(((ia - ib)[f] ** 2).mean())),
                "label_rms_F": float(np.sqrt(((la - lb)[:, f] ** 2).mean()))}


def run(net, codec, sched, data_pre, targets, contexts_pre, cfg, device, say):
    """All interventions for the four people; returns the rows (one per person, t and intervention)."""
    rows = []
    hybrid = net.hybrid
    for alias in cfg["controls"]["people"]:
        p = data_pre[alias]
        target = targets[alias]
        k0 = p.arrays["K0"].sum(axis=(1, 2))
        z = int(p.arrays["slices"][int(np.argmax(k0))])
        h = int(target[2]["h"])
        base_name = "H1" if h else "H0"
        req = RC.scenario_request(base_name, cfg)
        zero = p.zero_prior()
        for t in cfg["controls"]["t"]:
            pr = Probe(net, codec, sched, p, target, contexts_pre, cfg, device, z, int(t))
            ctx = C.context_pair(contexts_pre, base_name)
            st0 = pr.state()
            base = pr.x0(pr.rows(st0, req, zero), ctx, st0)
            head = {"TRAIN": alias, "z": z, "t": int(t), "h": h}
            for stream in ("image", "label"):
                for switches, label in (({}, ""), ({"bypass": True}, " · bypass"), ({"local_off": True}, " · tắt local"),
                                        ({"global_off": True}, " · tắt global")):
                    out, ref = noise_swap(pr, hybrid, stream, st0, req, zero, ctx, switches)
                    ch = pr.change(out, ref)
                    other = "label" if stream == "image" else "image"
                    rows.append({**head, "can thiệp": f"đổi nhiễu {stream}{label}",
                                 f"tự {stream}": ch[f"latent_rms_{stream}"], f"chéo → {other}": ch[f"latent_rms_{other}"],
                                 "I_rms_F": ch["I_rms_F"], "label_rms_F": ch["label_rms_F"], "oracle": True})
            for switches, name in (({"bypass": True}, "bypass 16 JCA"), ({"local_off": True}, "tắt 10 local"),
                                   ({"global_off": True}, "tắt 6 global")):
                with hybrid.switched(**switches):
                    changed = pr.x0(pr.rows(st0, req, zero), ctx, st0)
                rows.append({**head, "can thiệp": name, **pr.change(changed, base), "oracle": True})
            other = "H0" if base_name == "H1" else "H1"
            for name, changed in (
                    ("đảo prompt H0/H1 giữ kênh h", pr.x0(pr.rows(st0, req, zero), C.context_pair(contexts_pre, other),
                                                          st0)),
                    ("đảo h giữ text", pr.x0(pr.rows(st0, RC.scenario_request(other, cfg), zero), ctx, st0)),
                    ("đảo hai lát kề", pr.x0(swap_neighbours(pr.rows(st0, req, zero)), ctx, st0))):
                rows.append({**head, "can thiệp": name, **pr.change(changed, base), "oracle": True})
            if "D_Y" in p.priors:
                dy = RC.scenario_request("D_Y", cfg)
                prior = torch.zeros(p.g.shape)
                full = p.priors["D_Y"]
                ctx_dy = C.context_pair(contexts_pre, "D_Y")
                with_cue = pr.x0(pr.rows(st0, dy, full), ctx_dy, st0)
                without = pr.x0(pr.rows(st0, dy, prior), ctx_dy, st0)
                rows.append({"TRAIN": alias, "z": z, "t": int(t), "h": 1, "can thiệp": "xóa cue giữ D_Y",
                             **pr.change(without, with_cue), "cue trên lát": float(full[pr.k].sum()), "oracle": True})
        say(f"Đối chứng {alias} xong · lát {z} · h {h}")
    bad = [r for r in rows if "bypass" in r["can thiệp"] and "đổi nhiễu" in r["can thiệp"]
           and max(v for k, v in r.items() if k.startswith("chéo")) > 1e-4]
    return rows, {"bypass_cross_max": max((v for r in rows if "bypass" in r["can thiệp"] and "đổi nhiễu"
                                           in r["can thiệp"] for k, v in r.items() if k.startswith("chéo")),
                                          default=None),
                  "bypass_not_isolated": len(bad)}


def noise_swap(pr, hybrid, stream, st0, req, zero, ctx, switches):
    """x0_hat with the noise of ``stream`` replaced inside g, and the reference, under the same switches."""
    st = pr.state(swap=stream)
    with hybrid.switched(**switches):
        ref = pr.x0(pr.rows(st0, req, zero), ctx, st0)
        out = pr.x0(pr.rows(st, req, zero), ctx, st)
    return out, ref


def swap_neighbours(rows):
    """Columns z-1 (4:8) and z+1 (8:12) exchanged on both rows."""
    return torch.cat([rows[:, :4], rows[:, 8:12], rows[:, 4:8], rows[:, 12:]], dim=1)


def check_people(cfg, manifest):
    CM.require(sorted(cfg["controls"]["people"]) == sorted(cfg["sampling"]["aux_people"]),
               "The control people must be the four fixed people")
    CM.require(all(a in manifest["cases"] for a in cfg["controls"]["people"]), "Unknown control person")
