"""R1 fixed probes and free previews during training (runtime §5).

Probe (TARGET-AWARE, never an inference result): TR01/TR02 on the slice with the largest PRE K0 area (ties: lowest
z), plus a separate oracle table on TR09 for the slices that touch the 3- and 41-voxel ID3 pieces. At t = 981 / 501 /
101: q(TRAIN target, t) with a fixed noise field (seed 11), one forward, eps error and x0_hat error on g for both rows,
then the decoded clean estimate: I = B + alpha·(RAW - B), E_W = mean_W max(I - POST, 0), mean I on W, the W denominator,
ID3 Dice / precision / recall against the target ID3 on Omega and the generated ID3 voxels.

Preview (FREE GENERATION from PRE): TR01/TR02 × H0/H1, seed 11, a window of 9 consecutive slices around the largest
PRE K0 slice shifted into the frame; slices outside the window are anchored at the same t (local diagnostic with edge
effects, never compared with whole-case scores). x0_hat is kept at DDIM steps 1/10/25/40/50; steps 1 and 50 are shown.
Readings: E_W, P95 of the positive residual on W, SSIM (full 7³ windows in Omega of the window), MAE, ID3 voxels, the
inside/outside contrast of the generated label and the ID3 voxels generated with h = 0. Warnings: W brighter than the
background and rising over two milestones, or the same empty ID3 for both h.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from ..r12 import common as CM
from . import cache as C
from . import codec as K
from . import condition as RCN
from . import figures as FG
from . import sample as SP
from . import train as T

PROBE_SEED = 11


def k0_slice(person):
    k0 = person.arrays["K0"]
    areas = k0.sum(axis=(1, 2))
    return int(person.arrays["slices"][int(np.argmax(areas))])


def window(person, size=9):
    z = k0_slice(person)
    lo = min(max(z - size // 2, 0), person.depth - size)
    return list(range(lo, lo + size)), z


def oracle_slices(data, alias):
    """One slice per 3- and 41-voxel piece of TR09: the slice with most voxels of the piece in F (ties: lowest z)."""
    rec = data.targets[alias][2]
    out = []
    for piece in rec["pieces"]:
        if piece["voxels"] in (3, 41) and piece["slices"]:
            best = int(np.argmax(piece["slice_voxels"]))  # first maximum = lowest z (slices ascend)
            out.append({"piece": piece["piece"], "voxels": piece["voxels"], "z": int(piece["slices"][best]),
                        "slices": piece["slices"]})
    return out


def _overlap(pred, ref):
    ng, nr = int(pred.sum()), int(ref.sum())
    hit = int((pred & ref).sum())
    return (2 * hit / (ng + nr) if ng + nr else None, hit / ng if ng else None, hit / nr if nr else None)


class Probe:
    def __init__(self, ctx, cfg, codec, data, layout, manifest):
        self.ctx, self.cfg, self.codec, self.data = ctx, cfg, codec, data
        self.out = ctx.phase_dir("train") / "probe"
        self.out.mkdir(parents=True, exist_ok=True)
        self.contexts_pre = C.load_contexts(layout, manifest, "pre")
        self.history_path = self.out / "preview_history.json"
        self.reload()

    def reload(self):
        """Re-read the preview history (after a checkpoint restored its snapshot)."""
        self.history = CM.read_json(self.history_path) if self.history_path.is_file() else {}

    # ------------------------------------------------------------------------------------------- probes ----
    @torch.no_grad()
    def probes(self, trainer, step):
        sc = self.cfg["schedule"]
        was = trainer.net.training
        trainer.net.eval()
        rng = torch.get_rng_state()
        try:
            rows, oracle = [], []
            cells = []
            for alias in sc["probe_cases"]:
                z = k0_slice(self.data.persons[alias])
                r, c = self._probe_slice(trainer, alias, z, "K0 lớn nhất")
                rows += r
                cells += c
            for o in oracle_slices(self.data, sc["oracle_case"]):
                r, _ = self._probe_slice(trainer, sc["oracle_case"], o["z"], f"mảnh {o['voxels']} voxel")
                oracle += r
            self.ctx.table(rows, f"Probe bước {step} · BIẾT ĐÍCH (q(đích TRAIN, t), không phải ảnh sinh) · "
                                 "x̂₀ và ε trên g")
            self.ctx.table(oracle, f"Probe oracle TR09 bước {step} · lát chạm mảnh 3/41 voxel · biết đích")
            path = FG.grid(self.out / f"probe_{step:06d}.png", cells,
                           f"R1 probe bước {step} · ước lượng sạch x̂₀ từ đích TRAIN cộng nhiễu",
                           note="BIẾT ĐÍCH · oracle · không phải kết quả sinh" + (" · bước 0 chưa học" if step == 0
                                                                                  else ""))
            self.ctx.image(path)
            with open(self.out / "probes.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "rows": rows, "oracle": oracle}, default=float) + "\n")
        finally:
            torch.set_rng_state(rng)
            if was:
                trainer.net.train()

    def _probe_slice(self, trainer, alias, z, why):
        p = self.data.persons[alias]
        arr = self.data.targets[alias][1]
        rows, cells = [], []
        for t in self.cfg["schedule"]["probe_t"]:
            ex = T.make_example(self.data, trainer.sched, alias, z, int(t), PROBE_SEED, False)
            pred = trainer.net(ex.rows, torch.tensor([ex.t]), torch.stack([ex.contexts[0], ex.contexts[1]]),
                               trainer.device)
            pred = torch.stack([pred[0], pred[1]])
            g = ex.g2d.to(pred.device)
            err = (pred - ex.eps.to(pred.device)).square().mean(dim=1)
            x0 = trainer.sched.x0_of(ex.x_t.to(pred.device), pred, int(t))
            x0 = torch.where(g[None, None], x0, ex.anchor.to(pred.device))
            tt = self.data.targets[alias][0]
            k = p.index(z)
            target = torch.stack([tt["z_image"][:, k], tt["z_label"][:, k]]).to(pred.device)
            rmse = (x0 - target).square().mean(dim=1)
            img, ids = self._decode(x0, p)
            row = p.row_of[z]
            image = p.arrays["B"][row] + p.arrays["alpha"][row] * (img - p.arrays["B"][row])
            w, omega = arr["W"][row], arr["omega"][row]
            post = arr["post"][row]
            ref3 = arr["id3"][row] & omega
            gen3 = (ids == 3) & omega
            d, pr, rc = _overlap(gen3, ref3)
            rows.append({"TRAIN": alias, "lát": why, "t": int(t),
                         "ε MSE ảnh/nhãn": [float(err[0][g].mean()), float(err[1][g].mean())],
                         "x̂₀ RMSE ảnh/nhãn": [float(rmse[0][g].mean().sqrt()), float(rmse[1][g].mean().sqrt())],
                         "E_W": float(np.maximum(image[w] - post[w], 0).mean()) if w.any() else None,
                         "I trên W": float(image[w].mean()) if w.any() else None, "n W": int(w.sum()),
                         "Dice ID3": d, "precision": pr, "recall": rc, "ID3 sinh": int(gen3.sum()),
                         "ID3 đích": int(ref3.sum())})
            cells.append((f"{alias} t={t}", [("x̂₀ I", image, None, "mri"), ("nhãn x̂₀", image, ids, "mri"),
                                             ("POST (đích)", post, arr["id3"][row].astype(np.uint8) * 3, "mri")]))
        return rows, cells

    def _decode(self, x0, person):
        scaling = float(self.cfg["diffusion"]["scaling"])
        img, _ = K.decode_slices(self.codec, x0[0][:, None].float().cpu(), person.hw, scaling, self.ctx.device, 1,
                                 False)
        ids, _ = K.decode_slices(self.codec, x0[1][:, None].float().cpu(), person.hw, scaling, self.ctx.device, 1, True)
        return img[0], ids[0]

    # ------------------------------------------------------------------------------------------ preview ----
    @torch.no_grad()
    def preview(self, trainer, step):
        sc = self.cfg["schedule"]
        was = trainer.net.training
        trainer.net.eval()
        rng = torch.get_rng_state()
        try:
            sampler = SP.Sampler(trainer.net, self.cfg, trainer.device, batch=max(trainer.b or 1, 1))
            rows, cells, warnings = [], [], []
            for alias in sc["preview_cases"]:
                p = self.data.persons[alias]
                win, zc = window(p, int(sc["preview_band"]))
                active = [z for z in win if z in set(p.f_slices)]
                chains = []
                for name in ("H0", "H1"):
                    req = RCN.request_of_detail(None, int(name == "H1"), 0)
                    chains.append(SP.Chain(p, name, req, C.context_pair(self.contexts_pre, name), p.zero_prior(),
                                           int(sc["preview_seed"]), active))
                states = sampler.run(chains, keep_steps=tuple(sc["preview_keep"]))
                arr = self.data.targets[alias][1]
                per_h = {}
                for c, st in zip(chains, states):
                    dec = SP.decode(self.codec, c, st, self.cfg, trainer.device)
                    per_h[c.name] = self._preview_metrics(p, arr, dec)
                    shown = []
                    for k in sc["preview_show"]:
                        x0 = SP.x0_clean(c, {zc: c.keep[k]["x0"][zc]} if zc in c.keep[k]["x0"] else {})
                        if zc in x0:
                            img, ids = self._decode(torch.stack(x0[zc]), p)
                            row = p.row_of[zc]
                            shown.append((f"x̂₀ bước {k}", p.arrays["B"][row] + p.arrays["alpha"][row]
                                          * (img - p.arrays["B"][row]), ids, "mri"))
                    cells.append((f"{alias} {c.name}", shown))
                    rows.append({"TRAIN": alias, "h": c.name, **per_h[c.name]})
                warnings += self._warn(alias, step, per_h)
            self.ctx.table(rows, f"Preview bước {step} · SINH TỰ DO từ PRE · dải 9 lát quanh K0 lớn nhất · seed "
                                 f"{sc['preview_seed']} · chẩn đoán cục bộ, có hiệu ứng biên")
            path = FG.grid(self.out / f"preview_{step:06d}.png", cells,
                           f"R1 preview bước {step} · synthetic · PRE-only", note="dải 9 lát, lát ngoài dải neo cùng t")
            self.ctx.image(path)
            for w in warnings:
                self.ctx.say(f"CẢNH BÁO preview: {w}")
            CM.write_json(self.history_path, self.history)
        finally:
            torch.set_rng_state(rng)
            if was:
                trainer.net.train()

    def _preview_metrics(self, p, arr, dec):
        from ..k1r041_output import _ssim

        rows = [p.row_of[z] for z in dec["slices"]]
        b = p.arrays["B"][rows]
        image = b + p.arrays["alpha"][rows] * (dec["raw"] - b)
        post, omega, w = arr["post"][rows], arr["omega"][rows], arr["W"][rows]
        ids = dec["ids"]
        resid = image[w] - post[w]
        gen3 = (ids == 3) & omega
        inside = image[gen3].mean() if gen3.any() else None
        outside = image[(ids == 0) & omega].mean() if ((ids == 0) & omega).any() else None
        ssim = _ssim((image,), post, omega, names=("ssim",)) if omega.shape[0] >= 7 else {"ssim": None}
        return {"E_W": float(np.maximum(resid, 0).mean()) if w.any() else None,
                "P95 dư dương W": float(np.percentile(np.maximum(resid, 0), 95)) if w.any() else None,
                "I trên W": float(image[w].mean()) if w.any() else None,
                "B trên W": float(b[w].mean()) if w.any() else None,
                "SSIM": ssim.get("ssim"), "MAE Ω": float(np.abs(image[omega] - post[omega]).mean()),
                "ID3 sinh": int(gen3.sum()),
                "chênh trong−ngoài nhãn": None if inside is None or outside is None else float(inside - outside),
                "ngoài [0,1] trước clip": dec["excess"]["fraction"]}

    def _warn(self, alias, step, per_h):
        out = []
        h0 = per_h.get("H0", {})
        hist = self.history.setdefault(alias, [])
        hist.append({"step": step, "E_W": h0.get("E_W"), "I_W": h0.get("I trên W"), "B_W": h0.get("B trên W")})
        if len(hist) >= 3 and all(r["E_W"] is not None for r in hist[-3:]):
            rising = hist[-3]["E_W"] < hist[-2]["E_W"] < hist[-1]["E_W"]
            bright = hist[-1]["I_W"] is not None and hist[-1]["B_W"] is not None and hist[-1]["I_W"] > hist[-1]["B_W"]
            if rising and bright:
                out.append(f"{alias}: W sáng hơn nền và E_W tăng qua hai mốc liên tiếp (bước {hist[-2]['step']}, "
                           f"{step})")
        if per_h.get("H0", {}).get("ID3 sinh") == 0 and per_h.get("H1", {}).get("ID3 sinh") == 0:
            out.append(f"{alias}: cả H0 và H1 cho cùng nhãn ID3 rỗng trong dải")
        return out
