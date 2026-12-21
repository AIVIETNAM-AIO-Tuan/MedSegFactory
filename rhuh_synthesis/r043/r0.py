"""R0 reference pairs (card EXP043 §2.6): the EXP041 step-2,400 outputs of the same 24 K1 backgrounds.

Read: the EXP041 receipt store (through the mount, read-only) ``generated/<TR>`` with identity digest([source, weights,
alias]) (source = digest of the TRAIN roster, the 24 [export SHA, PRE lock, base SHA, coverage SHA] and the soft-cavity
SHA; weights = the step-2,400 weights SHA), then every field EXP041 itself checks (alias, step, presence, source hash,
seed, tag) and the affine, F and coverage of the case. Else the sealed copy in the separate R0 reference folder.
Missing pairs are regenerated, only those, with the EXP041 code and the SHA-checked checkpoint 2,400, exported locally
and sealed in the separate reference folder (never in the EXP041 run, never through the mount). Without R0 the R1
absolute results stay valid and the paired comparisons are NA.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..r12 import common as CM
from ..r12 import data as D

EXP041_CONFIG = "configs/experiments/EXP-2026-041.json"


def exp041_cfg(repo):
    cfg = json.loads((Path(repo) / EXP041_CONFIG).read_text(encoding="utf-8"))
    CM.require(cfg["tag"] == D.RUN_041[1] and cfg["arm"] == "HYBRID16", "Unexpected EXP041 config")
    return cfg


def identity(source, weights, alias):
    return CM.digest041([source, weights, alias])


def check_pair(z, item, coverage, ident, cfg041):
    expected = {"alias": item.alias, "step": cfg041["updates"], "source_hash": ident, "seed": cfg041["sample_seed"],
                "tag": cfg041["tag"]}
    for h, data in enumerate(z):
        bad = [k for k, v in expected.items() if data[k].item() != v]
        CM.require(not bad and data["presence"].item() == h, f"{item.alias} R0 h{h}: fields {bad} differ")
        CM.require(np.array_equal(data["affine"], item.affine) and np.array_equal(data["edit_mask"], item.F)
                   and np.array_equal(data["coverage"], coverage), f"{item.alias} R0 h{h}: affine/F/coverage differ")
    return [(d["generated_mri"], d["generated_mask"]) for d in z]


def find_exp041(home, local, item, coverage, ident, cfg041):
    from ..k1r041_output import load_export
    from ..k1r041_store import Store

    store = Store(Path(home).joinpath(*D.RUN_041), Path(local), D.PARENT_041)
    folder = store.find(f"generated/{item.alias}", ident)
    if folder is None:
        return None, None
    pair = [load_export(folder / f"h{h}", verify_nifti=False) for h in (0, 1)]
    return check_pair(pair, item, coverage, ident, cfg041), {"where": "EXP041", "attempt": folder.name}


def find_local(folder, item, coverage, ident, cfg041):
    from ..k1r041_output import load_export

    folder = Path(folder)
    if not all((folder / f"h{h}" / "generated.npz").is_file() for h in (0, 1)):
        return None
    pair = [load_export(folder / f"h{h}", verify_nifti=True) for h in (0, 1)]
    return check_pair(pair, item, coverage, ident, cfg041)


def checkpoint_2400(home, cfg, local):
    """Path of the sealed EXP041 step-2,400 weights whose SHA-256 is the locked one (read through the mount)."""
    from ..k1r041_store import Store, sha

    store = Store(Path(home).joinpath(*D.RUN_041), Path(local), D.PARENT_041)
    root = store.remote / "checkpoints" / f"{int(cfg['parent']['r0_step']):06d}"
    for attempt in sorted(p for p in root.glob("*") if p.is_dir()):
        ready = list(attempt.glob("*.ready"))
        path = attempt / "weights.pt"
        if ready and path.is_file() and sha(path) == cfg["parent"]["r0_weights_sha256"]:
            return path
    return None


def regenerate(model, item, base, coverage, cfg041, device, folder, ident):
    """EXP041 ``sample`` + ``export`` for one case into a local folder (h0, h1)."""
    from ..k1r041_data import Inputs
    from ..k1r041_output import export
    from ..k1r041_sample import sample

    x = Inputs(item.alias, item.pre, np.asarray(base, np.float32), np.asarray(coverage, bool), item.K0, item.F,
               item.alpha, item.tiles.copy(), item.affine.copy())
    _, outputs = sample(model, x, cfg041, device)
    folder = Path(folder)
    for h, (image, labels) in enumerate(outputs):
        CM.require(np.array_equal(image[~x.edit], x.base[~x.edit]), f"{item.alias}: R0 base changed outside F")
        export(folder / f"h{h}", image, labels, x.affine, x.edit, x.coverage, alias=item.alias,
               seed=cfg041["sample_seed"], presence=h, tag=cfg041["tag"], step=cfg041["updates"], source_hash=ident)
    return outputs


def load_model(path, cfg041, device):
    import torch

    from ..k1r041_model import build_model

    saved = torch.load(path, map_location="cpu", weights_only=True)
    CM.require(saved["step"] == cfg041["updates"] and saved["config"] == cfg041, "Wrong EXP041 checkpoint")
    model = build_model(seed=cfg041["seed"], width=cfg041["width"]).to(device)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval()
