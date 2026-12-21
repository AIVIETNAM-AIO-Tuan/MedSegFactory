"""R1 (EXP-2026-043) configuration: load, validate and expose the locked values of the card."""
from __future__ import annotations

import json
from pathlib import Path

from ..r12 import common as CM

CONFIG = "configs/experiments/EXP-2026-043.json"
TAG = "EXP-2026-043_R1_r1"
EXP041_DIGEST = "113443566b8b5e3af5c294283fd38983d430abbf28a0d727b472873a1808e226"
PIN = "dedb42af23f4e9fef10b8b89a8be8fb58e465381"
CHANNELS = 34
SCENARIOS = ("H0", "H1", "D_Y", "D_X", "D_L")


def load(repo):
    path = Path(repo) / CONFIG
    cfg = json.loads(path.read_text(encoding="utf-8"))
    validate(cfg)
    return cfg


def validate(cfg):
    req = CM.require
    req(cfg["experiment"] == "EXP-2026-043" and cfg["tag"] == TAG and cfg["pin"] == PIN, "Wrong R1 config identity")
    req(cfg["exp041_digest"] == EXP041_DIGEST, "EXP041 package digest differs")
    lay = cfg["layout"]
    req(lay["noisy"] == [0, 4] and lay["neighbours"] == [4, 12] and lay["clean_B_PRE"] == [12, 20]
        and lay["maps"] == [20, 26] and lay["prior"] == 26 and lay["constants"] == [27, 34] and lay["g_channel"] == 24,
        "The 34-column layout differs from card §3.2")
    req(cfg["model"]["in_channels"] == CHANNELS and cfg["model"]["parameters"] == 946352644, "conv_in plan differs")
    t = cfg["train"]
    req(t["rounds"] * 12 == t["updates"] == 1200 and t["persons_per_update"] * t["slices_per_person"]
        == t["examples_per_update"] == 8, "Training budget differs from card §4")
    req(set(t["microbatches"]) == {1, 2, 4}, "Microbatches must be 1/2/4")
    d = cfg["diffusion"]
    req(d["train_timesteps"] == 1000 and d["ddim_steps"] == 50 and d["eta"] == 0 and d["cfg"] == 1
        and d["steps_offset"] == 1 and d["clip_sample"] is False and d["set_alpha_to_one"] is False,
        "Diffusion settings differ from card §3.4")
    s = cfg["sampling"]
    req(s["pairs_main"] == 48 and s["pairs_aux"] == 28, "Sampling plan differs from card §5.1")
    return cfg


def scenario_request(name, cfg):
    """(h, known, count code, size rep mm, direction ZYX) of a sampling scenario (card §3.3, §5.1)."""
    if name == "H0":
        return {"h": 0, "known": 0, "count": 0, "size": 0, "direction": [0, 0, 0], "name": name}
    if name == "H1":
        return {"h": 1, "known": 0, "count": 0, "size": 0, "direction": [0, 0, 0], "name": name}
    spec = cfg["sampling"]["aux_scenarios"][name]
    return {"h": 1, "known": 1, "count": int(spec["count"]), "size": int(spec["size"]),
            "direction": direction_vector(spec["direction"]), "name": name}


def direction_vector(code):
    """'+Y' -> [0, 1, 0] in ZYX; '0' -> zeros."""
    if code == "0":
        return [0, 0, 0]
    axis = "ZYX".index(code[1])
    out = [0, 0, 0]
    out[axis] = 1 if code[0] == "+" else -1
    return out


def direction_code(vector):
    vector = [int(v) for v in vector]
    if not any(vector):
        return "0"
    axis = next(i for i, v in enumerate(vector) if v)
    return ("+" if vector[axis] > 0 else "-") + "ZYX"[axis]
