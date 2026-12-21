"""EXP-2026-044 (R2) configuration: load, validate and derive the four training sets.

The folds are locked before any optimizer (card §2): FULL learns all 24; OOF-A/B/C each learn the 16 persons outside
their fold of 8 and write backgrounds only for those 8. Every person gets exactly one out-of-fold background.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..r12 import common as CM

CONFIG = "configs/experiments/EXP-2026-044.json"
TAG = "EXP-2026-044_R2_r1"
MODELS = ("FULL", "OOF-A", "OOF-B", "OOF-C")
ALIASES = tuple(f"TR{i:02d}" for i in range(1, 25))
CODE_FILES = ("config.py", "inputs.py", "model.py", "merge.py", "train.py", "score.py", "output.py", "tasks.py",
              "plan.py")


def load(repo):
    path = Path(repo) / CONFIG
    cfg = json.loads(path.read_text(encoding="utf-8"))
    validate(cfg)
    return cfg


def config_sha256(cfg):
    return CM.sha256_of(cfg)


def code_sha256(here=None):
    """SHA-256 over the LF bytes of the r044 modules (part of every checkpoint identity)."""
    here = Path(here or Path(__file__).resolve().parent)
    h = hashlib.sha256()
    for name in CODE_FILES:
        data = (here / name).read_bytes().replace(b"\r\n", b"\n")
        h.update(name.encode() + b"\0" + hashlib.sha256(data).hexdigest().encode() + b"\n")
    return h.hexdigest()


def train_set(cfg, model):
    CM.require(model in cfg["models"], f"Unknown model {model}")
    exclude = set(cfg["models"][model]["exclude"])
    return tuple(a for a in ALIASES if a not in exclude)


def output_set(cfg, model):
    """Persons whose background this model writes: all 24 for FULL, its 8 held-out persons for an OOF model."""
    CM.require(model in cfg["models"], f"Unknown model {model}")
    if model == "FULL":
        return ALIASES
    return tuple(a for a in ALIASES if a in set(cfg["models"][model]["exclude"]))


def oof_model_of(cfg, alias):
    hits = [m for m in MODELS[1:] if alias in cfg["models"][m]["exclude"]]
    CM.require(len(hits) == 1, f"{alias} must belong to exactly one fold, found {hits}")
    return hits[0]


def kind_of(model):
    return "FULL" if model == "FULL" else "OOF"


def validate(cfg):
    CM.require(cfg["experiment"] == "EXP-2026-044" and cfg["tag"] == TAG, "Not the EXP-2026-044 R2 config")
    CM.require(tuple(cfg["model_order"]) == MODELS and set(cfg["models"]) == set(MODELS), "Model order differs")
    CM.require(cfg["models"]["FULL"]["exclude"] == [] and cfg["models"]["FULL"]["updates"] == 1200,
               "FULL must learn all 24 persons for 1,200 updates")
    folds = [set(cfg["models"][m]["exclude"]) for m in MODELS[1:]]
    CM.require(all(len(f) == 8 for f in folds) and set().union(*folds) == set(ALIASES)
               and sum(len(f) for f in folds) == 24, "Folds A/B/C must split TR01..TR24 into three groups of 8")
    positive = set(cfg["data"]["positive"])
    for m in MODELS[1:]:
        CM.require(cfg["models"][m]["updates"] == 800, f"{m} must run 800 updates")
        n = len(positive & set(cfg["models"][m]["exclude"]))
        CM.require(n == cfg["fold_positives"][m], f"{m} holds {n} positives, locked {cfg['fold_positives'][m]}")
    t = cfg["train"]
    rounds, per = t["rounds"], t["persons_per_update"]
    for m in MODELS:
        n = len(train_set(cfg, m))
        CM.require(rounds * n % per == 0 and rounds * n // per == cfg["models"][m]["updates"],
                   f"{m}: {rounds} rounds x {n} persons / {per} != {cfg['models'][m]['updates']} updates")
    CM.require(sum(cfg["models"][m]["updates"] for m in MODELS) == t["total_updates"] == 3600, "Total updates")
    CM.require(tuple(cfg["inputs"]["tile"]) == (16, 48, 48) and tuple(cfg["inputs"]["stride"]) == (8, 24, 24),
               "EXP022 tile/stride differ")
    CM.require(tuple(cfg["unet"]["widths"]) == (16, 32, 64, 128) and cfg["unet"]["parameters"] == 1461585,
               "UNet widths or parameter count differ")
    CM.require(sorted(t["microbatches"]) == [1, 2, 4] and t["start_microbatch"] == 4, "Microbatch levels differ")
    return cfg
