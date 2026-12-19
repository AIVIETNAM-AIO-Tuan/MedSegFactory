"""Locked B6/B7 configuration (contract §1, §6.1-§6.2; cards B6.4 and B7.4).

Each CLI accepts exactly one arm. Everything that identifies the arm (tag, card, policy, runtime folders, Drive
path, CLI) must equal the constants below, so a config edited to point at the other arm, another run or another
policy is refused before any data or GPU is touched. The shared science block of both configs must hash to
``SCIENCE_SHA256``: the two notebooks run the same experiment except for the image policy.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SCIENCE_SHA256 = "e5a76a62f0c31e88d36d3c606f1047d52a71a71dab910176cfcbe752191f34d6"

ARMS = {
    "B6": {
        "experiment": "EXP-2026-036",
        "tag": "EXP-2026-036_B6_r1",
        "card": "experiments/registry/EXP-2026-036.md",
        "cli": "scripts/run_msf3d_036.py",
        "policy": {"image_policy": "global", "image_loss": "all", "label_policy": "roi_F", "grid": "native",
                   "backbone": "HYBRID16"},
        "runtime": {"repo": "/content/msf036_b6_repo", "local": "/content/msf036_b6_local",
                    "hf": "/content/msf036_b6_hf"},
        "drive": {"run": ["RHUH-GBM", "EXP-2026-036", "EXP-2026-036_B6_r1"]},
    },
    "B7": {
        "experiment": "EXP-2026-037",
        "tag": "EXP-2026-037_B7_r1",
        "card": "experiments/registry/EXP-2026-037.md",
        "cli": "scripts/run_msf3d_037.py",
        "policy": {"image_policy": "pre_anchor_F", "image_loss": "roi_F", "label_policy": "roi_F", "grid": "native",
                   "backbone": "HYBRID16"},
        "runtime": {"repo": "/content/msf037_b7_repo", "local": "/content/msf037_b7_local",
                    "hf": "/content/msf037_b7_hf"},
        "drive": {"run": ["RHUH-GBM", "EXP-2026-037", "EXP-2026-037_B7_r1"]},
    },
}
KEYS = frozenset({"experiment", "tag", "arm", "card", "cli", "policy", "runtime", "drive", "science"})
POLICY_OF = {"B6": ("global", "all"), "B7": ("pre_anchor_F", "roi_F")}


class ConfigError(ValueError):
    """A config that does not belong to this arm, this tag or the shared science lock."""


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def sha256_of(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ConfigError(f"Duplicate keys in config: {sorted(k for k in set(keys) if keys.count(k) > 1)}")
    return dict(pairs)


def path_of(repo, arm):
    if arm not in ARMS:
        raise ConfigError(f"Unknown arm {arm!r}; this package only runs B6 or B7")
    return Path(repo) / "configs" / "experiments" / f"{ARMS[arm]['experiment']}.json"


def other(arm):
    return {"B6": "B7", "B7": "B6"}[arm]


def validate(cfg, arm):
    """Refuse anything but the locked config of ``arm`` (cards B6.4/B7.4: policy, tag, folders, no switch flag)."""
    if arm not in ARMS:
        raise ConfigError(f"Unknown arm {arm!r}")
    if not isinstance(cfg, dict) or set(cfg) != KEYS:
        extra = sorted(set(cfg) - KEYS) if isinstance(cfg, dict) else []
        raise ConfigError(f"Config keys differ from the locked set (extra {extra}); no switch or override flags")
    if cfg["arm"] != arm:
        raise ConfigError(f"This CLI runs {arm} only; the config is for {cfg['arm']!r}")
    expected = ARMS[arm]
    image, loss = POLICY_OF[arm]
    policy = cfg["policy"]
    if not isinstance(policy, dict) or policy.get("image_policy") != image or policy.get("image_loss") != loss:
        raise ConfigError(f"{arm} requires image_policy={image} and image_loss={loss}; "
                          f"got {policy.get('image_policy') if isinstance(policy, dict) else policy!r}")
    for key in ("experiment", "tag", "card", "cli", "policy", "runtime", "drive"):
        if cfg[key] != expected[key]:
            raise ConfigError(f"{arm} {key} differs from the locked card value: {cfg[key]!r}")
    run = cfg["drive"]["run"]
    if run[-1] != cfg["tag"] or run[-2] != cfg["experiment"]:
        raise ConfigError("The Drive output must be this arm's own run folder")
    if sha256_of(cfg["science"]) != SCIENCE_SHA256:
        raise ConfigError("The shared science block differs from the B6/B7 lock; a change needs a new tag")
    return cfg


def load(repo, arm):
    path = path_of(repo, arm)
    cfg = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates)
    return validate(cfg, arm)


def check_tag(tag, arm):
    if tag != ARMS[arm]["tag"]:
        raise ConfigError(f"{arm} runs only under {ARMS[arm]['tag']}, not {tag!r}")
    return tag


SAFE_NAME = re.compile(r"[A-Za-z0-9_.+=-]+")


def safe_name(name):
    """Drive/local payload names: no path tricks and never a source patient ID."""
    if not SAFE_NAME.fullmatch(name) or name in (".", "..") or re.search(r"RHUH-\d+", name, re.IGNORECASE):
        raise ConfigError(f"Unsafe payload name {name!r}")
    return name
