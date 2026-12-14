"""The frozen architecture spec of EXP-2026-029 (``docs/msf3d/architecture.json``) and the vendored 2D sources it pins.

The spec is a graph reference, not a run config (card §9): the code compares names, shapes, order, parameter counts
and skips with it. The file is pinned by its SHA-256 (LF bytes); the upstream MSF files it lists are pinned by their
LF-normalised SHA-256.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SPEC_PATH = "docs/msf3d/architecture.json"
SPEC_SHA256 = "3f38e9cbf3b932117a20f0cd46b57549c30046c4c4e9ebac55d4868f83dfb258"
CARD_PATH = "experiments/registry/EXP-2026-029.md"
SOURCE_COMMIT = "ffdda33dbcca7049c66c0bed4f00aa60b72fbcc4"


class SpecError(ValueError):
    """The spec or a pinned upstream file differs from what the code was written against."""


def _lf_sha256(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def load_spec(repo_root):
    """The architecture spec as a dict, after checking its SHA-256 (LF bytes)."""
    path = Path(repo_root) / SPEC_PATH
    digest = _lf_sha256(path)
    if digest != SPEC_SHA256:
        raise SpecError(f"{SPEC_PATH} hashes to {digest[:12]}, expected {SPEC_SHA256[:12]}")
    spec = json.loads(path.read_text(encoding="utf-8"))
    if spec.get("id") != "EXP-2026-029" or spec.get("runner_config") is not False:
        raise SpecError("The spec is not EXP-2026-029's graph reference")
    return spec


def verify_upstream(repo_root, spec):
    """Problems (empty when clean) of the vendored MSF files against the spec's LF hashes (``verify_design.py`` rule:
    text read as UTF-8 with an optional BOM, then hashed as UTF-8)."""
    problems = []
    for name, expected in spec["source"]["upstream_file_hashes_lf"].items():
        path = Path(repo_root) / name
        if not path.is_file():
            problems.append(f"{name} is missing")
            continue
        digest = hashlib.sha256(path.read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest()
        if digest != expected:
            problems.append(f"{name} hashes to {digest[:12]}, expected {expected[:12]}")
    return problems


def site_keys(spec):
    """The 16 JCA source keys in site order 1..16."""
    sites = sorted(spec["sites"], key=lambda s: s["index"])
    if [s["index"] for s in sites] != list(range(1, 17)):
        raise SpecError("The spec does not list sites 1..16")
    return [s["source_key"] for s in sites]
