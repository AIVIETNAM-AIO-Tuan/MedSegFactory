"""Science and code locks of the native24 package, computed without torch (worker and notebook kernel agree).

science_lock = SHA-256 of {science block hash, the science modules (LF-normalised), parent code lock, arm, policy};
a different science lock means another experiment (a new tag). code_lock adds every module of the package; a
different code lock with an equal science lock is recorded as CODE_CHANGED and does not stop a resume.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from . import config as C

SCIENCE_FILES = ("policies.py", "scope.py", "fit.py", "sample.py", "probe.py", "schedule24.py", "cache.py",
                 "config.py", "roster.py")
METRIC_FILES = ("metrics.py",)
HERE = Path(__file__).resolve().parent


def normalized_hash(path):
    """SHA-256 of a text file with LF line ends (a CRLF checkout hashes the same)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def science_files(here=HERE):
    return {n: normalized_hash(Path(here) / n) for n in SCIENCE_FILES}


def code_files(here=HERE):
    return {p.name: normalized_hash(p) for p in sorted(Path(here).glob("*.py"))}


def science_lock(cfg, here=HERE):
    return C.sha256_of({"science": C.SCIENCE_SHA256, "files": science_files(here),
                        "parent": cfg["science"]["parent"]["exp034_code_lock"], "arm": cfg["arm"],
                        "policy": cfg["policy"]})


def shared_lock(cfg, here=HERE):
    """The arm-independent part of the science lock (§8.4 "config chung"): equal in B6 and B7 by design."""
    return C.sha256_of({"science": C.SCIENCE_SHA256, "files": science_files(here),
                        "parent": cfg["science"]["parent"]["exp034_code_lock"]})


def package_lock(here=HERE):
    """Every module of the package, arm-independent (§8.4 "phần mềm"): the two arms compare it directly."""
    return C.sha256_of(code_files(here))


def metric_lock(here=HERE):
    """Scoring code (outside the science lock: a metric fix after training is recorded, not a new run)."""
    return C.sha256_of({n: normalized_hash(Path(here) / n) for n in METRIC_FILES})


def code_lock(cfg, here=HERE):
    return C.sha256_of({"science_lock": science_lock(cfg, here), "code": code_files(here)})
