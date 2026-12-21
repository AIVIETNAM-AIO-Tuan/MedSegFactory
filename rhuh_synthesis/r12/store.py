"""Drive storage of one R1/R2 run through the Drive API (runtime contract §6; user rule: writes by folder ID with the
server MD5, requests 0.5 s apart, quota refusals waited out — ``drive_api._request`` via ``native24.storage``).

Each phase of a run is one folder of ``native24.storage`` seal chains (parts, index, seal written last), so a file
name is immutable, a half-written upload is never visible, two writers show up as a FORK and duplicates of a name are
refused instead of guessed. Inputs (EXP001 exports, EXP034 codec, EXP041 K1 backgrounds and R0 pairs) are only READ
through the mount; nothing is ever written through the mount.
"""
from __future__ import annotations

import time
from pathlib import Path

from ..native24 import storage as S
from . import common as CM

STORE_VERSION = "r12-store-v1"
PART_BYTES = 1 << 30


def phase_identity(tag, phase):
    return {"store": STORE_VERSION, "tag": tag, "phase": phase}


class LockedTransport:
    """Every Drive call of this session behind one lock (the API client is not thread-safe)."""

    def __init__(self, transport):
        import threading

        self._t = transport
        self.lock = threading.RLock()

    def __getattr__(self, name):
        attr = getattr(self._t, name)
        if not callable(attr):
            return attr

        def call(*args, **kwargs):
            with self.lock:
                return attr(*args, **kwargs)
        return call


def google_transport():
    """The Drive API with the Colab user's credentials (``google.colab.auth.authenticate_user`` first)."""
    from ..native24.cli import google_transport as make

    return make()


class DriveRun:
    """The phase stores of ``names`` (e.g. RHUH-GBM/EXP-2026-043/EXP-2026-043_R1_r1) for one tag."""

    def __init__(self, transport, names, tag, *, part_bytes=PART_BYTES, say=print, wait=time.sleep):
        CM.require(transport is not None, "The Drive API is required to write (authenticate in the notebook)")
        self.t = transport if isinstance(transport, LockedTransport) else LockedTransport(transport)
        self.names, self.tag = list(names), tag
        self.part_bytes, self.say, self.wait = int(part_bytes), say, wait
        self._run = None
        self._stores = {}

    def run_folder(self, create=False):
        if self._run is None:
            self._run = S.resolve(self.t, self.names, create_last=2 if create else 0)
            CM.require(self._run is not None or not create, f"{'/'.join(self.names[:1])} is not visible through the "
                                                             "Drive API (the RHUH-GBM folder must exist)")
        return self._run

    def store(self, phase, create=True):
        if phase not in self._stores:
            run = self.run_folder(create=create)
            if run is None:
                return None
            fid = S.resolve(self.t, [phase], root=run, create_last=1 if create else 0)
            if fid is None:
                return None
            self._stores[phase] = S.ApiStore(self.t, fid, phase_identity(self.tag, phase),
                                             part_bytes=self.part_bytes, say=self.say, wait=self.wait)
        return self._stores[phase]

    def sealed(self, phase):
        """(revision, files {rel: entry}, items) of a phase; (0, {}, {}) when nothing is sealed."""
        st = self.store(phase, create=False)
        if st is None:
            return 0, {}, {}
        rev, _, files, items = st.settled()
        return rev, files, items

    def commit(self, phase, files, note=None, session=None):
        st = self.store(phase, create=True)
        return st.commit({rel: Path(p) for rel, p in files.items()}, note=note, session=session)

    def fetch(self, phase, rel, dest, files=None, items=None):
        st = self.store(phase, create=False)
        CM.require(st is not None, f"No sealed {phase} folder on Drive")
        if files is None:
            _, _, files, items = st.settled()
        return st.fetch(rel, dest, files, items)

    def read_json(self, phase, rel, files=None, items=None):
        st = self.store(phase, create=False)
        CM.require(st is not None, f"No sealed {phase} folder on Drive")
        return st.read_json(rel, files, items)


def local_matches(path, entry):
    """True when the local file has the sealed size and SHA-256 (never trusts mtime)."""
    path = Path(path)
    return path.is_file() and path.stat().st_size == entry["size"] and CM.file_sha256(path) == entry["sha256"]
