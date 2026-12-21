"""Append-only copies to a mounted Drive. Never replace a remote path or trust an unsealed directory."""
from __future__ import annotations

import hashlib
import shutil
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from .k1r041_data import log


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def _write_once(src, dest, expected):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as inp, dest.open("xb") as out:
        shutil.copyfileobj(inp, out, length=2**20)
    for delay in (0, 1, 3, 6):
        time.sleep(delay)
        try:
            if sha(dest) == expected:
                return
        except FileNotFoundError:
            continue
    raise OSError(f"Drive copy could not be verified: {dest.name}")


class Store:
    """One writer. A fresh UUID for every attempt, a hashed receipt after all payloads."""
    def __init__(self, remote, local, identity):
        self.remote, self.local, self.identity = Path(remote), Path(local), identity
        self.local.mkdir(parents=True, exist_ok=True)

    def find(self, name, identity):
        directory = self.remote / name
        # A truncated receipt can be left by a runtime interruption.
        # Only the marker created after reading it back commits this attempt.
        sealed = [p.parent / f"OK-{p.stem}.tsv" for p in directory.glob("*/*.ready")]
        if not sealed:
            return None
        if len(sealed) > 1:
            raise RuntimeError(f"{name} has conflicting completed attempts. Check for concurrent sessions.")
        receipt = sealed[0]
        if sha(receipt) != receipt.stem[3:]:
            raise OSError(f"{name} damaged receipt")
        lines = receipt.read_text(encoding="utf-8").splitlines()
        if lines[:3] != [self.identity, name, identity] or len(lines) < 4:
            raise ValueError(f"{name} belongs to a different model, input, or configuration")
        for line in lines[3:]:
            expected, relative = line.split("\t")
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts or sha(receipt.parent / path) != expected:
                raise OSError(f"{name} unverified payload {path.name}")
        return receipt.parent

    def publish(self, name, identity, source):
        if self.find(name, identity) is not None:
            raise FileExistsError(f"Already committed {name}")
        folder = self.remote / name / uuid4().hex[:16]
        lines = [self.identity, name, identity]
        for path in sorted(p for p in source.rglob("*") if p.is_file()):
            relative = path.relative_to(source).as_posix()
            h = sha(path)
            _write_once(path, folder / relative, h)
            lines.append(h + "\t" + relative)
        if len(lines) == 3:
            raise ValueError("Empty commit")
        # Use a new file, never a Drive .partial -> final rename.
        raw = ("\n".join(lines) + "\n").encode()
        stamp = "OK-" + hashlib.sha256(raw).hexdigest() + ".tsv"
        receipt = source / stamp
        receipt.write_bytes(raw)
        _write_once(receipt, folder / stamp, stamp[3:-4])
        marker = folder / (stamp[3:-4] + ".ready")
        with marker.open("xb") as stream:
            stream.write(stamp.encode("ascii"))
        if marker.read_bytes() != stamp.encode("ascii"):
            raise OSError(f"Cannot verify Drive marker for {name}")
        log(f"Drive đã đọc lại và xác minh {name}")
        return folder

    def work(self):
        return tempfile.TemporaryDirectory(dir=self.local)

    def latest(self, identity):
        root = self.remote / "checkpoints"
        names = sorted((p.name for p in root.glob("*") if p.name.isdecimal()), reverse=True)
        for name in names:
            folder = self.find(f"checkpoints/{name}", identity)
            if folder:
                return int(name), folder / "weights.pt"
        return 0, None
