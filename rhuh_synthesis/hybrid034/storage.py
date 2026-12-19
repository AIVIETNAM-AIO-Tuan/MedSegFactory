"""EXP034 single-writer checkpoints for a mounted Drive.

Write local first. Publish only closed files. A snapshot consists of immutable
content-addressed parts, a hashed manifest and a zero-byte seal created last.
Interrupted uploads have no seal. A damaged sealed snapshot is an integrity
error and never triggers rollback. No rename, replacement or deletion on Drive.
Mount readback is not server confirmation. Keep the runtime until Drive syncs.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from uuid import uuid4

BLOCK = 128 << 20
IO = 4 << 20
STATE = ".exp034-local.json"
_KEY = r"([a-f0-9]{64})-([a-f0-9]{32})"
_PART = re.compile(r"part-" + _KEY + r"\.bin")
_INDEX = re.compile(r"index-" + _KEY + r"\.json")
_SEAL = re.compile(r"seal-(\d{8})-" + _KEY + r"\.ok")
_ROLLING = {"latest.pt", "checkpoint.json", "checkpoint-0.pt", "checkpoint-1.pt"}


class StoreError(RuntimeError):
    """The last published state cannot be chosen or validated unambiguously."""


def _check(condition, message):
    if not condition:
        raise StoreError(message)


def _bytes(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _hash_file(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(IO), b""):
            h.update(block)
    return h.hexdigest()


def _create(path, data):
    """No existing Drive name is reused, even on retry after an uncertain write."""
    with path.open("xb") as out:
        if out.write(data) != len(data):
            raise OSError("Short write on Drive")
    for delay in (0, 1, 3, 8):
        if delay:
            print(f"EXP034 waiting {delay}s for Drive readback", flush=True)
            time.sleep(delay)
        try:
            if path.stat().st_size == len(data) and _hash_file(path) == _digest(data):
                return
        except OSError:
            continue
    raise StoreError("Drive SHA-256 readback failed. Keep local files and retry.")


def _payload_name(name):
    fields = name.split("/")
    _check(all(s not in ("", ".", "..", STATE) and not s.endswith((".", " "))
               and not re.fullmatch(r"(?:CON|PRN|AUX|NUL|LPT\d|COM\d)(?:\..*)?", s, re.IGNORECASE)
               and re.fullmatch(r"[a-zA-Z0-9_.+=-]+", s)
               for s in fields) and not re.search(r"RHUH-\d+", name, re.IGNORECASE), "Unsafe EXP034 path")


def _entry_files(root):
    entries = {}
    for path in sorted(root.rglob("*")):
        _check(not path.is_symlink(), "Symlink inside local EXP034 state")
        if path.is_dir() or path.name == STATE or path.name.endswith((".partial", ".tmp", ".temp")):
            continue
        name = path.relative_to(root).as_posix()
        _payload_name(name)
        _check(path.is_file() and path.resolve() == path, "Non-regular local file")
        entries[name] = path
    _check(len(entries) == len({k.casefold() for k in entries}), "Ambiguous local filenames")
    return entries


def _seal_name(rev, key):
    return f"seal-{rev:08d}-{key}.ok"


class Store:
    """One phase, exactly one writer. Supply the same logical identity on resume.

    restore() and publish() return the committed manifest SHA-256 or None.
    A local checkpoint may be newer than Drive. Its own model/optimizer and
    pointer checks must run before resuming. Use a fresh local directory and
    restore(require_remote=True) to recover an untrusted local scratch tree.
    """

    def __init__(self, local: Path, remote: Path, identity: dict):
        self.local = Path(local).resolve()
        self.remote = Path(remote).resolve()
        _check(not self.local.is_relative_to(self.remote) and not self.remote.is_relative_to(self.local),
               "Use disjoint local and Drive phase directories")
        _check(isinstance(identity, dict) and identity, "Missing phase identity")
        self.identity = _digest(_bytes(identity))
        self._state = self.local / STATE

    def _scan(self):
        seals, parts, names = {}, {}, set()
        if self.remote.exists():
            for path in self.remote.iterdir():
                name = path.name
                _check(name not in names and not path.is_symlink() and path.is_file(),
                       "Ambiguous Drive entry in phase directory")
                names.add(name)
                if hit := _SEAL.fullmatch(name):
                    rev = int(hit[1])
                    _check(rev not in seals and path.stat().st_size == 0,
                           "Conflicting or damaged Drive commit seals")
                    seals[rev] = (hit[2], hit[3])
                elif hit := _PART.fullmatch(name):
                    parts.setdefault(hit[1], []).append(name)
                else:
                    _check(_INDEX.fullmatch(name), "Unexpected or duplicate Drive name. Check the phase folder.")
        parent = None
        files = {}
        for i, rev in enumerate(sorted(seals), 1):
            _check(i == rev, "Incomplete Drive history. Wait for sync.")
            digest, nonce = seals[rev]
            index = self.remote / f"index-{digest}-{nonce}.json"
            _check(index.name in names, "Missing sealed Drive manifest. Wait for sync.")
            data = index.read_bytes()
            _check(_digest(data) == digest, "Drive manifest SHA-256 mismatch")
            record = json.loads(data)
            _check(record["version"] == 1 and record["identity"] == self.identity,
                   "Wrong EXP034 phase, architecture or configuration on Drive")
            _check(record["revision"] == rev and record["parent"] == parent,
                   "Drive history diverged")
            parent = digest
            files = record["files"]
        _check(len(files) == len({k.casefold() for k in files}), "Ambiguous snapshot paths")
        for name, entry in files.items():
            _payload_name(name)
            _check(all(_PART.fullmatch(p) and p in names for p in entry["parts"]),
                   f"Missing Drive data for {name}. Wait for sync.")
        return len(seals), parent, files, parts

    def current(self):
        """Inspect the chain and return the latest sealed manifest digest."""
        return self._scan()[1]

    def _bind(self, head, pending=None):
        self.local.mkdir(parents=True, exist_ok=True)
        meta = {"identity": self.identity, "head": head, "pending": pending}
        temp = self.local / f".{uuid4().hex}.partial"
        with temp.open("xb") as f:
            f.write(_bytes(meta))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, self._state)  # local disk only

    def _check_owner(self, head):
        if self._state.exists():
            _check(not self._state.is_symlink(), "Invalid local state")
            marker = json.loads(self._state.read_bytes())
            _check(marker["identity"] == self.identity, "Wrong identity in local scratch")
            _check(marker["head"] == head or (head and marker["pending"] == head),
                   "Drive advanced or lost a commit. Check sync and restore to fresh local scratch.")
        else:
            _check(not _entry_files(self.local), "Unbound local files. Use a fresh local phase folder.")

    def verify_local(self):
        """Check that all local payloads match the latest manifest, with no extras."""
        _, head, entries, _ = self._scan()
        self._check_owner(head)
        paths = _entry_files(self.local)
        return paths.keys() == entries.keys() and all(
            _hash_file(p) == entries[n]["sha256"] for n, p in paths.items())

    def _fetch(self, path, entry):
        path.parent.mkdir(parents=True, exist_ok=True)
        _check(path.resolve() == path, "Unexpected link in local destination")
        temp = path.parent / f".{uuid4().hex}.partial"
        h = hashlib.sha256()
        try:
            with temp.open("xb") as out:
                for i, name in enumerate(entry["parts"], 1):
                    part = hashlib.sha256()
                    with (self.remote / name).open("rb") as src:
                        for block in iter(lambda: src.read(IO), b""):
                            out.write(block)
                            h.update(block)
                            part.update(block)
                    _check(part.hexdigest() == _PART.fullmatch(name)[1], "Drive chunk SHA-256 mismatch")
                    if len(entry["parts"]) > 1:
                        print(f"EXP034 restoring {path.name} {i}/{len(entry['parts'])}", flush=True)
                out.flush()
                os.fsync(out.fileno())
            _check(temp.stat().st_size == entry["size"] and h.hexdigest() == entry["sha256"],
                   "Reassembled file SHA-256 mismatch")
            _check(not path.exists(), "Another writer changed local scratch")
            os.replace(temp, path)  # never expose partially restored payloads
        finally:
            temp.unlink(missing_ok=True)  # only an uncommitted local temporary

    def restore(self, *, require_remote=False):
        """Recover a complete sealed revision before allowing the trainer to read it."""
        rev, head, entries, _ = self._scan()
        _check(head or not require_remote, "No sealed snapshot visible on Drive")
        self._check_owner(head)
        paths = _entry_files(self.local)
        self._bind(head)
        for i, (name, entry) in enumerate(entries.items(), 1):
            path = self.local / name
            if name not in paths:
                self._fetch(path, entry)
            elif _hash_file(path) != entry["sha256"]:
                _check(path.name in _ROLLING, f"Local payload differs from Drive: {name}")
                print(f"EXP034 retaining local {name} for checkpoint validation", flush=True)
            if i % 20 == 0:
                print(f"EXP034 restored {i}/{len(entries)} entries", flush=True)
        _check(self.current() == head, "Drive changed during restore")
        print(f"EXP034 restore r{rev} · {len(entries)} sealed files", flush=True)
        return head

    def _put(self, data, parts):
        digest = _digest(data)
        for name in sorted(parts.get(digest, [])):
            path = self.remote / name
            if path.stat().st_size == len(data) and _hash_file(path) == digest:
                return name
        name = f"part-{digest}-{uuid4().hex}.bin"
        _create(self.remote / name, data)
        parts.setdefault(digest, []).append(name)
        return name

    def publish(self):
        """Upload new blocks once and seal only after verified readback. Retry safe."""
        self.remote.mkdir(parents=True, exist_ok=True)
        rev, head, previous, parts = self._scan()
        self._check_owner(head)
        paths = _entry_files(self.local)
        _check(previous.keys() <= paths.keys(), "Local snapshot lost a committed file")
        files = {}
        for i, (name, path) in enumerate(paths.items(), 1):
            old = previous.get(name)
            size = path.stat().st_size
            if old and size == old["size"] and _hash_file(path) == old["sha256"]:
                files[name] = old
                continue
            _check(not old or path.name in _ROLLING, f"Refusing changed immutable file {name}")
            blocks = []
            h = hashlib.sha256()
            with path.open("rb") as src:
                while chunk := src.read(BLOCK):
                    h.update(chunk)
                    blocks.append(self._put(chunk, parts))
                    if size > BLOCK:
                        print(f"EXP034 staging {name} {src.tell() >> 20}/{size >> 20} MiB", flush=True)
                    del chunk
                _check(src.tell() == size and path.stat().st_size == size, "Local file changed during publish")
            files[name] = {"parts": blocks, "size": size, "sha256": h.hexdigest()}
            if i % 20 == 0:
                print(f"EXP034 staged {i}/{len(paths)}", flush=True)
        if previous == files:
            self._bind(head)
            return head
        payload = _bytes({"version": 1, "identity": self.identity, "revision": rev + 1,
                          "parent": head, "files": files})
        digest = _digest(payload)
        key = f"{digest}-{uuid4().hex}"
        _create(self.remote / f"index-{key}.json", payload)
        _check(self.current() == head, "Concurrent Drive writer detected")
        self._bind(head, pending=digest)
        _create(self.remote / _seal_name(rev + 1, key), b"")
        _check(self.current() == digest, "Drive snapshot not visible. Check synchronization.")
        self._bind(digest)
        print(f"EXP034 verified through mount r{rev + 1} · {len(files)} files · {digest[:12]}", flush=True)
        return digest
