"""Local B6/B7 training checkpoints and their receipts (contract §6.4).

``LOCAL/<tag>/train`` is a persistent folder, never a ``TemporaryDirectory``. A save writes ``ckpt-<update>.pt``
through a temp file (flush, fsync, size and SHA-256 readback, local rename) and then ``receipt-<update>.json``.
A full checkpoint holds the model, AdamW, the parameter names in group order, the group settings, the update,
the CPU/CUDA RNG states, the committed records with their hash chain, the schedule digest and the session; the
final one holds the weights and the reproduction record only. A receipt names its parent receipt, so a local
chain and a Drive chain can be compared by ancestry. The previous checkpoint stays until the next one is verified
and every pending upload of it has been acknowledged (``prune``).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np

from . import config as C

FORMAT = "native24-train-v1"
NAME = re.compile(r"ckpt-(\d{4})\.pt")


class StateError(RuntimeError):
    """A checkpoint that does not belong to this run, is damaged or would fork the chain."""


def require(test, message):
    if not test:
        raise StateError(message)


def file_sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(chunk):
            h.update(block)
    return h.hexdigest()


def chain_digest(previous, record):
    """Hash chain over the committed per-update records (the draw prefix of contract §6.4)."""
    return hashlib.sha256((previous or "").encode() + C.canonical(record)).hexdigest()


def records_digest(records):
    digest = None
    for r in records:
        digest = chain_digest(digest, r)
    return digest


def param_names(model, optimizer):
    names = {id(p): n for n, p in model.named_parameters()}
    return [[names[id(p)] for p in g["params"]] for g in optimizer.param_groups]


def group_config(optimizer):
    return [{k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items() if k != "params"}
            for g in optimizer.param_groups]


def rng_state(device):
    import torch

    cuda = torch.device(device).type == "cuda" and torch.cuda.is_available()
    np_state = np.random.get_state()
    return {"torch": torch.get_rng_state(), "cuda": list(torch.cuda.get_rng_state_all()) if cuda else [],
            "numpy": [np_state[0], torch.from_numpy(np.asarray(np_state[1], np.int64)), *map(float, np_state[2:])],
            "python": json.dumps(random.getstate())}


def set_rng_state(state, device):
    import torch

    torch.set_rng_state(state["torch"])
    if torch.device(device).type == "cuda" and torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    kind, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, keys.numpy().astype(np.uint32), int(pos), int(has_gauss), float(cached)))
    py = json.loads(state["python"])
    random.setstate((py[0], tuple(py[1]), py[2]))


def _atomic_save(path, obj):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as stream:
        torch.save(obj, stream)
        stream.flush()
        os.fsync(stream.fileno())
    size, digest = tmp.stat().st_size, file_sha256(tmp)
    os.replace(tmp, path)
    require(path.stat().st_size == size and file_sha256(path) == digest, f"{path.name} readback differs")
    return size, digest


def _put_json(path, obj):
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    data = C.canonical(obj)
    with open(tmp, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    require(path.read_bytes() == data, f"{path.name} readback differs")


class LocalChain:
    """The checkpoint folder of one arm and its identity (tag, science, code lock, schedule)."""

    def __init__(self, folder, identity):
        self.folder = Path(folder)
        self.identity = dict(identity)
        self.identity_sha256 = C.sha256_of(self.identity)
        self.folder.mkdir(parents=True, exist_ok=True)

    def path(self, update):
        return self.folder / f"ckpt-{int(update):04d}.pt"

    def receipt_path(self, update):
        return self.folder / f"receipt-{int(update):04d}.json"

    def receipts(self):
        out = {}
        for p in sorted(self.folder.glob("receipt-*.json")):
            r = json.loads(p.read_text(encoding="utf-8"))
            require(r["identity_sha256"] == self.identity_sha256, f"{p.name} belongs to another run or design")
            out[int(r["update"])] = r
        return out

    def latest(self):
        """The newest local receipt whose file is present with the recorded size and digest, else None."""
        for update, r in sorted(self.receipts().items(), reverse=True):
            p = self.folder / r["file"]
            if p.is_file() and p.stat().st_size == r["size"] and file_sha256(p) == r["sha256"]:
                return r
        return None

    def save(self, *, model, optimizer, update, records, kind, session, parent, schedule_sha256, extra=None,
             lineage=()):
        """Write one checkpoint; ``kind`` is "full" (resume) or "final" (weights + reproduction only)."""
        require(kind in ("full", "final"), "Unknown checkpoint kind")
        require(len(records) == update, f"Records cover {len(records)} updates, not {update}")
        meta = {"format": FORMAT, "kind": kind, "update": int(update), "identity": self.identity,
                "identity_sha256": self.identity_sha256, "schedule_sha256": schedule_sha256,
                "records_sha256": records_digest(records), "session": session, "parent": parent,
                "extra": extra or {}}
        payload = {"meta_json": json.dumps(meta, sort_keys=True), "model": model.state_dict()}
        if kind == "full":
            payload.update(optimizer=optimizer.state_dict(), param_names=param_names(model, optimizer),
                           groups=json.dumps(group_config(optimizer)), rng=rng_state(next(model.parameters()).device),
                           records_json=json.dumps(records))
        name = f"ckpt-{int(update):04d}.pt" if kind == "full" else "final.pt"
        size, digest = _atomic_save(self.folder / name, payload)
        receipt = {"format": FORMAT, "file": name, "kind": kind, "update": int(update), "size": size, "sha256": digest,
                   "identity_sha256": self.identity_sha256, "parent": parent, "session": session,
                   "schedule_sha256": schedule_sha256, "records_sha256": meta["records_sha256"],
                   "lineage": [list(x) for x in lineage], "created_unix": time.time()}
        _put_json(self.folder / (f"receipt-{int(update):04d}.json" if kind == "full" else "final.json"), receipt)
        return receipt

    def prune(self, keep):
        """Delete local full checkpoints other than the receipts in ``keep`` (never on Drive, never the final)."""
        kept = {r["file"] for r in keep}
        removed = []
        for update, r in self.receipts().items():
            if r["file"] in kept or r["kind"] != "full":
                continue
            for p in (self.folder / r["file"], self.receipt_path(update)):
                if p.exists():
                    p.unlink()
            removed.append(r["file"])
        return removed


def descends(local, remote):
    """True when the local receipt is the remote one or continues it (same run, remote in the local lineage)."""
    if local["identity_sha256"] != remote["identity_sha256"]:
        return False
    if local["sha256"] == remote["sha256"]:
        return True
    return [remote["update"], remote["sha256"]] in [list(x) for x in local.get("lineage", [])]


def load(path, *, model, optimizer=None, identity_sha256, expected_sha256=None, device="cpu"):
    """Load a checkpoint (mmap, weights_only) into ``model`` (and AdamW); returns (meta, records, rng)."""
    import torch

    path = Path(path)
    require(path.is_file(), f"Missing checkpoint {path.name}")
    if expected_sha256 is not None:
        require(file_sha256(path) == expected_sha256, f"{path.name} differs from its receipt")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    meta = json.loads(payload["meta_json"])
    require(meta["format"] == FORMAT and meta["identity_sha256"] == identity_sha256,
            f"{path.name} belongs to another run, arm or design")
    missing = model.load_state_dict(payload["model"], strict=True)
    require(not missing.missing_keys and not missing.unexpected_keys, "Checkpoint keys differ from the model")
    records = []
    if optimizer is not None:
        require(meta["kind"] == "full", "A final checkpoint has no optimizer: it is for scoring only")
        require(payload["param_names"] == param_names(model, optimizer), "Optimizer group order or names differ")
        require(json.loads(payload["groups"]) == group_config(optimizer), "Optimizer settings differ")
        optimizer.load_state_dict(payload["optimizer"])
        records = json.loads(payload["records_json"])
        require(records_digest(records) == meta["records_sha256"] and len(records) == meta["update"],
                "Committed records differ from the checkpoint")
    rng = payload.get("rng")
    del payload
    return meta, records, rng


def weights_sha256(model):
    """Hash of the parameter bytes in name order (initial weights of B6 and B7 must agree)."""
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        a = t.detach().float().cpu().contiguous()
        h.update(name.encode() + str(list(a.shape)).encode())
        h.update(a.numpy().tobytes())
    return h.hexdigest()
