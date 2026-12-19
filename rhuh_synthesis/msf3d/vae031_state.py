"""EXP031 epoch checkpoints. One arm folder, one writer, two alternating slots.

Only checkpoint.json commits a slot. The old slot stays valid until the new
payload is durable and its commit replaces the pointer atomically. An empty
initial pointer distinguishes an interrupted first save from lost metadata.
"""
from __future__ import annotations

from pathlib import Path

import torch

from . import run as R
from . import weights as WT


def _publish(path, manifest):
    data = R.canonical_json({**manifest, "pointer_sha256": R.config_sha256(manifest)}).encode("utf-8")
    R.atomic_write(path, lambda f: f.write(data))


def _current(folder, identity):
    pointer = folder / "checkpoint.json"
    if not pointer.exists():
        if any(folder.glob("checkpoint-*.pt")):
            raise R.IntegrityError("EXP031 checkpoint pointer missing")
        return None
    try:
        manifest = R.strict_json(pointer.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.pop("pointer_sha256", None) != R.config_sha256(manifest):
            raise R.IntegrityError("EXP031 checkpoint pointer checksum mismatch")
        if manifest["identity_sha256"] != R.config_sha256(identity):
            raise R.IntegrityError("EXP031 checkpoint identity mismatch")
        slot = manifest["slot"]
        if slot is None and set(manifest) == {"identity_sha256", "slot"}:
            return None
        if type(slot) is not int or slot not in (0, 1) or type(manifest["final"]) is not bool:
            raise R.IntegrityError("Invalid EXP031 checkpoint pointer")
        path = folder / f"checkpoint-{slot}.pt"
        if R.file_sha256(path) != manifest["file_sha256"]:
            raise R.IntegrityError("EXP031 checkpoint SHA-256 mismatch")
        return path, manifest
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise R.IntegrityError("Missing or unreadable EXP031 checkpoint") from exc


def save_checkpoint(folder, *, identity, model, optimizer, records, final):
    """Commit the full history and current model. Only resumable slots need AdamW state."""
    folder = Path(folder)
    if type(final) is not bool or (not final and optimizer is None):
        raise ValueError("A resumable EXP031 checkpoint needs its optimizer")
    pointer = folder / "checkpoint.json"
    current = _current(folder, identity)
    identity_sha = R.config_sha256(identity)
    history = R.plain(records)
    R.check_private(R.canonical_json(history), "EXP031 training records")
    if current is None:
        slot = 0
        if not pointer.exists():
            _publish(pointer, {"identity_sha256": identity_sha, "slot": None})
    else:
        _, previous = current
        if previous["final"]:
            raise R.IntegrityError("A final EXP031 checkpoint is immutable")
        n = previous["updates"]
        if len(history) < n or R.config_sha256(history[:n]) != previous["records_sha256"]:
            raise R.IntegrityError("EXP031 resume history differs from the committed prefix")
        slot = 1 - previous["slot"]

    state = model.state_dict()
    meta = {"identity_sha256": identity_sha, "slot": slot, "final": final, "updates": len(history),
            "model_sha256": WT.state_sha256(state), "records_sha256": R.config_sha256(history)}
    payload = {"meta": meta, "model": state, "optimizer": None if final else optimizer.state_dict(),
               "records": history}
    path = folder / f"checkpoint-{slot}.pt"
    R.atomic_write(path, lambda f: torch.save(payload, f))
    _publish(pointer, {**meta, "file_sha256": R.file_sha256(path)})


def restore_checkpoint(folder, *, identity, model, optimizer):
    """Verify before applying. A broken commit is fatal, even with an older intact slot."""
    current = _current(Path(folder), identity)
    if current is None:
        return [], False
    path, manifest = current
    payload = torch.load(path, map_location="cpu", weights_only=True)
    manifest.pop("file_sha256")
    records = payload["records"]
    if (payload["meta"] != manifest or len(records) != manifest["updates"]
            or R.config_sha256(records) != manifest["records_sha256"]
            or WT.state_sha256(payload["model"]) != manifest["model_sha256"]):
        raise R.IntegrityError("EXP031 checkpoint metadata or contents disagree")
    final = manifest["final"]
    if not final and optimizer is None:
        raise ValueError("Restoring a resumable EXP031 checkpoint needs its optimizer")
    WT.load_strict(model, payload["model"])
    if WT.state_sha256(model.state_dict()) != manifest["model_sha256"]:
        raise R.IntegrityError("EXP031 model SHA-256 changed during loading")
    if not final:
        optimizer.load_state_dict(payload["optimizer"])
    return records, final
