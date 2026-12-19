"""EXP034 local, single-writer diffusion checkpoints.

The file itself chooses its immutable receipt by SHA-256. The receipt is durable
before the sole local rename. Named training draws depend on seed and update,
so the checkpoint needs no mutable global RNG position. Call Store.publish()
only after save() returns. Never run this module directly on a Drive mount.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch

from ..msf3d import run as R
from ..msf3d import vae031_run as V
from ..msf3d import weights as WT


def _require(ok, message):
    if not ok:
        raise R.IntegrityError(f"EXP034 {message}")


def _validate(records, total):
    _require(type(total) is int and total > 0, "invalid training budget")
    _require(isinstance(records, list) and 0 < len(records) <= total, "invalid history length")
    for i, row in enumerate(records, 1):
        _require(isinstance(row, dict) and type(row.get("update")) is int and row["update"] == i
                 and isinstance(row.get("cases"), dict), f"bad record at update {i}")
        for k in ("loss", "seconds"):
            _require(type(row.get(k)) in (float, int) and math.isfinite(row[k]) and row[k] >= 0,
                     f"invalid {k} at update {i}")
    R.check_private(R.canonical_json(records), "EXP034 training records")


def _finite(obj):
    """Limit temporary memory even on large UNet tensors and AdamW moments."""
    if isinstance(obj, torch.Tensor) and obj.is_floating_point():
        for chunk in obj.detach().reshape(-1).split(1 << 20):
            _require(torch.isfinite(chunk).all().item(), "nonfinite checkpoint tensor")
    elif isinstance(obj, dict):
        for item in obj.values():
            _finite(item)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _finite(item)
    elif isinstance(obj, float):
        _require(math.isfinite(obj), "nonfinite optimizer setting")


def _order(model, optimizer):
    """AdamW matches state by position. Reject an accidentally reordered model."""
    _require(optimizer is not None, "need optimizer for unfinished training")
    names = {id(p): n for n, p in model.named_parameters()}
    order = [[names[id(p)] for p in group["params"]] for group in optimizer.param_groups]
    return R.config_sha256([type(optimizer).__name__, order])


def _current(folder, identity, total):
    path = folder / "latest.pt"
    receipts = folder / "receipts"
    first = not path.exists()
    if first:
        if not any(receipts.glob("*.json")):
            return None
        # A crash after the very first receipt but before the first rename.
        # Only finish a fully written, checksum-verified transaction.
        path = folder / "pending.pt.tmp"
        _require(path.is_file(), "missing latest.pt for existing receipts")
    digest = R.file_sha256(path)
    receipt = receipts / f"{digest}.json"
    _require(receipt.is_file(), "checkpoint SHA-256 mismatch or missing receipt")
    info = V.get(receipt)
    _require(info["file_sha256"] == digest and info["format"] == "exp034.unet.v1", "wrong receipt")
    _require(info["identity_sha256"] == R.config_sha256(identity), "checkpoint identity mismatch")
    _require(type(total) is int and info["total"] == total and 0 < info["updates"] <= total
             and info["final"] is (info["updates"] == total), "checkpoint budget mismatch")
    if first:
        os.replace(path, folder / "latest.pt")
    return info


def save(folder, identity, model, optimizer, records, total):
    """Roll the local checkpoint forward. Final weights never include AdamW."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    history = R.plain(records)
    _validate(history, total)
    previous = _current(folder, identity, total)
    if previous:
        _require(not previous["final"], "cannot overwrite final weights")
        n = previous["updates"]
        _require(len(history) > n and R.config_sha256(history[:n]) == previous["records_sha256"],
                 "checkpoint history must extend the committed prefix")
    final = len(history) == total
    meta = {"format": "exp034.unet.v1", "identity_sha256": R.config_sha256(identity),
            "updates": len(history), "total": total, "final": final,
            "records_sha256": R.config_sha256(history),
            "optimizer_order": None if final else _order(model, optimizer),
            "device": str(next(model.parameters()).device), "torch": str(torch.__version__)}
    state = model.state_dict()
    adam = None if final else optimizer.state_dict()
    if isinstance(optimizer, torch.optim.AdamW) and not final:
        _require(adam["state"], "missing AdamW moments")
    _finite(state)
    _finite(adam)
    tmp = folder / "pending.pt.tmp"
    # Stream PyTorch storages without first cloning an entire model + AdamW to CPU.
    with tmp.open("wb") as out:
        torch.save({"meta": meta, "records": history, "model": state, "optimizer": adam}, out)
        out.flush()
        os.fsync(out.fileno())
    digest = R.file_sha256(tmp)
    V.put(folder / "receipts" / f"{digest}.json", {**meta, "file_sha256": digest})
    os.replace(tmp, folder / "latest.pt")


def load(folder, identity, model, optimizer, total):
    """Resume at len(records) + 1 or skip training for verified final weights."""
    folder = Path(folder)
    info = _current(folder, identity, total)
    if info is None:
        return [], False
    data = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True, mmap=True)
    _require(data["meta"] == {k: v for k, v in info.items() if k != "file_sha256"}, "metadata mismatch")
    records = data["records"]
    _validate(records, total)
    _require(len(records) == info["updates"] and R.config_sha256(records) == info["records_sha256"],
             "checkpoint history mismatch")
    state, adam = data["model"], data["optimizer"]
    _require((adam is None) == info["final"], "optimizer missing or retained in final")
    if adam is not None:
        _require(_order(model, optimizer) == info["optimizer_order"], "optimizer parameter order mismatch")
    _finite(state)
    _finite(adam)
    _require({k: v.dtype for k, v in state.items()} == {k: v.dtype for k, v in model.state_dict().items()},
             "model keys or dtype mismatch")
    WT.load_strict(model, state)
    if adam is not None:
        optimizer.load_state_dict(adam)
        # A single mapped CPU step counter can keep the old multi-GB file alive
        # even after all moments moved to CUDA. Windows also locks mapped files.
        for values in optimizer.state.values():
            for key, value in values.items():
                if (isinstance(value, torch.Tensor) and value.device.type == "cpu"
                        and (key == "step" or os.name == "nt")):
                    values[key] = value.clone()
    return records, info["final"]
