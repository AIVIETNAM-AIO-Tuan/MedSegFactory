"""Small shared pieces of the R1 (EXP-2026-043) and R2 (EXP-2026-044) runners.

Canonical JSON, hashes, the patient-ID guard, atomic local writes, the display markers the notebook kernel turns
into inline images and tables, exit codes and CUDA memory records. No science lives here.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

GIB = 1 << 30
MIB = 1 << 20
PATIENT = re.compile(r"RHUH-\d+", re.IGNORECASE)
IMAGE = "R12_IMAGE "
TABLE = "R12_TABLE "
EXIT = {"DONE": 0, "PAUSED": 75, "MEMORY_LIMIT": 76, "BLOCKED": 77, "FAILED": 1}
EXIT_NAMES = {v: k for k, v in EXIT.items()}


class Blocked(RuntimeError):
    """A stop the user must resolve: wrong source, leakage, wrong grid, damaged state or a real I/O fault."""


class Paused(RuntimeError):
    """The user asked to pause; the worker stopped at a safe boundary after saving."""


class MemoryLimit(RuntimeError):
    """No microbatch, decode chunk or offload fits on this device (raised only after every fallback)."""


def require(test, message, kind=Blocked):
    if not test:
        raise kind(message)


# ------------------------------------------------------------------------------------------- hashes ----

def canonical(obj) -> bytes:
    """Sorted keys, no NaN, compact separators, UTF-8 (the identity of a JSON record)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def sha256_of(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def digest041(value) -> str:
    """The EXP041 identity digest (``k1r041_data.digest``): json.dumps sort_keys, default separators."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_sha256(path, chunk=1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(chunk):
            h.update(block)
    return h.hexdigest()


def bytes_sha256(data) -> str:
    return hashlib.sha256(data).hexdigest()


def array_sha256(array) -> str:
    """Dtype, shape and bytes of one array (C order)."""
    a = np.ascontiguousarray(np.asarray(array))
    h = hashlib.sha256(f"{a.dtype.str}|{list(a.shape)}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def tensor_sha256(t) -> str:
    return array_sha256(t.detach().cpu().contiguous().numpy())


def lf_sha256(path) -> str:
    """SHA-256 of a text file with CRLF folded to LF (the locks of the pinned code are LF)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# ---------------------------------------------------------------------------------------- privacy ----

def mask(text) -> str:
    return PATIENT.sub("RHUH-[masked]", str(text))


def no_patient_id(text, where):
    if PATIENT.search(text):
        raise Blocked(f"{where}: a source patient ID would be written; records carry TR aliases only")


# --------------------------------------------------------------------------------------- local I/O ----

def atomic_bytes(path, data: bytes):
    """Local disk only: temp file, fsync, rename, read back. Never used on the Drive mount."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    require(path.read_bytes() == data, f"Local read-back differs for {path.name}")
    return path


def write_json(path, obj):
    data = canonical(obj)
    no_patient_id(data.decode(), Path(path).name)
    return atomic_bytes(path, data)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_write(path, writer):
    """``writer(stream)`` into a temp file next to ``path``, fsync, rename; returns the SHA-256 of the result."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    digest = file_sha256(tmp)
    require(tmp.stat().st_size > 0, f"Empty file {path.name}")
    os.replace(tmp, path)
    require(file_sha256(path) == digest, f"Local read-back differs for {path.name}")
    return digest


def save_npz(path, arrays):
    return atomic_write(path, lambda f: np.savez_compressed(f, **arrays))


def load_npz(path, expected=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"Missing file {path.name}")
    if expected is not None:
        require(file_sha256(path) == expected, f"{path.name} differs from its record")
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def save_pt(path, obj):
    import torch

    return atomic_write(path, lambda f: torch.save(obj, f))


def load_pt(path, expected=None, mmap=True):
    import torch

    path = Path(path)
    require(path.is_file() and not path.is_symlink(), f"Missing file {path.name}")
    if expected is not None:
        require(file_sha256(path) == expected, f"{path.name} differs from its record")
    return torch.load(path, map_location="cpu", weights_only=True, mmap=mmap)


# ---------------------------------------------------------------------------------------- display ----

def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return None if not math.isfinite(v) else v
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def show_table(rows, title=None, out=None):
    """One table line for the notebook kernel (rendered as a DataFrame; None is shown as "—")."""
    out = out or sys.stdout
    if title:
        print(mask(title), file=out, flush=True)
    text = json.dumps(_clean(list(rows)), ensure_ascii=False, allow_nan=False)
    no_patient_id(text, "table")
    print(TABLE + text, file=out, flush=True)


def show_image(path, caption=None, out=None):
    out = out or sys.stdout
    if caption:
        print(mask(caption), file=out, flush=True)
    print(IMAGE + str(Path(path).resolve()), file=out, flush=True)


# ------------------------------------------------------------------------------------------ memory ----

def cuda_memory(device=None):
    """Peak allocated/reserved (GiB) and free/total device memory; None fields without CUDA."""
    try:
        import torch
    except ImportError:  # pragma: no cover
        return {}
    if not torch.cuda.is_available():
        return {"cuda": False}
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    return {"cuda": True, "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / GIB,
            "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / GIB,
            "allocated_gib": torch.cuda.memory_allocated(device) / GIB,
            "reserved_gib": torch.cuda.memory_reserved(device) / GIB,
            "free_gib": free / GIB, "total_gib": total / GIB}


def reset_peak(device=None):
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def ram_gib():
    """Peak resident memory of this process (Linux ru_maxrss is KiB); None where unavailable."""
    try:
        import resource
    except ImportError:
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20)


def device_record():
    import platform

    import torch

    # Plain str: torch.__version__ is a TorchVersion, which torch.load(weights_only=True) refuses inside a checkpoint.
    rec = {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": str(np.__version__),
           "cuda": bool(torch.cuda.is_available())}
    if torch.cuda.is_available():
        rec.update(gpu=str(torch.cuda.get_device_name(0)),
                   capability=[int(v) for v in torch.cuda.get_device_capability(0)],
                   total_gib=float(torch.cuda.get_device_properties(0).total_memory / GIB),
                   bf16=bool(torch.cuda.is_bf16_supported()), cudnn=torch.backends.cudnn.version())
    return rec


def is_oom(error) -> bool:
    import torch

    oom = getattr(torch, "OutOfMemoryError", None) or getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
    return isinstance(error, oom) or "out of memory" in str(error).lower()
