"""One R1/R2 task per Python process (runtime contract §6: process per pass, GPU released at exit).

``python -u -m rhuh_synthesis.r12.worker <job.json>`` imports ``rhuh_synthesis.<experiment>.tasks`` and runs
``TASKS[task](ctx)``. The worker writes local files only. Drive publication goes through ``outbox/<seq>.json``; the
notebook kernel owns the Drive API (one thread), seals the phase and answers in ``published/<seq>.json``.
Exit codes: 0 done, 75 paused at a safe boundary, 76 memory limit after every fallback, 77 blocked, 1 failure.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import time
import traceback
import uuid
from pathlib import Path

from . import common as CM

ACK_POLL_SEC = 2.0


class Ctx:
    def __init__(self, job):
        self.job = dict(job)
        self.experiment, self.task, self.tag = job["experiment"], job["task"], job["tag"]
        self.label = job.get("label", self.experiment)
        self.repo = Path(job["repo"]).resolve()
        self.home = Path(job["home"]) if job.get("home") else None  # MyDrive/RHUH-GBM (read-only mount)
        self.hf = Path(job["hf"]) if job.get("hf") else None
        self.root = Path(job["local"]).resolve() / self.tag
        self.session = job.get("session") or uuid.uuid4().hex[:12]
        self.device = job.get("device") or ("cuda" if _cuda() else "cpu")
        self.sealed = job.get("sealed", {})   # {phase: {rel: {"sha256", "size"}}} sealed on Drive at launch
        self.extra = job.get("extra", {})
        self.started = time.monotonic()
        self.dirs = {}
        for name in ("outbox", "published", "control", "status", "logs", *job.get("phases", ())):
            self.dirs[name] = self.root / name
            self.dirs[name].mkdir(parents=True, exist_ok=True)
        if self.device.startswith("cuda"):
            import torch

            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

    # -- output ------------------------------------------------------------------------------------------
    def say(self, message):
        print(CM.mask(f"[{self.label}] {message}"), flush=True)

    def table(self, rows, title=None):
        CM.show_table(rows, title)

    def image(self, path, caption=None):
        CM.show_image(path, caption)

    def put(self, path, obj):
        return CM.write_json(path, obj)

    def get(self, path):
        return CM.read_json(path)

    def status(self, result):
        # One record per job: a task run twice in one session (sample main/aux, profile levels) keeps both.
        job = self.job.get("job")
        name = f"{self.task}-{self.session}" + (f"-{job}" if job else "")
        self.put(self.dirs["status"] / f"{name}.json",
                 {"task": self.task, "session": self.session, "tag": self.tag, "job": job, **result})

    def phase_dir(self, phase):
        d = self.root / phase
        d.mkdir(parents=True, exist_ok=True)
        return d

    # -- publication -------------------------------------------------------------------------------------
    def publish(self, phase, files, note="", wait=False, timeout=None, run=None):
        """Ask the kernel to seal ``files`` {relative name: local path} in ``phase`` (of the run folder ``run``, None =
        this run); returns the request id."""
        seq = f"{time.time_ns():020d}-{uuid.uuid4().hex[:6]}"
        request = {"seq": seq, "phase": phase, "files": {k: str(Path(v).resolve()) for k, v in files.items()},
                   "note": note, "session": self.session, "tag": self.tag, "run": run}
        for rel, path in request["files"].items():
            CM.require(Path(path).is_file(), f"Publication of a missing file {rel}")
        self.put(self.dirs["outbox"] / f"{seq}.json", request)
        if wait:
            self.wait_ack(seq, timeout)
        return seq

    def acked(self, seq):
        path = self.dirs["published"] / f"{seq}.json"
        return self.get(path) if path.is_file() else None

    def wait_ack(self, seq, timeout=None):
        """Block until the kernel sealed request ``seq``; a failed seal raises Blocked (local files are kept)."""
        start = time.monotonic()
        last = start
        while True:
            ack = self.acked(seq)
            if ack is not None:
                CM.require(ack.get("ok"), f"Drive seal failed for {seq}: {ack.get('error')}. Local files are kept "
                                         f"under {self.root}")
                return ack
            if timeout is not None and time.monotonic() - start > timeout:
                raise CM.Blocked(f"No Drive acknowledgement for {seq} after {timeout:.0f} s; local files are kept")
            if time.monotonic() - last > 60:
                self.say(f"đang chờ Drive xác nhận ({(time.monotonic() - start) / 60:.1f} phút)")
                last = time.monotonic()
            time.sleep(ACK_POLL_SEC)

    def pause_requested(self):
        return (self.dirs["control"] / "PAUSE").exists()


def _cuda():
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:  # pragma: no cover
        return False


def run(job):
    ctx = Ctx(job)
    module = importlib.import_module(f"rhuh_synthesis.{ctx.experiment}.tasks")
    task = module.TASKS[ctx.task]
    status, result = "FAILED", {}
    try:
        result = task(ctx) or {}
        status = result.get("status", "DONE")
    except CM.Paused as error:
        status, result = "PAUSED", {"reason": str(error)}
        ctx.say(f"TẠM DỪNG an toàn: {CM.mask(error)}")
    except CM.MemoryLimit as error:
        status, result = "MEMORY_LIMIT", {"reason": str(error)}
        ctx.say(f"MEMORY_LIMIT: {CM.mask(error)}")
        traceback.print_exc()
    except CM.Blocked as error:
        status, result = "BLOCKED", {"reason": str(error)}
        ctx.say(f"BLOCKED: {CM.mask(error)}")
        traceback.print_exc()
    except Exception as error:  # noqa: BLE001 - the full traceback is the report
        status, result = "FAILED", {"reason": f"{type(error).__name__}: {error}"}
        traceback.print_exc()
    if status not in CM.EXIT:
        status = "DONE"
    try:
        ctx.status({"status": status, **{k: v for k, v in result.items() if k != "status"},
                    "minutes": (time.monotonic() - ctx.started) / 60})
    except Exception:  # noqa: BLE001 - never hide the original exit status
        traceback.print_exc()
    return CM.EXIT[status]


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    job = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.stdout.reconfigure(line_buffering=True)
    return run(job)


if __name__ == "__main__":
    sys.exit(main())
