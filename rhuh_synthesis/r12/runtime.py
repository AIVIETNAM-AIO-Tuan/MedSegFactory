"""Notebook-kernel side of R1/R2 (runtime contract §1, §5, §6): one worker process per task, streamed output with
inline images and tables, a 45 s heartbeat in every phase, Drive publication in one kernel thread, PAUSE on
interrupt, read-back of sealed state for resume.

The kernel never imports torch/CUDA, so a finished worker leaves the GPU free. All Drive writes go through
``DriveRun`` (Drive API, sealed phases). The experiment's ``plan`` module decides the task order from the sealed
and local state (``plan.run_all(runner)``); this module only executes tasks.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from . import common as CM
from .store import DriveRun

HEARTBEAT_SEC = 45.0
PUBLISHER_IDLE_SEC = 2.0
PUBLISH_RETRIES = (30, 60, 120, 240, 480)  # seconds between attempts of one failed seal (then reported)
TERMINATE_GRACE_SEC = 60.0


def new_session():
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]


def gpu_query():
    """GPU name, total/used MiB through nvidia-smi (no CUDA context in the kernel); [] without a GPU."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    out = subprocess.run([exe, "--query-gpu=name,memory.total,memory.used,driver_version",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=60, check=False)
    rows = []
    for line in out.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 4:
            rows.append({"gpu": parts[0], "total_mib": _int(parts[1]), "used_mib": _int(parts[2]),
                         "driver": parts[3]})
    return rows


def task_reason(runner, steps):
    """The reason the last unfinished task left in its status record (None when it left none or all finished)."""
    for step in reversed(steps):
        if step.get("status") not in (None, "DONE"):
            rec = runner.last_status(str(step["task"]).split()[0])
            return (rec or {}).get("reason")
    return None


def _int(text):
    try:
        return int(float(text))
    except ValueError:
        return None


def ipython_show(kind, payload):
    """Render a marker inline in Colab/Jupyter; plain text elsewhere."""
    try:
        from IPython.display import Image, display
    except ImportError:
        print(f"[{kind}] {payload if kind == 'image' else json.dumps(payload)[:2000]}", flush=True)
        return
    if kind == "image":
        display(Image(filename=payload))
        return
    try:
        import pandas as pd

        frame = pd.DataFrame(payload)
        with pd.option_context("display.max_columns", None, "display.max_rows", 500, "display.precision", 4,
                               "display.width", 250):
            display(frame.fillna("—"))
    except ImportError:
        print(json.dumps(payload, ensure_ascii=False)[:4000], flush=True)


class SubprocessLauncher:
    def __init__(self, python=None):
        self.python = python or sys.executable

    def start(self, job_path, env, cwd):
        return subprocess.Popen([self.python, "-u", "-m", "rhuh_synthesis.r12.worker", str(job_path)], cwd=str(cwd),
                                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
                                start_new_session=True)


class _Publisher(threading.Thread):
    """Drains ``outbox/`` in request order while a worker runs (one Drive thread per session)."""

    def __init__(self, runner):
        super().__init__(name=f"r12-{runner.tag}-publisher", daemon=True)
        self.runner = runner
        self.stopping = threading.Event()
        self.errors = []

    def run(self):
        while True:
            busy = False
            try:
                busy = self.runner.publish_once()
            except Exception as error:  # noqa: BLE001 - retried; reported in the output
                self.errors.append(f"{type(error).__name__}: {error}")
                self.runner.say(f"Drive: {type(error).__name__}: {CM.mask(error)[:300]}")
                self.stopping.wait(PUBLISHER_IDLE_SEC)
            if self.stopping.is_set() and not busy and self.runner.pending() == 0:
                return
            if not busy:
                self.stopping.wait(PUBLISHER_IDLE_SEC)


class Runner:
    def __init__(self, *, experiment, label, tag, names, phases, repo, local, home, hf, transport, device=None,
                 show=None, say=None, launcher=None, session=None, heartbeat_sec=HEARTBEAT_SEC, wait=time.sleep,
                 env_extra=None, runs=None):
        self.experiment, self.label, self.tag = experiment, label, tag
        self.names, self.phases = list(names), tuple(phases)
        self.repo, self.local, self.home = Path(repo).resolve(), Path(local).resolve(), Path(home)
        self.hf = Path(hf).resolve() if hf else None
        for a, b in ((self.local, self.repo),) + (((self.local, self.hf), (self.repo, self.hf)) if self.hf else ()):
            CM.require(a != b and a not in b.parents and b not in a.parents, f"{a} and {b} must be separate folders")
        CM.require("drive" not in self.local.parts[:3], f"{self.local} must be local disk, not the Drive mount")
        self.root = self.local / tag
        for name in ("outbox", "published", "control", "status", "logs", "jobs", *self.phases):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        self.device = device
        self._print = say or (lambda line: print(line, flush=True))
        self.show = show or ipython_show
        self.launcher = launcher or SubprocessLauncher()
        self.session = session or new_session()
        self.heartbeat_sec = float(heartbeat_sec)
        self.wait = wait
        self.env_extra = dict(env_extra or {})
        self.drive = DriveRun(transport, self.names, tag, say=self.say, wait=wait) if transport is not None else None
        # Further run folders of this session (e.g. a separate reference folder), {name: (folder names, tag)}; they
        # share the one locked transport, so every Drive call of the session stays serial.
        self.runs = {}
        for name, (folder_names, run_tag) in (runs or {}).items():
            CM.require(name and list(folder_names) != self.names, f"Run {name} must be a separate folder")
            self.runs[name] = (DriveRun(self.drive.t, folder_names, run_tag, say=self.say, wait=wait)
                               if self.drive is not None else None)
        self._sealed = {}
        self._publisher = None
        self._last_line = time.monotonic()
        self._task = None
        self.events = []
        self.flags = []

    # ------------------------------------------------------------------------------------------- output ----
    def say(self, message):
        self._print(CM.mask(f"[{self.label}] {message}"))

    def event(self, kind, **data):
        self.events.append({"kind": kind, "time": time.time(), **data})

    # -------------------------------------------------------------------------------------------- Drive ----
    def _drive_of(self, run):
        if run is None:
            return self.drive
        CM.require(run in self.runs, f"Unknown run folder {run}")
        return self.runs[run]

    def sealed(self, phase, refresh=False, run=None):
        """{rel: entry} sealed in ``phase`` on Drive ({} without Drive or before the first seal)."""
        drive = self._drive_of(run)
        if drive is None:
            return {}
        key = (run, phase)
        if refresh or key not in self._sealed:
            _, files, _ = drive.sealed(phase)
            self._sealed[key] = files
        return self._sealed[key]

    def hydrate(self, phase, rels, run=None, dest_root=None):
        """Fetch sealed files of ``phase`` that are missing or differ locally (SHA-256 checked)."""
        files = self.sealed(phase, run=run)
        drive = self._drive_of(run)
        out = []
        for rel in rels:
            CM.require(rel in files, f"{phase}/{rel} is not sealed on Drive")
            dest = Path(dest_root or self.root / phase) / rel
            entry = files[rel]
            if dest.is_file() and dest.stat().st_size == entry["size"] and CM.file_sha256(dest) == entry["sha256"]:
                out.append(dest)
                continue
            free = shutil.disk_usage(self.root).free
            CM.require(free > entry["size"] + (2 << 30), f"Local disk has {free / CM.GIB:.1f} GiB free; "
                                                         f"{rel} needs {entry['size'] / CM.GIB:.2f} GiB")
            self.say(f"Drive → máy: {phase}/{rel} ({entry['size'] / CM.MIB:.1f} MiB)")
            drive.fetch(phase, rel, dest)
            out.append(dest)
        return out

    def pending(self):
        return len(list((self.root / "outbox").glob("*.json")))

    def publish_once(self):
        """Seal the oldest outbox request (True when one was handled)."""
        requests = sorted((self.root / "outbox").glob("*.json"))
        if not requests:
            return False
        path = requests[0]
        request = CM.read_json(path)
        seq = request["seq"]
        ack_path = self.root / "published" / f"{seq}.json"
        if self.drive is None:
            ack = {"seq": seq, "ok": False, "error": "no Drive transport in this session"}
        else:
            ack = None
            for attempt, delay in enumerate((*PUBLISH_RETRIES, None)):
                try:
                    files = {rel: Path(p) for rel, p in request["files"].items()}
                    drive = self._drive_of(request.get("run"))
                    CM.require(drive is not None, "no Drive transport for this run folder")
                    rev, digest = drive.commit(request["phase"], files, note=request.get("note"),
                                               session=self.session)
                    self._sealed.pop((request.get("run"), request["phase"]), None)
                    total = sum(f.stat().st_size for f in files.values())
                    ack = {"seq": seq, "ok": True, "phase": request["phase"], "run": request.get("run"),
                           "revision": rev, "digest": digest, "bytes": total, "files": sorted(files)}
                    where = f"{request['run']}/" if request.get("run") else ""
                    self.say(f"Drive đã niêm phong {where}{request['phase']} rev {rev} · {len(files)} tệp · "
                             f"{total / CM.GIB:.2f} GiB")
                    break
                except Exception as error:  # noqa: BLE001 - retried below, then reported
                    message = f"{type(error).__name__}: {CM.mask(error)[:300]}"
                    if delay is None:
                        ack = {"seq": seq, "ok": False, "error": message}
                        where = f"{request['run']}/" if request.get("run") else ""
                        self.say(f"Drive KHÔNG niêm phong được {where}{request['phase']} sau {attempt + 1} lần "
                                 f"({message}). Tệp vẫn ở máy; tác vụ chờ lần niêm phong này sẽ dừng BLOCKED.")
                        break
                    self.say(f"Drive lỗi lần {attempt + 1} ({message}); thử lại sau {delay} s")
                    self.wait(delay)
        CM.write_json(ack_path, ack)
        path.unlink()
        return True

    def drain(self):
        while self.publish_once():
            pass

    # ------------------------------------------------------------------------------------------ workers ----
    def env(self):
        env = dict(os.environ)
        env.update(PYTHONUNBUFFERED="1", PYTORCH_ALLOC_CONF="expandable_segments:True",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONIOENCODING="utf-8")
        if self.hf:
            env.update(HF_HOME=str(self.hf), HF_HUB_CACHE=str(self.hf / "hub"))
        env.update(self.env_extra)
        path = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(self.repo) + (os.pathsep + path if path else "")
        return env

    def _heartbeat(self, stop, started):
        while not stop.wait(self.heartbeat_sec):
            quiet = time.monotonic() - self._last_line
            pending = self.pending()
            gpu = gpu_query()
            used = f" · GPU dùng {gpu[0]['used_mib'] / 1024:.1f} GiB" if gpu and gpu[0]["used_mib"] is not None else ""
            self.say(f"… {self._task} còn chạy · {(time.monotonic() - started) / 60:.1f} phút · dòng cuối cách "
                     f"{quiet:.0f} s · chờ Drive {pending}{used}")

    def _render(self, line):
        if line.startswith(CM.IMAGE):
            path = line[len(CM.IMAGE):].strip()
            if Path(path).is_file():
                self.show("image", path)
            else:
                self.say(f"(ảnh không thấy: {Path(path).name})")
        elif line.startswith(CM.TABLE):
            try:
                self.show("table", json.loads(line[len(CM.TABLE):]))
            except json.JSONDecodeError:
                self._print(CM.mask(line.rstrip()))
        else:
            self._print(CM.mask(line.rstrip("\n")))

    def run_task(self, task, *, extra=None, sealed=None):
        """Run one task in a fresh process; returns its status name (DONE, PAUSED, MEMORY_LIMIT, BLOCKED, FAILED)."""
        job_id = uuid.uuid4().hex[:8]
        job = {"experiment": self.experiment, "label": self.label, "task": task, "tag": self.tag,
               "repo": str(self.repo), "local": str(self.local), "home": str(self.home),
               "hf": str(self.hf) if self.hf else None, "session": self.session, "device": self.device,
               "phases": list(self.phases), "sealed": sealed or {}, "extra": extra or {}, "job": job_id}
        job_path = self.root / "jobs" / f"{task}-{job_id}.json"
        CM.write_json(job_path, job)
        self._task = task
        before = gpu_query()
        self.say(f"▶ {task} · phiên {self.session}" + (f" · GPU {before[0]['gpu']}" if before else " · không GPU"))
        started = time.monotonic()
        self._last_line = started
        proc = self.launcher.start(job_path, self.env(), self.repo)
        stop = threading.Event()
        beat = threading.Thread(target=self._heartbeat, args=(stop, started), daemon=True)
        beat.start()
        if self.drive is not None:
            self._publisher = _Publisher(self)
            self._publisher.start()
        lines = queue.Queue()

        def reader():
            for raw in iter(proc.stdout.readline, b""):
                lines.put(raw.decode("utf-8", errors="replace"))
            lines.put(None)

        threading.Thread(target=reader, daemon=True).start()
        interrupts = 0
        code = None
        log = (self.root / "logs" / f"{task}-{self.session}.log").open("a", encoding="utf-8")
        try:
            while True:
                try:
                    line = lines.get(timeout=1.0)
                except queue.Empty:
                    continue
                except KeyboardInterrupt:
                    interrupts += 1
                    if interrupts == 1:
                        (self.root / "control" / "PAUSE").write_text(self.session, encoding="utf-8")
                        self.say("Đã nhận lệnh dừng: worker sẽ lưu mốc an toàn, chờ Drive xác nhận rồi thoát. "
                                 "Ngắt thêm lần nữa để buộc dừng (mất các bước chưa lưu).")
                        continue
                    self.say("Buộc dừng worker: các bước sau mốc cuối chưa được lưu.")
                    proc.terminate()
                    continue
                if line is None:
                    break
                self._last_line = time.monotonic()
                log.write(CM.mask(line))
                self._render(line)
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            code = proc.wait()
        finally:
            stop.set()
            log.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(TERMINATE_GRACE_SEC)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if self._publisher is not None:
                self._publisher.stopping.set()
                self._publisher.join()
                self._publisher = None
            if self.drive is not None:
                self.drain()
        status = CM.EXIT_NAMES.get(code, "FAILED")
        after = gpu_query()
        freed = f" · GPU còn dùng {after[0]['used_mib'] / 1024:.1f} GiB" if after and after[0]["used_mib"] is not None else ""
        self.say(f"■ {task}: {status} sau {(time.monotonic() - started) / 60:.1f} phút{freed}")
        self.event("task", task=task, status=status, code=code)
        pause = self.root / "control" / "PAUSE"
        if pause.exists() and status != "PAUSED":
            pause.unlink()
        return status

    def clear_pause(self):
        pause = self.root / "control" / "PAUSE"
        if pause.exists():
            pause.unlink()

    def last_status(self, task):
        """The newest status record of ``task`` in this local run (any session), or None."""
        rows = []
        for p in (self.root / "status").glob(f"{task}-*.json"):
            try:
                rows.append((p.stat().st_mtime_ns, CM.read_json(p)))
            except (OSError, json.JSONDecodeError):
                continue
        return max(rows, key=lambda r: r[0])[1] if rows else None
