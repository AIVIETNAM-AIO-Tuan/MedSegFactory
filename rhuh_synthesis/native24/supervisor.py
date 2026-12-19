"""B6/B7 supervisor in the notebook kernel (contract §6.2-§6.4; cards B6.6/B7.6).

The supervisor never imports torch and never touches the GPU. It owns:

* the Drive API: every call goes through one lock; while a worker runs, one publisher thread turns the worker's
  ``outbox/<seq>.json`` requests into sealed phase snapshots (``storage.ApiStore``) and answers in
  ``published/<seq>.json``; inputs are read by the workers through the mount;
* the workers: ``python -u -m rhuh_synthesis.native24.worker job.json``, one task per process, output streamed
  to the cell and to ``LOCAL/<tag>/logs/<session>/<task>-<n>.log`` with patient IDs masked, a heartbeat every 45 s,
  and a check after exit that the process no longer holds GPU memory;
* PAUSE: the first interrupt of the cell, or a file named ``PAUSE...`` created in the run's Drive ``control``
  folder, writes the local flag; the worker stops at the next update boundary (sampling: after the current pair)
  after sealing on Drive. A second interrupt terminates the worker, a third stops waiting for Drive;
* one writing session per tag: a new small lease file in ``control`` every 5 min while the session writes; a
  lease of another session created less than 20 min ago (server clock) stops a writing action;
* one shared, immutable TRAIN24 cache for both arms (contract §3.1.5; Codex review 2026-12-19): sealed once, by
  the one session that holds its own lease (two sessions that ask together: the older first lease wins), outside
  both runs; every other session waits for the seal, fetches and verifies it; each claim records its manifest;
* resume: the Drive head and the local chain are compared by checkpoint ancestry (``state.descends``); a local
  state newer than Drive that does not descend from it is a FORK and stops;
* the budget gate: hours already used by the run + the remaining work + the shared cache build, Drive with a PAUSE
  reserve, both arms and the Drive free space, against approval thresholds (a threshold is not a granted budget).

Drive layout: ``RHUH-GBM/<EXP>/<tag>/<phase>/`` for phases run, train, final, oracle24, pre24, score, review, logs
(sealed snapshots) and control (lease and PAUSE files); ``RHUH-GBM/<EXP>/<tag>_trial/`` holds preflight/profile
results of sessions that have not claimed the run (a new run is claimed only after the budget is approved and the
shared cache is verified); ``RHUH-GBM/EXP-2026-036_037_cache/TRAIN24-<key12>/store`` (the sealed shared cache) and
``.../control`` (its lease). Names that differ between sessions carry the session id (``<UTC>-<hex6>``).
"""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from . import config as C
from . import locks as L
from . import storage as S

PHASES = ("run", "cache", "train", "final", "oracle24", "pre24", "score", "review", "logs")
ACTIONS = ("check", "inspect", "preflight", "profile", "cache", "run", "score", "pre24", "verify", "report",
           "compare")
EXIT = {0: "DONE", 75: "PAUSED", 76: "MEMORY_LIMIT", 77: "BLOCKED", 1: "FAILED"}
LOCAL_DIRS = ("cache", "train", "oracle24", "pre24", "score", "profile", "review", "outbox", "published", "control",
              "status", "run", "codec", "logs")
GIB = 1 << 30
LEASE_SECONDS = 20 * 60
LEASE_RENEW = 5 * 60
PUBLISHER_IDLE_SEC = 2.0  # publisher poll of the outbox while it is idle
PUBLISHER_ERROR_SEC = 30.0  # pause after a failed Drive call before the next attempt
PATIENT = re.compile(r"RHUH-\d+", re.IGNORECASE)
CKPT = re.compile(r"ckpt-(\d{4})\.pt")
RECEIPT = re.compile(r"receipt-(\d{4})\.json")
SESSION = re.compile(r"\d{8}T\d{6}Z-[0-9a-f]{6}")
LEASE_NAME = re.compile(r"(lease|release)-(.+)-(\d{5})\.json")
ACTION_RECORD = re.compile(r"[^/]+/action-[a-z0-9]+\.json")
PAIR_RECEIPT = re.compile(r"TR\d{2}_(obs|K0h[01])_s\d+_\d+\.json")
CACHE_ROOT = ("RHUH-GBM", "EXP-2026-036_037_cache")
CACHE_TAG = "EXP-2026-036_037_cache"
CACHE_POLL_SEC = 300  # Drive check while another session builds the shared cache (slow on purpose: API pacing)
CACHE_CONFIRM_SEC = 30  # second look after two sessions asked for the cache lease together
CACHE_WAIT_SEC = 4 * 3600  # longest wait for another session's cache build (then hand back; nothing claimed)
PAUSE_RESERVE_CHECKPOINTS = 1  # Drive reserve for full checkpoints sealed by a PAUSE off the 300/600/900 steps


class SupervisorError(RuntimeError):
    """A state that must not be guessed past: run exists, fork, missing seal, budget, lease, damaged file."""


def require(test, message):
    if not test:
        raise SupervisorError(message)


def new_session():
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:6]


def phase_identity(tag, arm, phase):
    return {"store": "native24-v1", "tag": tag, "arm": arm, "phase": phase}


def mask(text):
    return PATIENT.sub("RHUH-[masked]", text)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = C.canonical(obj)
    require(not PATIENT.search(data.decode()), f"{path.name}: a source patient ID would be written")
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stamp(value):
    """Drive modifiedTime (RFC 3339) or a test clock (number) -> seconds."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()  # noqa: FURB162 - Python 3.10


def _mib(text):
    """A MiB field of nvidia-smi; None for "[N/A]" or "Not Supported" (Windows WDDM, MIG): the amount is unknown."""
    try:
        return int(float(text))
    except ValueError:
        return None


def gpu_query():
    """GPU name, total MiB and driver through nvidia-smi (no CUDA context in the kernel); [] without a GPU."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    out = subprocess.run([exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60, check=False)
    rows = []
    for line in out.stdout.strip().splitlines():
        name, total, driver = (x.strip() for x in line.split(","))
        rows.append({"gpu": name, "total_mib": _mib(total), "driver": driver})
    return rows


def gpu_processes():
    """(pid, used MiB) of compute processes; None without nvidia-smi."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    out = subprocess.run([exe, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=60, check=False)
    rows = []
    for line in out.stdout.strip().splitlines():
        if line.strip():
            pid, used = (x.strip() for x in line.split(","))
            if pid.isdigit():
                rows.append((int(pid), _mib(used)))
    return rows


class LockedTransport:
    """Every Drive call of this session through one lock (the API client is not thread-safe)."""

    def __init__(self, transport):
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


class DriveLease:
    """One writer per folder (contract §6.4): a new small file ``lease-<session>-<n>.json`` in a control folder, never
    overwritten (its server createdTime is the heartbeat), and ``release-<session>-<n>.json`` at a clean end. The
    newest lease of this session gives the server's "now"; another session holds the folder while its newest lease
    is unreleased and younger than LEASE_SECONDS. Used for the run of one tag (another holder stops the action) and
    for the shared cache of both arms (``tie_break``: of two sessions that ask together, the one whose first lease
    is older wins, then the smaller session id; the other releases at once and waits)."""

    def __init__(self, sup, control, body, *, tie_break=False):
        self.sup, self.control, self.body, self.tie_break = sup, control, dict(body), bool(tie_break)
        self.count = 0  # lease files written by this session; never reset, so every name stays unique
        self.renewed = None  # monotonic time of the last renewal while held; None when not held

    @property
    def held(self):
        return self.renewed is not None

    def _write(self, kind):
        import io

        if kind == "lease":
            self.count += 1
        record = {**self.body, "session": self.sup.session, "n": self.count}
        if kind == "release":
            record["released"] = True
        data = C.canonical(record)
        self.sup.transport.upload(self.control(True), f"{kind}-{self.sup.session}-{self.count:05d}.json",
                                  io.BytesIO(data), len(data))

    def scan(self):
        """({session: {"n", "time", "first", "released"}}, items) of the control folder (read only). ``first`` is the
        first lease of the holding a session has now (after its last release), so an old, released lease never
        outranks a session that holds the folder today."""
        control = self.control(False)
        items = [] if control is None else self.sup.transport.list(control)
        sessions, leases = {}, {}
        for i in items:
            hit = LEASE_NAME.fullmatch(i["name"])
            if hit is None:
                continue
            kind, session, n = hit[1], hit[2], int(hit[3])
            row = sessions.setdefault(session, {"n": 0, "time": None, "first": None, "released": 0})
            if kind == "release":
                row["released"] = max(row["released"], n)
                continue
            t = stamp(i.get("createdTime"))
            leases.setdefault(session, []).append((n, t))
            if n > row["n"]:
                row["n"], row["time"] = n, t
        for session, row in sessions.items():
            current = [t for n, t in leases.get(session, []) if n > row["released"]]
            row["first"] = min(current) if current else None
        return sessions, items

    def holders(self, sessions):
        """Other sessions with an unreleased lease younger than LEASE_SECONDS (server time of our newest lease)."""
        now = sessions[self.sup.session]["time"]
        return sorted(k for k, r in sessions.items() if k != self.sup.session and r["time"] is not None
                      and r["released"] < r["n"] and now - r["time"] < LEASE_SECONDS)

    def winner(self, sessions, others):
        rank = {k: (sessions[k]["first"], k) for k in (*others, self.sup.session)}
        return min(rank, key=rank.get)

    def acquire(self):
        """(True, holders, items) when this session may write (with ``tie_break`` it may still see holders that will
        yield); else (False, holders, items) and the new lease is released at once."""
        self._write("lease")
        self.renewed = time.monotonic()
        sessions, items = self.scan()
        others = self.holders(sessions)
        if others and self.tie_break and self.winner(sessions, others) == self.sup.session:
            return True, others, items
        if others:
            self.release()
            return False, others, items
        return True, [], items

    def renew(self, force=False):
        if self.renewed is not None and (force or time.monotonic() - self.renewed >= LEASE_RENEW):
            self._write("lease")
            self.renewed = time.monotonic()

    def release(self):
        if self.renewed is None:
            return False
        self.renewed = None
        self._write("release")
        return True


class SubprocessLauncher:
    """The real worker: a fresh Python process per task."""

    def __init__(self, python=None):
        self.python = python or sys.executable

    def start(self, job_path, env, cwd):
        return subprocess.Popen([self.python, "-u", "-m", "rhuh_synthesis.native24.worker", str(job_path)],
                                cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                bufsize=0, start_new_session=True)


class _Publisher(threading.Thread):
    """Drains the outbox while a worker runs, renews the lease and polls Drive PAUSE files."""

    def __init__(self, sup):
        super().__init__(name=f"native24-{sup.arm}-publisher", daemon=True)
        self.sup = sup
        self.stopping = threading.Event()
        self.abandon = threading.Event()
        self.errors = []

    def run(self):
        while not self.abandon.is_set():
            busy = False
            try:
                busy = self.sup._drain_once()
                self.sup._background()
            except Exception as error:  # noqa: BLE001 - keep the thread alive; the request is retried
                self.errors.append(f"{type(error).__name__}: {error}")
                self.sup.say(f"Drive publisher: {type(error).__name__}: {mask(str(error))[:300]}")
                self.stopping.wait(PUBLISHER_ERROR_SEC)
            if self.stopping.is_set() and not busy and self.sup.pending() == 0:
                return
            if not busy:
                self.stopping.wait(PUBLISHER_IDLE_SEC)


class Supervisor:
    def __init__(self, arm, *, repo, local, hf, data_root, mount_root, transport=None, device="cuda", say=None,
                 launcher=None, session=None, resume=False, approve_budget=False, budget=None, wait=time.sleep,
                 clock=time.time):
        self.cfg = C.load(repo, arm)
        self.arm, self.tag, self.sci = arm, self.cfg["tag"], self.cfg["science"]
        self.repo, self.local, self.hf = Path(repo).resolve(), Path(local).resolve(), Path(hf).resolve()
        self.data_root, self.mount_root = Path(data_root), Path(mount_root)
        for a, b in ((self.local, self.repo), (self.local, self.hf), (self.repo, self.hf)):
            require(a != b and not a.is_relative_to(b) and not b.is_relative_to(a),
                    f"{a} and {b} must be separate folders")
        for path in (self.local, self.hf):
            require(not path.is_relative_to(self.mount_root) and "drive" not in path.parts[:3],
                    f"{path} must be local disk, not the Drive mount")
        self.transport = None if transport is None else LockedTransport(transport)
        self.device = device
        self._print = say or (lambda line: print(line, flush=True))
        self.launcher = launcher or SubprocessLauncher()
        self.session = session or new_session()
        require(SESSION.fullmatch(self.session), f"Session id {self.session!r} has the wrong form")
        self.resume, self.approve = bool(resume), bool(approve_budget)
        default = self.sci["budget"]
        self.budget = {"gpu_hours": float(default["approved_gpu_hours"]),
                       "drive_gib": float(default["approved_drive_gib"]), **(budget or {})}
        self.wait, self.clock = wait, clock
        self.runtime = self.sci["runtime"]
        self.root = self.local / self.tag
        self.dirs = {k: self.root / k for k in LOCAL_DIRS}
        for d in self.dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        self.logs = self.dirs["logs"] / self.session
        self.logs.mkdir(parents=True, exist_ok=True)
        self.part_bytes = int(self.runtime["part_mib"]) << 20
        self.route = "trial"
        self.flags = []
        self.events = []
        self._stores = {}
        self._run_id = None
        self._control_id = None
        self._run_lease = DriveLease(self, self._control, {"tag": self.tag, "arm": self.arm})
        self._cache_key = None
        self._cache_control_id = None
        self._cache_lease = DriveLease(self, self._cache_control, {"cache": "TRAIN24", "tag": self.tag,
                                                                   "arm": self.arm}, tie_break=True)
        self._claim = None
        self._pause_seen = None
        self._last_pause_poll = 0.0
        self._publisher = None
        self._count = 0
        self.last_seal = {}

    # ------------------------------------------------------------------------------------------- output ----
    def say(self, message):
        self._print(mask(f"[{self.arm}] {message}"))

    def event(self, kind, **data):
        self.events.append({"kind": kind, "time_unix": self.clock(), **data})

    # -------------------------------------------------------------------------------------------- Drive ----
    def _names(self, trial=False):
        names = list(self.cfg["drive"]["run"])
        return names[:-1] + [names[-1] + "_trial"] if trial else names

    def drive_required(self):
        require(self.transport is not None, "This action needs the Drive API (cell 3: authenticate and connect)")

    def run_folder(self, create=False):
        """The run folder id; ``create`` only for a new run (the experiment folder may be created too)."""
        self.drive_required()
        if self._run_id is None:
            self._run_id = S.resolve(self.transport, self._names(), create_last=2 if create else 0)
            require(self._run_id is not None or not create,
                    f"{self._names()[0]} is not visible through the Drive API (the input folder must exist)")
        return self._run_id

    def store(self, phase, create=True):
        """The sealed store of one phase of the run (None when its folder does not exist and create is False)."""
        if phase == "trial":
            key = "trial"
            if key not in self._stores:
                fid = S.resolve(self.transport, self._names(trial=True), create_last=2 if create else 0)
                if fid is None:
                    return None
                self._stores[key] = S.ApiStore(self.transport, fid, phase_identity(self.tag, self.arm, "trial"),
                                               part_bytes=self.part_bytes, say=self.say, wait=self.wait)
            return self._stores[key]
        require(phase in PHASES, f"Unknown phase {phase}")
        if phase == "cache":  # the shared cache of both arms, outside the run (contract §3.1.5)
            if "cache" not in self._stores:
                key, names = self.cache_names()
                fid = S.resolve(self.transport, [*names, "store"], create_last=3 if create else 0)
                if fid is None:
                    return None
                self._stores["cache"] = S.ApiStore(self.transport, fid, phase_identity(CACHE_TAG, "B6+B7",
                                                                                       f"cache-{key}"),
                                                   part_bytes=self.part_bytes, say=self.say, wait=self.wait)
            return self._stores["cache"]
        if phase not in self._stores:
            run = self.run_folder()
            if run is None:
                return None
            fid = S.resolve(self.transport, [phase], root=run, create_last=1 if create else 0)
            if fid is None:
                return None
            self._stores[phase] = S.ApiStore(self.transport, fid, phase_identity(self.tag, self.arm, phase),
                                             part_bytes=self.part_bytes, say=self.say, wait=self.wait)
        return self._stores[phase]

    def sealed(self, phase):
        """(revision, files, items) of a phase, (0, {}, {}) when nothing is sealed or the folder is missing."""
        st = self.store(phase, create=False)
        if st is None:
            return 0, {}, {}
        rev, _, files, items = st.settled()
        return rev, files, items

    def commit(self, phase, files, note):
        """Publish from the main thread (no worker running): {name: local path} on top of the phase head."""
        st = self.store(phase)
        rev, digest = st.commit(files, note=note, session=self.session)
        self.last_seal[phase] = rev
        return rev, digest

    def fetch(self, phase, rel, dest, files=None, items=None):
        st = self.store(phase, create=False)
        require(st is not None, f"No sealed {phase} on Drive")
        if files is None:
            _, _, files, items = st.settled()
        size = files[rel]["size"]
        free = shutil.disk_usage(self.root).free
        require(free > size + 2 * GIB, f"Local disk has {free / GIB:.1f} GiB free; {rel} needs {size / GIB:.2f} GiB")
        self.say(f"Drive fetch {phase}/{rel} ({size / GIB:.2f} GiB)")
        st.fetch(rel, dest, files, items)
        self._renew_lease()
        return Path(dest)

    # -- control folder: lease and PAUSE -----------------------------------------------------------------------
    def _control(self, create):
        if self._control_id is None:
            run = self.run_folder()
            if run is None:
                return None
            self._control_id = S.resolve(self.transport, ["control"], root=run, create_last=1 if create else 0)
        return self._control_id

    def acquire_lease(self):
        """One writing session per tag (``DriveLease``): another session whose newest lease is younger than
        LEASE_SECONDS (server clock) stops this writing action."""
        if self.transport is None:
            return
        ok, others, items = self._run_lease.acquire()
        if self._pause_seen is None:
            self._pause_seen = {i["id"] for i in items if i["name"].upper().startswith("PAUSE")}
        if not ok:
            raise SupervisorError(f"Another session writes this tag ({', '.join(others)}; lease renewed less than "
                                  f"{LEASE_SECONDS // 60} min ago). If that runtime is gone, wait until its last "
                                  f"lease is older than {LEASE_SECONDS // 60} min and run again; never two writers")
        self.say(f"lease held by session {self.session} (a new lease file every {LEASE_RENEW // 60} min while "
                 f"this session writes; other sessions of this tag stop for {LEASE_SECONDS // 60} min after it)")

    def _renew_lease(self, force=False):
        if self.transport is None:
            return
        for lease in (self._run_lease, self._cache_lease):
            lease.renew(force=force)

    def release_lease(self):
        """A clean end of an action: ``release-<session>-<n>.json`` marks this session's newest lease as released, so
        the next action of this tag (a new session in the same runtime) does not wait. A lost runtime never writes
        it: other sessions wait until its last lease is LEASE_SECONDS old."""
        if self.transport is None:
            return
        for lease, what in ((self._run_lease, "lease"), (self._cache_lease, "shared-cache lease")):
            if not lease.held:
                continue
            try:
                lease.release()
                self.say(f"{what} of session {self.session} released")
            except Exception as error:  # noqa: BLE001 - the lease then expires after LEASE_SECONDS
                lease.renewed = None
                self.say(f"{what} release not written ({type(error).__name__}); the next session waits until it "
                         f"expires ({LEASE_SECONDS // 60} min)")

    def _poll_pause(self):
        if self.transport is None or self._pause_seen is None:
            return
        if time.monotonic() - self._last_pause_poll < float(self.runtime["pause_poll_sec"]):
            return
        self._last_pause_poll = time.monotonic()
        control = self._control(create=False)
        if control is None:
            return
        for item in self.transport.list(control):
            if item["name"].upper().startswith("PAUSE") and item["id"] not in self._pause_seen:
                self._pause_seen.add(item["id"])
                self.request_pause(f"Drive file control/{item['name']}")

    def pause_flag(self):
        return self.dirs["control"] / "PAUSE"

    def request_pause(self, source):
        flag = self.dirs["control"] / "PAUSE"
        write_json(flag, {"source": mask(source), "session": self.session, "time_unix": self.clock()})
        self.event("pause_requested", source=mask(source))
        self.say(f"PAUSE requested ({mask(source)}): the worker stops at its next safe point and seals on Drive; keep "
                 f"this runtime connected until the line 'PAUSE complete ... safe to disconnect' appears")

    def _background(self):
        self._renew_lease()
        self._poll_pause()

    # -- outbox ------------------------------------------------------------------------------------------------
    def pending(self):
        done = {p.stem for p in self.dirs["published"].glob("*.json")}
        return sum(p.stem not in done for p in self.dirs["outbox"].glob("*.json"))

    def _route(self, phase):
        if self.route == "trial":
            return self.store("trial"), f"{self.session}/{phase}/"
        return self.store(phase), ""

    def _drain_once(self):
        done = {p.stem for p in self.dirs["published"].glob("*.json")}
        for path in sorted(self.dirs["outbox"].glob("*.json")):
            if path.stem in done:
                continue
            request = read_json(path)
            write_json(self.dirs["published"] / f"{path.stem}.json", self._publish(request))
            return True
        return False

    def _publish(self, request):
        seq, phase = request["seq"], request["phase"]
        require(request["tag"] == self.tag, f"Outbox request {seq} belongs to {request['tag']}")
        files = {}
        for rel, local in request["files"].items():
            require(not rel.startswith("/") and ".." not in Path(rel).parts and not PATIENT.search(rel),
                    f"Unsafe Drive name {rel}")
            path = Path(local).resolve()
            require(path.is_relative_to(self.root), f"{rel} is outside this tag's local folder")
            files[rel] = path
        if self.transport is None:
            return {"seq": seq, "ok": True, "local_only": True}
        if phase == "cache":  # the shared cache is sealed once: a second revision is never written
            rev, _, current, _ = self.store("cache").settled()
            if rev and set(current) != set(files):
                return {"seq": seq, "ok": False, "error": "SharedCacheSealed: the shared cache is already sealed with "
                                                          "other files; it is immutable (no second revision)"}
        last = None
        for attempt in range(int(self.runtime["publish_retries"]) + 1):
            try:
                st, prefix = self._route(phase)
                rev, digest = st.commit({prefix + k: v for k, v in files.items()}, note=request.get("note"),
                                        session=request.get("session"))
                self.last_seal[phase] = rev
                self.say(f"Drive seal {phase} r{rev} | {request.get('note')} | {len(files)} file(s)")
                return {"seq": seq, "ok": True, "phase": phase, "route": self.route, "revision": rev,
                        "digest": digest, "files": sorted(prefix + k for k in files)}
            except S.StoreError as error:  # fork, damage, a name sealed with other bytes, sync never settled
                return {"seq": seq, "ok": False, "error": f"{type(error).__name__}: {mask(str(error))}"}
            except Exception as error:  # noqa: BLE001 - transport failure after drive_api's own retries
                last = error
                if attempt < int(self.runtime["publish_retries"]):
                    delay = min(60 * 2 ** attempt, 600)
                    self.say(f"Drive publication {seq} failed ({type(error).__name__}); retry in {delay} s")
                    self.wait(delay)
        return {"seq": seq, "ok": False, "error": f"{type(last).__name__}: {mask(str(last))}"}

    def _start_publisher(self):
        if self.transport is None or (self._publisher is not None and self._publisher.is_alive()):
            return
        self._publisher = _Publisher(self)
        self._publisher.start()

    def _stop_publisher(self, beat=None):
        """Let the publisher drain every request, then stop it (heartbeat while waiting)."""
        pub = self._publisher
        if pub is None:
            return True
        pub.stopping.set()
        start = last = time.monotonic()
        beat = beat or float(self.runtime["heartbeat_sec"])
        interrupts = 0
        while pub.is_alive():
            try:
                pub.join(timeout=1.0)
                if pub.is_alive() and time.monotonic() - last >= beat:
                    last = time.monotonic()
                    self.say(f"waiting for Drive | {self.pending()} request(s) | {time.monotonic() - start:.0f} s")
            except KeyboardInterrupt:
                interrupts += 1
                if interrupts >= 2:
                    pub.abandon.set()
                    self.say("stopped waiting for Drive; unsealed uploads stay incomplete (never used); run inspect")
                    self._publisher = None
                    return False
                self.say("interrupt: Drive uploads continue; interrupt again to stop waiting (not recommended)")
        self._publisher = None
        return True

    # ------------------------------------------------------------------------------------------- workers ----
    def job(self, task, **extra):
        return {"task": task, "arm": self.arm, "repo": str(self.repo), "local": str(self.local), "hf": str(self.hf),
                "data_root": str(self.data_root), "drive_root": str(self.mount_root), "device": self.device,
                "session": self.session, "resume": self.resume, "drive": self.transport is not None, **extra}

    def env(self):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", HF_HOME=str(self.hf),
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", PYTORCH_ALLOC_CONF="expandable_segments:True",
                   NATIVE24_PARENT=str(os.getpid()))
        env.pop("CUDA_LAUNCH_BLOCKING", None)
        return env

    def worker(self, task, route="run", **extra):
        """Run one worker task to its end; returns its status record (status, exit, log, result)."""
        self._count += 1
        name = f"{task}-{self._count:02d}"
        if self.pause_flag().exists():
            self.say(f"PAUSE pending: {name} not started")
            return {"task": task, "name": name, "status": "PAUSED", "exit": None, "log": None,
                    "result": {"status": "PAUSED", "reason": "PAUSE requested before this worker started"}}
        job = self.job(task, **extra)
        job_path = write_json(self.logs / f"{name}.job.json", job)
        log_path = self.logs / f"{name}.log"
        self.route = route
        if route != "local":
            self._start_publisher()
        heartbeat = float(self.runtime["heartbeat_sec"])
        self.say(f"start worker {name} | route {route} | resume {job['resume']} | "
                 f"{', '.join(f'{k}={v}' for k, v in extra.items()) or 'no options'} | log {log_path}")
        proc = self.launcher.start(job_path, self.env(), self.repo)
        lines = queue.Queue()
        end = object()

        def read():
            buffer = b""
            try:
                while True:
                    block = proc.stdout.read(1 << 14)
                    if not block:
                        break
                    buffer += block
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        lines.put(line.decode("utf-8", "replace"))
                if buffer:
                    lines.put(buffer.decode("utf-8", "replace"))
            finally:
                proc.stdout.close()  # the reader owns the pipe: no descriptor leaks across many workers
                lines.put(end)

        reader = threading.Thread(target=read, name=f"native24-{name}-reader", daemon=True)
        reader.start()
        started = last_out = last_beat = time.monotonic()
        interrupts, abandoned = 0, False
        with open(log_path, "a", encoding="utf-8", newline="\n") as log:
            while True:
                try:
                    try:
                        line = lines.get(timeout=1.0)
                    except queue.Empty:
                        line = None
                    if line is end:
                        break
                    if line is not None:
                        text = mask(line.rstrip("\r"))
                        log.write(text + "\n")
                        log.flush()
                        self._print(text)
                        last_out = time.monotonic()
                    now = time.monotonic()
                    if now - last_out >= heartbeat and now - last_beat >= heartbeat:
                        last_beat = now
                        seals = ", ".join(f"{k} r{v}" for k, v in sorted(self.last_seal.items())) or "none yet"
                        self.say(f"alive | {name} pid {proc.pid} | {(now - started) / 60:.1f} min | Drive queue "
                                 f"{self.pending()} | seals {seals}")
                except KeyboardInterrupt:
                    interrupts += 1
                    if interrupts == 1:
                        self.request_pause("cell interrupt")
                        self.say("interrupt again to terminate the worker now (local files stay; the last Drive seal "
                                 "stays valid); a third interrupt also stops waiting for Drive")
                    elif interrupts == 2:
                        proc.terminate()
                        self.event("worker_terminated", worker=name)
                        self.say(f"worker {name} terminated")
                    else:
                        proc.kill()
                        abandoned = True
                        break
        code = proc.wait()
        reader.join(timeout=5)
        status_path = self.dirs["status"] / f"{task}-{self.session}.json"
        result = read_json(status_path) if status_path.exists() and code in EXIT else {}
        status = result.get("status") or EXIT.get(code, "FAILED")
        if code not in EXIT or (code == 0 and not result):
            status = "FAILED"
        self.say(f"worker {name} exited {code} | {status} | {(time.monotonic() - started) / 60:.1f} min")
        if abandoned:
            if self._publisher is not None:
                self._publisher.abandon.set()
                self._publisher = None
        else:
            self._stop_publisher()
        self._released(proc.pid)
        self.event("worker", worker=name, task=task, status=status, exit=code)
        self._publish_log(log_path, route)
        return {"task": task, "name": name, "status": status, "exit": code, "log": str(log_path), "result": result}

    def _released(self, pid):
        """The worker process is gone and no compute process with its pid holds GPU memory."""
        rows = gpu_processes()
        if rows is None:
            return
        held = [m for p, m in rows if p == pid]
        if held:
            self.flags.append("GPU_NOT_RELEASED")
            amount = "an unknown amount" if held[0] is None else f"{held[0]} MiB"
            self.say(f"WARNING: process {pid} still holds {amount} of GPU memory after exit")
        else:
            self.say(f"worker pid {pid} released the GPU (nvidia-smi: {len(rows)} compute process(es) left)")

    def _publish_log(self, log_path, route):
        if self.transport is None or route == "local" or log_path is None or not log_path.exists():
            return
        try:
            if route == "trial":
                self.store("trial").commit({f"{self.session}/logs/{log_path.name}": log_path}, note="log",
                                           session=self.session)
            elif self.run_folder() is not None:
                self.commit("logs", {f"{self.session}/{log_path.name}": log_path}, "log")
        except Exception as error:  # noqa: BLE001 - a log upload never fails the run; it stays local
            self.say(f"log {log_path.name} stays local: {type(error).__name__}: {mask(str(error))[:200]}")

    # ---------------------------------------------------------------------------------------- run state ----
    def claim(self):
        """The sealed claim of the run, or None when the run folder does not exist."""
        if self.run_folder() is None:
            return None
        _, files, items = self.sealed("run")
        if "claim.json" not in files:
            return {"missing": True}
        return self.store("run", create=False).read_json("claim.json", files, items)

    def open_run(self):
        """RESUME semantics (§6.2.3-4). Returns the claim of an existing run, or None for a new one."""
        self.drive_required()
        exists = self.run_folder() is not None
        if not self.resume:
            require(not exists, f"The run {self.tag} already exists on Drive: choose RESUME=True (a new run is only "
                                f"created when the name is unused; never overwrite and never change the tag)")
            return None
        require(exists, f"RESUME=True but no run folder {'/'.join(self._names())} is visible through the Drive "
                        f"API; run inspect (mount, shortcut target, sync, session)")
        claim = self.claim()
        require(claim is not None and not claim.get("missing"),
                "The run folder has no sealed claim.json (an empty or foreign folder is never taken over); "
                "run inspect")
        require(claim["tag"] == self.tag and claim["arm"] == self.arm, "claim.json belongs to another arm or tag")
        self._claim = claim
        return claim

    def existing_run(self):
        """score/pre24/verify/report: the run must exist with its sealed claim (RESUME applies to ``run`` only)."""
        self.drive_required()
        require(self.run_folder() is not None, f"No run folder {'/'.join(self._names())} visible through the Drive "
                                               f"API; run inspect")
        claim = self.claim()
        require(claim is not None and not claim.get("missing"), "The run folder has no sealed claim.json; run inspect")
        require(claim["tag"] == self.tag and claim["arm"] == self.arm, "claim.json belongs to another arm or tag")
        self._claim = claim
        return claim

    def new_claim(self, preflight, profile, budget_doc, cache):
        """Create the run folder and seal claim.json with the preflight/profile of this session and the pointer to
        the verified shared cache (new run only)."""
        require(self.run_folder() is None, "The run appeared on Drive meanwhile: stop; run inspect")
        self._run_id = None
        self.run_folder(create=True)
        self.acquire_lease()
        claim = {"tag": self.tag, "arm": self.arm, "session": self.session, "created_unix": self.clock(),
                 "science_sha256": C.SCIENCE_SHA256, "science_lock": preflight["result"].get("science_lock"),
                 "code_lock": preflight["result"].get("code_lock"),
                 "shared_lock": preflight["result"].get("shared_lock"),
                 "package_lock": preflight["result"].get("package_lock"), "base_git": self.sci["base_git"],
                 "policy": self.cfg["policy"], "budget": budget_doc, "cache": cache,
                 "device": None if profile is None else profile.get("device")}
        files = {"claim.json": write_json(self.dirs["run"] / "claim.json", claim),
                 f"preflight-{self.session}.json": self.dirs["run"] / "preflight.json",
                 "schedule.json": self.dirs["run"] / "schedule.json",
                 f"budget-{self.session}.json": write_json(self.dirs["run"] / f"budget-{self.session}.json",
                                                           budget_doc)}
        for p in self.dirs["profile"].glob("profile-*.json"):
            files[f"{p.stem}-{self.session}.json"] = p
        self.commit("run", files, "claim")
        self._claim = claim
        self.say(f"run {self.tag} claimed on Drive by session {self.session} | shared cache "
                 f"{cache['manifest_sha256'][:12]}")
        return claim

    def check_locks(self, claim, result):
        """Science lock must match the claim (else BLOCKED); a different code lock is recorded as CODE_CHANGED."""
        science, code = result.get("science_lock"), result.get("code_lock")
        require(science == claim["science_lock"], "The science lock differs from the claimed run: a change of "
                                                  "policy, loss, schedule or sampling needs a new tag")
        if code != claim["code_lock"]:
            self.flags.append("CODE_CHANGED")
            self.say("CODE_CHANGED: non-science code differs from the claim (recorded; science lock equal)")

    # --------------------------------------------------------------------------------------------- local ----
    def _local_receipts(self):
        out = {}
        for p in sorted(self.dirs["train"].glob("receipt-*.json")):
            r = read_json(p)
            f = self.dirs["train"] / r["file"]
            if f.is_file() and f.stat().st_size == r["size"]:
                out[int(r["update"])] = r
        return out

    def plan_train(self):
        """Decide where training starts (contract §6.4): returns {"start", "init_sha256"?, "update"?, "final"?}."""
        from .state import descends, file_sha256

        _, final_files, final_items = self.sealed("final")
        local_final = self.dirs["train"] / "final.json"
        if "final.pt" in final_files:
            sealed = self.store("final", create=False).read_json("final.json", final_files, final_items)
            if local_final.exists():
                require(read_json(local_final)["sha256"] == sealed["sha256"],
                        "Local final.pt differs from the sealed final: FORK; stop")
            return {"final": True, "update": sealed["update"]}
        _, files, items = self.sealed("train")
        st = self.store("train", create=False)
        remote = None
        for rel in files:
            hit = RECEIPT.fullmatch(rel)
            if hit and f"ckpt-{hit[1]}.pt" in files:
                r = st.read_json(rel, files, items)
                if remote is None or r["update"] > remote["update"]:
                    remote = r
        init = st.read_json("init.json", files, items) if "init.json" in files else None
        local = self._local_receipts()
        newest = local[max(local)] if local else None
        if local_final.exists():
            receipt = read_json(local_final)
            require(remote is None or descends(receipt, remote), "Local final does not descend from the sealed "
                                                                  "checkpoint: FORK; stop")
            return {"final": True, "local_only": True, "update": receipt["update"]}
        if remote is None and init is None:
            require(newest is None, "Local checkpoints exist but nothing is sealed for this run (not even init): "
                                    "stop; run inspect")
            return {"start": "fresh", "update": 0}
        if newest is not None:
            if remote is None:
                local_init = self.dirs["train"] / "init.json"
                require(local_init.exists() and read_json(local_init)["weights_sha256"] == init["weights_sha256"],
                        "Local checkpoints do not start from the sealed init: FORK; stop")
                return {"start": "checkpoint", "update": newest["update"], "source": "local"}
            if descends(newest, remote):
                return {"start": "checkpoint", "update": newest["update"], "source": "local",
                        "remote": remote["update"]}
            require(descends(remote, newest), f"Local update {newest['update']} and Drive update {remote['update']} "
                                              f"are on different branches (FORK); stop, never guess")
        if remote is None:
            return {"start": "init", "init_sha256": init["weights_sha256"], "update": 0}
        name = f"ckpt-{remote['update']:04d}.pt"
        dest = self.dirs["train"] / name
        if not (dest.exists() and file_sha256(dest) == remote["sha256"]):
            self.fetch("train", name, dest, files, items)
        write_json(self.dirs["train"] / f"receipt-{remote['update']:04d}.json", remote)
        for rel in files:
            if (rel == "init.json" or rel.startswith("d1-")) and not (self.dirs["train"] / rel).exists():
                self.fetch("train", rel, self.dirs["train"] / rel, files, items)
        return {"start": "checkpoint", "update": remote["update"], "source": "drive"}

    def seal_local_checkpoint(self, plan):
        """A local checkpoint newer than the Drive head at a Drive step or a pause is sealed before continuing."""
        if plan.get("source") != "local" or plan["update"] == plan.get("remote"):
            return
        update = plan["update"]
        if update not in self.sci["train"]["drive_steps"] and not plan.get("seal_any"):
            return
        r = read_json(self.dirs["train"] / f"receipt-{update:04d}.json")
        self.say(f"local checkpoint {update} is newer than the Drive seal; sealing it before training continues")
        self.commit("train", {r["file"]: self.dirs["train"] / r["file"],
                              f"receipt-{update:04d}.json": self.dirs["train"] / f"receipt-{update:04d}.json"},
                    f"update {update} (sealed on resume)")

    def prepare_cache(self, pre_only=False):
        """Fetch the files of the sealed shared cache missing locally (pre24: PRE-only files); a local file must equal
        the sealed one byte for byte; the seal must be the single revision the claim of this run points to."""
        from .state import file_sha256

        rev, files, items = self.sealed("cache")
        if not files:
            return {"sealed": False}
        require(rev == 1, f"The shared cache has {rev} sealed revisions; it must be sealed exactly once")
        pointer = (self._claim or {}).get("cache")
        if pointer:
            require((files.get("manifest.json") or {}).get("sha256") == pointer["manifest_sha256"],
                    "The sealed shared cache differs from the one this run was claimed with: stop (never mix caches)")
        wanted = [r for r in files if not pre_only or r.split("/")[0] in ("pre", "bg") or r in
                  ("contexts.pt", "pre_manifest.json")]
        fetched = 0
        for rel in sorted(wanted):
            dest = self.dirs["cache"] / rel
            if dest.exists():
                require(file_sha256(dest) == files[rel]["sha256"], f"Local cache file {rel} differs from the sealed "
                                                                   f"cache: stop (never mix two caches)")
                continue
            self.fetch("cache", rel, dest, files, items)
            fetched += 1
        return {"sealed": True, "files": len(wanted), "fetched": fetched}

    def prepare_final(self, pre_only=False):
        """Sealed final weights for sampling (pre24: final.pt and final.json only, nothing POST-derived)."""
        _, files, items = self.sealed("final")
        require("final.pt" in files and "final.json" in files, "No sealed final weights of this run on Drive")
        from .state import file_sha256

        for rel in (("final.json", "final.pt") if pre_only else ("final.json", "final.pt", "records.json",
                                                                 "init.json")):
            if rel not in files:
                continue
            dest = self.dirs["train"] / rel
            if dest.exists():
                require(file_sha256(dest) == files[rel]["sha256"], f"Local {rel} differs from the sealed final")
            else:
                self.fetch("final", rel, dest, files, items)

    def prepare_pairs(self, track):
        """Sealed pairs are fetched so the worker reuses them (a pair is never generated twice)."""
        from .state import file_sha256

        _, files, items = self.sealed(track)
        fetched = 0
        for rel in sorted(files):
            if rel == f"{track}_index.json":  # the index stays on Drive: the worker rebuilds it from the receipts
                continue
            dest = self.dirs[track] / rel
            if dest.exists():
                require(file_sha256(dest) == files[rel]["sha256"], f"Local {track}/{rel} differs from the sealed "
                                                                   f"pair: stop")
                continue
            self.fetch(track, rel, dest, files, items)
            fetched += 1
        return {"sealed": len(files), "fetched": fetched}

    def prepare_scores(self, track):
        """The newest sealed scores of ``track`` when the local copy is missing (sessions sort by time)."""
        local = self.dirs["score"] / f"{track}_scores.json"
        if local.exists():
            return local
        _, files, items = self.sealed("score")
        names = sorted(r for r in files if r.endswith(f"/{track}_scores.json"))
        if not names:
            return None
        self.fetch("score", names[-1], local, files, items)
        csv = names[-1].replace("_scores.json", "_rows.csv")
        if csv in files:
            self.fetch("score", csv, self.dirs["score"] / f"{track}_rows.csv", files, items)
        return local

    # ---------------------------------------------------------------------------------------- shared cache ----
    def cache_names(self):
        """(key, Drive folder names) of the shared TRAIN24 cache; the key is the arm-independent science lock, so
        both notebooks resolve the same folder before anything is built."""
        if self._cache_key is None:
            self._cache_key = C.sha256_of({"shared_cache": L.shared_lock(self.cfg)})
        return self._cache_key, [*CACHE_ROOT, f"TRAIN24-{self._cache_key[:12]}"]

    def _cache_control(self, create):
        if self._cache_control_id is None:
            _, names = self.cache_names()
            self._cache_control_id = S.resolve(self.transport, [*names, "control"], create_last=3 if create else 0)
        return self._cache_control_id

    def cache_status(self):
        """Read only: the shared cache folder, its seal and the sessions with an unreleased cache lease."""
        key, names = self.cache_names()
        out = {"key": key, "folder": "/".join(names), "sealed": False, "revision": 0, "manifest_sha256": None,
               "gib": None, "builders": []}
        if self.transport is None:
            return out
        rev, files, _ = self.sealed("cache")
        if rev:
            out.update(sealed=True, revision=rev, files=len(files),
                       manifest_sha256=(files.get("manifest.json") or {}).get("sha256"),
                       gib=sum(f["size"] for f in files.values()) / GIB)
            return out
        sessions, _ = self._cache_lease.scan()
        out["builders"] = sorted(k for k, r in sessions.items() if k != self.session and r["released"] < r["n"])
        out["builder_leases"] = {k: sessions[k]["time"] for k in out["builders"]}
        return out

    def shared_cache(self, claim=None):
        """The one immutable TRAIN24 cache of both arms (contract §3.1.5; Codex review 2026-12-19, accepted). A
        sealed copy is fetched and verified against this session's preflight; otherwise this session builds and
        seals it under the shared-cache lease (one writer for both notebooks), or waits for the session that
        builds it. Returns {"status": "READY", "pointer": ...} or why not (this step never claims a run)."""
        polls = 0
        while True:
            rev, files, _ = self.sealed("cache")
            if rev:
                return self._use_sealed_cache(rev, files, claim)
            require(claim is None, "The claimed run points to a shared cache that is not sealed on Drive: stop; run "
                                   "inspect (the cache is never rebuilt under a claimed run)")
            won, holders = self._try_cache_lease()
            if won:
                return self._build_shared_cache()
            if polls * CACHE_POLL_SEC >= CACHE_WAIT_SEC:
                return {"status": "WAITING_FOR_CACHE", "holders": holders,
                        "reason": f"session(s) {', '.join(holders)} still build the shared cache after "
                                  f"{CACHE_WAIT_SEC // 3600} h of waiting; nothing was claimed; run again later"}
            polls += 1
            self.say(f"shared cache | session(s) {', '.join(holders)} build it; this session waits (Drive check every "
                     f"{CACHE_POLL_SEC // 60} min, at most {CACHE_WAIT_SEC // 3600} h; Stop ends the wait and "
                     f"claims nothing)")
            if self._wait_for(CACHE_POLL_SEC, "waiting for the shared cache") == "PAUSED":
                return {"status": "PAUSED", "reason": "stopped while waiting for the shared cache; nothing claimed"}

    def _try_cache_lease(self):
        """(True, []) when this session builds; after a tie with sessions that asked together the folder is read
        again CACHE_CONFIRM_SEC later (Drive listings can lag) before anything is built."""
        ok, holders, _ = self._cache_lease.acquire()
        if ok and holders:
            self.wait(CACHE_CONFIRM_SEC)
            sessions, _ = self._cache_lease.scan()
            others = self._cache_lease.holders(sessions)
            if others and self._cache_lease.winner(sessions, others) != self.session:
                self._cache_lease.release()
                return False, others
        return ok, ([] if ok else holders)

    def _build_shared_cache(self):
        _, names = self.cache_names()
        rev, files, _ = self.sealed("cache")
        if rev:  # sealed by another session while this one asked for the lease
            self._cache_lease.release()
            return self._use_sealed_cache(rev, files, None)
        self.say(f"shared cache | this session builds {'/'.join(names)} (one writer for B6 and B7; sealed once)")
        try:
            built = self.worker("cache", mode="build")
        finally:
            self._cache_lease.release()
        rev, files, _ = self.sealed("cache")
        if rev and built["status"] != "READY":  # another session sealed first: this build is kept aside locally
            aside = self.root / f"cache-unsealed-{self.session}"
            self.dirs["cache"].replace(aside)
            self.dirs["cache"].mkdir(parents=True, exist_ok=True)
            self.say(f"shared cache | sealed by another session meanwhile; this build stays aside in {aside} "
                     f"(never mixed, never deleted)")
        if rev:
            return self._use_sealed_cache(rev, files, None)
        return {"status": built["status"] if built["status"] != "READY" else "BLOCKED",
                "reason": built["result"].get("reason") or "the shared cache was built but no seal is visible"}

    def _use_sealed_cache(self, rev, files, claim):
        key, names = self.cache_names()
        require(rev == 1 and "manifest.json" in files, f"The shared cache {'/'.join(names)} has {rev} sealed "
                                                      f"revisions or no manifest: it must be sealed exactly once")
        pointer = {"key": key, "folder": "/".join(names), "revision": rev,
                   "manifest_sha256": files["manifest.json"]["sha256"], "files": len(files),
                   "gib": sum(f["size"] for f in files.values()) / GIB}
        if claim is not None:
            require((claim.get("cache") or {}).get("manifest_sha256") == pointer["manifest_sha256"],
                    "The sealed shared cache differs from the one this run was claimed with: stop (never mix caches)")
        self._check_other_cache(pointer)
        fetched = self.prepare_cache()
        verified = self.worker("cache", mode="verify")
        if verified["status"] != "READY":
            return {"status": verified["status"], "reason": verified["result"].get("reason")}
        require(verified["result"].get("manifest") == pointer["manifest_sha256"],
                "The local cache manifest differs from the sealed one")
        pointer["built_on"] = verified["result"].get("built_on")
        self.say(f"shared cache READY | {pointer['folder']} | manifest {pointer['manifest_sha256'][:12]} | "
                 f"{pointer['gib']:.2f} GiB | fetched {fetched.get('fetched', 0)} file(s) | built on "
                 f"{pointer['built_on']}")
        return {"status": "READY", "pointer": pointer, "worker": verified["result"]}

    def _check_other_cache(self, pointer):
        """One cache for both arms: a claim of the other arm that points to another manifest stops this session
        before training (Codex review 2026-12-19: separately built caches are compared before training)."""
        other = C.other(self.arm)
        claim = self.arm_claim(other)
        theirs = ((claim or {}).get("cache") or {}).get("manifest_sha256")
        require(theirs in (None, pointer["manifest_sha256"]),
                f"{other} was claimed with another shared cache ({str(theirs)[:12]}): a matched pair needs one cache; "
                f"stop and compare the two caches before training")

    def _arm_store(self, arm, phase, run):
        cfg = C.load(self.repo, arm)
        fid = S.resolve(self.transport, [phase], root=run)
        if fid is None:
            return None
        return S.ApiStore(self.transport, fid, phase_identity(cfg["tag"], arm, phase), part_bytes=self.part_bytes,
                          say=self.say, wait=self.wait)

    def arm_claim(self, arm):
        """Read only: the sealed claim of an arm's run, or None."""
        run = S.resolve(self.transport, C.load(self.repo, arm)["drive"]["run"])
        st = None if run is None else self._arm_store(arm, "run", run)
        if st is None:
            return None
        _, _, files, items = st.settled()
        return st.read_json("claim.json", files, items) if "claim.json" in files else None

    def arm_drive(self, arm):
        """Read only: one arm's sealed Drive size (GiB; the shared cache is counted apart), its full checkpoints off
        the Drive schedule and its newest sealed budget document."""
        out = {"arm": arm, "claimed": False, "sealed_gib": 0.0, "off_schedule": [], "off_schedule_gib": 0.0,
               "budget": None}
        if self.transport is None:
            return out
        run = S.resolve(self.transport, C.load(self.repo, arm)["drive"]["run"])
        if run is None:
            return out
        steps = set(self.sci["train"]["drive_steps"])
        for phase in PHASES:
            st = None if phase == "cache" else self._arm_store(arm, phase, run)
            if st is None:
                continue
            _, _, files, items = st.settled()
            out["sealed_gib"] += sum(f["size"] for f in files.values()) / GIB
            if phase == "run":
                out["claimed"] = "claim.json" in files
                names = sorted(r for r in files if re.fullmatch(r"budget-.+\.json", r))
                if names:
                    out["budget"] = st.read_json(names[-1], files, items)
            elif phase == "train":
                for rel, f in files.items():
                    hit = CKPT.fullmatch(rel)
                    if hit and int(hit[1]) not in steps:
                        out["off_schedule"].append(int(hit[1]))
                        out["off_schedule_gib"] += f["size"] / GIB
        return out

    def used_hours(self):
        """Wall hours of this run's earlier sessions from their sealed action records. A session whose runtime was
        lost before its end left no record and is not counted (said in the budget line)."""
        if self.transport is None or self.run_folder() is None:
            return {"hours": 0.0, "sessions": 0}
        _, files, items = self.sealed("logs")
        st = self.store("logs", create=False)
        hours, sessions = 0.0, set()
        for rel in sorted(files):
            if ACTION_RECORD.fullmatch(rel):
                doc = st.read_json(rel, files, items)
                if isinstance(doc.get("wall_hours"), (int, float)):
                    hours += float(doc["wall_hours"])
                    sessions.add(rel.split("/")[0])
        return {"hours": hours, "sessions": len(sessions)}

    def drive_quota(self):
        """Storage of the API account in GiB (``about.storageQuota``); free is None when no limit is reported."""
        try:
            getter = self.transport.storage_quota
        except AttributeError:
            return None
        try:
            q = getter() or {}
        except Exception as error:  # noqa: BLE001 - an unreadable quota never blocks; it is reported
            self.say(f"Drive quota not readable ({type(error).__name__}): free space not checked")
            return None
        limit, usage = q.get("limit"), q.get("usage")
        return {"limit_gib": None if limit is None else limit / GIB, "usage_gib": None if usage is None else usage / GIB,
                "free_gib": None if limit is None or usage is None else (limit - usage) / GIB}

    def _wait_for(self, seconds, what):
        """Wait ``seconds`` with a line every heartbeat; an interrupt of the cell ends the wait ("PAUSED")."""
        beat = float(self.runtime["heartbeat_sec"])
        left = float(seconds)
        try:
            while left > 0:
                step = min(beat, left)
                self.wait(step)
                left -= step
                if left > 0:
                    self.say(f"{what} | next Drive check in {left:.0f} s")
        except KeyboardInterrupt:
            self.say(f"{what}: stopped by the cell interrupt")
            return "PAUSED"
        return "OK"

    def confirm_pause(self, phase, result):
        """After a PAUSED worker the newest Drive seal of ``phase`` is read back (Codex review 2026-12-19): only a
        confirmed seal makes it safe to disconnect the runtime."""
        from .state import file_sha256

        try:
            _, files, _ = self.sealed(phase)
        except S.StoreError as error:
            files = {}
            self.say(f"PAUSE check: the {phase} seal is not readable ({mask(str(error))[:200]})")
        if phase == "train":
            local = self._local_receipts()
            newest = local[max(local)] if local else None
            name = None if newest is None else newest["file"]
            ok = newest is None or (name in files and files[name]["sha256"] == newest["sha256"])
            what = "no local checkpoint" if newest is None else f"checkpoint update {newest['update']}"
        else:
            receipts = sorted(p for p in self.dirs[phase].glob("*.json") if PAIR_RECEIPT.fullmatch(p.name))
            ok = all(p.name in files and files[p.name]["sha256"] == file_sha256(p)
                     and p.name.replace(".json", ".npz") in files for p in receipts)
            what = f"{len(receipts)} pair(s) of {phase}"
        if ok:
            self.say(f"PAUSE complete: {what} sealed on Drive and read back; it is now safe to disconnect this runtime "
                     f"(continue later with RESUME=True)")
        else:
            self.say(f"PAUSE NOT confirmed on Drive for {what}: keep this runtime connected and run the same action "
                     f"again with RESUME=True (the local state is sealed first)")
        return bool(ok)

    # ------------------------------------------------------------------------------------- profile/budget ----
    def gpu(self):
        """This runtime's GPU from nvidia-smi ({'gpu': None} without one); ``self.device`` is the torch device."""
        rows = gpu_query()
        return rows[0] if rows else {"gpu": None}

    def profile(self, route):
        """A profile of this runtime (reused when this VM already measured it with the same code), direct first,
        then CPU staging; returns (status record, profile json)."""
        dev = self.gpu()
        for mode, staged in (("direct", False), ("staged", True)):
            path = self.dirs["profile"] / f"profile-{mode}.json"
            if path.exists():
                doc = read_json(path)
                if (doc.get("device", {}).get("gpu") == dev.get("gpu")
                        and doc.get("code_lock") == self._code_lock() and doc.get("status") == "READY"):
                    self.say(f"profile {mode} of this runtime reused ({doc['device'].get('gpu')})")
                    return {"status": "READY"}, doc
                if doc.get("status") == "MEMORY_GUARD" and doc.get("code_lock") == self._code_lock() \
                        and doc.get("device", {}).get("gpu") == dev.get("gpu"):
                    continue
            result = self.worker("profile", route=route, staging=staged)
            if result["status"] == "READY":
                return result, read_json(path)
            if result["status"] not in ("MEMORY_GUARD", "MEMORY_LIMIT"):
                return result, None
            self.say(f"profile {mode}: memory guard not met; "
                     f"{'trying CPU staging of 5D activations' if not staged else 'staging does not fit either'}")
        return {"status": "MEMORY_LIMIT", "reason": "Neither direct nor staged fits the guard on this GPU; nothing "
                                                    "was changed; use a larger GPU"}, None

    def _code_lock(self):
        return L.code_lock(self.cfg)

    def budget_doc(self, profile, done_updates, cache=None):
        """Codex review 2026-12-19 (accepted). GPU hours = hours this run already used (sealed action records) + the
        remaining work + the shared cache build when this session would build it; Drive = the planned run outputs +
        full checkpoints already sealed off the schedule + a PAUSE reserve; the other arm and the shared cache (once)
        for both arms; the Drive free space against what both arms still need. Estimates, labelled as such."""
        est = profile["estimate"]
        updates = self.sci["train"]["updates"]
        left = (updates - done_updates) / updates
        remaining = (est["train_hours"] + est["d1_hours"] + est["checkpoint_io_hours"]) * left + est["oracle24_hours"]
        cache = cache or self.cache_status()
        builds = not cache["sealed"] and not cache.get("builders")
        cache_hours = est["cache_build_hours"] if builds else 0.0
        used = self.used_hours()
        total_hours = used["hours"] + remaining + cache_hours
        own = self.arm_drive(self.arm)
        reserve = PAUSE_RESERVE_CHECKPOINTS * profile["checkpoint"]["full_gib"]
        total_gib = est["drive_gib"] + own["off_schedule_gib"] + reserve
        left_gib = max(total_gib - own["sealed_gib"], 0.0)
        cache_gib = cache["gib"] if cache["sealed"] else est["cache_gib"]
        other = C.other(self.arm)
        view = self.arm_drive(other)
        theirs = view["budget"] or {}
        if theirs.get("gpu_hours_total") is not None:
            o = {"arm": other, "source": f"its newest sealed budget ({theirs.get('session')})",
                 "gpu_hours_total": theirs["gpu_hours_total"], "drive_gib_total": theirs["drive_gib_total"]}
        else:
            o = {"arm": other, "source": "no budget sealed yet: assumed equal to this arm's estimate",
                 "gpu_hours_total": est["total_run_hours"], "drive_gib_total": est["drive_gib"] + reserve}
        o.update(claimed=view["claimed"], sealed_gib=view["sealed_gib"],
                 drive_gib_left=max(o["drive_gib_total"] - view["sealed_gib"], 0.0))
        doc = {"session": self.session, "device": profile.get("device"), "staging": profile.get("staging"),
               "remaining_updates": updates - done_updates, "gpu_hours_remaining": remaining,
               "gpu_hours_cache": cache_hours, "gpu_hours_used": used["hours"], "used_sessions": used["sessions"],
               "gpu_hours_total": total_hours, "gpu_hours_pre24_optional": est["pre24_hours"],
               "drive_gib_planned": est["drive_gib"], "drive_gib_off_schedule": own["off_schedule_gib"],
               "off_schedule_checkpoints": sorted(own["off_schedule"]), "drive_gib_pause_reserve": reserve,
               "pause_reserve_checkpoints": PAUSE_RESERVE_CHECKPOINTS, "drive_gib_total": total_gib,
               "drive_gib_sealed": own["sealed_gib"], "drive_gib_left": left_gib,
               "drive_gib_pre24_optional": est["drive_gib_with_pre24"] - est["drive_gib"],
               "shared_cache": {"sealed": cache["sealed"], "gib": cache_gib, "builds_here": builds,
                                "builders": cache.get("builders", [])},
               "other_arm": o,
               "two_arms": {"gpu_hours": total_hours + o["gpu_hours_total"],
                            "drive_gib": total_gib + o["drive_gib_total"] + cache_gib},
               "drive_gib_needed_now": left_gib + o["drive_gib_left"] + (0.0 if cache["sealed"] else cache_gib),
               "drive_quota": self.drive_quota(), "estimate": est, "approved": self.approve,
               "thresholds": dict(self.budget),
               "notes": "estimates; used hours count this run's sealed action records only: a lost runtime and "
                        "the time before the claim (trial preflight/profile, a separate cache action) are not "
                        "counted; waiting for another session's cache build is not included; the thresholds are "
                        "approval points per arm, not a granted budget"}
        return doc

    def budget_gate(self, doc):
        t, h, d = self.budget, doc["gpu_hours_total"], doc["drive_gib_total"]
        quota, o, both = doc["drive_quota"] or {}, doc["other_arm"], doc["two_arms"]
        free = quota.get("free_gib")
        self.say(f"budget {self.arm} | GPU used {doc['gpu_hours_used']:.1f} h ({doc['used_sessions']} recorded "
                 f"session(s)) + remaining {doc['gpu_hours_remaining']:.1f} h ({doc['remaining_updates']} updates, "
                 f"D1, checkpoint I/O, oracle24) + shared cache {doc['gpu_hours_cache']:.1f} h = {h:.1f} h | pre24 "
                 f"if chosen +{doc['gpu_hours_pre24_optional']:.1f} h")
        self.say(f"budget {self.arm} | Drive planned {doc['drive_gib_planned']:.1f} GiB + off-schedule checkpoints "
                 f"{doc['drive_gib_off_schedule']:.1f} GiB + PAUSE reserve {doc['drive_gib_pause_reserve']:.1f} GiB "
                 f"= {d:.1f} GiB (sealed now {doc['drive_gib_sealed']:.1f} GiB) | pre24 if chosen "
                 f"+{doc['drive_gib_pre24_optional']:.1f} GiB | local disk {doc['estimate']['local_disk_gib']:.1f} GiB")
        self.say(f"budget B6+B7 | GPU {both['gpu_hours']:.1f} h | Drive {both['drive_gib']:.1f} GiB with the shared "
                 f"cache once ({doc['shared_cache']['gib']:.1f} GiB) | {o['arm']}: {o['source']} | Drive free "
                 f"{'unknown' if free is None else f'{free:.1f} GiB'} vs still needed {doc['drive_gib_needed_now']:.1f}"
                 f" GiB")
        self.say(f"approval thresholds per arm (not a granted budget): {t['gpu_hours']} GPU-h, {t['drive_gib']} GiB")
        if not self.approve:
            self.say("APPROVE_BUDGET=False: training not started. Check the numbers, set APPROVE_BUDGET = True "
                     "in cell 1 (thresholds MAX_GPU_HOURS / MAX_DRIVE_GIB) and run again")
            return False
        if h > t["gpu_hours"] or d > t["drive_gib"]:
            self.say(f"STOP: above the approval thresholds ({h:.1f} h vs {t['gpu_hours']} h; {d:.1f} GiB vs "
                     f"{t['drive_gib']} GiB): ask for approval, then raise MAX_GPU_HOURS / MAX_DRIVE_GIB; nothing "
                     f"trained")
            return False
        if free is not None and free < doc["drive_gib_needed_now"]:
            self.say(f"STOP: Drive has {free:.1f} GiB free; B6, B7 and the shared cache still need about "
                     f"{doc['drive_gib_needed_now']:.1f} GiB (PAUSE reserve included): free space first; nothing "
                     f"trained")
            return False
        if free is None:
            self.say("Drive free space unknown (the account reports no limit or no quota): not checked")
        return True

    # ------------------------------------------------------------------------------------------- actions ----
    def act(self, action):
        """One notebook action end to end; always returns a status record and leaves no publisher running."""
        require(action in ACTIONS, f"Unknown action {action!r}")
        self.say(f"action {action} | tag {self.tag} | session {self.session} | resume {self.resume} | approve "
                 f"{self.approve} | device {self.device} | local {self.root} | Drive "
                 f"{'/'.join(self._names()) if self.transport else 'not connected'}")
        if self.pause_flag().exists():
            self.pause_flag().unlink()
            self.say("an old local PAUSE flag was cleared at the start of this action")
        started = self.clock()
        try:
            out = getattr(self, f"action_{action}")()
        except SupervisorError as error:
            out = {"status": "BLOCKED", "reason": mask(str(error))}
        except S.StoreError as error:
            out = {"status": "BLOCKED", "reason": f"Drive: {mask(str(error))}"}
        finally:
            if self._publisher is not None:
                self._stop_publisher()
        out.setdefault("flags", sorted(set(self.flags)))
        out["session"] = self.session
        out["action"] = action
        out["wall_hours"] = (self.clock() - started) / 3600  # summed by the budget of a later session
        out["gpu"] = self.gpu().get("gpu")
        record = write_json(self.logs / f"action-{action}.json", {"events": self.events, **out})
        if action not in ("check", "inspect", "compare") and self.transport is not None and self._run_id:
            self._publish_log(record, "run")
        self.release_lease()
        self.say(f"{action} finished | {out['status']}" + (f" | {out.get('reason')}" if out.get("reason") else ""))
        return out

    def action_check(self):
        from . import selfcheck

        report = selfcheck.run(self.repo, self.arm, say=self.say)
        result = self.worker("check", route="local", drive=False)
        status = "CHECKED" if report["ok"] and result["status"] == "CHECKED" else "FAILED"
        return {"status": status, "selfcheck": report, "worker": result["result"]}

    def action_inspect(self):
        from . import progress

        return progress.inspect(self)

    def action_preflight(self):
        self.drive_required()
        result = self.worker("preflight", route="trial")
        return {"status": result["status"], "reason": result["result"].get("reason"), "result": result["result"]}

    def action_profile(self):
        self.drive_required()
        result, doc = self.profile("trial")
        return {"status": result["status"], "reason": result.get("reason"), "profile": doc}

    def action_cache(self):
        """Build (one writer for both arms) or fetch and verify the shared TRAIN24 cache; no claim, no training."""
        self.drive_required()
        pre = self.worker("preflight", route="trial")
        if pre["status"] != "READY":
            return {"status": pre["status"], "phase": "preflight", "reason": pre["result"].get("reason")}
        cache = self.shared_cache()
        return {"status": cache["status"], "phase": "cache", "reason": cache.get("reason"),
                "pointer": cache.get("pointer")}

    def action_run(self):
        claim = self.open_run()
        profile, cache_ready = None, False
        if claim is None:  # a new run is claimed only after preflight, profile, the budget and the shared cache
            pre = self.worker("preflight", route="trial")
            if pre["status"] != "READY":
                return {"status": pre["status"], "phase": "preflight", "reason": pre["result"].get("reason")}
            result, profile = self.profile("trial")
            if result["status"] != "READY":
                return {"status": result["status"], "phase": "profile", "reason": result.get("reason")}
            doc = self.budget_doc(profile, 0)
            if not self.budget_gate(doc):
                return {"status": "BUDGET_NOT_APPROVED", "estimate": doc}
            cache = self.shared_cache()
            if cache["status"] != "READY":
                return {"status": cache["status"], "phase": "cache", "reason": cache.get("reason")}
            claim = self.new_claim(pre, profile, doc, cache["pointer"])
            cache_ready = True
        else:
            self.acquire_lease()
            pre = self.worker("preflight", route="run")
            if pre["status"] != "READY":
                return {"status": pre["status"], "phase": "preflight", "reason": pre["result"].get("reason")}
            self.check_locks(claim, pre["result"])
        plan = self.plan_train()
        self.say(f"resume plan | {plan}")
        if plan.get("final") and not plan.get("local_only"):
            return self.sample_and_score("oracle24")
        if not plan.get("final") and profile is None:
            result, profile = self.profile("run")
            if result["status"] != "READY":
                return {"status": result["status"], "phase": "profile", "reason": result.get("reason")}
            if claim.get("device") and claim["device"].get("gpu") != profile["device"].get("gpu"):
                self.flags.append("CROSS_DEVICE")
                self.say(f"CROSS_DEVICE: claimed on {claim['device'].get('gpu')}, now {profile['device'].get('gpu')}"
                         f" (recorded; this session's own profile decides memory)")
            doc = self.budget_doc(profile, plan.get("update", 0))
            if not self.budget_gate(doc):
                return {"status": "BUDGET_NOT_APPROVED", "estimate": doc}
            path = write_json(self.dirs["run"] / f"budget-{self.session}.json", doc)
            self.commit("run", {path.name: path}, "budget")
        if not cache_ready:
            cache = self.shared_cache(claim)
            if cache["status"] != "READY":
                return {"status": cache["status"], "phase": "cache", "reason": cache.get("reason")}
        if plan.get("local_only"):
            trained = self.train({"start": "checkpoint"}, staged=False)  # seals the local final only
        else:
            self.seal_local_checkpoint(plan)
            trained = self.train(plan, staged=bool(profile.get("staging")))
        if trained["status"] != "FINAL":
            return trained
        return self.sample_and_score("oracle24")

    def train(self, plan, staged):
        self.say(f"train | start {plan['start']} | from update {plan.get('update', 0)} | staging {staged}")
        extra = {"start": plan["start"], "staging": staged}
        if plan["start"] == "init":
            extra["init_sha256"] = plan["init_sha256"]
        result = self.worker("train", **extra)
        if result["status"] == "MEMORY_LIMIT" and not staged:
            self.say("training hit MEMORY_LIMIT without staging; retrying the same configuration with CPU staging "
                     "of 5D activations from the last local checkpoint")
            plan = self.plan_train()
            extra = {"start": plan.get("start", "checkpoint"), "staging": True}
            if plan.get("start") == "init":
                extra["init_sha256"] = plan["init_sha256"]
            result = self.worker("train", **extra)
        status = result["status"]
        out = {"status": status, "phase": "train", "worker": result["result"]}
        if status == "PAUSED":
            out["pause_sealed"] = self.confirm_pause("train", result["result"])
        if status != "FINAL":
            local = self._local_receipts()
            out.update(reason=result["result"].get("reason"), last_local=max(local, default=None),
                       last_remote_verified=self.last_seal.get("train"))
        return out

    def sample_and_score(self, track):
        self.prepare_final(pre_only=track == "pre24")
        self.prepare_cache(pre_only=track == "pre24")
        pairs = self.prepare_pairs(track)
        self.say(f"{track} | sealed pairs {pairs['sealed']} | fetched {pairs['fetched']}")
        sampled = self.worker(track)
        if sampled["status"] != "DONE":
            out = {"status": sampled["status"], "phase": track, "reason": sampled["result"].get("reason"),
                   "pairs": sampled["result"].get("pairs")}
            if sampled["status"] == "PAUSED":
                out["pause_sealed"] = self.confirm_pause(track, sampled["result"])
            return out
        scored = self.worker("scoreboard" if track == "oracle24" else "scoreboard_pre24")
        if scored["status"] != "DONE":
            return {"status": scored["status"], "phase": "score", "reason": scored["result"].get("reason")}
        verified = self.worker("verify" if track == "oracle24" else "verify_pre24")
        if verified["status"] != "DONE":
            return {"status": verified["status"], "phase": "verify", "reason": verified["result"].get("reason")}
        if track == "pre24":
            self.prepare_scores("oracle24")
        report = self.worker("report")
        return {"status": report["status"], "phase": "report", "track": track,
                "review": report["result"].get("review")}

    def action_score(self):
        self.existing_run()
        self.acquire_lease()
        return self.sample_and_score("oracle24")

    def action_pre24(self):
        self.existing_run()
        self.acquire_lease()
        return self.sample_and_score("pre24")

    def action_verify(self):
        if self.transport is not None:
            self.existing_run()
            self.acquire_lease()
            self.prepare_cache()
        out = {}
        for track, task in (("oracle24", "verify"), ("pre24", "verify_pre24")):
            if self.transport is not None:
                self.prepare_pairs(track)
                self.prepare_scores(track)
            if not (self.dirs["score"] / f"{track}_scores.json").exists():
                out[track] = "NOT_SCORED" if track == "oracle24" else "PRE_NOT_RUN"
                continue
            out[track] = self.worker(task)["status"]
        ok = out.get("oracle24") == "DONE" and out.get("pre24") in ("DONE", "PRE_NOT_RUN")
        return {"status": "DONE" if ok else "INCOMPLETE", "tracks": out}

    def action_report(self):
        if self.transport is not None:
            self.existing_run()
            self.acquire_lease()
            for track in ("oracle24", "pre24"):
                self.prepare_scores(track)
        result = self.worker("report")
        return {"status": result["status"], "review": result["result"].get("review")}

    def action_compare(self):
        from . import compare

        return compare.run(self)
