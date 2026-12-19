"""The supervisor never imports torch. Child exit releases the complete CUDA context."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path


def launch(repo, root, paths, task, heartbeat, **extra):
    name = f"{task}-{extra.get('arm', '')}-{uuid.uuid4().hex[:10]}"
    root.mkdir(parents=True, exist_ok=True)
    receipt = root / (name + ".json")
    job = {**paths, **extra, "task": task, "result": str(receipt)}
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "rhuh_synthesis.hybrid034.worker",
        json.dumps(job),
    ]
    print("START", name, flush=True)
    start = time.monotonic()
    with (root / (name + ".log")).open("x", encoding="utf-8") as log:
        p = subprocess.Popen(
            cmd,
            cwd=repo,
            env=dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        def display():
            for line in p.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()

        thread = threading.Thread(target=display, daemon=True)
        thread.start()
        try:
            while p.poll() is None:
                try:
                    p.wait(timeout=heartbeat)
                except subprocess.TimeoutExpired:
                    print(
                        name, "alive", round(time.monotonic() - start), "s", flush=True
                    )
        finally:
            if p.poll() is None:
                p.terminate()
                p.wait()
            thread.join()
            p.stdout.close()
    print(
        "EXIT",
        name,
        "code",
        p.returncode,
        "elapsed",
        round(time.monotonic() - start),
        "s · worker released",
        flush=True,
    )
    if p.returncode or not receipt.exists():
        raise RuntimeError(
            f"{name} interrupted. Read original traceback above. Resume from the sealed run. Log {log.name}"
        )
    obj = json.loads(receipt.read_text(encoding="utf-8"))
    data = (
        json.dumps(
            obj["data"], ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False
        )
        + "\n"
    )
    if hashlib.sha256(data.encode()).hexdigest() != obj["sha256"]:
        raise ValueError("Invalid worker report")
    result = obj["data"]["result"]
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def plan_jobs(cfg, call, status, arms, action):
    if status["codec"] is None:
        if not status["final_hr"] and not call("profile-codec")["ok"]:
            raise RuntimeError(
                "Insufficient VRAM headroom for HR. Resume on a larger GPU."
            )
        decision = call("codec")
    else:
        decision = status["codec"]
    if decision["decision"] != "CODEC_PASS":
        print("BLOCKED_CODEC · no diffusion training", decision["reasons"], flush=True)
        return "BLOCKED_CODEC"
    if action == "codec":
        return "CODEC_PASS"
    completed = call("inspect", arms=arms)
    remaining = [a for a in arms if completed[a] == "pending"]
    ready = [a for a in arms if completed[a] == "final"]
    if ready and action == "profile":
        print("Already trained; no optimizer profile required for", ready, flush=True)
        if not remaining:
            return "SCORE_ONLY_READY"
    for arm in ready if action == "run" else []:
        call("score", arm=arm)
        call("report")
    if not remaining:
        if not ready:
            call("report")
        return "SCORED_FROM_FINAL" if ready else "ALREADY_SCORED"
    locked = status["layout"]
    candidates = [locked] if locked else cfg["pack_zyx"]
    for factors in candidates:
        profiles = {}
        for arm in cfg["arms"]:
            p = call("profile", factors=factors, arm=arm)
            if not p["ok"]:
                print("Insufficient headroom", arm, factors, flush=True)
                break
            profiles[arm] = p
        else:
            break
    else:
        raise RuntimeError(
            "No safe matched grid on this GPU. Resume on a larger GPU, keep the same run."
        )
    if (
        cfg["optional"] in remaining
        and not call("profile", factors=factors, arm=cfg["optional"])["ok"]
    ):
        print("Optional FULL16 skipped on matched layout", flush=True)
        remaining.remove(cfg["optional"])
    print(
        "Matched grid factors",
        factors,
        " · projected hours excluding I/O",
        {a: round(p["projected_train_h"], 2) for a, p in profiles.items()},
        flush=True,
    )
    if not remaining:
        return "OPTIONAL_RESOURCE_LIMIT"
    if action == "profile":
        return "PROFILE_ONLY"
    call("choose", factors=factors, profiles=profiles)
    call("cache")
    for arm in remaining:
        call("train", arm=arm)
        call("score", arm=arm)
        call("report")
    return "FINISHED_REQUESTED_MAIN_ARMS"


def main(repo):
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=[
            "check",
            "profile-codec",
            "codec",
            "profile",
            "run",
            "verify",
            "report",
        ],
    )
    p.add_argument("--local", type=Path, default=Path("/content/exp034_local"))
    p.add_argument("--drive", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--arms", nargs="+")
    args = p.parse_args()
    cfg = json.loads(
        (repo / "configs/experiments/EXP-2026-034.json").read_text(encoding="utf-8")
    )
    arms = args.arms or cfg["arms"]
    if len(set(arms)) != len(arms) or not set(arms) <= set(
        cfg["arms"] + [cfg["optional"]]
    ):
        p.error("Unknown or repeated arm")
    local = args.local.resolve()
    paths = {}
    if args.action != "check":
        if not args.drive or not args.drive.is_dir():
            p.error("Supply the mounted RHUH-GBM directory")
        drive = args.drive.resolve()
        if (
            local.is_relative_to(drive)
            or drive.is_relative_to(local)
            or str(local).startswith("/content/drive/")
        ):
            p.error("Use scratch on the runtime disk")
        if args.action == "verify":
            # A fresh tree forces readback of every remote part, even on an existing runtime.
            local = local / ("verify-" + uuid.uuid4().hex)
        paths = {
            "local": str(local),
            "remote": str(drive / cfg["experiment"] / cfg["run_tag"]),
            "data": str(drive / "synthesis/EXP-2026-001"),
        }

    def call(task, **extra):
        return launch(repo, local / "logs", paths, task, cfg["heartbeat_sec"], **extra)

    if args.action in ("check", "verify", "report", "profile-codec"):
        return call(args.action)
    status = call("bind", resume=args.resume)
    if args.action == "profile" and status["codec"] is None:
        raise RuntimeError(
            "Run HR before the JCA profile. No training in profile-only mode."
        )
    result = plan_jobs(cfg, call, status, arms, args.action)
    print("EXP034", result, flush=True)
    return result
