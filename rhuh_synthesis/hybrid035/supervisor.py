"""One worker per GPU task. Never hold torch CUDA memory between arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4


def launch(repo, root, local, scratch, task, **kwargs):
    logs = local / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    name = f"{task}-{kwargs.get('arm', '')}-{uuid4().hex[:8]}"
    receipt = logs / (name + ".json")
    job = {"task": task, "root": str(root), "local": str(local), "scratch": str(scratch),
           "result": str(receipt), **kwargs}
    args = [sys.executable, "-u", "-m", "rhuh_synthesis.hybrid035.worker", json.dumps(job)]
    print("START", name, "· CPU staging", kwargs.get("offload", False), flush=True)
    start = time.monotonic()
    with subprocess.Popen(args, cwd=repo, env=dict(os.environ, PYTHONUNBUFFERED="1",
                                                  PYTHONIOENCODING="utf-8")) as worker:
        try:
            while worker.poll() is None:
                try:
                    worker.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    print(name, "alive", round(time.monotonic() - start), "s", flush=True)
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()
    print("EXIT", name, "·", worker.returncode, "· worker released", flush=True)
    if worker.returncode or not receipt.exists():
        raise RuntimeError(f"{name} stopped. Check the traceback above. Retain the sealed Drive data.")
    obj = json.loads(receipt.read_bytes())
    canonical = json.dumps(obj["data"], ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False) + "\n"
    if hashlib.sha256(canonical.encode()).hexdigest() != obj["sha256"]:
        raise ValueError("Invalid worker receipt")
    print(name, obj["data"], flush=True)
    return obj["data"]


def schedule(action, arm, call):
    if action == "verify":
        return call("verify")
    info = call("inspect")
    if info["status"] == "scored":
        return call("review") if action == "run" else info
    if info["status"] != "final":
        for staged in ([False, True] if arm == "B5" else [False]):
            result = call("profile", offload=staged)
            if result["status"] == "memory":
                print(arm, "profile exceeds available memory", flush=True)
                continue
            if result["status"] != "ready" or not result["ok"]:
                raise RuntimeError("Expected an approved real profile")
            if action == "profile":
                return result
            result = call("train", offload=staged)
            if result["status"] == "final":
                break
            if result["status"] != "memory":
                raise RuntimeError("Training did not commit a final model")
        else:
            return {"status": "memory", "phase": "training/profile", "detail": result}
    elif action == "profile":
        return info
    result = call("score")
    if result["status"] == "memory":
        return {"status": "memory", "phase": "score", "checkpoint": "final"}
    if result["status"] != "scored":
        raise RuntimeError("Scoring incomplete")
    return call("review")


def main():
    repo = Path(__file__).resolve().parents[2]
    cfg = json.loads((repo / "configs/experiments/EXP-2026-035.json").read_bytes())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "profile", "run", "verify", "report"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=cfg["defaults"])
    args = parser.parse_args()
    arms = args.arms or cfg["defaults"]
    if len(set(arms)) != len(arms):
        parser.error("An arm may only run once")
    root, local = args.root.resolve(), args.local.resolve()
    if local.is_relative_to(root) or root.is_relative_to(local) or local.is_relative_to(Path("/content/drive")):
        parser.error("Use local scratch separate from Drive")
    if args.action != "check" and not root.is_dir():
        raise FileNotFoundError(root)
    local.mkdir(exist_ok=True, parents=True)
    if args.action in ("check", "report"):
        with tempfile.TemporaryDirectory(dir=local) as scratch:
            launch(repo, root, local, scratch, args.action)
        return
    if args.action == "run":
        with tempfile.TemporaryDirectory(dir=local) as scratch:
            launch(repo, root, local, scratch, "prepare")
    results = {}
    for arm in arms:
        # New, private scratch only. Never delete, rename or replace a Drive checkpoint.
        with tempfile.TemporaryDirectory(prefix=arm + "-", dir=local) as scratch:
            def call(task, *, scratch=scratch, arm=arm, **kwargs):
                return launch(repo, root, local, scratch, task, arm=arm, **kwargs)
            results[arm] = schedule(args.action, arm, call)
            if results[arm]["status"] == "memory":
                print(f"{arm} MEMORY_LIMIT · giữ nguyên cấu hình, chuyển sang nhánh tiếp theo", flush=True)
            if args.action == "run" and results[arm]["status"] == "scored":
                call("report")
    states = {a: row["status"] for a, row in results.items()}
    partial = "memory" in states.values() or (args.action == "run" and set(states.values()) != {"scored"})
    print("EXP035_PARTIAL" if partial else "EXP035_" + args.action.upper() + "_DONE", states, flush=True)


if __name__ == "__main__":
    main()
