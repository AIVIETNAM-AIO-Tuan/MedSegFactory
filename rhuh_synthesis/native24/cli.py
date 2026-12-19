"""Command line of one arm: ``scripts/run_msf3d_036.py`` runs B6 only, ``scripts/run_msf3d_037.py`` B7 only.

The notebooks drive the same ``Supervisor`` from the kernel; this entry point is the scripted equivalent (contract
§6.1-§6.2). Inputs are read through the Drive mount; every Drive write goes through the API (``GoogleTransport``).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import config as C

EXIT = {"PAUSED": 75, "MEMORY_LIMIT": 76, "BLOCKED": 77, "FAILED": 1, "MEMORY_GUARD": 76}
MOUNT = "/content/drive/MyDrive"


def parser(arm):
    from .supervisor import ACTIONS

    runtime = C.ARMS[arm]["runtime"]
    p = argparse.ArgumentParser(prog=Path(C.ARMS[arm]["cli"]).name,
                                description=f"{arm} · {C.ARMS[arm]['tag']} (one arm per command)")
    p.add_argument("action", choices=ACTIONS)
    p.add_argument("--resume", action="store_true", help="continue the existing run of this tag (run only)")
    p.add_argument("--approve-budget", action="store_true", help="allow training after the printed estimate")
    p.add_argument("--max-gpu-hours", type=float, help="approved GPU-hour ceiling (default from the config)")
    p.add_argument("--max-drive-gib", type=float, help="approved Drive GiB ceiling (default from the config)")
    p.add_argument("--tag", help="optional; must equal the locked tag of this arm")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    p.add_argument("--local", type=Path, default=Path(runtime["local"]))
    p.add_argument("--hf", type=Path, default=Path(runtime["hf"]))
    p.add_argument("--mount", type=Path, default=Path(MOUNT), help="Drive mount (inputs are read through it)")
    p.add_argument("--no-drive", action="store_true", help="no Drive API (check and local inspect only)")
    p.add_argument("--device", default="cuda")
    return p


def google_transport():
    """The Drive API with the Colab user's credentials (``google.colab.auth.authenticate_user`` first)."""
    import google.auth
    from googleapiclient.discovery import build

    from .storage import GoogleTransport

    credentials, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/drive"])
    return GoogleTransport(build("drive", "v3", credentials=credentials, cache_discovery=False))


def supervisor(arm, args, transport=None, **kwargs):
    from .supervisor import Supervisor

    repo = Path(args.repo).resolve()
    sci = C.load(repo, arm)["science"]
    budget = {k: v for k, v in (("gpu_hours", args.max_gpu_hours), ("drive_gib", args.max_drive_gib))
              if v is not None}
    return Supervisor(arm, repo=repo, local=args.local, hf=args.hf,
                      data_root=Path(args.mount).joinpath(*sci["data"]["synthesis_root"]),
                      mount_root=Path(args.mount).joinpath(*sci["data"]["drive_root"]), transport=transport,
                      device=args.device, resume=args.resume, approve_budget=args.approve_budget, budget=budget,
                      **kwargs)


def main(arm, argv=None, transport=None, **kwargs):
    if arm not in C.ARMS:
        raise SystemExit(f"Unknown arm {arm!r}")
    args = parser(arm).parse_args(argv)
    if args.tag is not None:
        C.check_tag(args.tag, arm)
    if transport is None and not args.no_drive and args.action != "check":
        transport = google_transport()
    out = supervisor(arm, args, transport, **kwargs).act(args.action)
    print(json.dumps({k: out.get(k) for k in ("action", "status", "session", "flags", "reason")}, ensure_ascii=False),
          flush=True)
    return EXIT.get(out["status"], 0)
