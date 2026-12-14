"""EXP-2026-030 command line (card ``experiments/registry/EXP-2026-030.md`` §6, §6.2). It parses arguments and calls
``rhuh_synthesis.msf3d.vae030_run`` only; the notebook runs the same module (with the Drive API mirror).

Run from the repository root, for example ``python scripts/run_msf3d_030.py --check``.

- ``--check`` (default): the EXP030 config (strict JSON), the parent config's pinned SHA-256, the consistency of the
  two configs (thresholds, modes, roles, budget) and the run plans of the three run folders. CPU only, no data.
- ``--orchestrate --output DIR [--resume] [--mode AUTO_PRETRAIN|DIAGNOSTIC_ONLY] [--fit-arms A0,A1]
  [--data-root DIR] [--r1-reference FILE] [--backend MODULE:FUNCTION]``: the whole launch in the declared local mode
  (no Drive): checks, the C1 decision, the adaptation when the decision table requires it, the V re-check and the
  report. Without ``--mode`` / ``--fit-arms`` a new launch takes the config defaults and a resume the recorded launch;
  another value on resume is refused. The output folder holds private derivatives: keep it outside Git.
- ``--rescore DIAG_RUN [--fit-run A0=DIR] [--fit-run A1=DIR] [--data-root DIR]``: recompute every decision and table
  from downloaded run folders and compare byte for byte (writes nothing; exit 1 on a difference).
- ``--export DIAG_RUN [--fit-run ARM=DIR ...] --output DIR [--data-root DIR] [--no-montage]``: NIfTI reconstructions
  with the frame affine and before / after montages (the run folders are only read).

The backend factory (default ``rhuh_synthesis.msf3d.vae030_backend:build_backend``) is called as
``factory(cfg, parent_cfg, repo_root=..., data_root=..., say=print)`` and must return ``vae030_run.BACKEND_METHODS``.
"""
import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # this script's own tree, also for ``python scripts/run_msf3d_030.py``

from rhuh_synthesis.msf3d import run as R
from rhuh_synthesis.msf3d import vae030_run as V3

if not Path(V3.__file__).resolve().is_relative_to(REPO):  # never run code from another tree
    raise SystemExit(f"rhuh_synthesis was imported from {Path(V3.__file__).parent}, not from {REPO}")

CONFIG = REPO / "configs" / "experiments" / "EXP-2026-030.json"
DEFAULT_BACKEND = "rhuh_synthesis.msf3d.vae030_backend:build_backend"


def _backend(target, cfg, parent, data_root):
    module, _, name = target.partition(":")
    factory = getattr(importlib.import_module(module), name or "build_backend")
    return factory(cfg, parent, repo_root=REPO, data_root=None if data_root is None else Path(data_root), say=print)


def _git_sha():
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _print(obj):
    print(R.redact(json.dumps(R.plain(obj), indent=1, sort_keys=True, ensure_ascii=False)))


def _fit_runs(values):
    out = {}
    for value in values or []:
        arm, _, folder = value.partition("=")
        if arm not in V3.FIT_ARMS or not folder:
            raise SystemExit(f"--fit-run needs ARM=DIR with ARM in {V3.FIT_ARMS}, got {value!r}")
        out[arm] = Path(folder)
    return out


def check(config_path):
    cfg, parent = V3.load_configs(REPO, config_path)
    problems = V3.config_problems(cfg, parent)
    plans = {key: V3._plan_of(cfg, parent, key) for key in (V3.DIAG, *V3.FIT_ARMS)}
    return {"ok": not problems, "problems": problems, "run_tags": cfg["run_tags"],
            "launch": {k: cfg["launch"][k] for k in ("mode_default", "fit_arms_default", "fit_arms_allowed")},
            "plan_sha256": {key: V3._sha(plan) for key, plan in plans.items()},
            "config_sha256": R.config_sha256(cfg), "parent_config_sha256": R.config_sha256(parent),
            "budget": {"updates_per_arm": cfg["fit"]["updates"], "epochs": cfg["fit"]["epochs"],
                       "note": "time and memory are unknown until the profile on the session's GPU"}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="configs, parent pin, consistency and plans")
    action.add_argument("--orchestrate", action="store_true", help="the whole launch in local mode")
    action.add_argument("--rescore", metavar="DIAG_RUN", help="read-only recompute of downloaded run folders")
    action.add_argument("--export", metavar="DIAG_RUN", help="NIfTI reconstructions and montages")
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--output", help="the local run root (orchestrate) or the export folder (outside Git)")
    parser.add_argument("--resume", action="store_true", help="continue the launch under --output")
    parser.add_argument("--mode", choices=V3.MODES, help="AUTO_PRETRAIN (default) or DIAGNOSTIC_ONLY")
    parser.add_argument("--fit-arms", help="comma-separated arms, e.g. A0,A1 (default) or A1")
    parser.add_argument("--data-root", help="the accepted TRAIN exports (synthesis/EXP-2026-001)")
    parser.add_argument("--r1-reference", help="the pinned EXP029 r1 V/decision_class_separated_rgb.json")
    parser.add_argument("--fit-run", action="append", help="ARM=DIR of a downloaded fit run (rescore, export)")
    parser.add_argument("--no-montage", action="store_true", help="--export without the montages")
    parser.add_argument("--backend", default=DEFAULT_BACKEND, help="MODULE:FUNCTION building the backend")
    args = parser.parse_args(argv)

    if args.orchestrate or args.rescore or args.export:
        cfg, parent = V3.load_configs(REPO, args.config)
    if args.orchestrate:
        if not args.output:
            parser.error("--orchestrate needs --output (a local folder outside Git)")
        backend = _backend(args.backend, cfg, parent, args.data_root)
        settings = {"local_root": str(args.output), "resume": args.resume, "mode": args.mode,
                    "fit_arms": None if not args.fit_arms else [a.strip() for a in args.fit_arms.split(",")],
                    "r1_reference": args.r1_reference}
        result = V3.orchestrate(settings, cfg=cfg, parent_cfg=parent, backend=backend, git_sha=_git_sha(),
                                versions={"python": sys.version.split()[0]})
        _print(result)
        return 0 if result["status"] == "COMPLETE" else 2
    if args.rescore:
        backend = _backend(args.backend, cfg, parent, args.data_root)
        result = V3.rescore(Path(args.rescore), _fit_runs(args.fit_run), cfg=cfg, parent_cfg=parent, backend=backend,
                            r1_reference=args.r1_reference)
        _print(result)
        return 0 if result["equal"] else 1
    if args.export:
        if not args.output:
            parser.error("--export needs --output (outside Git and outside every run folder)")
        backend = _backend(args.backend, cfg, parent, args.data_root)
        summary = V3.export(Path(args.export), _fit_runs(args.fit_run), cfg=cfg, parent_cfg=parent, backend=backend,
                            out_dir=Path(args.output), montages=not args.no_montage)
        _print({k: summary[k] for k in ("exported", "items_sha256")})
        return 0
    result = check(args.config)
    _print(result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
