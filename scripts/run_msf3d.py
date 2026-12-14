"""EXP-2026-029 command line (card ``experiments/registry/EXP-2026-029.md`` §9 "CLI, notebook"). It parses arguments
and calls ``rhuh_synthesis.msf3d`` only; the GPU phases run from the Colab notebook through the same module.

Run from the repository root, for example ``python scripts/run_msf3d.py --check``.

- ``--check`` (default): the config (strict JSON), the architecture spec (pinned SHA-256), the vendored MSF hashes, the
  sample plan and, unless ``--no-counts``, the parameter counts of the 3D models built on the meta device against the
  spec. Exit 1 on any problem. CPU only, no data, no weights.
- ``--preflight --data-root DIR --output DIR [--bundle FILE] [--exp022-summary FILE] [--no-codecs]``: the read-only
  CPU data preflight (``cohort.preflight``: PRE locks, POST targets, coverage, format round trips, P1/N1); writes one
  JSON summary with aliases only. No weights, no GPU.
- ``--phase PHASE --output DIR [--resume] [--pipeline MODULE:FUNCTION] [--data-root DIR] [--approve-budget]
  [--declare-blocked-resource]``: phases G..PHASE in the declared local mode (no Drive). The output folder holds
  private derivatives: keep it outside Git.
- ``--rescore RUN_FOLDER [--pipeline MODULE:FUNCTION] [--data-root DIR]``: recompute the codec decisions and the
  evaluation tables of a downloaded run folder from its saved outputs and compare them byte for byte with the stored
  files (writes nothing; exit 1 on a difference).
- ``--export RUN_FOLDER --output DIR [--data-root DIR] [--no-montage]``: every committed sample of a downloaded run
  folder (hashes checked) as RAW image / ids NIfTI with the frame affine, a sidecar and a three-plane montage
  (``msf3d.export``). The run folder is only read; the output folder holds private derivatives: keep it outside Git.

The pipeline factory (default ``rhuh_synthesis.msf3d.pipeline:build_pipeline``) is called as
``factory(cfg, repo_root=..., data_root=..., say=print)`` and must return an object with ``run.PIPELINE_METHODS``.
"""
import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # this script's own tree, also for ``python scripts/run_msf3d.py``

from rhuh_synthesis.msf3d import run as R

if not Path(R.__file__).resolve().is_relative_to(REPO):  # never run code from another tree
    raise SystemExit(f"rhuh_synthesis was imported from {Path(R.__file__).parent}, not from {REPO}")

CONFIG = REPO / "configs" / "experiments" / "EXP-2026-029.json"
DEFAULT_PIPELINE = "rhuh_synthesis.msf3d.pipeline:build_pipeline"


def _pipeline(target, cfg, data_root):
    module, _, name = target.partition(":")
    factory = getattr(importlib.import_module(module), name or "build_pipeline")
    return factory(cfg, repo_root=REPO, data_root=None if data_root is None else Path(data_root), say=print)


def _git_sha():
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _print(obj):
    print(R.redact(json.dumps(R.plain(obj), indent=1, sort_keys=True, ensure_ascii=False)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="config, spec, upstream hashes, plan, parameter counts")
    mode.add_argument("--preflight", action="store_true", help="read-only CPU data preflight (no weights)")
    mode.add_argument("--phase", choices=R.PHASES, help="run phases G..PHASE in local mode")
    mode.add_argument("--rescore", metavar="RUN_FOLDER", help="read-only recompute of a downloaded run folder")
    mode.add_argument("--export", metavar="RUN_FOLDER", help="NIfTI, sidecars and montages of committed samples")
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--no-counts", action="store_true", help="--check without the meta-device parameter counts")
    parser.add_argument("--data-root", help="the accepted TRAIN exports (synthesis/EXP-2026-001)")
    parser.add_argument("--output", help="the preflight folder or the local run root (outside Git)")
    parser.add_argument("--bundle", help="the pinned soft-cavity bundle (preflight)")
    parser.add_argument("--exp022-summary", help="EXP-2026-022's summary for the comparison (preflight)")
    parser.add_argument("--no-codecs", action="store_true", help="preflight without the format round trips")
    parser.add_argument("--no-montage", action="store_true", help="--export without the montages")
    parser.add_argument("--resume", action="store_true", help="continue the run folder under --output")
    parser.add_argument("--pipeline", default=DEFAULT_PIPELINE, help="MODULE:FUNCTION building the pipeline")
    parser.add_argument("--approve-budget", action="store_true", help="the researcher's budget approval")
    parser.add_argument("--declare-blocked-resource", action="store_true",
                        help="the researcher declares BLOCKED_RESOURCE when this GPU lacks memory")
    args = parser.parse_args(argv)

    if args.preflight:
        if not args.data_root or not args.output:
            parser.error("--preflight needs --data-root and --output")
        from rhuh_synthesis.msf3d import cohort

        summary = cohort.preflight(Path(args.data_root), Path(args.output), bundle_path=args.bundle,
                                   exp022_summary_path=args.exp022_summary, run_codecs=not args.no_codecs)
        _print({"written": summary.get("written"), "pre_cases_ready": summary.get("pre_cases_ready"),
                "coverage": summary.get("coverage"), "soft_cavity": summary.get("soft_cavity")})
        return 0
    cfg = R.load_config(args.config)
    if args.phase:
        if not args.output:
            parser.error("--phase needs --output (a local folder outside Git)")
        from rhuh_synthesis.msf3d.spec import load_spec

        pipeline = _pipeline(args.pipeline, cfg, args.data_root)
        state = R.start(cfg=cfg, spec=load_spec(REPO), local_root=Path(args.output), pipeline=pipeline,
                        resume=args.resume, approve_budget=args.approve_budget,
                        declare_blocked_resource=args.declare_blocked_resource, git_sha=_git_sha())
        result = R.run(state, until=args.phase)
        _print({"result": {k: result[k] for k in ("status", "message", "phase")}, "summary": R.summarize(state)})
        return 0 if result["status"] == "OK" else 2
    if args.rescore:
        pipeline = _pipeline(args.pipeline, cfg, args.data_root)
        result = R.rescore(Path(args.rescore), cfg=cfg, pipeline=pipeline)
        _print(result)
        return 0 if result["equal"] else 1
    if args.export:
        if not args.output:
            parser.error("--export needs --output (a local folder outside Git and outside the run folder)")
        from rhuh_synthesis.msf3d import export

        pipeline = _pipeline(args.pipeline, cfg, args.data_root)
        summary = export.export_run(Path(args.export), cfg=cfg, pipeline=pipeline, out_dir=Path(args.output),
                                    montages=not args.no_montage)
        _print({k: summary[k] for k in ("exported", "skipped", "items_sha256")})
        return 0
    result = R.check(REPO, args.config, counts=not args.no_counts)
    _print(result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
