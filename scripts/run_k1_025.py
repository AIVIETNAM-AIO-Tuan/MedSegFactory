"""EXP-2026-025 command line (card ``experiments/registry/EXP-2026-025.md`` §6; handoff
``docs/CLAUDE_EXP021_025_PARALLEL.md``).

Nothing here trains, samples or touches Drive; the GPU run is the Colab notebook
``notebooks/RHUH_GBM_Colab_k1_025_r1.ipynb``. The arms R0..J2 and the two-stream S2/X2 run through the EXP-2026-021
runner with this experiment's adapter (``rhuh_synthesis/k1_025_run.py``); the card §5.3 cross-check is a separate
package (``rhuh_synthesis/k1_025_crosscheck.py``). Run from the repository root, for example
``python -m scripts.run_k1_025 --check``. The only config is ``configs/experiments/EXP-2026-025.json``.

- ``--check`` (default): validate the config strictly and print the CAPACITY plan (keys and counts) and the
  cross-check plan.
- ``--preflight``: the config, EXP-2026-020's inherited config and EXP-2026-021 r2's config (LF SHA-256), the frozen
  parent configs, every code file of the identity, the commit, the package versions, the numerical flags the run sets
  and the parameter counts of both model families built on the CPU (card §4.2: 492,213 and 494,053); exit 1 on any
  problem. CPU only.
- ``--phase G --data-root DIR --k1-record FILE --output DIR [--run-tag TAG] [--resume] [--exp020-root DIR]``: phase G
  in the declared local mode (no Drive, LOCAL_VERIFIED only) on a machine holding the private data. The output folder
  holds private derivatives: keep it outside Git. Phases BASE and CAPACITY run only in the notebook.
- ``--rescore RUN_FOLDER``: recompute every reading and the decision of a downloaded CAPACITY folder from its saved
  arrays and compare them with the stored ones (writes nothing; exit 1 on a difference).
- ``--rescore-crosscheck CROSSCHECK_FOLDER CAPACITY_FOLDER``: the same for the §5.3 package, with the CAPACITY
  folder it locked (read only); exit 1 on a difference.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # this script's own tree, also for ``python scripts/run_k1_025.py``

from rhuh_synthesis import k1_021_run as K21
from rhuh_synthesis import k1_025_crosscheck as X
from rhuh_synthesis import k1_025_run as K25

for _module in (K21, K25, X):  # never run code from another tree
    if not Path(_module.__file__).resolve().is_relative_to(REPO):
        raise SystemExit(f"rhuh_synthesis was imported from {Path(_module.__file__).parent}, not from {REPO}")


def preflight(repo_root):
    """``{"ok", "problems", ...}``: every check of the run's inputs that needs neither data nor GPU."""
    import torch

    from rhuh_synthesis import k1_025_model as M25
    from rhuh_synthesis import k1_joint_refine_model as M
    from rhuh_synthesis import k1_joint_refine_run as KR
    from rhuh_synthesis import skeleton_test_run as R

    repo = Path(repo_root).resolve()
    problems = []
    try:
        cfg = K25.load_config(repo)
    except Exception as error:  # noqa: BLE001 - reported with the other problems
        return {"ok": False, "problems": [f"config: {type(error).__name__}: {error}"]}
    try:
        frozen = R.load_frozen(repo, cfg)
    except Exception as error:  # noqa: BLE001 - reported with the other problems
        frozen = {}
        problems.append(f"frozen parent configs: {type(error).__name__}: {error}")
    missing = [name for name in K25.code_files(cfg) if not (repo / "rhuh_synthesis" / name).is_file()]
    missing += [name for name in X.CODE if not (repo / "rhuh_synthesis" / name).is_file()]
    if missing:
        problems.append(f"code files missing from this checkout: {sorted(set(missing))}")
    identity = K21.build_identity(cfg, frozen, cfg["run_tag"], repo, K21.parent_hashes(cfg))
    if identity["git_sha"] is None:
        problems.append("no git commit (the run pins a 40-character backend commit)")
    wanted = cfg["compute"]["cublas_workspace_config"]
    if torch.cuda.is_available() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != wanted:
        problems.append(f"CUBLAS_WORKSPACE_CONFIG is not {wanted!r} (set it before CUDA starts)")
    before = K21.compute_flags()
    after = K21.set_compute_flags(cfg)
    expected = {"deterministic_algorithms": True, "deterministic_warn_only": True, "cudnn_benchmark": False}
    wrong = {k: after[k] for k, v in expected.items() if after[k] is not v}
    if wrong:
        problems.append(f"numerical flags after setting them: {wrong}")
    try:
        counts = K21.check_plan_counts(cfg)
    except ValueError as error:
        counts = None
        problems.append(f"plan counts: {error}")
    stated = cfg["architecture"]["parameters"]
    parameters = {"old_family": M.parameter_count(K25.build_model(cfg, "J2")),
                  "two_stream": M.parameter_count(K25.build_model(cfg, "X2"))}
    parameters["block"] = parameters["two_stream"] - parameters["old_family"]
    if parameters != {k: stated[k] for k in ("old_family", "two_stream", "block")}:
        problems.append(f"parameter counts {parameters} differ from the config's {stated}")
    try:
        crosscheck = X.plan(cfg)
    except ValueError as error:
        crosscheck = None
        problems.append(f"cross-check plan: {error}")
    return {"ok": not problems, "problems": problems, "experiment": cfg["experiment"], "run_tag": cfg["run_tag"],
            "version": cfg["version"], "plan_counts": counts, "parameters": parameters,
            "architecture_id": M25.ARCHITECTURE_ID,
            "crosscheck": None if crosscheck is None else {k: crosscheck[k] for k in (
                "run_tag", "planned_units", "runs", "anchor_tolerance")},
            "git_sha": identity["git_sha"], "git_dirty": identity["git_dirty"],
            "code_files": len(identity["code_sha256"]), "identity_sha256": identity["identity_sha256"],
            "planned_units": len(K21.planned_keys(cfg)), "environment": KR.environment(),
            "torch_cuda": torch.cuda.is_available(), "flags_before": before, "flags_set": after,
            "cublas_workspace_config_wanted": cfg["compute"]["cublas_workspace_config"],
            "note": "CUBLAS_WORKSPACE_CONFIG must be set before CUDA starts (the notebook's first cell)"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate the config and print the plans (default)")
    mode.add_argument("--preflight", action="store_true", help="check config, parents, code, flags, models (CPU)")
    mode.add_argument("--phase", choices=K21.PHASES, help="run one phase in the local mode (only G here)")
    mode.add_argument("--rescore", metavar="RUN_FOLDER", help="recompute and compare a CAPACITY folder's readings")
    mode.add_argument("--rescore-crosscheck", nargs=2, metavar=("CROSSCHECK_FOLDER", "CAPACITY_FOLDER"),
                      help="recompute and compare the §5.3 package's readings")
    parser.add_argument("--repo-root", default=".", help="repository root holding configs/ (default: .)")
    parser.add_argument("--data-root", help="phase G: the RHUH EXP-2026-001 folder (split/split.json inside)")
    parser.add_argument("--k1-record", help="phase G: K1's record.json (checked by its SHA-256)")
    parser.add_argument("--output", help="phase G: the private folder that receives the run folder")
    parser.add_argument("--run-tag", default=K25.RUN_TAG, help=f"phase G: the exact run tag ({K25.RUN_TAG})")
    parser.add_argument("--resume", action="store_true", help="phase G: resume this exact run tag")
    parser.add_argument("--exp020-root", help="phase G: a local copy of EXP-2026-020's run folder (optional)")
    args = parser.parse_args()
    if args.rescore:
        result = K21.rescore_folder(Path(args.rescore))
        print(json.dumps({"equal": result["equal"], "decision": result["decision"],
                          "differences": result["differences"][:50],
                          "differences_total": len(result["differences"])}, indent=1))
        if result["equal"] is not True:
            raise SystemExit(1)
        return
    if args.rescore_crosscheck:
        result = X.rescore(*(Path(p) for p in args.rescore_crosscheck))
        print(json.dumps({**result, "differences": result["differences"][:50],
                          "differences_total": len(result["differences"])}, indent=1))
        if result["equal"] is not True:
            raise SystemExit(1)
        return
    if args.preflight:
        report = preflight(args.repo_root)
        print(json.dumps(report, indent=1, default=str))
        if not report["ok"]:
            raise SystemExit(1)
        return
    if args.phase:
        if args.phase != "G":
            raise SystemExit("Phases BASE and CAPACITY run in the Colab notebook (GPU, K1 weights, Drive)")
        needed = {"--data-root": args.data_root, "--k1-record": args.k1_record, "--output": args.output}
        absent = [name for name, value in needed.items() if not value]
        if absent:
            raise SystemExit(f"phase G needs {absent}")
        state = K25.prepare_local(repo_root=args.repo_root, data_root=args.data_root, k1_record_path=args.k1_record,
                                  output_root=args.output, resume=args.resume, exp020_root=args.exp020_root,
                                  run_tag=args.run_tag)
        K21.run_phase(state, "G")
        K21.summarize(state)
        if state.blocked:
            raise SystemExit(1)
        return
    cfg = K25.load_config(args.repo_root)
    crosscheck = X.plan(cfg)
    print(json.dumps({"capacity": K25.plan(cfg), "crosscheck": crosscheck}, indent=1))


if __name__ == "__main__":
    main()
