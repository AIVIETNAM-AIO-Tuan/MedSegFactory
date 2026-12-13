"""EXP-2026-021 command line (card ``experiments/registry/EXP-2026-021.md``, handoff ``docs/K1_JOINT_HANDOFF.md`` §4).

Nothing here trains, samples or touches Drive; the GPU runs are the Colab notebooks
``notebooks/RHUH_GBM_Colab_k1_021_r1.ipynb`` (r1), ``notebooks/RHUH_GBM_Colab_k1_021_r2.ipynb`` (r2, card A5) and
``notebooks/RHUH_GBM_Colab_k1_021_r3.ipynb`` (r3, card A6). Run from the repository root, for example
``python -m scripts.run_k1_021 --check``.

``--config`` names the revision: only the registered configs are accepted (``configs/experiments/EXP-2026-021.json``
for r1, the default, ``configs/experiments/EXP-2026-021-r2.json`` for r2 and ``configs/experiments/EXP-2026-021-r3.json``
for r3); any other path is refused.

- ``--check`` (default): validate the config strictly and print the plan (planned keys and counts).
- ``--preflight [--config PATH]``: the config, EXP-2026-020's inherited config (LF SHA-256), the frozen parent
  configs, every code file of the identity, the commit, the package versions and the numerical flags the run sets;
  exit 1 on any problem. CPU only.
- ``--phase G --data-root DIR --k1-record FILE --output DIR --run-tag TAG [--resume] [--exp020-root DIR]``: phase G
  in the declared local mode (no Drive, LOCAL_VERIFIED only) on a machine holding the private data: the pilot
  patches, K1's lineage and soft cavity, the geometry lock, the card's expected inputs and the selectors. The output
  folder holds private derivatives: keep it outside Git. Phases BASE and CAPACITY run only in the notebook.
- ``--rescore RUN_FOLDER``: recompute every reading and the decision from the run's saved arrays (file hashes and
  NIfTI pairs included) and compare them with the stored ones; the revision is the run's own (its config snapshot);
  writes nothing; exit 1 on a difference.
- ``--j2-replication R1_FOLDER R2_FOLDER``: the descriptive J2 r1/r2 table of card A5.3 from two downloaded run
  folders (r1's scores checked against the SHA-256 in r2's config snapshot); writes nothing.
- ``--r2-history R2_FOLDER R3_FOLDER``: the descriptive J2/J3 r2/r3 table of card A6.4 item 4 from two downloaded
  run folders (r2's config, identity and scores checked against the parent in r3's config snapshot); an r2 folder
  that does not verify prints MISSING_COMPARISON (card A6.6: never part of the decision); writes nothing.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))  # this script's own tree, also for ``python scripts/run_k1_021.py``

from rhuh_synthesis import k1_021_run as K

if not Path(K.__file__).resolve().is_relative_to(REPO):  # handoff Q12: never run code from another tree
    raise SystemExit(f"rhuh_synthesis was imported from {Path(K.__file__).parent}, not from {REPO}")


def revision_of(repo_root, config):
    """The revision a ``--config`` path names (r1 when absent); any unregistered path is refused."""
    if config is None:
        return "r1"
    revision = K.revision_of_path(repo_root, config)
    if revision is None:
        raise SystemExit(f"this runner reads only the registered configs {sorted(K.CONFIGS.values())}")
    return revision


def preflight(repo_root, config=None):
    """``{"ok", "problems", ...}``: every check of the run's inputs that needs neither data nor GPU."""
    import torch

    from rhuh_synthesis import k1_joint_refine_run as KR
    from rhuh_synthesis import skeleton_test_run as R

    repo = Path(repo_root).resolve()
    problems = []
    revision = "r1" if config is None else K.revision_of_path(repo, config)
    if revision is None:
        return {"ok": False, "problems": [f"this runner reads only the registered configs {sorted(K.CONFIGS.values())}"]}
    try:
        cfg = K.load_config(repo, revision)
    except Exception as error:  # noqa: BLE001 - reported with the other problems
        return {"ok": False, "problems": problems + [f"config: {type(error).__name__}: {error}"]}
    try:
        frozen = R.load_frozen(repo, cfg)
    except Exception as error:  # noqa: BLE001 - reported with the other problems
        frozen = {}
        problems.append(f"frozen parent configs: {type(error).__name__}: {error}")
    missing = [name for name in K.code_files(cfg) if not (repo / "rhuh_synthesis" / name).is_file()]
    if missing:
        problems.append(f"code files missing from this checkout: {missing}")
    identity = K.build_identity(cfg, frozen, cfg["run_tag"], repo, K.parent_hashes(cfg))
    if identity["git_sha"] is None:
        problems.append("no git commit (the run pins a 40-character backend commit)")
    wanted = cfg["compute"]["cublas_workspace_config"]
    if torch.cuda.is_available() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != wanted:
        problems.append(f"CUBLAS_WORKSPACE_CONFIG is not {wanted!r} (set it before CUDA starts)")
    before = K.compute_flags()
    after = K.set_compute_flags(cfg)
    expected = {"deterministic_algorithms": True, "deterministic_warn_only": True, "cudnn_benchmark": False}
    wrong = {k: after[k] for k, v in expected.items() if after[k] is not v}
    if wrong:
        problems.append(f"numerical flags after setting them: {wrong}")
    try:
        counts = K.check_plan_counts(cfg)
    except ValueError as error:
        counts = None
        problems.append(f"plan counts: {error}")
    return {"ok": not problems, "problems": problems, "revision": revision, "run_tag": cfg["run_tag"],
            "version": cfg["version"], "plan_counts": counts,
            "git_sha": identity["git_sha"], "git_dirty": identity["git_dirty"],
            "code_files": len(identity["code_sha256"]), "identity_sha256": identity["identity_sha256"],
            "planned_units": len(K.planned_keys(cfg)), "environment": KR.environment(),
            "torch_cuda": torch.cuda.is_available(), "flags_before": before, "flags_set": after,
            "cublas_workspace_config_wanted": cfg["compute"]["cublas_workspace_config"],
            "note": "CUBLAS_WORKSPACE_CONFIG must be set before CUDA starts (the notebook's first cell)"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate the config and print the plan (default)")
    mode.add_argument("--preflight", action="store_true", help="check config, parents, code and flags (CPU)")
    mode.add_argument("--phase", choices=K.PHASES, help="run one phase in the local mode (only G here)")
    mode.add_argument("--rescore", metavar="RUN_FOLDER", help="recompute and compare the readings of a run folder")
    mode.add_argument("--j2-replication", nargs=2, metavar=("R1_FOLDER", "R2_FOLDER"),
                      help="the descriptive J2 r1/r2 table of card A5.3 from two downloaded run folders")
    mode.add_argument("--r2-history", nargs=2, metavar=("R2_FOLDER", "R3_FOLDER"),
                      help="the descriptive J2/J3 r2/r3 table of card A6.4 item 4 from two downloaded run folders")
    parser.add_argument("--repo-root", default=".", help="repository root holding configs/ (default: .)")
    parser.add_argument("--config", help=f"one of {sorted(K.CONFIGS.values())} (default r1's; no other path)")
    parser.add_argument("--data-root", help="phase G: the RHUH EXP-2026-001 folder (split/split.json inside)")
    parser.add_argument("--k1-record", help="phase G: K1's record.json (checked by its SHA-256)")
    parser.add_argument("--output", help="phase G: the private folder that receives the run folder")
    parser.add_argument("--run-tag", help="phase G: the exact run tag (EXP-2026-021_...)")
    parser.add_argument("--resume", action="store_true", help="phase G: resume this exact run tag")
    parser.add_argument("--exp020-root", help="phase G: a local copy of EXP-2026-020's run folder (optional)")
    parser.add_argument("--r2-root", help="phase G of r3: a local copy of r2's run folder (optional, never blocking)")
    args = parser.parse_args()
    if args.j2_replication:
        print(json.dumps(K.j2_replication_folders(*args.j2_replication), indent=1))
        return
    if args.r2_history:
        print(json.dumps(K.history_r2_folders(*args.r2_history), indent=1))
        return
    if args.rescore:
        result = K.rescore_folder(Path(args.rescore))
        print(json.dumps({"equal": result["equal"], "decision": result["decision"],
                          "differences": result["differences"][:50],
                          "differences_total": len(result["differences"])}, indent=1))
        if result["equal"] is not True:
            raise SystemExit(1)
        return
    if args.preflight:
        report = preflight(args.repo_root, args.config)
        print(json.dumps(report, indent=1, default=str))
        if not report["ok"]:
            raise SystemExit(1)
        return
    if args.phase:
        if args.phase != "G":
            raise SystemExit("Phases BASE and CAPACITY run in the Colab notebook (GPU, K1 weights, Drive)")
        needed = {"--data-root": args.data_root, "--k1-record": args.k1_record, "--output": args.output,
                  "--run-tag": args.run_tag}
        absent = [name for name, value in needed.items() if not value]
        if absent:
            raise SystemExit(f"phase G needs {absent}")
        state = K.prepare_local(repo_root=args.repo_root, run_tag=args.run_tag, data_root=args.data_root,
                                k1_record_path=args.k1_record, output_root=args.output, resume=args.resume,
                                exp020_root=args.exp020_root, revision=revision_of(args.repo_root, args.config),
                                r2_root=args.r2_root)
        K.run_phase(state, "G")
        K.summarize(state)
        if state.blocked:
            raise SystemExit(1)
        return
    cfg = K.load_config(args.repo_root, revision_of(args.repo_root, args.config))
    print(json.dumps(K.plan(cfg), indent=1))


if __name__ == "__main__":
    main()
