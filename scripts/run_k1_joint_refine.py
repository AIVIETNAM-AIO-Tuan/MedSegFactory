"""EXP-2026-020 command line: check the config, or rescore a downloaded run folder.

Nothing here generates or touches Drive; the run itself is the Colab notebook
``notebooks/RHUH_GBM_Colab_k1_joint_refine_capacity_r1.ipynb``. Run from the repository root, for example
``python -m scripts.run_k1_joint_refine --check``.

- ``--check`` validates the config and prints the plan (default).
- ``--rescore RUN_FOLDER`` recomputes every reading and the decision from the run's saved arrays only and compares
  them with the stored scores and decision; it writes nothing.
"""
import argparse
import json
from pathlib import Path

from rhuh_synthesis import k1_joint_refine_run as K


def plan(cfg):
    """The planned units and the estimate, from the config only."""
    seeds, pairs = K.all_seeds(cfg), K.output_pairs(cfg)
    primary = [pair for pair in pairs if K.is_primary(cfg, *pair)]
    return {"run_tag": cfg["run_tag"], "version": cfg["version"], "cases": list(K.ALIASES), "base_seeds": seeds,
            "decision_seeds": cfg["sampling"]["seeds"], "base_units": len(K.ALIASES) * len(seeds),
            "refiner_arms": list(K.ARMS), "updates_per_arm": cfg["training"]["updates"],
            "output_pairs_noise_base": [list(pair) for pair in pairs],
            "outputs": len(K.ARMS) * len(K.ALIASES) * len(pairs),
            "primary_outputs_per_arm": len(K.ALIASES) * len(primary), "estimates": cfg["estimates"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate the config and print the plan (default)")
    mode.add_argument("--rescore", metavar="RUN_FOLDER", help="recompute and compare the readings of a run folder")
    parser.add_argument("--repo-root", default=".", help="repository root holding configs/ (default: .)")
    args = parser.parse_args()
    if args.rescore:
        result = K.rescore_folder(Path(args.rescore))
        print(json.dumps({"equal": result["equal"], "decision": result["decision"],
                          "differences": result["differences"][:50],
                          "differences_total": len(result["differences"])}, indent=1))
        if result["equal"] is False:
            raise SystemExit(1)
        return
    cfg = K.load_config(args.repo_root)
    print(json.dumps(plan(cfg), indent=1))


if __name__ == "__main__":
    main()
