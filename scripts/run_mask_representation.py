"""EXP-2026-019 Track C command line: check the config, or recompute the two decisions of a downloaded run folder.

Nothing here encodes, decodes or touches Drive; the run itself is the Colab notebook
``notebooks/RHUH_GBM_Colab_ret_diagnosis_s1_trackC_r1.ipynb``. Run from the repository root, for example
``python -m scripts.run_mask_representation --check``.

- ``--check`` validates the config and prints the plan (default).
- ``--summarize RUN_FOLDER`` reads a run's saved files only (its own ``config.json``, ``inputs.json``, the unit
  records and R-dec's record), recomputes the two decisions and prints the labels; it writes nothing.
"""
import argparse
import json

from rhuh_synthesis import mask_representation_run as M


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate the config and print the plan (default)")
    mode.add_argument("--summarize", metavar="RUN_FOLDER", help="the two decisions of a downloaded run folder")
    parser.add_argument("--repo-root", default=".", help="repository root holding configs/ (default: .)")
    args = parser.parse_args()
    if args.summarize:
        out = M.decisions_from_folder(args.summarize)
        out.pop("results", None)
    else:
        out = M.plan_summary(args.repo_root)
    print(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
