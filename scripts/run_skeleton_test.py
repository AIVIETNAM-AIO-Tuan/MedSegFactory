"""EXP-2026-016 command line: check the registered config, or summarize a downloaded run folder.

Nothing here generates, writes or touches Drive; the run itself is the Colab notebook
``notebooks/RHUH_GBM_Colab_k1_skeleton_test.ipynb``. Run from the repository root, for example
``python -m scripts.run_skeleton_test --check`` or with ``PYTHONPATH=.``. ``--summarize`` reads the run's saved files
only and recomputes every readout from the unit stacks; it prints the summary and writes nothing.
"""
import argparse
import json

from rhuh_synthesis.skeleton_test import plan_summary
from rhuh_synthesis.skeleton_test_run import summarize_folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate the config and print the plan (default)")
    mode.add_argument("--summarize", metavar="RUN_FOLDER", help="readings, flags and per-case numbers of a run folder")
    parser.add_argument("--repo-root", default=".", help="repository root holding configs/ (default: .)")
    args = parser.parse_args()
    if args.summarize:
        out = summarize_folder(args.summarize)
        out.pop("_units", None)
    else:
        out = plan_summary(args.repo_root)
    print(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
