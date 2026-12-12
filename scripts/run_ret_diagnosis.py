"""EXP-2026-019 Track A command line: check the config, or re-read the labels of a downloaded run folder.

Nothing here samples, encodes or touches Drive; the run itself is the Colab notebook
``notebooks/RHUH_GBM_Colab_ret_diagnosis_s1_trackA_r1.ipynb``. Run from the repository root, for example
``python -m scripts.run_ret_diagnosis --check``.

- ``--check`` validates the config and prints the planned units by phase (default).
- ``--summarize RUN_FOLDER`` reads a run's saved files only (its index, locks and unit records), applies the frozen
  rules of ``ret_diagnosis`` and prints the report; it writes nothing.
"""
import argparse
import json

from rhuh_synthesis import ret_diagnosis as D
from rhuh_synthesis import ret_diagnosis_run as A


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate the config and print the plan (default)")
    mode.add_argument("--summarize", metavar="RUN_FOLDER", help="the labels of a downloaded run folder")
    parser.add_argument("--repo-root", default=".", help="repository root holding configs/ (default: .)")
    args = parser.parse_args()
    if args.summarize:
        print(A.report_text(A.summarize_folder(args.summarize)))
    else:
        print(json.dumps(D.plan_summary(args.repo_root), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
