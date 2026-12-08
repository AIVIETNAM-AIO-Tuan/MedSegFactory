"""EXP-2026-015 command line: check the registered config, or summarize a run folder copied from Drive.

Nothing here trains, generates or touches Drive; the run itself is the Colab notebook
``notebooks/RHUH_GBM_Colab_prefill_translation.ipynb``. Run from the repository root, for example
``python -m scripts.run_prefill_translation --check`` or with ``PYTHONPATH=.``.
"""
import argparse
import json

from rhuh_synthesis.prefill_translation_report import summarize_run
from rhuh_synthesis.prefill_translation_run import config_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate the config and print the plan (default)")
    mode.add_argument("--summarize", metavar="RUN_FOLDER", help="phase statuses and the decision draft of a run")
    parser.add_argument("--repo-root", default=".", help="repository root holding configs/ (default: .)")
    args = parser.parse_args()
    out = summarize_run(args.summarize) if args.summarize else config_summary(args.repo_root)
    print(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
