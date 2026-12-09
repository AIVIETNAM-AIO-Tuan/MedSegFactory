"""EXP-2026-015-INFERENCE-CHECK command line: check the registered config, or summarize a run folder.

Nothing here generates or touches Drive; the run itself is the Colab notebook
``notebooks/RHUH_GBM_Colab_prefill_inference_check.ipynb``. Run from the repository root, for example
``python -m scripts.run_prefill_inference_check --check`` or with ``PYTHONPATH=.``.
"""
import argparse
import json

from rhuh_synthesis.prefill_inference_check import plan_summary, read_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate the config and print the plan (default)")
    mode.add_argument("--summarize", metavar="RUN_FOLDER", help="phase statuses and the draft label of a run")
    parser.add_argument("--repo-root", default=".", help="repository root holding configs/ (default: .)")
    args = parser.parse_args()
    out = read_summary(args.summarize) if args.summarize else plan_summary(args.repo_root)
    print(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
