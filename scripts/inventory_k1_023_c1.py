"""EXP-2026-023 C1: TRAIN-only donor inventory on the CPU (no GPU, no DEV/TEST, no fitting).

    python scripts/inventory_k1_023_c1.py --main-root <project root> --out <project root>/data/RHUH-GBM/qc/<folder>

The output folder must lie under ``<project root>/data/RHUH-GBM/qc/`` (private); existing files are never overwritten.
"""
import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rhuh_synthesis import k1_c1_inventory as inventory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main-root", required=True, help="project root holding data/RHUH-GBM")
    parser.add_argument("--out", required=True, help="private output folder under data/RHUH-GBM/qc/")
    args = parser.parse_args(argv)
    if not Path(inventory.__file__).resolve().is_relative_to(REPO):
        raise SystemExit("rhuh_synthesis was imported from another tree")
    root = Path(args.main_root).resolve()
    out = Path(args.out).resolve()
    if not out.is_relative_to(root / "data/RHUH-GBM/qc"):
        raise SystemExit("The output folder must lie under data/RHUH-GBM/qc/ of the project root")
    summary, _ = inventory.run_inventory(root, out)
    print(f"members {summary['members']}; R_ce quantitative {summary['r_ce_quantitative']['count']}; "
          f"R_sub quantitative {summary['r_sub_quantitative']['count']} "
          f"(with native parameters {summary['r_sub_quantitative_with_native_parameters']['count']}); "
          f"duplicates {len(summary['duplicates_across_members'])}; {summary['seconds']} s")


if __name__ == "__main__":
    main()
