"""R2 (EXP-2026-044) command line: the same plan and runner as notebooks/RHUH_GBM_Colab_R2_044.ipynb.

    python scripts/run_r2_044.py --repo <pinned checkout + bundle> --local <local disk> --home <MyDrive/RHUH-GBM>
                                 [--hf <HF cache>] [--device cuda] [--rescore]

``--home`` is the Drive mount, read only (TRAIN exports, EXP041 K1 backgrounds). Every write to Drive goes through
the Drive API with the Colab user's credentials (``google.colab.auth.authenticate_user`` first); nothing is written
through the mount. ``--rescore`` scores a completed run again into a new folder of the evaluation root.
Exit code: 0 done, 75 paused, 76 memory limit, 77 blocked, 1 failed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="R2 · EXP-2026-044 · UNet 3D backgrounds from PRE (Run all)")
    parser.add_argument("--repo", required=True, help="pinned checkout with the R1/R2 bundle")
    parser.add_argument("--local", required=True, help="local working folder (not the Drive mount)")
    parser.add_argument("--home", required=True, help="MyDrive/RHUH-GBM on the mount (read only)")
    parser.add_argument("--hf", default=None, help="Hugging Face cache folder (unused by R2, kept for symmetry)")
    parser.add_argument("--device", default=None, help="torch device for the workers (default: cuda when present)")
    parser.add_argument("--rescore", action="store_true", help="score a completed run again into a new folder")
    args = parser.parse_args(argv)
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    from rhuh_synthesis.r044 import plan
    from rhuh_synthesis.r12 import common as CM
    from rhuh_synthesis.r12.store import google_transport

    runner = plan.make_runner(transport=google_transport(), repo=repo, local=args.local, home=args.home, hf=args.hf,
                              device=args.device)
    plan.describe(runner)
    result = plan.run_all(runner, rescore=args.rescore)
    return CM.EXIT.get(result["status"], 1)


if __name__ == "__main__":
    sys.exit(main())
