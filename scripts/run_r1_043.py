"""R1 (EXP-2026-043) command line: the same plan and runner as notebooks/RHUH_GBM_Colab_R1_043.ipynb.

    python scripts/run_r1_043.py --repo <pinned checkout + bundle> --local <local disk> --home <MyDrive/RHUH-GBM>
                                 --hf <HF cache> [--device cuda]

``--home`` is the Drive mount, read only (TRAIN exports, EXP034 codec, EXP041 K1 backgrounds and R0 pairs). Every write
to Drive goes through the Drive API with the Colab user's credentials (``google.colab.auth.authenticate_user`` first);
nothing is written through the mount. Exit code: 0 done, 75 paused, 76 memory limit, 77 blocked, 1 failed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="R1 · EXP-2026-043 · MSF 2D + HYBRID16 joint image-label (Run all)")
    parser.add_argument("--repo", required=True, help="pinned checkout with the R1/R2 bundle")
    parser.add_argument("--local", required=True, help="local working folder (not the Drive mount)")
    parser.add_argument("--home", required=True, help="MyDrive/RHUH-GBM on the mount (read only)")
    parser.add_argument("--hf", required=True, help="Hugging Face cache folder (MSF and CLIP)")
    parser.add_argument("--device", default=None, help="torch device for the workers (default: cuda when present)")
    args = parser.parse_args(argv)
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))
    from rhuh_synthesis.r043 import plan
    from rhuh_synthesis.r12 import common as CM
    from rhuh_synthesis.r12.store import google_transport

    runner = plan.make_runner(transport=google_transport(), repo=repo, local=args.local, home=args.home, hf=args.hf,
                              device=args.device)
    plan.describe(runner)
    result = plan.run_all(runner)
    return CM.EXIT.get(result["status"], 1)


if __name__ == "__main__":
    sys.exit(main())
