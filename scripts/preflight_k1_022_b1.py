"""EXP-2026-022 B1: the TRAIN-only CPU preflight of the PRE-only geometry (card ``experiments/registry/EXP-2026-022.md``).

Opens only the accepted TRAIN exports (PRE keys first; POST labels only after each case's lock), never val or test.
Writes a small summary JSON and a private alias map to ``--out``. Prints aliases only.

    python scripts/preflight_k1_022_b1.py --root PRIVATE_SYNTHESIS_ROOT --out PRIVATE_QC_FOLDER \
        [--bundle K1_SOFT_CAVITY_ZIP --bundle-sha256 SHA256]
"""
import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rhuh_synthesis import k1_pre_scenario as P

assert Path(P.__file__).resolve().is_relative_to(REPO), "imported k1_pre_scenario from another tree"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True, help="the private synthesis root holding export_v1, split, policy")
    parser.add_argument("--out", required=True, help="the private QC folder for the two JSON files")
    parser.add_argument("--bundle", default=None, help="K1's soft cavity bundle (optional; W coverage is NA without)")
    parser.add_argument("--bundle-sha256", default=None)
    args = parser.parse_args(argv)
    redact = lambda text: re.sub(r"RHUH-\d+", "<ID>", str(text))
    summary = P.train_preflight(args.root, args.out, bundle_path=args.bundle, bundle_sha256=args.bundle_sha256,
                                say=lambda text: print(redact(text), flush=True))
    for key, value in summary["comparison_with_card"].items():
        print(f"{key}: card {value['card']} observed {value['observed']} {'ok' if value['match'] else 'MISMATCH'}")
    print("decision B1.6:", summary["decision_B1_6"]["decision"], summary["decision_B1_6"]["failed"],
          "tiny:", summary["decision_B1_6"]["tiny_question"])
    print("written:", summary["written"], "seconds:", summary["seconds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
