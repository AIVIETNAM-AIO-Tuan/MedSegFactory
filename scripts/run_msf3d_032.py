"""EXP032 HR label-loss comparison. Independent from EXP031 except optional reporting."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rhuh_synthesis.vae032 import run as runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    for name in ("check", "profile", "run", "report"):
        group.add_argument("--" + name, dest="action", action="store_const", const=name)
    parser.set_defaults(action="check")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--bundle-path", type=Path)
    parser.add_argument("--vae-dir", type=Path)
    parser.add_argument("--arms", choices=runner.ARMS, nargs="+", default=list(runner.ARMS))
    parser.add_argument("--controls", type=Path, help="Optional read-only path to an EXP031 run, for --report only")
    args = parser.parse_args()
    if args.action != "check" and not args.output:
        parser.error("--output is required")
    if args.action == "run" and not args.data_root:
        parser.error("--data-root is required")
    if not Path(runner.__file__).resolve().is_relative_to(ROOT):
        raise RuntimeError("Wrong source tree")
    runner.run(ROOT, args.output, action=args.action, arms=args.arms, data_root=args.data_root,
               bundle_path=args.bundle_path, vae_dir=args.vae_dir, controls=args.controls)


if __name__ == "__main__":
    main()
