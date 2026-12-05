"""Complete a saved TEXT3D P1 TRAIN audit; reuse geometry and frozen targets."""

import argparse

from rhuh_synthesis.text3d_p1 import run_p1_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-cpu-path", required=True)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--reference-run", required=True)
    parser.add_argument("--anchors-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--repo-root")
    run_p1_audit(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
