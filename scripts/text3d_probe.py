"""Launch the frozen CPU TEXT3D audit; all scientific logic lives in modules."""
import argparse

from rhuh_synthesis.text3d_probe import run_cpu_probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--anchors-path")
    parser.add_argument("--references-root")
    parser.add_argument("--config-path")
    parser.add_argument("--command-text")
    args = parser.parse_args()
    run_cpu_probe(**vars(args))


if __name__ == "__main__":
    main()
