"""EXP-2026-036 (B6) on TRAIN24: one arm only. Actions and options: rhuh_synthesis/native24/cli.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rhuh_synthesis.native24.cli import main

if __name__ == "__main__":
    raise SystemExit(main("B6"))
