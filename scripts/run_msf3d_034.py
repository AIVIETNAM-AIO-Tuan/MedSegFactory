"""Launch EXP034 in short-lived, isolated Python processes."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rhuh_synthesis.hybrid034.supervisor import main

if __name__ == "__main__":
    main(ROOT)
