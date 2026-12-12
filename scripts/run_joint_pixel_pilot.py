"""CLI for the bounded EXP018 joint voxel pilot."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rhuh_synthesis.joint_pixel_run import main

if __name__ == "__main__":
    main()
