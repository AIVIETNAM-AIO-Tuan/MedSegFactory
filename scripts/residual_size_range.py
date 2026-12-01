"""EXP-2026-011 session 0 v2: the real residual sizes of the accepted RHUH training patients (CPU, before any v2 run).

For the training patients with a post-op ID 3: the residual volume as a share of the pre-op core, the volume itself
and the number of residual components (``residual_test.residual_size_range``); and the pre-op core volume of every
patient. These bound the grid of residual shares that session 0 v2 tests. Only training exports are read
(``scaffold_check.training_exports`` refuses held-out patients). Writes one write-once private record without patient
IDs and prints the aggregates.
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "scripts"))  # sibling scripts, also when run with python -I

from rhuh_synthesis.e_series import file_sha256  # noqa: E402
from rhuh_synthesis.manifest import write_once_json  # noqa: E402
from rhuh_synthesis.provenance import code_version, config_sha256  # noqa: E402
from rhuh_synthesis.residual_test import residual_size_exports  # noqa: E402
from scaffold_check import PRIVATE, training_exports  # noqa: E402  (same folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO / "configs/experiments/EXP-2026-011.json"))
    parser.add_argument("--out", default=str(PRIVATE / "EXP-2026-011" / "calibration" / "residual_size_v1.json"))
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))
    min_voxels = settings["session0"]["calibration"]["residual_min_voxels"]
    base = PRIVATE / "EXP-2026-001"
    split = json.loads((base / "split" / "split.json").read_text(encoding="utf-8"))
    policy = json.loads((base / "registration_policy" / "acceptance_policy_v1.json").read_text(encoding="utf-8"))
    paths = training_exports(base / "export_v1", policy, split)
    sizes = residual_size_exports(paths, min_voxels=min_voxels)
    record = {"experiment": "EXP-2026-011", "part": "session 0 v2: real residual sizes", "code_version": code_version(REPO),
              "module_sha256": file_sha256(REPO / "rhuh_synthesis" / "residual_test.py"),
              "config_sha256": config_sha256(settings), "patients": len(paths), "min_voxels": min_voxels,
              "export_sha256": sorted(file_sha256(p) for p in paths), "sizes": sizes}
    path, record_digest = write_once_json(Path(args.out), record)
    shareable = {"patients": len(paths), "with_residual": sizes["with_residual"],
                 "without_residual": sizes["without_residual"], "na": sizes["na"], "record_sha256": record_digest}
    for key in ("share", "residual_ml", "components", "core_ml"):
        shareable[key] = {k: v for k, v in sizes[key].items() if k != "values"}
    print(json.dumps(shareable, indent=1))


if __name__ == "__main__":
    main()
