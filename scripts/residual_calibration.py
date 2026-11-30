"""EXP-2026-011 session 0: calibrate the thresholds on the accepted RHUH training patients (CPU, before any output).

δ = ``delta_factor`` x the median real residual contrast of the training patients with a post-op ID 3, and the real
no-residual reference of the bright check from the others (``residual_test.calibrate``). Only training exports are
read (``scaffold_check.training_exports`` refuses held-out patients). Writes one write-once private record without
patient IDs and prints the aggregates to freeze in ``configs/experiments/EXP-2026-011.json``.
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
from rhuh_synthesis.residual_test import calibrate_exports, calibration_values_sha256  # noqa: E402
from scaffold_check import PRIVATE, training_exports  # noqa: E402  (same folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(REPO / "configs/experiments/EXP-2026-011.json"))
    parser.add_argument("--out", default=str(PRIVATE / "EXP-2026-011" / "calibration" / "calibration_v1.json"))
    args = parser.parse_args()
    settings = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = settings["session0"]
    base = PRIVATE / "EXP-2026-001"
    split = json.loads((base / "split" / "split.json").read_text(encoding="utf-8"))
    policy = json.loads((base / "registration_policy" / "acceptance_policy_v1.json").read_text(encoding="utf-8"))
    paths = training_exports(base / "export_v1", policy, split)
    cal = calibrate_exports(paths, cfg)
    digest = calibration_values_sha256(cal)
    record = {"experiment": "EXP-2026-011", "part": "session 0 calibration", "code_version": code_version(REPO),
              "module_sha256": file_sha256(REPO / "rhuh_synthesis" / "residual_test.py"),
              "config_sha256": config_sha256(settings), "patients": len(paths),
              "export_sha256": sorted(file_sha256(p) for p in paths), "calibration": cal, "values_sha256": digest}
    path, record_digest = write_once_json(Path(args.out), record)
    shareable = {"patients": len(paths), "delta": cal["delta"], "contrast": {k: cal["contrast"][k] for k in ("n", "median")},
                 "bright_reference": {k: cal["bright_reference"][k] for k in ("n", "median")}, "na": cal["na"],
                 "values_sha256": digest, "record_sha256": record_digest}
    print(json.dumps(shareable, indent=1))


if __name__ == "__main__":
    main()
