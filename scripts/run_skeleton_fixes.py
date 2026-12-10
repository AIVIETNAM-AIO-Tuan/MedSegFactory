"""EXP-2026-017 command line: check the config, calibrate the oedema rule, summarize a downloaded run folder, or
score it on axis 1.

Nothing here generates or touches Drive; the run itself is the Colab notebook
``notebooks/RHUH_GBM_Colab_k1_skeleton_fixes.ipynb``. Run from the repository root, for example
``python -m scripts.run_skeleton_fixes --check``.

- ``--check`` validates the config and prints the planned units (default).
- ``--calibrate-oedema EXPORT_V1 SPLIT_JSON POLICY_JSON OUT_JSON`` fits the oedema rule's A on the accepted RHUH
  training roster (CPU, pre-op labels only; card §5 step 5) and writes the record to OUT_JSON, which must not exist.
  It prints the table and the chosen A; locking A in the config is a separate, reviewed edit.
- ``--summarize RUN_FOLDER`` reads a run's saved files only, recomputes every readout from the unit stacks and prints
  the labels; it writes nothing.
- ``--axis1 RUN_FOLDER EXPORT_V1 SPLIT_JSON POLICY_JSON OUT_JSON`` scores every complete unit of a downloaded run on
  axis 1 (``rhuh_synthesis.cavity_morphology``) against the real post-op scans of the accepted RHUH training roster
  (local, CPU, read only; descriptive). It writes OUT_JSON, which must not exist, and prints a table.
"""
import argparse
import json
from pathlib import Path

from rhuh_synthesis import skeleton_fixes as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="validate the config and print the plan (default)")
    mode.add_argument("--calibrate-oedema", nargs=4, metavar=("EXPORT_V1", "SPLIT_JSON", "POLICY_JSON", "OUT_JSON"))
    mode.add_argument("--summarize", metavar="RUN_FOLDER", help="labels, flags and per-case numbers of a run folder")
    mode.add_argument("--axis1", nargs=5, metavar=("RUN_FOLDER", "EXPORT_V1", "SPLIT_JSON", "POLICY_JSON", "OUT_JSON"))
    parser.add_argument("--repo-root", default=".", help="repository root holding configs/ (default: .)")
    args = parser.parse_args()
    if args.calibrate_oedema:
        export, split, policy, out = args.calibrate_oedema
        cfg = F.validate_config(json.loads((Path(args.repo_root) / F.CONFIG).read_text(encoding="utf-8")))
        if Path(out).exists():
            raise SystemExit(f"{out} exists: a calibration record is never rewritten")
        record = F.calibration_from_export(export, split, policy, cfg)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with Path(out).open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(record, indent=1, sort_keys=True, allow_nan=False) + "\n")
        print(json.dumps({"chosen_A_mm": record["chosen_A_mm"], "table": record["table"],
                          "roster_size": record["roster_size"]}, indent=1))
        return
    if args.axis1:
        from rhuh_synthesis import cavity_morphology as M
        from rhuh_synthesis import skeleton_fixes_run as FR

        run, export, split, policy, out = args.axis1
        if Path(out).exists():
            raise SystemExit(f"{out} exists: an axis-1 record is never rewritten")
        result = FR.axis1_folder(run, M.reference_table(export, split, policy))
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        with Path(out).open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, indent=1, sort_keys=True, allow_nan=False) + "\n")
        print("\n".join(FR.axis1_lines(result)))
        return
    if args.summarize:
        from rhuh_synthesis.skeleton_fixes_run import summarize_folder

        out = summarize_folder(args.summarize)
        out.pop("_units", None)
        out.pop("_geometry", None)
    else:
        out = F.plan_summary(args.repo_root)
    print(json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
