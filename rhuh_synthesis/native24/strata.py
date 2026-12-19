"""Timing and scanner strata of the B6/B7 comparison: an offline, descriptive join (contract §5.2 "phân tầng theo
timing, scanner ... khi có thông tin"; Codex review 2026-12-19, accepted by the researcher).

The TRAIN24 cache carries no timing or scanner metadata. QC EXP023 C1 r2 holds, per TRAIN alias, the POST and PRE
scanner model, an estimated post-operative calendar day with its bin (no verified hours) and the SHA-256 of every
export. This tool joins them to one ``compare.json`` only after re-checking, against BOTH runs of that comparison,
the split checksum, the policy checksum, the 24 aliases and every POST export SHA-256; any difference stops it and
nothing is written. It opens ``summary.json`` and ``inventory.json`` only, never the alias map (source patient IDs).
Calendar days are never converted to hours. Nothing here is an input of training, sampling or the decision, and the
numbers per stratum are descriptive (no CI, no test: the strata are small and were not planned as endpoints).

    python -m rhuh_synthesis.native24.strata --compare compare.json --qc <QC folder> --out <local folder>
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

QC_FILES = ("summary.json", "inventory.json")  # never the alias map
ARMS = ("B6", "B7")
FIELDS = ("post_scanner", "pre_differs_from_post", "post_calendar_day_estimate", "calendar_day_bin", "hours_stratum")
COLUMNS = ("alias", "positive", "d_raw", "post_scanner", "pre_scanner", "pre_differs_from_post",
           "post_calendar_day_estimate", "calendar_day_bin", "hours_stratum", "window")
SOURCE_ID = re.compile(r"RHUH-\d+", re.IGNORECASE)


class StrataError(RuntimeError):
    pass


def load_qc(folder):
    """(summary, inventory) of a QC folder; only these two files are read."""
    folder = Path(folder)
    return tuple(json.loads((folder / name).read_text(encoding="utf-8")) for name in QC_FILES)


def check(doc, summary, inventory):
    """What stops the join: the QC must describe exactly the cohort both runs of the comparison used."""
    problems = []
    aliases = sorted(inventory)
    exports = summary.get("export_sha256") or {}
    if sorted(exports) != aliases:
        problems.append("the QC summary and inventory list different aliases")
    if doc.get("status") != "COMPARED" or not doc.get("people"):
        problems.append("compare.json holds no compared pair (status or people missing)")
    for arm in ARMS:
        cohort = (doc.get("cohort") or {}).get(arm) or {}
        for key, qc_key in (("split_sha256_lf", "split_sha256_lf"), ("policy_sha256", "policy_sha256")):
            if cohort.get(key) is None or cohort.get(key) != summary.get(qc_key):
                problems.append(f"{arm}: {key} differs from the QC or is missing")
        if sorted(cohort.get("aliases") or []) != aliases:
            problems.append(f"{arm}: the run's aliases differ from the QC aliases")
        run_exports = cohort.get("exports") or {}
        bad = [a for a in aliases if run_exports.get(a) is None or run_exports.get(a) != exports.get(a)]
        if bad:
            problems.append(f"{arm}: export SHA-256 differs or is missing for {len(bad)} aliases "
                            f"({', '.join(bad[:6])})")
    people = sorted(p.get("alias") for p in doc.get("people") or [])
    if doc.get("people") and people != aliases:
        problems.append("the comparison's people differ from the QC aliases")
    return problems


def strata_of(inventory):
    """Per alias: POST and PRE scanner model, whether PRE used another model, the estimated calendar day, its bin and
    the hours stratum as recorded (``unknown`` stays unknown)."""
    out = {}
    for alias, entry in sorted(inventory.items()):
        protocol, timing = entry.get("protocol") or {}, entry.get("timing") or {}
        out[alias] = {"post_scanner": " + ".join(protocol.get("post") or []) or None,
                      "pre_scanner": " + ".join(protocol.get("pre") or []) or None,
                      "pre_differs_from_post": protocol.get("pre_differs_from_post"),
                      "post_calendar_day_estimate": timing.get("post_calendar_day_estimate"),
                      "calendar_day_bin": timing.get("calendar_day_bin"),
                      "hours_stratum": timing.get("hours_stratum"),
                      "window": timing.get("collection_reported_window")}
    return out


def _group(names, d, positive):
    values = [d.get(a) for a in names]
    known = [v for v in values if v is not None]
    return {"people": len(names), "positive": sum(bool(positive.get(a)) for a in names),
            "d_raw_mean": float(np.mean(known)) if known and len(known) == len(values) else None,
            "d_raw_missing": len(values) - len(known), "B7_better": sum(v < 0 for v in known),
            "B6_better": sum(v > 0 for v in known), "aliases": sorted(names)}


def summarise(doc, strata):
    """Per field and stratum: people, positive people, mean d_raw = e(B7) - e(B6) (None when one is missing) and the
    people each arm is better for. Descriptive only."""
    d = {p["alias"]: p.get("d_raw") for p in doc["people"]}
    positive = {p["alias"]: p.get("positive") for p in doc["people"]}
    out = {}
    for field in FIELDS:
        by = {}
        for alias, s in strata.items():
            by.setdefault(str(s[field]), []).append(alias)
        out[field] = {k: _group(v, d, positive) for k, v in sorted(by.items())}
    return out


def join(doc, summary, inventory):
    """The strata document, or StrataError listing why the QC cannot be joined to this comparison."""
    problems = check(doc, summary, inventory)
    if problems:
        raise StrataError("; ".join(problems))
    strata = strata_of(inventory)
    return {"scope": ("descriptive join of QC EXP023 C1 r2 to one B6/B7 comparison; calendar days are estimates and "
                      "never hours; never an input of training, sampling or the decision"),
            "decision": doc.get("decision"), "compare_session": doc.get("session"),
            "checked": {"split_sha256_lf": summary["split_sha256_lf"], "policy_sha256": summary["policy_sha256"],
                        "aliases": len(strata), "exports_match_both_arms": True},
            "counts": {"post_scanner_models": sorted({s["post_scanner"] for s in strata.values()} - {None}),
                       "pre_differs_from_post": sum(s["pre_differs_from_post"] is True for s in strata.values()),
                       "post_calendar_day_estimate": {str(k): sum(s["post_calendar_day_estimate"] == k
                                                                  for s in strata.values())
                                                      for k in sorted({s["post_calendar_day_estimate"]
                                                                       for s in strata.values()}, key=str)},
                       "hours_stratum": sorted({str(s["hours_stratum"]) for s in strata.values()})},
            "people": {a: {**s, "positive": next(p.get("positive") for p in doc["people"] if p["alias"] == a),
                           "d_raw": next(p.get("d_raw") for p in doc["people"] if p["alias"] == a)}
                       for a, s in strata.items()},
            "by_stratum": summarise(doc, strata)}


def write(out, folder):
    """strata.json and strata.csv in a local folder (refused when either would carry a source patient ID)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, indent=1, sort_keys=True)
    buffer = io.StringIO()
    w = csv.writer(buffer, lineterminator="\n")
    w.writerow(COLUMNS)
    w.writerows([[alias] + [row.get(k) for k in COLUMNS[1:]] for alias, row in sorted(out["people"].items())])
    for name, body in (("strata.json", text), ("strata.csv", buffer.getvalue())):
        if SOURCE_ID.search(body):
            raise StrataError(f"{name} would carry a source patient ID: nothing written")
    paths = {}
    for name, body in (("strata.json", text), ("strata.csv", buffer.getvalue())):
        paths[name] = folder / name
        paths[name].write_text(body, encoding="utf-8", newline="\n")
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--compare", required=True, help="compare.json of one B6/B7 comparison")
    ap.add_argument("--qc", required=True, help="QC EXP023 C1 r2 folder (summary.json, inventory.json)")
    ap.add_argument("--out", required=True, help="local output folder")
    args = ap.parse_args(argv)
    doc = json.loads(Path(args.compare).read_text(encoding="utf-8"))
    summary, inventory = load_qc(args.qc)
    try:
        out = join(doc, summary, inventory)
    except StrataError as error:
        print(f"STOP: {error}")
        return 2
    paths = write(out, args.out)
    c = out["counts"]
    print(f"strata joined | {len(out['people'])} people | POST scanner models {c['post_scanner_models']} | PRE model "
          f"differs {c['pre_differs_from_post']}/{len(out['people'])} | calendar days {c['post_calendar_day_estimate']} "
          f"| hours {c['hours_stratum']} | {', '.join(str(p) for p in paths.values())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
