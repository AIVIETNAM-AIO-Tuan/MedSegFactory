"""Matched EXP035 comparisons. Per-case TRAIN diagnostics only."""

from __future__ import annotations

import json
from statistics import mean

from ..msf3d import run as R
from ..msf3d import vae031_run as V

PARENTS = {"B1": "B0", "B2": "B1", "B3": "B2", "B4": "B2", "B5": "B1"}
CASES = ("P1", "N1")
STREAMS = ("image", "label")


def baseline(source, cfg, scratch, selected):
    """B0 is the historical r1. Never fit B0 again or impute missing D1 scores."""
    store = source.store("HYBRID16_score")
    parent = scratch / "baseline"
    if not store.current():
        print("B0 unavailable · no paired B1 vs B0 reading")
        return None
    selected(store, parent, ["summary.json"])
    doc = V.get(parent / "summary.json")
    if (doc["identity"] != cfg["reference"] or doc["draws"] != cfg["r1_draws"]
            or doc["noise"] != cfg["r1_noise"] or doc["arm"] != "HYBRID16"):
        raise R.IntegrityError("Wrong B0 reference")
    folder = source.remote.parent / "EXP-2026-034_diagnostic_r1"
    digest = cfg["d1_sha256"]
    for path in folder.glob(f"report-{digest}-*.json"):
        payload = path.read_bytes()
        if R.sha256_bytes(payload) != digest:
            continue
        data = json.loads(payload)
        sign = data["signature"]
        if (sign["plan"]["source"] != cfg["reference"]
                or sign["plan"]["probe_seed"] != cfg["overrides"]["probe_seed"]):
            raise R.IntegrityError("Wrong reference D1")
        probes = {}
        for a in CASES:
            case = {"draws": sign["noise"][a]["probe"]}
            for t in cfg["overrides"]["probe_t"]:
                m = data["results"][f"{a}_t{t}"]["metrics"]
                case[str(t)] = {k: m[k]["cfg1"] for k in STREAMS}
            probes[a] = case
        doc["probes"] = {"1200": probes}
        break
    return doc


def compact(doc):
    rows = doc["rows"]
    if (len(rows) != 6 or {(r["alias"], tuple(r["seeds"])) for r in rows}
            != {(a, (s, s)) for a in CASES for s in (11, 22, 33)}):
        raise R.IntegrityError("Expected six distinct calibration pairs")
    probes = doc.get("probes", {})
    final = probes.get("1200")
    if doc["arm"] != "HYBRID16" and set(probes) != {str(i) for i in range(200, 1201, 200)}:
        raise R.IntegrityError("Missing fixed measurements")
    table = {}
    for step, unit in probes.items():
        for a in CASES:
            if unit[a]["draws"] != final[a]["draws"]:
                raise R.IntegrityError("Probe noise changed within the arm")
        table[step] = {}
        for t in ("981", "501"):
            by_case = {}
            for a in CASES:
                for k in STREAMS:
                    v = unit[a][t][k]
                    by_case[a + "_" + k] = {
                        "common": 1 - v["mean_rel"], "delta": 1 - v["delta_rel"],
                        "x0_rms": v.get("x0_rms"), "F_mse": v["F_mse"],
                    }
            table[step][t] = {
                "cases": by_case, "delta": mean(x["delta"] for x in by_case.values()),
                "common": mean(x["common"] for x in by_case.values()),
            }
    passed = all(row["fit"] is True and row["safety"] is True for row in rows)
    if passed != doc["fit_and_safe"]:
        raise R.IntegrityError("Inconsistent fit/safety gate")
    return {
        "probes": table, "devices": doc["devices"], "fit_and_safe": passed,
        "fit_safe_count": sum(row["fit"] is True and row["safety"] is True for row in rows),
        "q14_roi": doc["q14"].get("roi", {}).get("discriminates") if passed else None,
        "peak_train_reserved_gib": doc.get("peak_train_reserved_gib"),
        "raw": [{key: r.get(key) for key in ("alias", "seeds", "fit", "safety", "roi", "cavity_roi", "preservation")}
                for r in rows],
    }


def matched(docs):
    summaries = {key: compact(doc) for key, doc in docs.items()}
    for key, summary in summaries.items():
        last = summary["probes"].get("1200")
        if last:
            print(f"{key} · t981 common {last['981']['common']:.2%} · delta {last['981']['delta']:.2%}"
                  f" · RAW {summary['fit_safe_count']}/6 fit + safe", flush=True)
    pairs = {}
    for child, parent in PARENTS.items():
        if child not in docs:
            continue
        name = child + "_vs_" + parent
        if parent not in docs:
            pairs[name] = {"status": "MISSING_CONTROL"}
            continue
        left, right = docs[child], docs[parent]
        if not all(z.get("probes") for z in (left, right)):
            pairs[name] = {"status": "MISSING_D1"}
            continue
        equal = (left["noise"] == right["noise"] and left["draws"] == right["draws"] and
                 all(left["probes"]["1200"][a]["draws"] == right["probes"]["1200"][a]["draws"] for a in CASES))
        if not equal:
            pairs[name] = {"status": "UNMATCHED_NOISE"}
            continue
        both = summaries[child]["fit_and_safe"] and summaries[parent]["fit_and_safe"]
        pairs[name] = {"status": "DESCRIPTIVE_ONLY" if both else "FIT_OR_SAFETY_NOT_MET",
                       "cross_device": len(set(left["devices"] + right["devices"])) > 1}
        for t in ("981", "501"):
            u, v = (summaries[key]["probes"]["1200"][t]["cases"] for key in (child, parent))
            pairs[name][t] = {a: {field: u[a][field] - v[a][field] for field in ("common", "delta")}
                              for a in u}
    return {"scope": "Two observed TRAIN cases with oracle conditions", "promote": False,
            "arms": summaries, "pairs": pairs}


def compare(ready, source, cfg, scratch, selected):
    previous = baseline(source, cfg, scratch, selected)
    docs = {"B0": previous, **ready} if previous else ready
    result = matched(docs)
    result["reference"] = cfg["reference"]
    result["r1_noise_matches"] = {k: v["noise"] == cfg["r1_noise"] and v["draws"] == cfg["r1_draws"]
                                  for k, v in ready.items()}
    return result
