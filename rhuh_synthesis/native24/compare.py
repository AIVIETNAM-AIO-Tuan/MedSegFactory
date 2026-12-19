"""B7 against B6 on the 24 TRAIN people (contract §5.2, §5.3 "Quy tắc đọc", §8.4; cards B6.7/B7.7 and the Codex
review of 2026-12-19, accepted by the researcher).

``compare`` is a CPU action of either notebook. It reads both arms' sealed, verified results and the one shared
TRAIN24 cache through the Drive API, read only (no lease, no folder created in a run, nothing written into a run),
checks by manifest that the two runs form a matched pair (never by file order) and writes a new folder
``RHUH-GBM/EXP-2026-036_037_compare/compare-<session>``. A missing or unverified arm gives ``WAITING_FOR_PAIR``.

Decision order: a pair that is not matched is BLOCKED; a descriptive pair (cache tensors differ) is INCONCLUSIVE;
missing pairs or measurements are INCONCLUSIVE (never read as 0 or as a failure); NO_ARM_PASSED needs a matched,
complete pair in which neither arm has a fit_safe pair that also beats the PRE copy; ITERATE names the arm it
favours (Δ = MAE_Ω(B7) − MAE_Ω(B6): B7 needs Δ <= −0.01, CI95 upper < 0, Δ_i < 0 for >= 13/24 people; B6 needs
Δ >= +0.01, CI95 lower > 0, Δ_i > 0 for >= 13/24) with every §5.3 guard read for that arm against the other;
anything else is INCONCLUSIVE. A TRAIN-oracle technical conclusion only: never PROMOTE, never DEV/TEST.
"""
from __future__ import annotations

import csv
import html
import io
import json
import math
import shutil
from pathlib import Path

import numpy as np

from . import config as C
from . import storage as S

ROOT = ("RHUH-GBM", "EXP-2026-036_037_compare")
PLANNED = {"oracle24": 72, "pre24": 48}
ARMS = ("B6", "B7")
DATA_KEYS = ("source_sha256", "y_local_sha256", "h", "latent", "pieces", "g_cells", "large", "shape_zyx")
TENSOR_KEYS = ("condition_sha256", "image_mean_sha256", "image_logvar_sha256", "label_mean_sha256",
               "label_logvar_sha256")
DRIFT_FILES = ("pre/{a}.pt", "observed/{a}.pt", "target/{a}.pt")
BLOCKING = ("schema", "identity", "data", "noise", "init")
# fields a row must carry (a list marked [] may hold 0..n elements, each with the rest of the path)
REQUIRED = {
    "any": ("alias", "seeds", "positive", "technical", "fit", "safe", "fit_safe", "pair.model_sha256",
            "pair.condition", "pair.scenario", "pair.track", "pair.noise_sha256", "pair.receipt", "pair.npz_sha256",
            "pair.gpu"),
    "scored": ("fit_parts", "mri.mae_post.omega", "mri.mae_post_edit.omega", "mri.mae_pre.A_minus_F",
               "mri.boundary.RAW", "mri.boundary.EDIT", "mri.boundary.PRE", "mri.boundary.POST", "cavity.pass",
               "labels.dice_omega.1", "labels.dice_omega.2", "labels.dice_omega.3", "labels.empty_both.1",
               "labels.empty_both.2", "labels.empty_both.3", "ret.dice", "ret.voxels_reference", "ret.fp_ml",
               "ret.fp_components", "ret.pieces[].eligible", "ret.pieces[].pass", "generated_contrast.pieces",
               "generated_contrast.contrast[].contrast", "generated_contrast.truncated"),
    "failed": ("reason",),
}


# ------------------------------------------------------------------------------------------------ read ----

class ArmView:
    """One arm's run folder, and the shared cache its claim points to, through the API, read only."""

    def __init__(self, sup, arm):
        from .supervisor import phase_identity

        self.cfg = C.load(sup.repo, arm)
        self.arm, self.tag, self.sup = arm, self.cfg["tag"], sup
        self._identity = phase_identity
        self.run_id = S.resolve(sup.transport, self.cfg["drive"]["run"])
        self._phases = {}
        self.claim = None
        self.cache_problem = None

    def phase(self, name):
        """(store, files, items) of one sealed phase; (None, {}, {}) when its folder is missing."""
        if name not in self._phases:
            if name == "cache":
                self._phases[name] = self._cache()
                return self._phases[name]
            fid = None if self.run_id is None else S.resolve(self.sup.transport, [name], root=self.run_id)
            if fid is None:
                self._phases[name] = (None, {}, {})
            else:
                st = S.ApiStore(self.sup.transport, fid, self._identity(self.tag, self.arm, name),
                                part_bytes=self.sup.part_bytes, say=self.sup.say, wait=self.sup.wait)
                _, _, files, items = st.settled()
                self._phases[name] = (st, files, items)
        return self._phases[name]

    def _cache(self):
        """The shared TRAIN24 cache named by the claim (sealed exactly once, with the claimed manifest)."""
        from .supervisor import CACHE_TAG

        pointer = (self.claim or {}).get("cache") or {}
        if not pointer.get("folder") or not pointer.get("key"):
            self.cache_problem = "the claim names no shared cache"
            return None, {}, {}
        fid = S.resolve(self.sup.transport, [*pointer["folder"].split("/"), "store"])
        if fid is None:
            self.cache_problem = f"the shared cache {pointer['folder']} of the claim is not visible"
            return None, {}, {}
        st = S.ApiStore(self.sup.transport, fid, self._identity(CACHE_TAG, "B6+B7", f"cache-{pointer['key']}"),
                        part_bytes=self.sup.part_bytes, say=self.sup.say, wait=self.sup.wait)
        rev, _, files, items = st.settled()
        if rev != 1 or (files.get("manifest.json") or {}).get("sha256") != pointer.get("manifest_sha256"):
            self.cache_problem = (f"the shared cache {pointer['folder']} is not the single sealed revision with the "
                                  f"claimed manifest (revisions {rev})")
            return None, {}, {}
        return st, files, items

    def json(self, phase, rel):
        st, files, items = self.phase(phase)
        return None if st is None or rel not in files else st.read_json(rel, files, items)

    def fetch(self, phase, rel, dest):
        st, files, items = self.phase(phase)
        return st.fetch(rel, dest, files, items)


def verified(view, track):
    """The newest scores of ``track`` that a sealed verify record confirms (same SHA-256, DONE, every pair)."""
    st, files, items = view.phase("score")
    if st is None:
        return None, "no sealed score folder"
    best = None
    for rel in sorted(r for r in files if r.endswith(f"/{track}_verify.json")):
        v = st.read_json(rel, files, items)
        scores = f"{v.get('scores_session')}/{track}_scores.json"
        ok = (v.get("status") == "DONE" and v.get("track") == track and v.get("rows") == PLANNED[track]
              and v.get("max_abs_diff", 1.0) <= v.get("tolerance", 0.0) and scores in files
              and files[scores]["sha256"] == v.get("scores_sha256"))
        if ok and (best is None or (v["scores_session"], v["session"]) > (best[0]["scores_session"],
                                                                           best[0]["session"])):
            best = (v, scores)
    if best is None:
        return None, f"no verified {track} scores (every pair recomputed and DONE)"
    v, rel = best
    doc = st.read_json(rel, files, items)
    if doc.get("arm") != view.arm or doc.get("tag") != view.tag or doc.get("track") != track:
        return None, f"{rel} belongs to another arm, tag or track"
    return {"verify": v, "scores": doc, "rel": rel, "sha256": files[rel]["sha256"]}, None


def gather(view):
    """Everything compare reads from one arm; ``missing`` lists why the arm is not ready for the pair."""
    out = {"arm": view.arm, "tag": view.tag, "missing": [], "pre24_status": "PRE_NOT_RUN"}
    if view.run_id is None:
        out["missing"].append(f"no run folder {'/'.join(view.cfg['drive']['run'])} visible through the API")
        return out
    claim = view.json("run", "claim.json")
    if claim is None:
        out["missing"].append("no sealed claim.json")
        return out
    out["claim"] = claim
    view.claim = claim
    out["cache_pointer"] = claim.get("cache")
    out["preflight"] = view.json("run", f"preflight-{claim.get('session')}.json")
    found, why = verified(view, "oracle24")
    out["oracle24"] = found
    if found is None:
        out["missing"].append(why)
    found, why = verified(view, "pre24")
    out["pre24"] = found
    if found is not None:
        out["pre24_status"] = "VERIFIED"
    elif view.phase("pre24")[1]:
        out["pre24_status"] = f"NOT_VERIFIED ({why})"
    out["init"], out["final"] = view.json("final", "init.json"), view.json("final", "final.json")
    if out["init"] is None or out["final"] is None:
        out["missing"].append("no sealed final weights with init.json (final phase)")
    _, files, _ = view.phase("final")
    out["d1"] = {rel: view.json("final", rel) for rel in sorted(files) if rel.startswith("d1-")}
    out["manifest"] = view.json("cache", "manifest.json")
    if out["manifest"] is None:
        out["missing"].append(view.cache_problem or "no sealed shared cache manifest")
    _, files, _ = view.phase("review")
    names = sorted(r for r in files if r.endswith("/review.json"))
    review = view.json("review", names[-1]) if names else None
    if review is None:
        out["missing"].append("no sealed review package")
        out["review"] = None
    else:
        out["review"] = {"rel": names[-1], "sha256": files[names[-1]]["sha256"], "session": review.get("session"),
                         "status": review.get("status"), "scores_sha256": review.get("scores_sha256"),
                         "train": review.get("train"), "package_lock": review.get("package_lock")}
        if out["oracle24"] is not None and (review.get("scores_sha256") or {}).get("oracle24") != out["oracle24"][
                "sha256"]:
            out["missing"].append("the newest review was not built from the verified oracle24 scores; run report")
    return out


# ----------------------------------------------------------------------------------------------- match ----

IDENTITY_KEYS = ("science", "codec_state_sha256", "codec_head", "cohort_lock", "scaling", "codec_chunk", "dtype",
                 "cache_version")


def _missing(obj, path):
    """What of the dotted ``path`` ``obj`` lacks (None when present). ``name[]`` needs a list of 0..n elements and
    every element must carry the rest of the path; a None where a dict is needed counts as missing."""
    head, _, rest = path.partition(".")
    name = head.removesuffix("[]")
    if not isinstance(obj, dict) or name not in obj:
        return name
    value = obj[name]
    if head.endswith("[]"):
        if not isinstance(value, list):
            return f"{name} (not a list)"
        for k, item in enumerate(value):
            miss = _missing(item, rest) if rest else None
            if miss is not None:
                return f"{name}[{k}].{miss}"
        return None
    if not rest:
        return None
    miss = _missing(value, rest)
    return None if miss is None else f"{name}.{miss}"


def row_problems(row):
    """The required fields one score row lacks: a scored row needs the reading fields (0..n pieces and contrast
    elements, each with its own fields), a technically failed row its failure form. Never filled in with 0."""
    kind = "scored" if isinstance(row, dict) and row.get("technical") is True else "failed"
    return [m for m in (_missing(row, p) for p in REQUIRED["any"] + REQUIRED[kind]) if m is not None]


def _key(row):
    return (row["alias"], *map(int, row["seeds"]))


def _pairs(rows):
    """{(alias, seed_I, seed_M): row}; a duplicate is reported by the caller through the count."""
    return {_key(r): r for r in rows}


def cache_problems(manifest, aliases):
    """Keys the cache manifest must carry (identity, CPU data digests, the five tensor digests per person, z_bg and
    CLIP digests): a missing one is a data failure, never read as equal."""
    out = []
    if not isinstance(manifest, dict):
        return ["no manifest"]
    identity = manifest.get("identity") or {}
    out += [f"identity.{k}" for k in IDENTITY_KEYS if k not in identity]
    cases = manifest.get("cases") or {}
    for alias in aliases:
        summary = (cases.get(alias) or {}).get("summary")
        if summary is None:
            out.append(f"cases.{alias}.summary")
            continue
        out += [f"cases.{alias}.summary.{k}" for k in DATA_KEYS + TENSOR_KEYS if k not in summary]
    records = manifest.get("bg_records")
    if not records:
        out.append("bg_records")
    else:
        out += [f"bg_records.{k}.z_bg_sha256" for k, r in sorted(records.items())
                if "z_bg_sha256" not in (r or {})]
    if "context_sha256" not in manifest:
        out.append("context_sha256")
    return out


def match(a, b, science):
    """Every §8.4 check between the two arms; ``status`` MATCHED, DESCRIPTIVE (cache tensors only) or NOT_MATCHED.
    Rows are checked for the fields compare reads (0..n generated pieces are legitimate in either arm), never by
    comparing the two arms' key sets."""
    checks = []

    def check(name, ok, kind, detail=""):
        checks.append({"check": name, "ok": bool(ok), "kind": kind, "detail": detail})

    def result(**extra):
        failed = {c["kind"] for c in checks if not c["ok"]}
        status = "NOT_MATCHED" if failed & set(BLOCKING) else "DESCRIPTIVE" if "tensor" in failed else "MATCHED"
        out = {"status": status, "checks": checks, "flags": [], "gpus": {}, "strata": {}, "drift_people": [],
               "drift_bg": [], "drift_clip": False, "same_cache": None}
        out.update(extra)
        return out

    for g in (a, b):
        rows = g["oracle24"]["scores"].get("rows") or []
        bad = [f"{r.get('alias')}/{r.get('seeds')}: {m}" for r in rows for m in row_problems(r)]
        check(f"{g['arm']} rows carry every field compare reads (0..n pieces per row)", not bad, "schema",
              f"{len(bad)} missing: {'; '.join(bad[:5])}" if bad else "")
    if any(not c["ok"] for c in checks):
        return result()
    for g in (a, b):
        arm = g["arm"]
        claim, scores = g["claim"], g["oracle24"]["scores"]
        check(f"{arm} claim tag/arm", claim.get("tag") == C.ARMS[arm]["tag"] and claim.get("arm") == arm, "identity")
        check(f"{arm} claim policy", claim.get("policy") == C.ARMS[arm]["policy"], "identity", str(claim.get("policy")))
        check(f"{arm} science block", claim.get("science_sha256") == C.SCIENCE_SHA256, "identity")
        check(f"{arm} final weights are the scored model",
              {r["pair"]["model_sha256"] for r in scores["rows"]} == {(g["final"] or {}).get("sha256")}, "identity")
        check(f"{arm} {PLANNED['oracle24']} distinct pairs", len(_pairs(scores["rows"])) == len(scores["rows"])
              == PLANNED["oracle24"], "identity", str(len(scores["rows"])))
    sa, sb = a["oracle24"]["scores"], b["oracle24"]["scores"]
    check("shared science lock (config chung)", sa.get("shared_lock") is not None
          and sa.get("shared_lock") == sb.get("shared_lock") == a["claim"].get("shared_lock")
          == b["claim"].get("shared_lock"), "identity")
    check("metric version", sa.get("metric_lock") is not None and sa.get("metric_lock") == sb.get("metric_lock"),
          "identity")
    check("schedule", (a["final"] or {}).get("schedule_sha256") == (b["final"] or {}).get("schedule_sha256")
          == science["train"]["schedule_sha256"], "identity")
    ma, mb = a["manifest"], b["manifest"]
    aliases = sorted(ma.get("cases") or {})
    absent = [f"{g['arm']}: {m}" for g in (a, b) for m in cache_problems(g["manifest"], aliases)]
    check("every cache key present (identity, data and tensor digests, z_bg, CLIP)", not absent, "data",
          f"{len(absent)} missing: {'; '.join(absent[:5])}" if absent else "")
    pa, pb = _pairs(sa["rows"]), _pairs(sb["rows"])
    seeds = sorted(tuple(map(int, s)) for s in science["sampling"]["oracle_seeds"])
    expected = {(x, *s) for x in aliases for s in seeds}
    check("same 24 people and seeds", set(pa) == set(pb) == expected and len(aliases) == 24
          and sorted(mb.get("cases") or {}) == aliases, "identity", f"{len(set(pa) & set(pb))} common pairs")
    common = sorted(set(pa) & set(pb))
    cond = [k for k in common if (pa[k]["pair"]["condition"], pa[k]["pair"]["scenario"], pa[k]["pair"]["track"])
            != (pb[k]["pair"]["condition"], pb[k]["pair"]["scenario"], pb[k]["pair"]["track"])
            or pa[k]["pair"]["track"] != "oracle24"]
    check("same condition per pair", not cond, "identity", f"{len(cond)} differ")
    pos = [k for k in common if pa[k]["positive"] != pb[k]["positive"]]
    strata = {x: int(pa[(x, *seeds[0])]["positive"]) for x in aliases if (x, *seeds[0]) in pa}
    check("same positive flags (7/17)", not pos and sorted(x for x, v in strata.items() if v)
          == sorted(science["data"]["positive"]), "identity")
    noise = [k for k in common if pa[k]["pair"]["noise_sha256"] != pb[k]["pair"]["noise_sha256"]]
    check("same initial noise per pair", not noise, "noise", f"{len(noise)} of {len(common)} differ")
    ia, ib = a["init"] or {}, b["init"] or {}
    check("same initial weights", ia.get("weights_sha256") is not None and ia.get("weights_sha256")
          == ib.get("weights_sha256") and ia.get("params") == ib.get("params")
          and ia.get("msf_sha256") == ib.get("msf_sha256"), "init",
          f"{str(ia.get('weights_sha256'))[:12]} / {str(ib.get('weights_sha256'))[:12]}")
    pointers = [g.get("cache_pointer") or {} for g in (a, b)]
    same_cache = (pointers[0].get("folder") == pointers[1].get("folder")
                  and pointers[0].get("manifest_sha256") == pointers[1].get("manifest_sha256") is not None)
    ida, idb = ma.get("identity") or {}, mb.get("identity") or {}
    check("cache identity (codec, cohort, scale, chunk, dtype, version)",
          all(k in ida and ida.get(k) == idb.get(k) for k in IDENTITY_KEYS) and ida == idb, "data")
    ca, cb = ma.get("cases") or {}, mb.get("cases") or {}

    def summary(cases, alias, key):
        return ((cases.get(alias) or {}).get("summary") or {}).get(key)

    data = [x for x in aliases if any(summary(ca, x, k) is None or summary(ca, x, k) != summary(cb, x, k)
                                      for k in DATA_KEYS)]
    check("same source data per person (CPU digests)", not data, "data", f"{len(data)} people differ")
    ctl = [x for x in aliases if sa["controls"].get(x) is None or sa["controls"].get(x) != sb["controls"].get(x)]
    check("same PRE-copy control per person", not ctl, "data", f"{len(ctl)} people differ")
    drift = {x: [k for k in TENSOR_KEYS if summary(ca, x, k) is None or summary(ca, x, k) != summary(cb, x, k)]
             for x in aliases}
    drift = {x: v for x, v in drift.items() if v}
    ra, rb = ma.get("bg_records") or {}, mb.get("bg_records") or {}
    bg = sorted(k for k in set(ra) | set(rb) if (ra.get(k) or {}).get("z_bg_sha256") is None
                or (ra.get(k) or {}).get("z_bg_sha256") != (rb.get(k) or {}).get("z_bg_sha256"))
    clip = ma.get("context_sha256") is None or ma.get("context_sha256") != mb.get("context_sha256")
    check("same encoded cache tensors (z_pre, image/label mean and logvar, z_bg, CLIP)", not drift and not bg
          and not clip, "tensor", f"{len(drift)} people {sorted({k for v in drift.values() for k in v})}, "
                                  f"z_bg {bg}, CLIP {'differs' if clip else 'equal'}")
    check("same package code", sa.get("package_lock") is not None and sa.get("package_lock") == sb.get(
        "package_lock"), "software")
    gpus = {g["arm"]: sorted({r["pair"]["gpu"] for r in g["oracle24"]["scores"]["rows"]} - {None}) for g in (a, b)}
    flags = []
    if gpus["B6"] != gpus["B7"]:
        flags.append("CROSS_DEVICE")
    if not checks[-1]["ok"]:
        flags.append("PACKAGE_DIFFERS")
    if not same_cache:
        flags.append("SEPARATE_CACHES")
    return result(flags=flags, gpus=gpus, strata=strata, drift_people=sorted(drift), drift_keys=drift,
                  drift_bg=bg, drift_clip=clip, same_cache=same_cache)


def _deviation(x, y):
    """max / mean |y - x| and the RMS of x for two float tensors (descriptive)."""
    if x.shape != y.shape:
        return {"shape": [list(x.shape), list(y.shape)]}
    d = (x.double() - y.double()).abs()
    rms = float(x.double().square().mean().sqrt())
    return {"equal": bool(x.dtype == y.dtype and bool((x == y).all())), "max_abs": float(d.max()),
            "mean_abs": float(d.mean()), "rms_B6": rms, "max_rel_to_rms": float(d.max()) / rms if rms > 0 else None}


def _file_deviation(views, rel, folder):
    import torch

    payload = {}
    for arm in ARMS:
        dest = folder / arm / rel
        views[arm].fetch("cache", rel, dest)
        payload[arm] = torch.load(dest, map_location="cpu", weights_only=True)
    out = {}
    for key in sorted(set(payload["B6"]) | set(payload["B7"])):
        x, y = payload["B6"].get(key), payload["B7"].get(key)
        if x is None or y is None:
            out[key] = {"present": [x is not None, y is not None]}
        elif torch.is_tensor(x) and torch.is_tensor(y):
            out[key] = _deviation(x, y) if x.is_floating_point() else {"equal": bool(torch.equal(x, y))}
    for arm in ARMS:
        (folder / arm / rel).unlink(missing_ok=True)
    return out


def measure_drift(sup, views, m, folder):
    """§3.1.5 "báo mức lệch" when the two runs read different caches: every tensor of each person whose digests
    differ (z_pre, maps, k_obs, image/label mean and logvar), each z_bg shape and the CLIP contexts that differ.
    Fetched, compared and deleted. Descriptive only: no tolerance has been calibrated, so it never upgrades the
    pair (Codex 2026-12-19)."""
    out = {"people": {}, "z_bg": {}, "clip": None, "calibrated_tolerance": None}
    for alias in m["drift_people"]:
        row = {}
        for pattern in DRIFT_FILES:
            rel = pattern.format(a=C.safe_name(alias))
            for key, v in _file_deviation(views, rel, folder).items():
                row[f"{rel.split('/')[0]}:{key}"] = v
        out["people"][alias] = row
        sup.say(f"compare | cache deviation {alias} | digests {m['drift_keys'].get(alias)} | max |B7-B6| "
                f"{max((v.get('max_abs', 0.0) for v in row.values()), default=0.0):.3e}")
    for key in m["drift_bg"]:
        out["z_bg"][key] = _file_deviation(views, f"bg/{C.safe_name(key)}.pt", folder)
        sup.say(f"compare | cache deviation z_bg {key} | {out['z_bg'][key].get('z_bg')}")
    if m["drift_clip"]:
        out["clip"] = _file_deviation(views, "contexts.pt", folder)
        sup.say(f"compare | cache deviation CLIP | max |B7-B6| "
                f"{max((v.get('max_abs', 0.0) for v in out['clip'].values()), default=0.0):.3e}")
    shutil.rmtree(folder, ignore_errors=True)
    return out


# ---------------------------------------------------------------------------------------------- numbers ----

# reading-rule guards (§5.3): name, +1 when higher is better for the arm, -1 when lower is better
GUARDS = (("people_cavity_all_seeds", 1), ("dice_id1", 1), ("dice_id2", 1), ("dice_id3_positive", 1),
          ("pieces_pass_rate", 1), ("landmarks_kept", 1), ("negative_fp_ml", -1), ("negative_fp_components", -1))


def _get(row, key):
    v = row
    for k in key:
        v = v.get(k) if isinstance(v, dict) else None
    return v


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _mean(values):
    values = [float(v) for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _mean_all(values):
    """Mean of every value; None (incomplete) as soon as one is missing or not a finite number, never skipped."""
    values = list(values)
    if not values or not all(_number(v) for v in values):
        return None
    return float(np.mean(values))


def paired(first, second, strata, score_cfg):
    """d(i) = second(i) - first(i), every person weighted equally; stratified paired bootstrap (§5.2)."""
    from . import metrics as MT

    d = {a: None if first.get(a) is None or second.get(a) is None else second[a] - first[a] for a in sorted(strata)}
    boot = MT.bootstrap(d, strata, reps=score_cfg["bootstrap"], seed=score_cfg["bootstrap_seed"], ci=score_cfg["ci"])
    by = {}
    for s in sorted(set(strata.values())):
        sub = {a: d[a] for a in d if strata[a] == s}
        by[{1: "positive", 0: "negative"}[s]] = MT.bootstrap(sub, {a: 0 for a in sub}, reps=score_cfg["bootstrap"],
                                                             seed=score_cfg["bootstrap_seed"], ci=score_cfg["ci"])
    return {"d": d, **boot, "strata": by}


def gate(stat, score_cfg):
    """The symmetric §5.2 gate on Δ = mean_i [e(B7, i) - e(B6, i)] (researcher's decision, Codex 2026-12-19):
    B7 needs Δ <= -δ, CI95 upper < 0 and d(i) < 0 for >= 13/24 people; B6 needs Δ >= +δ, CI95 lower > 0 and
    d(i) > 0 for >= 13/24 people. At most one side can pass. Incomplete Δ: no side passes or fails."""
    if stat.get("status") != "OK":
        side = {"delta_ok": None, "ci_ok": None, "people": None, "majority_ok": None, "pass": None}
        return {"status": "INCOMPLETE", "missing": stat.get("missing", []), "delta": None, "ci": None,
                "improved": None, "worsened": None, "B7": dict(side), "B6": dict(side), "favours": None, "pass": None}
    delta, (lo, hi) = stat["mean"], stat["ci"]
    dmin, majority = score_cfg["delta_min"], score_cfg["majority"]
    sides = {"B7": {"delta_ok": delta <= -dmin, "ci_ok": hi < 0, "people": stat["improved"],
                    "majority_ok": stat["improved"] >= majority},
             "B6": {"delta_ok": delta >= dmin, "ci_ok": lo > 0, "people": stat["worsened"],
                    "majority_ok": stat["worsened"] >= majority}}
    for side in sides.values():
        side["pass"] = bool(side["delta_ok"] and side["ci_ok"] and side["majority_ok"])
    favours = "B7" if sides["B7"]["pass"] else "B6" if sides["B6"]["pass"] else None
    return {"status": "OK", "delta": delta, "ci": [lo, hi], "improved": stat["improved"],
            "worsened": stat["worsened"], **sides, "favours": favours, "pass": favours is not None}


def guards(rows, controls, strata, history_alias):
    """One arm's reading-rule numbers. Denominators come from the reference alone (the PRE-copy control, equal in
    both arms by §8.4), so B6 and B7 are read on the same pairs. A technically failed pair or a missing value makes
    that guard None and lists it in ``incomplete``: never 0 and never a failure (Codex 2026-12-19)."""
    by_person = {}
    for r in rows:
        by_person.setdefault(r["alias"], []).append(r)
    values, pairs, incomplete = {}, {}, []

    def put(name, value, n):
        values[name], pairs[name] = value, n
        if value is None and n:
            incomplete.append(name)

    cav = [_get(r, ("cavity", "pass")) for r in rows]
    put("people_cavity_all_seeds", None if any(r.get("technical") is not True for r in rows) else sum(
        all(_get(r, ("cavity", "pass")) is True for r in v) for v in by_person.values()), len(cav))
    for k in ("1", "2"):
        ref = [r for r in rows if (controls[r["alias"]]["labels"] or {}).get(k) is not None]
        put(f"dice_id{k}", _mean_all(_get(r, ("labels", "dice_omega", k)) for r in ref), len(ref))
    pos = [r for r in rows if strata[r["alias"]] and (_get(controls[r["alias"]], ("ret", "voxels_reference"))
                                                      or 0) > 0]
    put("dice_id3_positive", _mean_all(_get(r, ("ret", "dice")) for r in pos), len(pos))
    outcomes = []
    for r in rows:
        if not strata[r["alias"]]:
            continue
        reference = _get(controls[r["alias"]], ("ret", "pieces")) or []
        mine = _get(r, ("ret", "pieces"))
        for k, piece in enumerate(reference):
            if piece.get("eligible"):
                got = mine[k].get("pass") if isinstance(mine, list) and k < len(mine) else None
                outcomes.append(got if r.get("technical") is True and got in (True, False) else None)
    put("pieces_pass_rate", None if any(v is None for v in outcomes) or not outcomes
        else sum(outcomes) / len(outcomes), len(outcomes))
    p1 = {a for a, h in history_alias.items() if h == "P1"}
    lm = [r for r in rows if r["alias"] in p1]
    put("landmarks_kept", None if any(r.get("technical") is not True for r in lm) else sum(
        _get(r, ("fit_parts", "landmarks_P1")) is True for r in lm), len(lm))
    neg = [r for r in rows if not strata[r["alias"]]]
    put("negative_fp_ml", _mean_all(_get(r, ("ret", "fp_ml")) for r in neg), len(neg))
    put("negative_fp_components", _mean_all(_get(r, ("ret", "fp_components")) for r in neg), len(neg))
    out = {"values": values, "pairs": pairs, "incomplete": incomplete,
           "dice_id_empty_both": {k: sum(bool(_get(r, ("labels", "empty_both", k))) for r in rows)
                                  for k in ("1", "2", "3")},
           "pieces_pass": None if values["pieces_pass_rate"] is None else sum(outcomes)}
    descriptive = {"outside_F_mae_mean": ("mri", "mae_pre", "A_minus_F"), "cavity_L_mean": ("cavity", "L"),
                   "cavity_kappa_mean": ("cavity", "kappa"), **{f"boundary_{k}_mean": ("mri", "boundary", k)
                                                                for k in ("RAW", "EDIT", "PRE", "POST")}}
    out["descriptive"] = {name: _mean(_get(r, key) for r in rows) for name, key in descriptive.items()}
    contrast = [c.get("contrast") for r in rows for c in (_get(r, ("generated_contrast", "contrast")) or [])
                if isinstance(c, dict) and _number(c.get("contrast"))]
    out["descriptive"]["generated_contrast_median"] = float(np.median(contrast)) if contrast else None
    out["descriptive"]["generated_contrast_pieces"] = len(contrast)
    return out


def reading(arm, other, gates, versus, rates, g):
    """§5.3 reading rule for ``arm`` over ``other``, every guard swapped when ``arm`` is B6 (same denominators).
    True met, False not met, None cannot be read (incomplete). A guard with no pair in either arm is met (n/a)."""
    v = versus[arm]
    out = {"delta_gate": gates[arm]["pass"],
           "better_than_pre_copy": None if v.get("status") != "OK" else bool(v["mean"] < 0),
           "has_fit_safe_pair": None if rates[arm].get("status") != "COMPLETE" else bool(rates[arm]["fit_safe"] >= 1)}
    for name, sign in GUARDS:
        mine, theirs = g[arm]["values"][name], g[other]["values"][name]
        if not g[arm]["pairs"][name] and not g[other]["pairs"][name]:
            out[f"not_worse_{name}"] = True
        elif mine is None or theirs is None:
            out[f"not_worse_{name}"] = None
        else:
            out[f"not_worse_{name}"] = bool(mine >= theirs if sign > 0 else mine <= theirs)
    return out


def arm_holds(arm, versus, rates):
    """B6.3 minimum for one arm: >= 1 fit_safe pair of 72 and a 24-person mean MAE_Omega below the PRE copy.
    (value, reasons): False when either fails, None when it cannot be read, True when both hold."""
    r, v = rates[arm], versus[arm]
    has = None if r.get("status") != "COMPLETE" else r["fit_safe"] >= 1
    beats = None if v.get("status") != "OK" else v["mean"] < 0
    reasons = []
    if has is False:
        reasons.append(f"{arm}: no fit_safe pair (0/{r['planned']})")
    if beats is False:
        reasons.append(f"{arm}: mean MAE_Omega is not below the PRE copy (Δ vs PRE {v['mean']:+.4f}, CI95 "
                       f"[{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}])")
    if has is None:
        reasons.append(f"{arm}: fit_safe cannot be read ({r.get('attempted')}/{r.get('planned')} pairs)")
    if beats is None:
        reasons.append(f"{arm}: mean MAE_Omega against the PRE copy cannot be read (missing "
                       f"{', '.join(v.get('missing', [])[:6]) or 'pairs'})")
    value = False if has is False or beats is False else None if has is None or beats is None else True
    return value, reasons


def gaps_of(rates, rows, stats, versus, g):
    """Why the comparison is incomplete (missing pairs, technically failed pairs, missing measurements)."""
    gaps = []
    for arm in ARMS:
        r = rates[arm]
        if r.get("status") != "COMPLETE" or r.get("attempted") != PLANNED["oracle24"]:
            gaps.append(f"{arm}: {r.get('attempted')}/{PLANNED['oracle24']} pairs scored")
        failed = [f"{x['alias']}/{'-'.join(map(str, x['seeds']))}" for x in rows[arm] if x.get("technical") is not True]
        if failed:
            gaps.append(f"{arm}: {len(failed)} technically failed pairs ({', '.join(failed[:6])}): their "
                        f"measurements are missing, not 0")
        if versus[arm].get("status") != "OK":
            gaps.append(f"{arm}: mean MAE_Omega against the PRE copy incomplete")
        if g[arm]["incomplete"]:
            gaps.append(f"{arm}: guards incomplete ({', '.join(g[arm]['incomplete'])})")
    if stats.get("status") != "OK":
        gaps.append(f"Δ incomplete (missing {', '.join(stats.get('missing', [])[:6])})")
    return gaps


def outside_only(outside, gates):
    """'Only better outside F' (§5.3): the paired outside-F MAE to PRE (A minus F) favours an arm with a CI95 that
    excludes 0 while that arm's Δ gate is not met. Missing the Δ gate alone never says this (Codex 2026-12-19)."""
    if outside.get("status") != "OK":
        return {}
    lo, hi = outside["ci"]
    out = {}
    if hi < 0 and gates["B7"]["pass"] is False:
        out["B7"] = f"B7 is better only outside F (A minus F MAE to PRE, B7 - B6 {outside['mean']:+.4f}, CI95 " \
                    f"[{lo:+.4f}, {hi:+.4f}]) and misses the Δ gate"
    if lo > 0 and gates["B6"]["pass"] is False:
        out["B6"] = f"B6 is better only outside F (A minus F MAE to PRE, B7 - B6 {outside['mean']:+.4f}, CI95 " \
                    f"[{lo:+.4f}, {hi:+.4f}]) and misses the Δ gate"
    return out


def decide(status, gaps, holds, why, criteria, gates, outside):
    """Decision order (Codex 2026-12-19, accepted): NOT_MATCHED -> BLOCKED; DESCRIPTIVE -> INCONCLUSIVE; any gap ->
    INCONCLUSIVE; both arms fail the minimum -> NO_ARM_PASSED (a reason per arm); the arm whose Δ side passes and
    meets every criterion -> ITERATE naming it; anything else -> INCONCLUSIVE. Never PROMOTE."""
    if status == "NOT_MATCHED":
        return "BLOCKED", [("the two runs are not a matched pair (schema, data, noise, initial weights or identity "
                            "differ): no paired claim is published (§8.4)")]
    if status == "DESCRIPTIVE":
        return "INCONCLUSIVE", [("the two runs read cache tensors that differ: the measured deviation is reported "
                                 "descriptively and no uncalibrated tolerance turns it into a decision (§3.1.5)")]
    if gaps:
        return "INCONCLUSIVE", ["incomplete: " + g for g in gaps]
    if holds["B6"] is False and holds["B7"] is False:
        return "NO_ARM_PASSED", why["B6"] + why["B7"]
    favours = gates.get("favours")
    if favours is not None and all(v is True for v in criteria[favours].values()):
        return "ITERATE", [(f"favours {favours}: {favours} passes its side of the Δ gate and every guard of the "
                            f"reading rule against {'B6' if favours == 'B7' else 'B7'} (a TRAIN-oracle technical "
                            f"result, not generalisation)")]
    reasons = [r for arm in ARMS for r in why[arm]]
    if favours is None:
        reasons.append(f"neither side of the Δ gate is met (Δ {gates['delta']:+.4f}, CI95 [{gates['ci'][0]:+.4f}, "
                       f"{gates['ci'][1]:+.4f}], B7 better for {gates['improved']}/24, B6 better for "
                       f"{gates['worsened']}/24)")
    else:
        reasons += [f"{favours} passes the Δ gate but not: {k}" for k, v in criteria[favours].items() if v is not True]
    reasons += [outside[arm] for arm in ARMS if arm in outside]
    return "INCONCLUSIVE", reasons


def d1_summary(g6, g7):
    """Mean D1 gain in g per arm/update/stream/t (main table only) and the paired mean B7 - B6 (descriptive)."""
    out = {}
    for rel in sorted(set(g6["d1"]) & set(g7["d1"])):
        a, b = g6["d1"][rel], g7["d1"][rel]
        for alias in sorted(set(a["d1"]) & set(b["d1"])):
            for t, streams in a["d1"][alias].get("D1", {}).items():
                for stream, row in streams.items():
                    other = b["d1"][alias].get("D1", {}).get(t, {}).get(stream, {})
                    key = f"{a['update']}|{stream}|t{t}"
                    acc = out.setdefault(key, {"B6": [], "B7": [], "d": []})
                    if row.get("gain_g") is not None:
                        acc["B6"].append(row["gain_g"])
                    if other.get("gain_g") is not None:
                        acc["B7"].append(other["gain_g"])
                    if row.get("gain_g") is not None and other.get("gain_g") is not None:
                        acc["d"].append(other["gain_g"] - row["gain_g"])
    return {k: {"B6": _mean(v["B6"]), "B7": _mean(v["B7"]), "B7_minus_B6": _mean(v["d"]), "people": len(v["d"])}
            for k, v in out.items()}


def pre24_summary(g):
    if g.get("pre24") is None:
        return {"status": g["pre24_status"]}
    rows = g["pre24"]["scores"]["rows"]
    h0 = [r for r in rows if r["h"] == 0]
    h1 = [r for r in rows if r["h"] == 1]
    return {"status": "VERIFIED", "h0_with_id3": sum(bool(r.get("id3_present")) for r in h0), "h0_pairs": len(h0),
            "h1_id3_ml_mean": _mean(r.get("id3_ml") for r in h1), "h1_pairs": len(h1),
            "scope": "PRE-only scenario response on K0; never scored against the real POST"}


# ----------------------------------------------------------------------------------------------- write ----

def _csv(path, header, rows):
    buffer = io.StringIO()
    w = csv.writer(buffer, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    path.write_text(buffer.getvalue(), encoding="utf-8", newline="\n")
    return path


def _fmt(v, digits=4):
    if v is None:
        return "NA"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{digits}f}" if math.isfinite(v) else str(v)
    return html.escape(str(v))


def _html(doc):
    rows = sorted(doc["people"], key=lambda r: -(r["d_raw"] if r["d_raw"] is not None else -1e9))
    favours = doc["primary_gate"].get("favours")
    head = (f"<h1>B7 vs B6 · {html.escape(doc['decision'])}"
            + (f" (favours {html.escape(favours)})" if doc["decision"] == "ITERATE" else "")
            + f"</h1><p>Session {html.escape(doc['session'])} · pair {html.escape(doc['match']['status'])} · flags "
            f"{html.escape(', '.join(doc['match']['flags']) or '-')}</p><p><b>Technical TRAIN-oracle comparison; no "
            f"expert review, no clinical acceptance rate, no generalisation claim.</b></p><ul>"
            + "".join(f"<li>{html.escape(r)}</li>" for r in doc["reasons"]) + "</ul>")
    checks = "".join(f"<tr><td>{html.escape(c['check'])}</td><td>{_fmt(c['ok'])}</td><td>{html.escape(c['kind'])}"
                     f"</td><td>{html.escape(c['detail'])}</td></tr>" for c in doc["match"]["checks"])
    stats = "".join(f"<tr><td>{html.escape(k)}</td><td>{_fmt(v.get('mean'))}</td><td>{_fmt(v.get('median'))}</td>"
                    f"<td>[{_fmt((v.get('ci') or [None, None])[0])}, {_fmt((v.get('ci') or [None, None])[1])}]</td>"
                    f"<td>{_fmt(v.get('improved'))}/{_fmt(v.get('people'))}</td>"
                    f"<td>{_fmt(v.get('worsened'))}/{_fmt(v.get('people'))}</td></tr>"
                    for k, v in doc["paired"].items())
    people = "".join("<tr>" + "".join(f"<td>{_fmt(r[k])}</td>" for k in PEOPLE_COLUMNS) + "</tr>" for r in rows)
    names = list(doc["criteria"]["B7"])
    crit = "".join(f"<tr><td>{html.escape(k)}</td><td>{_fmt(doc['criteria']['B7'].get(k))}</td>"
                   f"<td>{_fmt(doc['criteria']['B6'].get(k))}</td></tr>" for k in names)
    holds = "".join(f"<tr><td>{arm}</td><td>{_fmt(doc['arm_holds'][arm])}</td><td>"
                    f"{html.escape('; '.join(doc['arm_reasons'][arm]) or '-')}</td></tr>" for arm in ARMS)
    guard = "".join(f"<tr><td>{html.escape(k)}</td><td>{_fmt(doc['guards']['B6']['values'].get(k))}</td>"
                    f"<td>{_fmt(doc['guards']['B7']['values'].get(k))}</td>"
                    f"<td>{_fmt(doc['guards']['B6']['pairs'].get(k))}</td></tr>" for k, _ in GUARDS)
    guard += "".join(f"<tr><td>{html.escape(k)} (descriptive)</td><td>{_fmt(doc['guards']['B6']['descriptive'].get(k))}"
                     f"</td><td>{_fmt(doc['guards']['B7']['descriptive'].get(k))}</td><td></td></tr>"
                     for k in doc["guards"]["B6"]["descriptive"])
    return ("<!doctype html><meta charset='utf-8'><title>B7 vs B6</title><style>body{font:14px sans-serif;"
            "margin:24px}table{border-collapse:collapse;margin:12px 0}td,th{border:1px solid #ccc;padding:3px 8px}"
            "</style>" + head + "<h2>Paired differences (second minus first; negative favours the second)</h2>"
            "<table><tr><th>contrast</th><th>mean</th><th>median</th><th>95% CI</th><th>second better</th>"
            "<th>first better</th></tr>" + stats + "</table><h2>Reading rule, each arm against the other "
            "(yes / no / NA = cannot be read)</h2><table><tr><th>criterion</th><th>B7 over B6</th><th>B6 over B7"
            "</th></tr>" + crit + "</table><h2>Minimum per arm (fit_safe pair and better than the PRE copy)</h2>"
            "<table><tr><th>arm</th><th>holds</th><th>reasons</th></tr>" + holds + "</table><h2>Guards (same "
            "denominators)</h2><table><tr><th></th><th>B6</th><th>B7</th><th>pairs</th></tr>" + guard + "</table>"
            "<h2>People, worst first (d = B7 − B6 RAW)</h2><table><tr>" + "".join(f"<th>{k}</th>"
                                                                                 for k in PEOPLE_COLUMNS)
            + "</tr>" + people + "</table><h2>Matched-pair checks</h2><table><tr><th>check</th><th>ok</th><th>kind"
            "</th><th>detail</th></tr>" + checks + "</table>")


PEOPLE_COLUMNS = ("alias", "positive", "large", "e_B6_raw", "e_B7_raw", "d_raw", "e_B6_edit", "e_B7_edit", "d_edit",
                  "d_paste_B6", "pre_copy", "d_outside_F", "F_voxels", "omega_voxels", "id3_in_V", "pieces")


def write(sup, doc, folder, pair_rows=None):
    """Local files of one comparison (compare.json always; CSV and HTML once the pair was compared)."""
    folder.mkdir(parents=True, exist_ok=True)
    files = {"compare.json": folder / "compare.json"}
    (folder / "compare.json").write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8", newline="\n")
    if doc.get("people"):
        files["people.csv"] = _csv(folder / "people.csv", PEOPLE_COLUMNS,
                                   [[r[k] for k in PEOPLE_COLUMNS] for r in doc["people"]])
        files["pairs.csv"] = _csv(folder / "pairs.csv", PAIR_COLUMNS, pair_rows or [])
        files["compare.html"] = folder / "compare.html"
        (folder / "compare.html").write_text(_html(doc), encoding="utf-8", newline="\n")
    from .supervisor import mask

    for p in files.values():
        text = p.read_text(encoding="utf-8")
        if mask(text) != text:
            raise RuntimeError(f"{p.name} would carry a source patient ID")
    return files


PAIR_COLUMNS = ("alias", "seed_I", "seed_M", "positive", "B6_receipt", "B6_npz_sha256", "B7_receipt", "B7_npz_sha256",
                "noise_image_sha256", "B6_mae_raw", "B7_mae_raw", "B6_mae_edit", "B7_mae_edit", "B6_technical",
                "B7_technical", "B6_fit_safe", "B7_fit_safe", "B6_gpu", "B7_gpu")


def publish(sup, files):
    """A new folder per session under the comparison root (never inside a B6/B7 run folder)."""
    from .supervisor import phase_identity

    name = f"compare-{sup.session}"
    fid = S.resolve(sup.transport, [*ROOT, name], create_last=2)
    if fid is None:
        raise S.StoreError(f"{ROOT[0]} is not visible through the Drive API")
    store = S.ApiStore(sup.transport, fid, phase_identity("EXP-2026-036_037_compare", "B6+B7", name),
                       part_bytes=sup.part_bytes, say=sup.say, wait=sup.wait)
    rev, digest = store.commit({k: Path(v) for k, v in files.items()}, note="compare", session=sup.session)
    return {"folder": "/".join([*ROOT, name]), "revision": rev, "digest": digest}


# ------------------------------------------------------------------------------------------------- run ----

def run(sup):
    """The ``compare`` action: WAITING_FOR_PAIR, or a comparison folder with the decision."""
    sup.drive_required()
    folder = sup.root / "compare" / sup.session
    views = {arm: ArmView(sup, arm) for arm in ARMS}
    got = {arm: gather(views[arm]) for arm in ARMS}
    for arm in ARMS:
        sup.say(f"compare | {arm} | " + ("ready" if not got[arm]["missing"] else "; ".join(got[arm]["missing"]))
                + f" | pre24 {got[arm]['pre24_status']}")
    if any(got[arm]["missing"] for arm in ARMS):
        doc = {"status": "WAITING_FOR_PAIR", "session": sup.session,
               "missing": {arm: got[arm]["missing"] for arm in ARMS}}
        write(sup, doc, folder)
        return {"status": "WAITING_FOR_PAIR", "missing": doc["missing"]}
    sci = sup.sci
    m = match(got["B6"], got["B7"], sci)
    for c in m["checks"]:
        if not c["ok"]:
            sup.say(f"compare | check failed | {c['check']} ({c['kind']}) {c['detail']}")
    if m["status"] == "NOT_MATCHED":
        doc = {"status": "COMPARED", "session": sup.session, "decision": "BLOCKED",
               "reasons": decide("NOT_MATCHED", [], {}, {}, {}, {}, {})[1], "never": "PROMOTE; DEV/TEST stay closed",
               "match": m, "sources": _sources(got)}
        files = write(sup, doc, folder)
        sealed = publish(sup, files)
        sup.say(f"compare | BLOCKED | pair NOT_MATCHED | {sealed['folder']}")
        return {"status": "BLOCKED", "match": m["status"], "flags": m["flags"], "reasons": doc["reasons"],
                "drive": sealed, "local": str(folder)}
    if m["status"] == "DESCRIPTIVE":
        m["deviation"] = measure_drift(sup, views, m, folder / "drift")
    score_cfg = sci["score"]
    rows = {arm: got[arm]["oracle24"]["scores"]["rows"] for arm in ARMS}
    controls = got["B6"]["oracle24"]["scores"]["controls"]
    strata = m["strata"]
    from . import metrics as MT

    raw = {arm: MT.per_person(rows[arm], ("mri", "mae_post", "omega")) for arm in ARMS}
    edit = {arm: MT.per_person(rows[arm], ("mri", "mae_post_edit", "omega")) for arm in ARMS}
    outside = {arm: MT.per_person(rows[arm], ("mri", "mae_pre", "A_minus_F")) for arm in ARMS}
    pre_copy = {a: controls[a]["mae_post"]["omega"] for a in strata}
    stats = {"B7_raw_minus_B6_raw": paired(raw["B6"], raw["B7"], strata, score_cfg),
             "B7_edit_minus_B6_edit": paired(edit["B6"], edit["B7"], strata, score_cfg),
             "B6_edit_minus_B6_raw": paired(raw["B6"], edit["B6"], strata, score_cfg),
             "B7_edit_minus_B7_raw": paired(raw["B7"], edit["B7"], strata, score_cfg),
             "B6_raw_minus_pre_copy": paired(pre_copy, raw["B6"], strata, score_cfg),
             "B7_raw_minus_pre_copy": paired(pre_copy, raw["B7"], strata, score_cfg),
             "B7_minus_B6_outside_F_to_PRE": paired(outside["B6"], outside["B7"], strata, score_cfg)}
    primary = gate(stats["B7_raw_minus_B6_raw"], score_cfg)
    versus = {"B6": stats["B6_raw_minus_pre_copy"], "B7": stats["B7_raw_minus_pre_copy"]}
    rates = {arm: got[arm]["oracle24"]["scores"]["rates"] for arm in ARMS}
    history = sci["data"]["history_alias"]
    g = {arm: guards(rows[arm], controls, strata, history) for arm in ARMS}
    criteria = {"B7": reading("B7", "B6", primary, versus, rates, g),
                "B6": reading("B6", "B7", primary, versus, rates, g)}
    held = {arm: arm_holds(arm, versus, rates) for arm in ARMS}
    holds = {arm: held[arm][0] for arm in ARMS}
    why = {arm: held[arm][1] for arm in ARMS}
    gaps = gaps_of(rates, rows, stats["B7_raw_minus_B6_raw"], versus, g)
    only = outside_only(stats["B7_minus_B6_outside_F_to_PRE"], primary)
    decision, reasons = decide(m["status"], gaps, holds, why, criteria, primary, only)
    cases = got["B6"]["manifest"]["cases"]

    def summary(a, key):
        return cases[a]["summary"].get(key)

    people = [{"alias": a, "positive": bool(strata[a]), "large": bool(summary(a, "large")),
               "e_B6_raw": raw["B6"].get(a), "e_B7_raw": raw["B7"].get(a),
               "d_raw": stats["B7_raw_minus_B6_raw"]["d"].get(a), "e_B6_edit": edit["B6"].get(a),
               "e_B7_edit": edit["B7"].get(a), "d_edit": stats["B7_edit_minus_B6_edit"]["d"].get(a),
               "d_paste_B6": stats["B6_edit_minus_B6_raw"]["d"].get(a), "pre_copy": pre_copy[a],
               "d_outside_F": stats["B7_minus_B6_outside_F_to_PRE"]["d"].get(a),
               "F_voxels": summary(a, "F_voxels"), "omega_voxels": summary(a, "omega_voxels"),
               "id3_in_V": summary(a, "id3_in_V"), "pieces": summary(a, "pieces")}
              for a in sorted(strata)]
    p6, p7 = _pairs(rows["B6"]), _pairs(rows["B7"])
    pair_rows = [[k[0], k[1], k[2], p6[k]["positive"], p6[k]["pair"]["receipt"], p6[k]["pair"]["npz_sha256"],
                  p7[k]["pair"]["receipt"], p7[k]["pair"]["npz_sha256"],
                  (p6[k]["pair"]["noise_sha256"] or {}).get("image"),
                  _get(p6[k], ("mri", "mae_post", "omega")), _get(p7[k], ("mri", "mae_post", "omega")),
                  _get(p6[k], ("mri", "mae_post_edit", "omega")), _get(p7[k], ("mri", "mae_post_edit", "omega")),
                  p6[k].get("technical"), p7[k].get("technical"), p6[k].get("fit_safe"), p7[k].get("fit_safe"),
                  p6[k]["pair"]["gpu"], p7[k]["pair"]["gpu"]]
                 for k in sorted(set(p6) & set(p7))]
    doc = {"status": "COMPARED", "session": sup.session, "decision": decision, "reasons": reasons,
           "favours": primary["favours"] if decision == "ITERATE" else None,
           "never": "PROMOTE; DEV/TEST stay closed", "match": m, "paired": stats, "primary_gate": primary,
           "criteria": criteria, "arm_holds": holds, "arm_reasons": why, "gaps": gaps, "outside_only": only,
           "rates": rates, "guards": g, "people": people,
           "strata": {"in_run": "positive / negative (stratified bootstrap); piece size and coverage per person",
                      "timing_scanner": ("not in the cache: join offline with python -m "
                                         "rhuh_synthesis.native24.strata (QC EXP023 C1 r2, after re-checking split, "
                                         "policy, aliases and every export SHA-256 against both runs); descriptive, "
                                         "calendar days only, never used in training or inference")},
           "cohort": {arm: {k: (got[arm].get("preflight") or {}).get(k) for k in (
               "cohort_lock", "aliases", "exports", "split_sha256_lf", "policy_sha256")} for arm in ARMS},
           "d1": d1_summary(got["B6"], got["B7"]), "pre24": {arm: pre24_summary(got[arm]) for arm in ARMS},
           "sources": _sources(got)}
    files = write(sup, doc, folder, pair_rows)
    sealed = publish(sup, files)
    sup.say(f"compare | {decision}{' ' + primary['favours'] if decision == 'ITERATE' else ''} | pair {m['status']} | "
            f"Δ {primary.get('delta')} | CI {primary.get('ci')} | B7 better {primary.get('improved')}/24, B6 better "
            f"{primary.get('worsened')}/24 | {sealed['folder']}")
    return {"status": decision, "favours": doc["favours"], "match": m["status"], "flags": m["flags"],
            "reasons": reasons, "drive": sealed, "local": str(folder)}


def _sources(got):
    return {arm: {"claim_session": got[arm]["claim"]["session"], "scores": got[arm]["oracle24"]["rel"],
                  "scores_sha256": got[arm]["oracle24"]["sha256"],
                  "verify_session": got[arm]["oracle24"]["verify"]["session"], "review": got[arm]["review"],
                  "final_sha256": (got[arm]["final"] or {}).get("sha256"),
                  "init_sha256": (got[arm]["init"] or {}).get("weights_sha256"),
                  "cache": got[arm].get("cache_pointer")} for arm in ARMS}
