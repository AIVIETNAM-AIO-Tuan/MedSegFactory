"""Read-only views for the notebook (cells 3, 7 and 8): what is sealed on Drive, what is local, what comes next.

Nothing here writes to Drive or creates a folder; ``inspect`` uses only listings and reads of sealed snapshots.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import storage as S
from .supervisor import CKPT, RECEIPT, mask, read_json

PAIR = re.compile(r"(TR\d{2})_(\w+)_s(\d+)_(\d+)\.(npz|json|audit\.npz)")


def _local(sup):
    d = sup.dirs
    receipts = sorted(int(m[1]) for p in d["train"].glob("receipt-*.json") if (m := RECEIPT.fullmatch(p.name)))
    out = {"folder": str(sup.root), "cache_manifest": (d["cache"] / "manifest.json").exists(),
           "checkpoints": receipts, "final": (d["train"] / "final.json").exists(),
           "oracle24_pairs": len(list(d["oracle24"].glob("TR*_obs_*.json"))),
           "pre24_pairs": len(list(d["pre24"].glob("TR*_K0h*.json"))),
           "scores": sorted(p.name for p in d["score"].glob("*_scores.json")),
           "reviews": sorted(p.name for p in d["review"].iterdir()) if d["review"].exists() else []}
    progress = d["train"] / "progress.json"
    if progress.exists():
        out["progress"] = read_json(progress)
    return out


def _describe_path(sup, names):
    """Each level of a Drive path: folder, shortcut (with target) or missing; never creates anything."""
    rows, current = [], "root"
    for name in names:
        hits = [i for i in sup.transport.list(current) if i["name"] == name
                and i["mimeType"] in (S.FOLDER, S.SHORTCUT)]
        if not hits:
            rows.append({"name": name, "kind": "missing"})
            return rows
        if len(hits) > 1:
            rows.append({"name": name, "kind": f"{len(hits)} duplicates"})
            return rows
        item = hits[0]
        if item["mimeType"] == S.SHORTCUT:
            rows.append({"name": name, "kind": "shortcut", "target": item.get("target")})
            current = item.get("target")
        else:
            rows.append({"name": name, "kind": "folder"})
            current = item["id"]
    return rows


def _phase_summary(sup, phase, rev, files, items):
    out = {"revision": rev, "files": len(files), "gib": sum(f["size"] for f in files.values()) / 2**30}
    st = sup.store(phase, create=False)
    if phase == "run" and "claim.json" in files:
        claim = st.read_json("claim.json", files, items)
        out["claim"] = {k: claim.get(k) for k in ("session", "science_lock", "code_lock", "base_git")}
    if phase == "train":
        out["checkpoints"] = sorted(int(m[1]) for r in files if (m := CKPT.fullmatch(r)))
        out["init"] = "init.json" in files
        out["d1"] = sorted(r for r in files if r.startswith("d1-"))
    if phase == "final":
        out["final"] = "final.pt" in files
    if phase in ("oracle24", "pre24"):
        out["pairs"] = len([r for r in files if r.endswith(".json") and PAIR.fullmatch(r)])
    if phase in ("score", "review", "logs"):
        out["sessions"] = sorted({r.split("/")[0] for r in files if "/" in r})
    return out


def inspect(sup):
    """Cell 3: local and Drive state, the diagnosis when no seal is visible, and the next step."""
    local = _local(sup)
    sup.say(f"local {local['folder']} | cache {local['cache_manifest']} | checkpoints {local['checkpoints']} | "
            f"final {local['final']} | oracle24 {local['oracle24_pairs']}/72 | pre24 {local['pre24_pairs']}/48")
    out = {"status": "INSPECTED", "local": local}
    if sup.transport is None:
        sup.say("Drive not connected: only the local state is shown (check needs no Drive)")
        out["next"] = "connect Drive (cell 3) to see sealed state"
        return out
    names = sup._names()
    path = _describe_path(sup, names)
    out["path"] = path
    sup.say("Drive path | " + " / ".join(f"{r['name']} ({r['kind']})" for r in path))
    mount = sup.mount_root.parent.joinpath(*names) if sup.mount_root.name == names[0] else None
    mount_seen = None if mount is None else mount.is_dir()
    trial = S.resolve(sup.transport, sup._names(trial=True))
    out["shared_cache"] = _shared_cache(sup)
    if sup.run_folder() is None:
        hint = []
        if mount_seen:
            hint.append("the mount shows the run folder but the API does not: check that the API account is the "
                        "mount account and that RHUH-GBM is the expected folder or shortcut target")
        if trial is not None:
            hint.append("only trial results (preflight/profile) exist: no training run has been claimed yet")
        hint.append("a new run starts with ACTION='run', RESUME=False, after the budget is approved")
        sup.say("no run folder on Drive | " + "; ".join(hint))
        out.update(run=None, trial=trial is not None, mount_shows_run=mount_seen, next=hint[-1])
        return out
    phases = {}
    for phase in ("run", "train", "final", "oracle24", "pre24", "score", "review", "logs"):
        try:
            rev, files, items = sup.sealed(phase)
            phases[phase] = _phase_summary(sup, phase, rev, files, items)
        except S.Pending as error:
            phases[phase] = {"status": "SYNCING", "detail": mask(str(error))}
        except S.StoreError as error:
            phases[phase] = {"status": "STOP", "detail": mask(str(error))}
        sup.say(f"Drive {phase:8s} | {json.dumps(phases[phase], default=str)[:400]}")
    out["phases"] = phases
    out["leases"] = _leases(sup)
    out["next"] = _next(local, phases)
    sup.say(f"next | {out['next']}")
    return out


def _shared_cache(sup):
    """The one TRAIN24 cache both arms read (sealed, being built by another session, or not started)."""
    try:
        status = sup.cache_status()
    except S.Pending as error:
        status = {"status": "SYNCING", "detail": mask(str(error))}
    except S.StoreError as error:
        status = {"status": "STOP", "detail": mask(str(error))}
    if status.get("sealed"):
        line = (f"sealed (revision {status['revision']}, manifest {str(status['manifest_sha256'])[:12]}, "
                f"{status['gib']:.2f} GiB): both arms read it after verification")
    elif status.get("builders"):
        line = f"being built by session {', '.join(status['builders'])}: the other notebook waits for its seal"
    elif "status" in status:
        line = f"{status['status']}: {status['detail']}"
    else:
        line = "not built yet: the first run or ACTION='cache' builds it once for B6 and B7"
    sup.say(f"shared cache {status.get('folder', '')} | {line}")
    return status


def _leases(sup):
    from .supervisor import stamp

    control = S.resolve(sup.transport, ["control"], root=sup.run_folder())
    if control is None:
        return {}
    newest, released = {}, {}
    for i in sup.transport.list(control):
        hit = re.fullmatch(r"(lease|release)-(.+)-(\d{5})\.json", i["name"])
        if hit is None:
            continue
        kind, session, n = hit[1], hit[2], int(hit[3])
        if kind == "release":
            released[session] = max(released.get(session, 0), n)
        elif session not in newest or n > newest[session]["n"]:
            newest[session] = {"n": n, "time": stamp(i.get("createdTime"))}
    for session, v in newest.items():
        v["released"] = released.get(session, 0) >= v["n"]
    if newest:
        top = max(v["time"] for v in newest.values())
        sup.say("leases | " + ", ".join(f"{k}: {(top - v['time']) / 60:.0f} min before the newest"
                                        f"{' (released)' if v['released'] else ' (held)'}"
                                        for k, v in sorted(newest.items())))
    return newest


def _next(local, phases):
    if any(p.get("status") == "STOP" for p in phases.values()):
        return "STOP: a phase on Drive is damaged or forked; read the message above, nothing is guessed"
    if any(p.get("status") == "SYNCING" for p in phases.values()):
        return "Drive is still syncing a seal; inspect again in a few minutes"
    if "claim" not in phases.get("run", {}):
        return "the run folder has no sealed claim: it is never taken over; check the folder on Drive"
    final = phases.get("final", {}).get("final")
    pairs = phases.get("oracle24", {}).get("pairs", 0)
    if final and pairs >= 72:
        return "training and oracle24 are sealed: ACTION='verify' or 'report' (CPU), 'pre24' only if chosen"
    if final:
        return f"final sealed, oracle24 {pairs}/72: ACTION='score' (or 'run' with RESUME=True)"
    ck = phases.get("train", {}).get("checkpoints", [])
    start = max(ck + [u for u in local["checkpoints"]], default=0)
    return f"ACTION='run' with RESUME=True: training continues after update {start} (Drive {max(ck, default=0)}, " \
           f"local {max(local['checkpoints'], default=0)})"


def progress(sup, plot=True):
    """Cell 7: schedule visits per alias, losses and peaks of the latest log steps, D1 tables, seals."""
    local = _local(sup)
    out = {"local": local}
    schedule = sup.dirs["run"] / "schedule.json"
    if schedule.exists():
        rec = read_json(schedule)
        out["visits"] = rec.get("visits") or rec.get("counts", {}).get("visits")
        sup.say(f"schedule {rec['sha256'][:12]} | pairs by size {rec.get('pairs_by_size')} | visits per alias "
                f"{sorted(set((out['visits'] or {}).values()))}")
    if "progress" in local:
        p = local["progress"]
        sup.say(f"last log step {p.get('update')}/1200 | {p.get('line')} | peak reserved "
                f"{p.get('peak_reserved_gib')} GiB | s/step {p.get('seconds_per_update')}")
    d1 = sorted(sup.dirs["train"].glob("d1-*.json"))
    out["d1"] = [p.name for p in d1]
    if d1 and plot:
        _plot_d1(sup, d1)
    return out


def d1_series(paths):
    """{(table, stream, t): [(update, mean gain in g over the people with a value)]} from d1-*.json files."""
    rows = {}
    for path in paths:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        acc = {}
        for rec in doc["d1"].values():
            for table in ("D1", "D1_anchored"):
                for t, streams in rec.get(table, {}).items():
                    for stream, row in streams.items():
                        if row.get("gain_g") is not None:
                            acc.setdefault((table, stream, int(t)), []).append(row["gain_g"])
        for key, values in acc.items():
            rows.setdefault(key, []).append((doc["update"], sum(values) / len(values), len(values)))
    return {k: sorted(v) for k, v in rows.items()}


def _plot_d1(sup, paths):
    """Mean D1 gain in g (1 - MSE / MSE of the zero predictor) per stream and t at each probe update."""
    import matplotlib.pyplot as plt

    series = d1_series(paths)
    if not series:
        return
    _, ax = plt.subplots(figsize=(9, 4.5), dpi=110)
    for (table, stream, t), pts in sorted(series.items()):
        style = "-" if table == "D1" else "--"
        ax.plot([u for u, _, _ in pts], [v for _, v, _ in pts], style, marker="o", lw=2,
                label=f"{table} {stream} t={t}")
    ax.set_xlabel("update")
    ax.set_ylabel("mean gain in g over 24 people")
    ax.set_title(f"{sup.arm}: D1 every 200 updates (fixed draws, CFG 1; never used to pick a checkpoint)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.show()


def report_view(sup):
    """Cell 8: per-phase status, verify results and the review files of this tag (local and Drive)."""
    local = _local(sup)
    out = {"local": local, "verify": {}}
    for track in ("oracle24", "pre24"):
        path = sup.dirs["score"] / f"{track}_verify.json"
        out["verify"][track] = read_json(path) if path.exists() else (
            "NOT_VERIFIED" if track == "oracle24" else "PRE_NOT_RUN")
    reviews = sorted(sup.dirs["review"].glob("*/review.json"))
    out["review"] = None if not reviews else str(reviews[-1].parent)
    for track, v in out["verify"].items():
        sup.say(f"{track}: " + (v if isinstance(v, str) else f"{v['rows']}/{v['planned']} recomputed, max diff "
                                                             f"{v['max_abs_diff']:.1e}, {v['status']}"))
    sup.say(f"review: {out['review'] or 'not built in this runtime (ACTION=report)'}")
    return out
