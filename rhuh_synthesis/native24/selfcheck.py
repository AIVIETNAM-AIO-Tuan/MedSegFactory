"""``check`` in the notebook kernel: package, contract, light arithmetic and paths, without torch, Drive or data.

The worker's ``check`` task adds the tensor checks (policy identity and anchors on small tensors) in its own
process. Tests stay local (never in the notebook bundle), so these checks are the bundle's built-in safeguard.
"""
from __future__ import annotations

from pathlib import Path

from . import config as C
from . import locks as L
from . import roster, schedule24

MODULES = ("__init__.py", "cache.py", "compare.py", "config.py", "fit.py", "locks.py", "metrics.py", "policies.py",
           "probe.py", "progress.py", "review.py", "roster.py", "sample.py", "schedule24.py", "scope.py",
           "selfcheck.py", "state.py", "storage.py", "supervisor.py", "worker.py", "cli.py")
PARENTS = ("hybrid034/bridge.py", "hybrid034/codec.py", "hybrid034/model.py", "hybrid034/train.py",
           "hybrid034/worker.py", "hybrid035/model.py", "hybrid035/offload.py", "hybrid035/worker.py",
           "msf3d/training.py", "msf3d/schedule.py", "msf3d/sampling.py", "msf3d/metrics.py", "msf3d/conditions.py",
           "msf3d/pipeline.py", "msf3d/vae031_run.py", "vae032/run.py", "drive_api.py")


def run(repo, arm, say=print):
    repo = Path(repo)
    checks = []

    def check(name, test, detail=""):
        checks.append({"check": name, "ok": bool(test), "detail": detail})
        say(f"check {'OK  ' if test else 'FAIL'} {name}" + (f" | {detail}" if detail else ""))

    cfg = C.load(repo, arm)
    check("config of this arm", True, f"{cfg['tag']} | {cfg['policy']['image_policy']}/{cfg['policy']['image_loss']}")
    other = C.other(arm)
    other_cfg = C.load(repo, other)
    try:
        C.validate(other_cfg, arm)
        refused = False
    except C.ConfigError:
        refused = True
    check(f"{other} config refused by the {arm} CLI", refused)
    check("shared science block", C.sha256_of(cfg["science"]) == C.sha256_of(other_cfg["science"]) ==
          C.SCIENCE_SHA256, C.SCIENCE_SHA256[:12])
    here = Path(L.__file__).resolve().parent
    missing = [m for m in MODULES if not (here / m).is_file()]
    check("native24 modules", not missing, f"missing {missing}" if missing else f"{len(MODULES)} files")
    parents = [p for p in PARENTS if not (here.parent / p).is_file()]
    check("parent modules (EXP034/035 bundle)", not parents, f"missing {parents}" if parents else
          f"{len(PARENTS)} files")
    check("science lock", True, L.science_lock(cfg)[:12])
    sci = cfg["science"]
    aliases = [f"TR{i:02d}" for i in range(1, 25)]
    record = schedule24.build(aliases, sci["train"], sci["data"]["large"], sci["data"]["positive"])
    check("schedule 1,200 updates / 2,400 microbatches / 100 visits each",
          len(record["pairs"]) == sci["train"]["updates"] and record["sha256"] == sci["train"]["schedule_sha256"],
          f"{record['sha256'][:12]} | {record['pairs_by_size']}")
    facts = {a: {"positive": a in sci["data"]["positive"], "large": a in sci["data"]["large"], "pieces": 0}
             for a in aliases}
    facts[sci["data"]["positive"][0]]["pieces"] = sci["data"]["pieces"]  # piece counts come from data in preflight
    try:
        counts = roster.check_facts(facts, sci)
        check("roster 24 = 7 positive + 17 negative, 5 large", True, str(counts))
    except roster.RosterError as error:
        check("roster 24 = 7 positive + 17 negative, 5 large", False, str(error))
    check("history aliases", roster.history("TR09", sci) == "P1" and roster.history("TR15", sci) == "N1"
          and roster.history("TR01", sci) == "TR01")
    rt = cfg["runtime"]
    folders = [Path(rt[k]) for k in ("repo", "local", "hf")]
    check("separate runtime folders off the Drive mount", len(set(folders)) == 3 and not any(
        "drive" in f.parts[:3] for f in folders), ", ".join(map(str, folders)))
    ok = all(c["ok"] for c in checks)
    return {"ok": ok, "checks": checks, "science_lock": L.science_lock(cfg), "code_lock": L.code_lock(cfg)}
