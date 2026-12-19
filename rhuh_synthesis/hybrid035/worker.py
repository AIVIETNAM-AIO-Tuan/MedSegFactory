"""EXP035 worker. Source readers are pinned to the immutable EXP034 run."""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path
from uuid import uuid4

import torch

from ..diagnostics034 import measure
from ..hybrid034 import codec, score, state
from ..hybrid034.storage import Store, _create
from ..hybrid034.worker import Run as Source
from ..msf3d import run as R
from ..msf3d import vae031_run as V
from . import fit, model, report
from .offload import GIB, staging


def require(test, message):
    if not test:
        raise R.IntegrityError(message)


def selected(store, dest, names, expected=None):
    """Read a verified subset of an immutable parent, never bind it as a full store."""
    _, head, files, _ = store._scan()
    require(head and (not expected or head == expected), "Wrong parent or missing sealed snapshot")
    for name in names:
        require(name in files, f"Missing sealed entry {name}")
        path = dest / name
        if not path.exists():
            store._fetch(path, files[name])
        require(not path.is_symlink() and path.resolve() == path
                and R.file_sha256(path) == files[name]["sha256"], f"Bad local subset {name}")
    require(head == store.current(), "Parent changed while reading")
    return head


def export(remote, tag, data):
    folder = remote / "review"
    folder.mkdir(exist_ok=True, parents=True)
    blob = R.check_private(R.canonical_json(data), tag).encode()
    digest = R.sha256_bytes(blob)
    for path in folder.glob(f"{tag}-{digest}-*.json"):
        if R.file_sha256(path) == digest:
            return path.name
    name = f"{tag}-{digest}-{uuid4().hex[:8]}.json"
    _create(folder / name, blob)
    return name


class Run:
    def __init__(self, repo, root, local, scratch, device="cuda"):
        self.repo, self.root, self.local, self.scratch = (
            Path(p).resolve() for p in (repo, root, local, scratch)
        )
        self.device = device
        for place in (self.local, self.scratch):
            require(not place.is_relative_to(self.root) and not self.root.is_relative_to(place),
                    "Scratch overlaps the Drive root")
        self.cfg = R.load_config(self.repo / "configs/experiments/EXP-2026-035.json")
        require(self.cfg["experiment"] == "EXP-2026-035" and self.cfg["tag"] == "EXP-2026-035_r1"
                and self.cfg["backbone"] == "HYBRID16"
                and sorted(self.cfg["arms"]) == ["B1", "B2", "B3", "B4", "B5"], "Invalid design")
        self.remote = self.root / self.cfg["experiment"] / self.cfg["tag"]
        require(self.remote.resolve().is_relative_to(self.root) and
                not self.remote.resolve().is_relative_to((self.root / "EXP-2026-034").resolve()),
                "Choose a separate EXP035 output")
        self.source = Source(self.repo, self.local / "source",
                             self.root / "EXP-2026-034/EXP-2026-034_r1", self.local / "unused")
        self.ref = self.cfg["reference"]
        require(self.source.lock == self.ref["lock"]["code"]
                and self.source.cfg["base_git"] == self.cfg["base_git"], "Wrong EXP034 overlay")
        self.original = self.source.original
        self.plan = self.original["training"]
        self.arch = {**self.source.cfg, **self.cfg["overrides"]}
        code = {p.name: V.normalized_hash(p) for p in Path(__file__).parent.glob("*.py")}
        code["measure"] = V.normalized_hash(Path(measure.__file__))
        self.lock = R.config_sha256([code, self.cfg])

    def store(self, arm, phase):
        require(arm in self.cfg["arms"] and phase in ("train", "score"), "Unknown EXP035 unit")
        name = f"{arm}_{phase}"
        return Store(self.scratch / name, self.remote / name, {"lock": self.lock, "phase": name})

    def identity(self, arm):
        return {"arm": arm, "design": self.lock, "spec": self.cfg["arms"][arm],
                "source": self.ref["lock"], "backbone": "HYBRID16"}

    def cache(self):
        data, identity = self.source.inputs("HYBRID16")
        require(identity == {"arm": "HYBRID16", "lock": self.ref["lock"]}
                and data["scaling"] == self.original["models"]["scaling_factor"]
                and set(data["cases"]) == {"P1", "N1"}, "Wrong TRAIN cache")
        for a, c in data["cases"].items():
            require(c["alias"] == a and c["h"] == int(a == "P1")
                    and list(c["image_mean"].shape[1:]) == self.arch["shapes"][a], "Grid/role differs")
        return data

    def codec_dir(self):
        # Only the active slot is needed. Do not fetch the 96 codec round trips.
        dest = self.local / "decoder"
        parent = self.source.store("codec")
        arm = codec.ARM
        head = selected(parent, dest, ["run.json", "decision.json", f"{arm}/identity.json",
                                     f"{arm}/history.json", f"{arm}/checkpoint.json"], self.ref["lock"]["codec"])
        pointer = R.load_config(dest / arm / "checkpoint.json")
        require(pointer["slot"] in (0, 1) and pointer["final"] and pointer["updates"] == 176,
                "Expected complete 034 HR weights")
        selected(parent, dest, [f"{arm}/checkpoint-{pointer['slot']}.pt"], head)
        require(V.get(dest / "decision.json")["decision"]["decision"] == "CODEC_PASS", "V gate failed")
        return dest

    def prepare(self):
        self.cache()
        self.codec_dir()
        print("Đã xác minh cache TRAIN và HR r1. B0 chỉ dùng làm đối chứng.", flush=True)
        return {"lock": self.lock, "status": "READY"}

    def inspect(self, arm):
        """Skip completed arms without downloading multi-GiB weight snapshots."""
        tr = self.store(arm, "train")
        sc = self.store(arm, "score")
        _, head, files, _ = tr._scan()
        score_head = sc.current()
        if not head:
            require(not score_head, "Missing training snapshot for a scored arm")
            return {"status": "pending", "updates": 0}
        require("latest.pt" in files, "Missing latest.pt")
        digest = files["latest.pt"]["sha256"]
        receipt = f"receipts/{digest}.json"
        meta = self.scratch / arm / "meta"
        selected(tr, meta, [receipt], head)
        row = V.get(meta / receipt)
        require(row["file_sha256"] == digest and row["identity_sha256"] == R.config_sha256(self.identity(arm))
                and row["total"] == self.plan["updates"] and 0 < row["updates"] <= row["total"]
                and row["final"] is (row["updates"] == row["total"]), "Wrong checkpoint receipt")
        status = "final" if row["final"] else "pending"
        if score_head:
            require(row["final"], "Samples from an incomplete model")
            if self.finished(arm):
                status = "scored"
        return {"status": status, "updates": row["updates"]}

    def profile(self, arm, offload):
        spec = self.cfg["arms"][arm]
        with staging(self.cfg, offload) as stage:
            result = fit.profile(spec, self.arch, self.plan, device=self.device)
        result.update(status="ready" if result["ok"] else "memory", offload=offload,
                      staged_gib=stage.peak / GIB)
        return result

    def train(self, arm, offload):
        cache = self.cache()
        spec = self.cfg["arms"][arm]
        store = self.store(arm, "train")
        store.restore()
        m = model.build(spec, self.arch, self.device)
        with staging(self.cfg, offload) as stage:
            rows = fit.fit(
                m, arm, spec, self.plan, {**self.arch, "offload": offload}, cache, store.local,
                self.identity(arm), store.publish, self.device,
                lambda net: model.initialize(net, spec, self.local / "hf", self.original["models"]["msf_sha256"]),
            )
        require(len(rows) == self.plan["updates"] and store.verify_local(), "Unsealed final checkpoint")
        return {"status": "final", "updates": len(rows), "offload": offload, "staged_gib": stage.peak / GIB}

    def finished(self, arm):
        sc = self.store(arm, "score")
        _, head, files, _ = sc._scan()
        if not head or "summary.json" not in files:
            return None
        selected(sc, self.scratch / arm / "summary", ["summary.json"], head)
        summary = V.get(self.scratch / arm / "summary/summary.json")
        train_head = self.store(arm, "train").current()
        require(train_head and summary["arm"] == arm
                and summary["identity"] == {**self.identity(arm), "model": train_head}
                and len(summary["rows"]) == 6 and "training.json" in files, "Mismatched score snapshot")
        for a in ("P1", "N1"):
            for i in (11, 22, 33):
                require(all(f"{a}_s{i}_{i}.{suffix}" in files for suffix in ("json", "npz")),
                        "Incomplete RAW score snapshot")
        return summary

    def verify(self, arm):
        current = self.inspect(arm)
        for phase in ("train", "score"):
            store = self.store(arm, phase)
            if store.current():
                store.restore(require_remote=True)
                require(store.verify_local(), "Drive snapshot mismatch")
                if phase == "train":
                    require(state._current(store.local, self.identity(arm), self.plan["updates"]),
                            "Incomplete model")
        return current

    def score(self, arm):
        parent = self.store(arm, "train")
        head = parent.restore(require_remote=True)
        require(parent.verify_local(), "Unpublished training checkpoint")
        spec = self.cfg["arms"][arm]
        identity = self.identity(arm)
        m = model.build(spec, self.arch, self.device)
        records, final = state.load(parent.local, identity, m, None, self.plan["updates"])
        require(final, "Scoring requires the final weights")
        cache = self.cache()
        decoder = codec.load_codec(self.repo, self.codec_dir(), self.source.cfg, self.device)
        sc = self.store(arm, "score")
        sc.restore()
        require(not (sc.local / "summary.json").exists(), "Score is already complete")
        doc = score.run(m.eval().requires_grad_(False), decoder, arm, cache, self.source.cfg,
                        self.original, sc.local, {**identity, "model": head}, self.device, sc.publish)
        doc["draws"] = R.config_sha256([{a: c["draws"] for a, c in row["cases"].items()} for row in records])
        doc["devices"] = sorted(set(doc["devices"]) | {row["gpu"] for row in records})
        doc["probes"] = {str(row["update"]): row["d1"] for row in records if "d1" in row}
        doc["peak_train_reserved_gib"] = max(row["peak_reserved_gib"] for row in records)
        if torch.device(self.device).type == "cuda":
            doc["peak_score_reserved_gib"] = torch.cuda.max_memory_reserved() / GIB
        V.put(sc.local / "training.json", records)
        V.put(sc.local / "summary.json", doc)
        sc.publish()
        require(sc.verify_local(), "Scoring upload incomplete")
        return {"status": "scored", "fit_and_safe": doc["fit_and_safe"]}

    def review(self, arm):
        doc = self.finished(arm)
        require(doc, "No final scores for review")
        matches = self.remote.joinpath("review").glob(f"pairs_{arm}-*.zip")
        if not any(R.file_sha256(p).startswith(p.stem.split("-")[-2]) for p in matches):
            store = self.store(arm, "score")
            store.restore(require_remote=True)
            require(store.verify_local(), "Invalid RAW snapshot")
            Source.export_pairs(self, arm, store.local)
        return {"status": "scored", "fit_and_safe": doc["fit_and_safe"],
                "summary": export(self.remote, arm, doc)}

    def compare(self):
        ready = {arm: doc for arm in self.cfg["arms"] if (doc := self.finished(arm))}
        summary = report.compare(ready, self.source, self.cfg, self.scratch, selected)
        name = export(self.remote, "comparison", summary)
        print("Báo cáo ·", self.remote / "review" / name, flush=True)
        return {"status": "reported", "arms": list(ready), "report": name}


def execute(job):
    run = Run(Path(__file__).resolve().parents[2], job["root"], job["local"], job["scratch"])
    task, arm, offload = job["task"], job.get("arm"), job.get("offload", False)
    if task == "check":
        return {"lock": run.lock, "arms": run.cfg["arms"], "status": "CHECKED"}
    if task == "prepare":
        return run.prepare()
    if task == "report":
        return run.compare()
    require(arm in run.cfg["arms"] and (not offload or arm == "B5"), "Unknown arm or memory strategy")
    if task in ("train", "profile"):
        return getattr(run, task)(arm, offload)
    if task in ("score", "inspect", "verify", "review"):
        return getattr(run, task)(arm)
    raise ValueError(task)


def main():
    job = json.loads(sys.argv[1])
    try:
        result = execute(job)
    except torch.cuda.OutOfMemoryError as exc:
        traceback.print_exc()
        result = {"status": "memory", "reason": "CUDA OOM", "detail": str(exc)[:800]}
    if job["task"] == "profile" or result.get("status") == "memory":
        folder = Path(job["root"]) / "EXP-2026-035" / "EXP-2026-035_r1"
        export(folder, f"{job['task']}_{job['arm']}", {"result": result, "time_ns": time.time_ns(),
               "offload": job.get("offload", False), "device": torch.cuda.get_device_name()})
    V.put(Path(job["result"]), result)


if __name__ == "__main__":
    main()
