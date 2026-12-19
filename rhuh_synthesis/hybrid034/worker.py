"""One GPU job per process. A new Colab session only trusts sealed snapshots."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import time
import traceback
import uuid
import zipfile
from pathlib import Path

import torch

from ..msf3d import vae031_run as V
from ..msf3d import vae031_state as hr_state
from . import codec, score, state, train
from . import model as M
from .storage import Store, _create


def configuration(repo):
    cfg = V.R.load_config(repo / "configs/experiments/EXP-2026-034.json")
    _, _, _, original, parent = codec._design(repo, cfg)
    if (
        cfg["codec"] != codec.ARM
        or cfg["arms"] != ["HYBRID16", "SELF16", "LOCAL16"]
        or cfg["optional"] != "FULL16"
        or cfg["profile_updates"] < 2
        or original["training"]["order"] != ["P1", "N1"]
        or original["training"]["updates"] != 1200
        or original["sampling"]["capacity_seeds"] != [[11, 11], [22, 22], [33, 33]]
    ):
        raise V.R.IntegrityError("Wrong EXP034 design")
    code = {p.name: V.normalized_hash(p) for p in Path(__file__).parent.glob("*.py")}
    code["cli"] = V.normalized_hash(repo / "scripts/run_msf3d_034.py")
    lock = V.R.config_sha256([code, cfg, original, parent])
    return cfg, original, lock


class Run:
    def __init__(self, repo, local, remote, data):
        self.repo, self.local, self.remote, self.data = map(
            Path, (repo, local, remote, data)
        )
        self.cfg, self.original, self.lock = configuration(self.repo)
        for a, b in (
            (self.local, self.remote),
            (self.local, self.data),
            (self.data, self.remote),
        ):
            if a.resolve().is_relative_to(b.resolve()) or b.resolve().is_relative_to(
                a.resolve()
            ):
                raise ValueError("Separate scratch, Drive and inputs required")
        if (
            self.remote.name != self.cfg["run_tag"]
            or self.remote.parent.name != self.cfg["experiment"]
        ):
            raise ValueError("Use a dedicated EXP034 run directory")
        self.device = "cuda"

    def store(self, key):
        if key not in ["run", "codec", "cache", "layout"] + [
            a + s for a in [*self.cfg["arms"], "FULL16"] for s in ("_train", "_score")
        ]:
            raise ValueError("Unknown phase")
        return Store(
            self.local / key, self.remote / key, {"lock": self.lock, "phase": key}
        )

    def inventory(self):
        """Reject a partially visible shortcut rather than restarting a dependency."""
        parents = {"codec": "run", "layout": "codec", "cache": "layout"}
        for arm in [*self.cfg["arms"], "FULL16"]:
            parents[arm + "_train"] = "cache"
            parents[arm + "_score"] = arm + "_train"
        heads = {k: self.store(k).current() for k in ["run", *parents]}
        for name, parent in parents.items():
            if heads[name] and not heads[parent]:
                raise V.R.IntegrityError(
                    f"Missing {parent} while {name} is visible. Wait for Drive sync."
                )
        return {k: h for k, h in heads.items() if h}

    def verify(self):
        heads = self.inventory()
        if "run" not in heads:
            raise V.R.IntegrityError("No sealed run")
        verified = {}
        for phase, digest in heads.items():
            store = self.store(phase)
            if store.restore(require_remote=True) != digest or not store.verify_local():
                raise V.R.IntegrityError(
                    f"Unpublished or inconsistent snapshot for {phase}"
                )
            info = {"digest": digest}
            if phase == "codec":
                root = store.local / codec.ARM
                key = {**V.get(store.local / "run.json"), "arm": codec.ARM}
                current = hr_state._current(root, key)
                if current is None:
                    raise V.R.IntegrityError("Missing HR weights")
                meta = current[1]
                count = len(list(root.glob("*/*.npz")))
                if meta["final"] != (meta["updates"] == 176) or (
                    (store.local / "decision.json").exists() and count != 96
                ):
                    raise V.R.IntegrityError("Unexpected HR progress")
                info.update(steps=meta["updates"], final=meta["final"], pairs=count)
            elif phase.endswith("_train"):
                arm = phase.removesuffix("_train")
                _, identity = self.inputs(arm)
                meta = state._current(
                    store.local, identity, self.original["training"]["updates"]
                )
                if not meta or (arm + "_score" in heads and not meta["final"]):
                    raise V.R.IntegrityError("Inconsistent training checkpoint")
                info.update(steps=meta["updates"], final=meta["final"])
            elif phase.endswith("_score"):
                count = len(list(store.local.glob("*.npz")))
                if (store.local / "summary.json").exists() and count != 6:
                    raise V.R.IntegrityError("Missing scored pair")
                info["pairs"] = count
            print("VERIFIED", phase, info, flush=True)
            verified[phase] = info
        if self.inventory() != heads:
            raise V.R.IntegrityError("Run changed during readback")
        return verified

    def bind(self, resume):
        s = self.store("run")
        if not resume and (s.current() or any(self.remote.glob("*"))):
            raise RuntimeError(
                "Existing EXP034 run. Set RESUME=True, do not start a second writer."
            )
        bootstrap = (
            resume
            and not s.current()
            and s.remote.is_dir()
            and any(s.remote.iterdir())
            and {p.name for p in self.remote.iterdir()} == {"run"}
        )
        s.restore(require_remote=resume and not bootstrap)
        V.put(
            s.local / "run.json",
            {
                "code": self.lock,
                "config": self.cfg,
                "base": self.original["experiment"],
            },
        )
        if not resume or bootstrap:
            s.publish()
        elif not s.verify_local():
            raise V.R.IntegrityError("Run lock mismatch")
        self.inventory()
        status = {"layout": self.layout(), "codec": None, "final_hr": False}
        src = self.store("codec")
        if src.current():
            src.restore(require_remote=True)
            path = src.local / codec.ARM / "checkpoint.json"
            if path.is_file():
                info = hr_state._current(
                    src.local / codec.ARM,
                    {**V.get(src.local / "run.json"), "arm": codec.ARM},
                )
                if not info:
                    raise V.R.IntegrityError("HR checkpoint not committed")
                status["final_hr"] = info[1]["final"]
                print(
                    "Verified HR",
                    info[1]["updates"],
                    "/176 · final",
                    status["final_hr"],
                    flush=True,
                )
            if (src.local / "decision.json").exists() and src.verify_local():
                status["codec"] = V.get(src.local / "decision.json")["decision"]
                self.export(
                    "codec",
                    {
                        "decision": V.get(src.local / "decision.json"),
                        "history": V.get(src.local / codec.ARM / "history.json"),
                    },
                )
        return status

    def layout(self):
        s = self.store("layout")
        if not s.current():
            return None
        s.restore(require_remote=True)
        return V.get(s.local / "plan.json")["factors"]

    def choose(self, factors, profiles):
        if factors not in self.cfg["pack_zyx"] or any(
            not profiles[a]["ok"] or profiles[a]["estimate"]["factors"] != factors
            for a in self.cfg["arms"]
        ):
            raise ValueError("Need all three matched profile measurements")
        s = self.store("layout")
        head = s.restore()
        if head:
            if self.layout() != factors:
                raise ValueError("Refusing to change the packing layout on resume")
        else:
            V.put(s.local / "plan.json", {"factors": factors, "profiles": profiles})
            s.publish()

    def export(self, kind, items):
        """Small private reports. No need to download multi-GiB model snapshots."""
        path = self.remote / "review"
        path.mkdir(exist_ok=True, parents=True)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, obj in items.items():
                text = V.R.canonical_json(obj)
                V.R.check_private(text, name)
                z.writestr(name + ".json", text)
        blob = buf.getvalue()
        dest = (
            path
            / f"{kind}-{hashlib.sha256(blob).hexdigest()[:12]}-{uuid.uuid4().hex[:8]}.zip"
        )
        _create(dest, blob)
        print("Drive review", dest, flush=True)

    def codec_phase(self):
        s = self.store("codec")
        s.restore()
        if (s.local / "decision.json").is_file() and s.current() and s.verify_local():
            doc = V.get(s.local / "decision.json")
            print(
                "Verified existing V. Skipping fit and 96 reconstructions.", flush=True
            )
        else:
            doc = codec.run_codec(
                self.repo, self.data, s.local, self.cfg, self.device, s.publish
            )
        self.export(
            "codec",
            {"decision": doc, "history": V.get(s.local / codec.ARM / "history.json")},
        )
        return doc["decision"]

    def passed(self):
        s = self.store("codec")
        s.restore(require_remote=True)
        doc = V.get(s.local / "decision.json")
        if doc["decision"]["decision"] != "CODEC_PASS" or not s.verify_local():
            raise V.R.IntegrityError("EXP034 JCA requires sealed CODEC_PASS")
        return s

    def cache(self):
        from .bridge import make_cache

        codec_store = self.passed()
        s = self.store("cache")
        s.restore()
        path = s.local / "cache.pt"
        receipt = s.local / "identity.json"
        if not receipt.exists():
            cache = make_cache(
                self.repo, self.data, codec_store.local, self.cfg, self.device
            )
            V.R.atomic_write(path, lambda f: torch.save(cache, f))
            data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            for name, shape in self.cfg["shapes"].items():
                if list(data["cases"][name]["image_mean"].shape) != [4, *shape]:
                    raise ValueError(f"{name} encoded grid differs from profile")
            V.put(
                receipt, {"codec": codec_store.current(), "sha": V.R.file_sha256(path)}
            )
        if V.get(receipt) != {
            "codec": codec_store.current(),
            "sha": V.R.file_sha256(path),
        }:
            raise V.R.IntegrityError("Cache integrity error")
        return s.publish()

    def inputs(self, arm):
        factors = self.layout()
        s = self.store("cache")
        cache_head = s.restore(require_remote=True)
        info = V.get(s.local / "identity.json")
        path = s.local / "cache.pt"
        codec_head = self.store("codec").current()
        if (
            not factors
            or not codec_head
            or info["codec"] != codec_head
            or V.R.file_sha256(path) != info["sha"]
            or not s.verify_local()
        ):
            raise V.R.IntegrityError("Unverified codec/cache/layout")
        lock = {
            "code": self.lock,
            "codec": codec_head,
            "cache": cache_head,
            "layout": self.store("layout").current(),
            "factors": factors,
        }
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True), {
            "arm": arm,
            "lock": lock,
        }

    def fit(self, arm):
        data, identity = self.inputs(arm)
        s = self.store(arm + "_train")
        s.restore()
        m = M.build(arm, identity["lock"]["factors"], self.cfg, self.device)
        rows = train.fit(
            m,
            arm,
            self.original["training"],
            self.cfg,
            data,
            s.local,
            identity,
            s.publish,
            self.device,
            lambda model: M.initialize(
                model, self.local / "hf", self.original["models"]["msf_sha256"]
            ),
        )
        return {"updates": len(rows), "peak": M.memory()}

    def evaluate(self, arm):
        data, identity = self.inputs(arm)
        tr = self.store(arm + "_train")
        train_head = tr.restore(require_remote=True)
        if not tr.verify_local():
            raise V.R.IntegrityError("Unpublished model. Resume fit first.")
        m = M.build(arm, identity["lock"]["factors"], self.cfg, self.device)
        rows, final = state.load(
            tr.local, identity, m, None, self.original["training"]["updates"]
        )
        if not final:
            raise V.R.IntegrityError("Sampling needs final weights")
        s = self.store(arm + "_score")
        s.restore()
        vae = codec.load_codec(self.repo, self.passed().local, self.cfg, self.device)
        result = score.run(
            m,
            vae,
            arm,
            data,
            self.cfg,
            self.original,
            s.local,
            {**identity, "model": train_head},
            self.device,
            s.publish,
        )
        result["draws"] = V.R.config_sha256(
            [{a: c["draws"] for a, c in row["cases"].items()} for row in rows]
        )
        result["devices"] = sorted(set(result["devices"]) | {r["gpu"] for r in rows})
        V.put(s.local / "summary.json", result)
        V.put(s.local / "training.json", rows)
        s.publish()
        self.export_pairs(arm, s.local)
        return {"fit_and_safe": result["fit_and_safe"], "peak": M.memory()}

    def export_pairs(self, arm, folder):
        items = sorted(folder.glob("*.npz"))
        if len(items) != 6:
            raise V.R.IntegrityError("Expected 6 raw pairs")
        output = self.remote / "review"
        output.mkdir(exist_ok=True, parents=True)
        # Files already compressed. Derive exact names from the six verified local receipts.
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for p in items:
                z.write(p, p.name)
                z.write(p.with_suffix(".json"), p.stem + ".json")
            z.write(folder / "summary.json", "summary.json")
        data = buf.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        _create(output / f"pairs_{arm}-{digest[:12]}-{uuid.uuid4().hex[:8]}.zip", data)
        print(arm, "private raw pairs exported", digest, flush=True)

    def status(self, arm):
        if self.completed(arm):
            # Ignore partial convenience exports. The sealed samples remain authoritative.
            exports = (self.remote / "review").glob(f"pairs_{arm}-*.zip")
            if not any(
                V.R.file_sha256(p).startswith(p.stem.split("-")[-2]) for p in exports
            ):
                self.export_pairs(arm, self.store(arm + "_score").local)
            return "scored"
        tr = self.store(arm + "_train")
        if not tr.current() and not (tr.local / "latest.pt").exists():
            return "pending"
        tr.restore()
        _, identity = self.inputs(arm)
        info = state._current(tr.local, identity, self.original["training"]["updates"])
        if info is None:
            raise V.R.IntegrityError("Published arm without checkpoint")
        if info["final"]:
            if not tr.verify_local():
                tr.publish()
            print(arm, "VERIFIED_FINAL · only sampling remains", flush=True)
            return "final"
        return "pending"

    def completed(self, arm):
        s = self.store(arm + "_score")
        if not s.current():
            return None
        s.restore(require_remote=True)
        if not (s.local / "summary.json").exists() or not s.verify_local():
            return None
        doc = V.get(s.local / "summary.json")
        lock = doc["identity"]["lock"]
        if (
            doc["arm"] != arm
            or doc["identity"]["model"] != self.store(arm + "_train").current()
            or lock["code"] != self.lock
            or len(doc["rows"]) != 6
            or any(
                lock[k] != self.store(k).current() for k in ("codec", "cache", "layout")
            )
        ):
            raise V.R.IntegrityError("Summary does not match run")
        return doc

    def report(self):
        items = {}
        results = {}
        for arm in [*self.cfg["arms"], "FULL16"]:
            doc = self.completed(arm)
            if doc:
                results[arm] = doc
                items[arm] = doc
                items[arm + "_training"] = V.get(
                    self.local / (arm + "_score") / "training.json"
                )
        verdict = score.compare(results)
        self.export(
            "scores",
            {
                **items,
                "comparison": verdict,
                "plan": V.get(self.local / "layout" / "plan.json"),
            },
        )
        return verdict


def work(job, repo):
    name = job["task"]
    cfg, original, lock = configuration(repo)
    if name == "check":
        estimates = []
        for f in cfg["pack_zyx"]:
            e = M.estimate(cfg, f)
            probe = torch.arange(2 * 9 * 17 * 7).view(1, 2, 9, 17, 7)
            if not torch.equal(M.unpack(M.pack(probe, f), f, probe.shape[2:]), probe):
                raise ValueError("Packing test")
            estimates.append(e)
        return {"code": lock, "estimates": estimates}
    run = Run(repo, job["local"], job["remote"], job["data"])
    if name == "bind":
        return run.bind(job["resume"])
    if name == "inspect":
        return {a: run.status(a) for a in job["arms"]}
    if name == "choose":
        run.choose(job["factors"], job["profiles"])
        return {"layout": run.layout()}
    if name == "report":
        run.layout()
        return run.report()
    if name == "verify":
        return run.verify()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable. No training started.")
    torch.cuda.set_device(0)
    print(name, torch.__version__, M.memory(), flush=True)
    if name == "profile-codec":
        before = M.memory()
        info = codec.profile_codec(repo, cfg, run.device)
        return dict(info, ok=M.fits(cfg, before, info), gpu=before["gpu"])
    if name == "profile":
        return train.profile(cfg, original["training"], job["factors"], job["arm"])
    if name == "codec":
        return run.codec_phase()
    if name == "cache":
        return {"cache": run.cache()}
    if name == "train":
        return run.fit(job["arm"])
    if name == "score":
        return run.evaluate(job["arm"])
    raise ValueError("Unknown action")


def main():
    job = json.loads(sys.argv[1])
    start = time.monotonic()
    try:
        result = work(job, Path(__file__).resolve().parents[2])
    except torch.cuda.OutOfMemoryError:
        traceback.print_exc()
        if not job["task"].startswith("profile"):
            raise
        result = {"ok": False, "reason": "CUDA OOM in disposable probe"}
    finally:
        if torch.cuda.is_initialized():
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            print("Peak and free before process exit", M.memory(), flush=True)
    V.put(Path(job["result"]), {"result": result, "seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
