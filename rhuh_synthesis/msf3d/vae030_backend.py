"""EXP-2026-030 backend: the model-, data- and GPU-specific steps ``vae030_run`` calls (``BACKEND_METHODS``).

It wraps the EXP-2026-029 ``Pipeline`` built from the PARENT config (cohort lock, references, model frames, codec
round trips) and joins Owner 1's ``vae_variants`` (B3D / C1 / C2 states, the D2D slice-wise control) and Owner 2's
``vae_fit`` (the A0 / A1 adaptation). Both are imported lazily, so this module imports without them. Only the SD 1.5
VAE files are fetched (no MSF UNet, no CLIP): the VAE check runs before any UNet or CLIP is loaded (card §6 point 1).

The current VAE is one object at a time: a frozen 3D variant (B3D, C1, C2), the D2D wrapper, or a frozen fitted arm
(after ``freeze_fit``). ``current_vae()`` returns its name and state SHA-256 so the runner checks it before every
round-trip unit. The 3D VAE reaches the parent pipeline through ``Pipeline.use_vae`` (frozen, eval, no gradient).

Methods (aliases only; every array returned on the CPU):
  device_record(), lock_cohort(), reference(alias), frame(alias)           the parent pipeline / its ModelFrame
  fetch_vae() -> source record | {"transient_sources": {...}} | {"blocked": reason, ...}
  load_variant(name) -> vae_variants.variant_record (3D) or SliceVae2D.record() (D2D); becomes the current VAE
  current_vae() -> {"name", "state_sha256"} or None
  format_round_trip(codec, alias)                                            the parent's (no VAE)
  diag_round_trip(alias, row, *, codec) -> {input_model, raw_model, decoded_source, moments}   at mu
  image_round_trip(mode, alias), label_round_trip(codec, mode, alias), pre_round_trip(alias)  parent methods, 3D only
  z_round_trip(image_cube) -> decoded [Z, Y, X] in [0, 1]                    current variant at mu
  fit_rows(alias) -> the three rows of ``vae_fit.fit_update`` (refuses CHECK2: IntegrityError)
  fit_schedule() -> [(update, epoch, alias)]                                 ``vae_fit.update_schedule`` on FIT22
  profile_fit(*, arm="A1") -> ``vae_fit.profile_fit`` record (disposable B3D copies, synthetic data)
  start_fit(arm), resume_fit(arm, payload) -> state SHA-256
  train_fit(arm, start, stop, checkpoint_cb, *, schedule) -> records
  snapshot_fit(*, optimizer) -> {"model", "optimizer"}; fit_state_sha256()
  freeze_fit(payload) -> state SHA-256 (strict load into a NEW frozen instance, now the current VAE); release()
"""
from __future__ import annotations

import gc
import json
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import torch

from . import codec as CODEC
from . import weights as WT
from .pipeline import Pipeline
from .run import IntegrityError
from .vae import AutoencoderKL3D

BACKEND_VERSION = "exp030-vae-backend-v1"
CLASS_SEPARATED = "class_separated_rgb"
ROWS = ("post_image", "pre_image", "post_label")
SOURCE_KEYS_VOLATILE = ("path", "paths", "vae_dir")


def _variants():
    from . import vae_variants

    return vae_variants


def _fit():
    from . import vae_fit

    return vae_fit


def build_backend(cfg, parent_cfg, *, repo_root, data_root, say=print, **options):
    """The factory ``scripts/run_msf3d_030.py`` and the notebook call."""
    return Vae030Backend(cfg, parent_cfg, repo_root=repo_root, data_root=data_root, say=say, **options)


def fetch_vae_source(vae_source, cache_dir):
    """Colab only: the pinned SD 1.5 VAE files (no credentials), hashed, with the licence and the scale. A transient
    error returns ``weights.failed_source`` with ``transient`` True (the runner stops the session before any lock);
    another hash, no licence or another scale returns ``blocked`` with the reason. Never called by tests."""
    from huggingface_hub import hf_hub_download

    repo, revision = vae_source["repo"], vae_source["revision"]
    try:
        licence, _ = WT._licence(repo, revision)
        files, paths = {}, {}
        for name in vae_source["files"]:
            path = WT.with_retry(lambda name=name: hf_hub_download(repo, name, revision=revision, token=False,
                                                                   cache_dir=Path(cache_dir) / "hub"))
            files[name], paths[name] = WT.file_sha256(path), str(path)
        config = json.loads(Path(paths["vae/config.json"]).read_text(encoding="utf-8"))
        scale, scale_source = WT.vae_scaling(config)
        record = WT.source_record(role="vae_2d_sd15", repo=repo, revision=revision, files=files, licence=licence,
                                  config=config, status=WT.VAE_STATUS)
        record.update(paths=paths, scaling_factor=scale, scaling_factor_source=scale_source,
                      vae_dir=str(Path(paths["vae/config.json"]).parent))
        problems = [f"{n}: SHA-256 {files.get(n, '')[:12]} != pinned {want[:12]}"
                    for n, want in vae_source["files"].items() if files.get(n) != want]
        if vae_source.get("licence_required") and not licence:
            problems.append("no licence on the source")
        if float(scale) != float(vae_source["scaling_factor"]):
            problems.append(f"scaling factor {scale} ({scale_source}) != frozen {vae_source['scaling_factor']}")
        if record["blocked"] or problems:
            record["blocked"] = WT.BLOCKED_WEIGHTS
            record["reason"] = "; ".join(problems) or "missing licence or source"
        return record
    except Exception as error:  # noqa: BLE001 - recorded; a transient one stops the session in the runner
        return WT.failed_source("vae_2d_sd15", repo, revision, error)


class Vae030Backend:
    """See the module docstring. Injection points for CPU tests: ``pipeline`` (a ready EXP029 Pipeline), ``source``
    (a fetched source record with ``vae_dir``), ``vae_kwargs`` (tiny widths, passed to the parent pipeline too)."""

    def __init__(self, cfg, parent_cfg, *, repo_root, data_root, say=print, device=None, cache_dir=None,
                 vae_kwargs=None, pipeline=None, source=None, slice_batch=8, **pipeline_options):
        self.cfg, self.parent = cfg, parent_cfg
        self.say = say
        self.pipeline = pipeline if pipeline is not None else Pipeline(
            parent_cfg, repo_root=repo_root, data_root=data_root, say=say, device=device, cache_dir=cache_dir,
            vae_kwargs=vae_kwargs, **pipeline_options)
        self.device = self.pipeline.device
        self.vae_kwargs = dict(self.pipeline.vae_kwargs)
        self.cache_dir = Path(cache_dir or Path(cfg["drive"]["local_root"]) / "hf")
        self.slice_batch = int(slice_batch)
        self.scaling = float(cfg["vae_source"]["scaling_factor"])
        self._source = source
        self._state2d = None
        self._vae = None
        self._current = None
        self._fit_state = None

    # ------------------------------------------------------------------------------------------ device ----
    def _autocast(self):
        wanted = str(self.cfg["fit"]["precision"]).startswith("bf16")
        ok = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        return torch.bfloat16 if wanted and ok else None

    def device_record(self):
        record = dict(self.pipeline.device_record())
        record["backend"] = BACKEND_VERSION
        record["fit_precision"] = "bf16_autocast_fp32_master" if self._autocast() else "fp32"
        return record

    # ------------------------------------------------------------------------------------------ cohort ----
    def lock_cohort(self):
        return self.pipeline.lock_cohort()

    def reference(self, alias):
        return self.pipeline.reference(alias)

    def frame(self, alias):
        return self.pipeline._case(alias)[0].geometry.frame

    def _check2(self):
        lock = self.pipeline.lock_cohort()
        return {lock["pilot"][name] for name in self.cfg["roles"]["check_pilot_names"]}

    def _fit22(self):
        lock = self.pipeline.lock_cohort()
        check2 = self._check2()
        return sorted(a for a in lock["aliases"] if a not in check2)

    def format_round_trip(self, codec, alias):
        return self.pipeline.format_round_trip(codec, alias)

    # ------------------------------------------------------------------------------------------ source ----
    def fetch_vae(self):
        if self._source is None or self._source.get("transient"):
            source = fetch_vae_source(self.cfg["vae_source"], self.cache_dir)
            if source.get("transient"):
                return {"transient_sources": {"vae": source.get("reason")}}
            self._source = source
        return {k: v for k, v in self._source.items() if k not in SOURCE_KEYS_VOLATILE}

    def _need_state2d(self):
        if self._state2d is None:
            if self._source is None or self._source.get("blocked"):
                raise IntegrityError("the VAE source is not fetched or is blocked")
            self._state2d, _ = WT.vae2d_state_from_pretrained(self._source["vae_dir"])
        return self._state2d

    # ------------------------------------------------------------------------------------------ models ----
    def _drop(self):
        self.pipeline.use_vae(None, None)
        self._vae, self._current = None, None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _build_3d(self, state, *, chunk=True):
        m = self.parent["model"]
        with torch.device("meta"):
            vae = AutoencoderKL3D(scaling_factor=self.scaling,
                                  chunk_voxels=m.get("vae_chunk_voxels") if chunk else None,
                                  query_chunk=m.get("query_chunk"), **self.vae_kwargs)
        vae = vae.to_empty(device=self.device)
        WT.load_strict(vae, state)
        return vae

    def load_variant(self, name):
        """Build ``name`` from the fetched 2D state (strict load, frozen) and make it the current VAE."""
        VV = _variants()
        state2d = self._need_state2d()
        self._drop()
        if name == "D2D":
            from diffusers import AutoencoderKL

            vae2d = AutoencoderKL.from_pretrained(self._source["vae_dir"]).to(self.device).eval()
            vae2d.requires_grad_(False)
            wrapped = VV.SliceVae2D(vae2d, slice_batch=self.slice_batch)
            record = wrapped.record()
            if record["state_sha256_2d"] != WT.state_sha256(state2d):
                raise IntegrityError("D2D: the loaded 2D VAE differs from the fetched state")
            self._vae, self._current = wrapped, {"name": "D2D", "state_sha256": record["state_sha256_2d"]}
            return record
        state3d = VV.variant_state(state2d, name, **self.vae_kwargs)
        vae = self._build_3d(state3d).freeze()
        base = VV.variant_state(state2d, "B3D", **self.vae_kwargs) if name != "B3D" else None
        record = VV.variant_record(name, state3d, VV.conv_table(vae), base_state=base)
        del base, state3d
        if WT.state_sha256(vae.state_dict()) != record["state_sha256"]:
            raise IntegrityError(f"{name}: the loaded VAE hashes differently from its state (silent cast)")
        self.pipeline.use_vae(vae, self.scaling)
        self._vae, self._current = vae, {"name": name, "state_sha256": record["state_sha256"]}
        return record

    def current_vae(self):
        return None if self._current is None else dict(self._current)

    def _need_3d(self):
        if self._current is None or self._current["name"] == "D2D" or self.pipeline._vae is None:
            raise RuntimeError("this round trip needs a frozen 3D VAE as the current VAE")

    def _raw(self, x, *names):
        """Raw decoder output at mu of the current VAE (D2D slice-wise or a 3D variant) and the 3D moments."""
        if self._current is None:
            raise RuntimeError("no current VAE")
        if self._current["name"] == "D2D":
            return self._vae.round_trip(torch.as_tensor(np.asarray(x, np.float32))).numpy(), None
        raw, moments = self.pipeline._round_trip(x, "mean", *names)
        return np.asarray(raw, np.float32), moments

    # ------------------------------------------------------------------------------------------ round trips ----
    def diag_round_trip(self, alias, row, *, codec=CLASS_SEPARATED):
        if row not in ROWS:
            raise ValueError(f"unknown diagnostic row {row!r}")
        locked, targets = self.pipeline._case(alias)
        frame = locked.geometry.frame
        if row == "post_image":
            x = CODEC.encode_image(frame.to_model(np.asarray(targets.post_image, np.float32), np.float32(0)))
        elif row == "pre_image":
            x = CODEC.encode_image(frame.to_model(np.asarray(locked.pre_case.pre_image, np.float32), np.float32(0)))
        else:
            x = CODEC.encode_label(frame.to_model(np.asarray(targets.target_ids, np.uint8), 0), codec)
        raw, moments = self._raw(x, self.pipeline._tr_alias(alias), "exp030_diag", row)
        if row == "post_label":
            decoded = frame.to_source(np.asarray(CODEC.decode_label(raw, codec), np.uint8), 0)
        else:
            decoded = frame.to_source(CODEC.decode_image(raw)["t1ce"], np.float32(0))
        out = {"input_model": x, "raw_model": raw, "decoded_source": decoded}
        if moments is not None:
            out["moments"] = moments
        return out

    def image_round_trip(self, mode, alias):
        self._need_3d()
        return self.pipeline.image_round_trip(mode, alias)

    def label_round_trip(self, codec, mode, alias):
        self._need_3d()
        return self.pipeline.label_round_trip(codec, mode, alias)

    def pre_round_trip(self, alias):
        self._need_3d()
        return self.pipeline.pre_round_trip(alias)

    def z_round_trip(self, image_cube):
        cube = np.asarray(image_cube, np.float32)
        raw, _ = self._raw(CODEC.encode_image(cube), "exp030_z")
        return CODEC.decode_image(raw)["t1ce"]

    # ------------------------------------------------------------------------------------------ fit ----
    def fit_rows(self, alias):
        """The three rows of one FIT22 person on the model grid (card §4.1-§4.2); CHECK2 is refused."""
        if alias in self._check2() or alias in self.cfg["roles"]["check_pilot_names"]:
            raise IntegrityError(f"{alias} is a CHECK2 case: it never enters the fit loader")
        VF = _fit()
        locked, targets = self.pipeline._case(alias)
        frame = locked.geometry.frame
        a_model = frame.to_model(np.asarray(locked.pre_case.pre_foreground, bool), False)
        valid = frame.to_model(np.asarray(targets.valid, bool), False)
        ids = frame.to_model(np.asarray(targets.target_ids, np.uint8), 0)
        regions = VF.class_regions(ids, valid)

        def tensor(x):
            return torch.as_tensor(np.asarray(x, np.float32)).unsqueeze(0).to(self.device)

        pre = CODEC.encode_image(frame.to_model(np.asarray(locked.pre_case.pre_image, np.float32), np.float32(0)))
        post = CODEC.encode_image(frame.to_model(np.asarray(targets.post_image, np.float32), np.float32(0)))
        mask = CODEC.encode_label(ids, CLASS_SEPARATED)
        return {"pre": {"x": tensor(pre), "domain": torch.from_numpy(a_model), "regions": None},
                "post": {"x": tensor(post), "domain": torch.from_numpy(a_model & valid), "regions": regions},
                "mask": {"x": tensor(mask), "domain": torch.from_numpy(valid), "regions": regions}}

    def fit_schedule(self):
        f = self.cfg["fit"]
        return [list(e) for e in _fit().update_schedule(self._fit22(), int(f["epochs"]), seed=int(f["seed"]))]

    def _fresh_b3d(self, device=None):
        state = _variants().variant_state(self._need_state2d(), self.cfg["fit"]["init"], **self.vae_kwargs)
        m = self.parent["model"]
        vae = AutoencoderKL3D(scaling_factor=self.scaling, chunk_voxels=None, query_chunk=m.get("query_chunk"),
                              **self.vae_kwargs)
        WT.load_strict(vae, state)
        return vae if device is None else vae.to(device)

    def profile_fit(self, *, arm="A1"):
        VF = self._release_and_fit()
        self.pipeline.lock_cohort()
        check2 = self._check2()
        counts = Counter("x".join(str(int(s)) for s in shape) for alias, shape in self.pipeline._frames.items()
                         if alias not in check2)
        forbid = None if self._fit_state is None else self._fit_state["vae"]
        return VF.profile_fit(self._fresh_b3d, [tuple(s) for s in self.cfg["profile"]["shapes_zyx"]], self.cfg["fit"],
                              device=self.device, autocast_dtype=self._autocast(), arm=arm,
                              checkpoint=self.cfg["fit"]["activation_checkpoint"] == "block", forbid=forbid,
                              shape_counts=dict(counts))

    def _release_and_fit(self):
        self._drop()
        return _fit()

    def _train_model(self, state):
        VF = _fit()
        m = self.parent["model"]
        with torch.device("meta"):
            vae = AutoencoderKL3D(scaling_factor=self.scaling, chunk_voxels=None, query_chunk=m.get("query_chunk"),
                                  **self.vae_kwargs)
        vae = vae.to_empty(device=self.device)
        WT.load_strict(vae, state)
        vae = VF.train_mode(vae)
        return vae, VF.make_optimizer(vae, self.cfg["fit"])

    def start_fit(self, arm):
        """A new adaptation model from B3D (independent of C1 and of the other arm) and a fresh AdamW."""
        self._drop()
        self._fit_state = None
        state = _variants().variant_state(self._need_state2d(), self.cfg["fit"]["init"], **self.vae_kwargs)
        vae, optimizer = self._train_model(state)
        del state
        self._fit_state = {"arm": arm, "vae": vae, "optimizer": optimizer}
        return WT.state_sha256(vae.state_dict())

    def resume_fit(self, arm, payload):
        if payload.get("arm") != arm:
            raise IntegrityError(f"resume_fit: the checkpoint belongs to {payload.get('arm')}, not {arm}")
        self._drop()
        self._fit_state = None
        vae, optimizer = self._train_model(OrderedDict(payload["model"]))
        optimizer.load_state_dict(payload["optimizer"])
        self._fit_state = {"arm": arm, "vae": vae, "optimizer": optimizer}
        return WT.state_sha256(vae.state_dict())

    def _need_fit(self, arm=None):
        if self._fit_state is None or (arm is not None and self._fit_state["arm"] != arm):
            raise IntegrityError(f"no live adaptation model for {arm}")
        return self._fit_state

    def train_fit(self, arm, start, stop, checkpoint_cb, *, schedule):
        live = self._need_fit(arm)
        f = self.cfg["fit"]
        return _fit().train_fit(live["vae"], live["optimizer"], self.fit_rows, int(start), int(stop), arm=arm,
                                cfg_fit=f, schedule=[tuple(e) for e in schedule], checkpoint_cb=checkpoint_cb,
                                autocast_dtype=self._autocast(), checkpoint=f["activation_checkpoint"] == "block",
                                forbidden=tuple(sorted(self._check2())), say=self.say)

    def snapshot_fit(self, *, optimizer):
        live = self._need_fit()
        return {"model": live["vae"].state_dict(), "optimizer": live["optimizer"].state_dict() if optimizer else None}

    def fit_state_sha256(self):
        return WT.state_sha256(self._need_fit()["vae"].state_dict())

    def freeze_fit(self, payload):
        """The final weights strictly into a NEW frozen instance (eval, no gradient): the current VAE."""
        VF = _fit()
        self._drop()
        self._fit_state = None
        gc.collect()
        m = self.parent["model"]
        vae = VF.frozen_copy(OrderedDict(payload["model"]), scaling_factor=self.scaling,
                             chunk_voxels=m.get("vae_chunk_voxels"), query_chunk=m.get("query_chunk"),
                             **self.vae_kwargs)
        sha = WT.state_sha256(vae.state_dict())
        vae = vae.to(self.device).freeze()
        if WT.state_sha256(vae.state_dict()) != sha:
            raise IntegrityError("freeze_fit: the state changed when moved to the device")
        self.pipeline.use_vae(vae, self.scaling)
        self._vae, self._current = vae, {"name": payload["arm"], "state_sha256": sha}
        return sha

    def release(self):
        self._fit_state = None
        self._drop()
