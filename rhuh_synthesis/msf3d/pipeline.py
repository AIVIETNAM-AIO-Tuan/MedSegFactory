"""EXP-2026-029 pipeline: the model-, data- and GPU-specific steps the runner calls (``run.PIPELINE_METHODS``).

It joins the modules of the package and adds no method of its own: ``cohort`` (PRE lock, POST targets, P1/N1),
``conditions`` (C, prompts, token lock, PRE-only inputs, noise keys), ``codec`` (image and label codecs), ``weights``
(sources, 2D -> 3D transfer, strict loads, stem zeros), ``vae`` / ``unet`` (the full 3D models), ``schedule``,
``training`` (``train_arm``) and ``sampling`` (``generate``, ``decode_pair``).

Device policy (researcher, 14/12/2026): every random draw is made on the CPU from a named stream (``rng``), so an A100
and a G4 session see the same noise, timesteps, dropout and posterior draws; every array returned to the runner is a
CPU array; GPU numeric checks are returned as ``measurements`` (WARN only); the exact gates are hashes, strict loads,
stem zeros and the structural cross-row gradient. One arm lives on the GPU at a time.

Paths (card §2.1): training and the oracle samples use ``conditions.observed_inputs`` (path ``observed_train``, an
oracle condition); the PRE-only conditions come from ``conditions.pre_scenario_inputs``, which accepts only a PreCase,
its locked geometry, its frame and a Scenario (exact types), on a PreCase re-read from the PRE keys only
(``cohort.pre_case``); zPRE of that path is encoded from that PRE image. Their record says ``post_accessed: False`` and
carries the K hashes.
"""
from __future__ import annotations

import gc
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from ..k1_pre_scenario import Scenario
from . import codec as CODEC
from . import cohort as CO
from . import conditions as COND
from . import rng
from . import sampling as SA
from . import training as TR
from . import weights as WT
from .schedule import Schedule
from .unet import UNet3D
from .vae import AutoencoderKL3D

PIPELINE_VERSION = "msf3d-029-pipeline-v1"
STRUCT_LATENT = (8, 8, 8)       # a tiny latent for the structural and stem checks (3 downsamplings -> 1 voxel)
STRUCT_T = 500
STEM_TOLERANCE = 1e-4           # WARN only: |eps(C random) - eps(C = 0)| before any update (card §3.2)
TEXT_LATENT = (24, 24, 24)      # text_reference: the 192^3 canonical shape (card §2.1)
CLIP_FILES = ("tokenizer/merges.txt", "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json",
              "tokenizer/vocab.json", "text_encoder/config.json", "text_encoder/model.safetensors")
VOLATILE_SOURCE_KEYS = ("path", "paths", "vae_dir")


def build_pipeline(cfg, *, repo_root, data_root, say=print, **options):
    """The factory ``scripts/run_msf3d.py`` and the notebook call."""
    return Pipeline(cfg, repo_root=repo_root, data_root=data_root, say=say, **options)


def _free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cpu_state(state, *, copy=True):
    return OrderedDict((k, v.detach().to("cpu", copy=copy)) for k, v in state.items())


def _source_lock(record):
    """A source record without the session-local paths (the weights lock must be the same every session)."""
    return {k: v for k, v in record.items() if k not in VOLATILE_SOURCE_KEYS and k != "revision_at_download"}


class Pipeline:
    """The EXP-2026-029 pipeline (module docstring). ``data_root`` = the accepted TRAIN exports
    (``synthesis/EXP-2026-001``: split/, registration_policy/, export_v1/).

    Injection points for CPU tests only (the real run leaves them at None): ``frame_params`` (cohort frame size),
    ``soft`` (a ``cohort.SoftCavity``), ``reference_array_sha256`` (the P1/N1 identity hashes), ``sources`` (fetched
    source records), ``unet_kwargs`` / ``vae_kwargs`` (tiny widths; the counts and the spec stay full size) and
    ``clip`` (a ``(tokenizer, text_encoder)`` pair)."""

    def __init__(self, cfg, *, repo_root, data_root, say=print, device=None, cache_dir=None, bundle_path=None,
                 sources=None, case_cache=2, frame_params=None, soft=None, reference_array_sha256=None,
                 unet_kwargs=None, vae_kwargs=None, clip=None):
        self.cfg = cfg
        self.repo_root = Path(repo_root)
        self.root = None if data_root is None else Path(data_root)
        self.say = say
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cache_dir = Path(cache_dir or Path(cfg["drive"]["local_root"]) / "hf")
        self.bundle_path = None if bundle_path is None else Path(bundle_path)
        self.policy = CO.check_missing_support_policy(cfg["data"].get("missing_support_policy", "block"))
        self._sources = sources            # injected fetch results (tests); None = download at load_weights
        self.frame_params = frame_params
        self.reference_array_sha256 = reference_array_sha256
        self.unet_kwargs = dict(unet_kwargs or {})
        self.vae_kwargs = dict(vae_kwargs or {})
        self.context_dim = int(self.unet_kwargs.get("cross_dim", 768))
        self._case_cache = OrderedDict()
        self._case_cache_size = int(case_cache)
        self._roster = self._locks = self._lock = None
        self._soft = soft
        self._frames = {}
        self._pilot = {}
        self._weights = None
        self._init = {}                    # in_channels -> CPU state dict (the shared start of the arms)
        self._vae = None
        self._scaling = None
        self._clip = clip
        self._cache = None
        self._arm = self._model = self._optimizer = None
        self.schedule = Schedule()

    # ------------------------------------------------------------------------------------------ device ----
    def _autocast(self, key):
        wanted = str(self.cfg[key]["precision"]).startswith("bf16")
        ok = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        return torch.bfloat16 if wanted and ok else None

    def precision(self):
        return {"training": "bf16_autocast_fp32_master" if self._autocast("training") else "fp32",
                "sampling": "bf16_autocast" if self._autocast("sampling") else "fp32", "vae": "fp32",
                "clip": "fp32", "loss": "fp32", "master_weights": "fp32",
                "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark)}

    def device_record(self):
        cuda = torch.version.cuda
        record = {"torch": str(torch.__version__), "cuda": None if cuda is None else str(cuda),
                  "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
                  "precision": self.precision(), "pipeline": PIPELINE_VERSION}
        if self.device.type == "cuda":
            p = torch.cuda.get_device_properties(self.device)
            record.update(gpu=p.name, capability=f"{p.major}.{p.minor}", memory_bytes=int(p.total_memory))
        else:
            record.update(gpu="cpu", capability=None, memory_bytes=None)
        return record

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # ------------------------------------------------------------------------------------------ cohort ----
    def _need_root(self):
        if self.root is None:
            raise ValueError("The pipeline needs data_root (the accepted TRAIN exports)")
        return self.root

    def _soft_cavity(self):
        if self._soft is None:
            name = self.cfg["data"]["soft_cavity_bundle"]["path"]
            path = self.bundle_path or self._need_root().parents[1] / name
            if not Path(path).is_file():
                raise FileNotFoundError(f"The soft-cavity bundle {name} is not at {path}")
            self._soft = CO.load_soft_cavity(path, self._need_root(),
                                             expected_sha256=self.cfg["data"]["soft_cavity_bundle"]["sha256"])
        return self._soft

    def lock_cohort(self):
        """PRE locks of every roster case first, then the POST targets one case at a time (bounded memory), the
        P1/N1 step and ``cohort.cohort_lock``; the lock record adds the coverage gates and the policy."""
        if self._lock is not None:
            return self._lock
        root = self._need_root()
        data = self.cfg["data"]
        expected = data["expected"].get("roster_cases", data["expected"]["train_cases"])
        roster = CO.train_roster(root, expected=expected, split_sha256=data["split_sha256_lf"],
                                 policy_sha256=data["policy_sha256"])
        fp = self.frame_params
        pre = CO.pre_phase(root, roster=roster, keep=(), frame_params=fp)
        soft = self._soft_cavity()
        records = {}
        for alias in roster.aliases:
            locked = CO.pre_case(root, roster, alias, frame_params=fp)
            if locked.geometry.lock_sha256 != pre["locks"][alias]:
                raise CO.LockError(f"{alias}: the re-derived PRE lock differs from the PRE pass")
            records[alias] = CO.post_case(root, roster, locked, soft, missing_support=self.policy).record
            del locked
        pilot = CO.pilot_phase(root, roster, pre["locks"], soft, missing_support=self.policy, frame_params=fp,
                               reference_array_sha256=self.reference_array_sha256)
        lock = CO.cohort_lock(pre, {"records": records, "pilot": pilot})
        coverage = CO.coverage_gates(records.values())
        self._roster, self._locks = roster, dict(pre["locks"])
        self._pilot = {name: {k: pilot["cases"][name][k] for k in ("tr_alias", "start_zyx", "shape_zyx", "locked",
                                                                    "targets")} for name in ("P1", "N1")}
        self._frames = {alias: r["frame"]["shape_zyx"] for alias, r in pre["records"].items()
                        if r.get("status") == "READY"}
        self._lock = {**lock, "coverage": coverage, "pilot_record": pilot["record"]}
        return self._lock

    def _case(self, alias):
        """``(LockedCase, TrainTargets)`` of a roster alias or of "P1" / "N1", re-derived under the locked PRE lock."""
        self.lock_cohort()
        if alias in self._pilot:
            entry = self._pilot[alias]
            return entry["locked"], entry["targets"]
        if alias not in self._locks:
            raise KeyError(f"{alias} is not a TRAIN roster alias")
        if alias in self._case_cache:
            self._case_cache.move_to_end(alias)
            return self._case_cache[alias]
        locked = CO.pre_case(self.root, self._roster, alias, frame_params=self.frame_params)
        if locked.geometry.lock_sha256 != self._locks[alias]:
            raise CO.LockError(f"{alias}: the re-derived PRE lock differs from the cohort lock")
        targets = CO.post_case(self.root, self._roster, locked, self._soft_cavity(), missing_support=self.policy)
        self._case_cache[alias] = (locked, targets)
        while len(self._case_cache) > self._case_cache_size:
            self._case_cache.popitem(last=False)
        return locked, targets

    def _tr_alias(self, alias):
        self.lock_cohort()
        return self._pilot[alias]["tr_alias"] if alias in self._pilot else alias

    def reference(self, alias):
        """The evaluator's arrays of one case on its source frame (CPU)."""
        locked, targets = self._case(alias)
        geo = locked.geometry
        roi = None
        if alias in self._pilot:
            roi = {"start": list(self._pilot[alias]["start_zyx"]), "shape": list(self._pilot[alias]["shape_zyx"])}
        w_ok = targets.record["W"]["status"] == "OK"
        return {"pre": np.asarray(locked.pre_case.pre_image, np.float32),
                "post": np.asarray(targets.post_image, np.float32), "label": np.asarray(targets.target_ids, np.uint8),
                "valid": np.asarray(targets.valid, bool), "A": np.asarray(locked.pre_case.pre_foreground, bool),
                "unknown": np.asarray(locked.pre_case.pre_foreground, bool) & ~np.asarray(targets.valid, bool),
                "affine": np.asarray(locked.pre_case.frame_affine, float),
                "F": np.asarray(geo.arrays["F"], bool), "alpha": np.asarray(geo.arrays["alpha"], np.float32),
                "W": np.asarray(targets.w, bool) if w_ok else None, "K0": np.asarray(geo.arrays["K0"], bool),
                "K1s": np.asarray(geo.arrays["K1s"], bool), "K_obs": np.asarray(targets.k_obs, bool),
                "level": dict(geo.level), "spacing": (1.0, 1.0, 1.0), "roi": roi, "positive": bool(targets.h_obs),
                "status": targets.status, "tr_alias": self._tr_alias(alias)}

    # ----------------------------------------------------------------------------------------- weights ----
    def _fetch(self):
        if self._sources is None:
            sources = WT.fetch_sources(self.cache_dir)
            sources["clip"] = self._fetch_clip()
            if any(rec.get("transient") for rec in sources.values()):
                return sources  # not kept: the next call downloads again
            self._sources = sources
        return self._sources

    def _fetch_clip(self):
        """SD 1.5 tokenizer and CLIP text encoder files at the pinned revision (hashes and licence)."""
        from huggingface_hub import hf_hub_download

        try:
            licence, _ = WT._licence(WT.SD_REPO, WT.SD_REVISION)
            files, paths = {}, {}
            for name in CLIP_FILES:
                p = WT.with_retry(lambda name=name: hf_hub_download(WT.SD_REPO, name, revision=WT.SD_REVISION,
                                                                    token=False, cache_dir=self.cache_dir / "hub"))
                files[name], paths[name] = WT.file_sha256(p), str(p)
            rec = WT.source_record(role="clip_text_sd15", repo=WT.SD_REPO, revision=WT.SD_REVISION, files=files,
                                   licence=licence, status="frozen SD 1.5 CLIP text encoder and tokenizer")
            rec["paths"] = paths
            if rec["blocked"]:
                rec["reason"] = "missing licence or source"
        except Exception as error:  # noqa: BLE001 - recorded; a transient one stops the session in the runner
            rec = WT.failed_source("clip_text_sd15", WT.SD_REPO, WT.SD_REVISION, error)
        return rec

    def _counts(self):
        with torch.device("meta"):
            u14, u4, vae = UNet3D(14), UNet3D(4), AutoencoderKL3D()  # full size: compared with the spec

        def count(module):
            return int(sum(p.numel() for p in module.parameters()))

        jca = int(sum(p.numel() for n, p in u14.named_parameters() if ".attn3." in n))
        return {"unet_14": count(u14), "unet_4": count(u4), "jca": jca, "vae": count(vae)}

    def _unet(self, in_channels, mode, state):
        """A UNet3D on the device with ``state`` loaded strictly (meta build, then ``to_empty``: no random init)."""
        m = self.cfg["model"]
        with torch.device("meta"):
            model = UNet3D(int(in_channels), jca_mode=mode, query_chunk=m.get("query_chunk"),
                           checkpointing=bool(m.get("checkpointing", False)), **self.unet_kwargs)
        model = model.to_empty(device=self.device)
        WT.load_strict(model, state)
        return model

    def _struct_inputs(self, in_channels):
        rows = rng.normal((2, int(in_channels), *STRUCT_LATENT), "struct", "rows", int(in_channels))
        context = rng.normal((2, COND.TOKENS, self.context_dim), "struct", "context")
        t = torch.full((2,), STRUCT_T, dtype=torch.int64)
        return rows, t, context

    def _structural(self, model, in_channels):
        rows, t, context = self._struct_inputs(in_channels)
        model.eval()
        return TR.cross_stream_gradient(model, rows.to(self.device), t.to(self.device), context.to(self.device))

    @torch.no_grad()
    def _stem_invariance(self, model):
        rows, t, context = self._struct_inputs(14)
        zero = rows.clone()
        zero[:, WT.NOISY_CHANNELS:] = 0
        model.eval()
        a = model(rows.to(self.device), t.to(self.device), context.to(self.device)).float()
        b = model(zero.to(self.device), t.to(self.device), context.to(self.device)).float()
        return float((a - b).abs().max())

    def load_weights(self):
        """Sources, licences, the 2D -> 3D transfer, strict loads, counts, init hashes, stem zeros, JCA sites and
        the structural cross-row gradients; the VAE is built and frozen here (shared by every phase)."""
        if self._weights is not None:
            return self._weights
        src = self._fetch()
        transient = sorted(name for name, rec in src.items() if rec.get("transient"))
        if transient:  # a later session may succeed: nothing is built, kept or locked
            return {"transient_sources": {name: src[name].get("reason") for name in transient}}
        arms_cfg = self.cfg["arms"]
        arms = list(self.cfg["arms_to_train"])
        measurements = {}
        blocked = {name: rec.get("reason") or rec.get("blocked") for name, rec in src.items() if rec.get("blocked")}
        record = {"sources": {name: _source_lock(rec) for name, rec in src.items()},
                  "msf_sha256": None, "msf_counts": None, "parameters": self._counts(), "arms": {},
                  "measurements": measurements, "pipeline": PIPELINE_VERSION}
        if src["unet"].get("revision"):
            measurements["msf_repo_revision_at_download"] = {"value": src["unet"]["revision"], "tolerance": None}
        if "unet" not in blocked:
            author = WT.load_author_checkpoint(src["unet"]["path"], expected_sha256=self.cfg["models"]["msf_sha256"])
            counts = WT.count_report(author)
            record["msf_sha256"] = src["unet"]["files"][WT.MSF_FILE]
            record["msf_counts"] = {"tensors": counts["tensors"], "jca_tensors": counts["attn3_tensors"],
                                    "parameters": counts["parameters"]}
            for ch in sorted({int(arms_cfg[a]["in_channels"]) for a in arms}):
                self._init[ch] = _cpu_state(WT.transfer_unet(author, ch, **self.unet_kwargs), copy=False)
            del author
        if "vae" not in blocked:
            scale, scale_source = WT.vae_scaling(src["vae"]["config"])
            if abs(scale - float(self.cfg["models"]["scaling_factor"])) > 0:
                blocked["vae"] = (f"VAE scaling factor {scale} ({scale_source}) differs from the frozen "
                                  f"{self.cfg['models']['scaling_factor']}")
            else:
                state2d, _ = WT.vae2d_state_from_pretrained(src["vae"]["vae_dir"])
                state3d = WT.transfer_vae(state2d, **self.vae_kwargs)
                del state2d
                m = self.cfg["model"]
                with torch.device("meta"):
                    vae = AutoencoderKL3D(scaling_factor=scale, chunk_voxels=m.get("vae_chunk_voxels"),
                                          query_chunk=m.get("query_chunk"), **self.vae_kwargs)
                vae = vae.to_empty(device=self.device)
                WT.load_strict(vae, state3d)
                self._vae, self._scaling = vae.freeze(), float(scale)
                record["sources"]["vae"]["state_sha256_3d"] = WT.state_sha256(vae.state_dict())
                del state3d
        for arm in arms:
            a = arms_cfg[arm]
            reason = "; ".join(f"{k}: {v}" for k, v in sorted(blocked.items()))
            if reason or int(a["in_channels"]) not in self._init:
                record["arms"][arm] = {"status": WT.BLOCKED_WEIGHTS, "reason": reason or "no initial state",
                                       "init_sha256": None, "stem_zero": None, "jca_sites": None,
                                       "cross_gradient": None}
                continue
            record["arms"][arm] = {"status": "OK", "reason": None, "in_channels": int(a["in_channels"]),
                                   "jca_mode": a["jca_mode"],
                                   "init_sha256": WT.state_sha256(self._init[int(a["in_channels"])])}
        for ch in sorted(self._init):
            users = [arm for arm in arms if record["arms"][arm]["status"] == "OK"
                     and int(arms_cfg[arm]["in_channels"]) == ch]
            if not users:
                continue
            model = self._unet(ch, "joint", self._init[ch])
            stem = WT.stem_zero_check(model, ch)
            sites = [name for name, _ in model.jca_sites()]
            if ch > WT.NOISY_CHANNELS:
                measurements["stem_condition_invariance_max_abs"] = {"value": self._stem_invariance(model),
                                                                     "tolerance": STEM_TOLERANCE}
            for arm in users:
                model.jca_mode = arms_cfg[arm]["jca_mode"]
                record["arms"][arm].update(stem_zero=bool(stem["ok"]) if ch > WT.NOISY_CHANNELS else None,
                                           stem_report=stem, jca_sites=sites,
                                           cross_gradient=self._structural(model, ch))
            del model
            _free_gpu()
        self._weights = record
        return record

    def use_vae(self, vae, scaling):
        """EXP-2026-030 (additive): the frozen 3D VAE the codec round trips (``image_round_trip``,
        ``label_round_trip``, ``pre_round_trip``, ``_round_trip``) use from now on, instead of the one
        ``load_weights`` builds; ``None`` clears it. Refuses anything but an ``AutoencoderKL3D`` in eval mode with no
        parameter requiring a gradient. Returns ``self``."""
        if vae is None:
            self._vae, self._scaling = None, None
            return self
        if not isinstance(vae, AutoencoderKL3D):
            raise TypeError(f"use_vae needs an AutoencoderKL3D, got {type(vae).__name__}")
        if vae.training or any(p.requires_grad for p in vae.parameters()):
            raise ValueError("use_vae needs a frozen VAE (eval mode, no parameter requiring a gradient)")
        self._vae, self._scaling = vae, float(scaling)
        return self

    def _need_vae(self):
        if self._vae is None:
            self.load_weights()
        if self._vae is None:
            raise RuntimeError("The VAE is BLOCKED_WEIGHTS on this session")
        return self._vae

    # ------------------------------------------------------------------------------------------- codec ----
    def format_round_trip(self, codec, alias):
        locked, targets = self._case(alias)
        out = CODEC.format_round_trip(targets.post_image, targets.target_ids, locked.geometry.frame, codec)
        return {"ids_equal": out["ids_identical"], "image_max_error": out["image_max_error_covered"],
                "detail": out}

    def _posterior(self, mean, logvar, mode, *names):
        if mode == "mean":
            return mean
        seed = int(mode[1:])
        xi = rng.normal(tuple(mean.shape), "codec_posterior", *names, seed)
        return mean + torch.exp(0.5 * logvar) * xi

    @torch.no_grad()
    def _round_trip(self, x, mode, *names):
        vae = self._need_vae()
        mean, logvar = SA.encode_moments(vae=vae, x=x, device=self.device)
        z = self._posterior(mean, logvar, mode, *names)
        raw = vae.decode(z.unsqueeze(0).to(self.device).float())
        if not torch.isfinite(raw).all():
            raise FloatingPointError(f"{'/'.join(map(str, names))}: non-finite decoder output")
        return raw[0].float().cpu().numpy(), (mean, logvar)

    def image_round_trip(self, mode, alias):
        locked, targets = self._case(alias)
        frame = locked.geometry.frame
        x = CODEC.encode_image(frame.to_model(np.asarray(targets.post_image, np.float32), np.float32(0)))
        raw, moments = self._round_trip(x, mode, self._tr_alias(alias), "image")
        decoded = CODEC.decode_image(raw)
        return {"image": frame.to_source(decoded["t1ce"], np.float32(0)),
                "clip_fraction": decoded["out_of_range_fraction"], "moments": moments}

    def label_round_trip(self, codec, mode, alias):
        locked, targets = self._case(alias)
        frame = locked.geometry.frame
        x = CODEC.encode_label(frame.to_model(np.asarray(targets.target_ids, np.uint8), 0), codec)
        raw, moments = self._round_trip(x, mode, self._tr_alias(alias), "label", codec)
        clip = float(((raw < -1.0) | (raw > 1.0)).mean())
        ids = CODEC.decode_label(raw, codec)
        return {"ids": frame.to_source(np.asarray(ids, np.uint8), 0), "clip_fraction": clip, "moments": moments}

    def pre_round_trip(self, alias):
        locked, _ = self._case(alias)
        frame = locked.geometry.frame
        x = CODEC.encode_image(frame.to_model(np.asarray(locked.pre_case.pre_image, np.float32), np.float32(0)))
        raw, _ = self._round_trip(x, "mean", self._tr_alias(alias), "pre")
        return {"image": frame.to_source(CODEC.decode_image(raw)["t1ce"], np.float32(0))}

    # ----------------------------------------------------------------------------------------- profile ----
    def _shapes(self):
        self.lock_cohort()
        shapes = sorted({tuple(s) for s in self._frames.values()}, key=lambda s: (int(np.prod(s)), s))
        return {"smallest": shapes[0], "largest": shapes[-1]}

    def profile(self, arms):
        """Memory and time of THIS device on the smallest and largest locked frames: VAE encode and decode, one full
        update (two pairs, forward, backward, AdamW) of the first arm, one CFG UNet step (x steps = DDIM estimate).
        The model is rebuilt from the shared start afterwards (``start_arm``); an out-of-memory error propagates."""
        arms = list(arms)
        record = {"arm": arms[0], "arms": arms, "device": self.device_record(), "shapes": {}}
        for name, shape in self._shapes().items():
            record["shapes"][name] = self._profile_shape(arms[0], shape)
        plan_updates = int(self.cfg["training"]["updates"])
        largest = record["shapes"]["largest"]["estimates"]
        record["estimates_unmeasured_extrapolation"] = {
            "training_hours_all_arms": round(len(arms) * plan_updates * largest["update_seconds"] / 3600, 2),
            "note": "an upper bound from the largest frame (P1 and N1 run at their own frames); sampling time per "
                    "sample is in each shape row",
            "resume_checkpoint_gb": self.cfg["estimates_unmeasured"]["resume_checkpoint_gb"],
            "final_weights_gb": self.cfg["estimates_unmeasured"]["final_weights_gb"]}
        return record

    def _profile_shape(self, arm, shape):
        vae = self._need_vae()
        latent = [s // 8 for s in shape]
        row = {"model_shape_zyx": list(shape), "latent_shape_zyx": latent}
        x = rng.normal((1, 3, *shape), "profile", "x").clamp(-1, 1).to(self.device)
        row["vae_encode"] = self._measure(vae.encode_moments, x)
        del x
        z = rng.normal((1, 4, *latent), "profile", "z").to(self.device)
        row["vae_decode"] = self._measure(vae.decode, z)
        del z
        _free_gpu()
        self.start_arm(arm)
        conditioned = int(self.cfg["arms"][arm]["in_channels"]) > WT.NOISY_CHANNELS
        case = TR.TrainCase(alias="PROFILE", image_mean=rng.normal((4, *latent), "profile", "im"),
                            image_logvar=torch.full((4, *latent), -4.0),
                            label_mean=rng.normal((4, *latent), "profile", "lm"),
                            label_logvar=torch.full((4, *latent), -4.0),
                            condition=rng.normal((10, *latent), "profile", "c") if conditioned else None, h=1)
        contexts = self._profile_contexts()
        row["train_update"] = self._measure(self._profile_update, case, contexts)
        row["cfg_step"] = self._measure(self._profile_cfg_step, case, contexts)
        self.release(arm)
        row["estimates"] = {"sample_seconds": 50 * row["cfg_step"]["seconds"] + 2 * row["vae_decode"]["seconds"],
                            "update_seconds": row["train_update"]["seconds"]}
        return row

    def _profile_update(self, case, contexts):
        return TR.train_arm(model=self._model, optimizer=self._optimizer, plan={"order": ["A", "B"], "updates": 1},
                            cases={"A": case, "B": case}, contexts=contexts, schedule=self.schedule,
                            scaling=self._scaling, start_update=0, stop_update=1, device=self.device,
                            seed=int(self.cfg["training"]["seed"]), autocast_dtype=self._autocast("training"),
                            say=lambda *_: None, synchronize=self._sync)

    @torch.no_grad()
    def _profile_cfg_step(self, case, contexts):
        self._model.eval()
        latent = tuple(case.image_mean.shape[1:])
        rows = TR.rows_of(torch.zeros(2, 4, *latent), torch.zeros(2, 4, *latent), case.condition).to(self.device)
        ctx = torch.stack([contexts[("image", 1)], contexts["empty"], contexts[("label", 1)],
                           contexts["empty"]]).to(self.device)
        tt = torch.full((4,), 981, dtype=torch.int64, device=self.device)
        dtype = self._autocast("sampling")
        if dtype is None:
            return self._model(rows, tt, ctx)
        with torch.autocast(device_type="cuda", dtype=dtype):
            return self._model(rows, tt, ctx)

    def _profile_contexts(self):
        if self._cache is not None:
            return self._contexts()
        e = rng.normal((COND.TOKENS, self.context_dim), "profile", "ctx")
        return {("image", 0): e, ("image", 1): e, ("label", 0): e, ("label", 1): e, "empty": e}

    def _measure(self, function, *args):
        cuda = self.device.type == "cuda"
        self._sync()
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        out = function(*args)
        self._sync()
        seconds = time.perf_counter() - started
        del out
        return {"seconds": round(seconds, 3),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(self.device)) if cuda else None,
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(self.device)) if cuda else None}

    # ------------------------------------------------------------------------------------------- cache ----
    def _clip_models(self):
        if self._clip is None:
            from transformers import CLIPTextModel, CLIPTokenizer

            src = self._fetch()["clip"]
            if src.get("blocked"):
                raise RuntimeError(f"CLIP is BLOCKED_WEIGHTS: {src.get('reason')}")
            kw = {"revision": WT.SD_REVISION, "cache_dir": self.cache_dir / "hub"}
            tokenizer = CLIPTokenizer.from_pretrained(WT.SD_REPO, subfolder="tokenizer", **kw)
            encoder = CLIPTextModel.from_pretrained(WT.SD_REPO, subfolder="text_encoder", use_safetensors=True, **kw)
            self._clip = (tokenizer, encoder.to(self.device).eval().requires_grad_(False))
        return self._clip

    @torch.no_grad()
    def _embed(self, texts):
        tokenizer, encoder = self._clip_models()
        ids = tokenizer(list(texts), padding="max_length", max_length=COND.TOKENS, truncation=True,
                        return_tensors="pt").input_ids.to(self.device)
        return encoder(ids)[0].float().cpu()

    def _encode_mean(self, x):
        mean, logvar = SA.encode_moments(vae=self._need_vae(), x=x, device=self.device)
        return mean, logvar

    def _other_case(self, tr_alias, shape):
        """The first other TRAIN alias (sorted) with the same model shape, for the zPRE swap (card §8.4), or None."""
        for alias in sorted(self._frames):
            if alias != tr_alias and tuple(self._frames[alias]) == tuple(shape):
                return alias
        return None

    def build_cache(self, arms):
        """Moments of the POST targets (per codec), zPRE and the conditions of every path, CLIP embeddings."""
        self.lock_cohort()
        arms = list(arms)
        codecs = sorted({self.cfg["arms"][a]["codec"] for a in arms})
        if self._scaling is None:
            self.load_weights()
        s = self._scaling
        tensors, record = {}, {"scaling_factor": s, "codecs": codecs, "cases": {}, "pre_scenario": {},
                               "shortcut": {}, "contexts": {}, "pipeline": PIPELINE_VERSION}
        tokenizer, _ = self._clip_models()
        record["tokens"] = COND.check_tokens(tokenizer, name=f"{WT.SD_REPO}@{WT.SD_REVISION}/tokenizer")
        for h in (0, 1):
            image_text, label_text = COND.prompts(h)
            e = self._embed([image_text, label_text])
            tensors[f"ctx/image/h{h}"], tensors[f"ctx/label/h{h}"] = e[0], e[1]
        tensors["ctx/empty"] = self._embed([""])[0]
        sampling = self.cfg["sampling"]
        for name in self.cfg["training"]["order"]:
            locked, targets = self._case(name)
            tr = self._pilot[name]["tr_alias"]
            inputs = COND.observed_inputs(COND.CaseRefs(locked.pre_case, locked.geometry, targets))
            im, il = self._encode_mean(CODEC.encode_image(inputs["target_image"]))
            tensors[f"train/{name}/image_mean"], tensors[f"train/{name}/image_logvar"] = im, il
            for codec in codecs:
                lm, ll = self._encode_mean(CODEC.encode_label(inputs["target_ids"], codec))
                tensors[f"train/{name}/label_mean/{codec}"], tensors[f"train/{name}/label_logvar/{codec}"] = lm, ll
            z_pre = s * self._encode_mean(CODEC.encode_image(inputs["pre_image"]))[0]
            c = COND.condition_stack(z_pre, torch.as_tensor(inputs["maps"]))
            tensors[f"cond/{name}/observed"] = c
            key = COND.noise_key(locked.pre_case, locked.geometry.frame)
            record["cases"][name] = {"tr_alias": tr, "h_obs": int(inputs["h"]), "latent_shape": inputs["latent_shape"],
                                     "noise_key": key, "hashes": inputs["hashes"], "cache_key": inputs["cache_key"],
                                     "maps_record": inputs["maps_record"], "path": inputs["path"],
                                     "oracle": bool(inputs["oracle"]), "z_pre_sha256": rng.tensor_sha256(z_pre)}
            del inputs
            # PRE-only path: a fresh PreCase from the PRE keys, no target of the case in this block
            pre_only = CO.pre_case(self.root, self._roster, tr, frame_params=self.frame_params)
            if pre_only.geometry.lock_sha256 != self._locks[tr]:
                raise CO.LockError(f"{name}: the PRE-only re-read differs from the lock")
            z_pre_only = None
            ps = sampling["pre_scenario"]
            for frame_name in ps["frames"]:
                for h in ps["h"]:
                    key_ps = f"{frame_name}/h{int(h)}"
                    try:
                        pin = COND.pre_scenario_inputs(pre_only.pre_case, pre_only.geometry, pre_only.geometry.frame,
                                                       Scenario(frame_name, int(h)))
                    except ValueError as error:
                        record["pre_scenario"].setdefault(name, {})[key_ps] = {"status": "NA", "reason": str(error)}
                        continue
                    if z_pre_only is None:
                        z_pre_only = s * self._encode_mean(CODEC.encode_image(pin["pre_image"]))[0]
                        record["cases"][name]["z_pre_sha256_pre_only_path"] = rng.tensor_sha256(z_pre_only)
                    tensors[f"cond/{name}/pre_scenario/{key_ps}"] = COND.condition_stack(
                        z_pre_only, torch.as_tensor(pin["maps"]))
                    record["pre_scenario"].setdefault(name, {})[key_ps] = {
                        "status": "OK", "path": "pre_scenario", "post_accessed": False, "hashes": pin["hashes"],
                        "cache_key": pin["cache_key"], "scenario": pin["scenario"],
                        "k_sha256": pin["hashes"]["K_1mm"], "k_pooled_sha256": pin["hashes"]["K_pooled"]}
            # shortcut interventions (card §8.4): same K, F, alpha, h and seed
            short = {"zpre_zero": c.clone(), "mpre_dropped": c.clone()}
            short["zpre_zero"][:4] = 0
            short["mpre_dropped"][4:7] = 0
            shape = tuple(self._frames[tr])
            other = self._other_case(tr, shape)
            if other is None:
                record["shortcut"][name] = {"zpre_other_case": {"status": "NA", "reason": "no TRAIN case with the "
                                                                f"same model shape {list(shape)}"}}
            else:
                other_case = CO.pre_case(self.root, self._roster, other, frame_params=self.frame_params)
                frame_o = other_case.geometry.frame
                x_o = CODEC.encode_image(frame_o.to_model(np.asarray(other_case.pre_case.pre_image, np.float32),
                                                          np.float32(0)))
                swapped = c.clone()
                swapped[:4] = s * self._encode_mean(x_o)[0]
                short["zpre_other_case"] = swapped
                record["shortcut"][name] = {"zpre_other_case": {"status": "OK", "other_alias": other,
                                                                "note": "diagnostic only (out of distribution)"}}
                del other_case
            for key_s, value in short.items():
                tensors[f"cond/{name}/shortcut/{key_s}"] = value
            del pre_only
        tensors = {k: v.detach().to("cpu", torch.float32).contiguous() for k, v in tensors.items()}
        record["tensor_sha256"] = {k: rng.tensor_sha256(v) for k, v in sorted(tensors.items())}
        self._cache = (tensors, record)
        self._release_clip()
        return {"tensors": tensors, "record": record}

    def _release_clip(self):
        if self._clip is not None:
            self._clip = (self._clip[0], self._clip[1].to("cpu"))
            _free_gpu()

    def restore_cache(self, tensors, record):
        want = record["tensor_sha256"]
        if set(want) != set(tensors):
            raise ValueError("The cache tensors differ from the cache record's names")
        bad = [k for k in want if rng.tensor_sha256(tensors[k]) != want[k]]
        if bad:
            raise ValueError(f"Cache tensors differ from their recorded SHA-256: {bad[:5]}")
        self._cache = (dict(tensors), record)

    def _need_cache(self):
        if self._cache is None:
            raise RuntimeError("The cache is not built or restored (phase C)")
        return self._cache

    def _contexts(self):
        tensors, _ = self._need_cache()
        return {("image", 0): tensors["ctx/image/h0"], ("image", 1): tensors["ctx/image/h1"],
                ("label", 0): tensors["ctx/label/h0"], ("label", 1): tensors["ctx/label/h1"],
                "empty": tensors["ctx/empty"]}

    # -------------------------------------------------------------------------------------------- arms ----
    def _arm_model(self, arm, state):
        if self._arm is not None:
            self.release(self._arm)
        a = self.cfg["arms"][arm]
        self._model = self._unet(int(a["in_channels"]), a["jca_mode"], state)
        self._arm = arm
        return self._model

    def start_arm(self, arm):
        if not self._init:
            self.load_weights()
        model = self._arm_model(arm, self._init[int(self.cfg["arms"][arm]["in_channels"])])
        self._optimizer = TR.make_optimizer(model, self.cfg["training"]["optimizer"])
        return self.state_sha256(arm)

    def resume_arm(self, arm, payload):
        model = self._arm_model(arm, payload["model"])
        self._optimizer = TR.make_optimizer(model, self.cfg["training"]["optimizer"])
        self._optimizer.load_state_dict(payload["optimizer"])
        return self.state_sha256(arm)

    def load_final(self, arm, payload):
        self._arm_model(arm, payload["model"]).eval()
        self._optimizer = None
        return self.state_sha256(arm)

    def _check_arm(self, arm):
        if self._arm != arm or self._model is None:
            raise RuntimeError(f"{arm} is not the arm on the device ({self._arm})")

    def state_sha256(self, arm):
        self._check_arm(arm)
        return WT.state_sha256(self._model.state_dict())

    def snapshot(self, arm, *, optimizer=True):
        """The live model (and, for a resume checkpoint, optimizer) state: references, not copies. The runner saves
        it at once (torch.save moves one storage at a time to the CPU), so no full CPU copy (~24 GB) is made."""
        self._check_arm(arm)
        return {"model": OrderedDict((k, v.detach()) for k, v in self._model.state_dict().items()),
                "optimizer": self._optimizer.state_dict() if optimizer and self._optimizer is not None else None}

    def structural_check(self, arm):
        self._check_arm(arm)
        return self._structural(self._model, int(self.cfg["arms"][arm]["in_channels"]))

    def release(self, arm):
        if self._arm == arm or arm is None:
            self._model = self._optimizer = None
            self._arm = None
            _free_gpu()

    def _train_cases(self, arm):
        tensors, record = self._need_cache()
        a = self.cfg["arms"][arm]
        codec = a["codec"]
        out = {}
        for name in self.cfg["training"]["order"]:
            out[name] = TR.TrainCase(alias=name, image_mean=tensors[f"train/{name}/image_mean"],
                                     image_logvar=tensors[f"train/{name}/image_logvar"],
                                     label_mean=tensors[f"train/{name}/label_mean/{codec}"],
                                     label_logvar=tensors[f"train/{name}/label_logvar/{codec}"],
                                     condition=tensors[f"cond/{name}/observed"] if a["conditioned"] else None,
                                     h=int(record["cases"][name]["h_obs"]))
        return out

    def train(self, arm, start_update, stop_update, checkpoint):
        self._check_arm(arm)
        if self._optimizer is None:
            raise RuntimeError(f"{arm} has no optimizer (start_arm or resume_arm first)")
        t = self.cfg["training"]
        return TR.train_arm(model=self._model, optimizer=self._optimizer,
                            plan={"order": list(t["order"]), "updates": int(t["updates"])},
                            cases=self._train_cases(arm), contexts=self._contexts(), schedule=self.schedule,
                            scaling=self._scaling, start_update=int(start_update), stop_update=int(stop_update),
                            device=self.device, seed=int(t["seed"]), autocast_dtype=self._autocast("training"),
                            checkpoint=checkpoint, say=self.say, synchronize=self._sync)

    # ------------------------------------------------------------------------------------------ sample ----
    def _noise(self, key, seeds, latent_shape):
        streams = COND.noise_streams(key, int(seeds[0]), int(seeds[1]))
        shape = (1, 4, *(int(v) for v in latent_shape))
        return rng.normal(shape, *streams["image"]), rng.normal(shape, *streams["label"])

    def sample(self, spec):
        """One planned pair (``run.build_plan``) with the loaded final weights of ``spec["arm"]``."""
        arm = spec["arm"]
        self._check_arm(arm)
        tensors, record = self._need_cache()
        a = self.cfg["arms"][arm]
        path, kind, name = spec["path"], spec["kind"], spec["alias"]
        info = {"path": path, "kind": kind, "post_accessed": None}
        if path == "text_reference":
            latent, condition, h = list(TEXT_LATENT), None, int(spec["h"])
            key = {"version": COND.NOISE_VERSION, "alias": "TEXT", "latent_shape": [4, *latent]}
            frame = None
        else:
            case = record["cases"][name]
            latent, key = case["latent_shape"][1:], case["noise_key"]
            frame = self._pilot[name]["locked"].geometry.frame
            if path == "pre_scenario":
                entry = record["pre_scenario"].get(name, {}).get(f"{spec['frame']}/h{int(spec['h'])}")
                if entry is None or entry["status"] != "OK":
                    return {"status": "NA", "reason": (entry or {}).get("reason", "scenario not in the cache")}
                condition = tensors[f"cond/{name}/pre_scenario/{spec['frame']}/h{int(spec['h'])}"]
                h = int(spec["h"])
                info.update(post_accessed=False, k_sha256=entry["k_sha256"], k_pooled_sha256=entry["k_pooled_sha256"],
                            scenario=entry["scenario"], cache_key=entry["cache_key"])
            elif kind == "shortcut":
                status = record["shortcut"].get(name, {}).get(spec["intervention"], {"status": "OK"})
                if status["status"] != "OK":
                    return {"status": "NA", "reason": status["reason"]}
                condition = tensors[f"cond/{name}/shortcut/{spec['intervention']}"]
                h = int(case["h_obs"])
                info.update(intervention=spec["intervention"], oracle=True, other_alias=status.get("other_alias"))
            else:
                condition = tensors[f"cond/{name}/observed"]
                h = int(case["h_obs"]) if spec["h"] == "observed" else 1 - int(case["h_obs"])
                info.update(oracle=True, h_obs=int(case["h_obs"]), h_used=h)
            if not a["conditioned"]:
                condition = None
        noise = self._noise(key, spec["seeds"], latent)
        out = SA.generate(model=self._model, schedule=self.schedule, alias=name, latent_shape=latent,
                          condition=condition, contexts=self._contexts(), h=h, seeds=spec["seeds"],
                          device=self.device, cfg_scale=float(spec["cfg_scale"]), steps=int(spec["steps"]),
                          record_steps=tuple(spec["record_steps"]), autocast_dtype=self._autocast("sampling"),
                          noise=noise)
        with torch.no_grad():
            image_raw, label_raw = SA.decode_pair(vae=self._need_vae(), z_image=out["z_image"],
                                                  z_label=out["z_label"], device=self.device, scaling=self._scaling)
        image_raw, label_raw = image_raw.numpy(), label_raw.numpy()
        decoded = CODEC.decode_image(image_raw)
        ids = np.asarray(CODEC.decode_label(label_raw, spec["codec"]), np.uint8)
        image = decoded["t1ce"]
        if frame is not None:
            image, ids = frame.to_source(image, np.float32(0)), frame.to_source(ids, 0)
            image_raw, label_raw = frame.to_source(image_raw, np.float32(0)), frame.to_source(label_raw,
                                                                                               np.float32(0))
        rec = {**out["record"], **info, "h": h, "out_of_range_fraction": decoded["out_of_range_fraction"],
               "label_out_of_range_fraction": float(((label_raw < -1) | (label_raw > 1)).mean()),
               "noise_key_sha256": COND._json_sha256(key), "codec": spec["codec"],
               "synthetic": True, "id1_source": "weak (rule-derived W in training)"}
        return {"image": image, "ids": ids, "image_raw": image_raw, "label_raw": label_raw, "x0": out["x0"],
                "record": rec}
