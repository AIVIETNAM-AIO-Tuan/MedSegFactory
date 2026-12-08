"""Data contracts of EXP-2026-015 (card §5, §8-§10, §13): PRE-only generation inputs, POST target, latent fields.

CPU only, no model. Two objects keep the leakage boundary visible:

- ``GenerationInputs`` holds the PRE image, PRE labels, PRE support and the frame affine (through
  ``PreOnlyArrays``, which raises on any other key), the PRE-only 20-name scenario family, the fixed
  regions built from PRE, the constant empty prompt and nothing else. Generation needs nothing more.
- ``TargetBundle`` holds the registered POST image, its validity and the POST label; it is used to build
  the training target and the loss cells (V, O) and to score saved outputs, never as a generation input.

Arrays are ZYX on the 1 mm registered export frame; the affine maps XYZ voxel centres to RAS mm.
Latent fields live on the family slab ``family.zs`` and the family crop: ``[L, h, w]`` per slice,
``h = w = out_px / cell``. Three rasterizations of the same PRE-only edit permission F are used:
``E`` (any F pixel in the cell; the sampler's edit region), ``edit_fraction`` (area fraction of F in the
cell; the model's 12th input channel) and the frame F itself (composition). They are never swapped.
"""
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import generator_diagnosis_r2_regions as RR
from . import generator_diagnostics_regions as GR
from . import scaffold_conditioning as SC
from .representation import crop_forward
from .text3d_geometry import PRE_KEYS, build_family
from .text3d_scenarios import compile_scenario, standard_scenarios

VERSION = "prefill-translation-v1"
CONFIG = "configs/experiments/EXP-2026-015.json"
POST_KEYS = ("post_image", "post_support", "post_foreground", "label")
ARMS = ("A", "B", "C", "D")
ARM_TABLE = {"A": {"train_source": "Y_IN_O_ELSE_S", "condition": "P", "generate_source": "S"},
             "B": {"train_source": "S", "condition": "P", "generate_source": "S"},
             "C": {"train_source": "S", "condition": "S", "generate_source": "S"},
             "D": {"train_source": "S", "condition": "ZERO", "generate_source": "S"}}
LAYOUT = (("noisy", 4), ("condition", 4), ("pre_label_fractions", 3), ("edit_mask_fraction", 1))
CONTROL_KINDS = ("ZERO_EDIT_MASK", "SHIFT_F_RAS_X_PLUS_10MM")
TAGS = ("POST_ONLY_FOR_SUPERVISION", "ONE_PASS_TRANSLATION", "PRE_ONLY_GENERATION_INPUTS",
        "NOT_CLINICALLY_VALIDATED")
SPATIAL_FRAME = "registered_common/parent_export_frame"


# ---------------------------------------------------------------------------------------------- config ----

def load_config(repo_root="."):
    """The registered EXP-2026-015 config, validated against the card's frozen counts and constants."""
    cfg = json.loads((Path(repo_root) / CONFIG).read_text(encoding="utf-8"))
    validate_config(cfg)
    return cfg


def _t_critical(confidence, df):
    from scipy import stats

    return float(stats.t.ppf(1 - (1 - confidence) / 2, df))


def schedule_coefficients(objective):
    """float64 ``(alpha_bar, a, b)`` of the fixed timestep, recomputed from the scaled-linear beta schedule."""
    if objective["beta_schedule"] != "scaled_linear":
        raise ValueError("Only the parent's scaled_linear beta schedule is registered")
    steps = int(objective["train_timesteps"])
    betas = np.linspace(math.sqrt(objective["beta_start"]), math.sqrt(objective["beta_end"]), steps,
                        dtype=np.float64) ** 2
    alpha_bar = float(np.cumprod(1.0 - betas)[int(objective["timestep"])])
    return alpha_bar, math.sqrt(alpha_bar), math.sqrt(1.0 - alpha_bar)


def validate_config(cfg):
    """Refuse a config whose arms, inputs, budget, counts or constants differ from the card (§4-§15)."""
    problems = []
    check = lambda ok, text: ok or problems.append(text)
    check(cfg.get("version") == VERSION, f"version must be {VERSION}")
    arms = cfg.get("arms", {})
    check(tuple(arms.get("order", ())) == ARMS, "arm order must be A, B, C, D")
    check(all(arms.get(arm) == ARM_TABLE[arm] for arm in ARMS), "arm table differs from card §4")
    inputs = cfg.get("inputs", {})
    check(tuple(tuple(x) for x in inputs.get("layout", ())) == LAYOUT, "input layout differs from card §5")
    check(sum(n for _, n in LAYOUT) == 12 and inputs.get("edit_mask_column") == 11, "12 inputs, mask column 11")
    check(inputs.get("text") == "" and inputs.get("posterior") == "MEAN", "empty prompt and MEAN posterior")
    check(tuple(inputs.get("label_ids", ())) == (1, 2, 3), "PRE label IDs 1/2/3 as the parent")
    cohort = cfg.get("cohort", {})
    dev, pilots = list(cohort.get("dev", ())), list(cohort.get("pilots", ()))
    check(len(dev) == 6 and len(set(dev)) == 6, "six internal-dev cases")
    check(not set(dev) & set(pilots), "pilots are fit cases, never dev")
    check(cohort.get("fit_cases") == cohort.get("train_cases", 0) - len(dev) == 18, "18 fit = 24 - 6 dev")
    t, budget = cfg.get("training", {}), cfg.get("budget", {})
    check(budget.get("main_updates") == len(ARMS) * t.get("updates", 0) == 2000, "4 x 500 = 2000 updates")
    check(budget.get("hard_cap") == budget.get("main_updates", 0) + budget.get("smoke_updates_max", 0) == 2004,
          "hard cap 2004 = 2000 + 4 smoke updates")
    check(t.get("effective_batch") == 20 and t.get("effective_batch", 0) % max(t.get("microbatch", 1), 1) == 0,
          "effective batch 20, divisible by the microbatch")
    check(t.get("text_dropout") is False, "text dropout OFF")
    check(sorted(t.get("monitor_updates", ())) == [250, 500], "monitor at 250 and 500")
    g = cfg.get("generation", {})
    learned = (len(pilots) + len(dev)) * len(ARMS) * len(g.get("seeds", ()))
    controls = g.get("mask_controls", {})
    n_controls = len(controls.get("kinds", ())) * len(controls.get("cases", ()))
    check(learned == budget.get("learned_units") == 96, "96 learned units")
    check(n_controls == budget.get("mask_control_units") == 4, "4 mask controls")
    check(budget.get("neural_units") == learned + n_controls == 100, "100 neural units")
    check(tuple(controls.get("kinds", ())) == CONTROL_KINDS and controls.get("arm") == "C"
          and controls.get("seed") == 11 and list(controls.get("cases", ())) == pilots,
          "mask controls: arm C, the pilots, seed 11, zero / +10 mm RAS-right")
    check(list(controls.get("shift_ras_mm", ())) == [10.0, 0.0, 0.0], "mask shift +10 mm RAS +X")
    objective = cfg.get("objective", {})
    try:
        _, a, b = schedule_coefficients(objective)
        check(abs(a - objective["a_float64"]) < 1e-12 and abs(b - objective["b_float64"]) < 1e-12,
              "a/b differ from the beta schedule")
    except (KeyError, ValueError, TypeError) as error:
        problems.append(f"objective: {error}")
    check(objective.get("timestep") == 501, "fixed timestep 501")
    stats = cfg.get("statistics", {})
    check(stats.get("df") == len(dev) - 1, "df = n dev - 1")
    for key, confidence in (("t_critical_98333", 1 - .05 / 3), ("t_critical_95", .95)):
        check(abs(_t_critical(confidence, stats.get("df", 5)) - stats.get(key, 0.0)) < 1e-8, f"{key} differs")
    margins = cfg.get("decision", {}).get("log_margins", {})
    check(abs(math.log(0.90) - margins.get("q_input", 0.0)) < 1e-8
          and abs(math.log(1.05) - margins.get("noninferior", 0.0)) < 1e-8, "log margins differ")
    family = cfg.get("family", {})
    check(family.get("names") == 1 + 6 * len(family.get("magnitudes_mm", ())) + 1 == 20, "20 scenario names")
    check(family.get("placeholder_flag") == 0, "placeholder flag 0")
    if problems:
        raise ValueError("EXP-2026-015 config refused: " + "; ".join(problems))
    return cfg


def family_settings(cfg):
    """``build_family`` settings from the registered geometry (the parent's values, checked at P0)."""
    geometry = cfg["geometry"]
    return {"geometry": {key: geometry[key] for key in ("q", "margin_mm", "sdf_clip_mm", "ramp_mm", "halo_slices",
                                                        "max_clip_fraction", "crop_mm", "out_px", "cell")},
            "representation": {key: geometry[key] for key in ("crop_mm", "out_px", "cell")},
            "source": {"level_f": geometry["level_f"]}}


def check_parent_geometry(cfg, parent_cfg):
    """The registered geometry/family seeds must equal the parent I12 values (card §9)."""
    parent_geometry, geometry = parent_cfg["geometry"], cfg["geometry"]
    differ = sorted(key for key in parent_geometry if geometry.get(key) != parent_geometry[key])
    if parent_cfg["source"]["level_f"] != geometry["level_f"]:
        differ.append("level_f")
    g, family = parent_cfg["generation"], cfg["family"]
    if list(g["initial_family_magnitudes_mm"]) != list(family["magnitudes_mm"]):
        differ.append("magnitudes_mm")
    if int(g["seed"]) != int(family["image_noise_seed"]):
        differ.append("image_noise_seed")
    if differ:
        raise ValueError("EXP-2026-015 geometry differs from the parent I12: " + ", ".join(differ))
    return {"geometry": "EQUAL_TO_PARENT", "keys": sorted(parent_geometry) + ["level_f"]}


# ------------------------------------------------------------------------------------------ scenarios ----

GEOMETRY_FIELDS = ("delta_RAS_mm", "q", "margin_mm", "frame", "direction_RAS_unit", "magnitude_mm", "geometry_seed",
                   "compiler_version")


def scenario_commands(cfg, flag=None, *, geometry_only=True):
    """zero + 18 RAS shifts + ``requested`` (0, 0, +10) mm; the flag is a placeholder never read by the builder.

    The parent compiled ``requested`` from a per-case text that also carried the observed rET flag; here it
    is compiled from the same schema (direction S, 10 mm) with the fixed placeholder, so no observed flag or
    prompt enters the geometry (card §9). ``geometry_only`` (the generation path) keeps the geometry fields
    and drops the placeholder flag and the parser's canonical prompts, so no rET statement travels with the
    inputs; ``flag_invariance`` passes the full commands to show the builder ignores the flag.
    """
    family = cfg["family"]
    flag = family["placeholder_flag"] if flag is None else int(flag)
    seeds = {"geometry_seed": family["geometry_seed"], "image_noise_seed": family["image_noise_seed"]}
    commands = standard_scenarios(family["magnitudes_mm"], ret_flag=flag, **seeds)
    requested = compile_scenario("", schema={"direction": "S", "magnitude_mm": 10.0, "ret_flag": flag}, **seeds)
    if not np.allclose(requested["delta_RAS_mm"], family["requested_delta_ras_mm"], rtol=0, atol=1e-12):
        raise ValueError("The requested scenario is not the registered (0, 0, +10) mm translation")
    commands[family["requested_name"]] = requested
    if len(commands) != family["names"]:
        raise ValueError(f"Scenario family has {len(commands)} names, not {family['names']}")
    if geometry_only:
        commands = {name: {key: command[key] for key in GEOMETRY_FIELDS if key in command}
                    for name, command in commands.items()}
    return commands


# ------------------------------------------------------------------------------------------ PRE-only ----

class PreOnlyArrays(Mapping):
    """The PRE image, PRE labels, PRE support and the frame affine of one export; any other key raises.

    Iteration lists only the PRE keys, so a builder that enumerates the mapping cannot reach POST data.
    """

    def __init__(self, arrays):
        self._data = {key: np.array(arrays[key], copy=True) for key in PRE_KEYS}
        for value in self._data.values():
            value.setflags(write=False)

    def __getitem__(self, key):
        if key not in PRE_KEYS:
            raise PermissionError(f"PRE-only generation input: {key!r} is not readable here")
        return self._data[key]

    def __iter__(self):
        return iter(PRE_KEYS)

    def __len__(self):
        return len(PRE_KEYS)


def _check_frame(affine, alias):
    affine = np.asarray(affine, float)
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[:3, :3], np.diag(np.diag(affine[:3, :3])), atol=1e-7)
            or (np.diag(affine[:3, :3]) <= 0).any()):
        raise ValueError(f"{alias}: source does not share the axis-aligned registered RAS frame")
    return affine


def _load(path, alias, expected_sha256, keys):
    from .text3d_gpu_launch import _sha

    path = Path(path)
    if not path.is_file() or (expected_sha256 is not None and _sha(path) != expected_sha256):
        raise ValueError(f"{alias}: TRAIN source is missing or differs from the parent identity")
    try:
        with np.load(path, allow_pickle=False) as archive:
            return {key: archive[key].copy() for key in keys}
    except (OSError, KeyError, ValueError) as error:
        raise ValueError(f"{alias}: TRAIN source could not be read ({type(error).__name__})") from None


def load_pre(path, alias, expected_sha256):
    """The PRE fields of one hash-checked export (messages name the alias only, never the file)."""
    arrays = _load(path, alias, expected_sha256, PRE_KEYS)
    _check_frame(arrays["frame_affine"], alias)
    if not np.isfinite(arrays["pre_image"]).all():
        raise ValueError(f"{alias}: non-finite PRE image")
    return PreOnlyArrays(arrays)


@dataclass
class GenerationInputs:
    """Everything a generation unit may read (card §9): PRE fields, PRE-only geometry, empty text, provenance."""
    alias: str
    pre: PreOnlyArrays
    family: object
    regions: dict
    region_record: dict
    fill_record: dict
    commands: dict
    text: str = ""
    provenance: str = "PRE_ONLY"
    levels_z: list = field(default_factory=list)
    centres: list = field(default_factory=list)

    def record(self):
        family = self.family
        return {"case": self.alias, "provenance": self.provenance, "text": self.text,
                "family_sha256": family.sha256(), "slab": [int(family.zs.start), int(family.slices)],
                "crop_check": family.crop_check, "fill": self.fill_record,
                "region_voxels": {name: int(mask.sum()) for name, mask in self.regions.items()},
                "scenarios": {key: list(map(float, value["delta_RAS_mm"])) for key, value in self.commands.items()},
                "invalid_scenarios": sorted(key for key, value in family.records.items() if not value["valid"]),
                "axial_levels_global_z": self.levels_z, "centre_zyx": self.centres}


def build_generation_inputs(alias, pre, cfg):
    """PRE-only family (20 names, placeholder flag), fill check and fixed regions; refuses any POST field."""
    from .generator_diagnosis_r2_plan import axial_levels

    if not isinstance(pre, PreOnlyArrays):
        pre = PreOnlyArrays(pre)
    commands = scenario_commands(cfg)
    family = build_family(pre, commands, cfg=family_settings(cfg))
    if family.crop_check["status"] != "OK":
        raise ValueError(f"{alias}: the shared edit field leaves the crop ({family.crop_check})")
    weight, fill = GR.check_fill_source(family, pre, cfg["geometry"]["level_f"])
    if not fill["source_rebuild_exact"]:
        raise ValueError(f"{alias}: the fill weight does not rebuild the PRE-fill source exactly")
    regions, record = GR.build_regions(family, pre, weight)
    if not (record["partition_exact"] and record["source_equals_PRE_in_G"] and record["inside_family_slab"]):
        raise ValueError(f"{alias}: region partition, PRE-in-G or slab contract differs")
    inputs = GenerationInputs(alias=alias, pre=pre, family=family, regions=regions, region_record=record,
                              fill_record=fill, commands=commands)
    inputs.levels_z = axial_levels(SimpleNamespace(family=family), cfg["review"]["axial_level_quantiles"])
    inputs.centres = [int(v) for v in np.rint(np.argwhere(family.core).mean(0))]
    return inputs


def edit_fields(family, cell, field_frame=None):
    """``(E, fraction)`` [L,h,w] of one full-frame edit permission (default: the family F) on the crop grid.

    The frame mask is cropped by nearest neighbour (the sampler's rule), then pooled per ``cell`` block:
    ``E`` = any pixel, ``fraction`` = area fraction (float32 in [0, 1]).
    """
    field_frame = family.field if field_frame is None else np.asarray(field_frame, bool)
    grid = GR.to_grid(field_frame, family)
    return GR.blocks(grid, cell, "any"), GR.blocks(grid, cell, "mean").astype(np.float32)


def label_fractions(pre, family, cell):
    """PRE label fractions [L,3,h,w] of IDs 1/2/3 on the family crop (the parent's ``m_pre``)."""
    import torch

    from .model import mask_fractions

    labels = crop_forward(np.asarray(pre["pre_label"])[family.zs], family.crop).astype(np.uint8)
    value = mask_fractions(labels, ids=(1, 2, 3), cell=cell)
    return value if torch.is_tensor(value) else torch.as_tensor(value)


def shift_frame_mask(mask, affine, delta_ras_mm):
    """Translate a ZYX frame mask by ``delta`` RAS mm with zero fill (no wrap); integer voxel shifts only."""
    mask = np.asarray(mask, bool)
    matrix = np.asarray(affine, float)[:3, :3]
    shift_xyz = np.linalg.solve(matrix, np.asarray(delta_ras_mm, float))
    rounded = np.rint(shift_xyz)
    if not np.allclose(shift_xyz, rounded, rtol=0, atol=1e-6):
        raise ValueError("The RAS shift is not a whole number of frame voxels; no interpolation is registered")
    out = np.zeros_like(mask)
    source, target = [], []
    for size, step in zip(mask.shape, rounded[::-1].astype(int)):
        if abs(step) >= size:
            return out
        source.append(slice(max(0, -step), size - max(0, step)))
        target.append(slice(max(0, step), size - max(0, -step)))
    out[tuple(target)] = mask[tuple(source)]
    return out


def control_fields(inputs, cfg, kind):
    """Edit-mask channel [L,h,w] of one mask control; E, the source and every ROI stay the main ones."""
    cell = cfg["geometry"]["cell"]
    if kind == "ZERO_EDIT_MASK":
        _, fraction = edit_fields(inputs.family, cell)
        return np.zeros_like(fraction), {"kind": kind, "rule": "edit-mask channel set to 0; everything else main"}
    if kind == "SHIFT_F_RAS_X_PLUS_10MM":
        delta = cfg["generation"]["mask_controls"]["shift_ras_mm"]
        moved = shift_frame_mask(inputs.family.field, inputs.family.frame_affine, delta)
        _, fraction = edit_fields(inputs.family, cell, moved)
        return fraction, {"kind": kind, "shift_ras_mm": list(map(float, delta)),
                          "rule": "frame F translated +10 mm along RAS +X with zero fill, then area-pooled",
                          "shifted_F_voxels": int(moved.sum()), "F_voxels": int(inputs.family.field.sum()),
                          "outside_pre_support_voxels": int((moved & ~inputs.family.support).sum())}
    raise ValueError(f"Unknown mask control {kind}")


# ---------------------------------------------------------------------------------------------- target ----

@dataclass
class TargetBundle:
    """Registered POST image, validity and label of one TRAIN case; training target and scoring only."""
    alias: str
    post_image: np.ndarray
    post_valid: np.ndarray
    label: np.ndarray
    flag: int
    parts: dict


def load_target(path, alias, expected_sha256, inputs):
    """POST fields of the same export, checked against the PRE frame of ``inputs``."""
    arrays = _load(path, alias, expected_sha256, (*POST_KEYS, "frame_affine"))
    affine = _check_frame(arrays["frame_affine"], alias)
    if (not np.array_equal(affine, inputs.family.frame_affine)
            or any(arrays[key].shape != inputs.family.core.shape for key in POST_KEYS)):
        raise ValueError(f"{alias}: POST fields are not on the PRE frame")
    valid, parts = GR.post_validity(arrays)
    return TargetBundle(alias=alias, post_image=np.asarray(arrays["post_image"], np.float32), post_valid=valid,
                        label=np.asarray(arrays["label"], np.uint8), flag=SC.train_flag(arrays["label"]),
                        parts=parts)


def target_fields(inputs, target, cell):
    """``(V, O, eligible, pools)``: POST-valid cells, loss cells, slab slices with O, rET-balanced pools.

    Pools follow the parent sampler: a slice is ``positive`` when its cropped POST label holds an rET pixel;
    only slices with O cells are eligible. The pool is a sampling rule, never a model input.
    """
    family = inputs.family
    E, _ = edit_fields(family, cell)
    V = GR.blocks(GR.to_grid(target.post_valid, family), cell, "all")
    O = E & V
    start = family.zs.start
    eligible = [start + int(i) for i in np.flatnonzero(O.any(axis=(1, 2)))]
    ret = (crop_forward(target.label[family.zs], family.crop) == SC.RET_ID).sum(axis=(1, 2))
    pools = {"positive": [z for z in eligible if ret[z - start] > 0],
             "negative": [z for z in eligible if ret[z - start] == 0]}
    return V, O, eligible, pools


def score_regions(inputs, target, O, cell):
    """C, G_O, F_O, G and outside-F (full frame) with the r2 reader; plus the common validity."""
    case = SimpleNamespace(family=inputs.family, full_regions=inputs.regions, post_valid=target.post_valid)
    regions, record = RR.restoration_regions(case, O, cell)
    return regions, record, RR.common_valid(case)


def monitor_slices(family, eligible, quantiles):
    """PRE-core slices among ``eligible`` at fixed quantiles (round half up), deduplicated; from inputs only."""
    zs = [z for z in eligible if np.asarray(family.core[z]).any()]
    if not zs:
        return []
    return sorted({zs[RR.round_half_up(q * (len(zs) - 1))] for q in quantiles})


def flag_invariance(pre, cfg):
    """Family/source/F/crop hashes with placeholder flags 0 and 1; equal when no flag reaches the geometry."""
    hashes = []
    for flag in (0, 1):
        family = build_family(pre, scenario_commands(cfg, flag, geometry_only=False), cfg=family_settings(cfg))
        record = family.record()
        hashes.append({"family_sha256": record["family_sha256"], "source": record["hashes"]["source"],
                       "F": record["hashes"]["F"], "crop": record["crop"]})
    return {"equal": hashes[0] == hashes[1], "flag_0": hashes[0]["family_sha256"],
            "flag_1": hashes[1]["family_sha256"]}
