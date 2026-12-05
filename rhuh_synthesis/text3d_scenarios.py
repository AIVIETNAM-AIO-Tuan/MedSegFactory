"""Restricted text/schema compiler for declared TEXT3D engineering scenarios.

This is a deterministic command interface, not free NLP or a CLIP capability.
Text must declare one cardinal anatomical direction, one exact/range amplitude
in mm (or the frozen engineering aliases), and an explicit rET flag. Structured
schema-only calls use ``text=''`` and may supply an arbitrary RAS direction.
The module uses the standard library only; it never reads MRI or loads a model.
"""
from __future__ import annotations

import math
import numbers
import random
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

FRAME = "registered_common_RAS_mm"
COMPILER_VERSION = "text3d-restricted-v1"
LEVEL_VERSION = "engineering_D3_D6_D10-v1"

# Frozen A1 global_prompts; parity is tested against the source constants without
# importing its NumPy/SciPy/model dependency closure into this text compiler.
IMAGE_TEMPLATE = ("Postoperative contrast-enhanced T1-weighted brain MRI. Resection cavity. "
                  "Residual enhancing tumor in this volume: {status}.")
MASK_TEMPLATE = ("Segmentation task: cavity, peritumoral abnormality, residual enhancing tumor. "
                 "Residual enhancing tumor in this volume: {status}.")

_DIRECTIONS = {
    "R": ((1., 0., 0.), ("right", "to the right", "sang phai", "ben phai", "phai", "+r", "r+", "r")),
    "-R": ((-1., 0., 0.), ("left", "to the left", "sang trai", "ben trai", "trai", "-r", "r-")),
    "A": ((0., 1., 0.), ("anterior", "forward", "forwards", "ra truoc", "ve phia truoc", "truoc", "+a", "a+", "a")),
    "-A": ((0., -1., 0.), ("posterior", "backward", "backwards", "ra sau", "ve phia sau", "sau", "-a", "a-")),
    "S": ((0., 0., 1.), ("superior", "upward", "upwards", "up", "len tren", "len", "+s", "s+", "s")),
    "-S": ((0., 0., -1.), ("inferior", "downward", "downwards", "down", "xuong duoi", "xuong", "-s", "s-")),
}
_DIRECTION_ALIAS = {alias: name for name, (_, aliases) in _DIRECTIONS.items() for alias in aliases}
_LEVELS = {"mild": 3., "low": 3., "nhe": 3., "moderate": 6., "medium": 6., "vua": 6.,
           "large": 10., "high": 10., "lon": 10.}
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
_RANGE = re.compile(r"(?<![\w.])(?:between\s+|from\s+|tu\s+)?("+_NUMBER+
                    r")\s*(?:-|to|and|den)\s*("+_NUMBER+r")\s*mm\b")
_EXACT = re.compile(r"(?<![\w.])("+_NUMBER+r")\s*mm\b")
_RET_PATTERNS = (
    (0, r"(?:no|without)\s+(?:ret|residual enhancing tumor)\b"),
    (0, r"\b(?:ret|residual enhancing tumor)\s*[:=]?\s*(?:absent|0)\b"),
    (0, r"\bkhong(?:\s+con|\s+co)?\s+(?:ret|u ton du tang quang)\b"),
    (1, r"\bwith\s+(?:ret|residual enhancing tumor)\b"),
    (1, r"\b(?:ret|residual enhancing tumor)\s*[:=]?\s*(?:present|1)\b"),
    (1, r"\bco\s+(?:ret|u ton du tang quang)\b"),
)


class ScenarioError(ValueError):
    """A command requires a corrected explicit scenario; no value is guessed."""

    code = "NEEDS_EXPLICIT_SCENARIO"

    def __init__(self, reason):
        self.reason = str(reason)
        super().__init__(self.code+": "+self.reason)


@dataclass(frozen=True)
class _Spec:
    direction: tuple[float, float, float]
    exact: float | None
    interval: tuple[float, float] | None
    ret_flag: int
    engineering_level: str | None = None


def _normalize(text):
    text = text.casefold().replace("đ", "d")
    text = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    text = text.translate(str.maketrans({"−": "-", "–": "-", "—": "-"}))
    return " ".join(text.split())


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ScenarioError(name+" must be a finite number")
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ScenarioError(name+" must be a finite number") from exc
    if not math.isfinite(value):
        raise ScenarioError(name+" must be a finite number")
    return value


def _seed(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or not 0 <= value < 2**63:
        raise ScenarioError(name+" must be an integer in [0, 2**63)")
    return int(value)


def _ret(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value not in (0, 1):
        raise ScenarioError("ret_flag must be the explicit integer 0 or 1")
    return int(value)


def _amplitude(exact, interval):
    if (exact is None) == (interval is None):
        raise ScenarioError("declare exactly one of magnitude_mm and magnitude_range_mm")
    if exact is not None:
        exact = _finite(exact, "magnitude_mm")
        if not 0 <= exact <= 30:
            raise ScenarioError("exact magnitude must be within [0,30] mm; >10 is geometry stress only")
        return exact, None
    if not isinstance(interval, Sequence) or isinstance(interval, (str, bytes)) or len(interval) != 2:
        raise ScenarioError("magnitude_range_mm must contain two numbers")
    low, high = (_finite(value, "range endpoint") for value in interval)
    if not 0 <= low <= high <= 10:
        raise ScenarioError("range must satisfy 0 <= low <= high <= 10 mm")
    return None, (low, high)


def _unit(direction, *, zero_allowed=False):
    if isinstance(direction, str):
        key = _DIRECTION_ALIAS.get(_normalize(direction))
        if key is None:
            raise ScenarioError("unsupported anatomical direction alias")
        return _DIRECTIONS[key][0]
    if not isinstance(direction, Sequence) or isinstance(direction, (str, bytes)) or len(direction) != 3:
        raise ScenarioError("direction_RAS_unit must contain three finite numbers")
    values = tuple(_finite(v, "direction component") for v in direction)
    scale = max(abs(v) for v in values)
    if not scale:
        if zero_allowed:
            return (0., 0., 0.)
        raise ScenarioError("a nonzero displacement needs a nonzero direction")
    scaled = tuple(v/scale for v in values)
    length = math.hypot(*scaled)
    return tuple(v/length for v in scaled)


def _schema_spec(schema):
    if not isinstance(schema, Mapping):
        raise ScenarioError("schema must be a mapping")
    allowed = {"frame", "direction_RAS_unit", "direction", "magnitude_mm", "magnitude_range_mm",
               "ret_flag", "q", "margin_mm"}
    if set(schema)-allowed:
        raise ScenarioError("unknown schema keys: "+", ".join(sorted(str(k) for k in set(schema)-allowed)))
    if schema.get("frame", FRAME) != FRAME:
        raise ScenarioError("frame must be "+FRAME+"; no implicit RAS/LPS conversion")
    if _finite(schema.get("q", 1.), "q") != 1. or _finite(schema.get("margin_mm", 5.), "margin_mm") != 5.:
        raise ScenarioError("this pilot freezes q=1 and margin_mm=5")
    exact, interval = _amplitude(schema.get("magnitude_mm"), schema.get("magnitude_range_mm"))
    zero = exact == 0 or interval == (0., 0.)
    if "direction" in schema and "direction_RAS_unit" in schema:
        raise ScenarioError("declare one direction field only")
    direction = schema.get("direction_RAS_unit", schema.get("direction"))
    if direction is None:
        if not zero:
            raise ScenarioError("direction is missing")
        direction = (0., 0., 0.)
    return _Spec(_unit(direction, zero_allowed=zero), exact, interval, _ret(schema.get("ret_flag")))


def _text_spec(text):
    remaining = _normalize(text)
    flags = []
    for value, pattern in _RET_PATTERNS:
        hits = list(re.finditer(pattern, remaining))
        flags.extend([value]*len(hits))
        remaining = re.sub(pattern, " ", remaining)
    if len(flags) != 1:
        raise ScenarioError("declare one unambiguous rET present/absent clause")
    zero_pattern = r"\b(?:no displacement|zero displacement|no shift|zero shift|khong dich chuyen|khong dich)\b"
    zeros = list(re.finditer(zero_pattern, remaining))
    remaining = re.sub(zero_pattern, " ", remaining)
    aliases = sorted(_DIRECTION_ALIAS, key=len, reverse=True)
    direction_pattern = r"(?<!\w)(?:"+"|".join(re.escape(a) for a in aliases)+r")(?!\w)"
    directions = list(re.finditer(direction_pattern, remaining))
    remaining = re.sub(direction_pattern, " ", remaining)
    intervals = list(_RANGE.finditer(remaining))
    remaining = _RANGE.sub(" ", remaining)
    exacts = list(_EXACT.finditer(remaining))
    remaining = _EXACT.sub(" ", remaining)
    level_pattern = r"\b(?:"+"|".join(_LEVELS)+r")\b"
    levels = list(re.finditer(level_pattern, remaining))
    remaining = re.sub(level_pattern, " ", remaining)
    if len(zeros) > 1 or len(directions) > 1 or len(intervals) > 1 or len(exacts) > 1 or len(levels) > 1:
        raise ScenarioError("multiple directions or amplitude declarations are unsupported")
    if zeros:
        if directions or intervals or exacts or levels:
            raise ScenarioError("no-displacement clause conflicts with another displacement declaration")
        direction, exact, interval = (0., 0., 0.), 0., None
    else:
        if len(directions) != 1:
            raise ScenarioError("declare one explicit cardinal RAS direction")
        direction = _DIRECTIONS[_DIRECTION_ALIAS[directions[0].group()]][0]
        if intervals and exacts:
            raise ScenarioError("exact and range amplitude cannot be combined")
        exact = float(exacts[0].group(1)) if exacts else None
        interval = tuple(float(v) for v in intervals[0].groups()) if intervals else None
        if levels:
            level = _LEVELS[levels[0].group()]
            if interval is not None or (exact is not None and exact != level):
                raise ScenarioError("engineering level conflicts with numeric amplitude")
            exact = level
        exact, interval = _amplitude(exact, interval)
    # No general word deletion: only these command scaffolding words are legal.
    filler = (r"\b(?:shift|move|translate|displace|dich chuyen|dich|the|resection cavity|cavity|khoang mo|"
              r"vung can thiep|by|of|muc|engineering|level|to|toward|towards|sang|ve|phia|ra|trong khoang|"
              r"in ras|ras frame|trong he ras)\b")
    remaining = re.sub(filler, " ", remaining)
    remaining = re.sub(r"[\s,;:.!?]+", "", remaining)
    if remaining:
        raise ScenarioError("unparsed assertion, negation, unit or unsupported wording")
    label = "D"+str(int(exact)) if levels else None
    return _Spec(direction, exact, interval, flags[0], label)


def _same_spec(a, b):
    if a.exact != b.exact or a.interval != b.interval or a.ret_flag != b.ret_flag:
        return False
    if a.exact == 0 or a.interval == (0., 0.):
        return True
    return all(math.isclose(x, y, rel_tol=0., abs_tol=1e-12) for x, y in zip(a.direction, b.direction))


def compile_scenario(text, *, schema=None, geometry_seed=20261205, image_noise_seed=11):
    """Compile one declared scenario to a JSON-safe numeric record.

    Examples: ``'shift superior 6 mm, no rET'`` or
    ``'dịch lên trên từ 3 đến 6 mm, không rET'``. Named mild/nhẹ,
    moderate/vừa, large/lớn map explicitly to engineering D3/D6/D10.
    With both text and schema, text must parse fully and agree with schema.
    Zero schema requires magnitude=0 and an explicit ret_flag, but no direction.
    """
    if not isinstance(text, str) or len(text) > 1024:
        raise ScenarioError("text must be a command string of at most 1024 characters")
    geometry_seed = _seed(geometry_seed, "geometry_seed")
    image_noise_seed = _seed(image_noise_seed, "image_noise_seed")
    text_spec = _text_spec(text) if text.strip() else None
    schema_spec = _schema_spec(schema) if schema is not None else None
    if text_spec is None and schema_spec is None:
        raise ScenarioError("text or an explicit structured schema is required")
    if text_spec is not None and schema_spec is not None and not _same_spec(text_spec, schema_spec):
        raise ScenarioError("text and explicit schema conflict")
    spec = text_spec if text_spec is not None else schema_spec
    magnitude = spec.exact if spec.interval is None else random.Random(geometry_seed).uniform(*spec.interval)
    status = "present" if spec.ret_flag else "absent"
    scope = ("ZERO" if magnitude == 0 else "PRIMARY_ENGINEERING" if magnitude <= 10
             else "STRESS_GEOMETRY_ONLY" if magnitude <= 25 else "EXTRAPOLATION_GEOMETRY_ONLY")
    return {"compiler_version": COMPILER_VERSION, "level_mapping_version": LEVEL_VERSION,
            "frame": FRAME, "original_text": text, "direction_RAS_unit": list(spec.direction),
            "magnitude_mode": "exact" if spec.interval is None else "range",
            "magnitude_mm": magnitude, "magnitude_range_mm": None if spec.interval is None else list(spec.interval),
            "delta_RAS_mm": [magnitude*v for v in spec.direction], "q": 1., "margin_mm": 5.,
            "ret_flag": spec.ret_flag, "geometry_seed": geometry_seed, "image_noise_seed": image_noise_seed,
            "engineering_level": spec.engineering_level, "amplitude_scope": scope,
            "range_sampler": None if spec.interval is None else "python_MT19937_uniform-v1",
            "canonical_prompts": {"image": IMAGE_TEMPLATE.format(status=status),
                                  "mask": MASK_TEMPLATE.format(status=status)},
            "claim": "DECLARED_ENGINEERING_SCENARIO_NOT_CLIP_NUMERACY_OR_PATIENT_PREDICTION"}


def standard_scenarios(magnitudes=(3, 6, 10), *, ret_flag=0, geometry_seed=20261205, image_noise_seed=11):
    """Return ``zero``, then ``Rp3/Rm3/Ap3/Am3/Sp3/Sm3`` etc.

    All records keep the same semantic prompts and image-noise seed. Scenario
    names identify numeric conditions, never a patient's observed outcome.
    """
    flag = _ret(ret_flag)
    if not isinstance(magnitudes, Sequence) or isinstance(magnitudes, (str, bytes)):
        raise ScenarioError("standard magnitudes must be a sequence of numbers")
    values = [_finite(value, "standard magnitude") for value in magnitudes]
    if len(set(values)) != len(values) or any(not 0 < value <= 30 for value in values):
        raise ScenarioError("standard magnitudes must be distinct positive values <=30 mm")
    seeds = {"geometry_seed": geometry_seed, "image_noise_seed": image_noise_seed}
    output = {"zero": compile_scenario("", schema={"magnitude_mm": 0., "ret_flag": flag}, **seeds)}
    for magnitude in values:
        suffix = (str(int(magnitude)) if magnitude.is_integer() else repr(magnitude).replace(".", "p"))
        for axis in ("R", "A", "S"):
            for sign, name in (("p", axis), ("m", "-"+axis)):
                key = axis+sign+suffix
                if key in output:
                    raise ScenarioError("standard scenario identifier collision")
                output[key] = compile_scenario("", schema={"direction": name, "magnitude_mm": magnitude,
                                                           "ret_flag": flag}, **seeds)
    return output
