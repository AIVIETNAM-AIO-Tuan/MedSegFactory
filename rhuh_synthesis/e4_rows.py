"""EXP-2026-011 part 1 (E4): K1's recipe plus pre-op enhancing rows from the training patients.

The card's section "Part 1 (E4)" holds the design; the settings are ``configs/experiments/EXP-2026-011_part1.json``.
The one change from K1: every optimizer update holds 4 pre-op pairs (one microbatch of five) beside 16 post-op pairs
drawn by K1's own sampler. A pre-op pair ("E4 row") is a working-grid slice whose pre-op label holds ID 3:

- image target: the pre-op image slice;
- mask target: the pre-op label with ID 1 (necrosis) set to 0 and IDs 2 and 3 kept, encoded as K1's post-op rows are
  (class-separated RGB with a soft cavity channel, here 0 everywhere);
- condition: ``z_pre`` and ``m_pre`` zero;
- prompts: K1's class prompts of the mapped label, with the organ phrase marked "preoperative".

K1's training code (``training.train``) is reused unchanged: ``MixedSampler`` serves it the five microbatches of an
update, and the E4 records sit in the training cache under their own keys and cohort, so its per-cohort logging splits
every count and loss by source. Session 2 reads K1+E4 against K1 at the primary share: ``a`` (K1+E4's R - N) against
delta, and ``d`` (the paired gain over K1). Nothing here prints a patient name; scenario pieces are synthetic labels.
"""
import copy
import math

import numpy as np
import torch

from .codec import decode_mask_channels
from .e_series import sha256_of
from .residual_share import RESIDUAL_ARMS, share_reading
from .residual_test import CAVITY_ID, ENHANCING_ID, _pooled, decoded_masks
from .training import CACHE_FORMAT, EMPTY_PROMPT, EMPTY_PROMPT_TOLERANCE, build_feature_cache, train_step

E4_COHORT = "E4"
E4_PREFIX = "E4/"
E4_POOL = "e4"
POST_SOURCE = "post"
E4_LINEAGE_FORMAT = "EXP-2026-011-e4-lineage-v1"


# ------------------------------------------------------------------------------------------------- rows ----

def e4_rows(pre_label):
    """Slice indices whose pre-op label holds ID 3 (enhancing tumour)."""
    return np.flatnonzero((np.asarray(pre_label) == ENHANCING_ID).any(axis=(1, 2))).tolist()


def mapped_pre_label(pre_label):
    """The pre-op label with ID 1 (necrosis) set to 0, so the ID-1 channel keeps K1's one meaning (the cavity)."""
    label = np.asarray(pre_label)
    if label.dtype.kind not in "iu":
        raise ValueError(f"The pre-op label must hold integer IDs, got {label.dtype}")
    out = label.copy()
    out[out == CAVITY_ID] = 0
    return out


def pre_op_text_config(text_config, organ_phrase):
    """K1's text settings with the organ phrase replaced (``{"replace": old, "with": new}``); refuses another phrase."""
    if text_config.get("organ") != organ_phrase["replace"]:
        raise ValueError(f"The organ phrase is {text_config.get('organ')!r}, not {organ_phrase['replace']!r}")
    return dict(text_config, organ=organ_phrase["with"])


def e4_export(grid):
    """``(rows, export)``: the E4 rows of one working grid, as a ``build_feature_cache`` export of those rows only."""
    rows = e4_rows(grid["pre_label"])
    if not rows:
        raise ValueError("The patient has no pre-op slice with ID 3")
    label = mapped_pre_label(np.asarray(grid["pre_label"])[rows])
    image = np.asarray(grid["pre_image"])[rows]
    return rows, {"pre_image": image, "pre_label": label, "post_image": image, "label": label,
                  "cavity_soft": np.zeros(label.shape, np.float32)}


def e4_row_sha256(export):
    """Per E4 row, the SHA256 of its image and mask-target bytes (shape and dtype included): the cache manifest's."""
    import hashlib

    out = []
    for image, label in zip(np.asarray(export["pre_image"]), np.asarray(export["label"])):
        digest = hashlib.sha256()
        for array in (image, label):
            digest.update(f"{array.dtype.str}{array.shape}".encode("ascii"))
            digest.update(np.ascontiguousarray(array).tobytes())
        out.append(digest.hexdigest())
    return out


def e4_patient_cache(patient, grid, vae, encode_text, text_config_pre, *, mask_codec, batch=16, device="cpu"):
    """A one-patient feature cache of E4 rows, keyed ``E4/<patient>``; ``z_pre`` and ``m_pre`` are zero.

    The record also holds ``source_slices`` (the grid slices used) and ``id3_pixels`` (ID-3 pixels per row).
    """
    rows, export = e4_export(grid)
    key = E4_PREFIX + patient
    one = build_feature_cache({key: export}, vae, encode_text, text_config_pre, batch=batch, device=device,
                              mask_codec=mask_codec)
    record = one["patients"][key]
    record["z_pre"] = torch.zeros_like(record["z_pre"])
    record["m_pre"] = torch.zeros_like(record["m_pre"])
    record.update(mask_available=True, cohort=E4_COHORT, source_slices=rows,
                  id3_pixels=[int((s == ENHANCING_ID).sum()) for s in export["label"]])
    return one


def merge_e4(caches):
    """One E4 cache from one-patient E4 caches: same format and scaling factor, the first empty prompt kept."""
    caches = list(caches)
    if not caches:
        raise ValueError("No E4 cache")
    first = caches[0]
    patients, text = {}, dict(first["text"])
    for cache in caches:
        if cache.get("format") != CACHE_FORMAT or cache["scaling_factor"] != first["scaling_factor"]:
            raise ValueError("The E4 caches differ in format or scaling factor")
        if set(cache["patients"]) & set(patients):
            raise ValueError("An E4 item appears twice")
        _check_empty_prompt(text, cache["text"])
        patients.update(cache["patients"])
        text.update({prompt: value for prompt, value in cache["text"].items() if prompt != EMPTY_PROMPT})
    return dict(first, patients=patients, text=text)


def _check_empty_prompt(a, b):
    empty_a, empty_b = a.get(EMPTY_PROMPT), b.get(EMPTY_PROMPT)
    if empty_a is None or empty_b is None or empty_a.shape != empty_b.shape:
        raise ValueError("The empty prompt is missing from a cache or has another shape")
    if not torch.allclose(empty_a, empty_b, rtol=EMPTY_PROMPT_TOLERANCE, atol=EMPTY_PROMPT_TOLERANCE):
        raise ValueError("The empty prompt's embedding differs between the caches: another text encoder?")


# ---------------------------------------------------------------------------------------------- lineage ----

def e4_lineage(*, members, exports, rows, settings):
    """The E4 cache's lineage: members, export hashes, rows per member and the E4 settings."""
    if not (sorted(members) == sorted(exports) == sorted(rows)):
        raise ValueError("Members, export hashes and row counts must name the same patients")
    return {"format": E4_LINEAGE_FORMAT, "members": sorted(members),
            "exports": {p: exports[p] for p in sorted(exports)}, "rows": {p: int(rows[p]) for p in sorted(rows)},
            "settings": settings}


def check_e4_cache(cache, lineage, training_members):
    """Refuse an E4 cache that does not match its lineage, the training members or the E4 row definition."""
    if lineage.get("format") != E4_LINEAGE_FORMAT:
        raise ValueError("Not an E4 lineage")
    if lineage["members"] != sorted(training_members):
        raise ValueError("The E4 members differ from the accepted training patients")
    if sorted(cache["patients"]) != sorted(E4_PREFIX + p for p in lineage["members"]):
        raise ValueError("The E4 cache's items differ from its lineage's members")
    for patient in lineage["members"]:
        record = cache["patients"][E4_PREFIX + patient]
        n = lineage["rows"][patient]
        if record.get("cohort") != E4_COHORT or record.get("mask_available") is not True:
            raise ValueError("An E4 item lacks its cohort or mask flag")
        if len(record["prompts"]) != n or len(record["source_slices"]) != n or len(record["id3_pixels"]) != n:
            raise ValueError("An E4 item's row count differs from its lineage")
        if record["z_pre"].shape[0] != n or record["z_pre"].abs().sum() != 0 or record["m_pre"].abs().sum() != 0:
            raise ValueError("An E4 item carries a pre-op condition")
        if min(record["id3_pixels"]) < 1 or record.get("cavity_target") is not True:
            raise ValueError("An E4 row has no ID 3 or was not encoded with K1's cavity channel")
    return sha256_of(lineage)


def training_view(k1_cache, e4_cache, organ_phrase):
    """The training cache: K1's items and E4's side by side. K1's cache itself is left unchanged.

    Refuses differing formats, scaling factors or codecs, a shared or mis-tagged item, a non-zero E4 condition, an E4
    prompt without the pre-op organ phrase, a K1 prompt without the post-op one, or a prompt in both caches. The view
    carries no lineage of its own: ``k1_lineage_sha256`` and ``e4_lineage_sha256`` name its two parts.
    """
    for key in ("format", "scaling_factor", "mask_codec"):
        if k1_cache.get(key) != e4_cache.get(key):
            raise ValueError(f"The caches differ in {key}")
    if k1_cache.get("format") != CACHE_FORMAT:
        raise ValueError("Not a feature cache")
    if set(k1_cache["patients"]) & set(e4_cache["patients"]):
        raise ValueError("An item is in both caches")
    if any(key.startswith(E4_PREFIX) or record.get("cohort") == E4_COHORT
           for key, record in k1_cache["patients"].items()):
        raise ValueError("K1's cache holds an E4-tagged item")
    for key, record in e4_cache["patients"].items():
        if not key.startswith(E4_PREFIX) or record.get("cohort") != E4_COHORT:
            raise ValueError("An E4 item lacks its prefix or cohort")
        if record["z_pre"].abs().sum() != 0 or record["m_pre"].abs().sum() != 0:
            raise ValueError("An E4 item carries a pre-op condition")
    _check_empty_prompt(k1_cache["text"], e4_cache["text"])
    k1_prompts = {p for p in k1_cache["text"] if p != EMPTY_PROMPT}
    e4_prompts = {p for p in e4_cache["text"] if p != EMPTY_PROMPT}
    if k1_prompts & e4_prompts:
        raise ValueError("A prompt is in both caches")
    if not all(organ_phrase["with"] in p and organ_phrase["replace"] not in p for p in e4_prompts):
        raise ValueError("An E4 prompt lacks the pre-op organ phrase")
    if not all(organ_phrase["replace"] in p for p in k1_prompts):
        raise ValueError("A K1 prompt lacks the post-op organ phrase")
    patients = dict(k1_cache["patients"])
    patients.update(e4_cache["patients"])
    text = dict(e4_cache["text"])
    text.update(k1_cache["text"])  # K1's empty prompt is kept
    view = {key: value for key, value in k1_cache.items() if key not in ("lineage", "lineage_sha256", "patients", "text")}
    view.update(arm=f"{k1_cache['arm']}+E4", patients=patients, text=text,
                k1_lineage_sha256=k1_cache.get("lineage_sha256"), e4_lineage_sha256=e4_cache.get("e4_lineage_sha256"))
    return view


# ---------------------------------------------------------------------------------------------- sampling ----

class E4Sampler:
    """Patient uniformly, then a row uniformly among its E4 rows; deterministic and resumable."""

    def __init__(self, rows_per_key, *, seed):
        if not rows_per_key or any(int(n) < 1 for n in rows_per_key.values()):
            raise ValueError("Every E4 item needs at least one row")
        self.patients = sorted(rows_per_key)
        self.rows = {key: int(rows_per_key[key]) for key in self.patients}
        self.rng = np.random.default_rng(seed)
        self.counts = {key: {E4_POOL: 0} for key in self.patients}

    def draw(self):
        key = self.patients[int(self.rng.integers(len(self.patients)))]
        row = int(self.rng.integers(self.rows[key]))
        self.counts[key][E4_POOL] += 1
        return key, row, E4_POOL

    def batch(self, size):
        return [self.draw() for _ in range(size)]

    def state_dict(self):
        return {"rng": self.rng.bit_generator.state, "counts": copy.deepcopy(self.counts)}

    def load_state_dict(self, state):
        self.rng.bit_generator.state = state["rng"]
        self.counts = copy.deepcopy(state["counts"])


class MixedSampler:
    """Serves ``training.train`` the microbatches of an update: E4 at ``e4_positions``, K1's sampler elsewhere.

    ``train`` asks for ``accumulation`` microbatches of ``microbatch`` draws per update, in order; the call count
    modulo ``accumulation`` gives the position. Every draw is tallied by source, item and slice.
    """

    def __init__(self, post, e4, *, microbatch, accumulation, e4_positions):
        positions = sorted({int(p) for p in e4_positions})
        if not positions or positions[0] < 0 or positions[-1] >= accumulation or len(positions) == accumulation:
            raise ValueError("E4 positions must be a non-empty proper subset of the update's microbatches")
        if set(post.patients) & set(e4.patients):
            raise ValueError("An item is in both samplers")
        self.post, self.e4 = post, e4
        self.microbatch, self.accumulation, self.e4_positions = int(microbatch), int(accumulation), positions
        self.calls = 0
        self.tally = {POST_SOURCE: {}, E4_POOL: {}}

    # read by training._pools_sha256 when a checkpoint is saved
    @property
    def patients(self):
        return list(self.post.patients) + list(self.e4.patients)

    @property
    def pools(self):
        out = {patient: pools for patient, pools in self.post.pools.items()}
        out.update({key: {E4_POOL: list(range(n))} for key, n in self.e4.rows.items()})
        return out

    @property
    def probability(self):
        return self.post.probability

    @property
    def counts(self):
        return {POST_SOURCE: copy.deepcopy(self.post.counts), E4_POOL: copy.deepcopy(self.e4.counts)}

    def batch(self, size):
        if size != self.microbatch:
            raise ValueError(f"The sampler serves microbatches of {self.microbatch}, not {size}")
        position = self.calls % self.accumulation
        source = E4_POOL if position in self.e4_positions else POST_SOURCE
        items = (self.e4 if source == E4_POOL else self.post).batch(size)
        for key, z, _pool in items:
            rows = self.tally[source].setdefault(key, {})
            rows[str(int(z))] = rows.get(str(int(z)), 0) + 1
        self.calls += 1
        return items

    def state_dict(self):
        return {"post": self.post.state_dict(), "e4": self.e4.state_dict(), "calls": self.calls,
                "tally": copy.deepcopy(self.tally)}

    def load_state_dict(self, state):
        self.post.load_state_dict(state["post"])
        self.e4.load_state_dict(state["e4"])
        self.calls = int(state["calls"])
        self.tally = copy.deepcopy(state["tally"])


def exposure(sampler, id3_pixels):
    """Totals per source from the sampler's tally: draws, draws and distinct slices with ID 3, ID-3 pixel-draws.

    ``id3_pixels[key][z]``: the ID-3 pixels of that item's mask target at slice (or row) ``z``. No patient is named.
    """
    out = {}
    for source, tally in sampler.tally.items():
        cells = [(key, int(z), n) for key, rows in tally.items() for z, n in rows.items()]
        with_id3 = [(key, z, n) for key, z, n in cells if id3_pixels[key][z] > 0]
        out[source] = {"draws": sum(n for *_, n in cells), "draws_with_id3": sum(n for *_, n in with_id3),
                       "distinct_slices": len(cells), "distinct_slices_with_id3": len(with_id3),
                       "patients_drawn": len(tally),
                       "id3_pixel_draws": int(sum(n * id3_pixels[key][z] for key, z, n in cells))}
    return out


def smoke_test(unet, cache, sampler, noise_scheduler, *, precision, seed):
    """One update's composition from a copy of the sampler, then one post-op and one E4 microbatch forward and backward.

    Own random streams (``seed``) and a sampler copy, so the training run's draws are untouched; the gradients are
    cleared afterwards and no optimizer step is made.
    """
    probe = copy.deepcopy(sampler)
    batches = [probe.batch(sampler.microbatch) for _ in range(sampler.accumulation)]
    sources = [sorted({E4_POOL if key.startswith(E4_PREFIX) else POST_SOURCE for key, _, _ in b}) for b in batches]
    expected = [[E4_POOL] if k in sampler.e4_positions else [POST_SOURCE] for k in range(sampler.accumulation)]
    rng, generator = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    device_type = next(unet.parameters()).device.type
    unet.zero_grad(set_to_none=True)
    losses = []
    for items in (batches[0], batches[sampler.e4_positions[0]]):
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            loss = train_step(unet, cache, items, noise_scheduler, rng=rng, generator=generator)
        losses.append(float(loss.detach()))
        loss.backward()
    grads = [p.grad for p in unet.parameters() if p.grad is not None]
    finite_gradients = bool(grads) and all(bool(torch.isfinite(g).all()) for g in grads)
    unet.zero_grad(set_to_none=True)
    finite_loss = all(math.isfinite(v) for v in losses)
    return {"composition": sources, "composition_ok": sources == expected, "losses": losses,
            "finite_loss": finite_loss, "finite_gradients": finite_gradients,
            "pass": sources == expected and finite_loss and finite_gradients}


# -------------------------------------------------------------------------------------------- VAE check ----

def id3_dice(decoded_labels, true_labels):
    """Dice of decoded ID 3 against the true ID 3, pooled over all rows; None if both are empty."""
    a = np.asarray(decoded_labels) == ENHANCING_ID
    b = np.asarray(true_labels) == ENHANCING_ID
    total = int(a.sum() + b.sum())
    return None if total == 0 else 2.0 * float((a & b).sum()) / total


def e4_vae_check(vae, record, mapped_labels, scaling_factor, *, batch=8):
    """One patient's E4 rows: decode the mask latents' means and compare ID 3 with the mapped pre-op label.

    Returns ``{"rows", "id3_dice", "decoded_id1_share"}``; the decision is ``e4_vae_decision``'s.
    """
    latents = record["mask_mean"] * float(scaling_factor)
    labels = decode_mask_channels(decoded_masks(vae, latents, batch=batch))
    mapped = np.asarray(mapped_labels)
    if labels.shape != mapped.shape:
        raise ValueError(f"Decoded labels {labels.shape} differ from the mapped labels {mapped.shape}")
    return {"rows": int(len(mapped)), "id3_dice": id3_dice(labels, mapped),
            "decoded_id1_share": float((labels == CAVITY_ID).mean())}


def e4_vae_decision(checks, rule):
    """PASS if every patient's pooled ID-3 Dice reaches ``rule["id3_dice_min"]``; otherwise BLOCKED, naming indices."""
    failed = sorted(label for label, row in checks.items()
                    if row["id3_dice"] is None or row["id3_dice"] < rule["id3_dice_min"])
    dice = [row["id3_dice"] for row in checks.values() if row["id3_dice"] is not None]
    return {"pass": not failed, "failed": failed, "min_id3_dice": min(dice) if dice else None,
            "rows": sum(row["rows"] for row in checks.values())}


# ---------------------------------------------------------------------------------------------- session 2 ----

NEXT_STEP = {"ADVANCE": "session 3", "WEAK": "E4 stops; E1 needs its own decision", "INCONCLUSIVE": "E4 stops",
             "NO_GAIN": "E4 stops; this recipe is rejected", "GUARDRAIL": "E4 stops", "BLOCKED": "explain, then rerun"}


def _side(lower, upper, threshold):
    return "above" if lower > threshold else "below" if upper < threshold else "spans"


def session2_reading(e4_patients, k1_patients, s0, r2, seeds, *, share, expected):
    """Session 2's frozen reading at ``share``: ``a`` = K1+E4's R - N against delta, ``d`` = the paired gain over K1.

    Both models' patients are in ``run_share``'s shape (``{label: {"cohort", "level", "shares": {share: run}}}``).
    ``expected``: the labels with a value in part A. ADVANCE: lower(a) > delta, lower(d) > 0, the median absolute
    contrast of R >= delta and a local control. GUARDRAIL: a and d clear their bounds, but the contrast or the control
    fails. WEAK: lower(d) > 0 and upper(a) < delta. NO_GAIN: upper(a) < delta and lower(d) <= 0. INCONCLUSIVE: the
    interval of a holds delta, or a clears delta while d's interval reaches 0. BLOCKED: either reading is BLOCKED or
    NA, or the patients with a value differ between the models or from part A.
    """
    delta = s0["calibration"]["delta"]
    a = share_reading(e4_patients, share, s0, r2, seeds)
    k = share_reading(k1_patients, share, s0, r2, seeds)
    out = {"share": share, "delta": delta, "a_by_r1_rule": a["decision"], "k1_by_r1_rule": k["decision"],
           "na": a["na"]}
    problems = [f"{name}: {reading['decision']} ({reading.get('reason')})"
                for name, reading in (("K1+E4", a), ("K1", k)) if reading["decision"] in ("BLOCKED", "NA")]
    if not problems:
        if sorted(a["na"]) != sorted(k["na"]) or sorted(a["per_patient"]) != sorted(k["per_patient"]):
            problems.append("the patients with a value differ between the models")
        elif sorted(a["per_patient"]) != sorted(expected):
            problems.append(f"the patients with a value differ from part A's ({len(expected)} expected)")
    if problems:
        return dict(out, decision="BLOCKED", reason="; ".join(problems), next=NEXT_STEP["BLOCKED"])
    labels = sorted(a["per_patient"])
    cohort_of = {label: a["per_patient"][label]["cohort"] for label in labels}
    d = {label: a["per_patient"][label]["rn"] - k["per_patient"][label]["rn"] for label in labels}
    pooled_d, lower_d, upper_d = _pooled(d, cohort_of, s0["bootstrap"])  # the same draws as a's: paired
    lower_a, upper_a = a["ci95"]
    contrast_ok = a["abs_contrast_median"] is not None and a["abs_contrast_median"] >= delta
    local = bool(a["localized"])
    if lower_a > delta:
        decision = ("ADVANCE" if contrast_ok and local else "GUARDRAIL") if lower_d > 0 else "INCONCLUSIVE"
    elif upper_a < delta:
        decision = "WEAK" if lower_d > 0 else "NO_GAIN"
    else:
        decision = "INCONCLUSIVE"
    reason = (f"a {_side(lower_a, upper_a, delta)} delta; d {_side(lower_d, upper_d, 0.0)} 0; absolute contrast "
              f"{'>=' if contrast_ok else '<'} delta; control {'local' if local else 'not local'}")
    per_patient = {label: {"cohort": cohort_of[label], "rn_e4": a["per_patient"][label]["rn"],
                           "rn_k1": k["per_patient"][label]["rn"], "d": d[label],
                           "abs_contrast_e4": a["per_patient"][label]["abs_contrast"],
                           "abs_contrast_k1": k["per_patient"][label]["abs_contrast"],
                           "control_e4": a["per_patient"][label]["control"]} for label in labels}
    return dict(out, decision=decision, reason=reason, next=NEXT_STEP[decision], n=len(labels),
                a={"pooled": a["pooled_rn"], "ci95": [lower_a, upper_a], "abs_contrast_median": a["abs_contrast_median"],
                   "control_mean": a["control_mean"], "localized": local},
                k1={"pooled": k["pooled_rn"], "ci95": k["ci95"], "abs_contrast_median": k["abs_contrast_median"],
                    "control_mean": k["control_mean"]},
                d={"pooled": pooled_d, "ci95": [lower_d, upper_d]}, per_patient=per_patient)


def json_differences(a, b, *, rel=1e-9, path=""):
    """Paths where two JSON-like values differ; numbers within ``rel`` (relative) count as equal, bools never do.

    Used to check that session 2's scenario, slab and level are part A's, computed on another machine.
    """
    number = (int, float)
    if isinstance(a, bool) or isinstance(b, bool):
        return [] if a is b or (type(a) is type(b) and a == b) else [path or "."]
    if isinstance(a, number) and isinstance(b, number):
        return [] if math.isclose(float(a), float(b), rel_tol=rel, abs_tol=rel) else [path or "."]
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}/{key}" for key in sorted(set(a) ^ set(b), key=str)]
        for key in sorted(set(a) & set(b), key=str):
            out += json_differences(a[key], b[key], rel=rel, path=f"{path}/{key}")
        return out
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return [path or "."]
        out = []
        for k, (x, y) in enumerate(zip(a, b)):
            out += json_differences(x, y, rel=rel, path=f"{path}/{k}")
        return out
    return [] if a == b else [path or "."]


def device_check(k1_patients, part_a_patients, share, seeds, tolerance):
    """Descriptive: K1's R and N replayed in this session against part A's K1 record (another GPU), per patient-seed.

    Compares the raw core and piece medians; lists the gaps above ``tolerance`` and any arm present in only one run.
    """
    gaps, over, unmatched = [], [], []
    for label, entry in sorted(k1_patients.items()):
        run = entry["shares"].get(share)
        ref = part_a_patients.get(label, {}).get("shares", {}).get(share)
        if run is None or ref is None:
            unmatched.append(f"{label}: not in both runs")
            continue
        for seed in seeds:
            row, ref_row = run["seeds"].get(str(seed), {}), ref["seeds"].get(str(seed), {})
            for arm in RESIDUAL_ARMS:
                if (arm in row) != (arm in ref_row):
                    unmatched.append(f"{label} seed {seed} {arm}: in one run only")
                    continue
                if arm not in row:
                    continue
                for key in ("core", "pieces"):
                    x, y = row[arm][key], ref_row[arm][key]
                    if x is None or y is None:
                        continue
                    gap = abs(float(x) - float(y))
                    gaps.append(gap)
                    if gap > tolerance:
                        over.append(f"{label} seed {seed} {arm} {key}: {gap:.4f}")
    return {"compared": len(gaps), "largest_gap": max(gaps) if gaps else None, "tolerance": tolerance,
            "over_tolerance": over, "unmatched": unmatched}
