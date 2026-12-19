"""Seed-level TRAIN capacity only. Condition uses the observed scenario, never deploy as PRE-only."""

from __future__ import annotations

import time

import numpy as np
import torch

from ..msf3d import metrics as MX
from ..msf3d import sampling as SA
from ..msf3d import vae031_run as V
from ..msf3d.schedule import Schedule
from .train import dtype


def pair(folder, arm, alias, seeds, identity, generate):
    stem = folder / f"{alias}_s{seeds[0]}_{seeds[1]}"
    path, receipt = stem.with_suffix(".npz"), stem.with_suffix(".json")
    key = {"arm": arm, "alias": alias, "seeds": list(seeds), "identity": identity}
    fresh = not receipt.exists()
    if fresh:
        image, ids, frac, info = generate()
        if (
            not np.isfinite(image).all()
            or not np.isin(ids, [0, 1, 2, 3]).all()
            or ids.shape != image.shape
        ):
            raise ValueError(f"{stem.name} invalid raw pair")
        V.R.atomic_write(path, lambda f: np.savez_compressed(f, image=image, ids=ids))
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["image"], image) or not np.array_equal(
                data["ids"], ids
            ):
                raise V.R.IntegrityError("Raw pair readback differs")
        V.put(
            receipt,
            {
                "key": key,
                "sha": V.R.file_sha256(path),
                "sampling": info,
                "out_of_range": frac,
            },
        )
    doc = V.get(receipt)
    if doc["key"] != key or doc["sha"] != V.R.file_sha256(path):
        raise V.R.IntegrityError(f"{stem.name} damaged or mismatched sample")
    with np.load(path, allow_pickle=False) as data:
        return data["image"], data["ids"], doc, fresh


def run(model, vae, arm, cache, cfg, original, folder, identity, device, persist):
    from .bridge import decode, restore_ref

    plan = original["sampling"]
    rows, images, masks, devices, noise = [], {}, {}, set(), {}
    rule = original["capacity"]
    for alias in original["training"]["order"]:
        c = cache["cases"][alias]
        ref = restore_ref(cache["refs"][alias])
        for seeds in plan["capacity_seeds"]:

            def generate(alias=alias, seeds=seeds, c=c, ref=ref):
                start = time.monotonic()
                result = SA.generate(
                    model=model,
                    schedule=Schedule(),
                    alias=alias,
                    latent_shape=cfg["shapes"][alias],
                    condition=c["condition"],
                    contexts=cache["contexts"],
                    h=c["h"],
                    seeds=seeds,
                    device=device,
                    cfg_scale=plan["cfg_scale"],
                    steps=plan["steps"],
                    record_steps=(),
                    autocast_dtype=dtype(device),
                )
                image, ids, frac = decode(
                    vae,
                    result["z_image"],
                    result["z_label"],
                    cache["scaling"],
                    ref,
                    device,
                    cfg["codec_chunk"],
                )
                return (
                    image,
                    ids,
                    frac,
                    dict(
                        result["record"],
                        seconds=time.monotonic() - start,
                        gpu=torch.cuda.get_device_name()
                        if torch.device(device).type == "cuda"
                        else "cpu",
                    ),
                )

            print(
                f"{arm} {alias} {seeds} · {len(rows) + 1}/6 oracle_capacity", flush=True
            )
            image, ids, doc, fresh = pair(folder, arm, alias, seeds, identity, generate)
            if fresh:
                persist()
            devices.add(doc["sampling"]["gpu"])
            noise[f"{alias}-{seeds[0]}"] = doc["sampling"]["noise_sha256"]
            row = MX.capacity_row(
                arm=arm,
                alias=alias,
                seeds=seeds,
                image=image,
                ids=ids,
                ref=ref,
                rule=rule,
                out_of_range_fraction=doc["out_of_range"],
            )
            rows.append(row)
            print(
                "new" if fresh else "reused",
                "fit",
                row["fit"],
                "safety",
                row["safety"],
                "ID3 voxels",
                int((ids == 3).sum()),
                flush=True,
            )
            if alias == "P1":
                images[seeds[0]], masks[seeds[0]] = image, ids

    ref = restore_ref(cache["refs"]["P1"])
    q14 = {}
    for name, roi in (("volume", None), ("roi", ref["roi"])):

        def cut(v, roi=roi):
            return v if roi is None else MX.cut(v, roi)

        if name == "roi" and roi is None:
            continue
        q14[name] = MX.q14_matrix(
            {s: cut(v) for s, v in images.items()},
            {s: cut(v) for s, v in masks.items()},
            cut(ref["valid"]),
            cut(ref["F"]),
            ref["level"],
            ref["spacing"],
            rule,
        )
    per_seed, problems = MX._arm_status(
        rows, arm, original["training"]["order"], plan["capacity_seeds"]
    )
    if problems or len(rows) != 6:
        raise V.R.IntegrityError(str(problems))
    passed = all(r["fit"] is True and r["safety"] is True for r in rows)
    return {
        "scope": "TRAIN oracle_capacity P1/N1 only",
        "arm": arm,
        "identity": identity,
        "rows": rows,
        "per_seed": per_seed,
        "q14": q14,
        "fit_and_safe": passed,
        "devices": sorted(devices),
        "noise": noise,
    }


def compare(results):
    """No positive claim if either comparator is missing, unsafe, or unmatched."""
    if not results:
        raise ValueError("No scores")
    first = next(iter(results.values()))
    for arm, r in results.items():
        if (
            r["arm"] != arm
            or r["noise"] != first["noise"]
            or r["identity"]["lock"] != first["identity"]["lock"]
            or r["draws"] != first["draws"]
        ):
            raise V.R.IntegrityError("Unmatched conditions, noise or training draws")
    comparisons = {}
    for baseline in ("SELF16", "LOCAL16", "FULL16"):
        if "HYBRID16" not in results or baseline not in results:
            continue
        pair_ = [results[k] for k in ("HYBRID16", baseline)]
        q = [r["q14"].get("roi", {}).get("discriminates") for r in pair_]
        if not all(r["fit_and_safe"] for r in pair_):
            status = "FIT_OR_SAFETY_NOT_MET"
        elif None in q:
            status = "INCONCLUSIVE"
        else:
            status = (
                "HYBRID_ONLY_Q14" if q == [True, False] else "NO_SPECIFIC_ADVANTAGE"
            )
        comparisons[baseline] = {"decision": status, "q14_hybrid_control": q}
    devices = sorted({d for r in results.values() for d in r["devices"]})
    return {
        "comparisons": comparisons,
        "devices": devices,
        "cross_device": len(devices) > 1,
        "promote": False,
    }
