"""Live metrics and 3-plane displays. No saved report to interpret after the run."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .k1r041_data import digest, log
from .k1r041_output import _ssim, export, load_export, metrics, preview
from .k1r041_sample import sample

COLUMNS = {
    "ssim": "SSIM", "ssim_base": "SSIM K1", "ssim_pre": "SSIM PRE", "mae": "MAE",
    "mae_base": "MAE K1", "mae_pre": "MAE PRE", "dice1_weak": "Dice1 yếu",
    "dice2": "Dice2", "precision2": "P2", "recall2": "R2", "coverage2": "Phủ ID2",
    "dice3": "Dice3", "precision3": "P3", "recall3": "R3", "ref3_ml": "GT3 mL",
    "pred3_ml": "ID3 mL", "fp3_ml": "FP mL", "fp3_components": "Ổ FP", "missed3_outside_ml": "Ngoài F mL",
    "contrast3": "C3", "contrast3_base": "C3 K1", "outside_max": "Δ ngoài F",
}


def show_table(rows):
    print("K1R_TABLE " + json.dumps(rows, ensure_ascii=False, allow_nan=False), flush=True)


def _value(value):
    return "—" if value is None else f"{value:.4f}"


def _row(alias, h, m):
    return {"TRAIN": alias, "h": h, **{title: m[k] for k, title in COLUMNS.items()}}


def _scenario(alias, outputs, edit):
    (im0, m0), (im1, m1) = outputs
    gained = (m1 == 3) & (m0 != 3) & edit
    other = edit & (m1 != 3) & (m0 != 3)
    # Same seed, same locations: a global brightening alone is not spatial evidence.
    def delta(mask):
        return float((im1[mask] - im0[mask]).mean()) if mask.any() else None
    return {"TRAIN": alias, "ID3 h0 mL": int((m0 == 3).sum()) / 1000,
            "ID3 h1 mL": int((m1 == 3).sum()) / 1000,
            "ID3 mới mL": int(gained.sum()) / 1000, "Δ MRI ID3 mới": delta(gained), "Δ MRI khác": delta(other)}


def _score(x, y, sl, outputs, step, folder, kind):
    # Only now read observed presence and POST to select and score a paired TRAIN diagnostic.
    h = y.h
    pair = outputs[h]
    common = (x.base[sl], x.pre[sl], y.post[sl], y.label[sl])
    m = metrics(*pair, *common, y.soft[sl], x.edit[sl], y.valid[sl])
    scenario = _scenario(x.alias, outputs, x.edit[sl])
    log(f"{x.alias} · {kind} · h quan sát {h} · SSIM {_value(m['ssim'])} (K1 {_value(m['ssim_base'])})"
        f" · Dice khoang yếu/phù/rET {_value(m['dice1_weak'])}/{_value(m['dice2'])}/{_value(m['dice3'])}"
        f" · P/R rET {_value(m['precision3'])}/{_value(m['recall3'])}"
        f" · FP {m['fp3_ml']:.3f} mL · ID3 h0/h1 {scenario['ID3 h0 mL']:.3f}/{scenario['ID3 h1 mL']:.3f} mL")
    for j, generated in enumerate(outputs):
        path = folder / f"{x.alias}_step{step}_h{j}.png"
        title = f"K1r  |  {x.alias}  |  {kind}  |  step {step}  |  h={j}  |  ID3 {scenario[f'ID3 h{j} mL']:.3f} mL"
        preview(path, *generated, *common, x.edit[sl], title)
        print("K1R_IMAGE " + str(path.resolve()), flush=True)
    return m, scenario


def background(x, y, folder):
    region = x.edit & y.valid
    m = _ssim((x.base, x.pre), y.post, region, ("ssim_base", "ssim_pre"))
    mae = float(np.abs(x.base[region] - y.post[region]).mean())
    copy = float(np.abs(x.pre[region] - y.post[region]).mean())
    log(f"{x.alias} · nền trước khi học refiner · trong F · SSIM K1 {_value(m['ssim_base'])}"
        f" / PRE {_value(m['ssim_pre'])} · MAE K1 {mae:.4f} / PRE {copy:.4f}")
    path = folder / f"{x.alias}_base.png"
    preview(path, x.base, np.zeros_like(y.label), x.base, x.pre, y.post, y.label, x.edit,
            f"Frozen K1 | {x.alias} | TRAIN | before refiner", base_only=True)
    print("K1R_IMAGE " + str(path.resolve()), flush=True)


def live(model, cases, targets, cfg, device, step, folder):
    log("Xem nhanh TRAIN · 1 tile cố định theo PRE mỗi người · điểm cục bộ, không phải cả ca")
    rows = []
    for a in cfg["preview_cases"]:
        sl, outputs = sample(model, cases[a], cfg, device, preview=True, progress=False)
        m, _ = _score(cases[a], targets[a], sl, outputs, step, folder, "tile")
        rows.append(_row(a, targets[a].h, m))
    show_table(rows)


def _read(folder, x, identity, cfg):
    pair = []
    for h in (0, 1):
        z = load_export(folder / f"h{h}", verify_nifti=False)
        expected = {"alias": x.alias, "step": cfg["updates"], "presence": h, "source_hash": identity,
                    "seed": cfg["sample_seed"], "tag": cfg["tag"]}
        if (any(z[k].item() != v for k, v in expected.items()) or not np.array_equal(z["affine"], x.affine)
                or not np.array_equal(z["edit_mask"], x.edit) or not np.array_equal(z["coverage"], x.coverage)):
            raise ValueError(f"{x.alias} wrong resumed output")
        pair.append((z["generated_mri"], z["generated_mask"]))
    return pair


def _outputs(model, x, cfg, device, store, identity):
    name = f"generated/{x.alias}"
    folder = store.find(name, identity)
    if folder:
        log(f"{x.alias} · đã xác minh cặp đã lưu, chấm lại từ NPZ")
        return _read(folder, x, identity, cfg)
    _, outputs = sample(model, x, cfg, device)
    with store.work() as tmp:
        for h, (image, labels) in enumerate(outputs):
            if not np.array_equal(image[~x.edit], x.base[~x.edit]):
                raise ValueError("Base changed outside F")
            export(Path(tmp) / f"h{h}", image, labels, x.affine, x.edit, x.coverage,
                   alias=x.alias, seed=cfg["sample_seed"], presence=h,
                   tag=cfg["tag"], step=cfg["updates"], source_hash=identity)
        folder = store.publish(name, identity, Path(tmp))
        return _read(folder, x, identity, cfg)


def _summary(rows):
    groups = {"Tất cả": [r for _, r in rows], "Có rET": [r for h, r in rows if h == 1],
              "Âm tính": [r for h, r in rows if h == 0]}
    result = []
    for name, cases in groups.items():
        row = {"Nhóm TRAIN": name, "n": len(cases)}
        for key, title in COLUMNS.items():
            items = [m[key] for m in cases if m[key] is not None]
            row[title] = f"{np.mean(items):.4f} ({len(items)})" if items else "—"
        result.append(row)
    log("Trung bình từng người · ngoặc là số ca có mẫu số xác định")
    show_table(result)
    d = np.array([r["dice3"] for r in groups["Có rET"] if r["dice3"] is not None])
    if len(d):
        sample_means = np.random.default_rng(2026).choice(d, size=(5000, len(d))).mean(axis=1)
        lo, hi = np.quantile(sample_means, (0.025, 0.975))
        log(f"Dice rET · {len(d)} ca TRAIN dương · TB {d.mean():.4f} · bootstrap 95% [{lo:.4f}, {hi:.4f}]"
            " · khoảng mô tả trên tập học, không đo tổng quát hóa")


def final(model, cases, targets, cfg, device, store, source, weights, folder):
    paired, scenarios = [], []
    log("Sinh 3D đủ vùng F · cả h=0 và h=1 · chấm sau khi lưu · chỉ TRAIN")
    started = time.monotonic()
    for i, (a, x) in enumerate(cases.items(), 1):
        log(f"{i}/{len(cases)} · {a}")
        identity = digest([source, weights, a])
        pair = _outputs(model, x, cfg, device, store, identity)
        m, scenario = _score(x, targets[a], (slice(None),) * 3, pair, cfg["updates"], folder, "3D")
        paired.append((targets[a].h, m))
        scenarios.append(scenario)
        del pair
        log(f"Đã chấm {2*i}/{2*len(cases)} cặp · thời gian sinh và chấm {(time.monotonic()-started)/60:.1f} phút")
    log("Khớp POST trên TRAIN · chọn h trùng trạng thái quan sát sau sinh (oracle)")
    show_table([_row(a, h, m) for a, (h, m) in zip(cases, paired)])
    _summary(paired)
    log("Điều khiển từ PRE · cùng seed · thay đổi ID3 và độ sáng h1 trừ h0")
    show_table(scenarios)
    log(f"Hoàn tất {len(paired)} ca · {2 * len(paired)} cặp ảnh–nhãn · {store.remote / 'generated'}")
