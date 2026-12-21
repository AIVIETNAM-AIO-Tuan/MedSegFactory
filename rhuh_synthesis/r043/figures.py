"""R1 figures (runtime §5): MRI window [0, 1] in grey, labels as a separate overlay row, MRI differences on one fixed
symmetric scale. Views are placed from PRE only (F / K0), never from POST or from generated content.

Label colours (ID1 weak cavity, ID2 edema, ID3 rET): blue, amber, magenta; the legend names them, so identity is
never colour alone. Every figure carries its status words (synthetic, PRE-only, oracle, weak reference)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

COLORS = {1: (0.20, 0.40, 0.80), 2: (0.91, 0.64, 0.24), 3: (0.85, 0.11, 0.38)}
NAMES = {1: "ID1 khoang yếu", 2: "ID2 phù", 3: "ID3 rET"}
DIFF_LIMIT = 0.5


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def overlay(ax, labels, alpha=0.5):
    labels = np.asarray(labels)
    rgba = np.zeros((*labels.shape, 4), np.float32)
    for k, c in COLORS.items():
        m = labels == k
        rgba[m, :3] = c
        rgba[m, 3] = alpha
    ax.imshow(rgba, interpolation="nearest", origin="lower")


def planes(volume, point):
    """Axial (Z), coronal (Y), sagittal (X) slices of a ZYX volume through ``point`` (Z, Y, X)."""
    z, y, x = (int(v) for v in point)
    v = np.asarray(volume)
    return {"trục": v[z], "vành": v[:, y, :], "đứng dọc": v[:, :, x]}


def montage(path, columns, point, title, *, diff=None, note=""):
    """``columns``: list of (name, mri ZYX, labels ZYX or None). Rows per plane: MRI, then overlay.
    ``diff``: list of (name, difference ZYX) drawn on the fixed symmetric scale [-0.5, 0.5]."""
    plt = _plt()
    plane_names = ("trục", "vành", "đứng dọc")
    nrows = 2 * len(plane_names) + (1 if diff else 0)
    ncols = max(len(columns), len(diff or ()))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.5 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for j, (name, mri, labels) in enumerate(columns):
        views = planes(mri, point)
        lab = planes(labels, point) if labels is not None else None
        for i, pn in enumerate(plane_names):
            ax = axes[2 * i, j]
            ax.imshow(views[pn], cmap="gray", vmin=0, vmax=1, interpolation="nearest", origin="lower")
            ax.set_title(f"{name} · {pn}", fontsize=8)
            ax2 = axes[2 * i + 1, j]
            ax2.imshow(views[pn], cmap="gray", vmin=0, vmax=1, interpolation="nearest", origin="lower")
            if lab is not None:
                overlay(ax2, lab[pn])
            ax2.set_title(f"{name} · nhãn", fontsize=8)
    if diff:
        for j, (name, d) in enumerate(diff):
            ax = axes[-1, j]
            im = ax.imshow(planes(d, point)["trục"], cmap="RdBu_r", vmin=-DIFF_LIMIT, vmax=DIFF_LIMIT,
                           interpolation="nearest", origin="lower")
            ax.set_title(f"{name} (trục)", fontsize=8)
        fig.colorbar(im, ax=axes[-1, :].tolist(), fraction=0.02, pad=0.01)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in COLORS]
    fig.legend(handles, [NAMES[k] for k in COLORS], loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"{title}\n{note}", fontsize=9)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return path


def grid(path, rows, title, *, note=""):
    """``rows``: list of (row name, [(column name, image 2D, labels 2D or None, kind 'mri'|'diff')])."""
    plt = _plt()
    ncols = max(len(r[1]) for r in rows)
    fig, axes = plt.subplots(len(rows), ncols, figsize=(2.6 * ncols, 2.6 * len(rows)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (rname, cells) in enumerate(rows):
        for j, (cname, img, labels, kind) in enumerate(cells):
            ax = axes[i, j]
            if kind == "diff":
                ax.imshow(img, cmap="RdBu_r", vmin=-DIFF_LIMIT, vmax=DIFF_LIMIT, interpolation="nearest",
                          origin="lower")
            else:
                ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest", origin="lower")
            if labels is not None:
                overlay(ax, labels)
            ax.set_title(f"{rname} · {cname}", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in COLORS]
    fig.legend(handles, [NAMES[k] for k in COLORS], loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"{title}\n{note}", fontsize=9)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return path
