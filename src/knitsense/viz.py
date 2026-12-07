"""Plotting helpers for dataset inspection."""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def overlay(img: np.ndarray, mask: np.ndarray | None, alpha: float = 0.45) -> np.ndarray:
    """Paint mask pixels red on top of the image."""
    out = img.copy() if img.ndim == 3 else np.dstack([img] * 3)
    if mask is not None and mask.any():
        red = np.zeros_like(out)
        red[..., 0] = 255
        m = mask > 0
        out[m] = (out[m] * (1 - alpha) + red[m] * alpha).astype(np.uint8)
    return out


def show_strip_tiling(strip_path, mask=None, tile: int = 256, title: str | None = None):
    """Show a full AITEX strip with the tile grid drawn on it, so you can see how it gets cut."""
    img = _rgb(Path(strip_path))
    vis = overlay(img, mask)
    h, w = vis.shape[:2]
    fig, ax = plt.subplots(figsize=(18, 2.2))
    ax.imshow(vis)
    for x in range(tile, w, tile):
        ax.axvline(x - 0.5, color="yellow", lw=1)
    for i, x in enumerate(range(0, w, tile)):
        ax.text(x + tile / 2, h * 0.12, f"t{i:02d}", color="yellow", ha="center", fontsize=8, weight="bold")
    ax.set_title(title or Path(strip_path).name)
    ax.axis("off")
    plt.show()


def show_samples(category_dir, n: int = 6, seed: int = 0):
    """Grid: train/good, test/good, and test/defect tiles (with masks overlaid in red)."""
    category_dir = Path(category_dir)
    rng = random.Random(seed)
    rows = [("train/good", None), ("test/good", None), ("test/defect", "ground_truth/defect")]
    fig, axes = plt.subplots(len(rows), n, figsize=(2.2 * n, 2.4 * len(rows)))
    for r, (sub, gt) in enumerate(rows):
        files = sorted((category_dir / sub).glob("*.png"))
        pick = rng.sample(files, min(n, len(files)))
        for c in range(n):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(pick):
                continue
            img = _rgb(pick[c])
            mask = None
            if gt:
                mp = category_dir / gt / f"{pick[c].stem}_mask.png"
                mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.exists() else None
            ax.imshow(overlay(img, mask))
            if c == 0:
                ax.set_title(sub, loc="left", fontsize=10, weight="bold")
    plt.tight_layout()
    plt.show()


def show_mvtec_category(category_dir, seed: int = 0):
    """One good tile plus one example of every defect type in an MVTec category (mask in red)."""
    category_dir = Path(category_dir)
    rng = random.Random(seed)
    types = sorted(p.name for p in (category_dir / "test").iterdir() if p.is_dir())
    fig, axes = plt.subplots(1, len(types), figsize=(2.6 * len(types), 3))
    for ax, t in zip(np.atleast_1d(axes), types):
        img_path = rng.choice(sorted((category_dir / "test" / t).glob("*.png")))
        mp = category_dir / "ground_truth" / t / f"{img_path.stem}_mask.png"
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE) if mp.exists() else None
        ax.imshow(overlay(_rgb(img_path), mask))
        n = len(list((category_dir / "test" / t).glob("*.png")))
        ax.set_title(f"{t}\n({n} test images)", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def show_split_counts(summary: dict[str, dict[str, int]]):
    """Bar chart of train/test good/defect tile counts per category."""
    keys = ["train/good", "test/good", "test/defect"]
    cats = list(summary)
    x = np.arange(len(cats))
    fig, ax = plt.subplots(figsize=(max(6, 1.4 * len(cats)), 3.5))
    for i, k in enumerate(keys):
        vals = [summary[c].get(k, 0) for c in cats]
        bars = ax.bar(x + (i - 1) * 0.27, vals, 0.27, label=k)
        ax.bar_label(bars, fontsize=8)
    ax.set_xticks(x, cats)
    ax.set_ylabel("tiles")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.show()


def defect_code_counts(category_dir) -> Counter:
    """Count defect tiles by AITEX defect code, from manifest.csv."""
    with open(Path(category_dir) / "manifest.csv") as f:
        return Counter(r["defect_code"] for r in csv.DictReader(f) if r["label"] == "defect")
