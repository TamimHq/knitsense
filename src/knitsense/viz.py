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


def _flatten_predictions(preds) -> list[dict]:
    """Turn anomalib prediction batches into one dict per tile (numpy arrays)."""
    import torch

    items = []
    for b in preds:
        n = len(b.pred_score)
        for i in range(n):
            img = b.image[i].detach().float().cpu()
            # undo normalisation for display, per channel (avoids a colour tint on grey fabric)
            lo = img.amin(dim=(1, 2), keepdim=True)
            hi = img.amax(dim=(1, 2), keepdim=True)
            img = (img - lo) / (hi - lo + 1e-8)
            amap = b.anomaly_map[i].detach().float().cpu().squeeze()
            gt = b.gt_mask[i].detach().cpu().squeeze() if b.gt_mask is not None else torch.zeros_like(amap)
            items.append(
                {
                    "image": img.permute(1, 2, 0).numpy(),
                    "map": amap.numpy(),
                    "gt": (gt.numpy() > 0),
                    "score": float(b.pred_score[i]),
                    "label": int(b.gt_label[i]),
                    "path": str(b.image_path[i]),
                }
            )
    return items


def show_predictions(preds, title: str = "", n: int = 4):
    """Rows: top-scoring defect tiles (hits) and top-scoring good tiles (false alarms).

    Columns per tile: image · ground truth (red) · predicted anomaly heatmap.
    """
    items = _flatten_predictions(preds)
    defects = sorted((x for x in items if x["label"] == 1), key=lambda x: -x["score"])[:n]
    goods = sorted((x for x in items if x["label"] == 0), key=lambda x: -x["score"])[:n]
    vmax = max(x["map"].max() for x in items)
    vmin = min(x["map"].min() for x in items)

    rows = [("Defect tiles with the highest scores (should light up on the red area)", defects),
            ("Good tiles with the highest scores (false alarms)", goods)]
    fig = plt.figure(figsize=(1.7 * 3 * n, 2.1 * len(rows) + 0.8), layout="constrained")
    fig.suptitle(title, fontsize=13, weight="bold")
    subfigs = fig.subfigures(len(rows), 1)
    for sf, (name, group) in zip(subfigs, rows):
        sf.suptitle(name, fontsize=10, x=0.01, ha="left")
        axes = sf.subplots(1, 3 * n)
        for k in range(n):
            a_img, a_gt, a_map = axes[3 * k : 3 * k + 3]
            for a in (a_img, a_gt, a_map):
                a.axis("off")
            if k >= len(group):
                continue
            x = group[k]
            img8 = (x["image"] * 255).astype(np.uint8)
            a_img.imshow(img8)
            a_img.set_title(f"score {x['score']:.2f}", fontsize=8)
            a_gt.imshow(overlay(img8, x["gt"].astype(np.uint8)))
            a_gt.set_title("truth", fontsize=8)
            a_map.imshow(x["map"], cmap="jet", vmin=vmin, vmax=vmax)
            a_map.set_title("heatmap", fontsize=8)
    plt.show()


def show_score_histogram(preds, title: str = ""):
    """How well do anomaly scores separate good tiles from defect tiles?"""
    items = _flatten_predictions(preds)
    good = [x["score"] for x in items if x["label"] == 0]
    bad = [x["score"] for x in items if x["label"] == 1]
    fig, ax = plt.subplots(figsize=(6, 3))
    bins = np.linspace(min(good + bad), max(good + bad), 40)
    ax.hist(good, bins=bins, alpha=0.6, label=f"good ({len(good)})", density=True)
    ax.hist(bad, bins=bins, alpha=0.6, label=f"defect ({len(bad)})", density=True)
    ax.set_xlabel("anomaly score")
    ax.set_yticks([])
    ax.set_title(title)
    ax.legend(frameon=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    plt.tight_layout()
    plt.show()


def show_results_bars(df, metric: str = "image_AUROC"):
    """Grouped bars: one group per dataset, one bar per model."""
    pivot = df.pivot(index="dataset", columns="model", values=metric)
    ax = pivot.plot(kind="bar", figsize=(max(6, 1.6 * len(pivot)), 3.5), width=0.8, rot=0)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7)
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel(metric)
    ax.legend(frameon=False, ncol=len(pivot.columns))
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.show()


def show_lite_predictions(dataset, maps, scores, labels, title: str = "", n: int = 4, save: str | Path | None = None):
    """Heatmaps for PaDiM-Lite / ONNX outputs. Top: highest-scoring defect tiles. Bottom: false alarms."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels).astype(int)
    order = np.argsort(-scores)
    defects = [i for i in order if labels[i] == 1][:n]
    goods = [i for i in order if labels[i] == 0][:n]
    vmin, vmax = float(np.percentile(np.asarray(maps, dtype=np.float32), 1)), float(np.asarray(maps, dtype=np.float32).max())
    rows = [("Defect tiles with the highest scores (should light up on the red area)", defects),
            ("Good tiles with the highest scores (false alarms)", goods)]
    fig = plt.figure(figsize=(1.7 * 3 * n, 2.1 * len(rows) + 0.8), layout="constrained")
    fig.suptitle(title, fontsize=13, weight="bold")
    for sf, (name, idxs) in zip(fig.subfigures(len(rows), 1), rows):
        sf.suptitle(name, fontsize=10, x=0.01, ha="left")
        axes = sf.subplots(1, 3 * n)
        for k in range(n):
            a_img, a_gt, a_map = axes[3 * k : 3 * k + 3]
            for a in (a_img, a_gt, a_map):
                a.axis("off")
            if k >= len(idxs):
                continue
            i = int(idxs[k])
            x, mask, _ = dataset[i]
            img8 = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            a_img.imshow(img8)
            a_img.set_title(f"score {scores[i]:.1f}", fontsize=8)
            a_gt.imshow(overlay(img8, mask.numpy()))
            a_gt.set_title("truth", fontsize=8)
            a_map.imshow(np.asarray(maps[i], dtype=np.float32), cmap="jet", vmin=vmin, vmax=vmax)
            a_map.set_title("heatmap", fontsize=8)
    if save:
        fig.savefig(save, dpi=110, bbox_inches="tight")
    plt.show()
