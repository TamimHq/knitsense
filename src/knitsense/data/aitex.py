"""Convert the AITEX Fabric Image Database (AFID) into MVTec AD folder format.

AITEX ships three archives:

* ``Defect_images``   – 4096x256 strips that contain at least one defect
* ``NODefect_images`` – 4096x256 defect-free strips (in sub-folders per fabric)
* ``Mask_images``     – pixel masks for the defect strips (name starts with the image stem)

Each strip is cut into 256x256 tiles (16 per strip) and every tile is relabelled from
its mask, following the convention used by DevNet / DRA / BGAD so results are comparable.

Output layout (one folder per category, readable by anomalib ``Folder`` / ``MVTecAD``)::

    <out>/<category>/
        train/good/*.png
        test/good/*.png
        test/defect/*.png
        ground_truth/defect/*_mask.png
        manifest.csv

Splitting is done **by source strip**, never by tile, so tiles from the same strip
can't leak between train and test.
"""

from __future__ import annotations

import csv
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .tiling import is_background, tile_image

DEFECT_NAMES = {
    "000": "no defect",
    "002": "broken end",
    "006": "broken yarn",
    "010": "broken pick",
    "016": "weft curling",
    "019": "fuzzyball",
    "022": "cut selvage",
    "023": "crease",
    "025": "warp ball",
    "027": "knots",
    "029": "contamination",
    "030": "nep",
    "036": "weft crack",
}

NAME_RE = re.compile(r"(?P<id>\d{4})_(?P<defect>\d{3})_(?P<fabric>\d{2})")
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class Strip:
    path: Path
    is_defect: bool
    fabric: str  # "00".."06", or "unknown"
    defect_code: str  # "000" for defect-free, "unknown" if not parseable
    mask_paths: list[Path]


@dataclass
class TileRecord:
    tile_file: str
    split: str  # train | test
    label: str  # good | defect
    source: str
    fabric: str
    defect_code: str
    x: int
    y: int
    defect_pixels: int


def _images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXT and not p.name.startswith("."))


def _parse(stem: str) -> tuple[str, str]:
    m = NAME_RE.search(stem)
    return (m["fabric"], m["defect"]) if m else ("unknown", "unknown")


def find_aitex_dirs(root: str | Path) -> dict[str, Path]:
    """Locate the three AITEX folders anywhere under ``root`` (archives nest them differently)."""
    root = Path(root)
    found = {}
    for key in ("Defect_images", "NODefect_images", "Mask_images"):
        hits = sorted((p for p in root.rglob(key) if p.is_dir()), key=lambda p: len(p.parts))
        if not hits:
            raise FileNotFoundError(f"Could not find a '{key}' folder under {root}")
        found[key] = hits[0]
    return found


def index_strips(root: str | Path) -> list[Strip]:
    """Index every AITEX strip and attach its mask file(s)."""
    dirs = find_aitex_dirs(root)

    masks_by_stem: dict[str, list[Path]] = defaultdict(list)
    for m in _images(dirs["Mask_images"]):
        # e.g. 0001_002_00_mask.png, 0044_019_04_mask1.png -> key "0001_002_00"
        key = re.split(r"_mask", m.stem, maxsplit=1, flags=re.IGNORECASE)[0]
        masks_by_stem[key].append(m)

    strips: list[Strip] = []
    for p in _images(dirs["Defect_images"]):
        fabric, code = _parse(p.stem)
        strips.append(Strip(p, True, fabric, code, masks_by_stem.get(p.stem, [])))
    for p in _images(dirs["NODefect_images"]):
        fabric, code = _parse(p.stem)
        strips.append(Strip(p, False, fabric, "000" if code == "unknown" else code, []))
    return strips


def load_mask(strip: Strip, shape: tuple[int, int]) -> np.ndarray | None:
    """Union of all mask files for a strip, as a binary uint8 array (or None if no mask)."""
    if not strip.mask_paths:
        return None
    mask = np.zeros(shape, dtype=np.uint8)
    for mp in strip.mask_paths:
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        if m.shape != shape:
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = np.maximum(mask, (m > 0).astype(np.uint8) * 255)
    return mask


def convert_aitex(
    root: str | Path,
    out_dir: str | Path,
    tile: int = 256,
    stride: int | None = None,
    per_fabric: bool = False,
    test_fraction: float = 0.2,
    min_defect_pixels: int = 1,
    max_background_fraction: float = 0.5,
    seed: int = 42,
) -> dict[str, dict[str, int]]:
    """Tile AITEX into MVTec format. Returns per-category counts.

    * Defect-free strips are split by strip into train / test (``test_fraction``).
    * Tiles from defect strips go to ``test/defect`` if they contain at least
      ``min_defect_pixels`` mask pixels, otherwise to ``test/good``.
    * Defect strips without any mask file are skipped (their tiles can't be labelled).
    * Tiles that are mostly background (white/black area outside the fabric) are dropped.
    * In ``per_fabric`` mode, strips whose fabric code can't be parsed are left out.
    """
    out_dir = Path(out_dir)
    strips = index_strips(root)
    rng = random.Random(seed)

    groups: dict[str, list[Strip]] = defaultdict(list)
    for s in strips:
        if per_fabric and s.fabric == "unknown":
            continue
        groups[f"fabric_{s.fabric}" if per_fabric else "all"].append(s)

    summary: dict[str, dict[str, int]] = {}
    for category, members in sorted(groups.items()):
        cat_dir = out_dir / category
        for sub in ("train/good", "test/good", "test/defect", "ground_truth/defect"):
            (cat_dir / sub).mkdir(parents=True, exist_ok=True)

        normal = [s for s in members if not s.is_defect]
        rng.shuffle(normal)
        n_test = max(1, round(len(normal) * test_fraction)) if len(normal) > 1 else 0
        test_normal = {s.path for s in normal[:n_test]}

        records: list[TileRecord] = []
        counts = defaultdict(int)
        for s in members:
            img = cv2.imread(str(s.path), cv2.IMREAD_UNCHANGED)
            if img is None:
                counts["unreadable"] += 1
                continue
            mask = load_mask(s, img.shape[:2]) if s.is_defect else None
            if s.is_defect and mask is None:
                counts["skipped_no_mask"] += 1
                continue

            for i, t in enumerate(tile_image(img, mask, tile, stride)):
                if is_background(t.image, max_background_fraction):
                    counts["dropped_background"] += 1
                    continue
                name = f"{s.path.stem}_t{i:02d}.png"
                if s.is_defect and t.defect_pixels >= min_defect_pixels:
                    split, label = "test", "defect"
                    cv2.imwrite(str(cat_dir / "ground_truth/defect" / f"{s.path.stem}_t{i:02d}_mask.png"), t.mask)
                elif s.is_defect:
                    split, label = "test", "good"
                else:
                    split = "test" if s.path in test_normal else "train"
                    label = "good"
                cv2.imwrite(str(cat_dir / split / label / name), t.image)
                counts[f"{split}/{label}"] += 1
                records.append(
                    TileRecord(name, split, label, s.path.name, s.fabric, s.defect_code, t.x, t.y, t.defect_pixels)
                )

        with open(cat_dir / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(TileRecord.__dataclass_fields__))
            w.writeheader()
            w.writerows(asdict(r) for r in records)
        summary[category] = dict(counts)

    return summary
