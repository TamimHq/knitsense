"""Cut large images (and their masks) into fixed-size square tiles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Tile:
    image: np.ndarray  # H x W (x C)
    mask: np.ndarray | None  # H x W, uint8 {0, 255}
    x: int
    y: int
    defect_pixels: int


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    """Start offsets along one axis. The last tile is snapped to the edge so nothing is lost."""
    if length < tile:
        return []
    pos = list(range(0, length - tile + 1, stride))
    if pos[-1] != length - tile:
        pos.append(length - tile)
    return pos


def tile_image(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    tile: int = 256,
    stride: int | None = None,
) -> list[Tile]:
    """Split ``image`` (and optional binary ``mask``) into ``tile`` x ``tile`` patches."""
    stride = stride or tile
    h, w = image.shape[:2]
    if mask is not None and mask.shape[:2] != (h, w):
        raise ValueError(f"mask shape {mask.shape[:2]} != image shape {(h, w)}")

    tiles = []
    for y in tile_positions(h, tile, stride):
        for x in tile_positions(w, tile, stride):
            img_t = image[y : y + tile, x : x + tile]
            if mask is not None:
                m = (mask[y : y + tile, x : x + tile] > 0).astype(np.uint8) * 255
                n = int((m > 0).sum())
            else:
                m, n = None, 0
            tiles.append(Tile(img_t, m, x, y, n))
    return tiles


def dark_fraction(tile_img: np.ndarray, threshold: int = 15) -> float:
    """Fraction of near-black pixels (e.g. outside the fabric edge)."""
    gray = tile_img if tile_img.ndim == 2 else tile_img.mean(axis=2)
    return float((gray < threshold).mean())
