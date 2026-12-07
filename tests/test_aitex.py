"""Tests for tiling and AITEX conversion, using a small synthetic AITEX-like folder."""

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from knitsense.data.aitex import convert_aitex, index_strips
from knitsense.data.tiling import is_background, tile_image, tile_positions

H, W = 256, 4096


def _strip(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(60, 200, size=(H, W), dtype=np.uint8)


@pytest.fixture
def fake_aitex(tmp_path: Path) -> Path:
    root = tmp_path / "raw"
    d, n, m = root / "Defect_images", root / "NODefect_images", root / "Mask_images"
    d.mkdir(parents=True)
    m.mkdir()
    # defect-free strips nested in per-fabric sub-folders, like the real archive
    for fab in ("00", "01"):
        sub = n / f"fabric-{fab}"
        sub.mkdir(parents=True)
        for i in range(5):
            cv2.imwrite(str(sub / f"{i:04d}_000_{fab}.png"), _strip(i))

    # defect strip with one mask: defect in tile 3 only
    cv2.imwrite(str(d / "0100_002_00.png"), _strip(100))
    mk = np.zeros((H, W), np.uint8)
    mk[100:120, 3 * 256 + 10 : 3 * 256 + 40] = 255
    cv2.imwrite(str(m / "0100_002_00_mask.png"), mk)

    # defect strip with two mask files: defects in tiles 0 and 15
    cv2.imwrite(str(d / "0101_019_01.png"), _strip(101))
    m1 = np.zeros((H, W), np.uint8)
    m1[5:30, 5:30] = 255
    m2 = np.zeros((H, W), np.uint8)
    m2[5:30, W - 30 : W - 5] = 255
    cv2.imwrite(str(m / "0101_019_01_mask1.png"), m1)
    cv2.imwrite(str(m / "0101_019_01_mask2.png"), m2)

    # defect strip without a mask -> must be skipped
    cv2.imwrite(str(d / "0102_006_00.png"), _strip(102))

    # defect strip whose left half is black (outside the fabric)
    dark = _strip(103)
    dark[:, :2048] = 0
    cv2.imwrite(str(d / "0103_002_01.png"), dark)
    mk = np.zeros((H, W), np.uint8)
    mk[50:60, 3000:3010] = 255
    cv2.imwrite(str(m / "0103_002_01_mask.png"), mk)
    # defect-free strip whose left 4 tiles are white (outside the fabric), like real AITEX
    white = _strip(104)
    white[:, :1024] = 255
    cv2.imwrite(str(n / "fabric-00" / "0104_000_00.png"), white)

    # defect-free strip with a non-standard name -> fabric "unknown"
    cv2.imwrite(str(n / "fabric-01" / "extra_strip.png"), _strip(105))
    return root


def test_background_detection():
    from knitsense.data.tiling import is_background

    fabric = _strip(1)[:256, :256]
    assert not is_background(fabric)
    assert is_background(np.full((256, 256), 255, np.uint8))  # white
    assert is_background(np.zeros((256, 256), np.uint8))  # black
    assert is_background(np.full((256, 256), 128, np.uint8))  # flat grey, no texture
    half = fabric.copy()
    half[:, :200] = 255
    assert is_background(half)  # mostly white edge tile


def test_tile_positions_cover_edges():
    assert tile_positions(4096, 256, 256) == list(range(0, 4096, 256))
    assert tile_positions(600, 256, 256) == [0, 256, 344]  # last tile snapped to edge
    assert tile_positions(100, 256, 256) == []


def test_tile_image_counts_and_mask():
    img = np.zeros((H, W), np.uint8)
    mask = np.zeros((H, W), np.uint8)
    mask[0:10, 0:10] = 1
    tiles = tile_image(img, mask, 256)
    assert len(tiles) == 16
    assert tiles[0].defect_pixels == 100
    assert all(t.defect_pixels == 0 for t in tiles[1:])
    assert set(np.unique(tiles[0].mask)) <= {0, 255}


def test_index_matches_masks(fake_aitex):
    strips = {s.path.name: s for s in index_strips(fake_aitex)}
    assert len(strips) == 16
    assert strips["extra_strip.png"].fabric == "unknown"
    assert len(strips["0101_019_01.png"].mask_paths) == 2
    assert strips["0102_006_00.png"].mask_paths == []
    assert strips["0003_000_01.png"].fabric == "01"
    assert not strips["0003_000_01.png"].is_defect


def test_convert_all(fake_aitex, tmp_path):
    out = tmp_path / "out"
    summary = convert_aitex(fake_aitex, out, test_fraction=0.2)["all"]

    assert summary["skipped_no_mask"] == 1
    assert summary["test/defect"] == 4  # tile 3; tiles 0 & 15; one tile on the dark strip
    assert summary["dropped_background"] == 8 + 4  # dark half + white quarter
    # 12 defect-free strips -> 2 test + 10 train; one of them has only 12 fabric tiles
    assert summary["train/good"] + summary["test/good"] - (15 + 14 + 7) == 11 * 16 + 12

    cat = out / "all"
    for p in (cat / "train/good").glob("*.png"):
        assert not is_background(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))

    cat = out / "all"
    defects = sorted(p.stem for p in (cat / "test/defect").glob("*.png"))
    masks = sorted(p.stem.removesuffix("_mask") for p in (cat / "ground_truth/defect").glob("*.png"))
    assert defects == masks  # every defect tile has its mask
    assert "0100_002_00_t03" in defects
    assert {"0101_019_01_t00", "0101_019_01_t15"} <= set(defects)

    for p in (cat / "test/defect").glob("*.png"):
        assert cv2.imread(str(p)).shape[:2] == (256, 256)


def test_no_strip_leaks_between_train_and_test(fake_aitex, tmp_path):
    out = tmp_path / "out"
    convert_aitex(fake_aitex, out)
    with open(out / "all/manifest.csv") as f:
        rows = list(csv.DictReader(f))
    train_src = {r["source"] for r in rows if r["split"] == "train"}
    test_src = {r["source"] for r in rows if r["split"] == "test"}
    assert train_src and test_src
    assert not train_src & test_src


def test_per_fabric_categories(fake_aitex, tmp_path):
    summary = convert_aitex(fake_aitex, tmp_path / "out", per_fabric=True)
    assert set(summary) == {"fabric_00", "fabric_01"}  # "unknown" strip left out
    assert summary["fabric_00"]["test/defect"] == 1
    assert summary["fabric_01"]["test/defect"] == 3


def test_split_is_reproducible(fake_aitex, tmp_path):
    a = convert_aitex(fake_aitex, tmp_path / "a", seed=7)
    b = convert_aitex(fake_aitex, tmp_path / "b", seed=7)
    assert a == b
    ta = sorted(p.name for p in (tmp_path / "a/all/test/good").glob("*"))
    tb = sorted(p.name for p in (tmp_path / "b/all/test/good").glob("*"))
    assert ta == tb
