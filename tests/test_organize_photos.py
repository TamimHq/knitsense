"""Tests for tools/organize_photos.py: layout, numbering on re-runs, metadata, quality flags."""

import csv
import importlib.util
import shutil
from pathlib import Path

import cv2
import numpy as np

spec = importlib.util.spec_from_file_location("organize_photos", Path(__file__).parents[1] / "tools/organize_photos.py")
org = importlib.util.module_from_spec(spec)
spec.loader.exec_module(org)


def _knit(blur=False, bright=False):
    y, x = np.mgrid[0:1600, 0:2000]
    img = np.clip(128 + 40 * np.sin(x / 3.0) * np.sin(y / 4.0), 0, 255).astype(np.uint8)
    if blur:
        img = cv2.GaussianBlur(img, (31, 31), 8)
    if bright:
        img = np.clip(img.astype(int) + 140, 0, 255).astype(np.uint8)
    return img


def _save(p: Path, img):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), img)


def _rows(out):
    with open(out / "metadata.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_layout_metadata_and_rerun(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "out"
    fab = raw / "Single Jersey Grey"
    for roll in ("r01", "r02"):
        for i in range(3):
            _save(fab / "good" / roll / f"IMG_{i}.jpg", _knit())
    _save(fab / "good" / "r02" / "IMG_blur.jpg", _knit(blur=True))
    _save(fab / "defect" / "hole" / "a.jpg", _knit())
    _save(fab / "defect" / "oil" / "b.jpg", _knit(bright=True))

    assert org.main([str(raw), str(out), "--camera", "iso100_s1-15_wb4500", "--date", "2026-12-15"]) == 0
    files = sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*.jpg"))
    assert "single_jersey_grey/good/r01_003.jpg" in files and "single_jersey_grey/good/r02_004.jpg" in files
    assert {"single_jersey_grey/defect/hole_001.jpg", "single_jersey_grey/defect/oil_001.jpg"} <= set(files)

    rows = {r["file"]: r for r in _rows(out)}
    assert len(rows) == 9
    assert rows["single_jersey_grey/defect/hole_001.jpg"]["defect_type"] == "hole"
    assert rows["single_jersey_grey/good/r01_001.jpg"]["roll"] == "r01"
    assert rows["single_jersey_grey/good/r01_001.jpg"]["camera"] == "iso100_s1-15_wb4500"
    assert "overexposed" in rows["single_jersey_grey/defect/oil_001.jpg"]["flags"]
    report = (out / "quality_report.csv").read_text()
    assert "blurry" in report and "overexposed" in report

    # re-run: originals unchanged, old photos skipped, new photo continues the numbering
    shutil.copy(fab / "good" / "r01" / "IMG_0.jpg", fab / "good" / "r01" / "IMG_new.jpg")
    assert org.main([str(raw), str(out)]) == 0
    rows = {r["file"]: r for r in _rows(out)}
    assert len(rows) == 10
    assert rows["single_jersey_grey/good/r01_004.jpg"]["source_name"] == "good/r01/IMG_new.jpg"
    assert (fab / "good" / "r01" / "IMG_0.jpg").exists()
