"""Organise raw phone photos into the KnitSense dataset layout, write metadata.csv, check quality.

Input (you sort photos into folders, original file names are fine):

    knit_raw/
      single_jersey_grey/
        good/r01/*.jpg, good/r02/*.jpg, ...      one subfolder per roll
        defect/hole/*.jpg, defect/oil/*.jpg, ...  one subfolder per defect type
        hard_good/*.jpg                           optional

Output (copies; your originals are never changed):

    knit_photos/
      single_jersey_grey/
        good/r01_001.jpg ...
        defect/hole_001.jpg ...
        hard_good/hard_001.jpg ...
      metadata.csv
      quality_report.csv

Usage (Windows PowerShell or any terminal, from the repo folder):

    pip install opencv-python numpy
    python tools/organize_photos.py "D:/knit_raw" "D:/knit_photos" --camera "iso100_s1-15_wb4500" --light overhead

Run it again after adding more photos: files already copied are skipped.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png"}
DEFECT_TYPES = {"hole", "dropstitch", "needleline", "oil", "dirt", "slub", "barre", "lycra", "knot", "pulled", "other"}
FIELDS = ["file", "fabric_type", "label", "defect_type", "roll", "date", "light", "camera", "source_name", "width", "height", "sharpness", "clipped_white_pct", "clipped_black_pct", "flags", "notes"]


def images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXT) if folder.is_dir() else []


def quality(path: Path) -> dict:
    """Sharpness (variance of Laplacian on a 1024-px version) and clipped-pixel percentages."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"width": 0, "height": 0, "sharpness": 0, "clipped_white_pct": 0, "clipped_black_pct": 0, "flags": "unreadable"}
    h, w = img.shape
    scale = 1024 / max(h, w)
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img
    sharp = float(cv2.Laplacian(small, cv2.CV_64F).var())
    white = float((img >= 250).mean() * 100)
    black = float((img <= 5).mean() * 100)
    flags = []
    if min(h, w) < 1500:
        flags.append("low_resolution")
    if white > 2:
        flags.append("overexposed")
    if black > 2:
        flags.append("underexposed")
    return {"width": w, "height": h, "sharpness": round(sharp, 1), "clipped_white_pct": round(white, 2), "clipped_black_pct": round(black, 2), "flags": ";".join(flags)}


def plan(raw_fabric: Path) -> list[tuple[Path, str, str, str, str]]:
    """(source, label, defect_type, roll, new_stem) for every photo of one fabric type."""
    items = []
    good = raw_fabric / "good"
    if good.is_dir():
        loose = images(good)
        if loose:
            print(f"  ! {len(loose)} photo(s) directly in {good}: put them in a roll folder (good/r01/ ...). Using roll 'r00'.")
        rolls = [("r00", loose)] + [(d.name.lower(), images(d)) for d in sorted(good.iterdir()) if d.is_dir()]
        for roll, files in rolls:
            for i, f in enumerate(files, 1):
                items.append((f, "good", "", roll, f"{roll}_{i:03d}"))
    defect = raw_fabric / "defect"
    if defect.is_dir():
        if images(defect):
            print(f"  ! photos directly in {defect}: put them in a defect-type folder (defect/hole/ ...). Using type 'other'.")
        groups = [("other_loose", images(defect))] + [(d.name.lower(), images(d)) for d in sorted(defect.iterdir()) if d.is_dir()]
        for dtype, files in groups:
            name = "other" if dtype == "other_loose" else dtype
            if name not in DEFECT_TYPES:
                print(f"  ! unknown defect folder '{dtype}' (allowed: {', '.join(sorted(DEFECT_TYPES))}); kept as-is")
            for i, f in enumerate(files, 1):
                stem = f"{name}_{i:03d}" if dtype != "other_loose" else f"other_x{i:03d}"
                items.append((f, "defect", name, "", stem))
    for i, f in enumerate(images(raw_fabric / "hard_good"), 1):
        items.append((f, "hard_good", "", "", f"hard_{i:03d}"))
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path, help="folder with one subfolder per fabric type")
    ap.add_argument("out", type=Path, help="output folder (upload this to MyDrive/knitsense/knit_photos)")
    ap.add_argument("--camera", default="", help='fixed camera settings, e.g. "iso100_s1-15_wb4500"')
    ap.add_argument("--light", default="overhead", help="overhead | inspection_table | other")
    ap.add_argument("--date", default=dt.date.today().isoformat(), help="shooting date, YYYY-MM-DD")
    args = ap.parse_args(argv)

    fabrics = [d for d in sorted(args.raw.iterdir()) if d.is_dir()] if args.raw.is_dir() else []
    if not fabrics:
        print(f"No fabric folders found in {args.raw}")
        return 1

    meta_path = args.out / "metadata.csv"
    rows: dict[str, dict] = {}
    if meta_path.exists():
        with open(meta_path, newline="", encoding="utf-8") as f:
            rows = {r["file"]: r for r in csv.DictReader(f)}
    seen_sources = {(r["fabric_type"], r["source_name"]) for r in rows.values()}

    summary = []
    for fab in fabrics:
        ftype = fab.name.lower().replace(" ", "_")
        print(f"\n{ftype}")
        counts = {"good": 0, "defect": 0, "hard_good": 0, "flagged": 0, "skipped": 0}
        rolls, dtypes = set(), set()
        for src, label, dtype, roll, stem in plan(fab):
            rel_src = str(src.relative_to(fab)).replace("\\", "/")
            if (ftype, rel_src) in seen_sources:
                counts["skipped"] += 1
                continue
            # continue numbering after the photos already in the output (re-runs add r01_004, not r01_001_1)
            prefix = stem.rsplit("_", 1)[0]
            folder = args.out / ftype / label
            taken = [int(q.stem.rsplit("_", 1)[1]) for q in folder.glob(f"{prefix}_*") if q.stem.rsplit("_", 1)[1].isdigit()] if folder.is_dir() else []
            dst = folder / f"{prefix}_{max(taken, default=0) + 1:03d}{src.suffix.lower()}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            q = quality(dst)
            rel = str(dst.relative_to(args.out)).replace("\\", "/")
            rows[rel] = {"file": rel, "fabric_type": ftype, "label": label, "defect_type": dtype, "roll": roll, "date": args.date,
                         "light": args.light, "camera": args.camera, "source_name": rel_src, **q, "notes": ""}
            counts[label] += 1
            counts["flagged"] += bool(q["flags"])
            if roll:
                rolls.add(roll)
            if dtype:
                dtypes.add(dtype)
        summary.append((ftype, counts, rolls, dtypes))

    args.out.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(sorted(rows.values(), key=lambda r: r["file"]))

    # sharpness is relative: flag photos much blurrier than the median of their fabric type
    by_fabric: dict[str, list[float]] = {}
    for r in rows.values():
        by_fabric.setdefault(r["fabric_type"], []).append(float(r["sharpness"] or 0))
    blurry = []
    for r in rows.values():
        med = float(np.median(by_fabric[r["fabric_type"]]))
        if med > 0 and float(r["sharpness"] or 0) < 0.4 * med:
            blurry.append(r["file"])
    with open(args.out / "quality_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "problem"])
        for r in sorted(rows.values(), key=lambda r: r["file"]):
            probs = [p for p in r["flags"].split(";") if p] + (["blurry"] if r["file"] in blurry else [])
            if probs:
                w.writerow([r["file"], ";".join(probs)])

    print("\n=== Summary (new photos this run) ===")
    for ftype, c, rolls, dtypes in summary:
        print(f"{ftype:<24} good {c['good']:>3} ({len(rolls)} rolls) | defect {c['defect']:>3} ({len(dtypes)} types) | hard_good {c['hard_good']:>2} | flagged {c['flagged']} | already done {c['skipped']}")
    totals: dict[str, dict[str, int]] = {}
    for r in rows.values():
        totals.setdefault(r["fabric_type"], {"good": 0, "defect": 0, "hard_good": 0})[r["label"]] += 1
    print("\n=== Totals in dataset ===")
    for ftype, t in sorted(totals.items()):
        ok = "OK" if t["good"] >= 30 and t["defect"] >= 10 else "need >=30 good and >=10 defect"
        print(f"{ftype:<24} good {t['good']:>3} | defect {t['defect']:>3} | hard_good {t['hard_good']:>2} | {ok}")
    print(f"\nBlurry (much softer than the rest of their fabric type): {len(blurry)}")
    print(f"Wrote {meta_path} and {args.out / 'quality_report.csv'}. Check the report, retake flagged photos, then upload {args.out}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
