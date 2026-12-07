"""Download and extract dataset archives (resumable, skip-if-present)."""

from __future__ import annotations

import tarfile
import zipfile
from pathlib import Path

import requests
from tqdm.auto import tqdm

MVTEC_BASE = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection"
MVTEC_CARPET_URL = f"{MVTEC_BASE}/carpet.tar.xz"

# The original AITEX server (newweb.aitex.es) now returns 401 Unauthorized.
# This Kaggle mirror keeps the original Defect_images / NODefect_images / Mask_images layout.
AITEX_KAGGLE = "nexuswho/aitex-fabric-image-database"


def download(url: str, dest: str | Path, chunk: int = 1 << 20) -> Path:
    """Download ``url`` to ``dest``. Skips if the file already exists with the full size."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        if dest.exists() and (total == 0 or dest.stat().st_size == total):
            print(f"✓ already downloaded: {dest.name}")
            return dest
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for block in r.iter_content(chunk):
                f.write(block)
                bar.update(len(block))
    tmp.rename(dest)
    return dest


def extract(archive: str | Path, out_dir: str | Path) -> Path:
    """Extract .tar.xz / .tar.gz / .tar / .zip / .7z archives into ``out_dir``."""
    archive, out_dir = Path(archive), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    if name.endswith((".tar.xz", ".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as t:
            t.extractall(out_dir, filter="data")
    elif name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(out_dir)
    elif name.endswith(".7z"):
        import py7zr  # imported lazily: only needed for AITEX

        with py7zr.SevenZipFile(archive, "r") as z:
            z.extractall(out_dir)
    else:
        raise ValueError(f"Unknown archive type: {archive}")
    print(f"✓ extracted {archive.name} → {out_dir}")
    return out_dir


def download_aitex() -> Path:
    """Download AITEX from the Kaggle mirror (cached by kagglehub). Returns the dataset folder.

    Public datasets usually download without credentials. If Kaggle asks for them, add
    KAGGLE_USERNAME and KAGGLE_KEY as Colab secrets (key icon in the left sidebar).
    """
    import kagglehub

    path = Path(kagglehub.dataset_download(AITEX_KAGGLE))
    print(f"✓ AITEX at {path}")
    return path
