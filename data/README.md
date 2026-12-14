# Datasets

No images are committed to this repository. Download each dataset from its source and keep it in Google Drive (or a local `data/raw/` folder, which is git-ignored).

## Training / benchmarking (anomaly detection)

| Dataset | Link | Role | License note |
|---|---|---|---|
| MVTec AD (carpet) | https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads | Baseline benchmark | Non-commercial |
| AITEX / AFID | Kaggle mirror: https://www.kaggle.com/datasets/nexuswho/aitex-fabric-image-database (original aitex.es link now returns 401) · paper: https://doi.org/10.2478/aut-2019-0035 | Fabric benchmark | CC BY-NC-ND 4.0 |
| ZJU-Leaper | https://nico-zck.github.io/zju-leaper | Normal-only setting | Check source |
| Industrial Textile Dataset | https://huggingface.co/datasets/SimTho/IndustrialTextileDataset | Extra fabric benchmark | Check source |
| RAW-FABRID | https://data.mendeley.com/datasets/db6g85xsyg | Extra fabric benchmark | Check source |

## Knit-specific test sets

| Dataset | Link | Role |
|---|---|---|
| BDFD9 | https://data.mendeley.com/datasets/z49cc7zvfc/2 | Phone-captured knit/woven defects from Bangladeshi factories (YOLO boxes) |
| ISL-Knit | https://doaj.org/article/706c2c02d61f422eb8ea98d82547c8df | Knit fabric faults benchmark |
| TSFabrics | https://doi.org/10.1038/s41597-026-06748-9 | Circular knitting machine time-series data |
| Roboflow Knitting Defect Detection | https://universe.roboflow.com/cdls-workspace/knitting-defect-detection | Extra knit defect images |

## Other references

| Dataset | Link |
|---|---|
| FabriD | https://data.mendeley.com/datasets/vncdwps24r |
| FabricSpotDefect | https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11648198/ |
| TILDA | https://lmb.informatik.uni-freiburg.de/resources/datasets/tilda.en.html |

## Processed AITEX (Phase 1)

247 strips (141 defect-free, 106 defect) → 256×256 tiles, split by strip (seed 42). One defect strip has no mask and is skipped. Tiles that are mostly white/black background or flat are dropped (427).

| Category | train/good | test/good | test/defect |
|---|---:|---:|---:|
| all | 1603 | 1721 | 184 |
| fabric_00 | 184 | 123 | 8 |
| fabric_01 | 224 | 218 | 28 |
| fabric_02 | 240 | 609 | 39 |
| fabric_03 | 192 | 329 | 89 |
| fabric_04 | 256 | 212 | 12 |
| fabric_05 | 240 | 74 | 1 |
| fabric_06 | 256 | 153 | 7 |

Per-fabric results are reported only for fabrics 01–04 (enough defect tiles to evaluate).

MVTec carpet: 280 train/good · 28 test/good · 89 defect (color 19, cut 17, hole 17, metal_contamination 17, thread 19).

## Own dataset (Phase 3)

Phone-captured knit fabric (Honor 400 Pro, Pro mode, fixed ISO / shutter / white balance), one folder per fabric type.

1. Sort raw photos into `knit_raw/<fabric_type>/good/<roll>/`, `knit_raw/<fabric_type>/defect/<defect_type>/` and optionally `knit_raw/<fabric_type>/hard_good/`.
2. Run `python tools/organize_photos.py <knit_raw> <knit_photos> --camera iso100_s1-15_wb4500 --light overhead`. It copies and renames the photos, writes `metadata.csv`, and flags blurry, over- or underexposed and low-resolution photos in `quality_report.csv`. Re-running skips photos already done.
3. Retake flagged photos, then upload `knit_photos/` to `MyDrive/knitsense/knit_photos/`.

Statistics will be documented here once collected.
