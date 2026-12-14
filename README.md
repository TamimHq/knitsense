# KnitSense

**On-device knitted fabric defect detection for smartphones, trained only on defect-free fabric.**

KnitSense is a fabric quality-control assistant for knitted (greige) fabric. You point a phone camera at the fabric and get a defect heatmap with a pass/fail verdict, fully offline, with no server needed.

> Status: 🚧 Phase 3 — own phone-captured knit dataset

## Why

- **Defect data is scarce.** Real factories have plenty of good fabric but few labelled defects. KnitSense uses **unsupervised anomaly detection**: the model learns what *normal* knit texture looks like and flags anything that deviates, including defect types it has never seen.
- **Knit ≠ woven.** Most public fabric datasets are woven fabric. This project focuses on **single jersey knit** and evaluates on real knit data from Bangladesh.
- **Inspection without infrastructure.** Small RMG units rarely have machine-vision systems. A quantized model that runs on a mid-range phone can make basic automated inspection available to them.

## Approach

| Stage | What |
|---|---|
| Models | PaDiM, EfficientAD-S, PatchCore (reference upper bound) via [anomalib](https://github.com/open-edge-platform/anomalib) |
| Training | Defect-free images only; tiled 256×256 inputs |
| Evaluation | Image AUROC, pixel AUROC, cross-dataset transfer (public → own phone data → BDFD9) |
| Mobile | PaDiM-Lite: pruned MobileNetV3 backbone, 50 channels → ONNX (fp32) for ONNX Runtime |
| App | Flutter, on-device inference, heatmap overlay, local inspection history |

## Results so far (Phase 2)

Image AUROC, models trained only on defect-free tiles ([full table](results/baselines.md)):

| | carpet | AITEX all fabrics | AITEX per fabric (01–04) | CPU ms/tile | size |
|---|---:|---:|---:|---:|---:|
| PaDiM | 0.972 | 0.644 | 0.65–0.93 | ~70–120 | 177 MB |
| PatchCore | 0.988 | 0.732 | 0.56–0.92 | ~200–230* | 220–260 MB* |
| EfficientAD | 0.998 | 0.670 | 0.54–0.83 | ~580–940 | 32 MB |

\* per-fabric models. Key finding: **one model per fabric** beats one shared model, and **PaDiM** matches PatchCore per fabric at a fraction of the cost, so it's the candidate for the phone.

**Phone model (Phase 4, [details](results/mobile_model.md)):** PaDiM rebuilt with a pruned MobileNetV3 and 50 feature channels: **45 MB instead of 177 MB, and more accurate** (0.826 vs 0.788 mean AUROC on AITEX fabrics 01–04). Learns a fabric from as few as **5 good tiles** (0.78). Exported to ONNX with identical outputs, **20 ms per tile** on a single CPU thread. A compact hybrid variant is **4.9 MB** (0.770).

## Target defects

Holes · drop stitches · needle/vertical lines · oil & dirt stains · slubs · barre

## Repository layout

```
knitsense/
├── notebooks/   # Colab notebooks (data prep, training, evaluation, export)
├── src/knitsense/  # reusable Python code (datasets, tiling, metrics, export)
├── data/        # download scripts and dataset notes (no images committed)
├── results/     # metrics tables and sample heatmaps
├── app/         # Flutter mobile app
└── docs/        # roadmap and technical notes
```

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md).

- [x] Phase 0 — Setup
- [x] Phase 1 — Data preparation
- [x] Phase 2 — Baseline models
- [ ] Phase 3 — Own phone-captured knit dataset
- [x] Phase 4 — Mobile-ready model (PaDiM-Lite, ONNX export; on-phone benchmark in Phase 5)
- [ ] Phase 5 — Flutter app
- [ ] Phase 6 — Release & write-up

## Quick start

```bash
pip install -e ".[dev]"
pytest            # tiling + AITEX conversion tests
```

Then open [`notebooks/01_data_prep.ipynb`](notebooks/01_data_prep.ipynb) in Colab.

## Datasets

See [data/README.md](data/README.md) for sources, licenses and how each one is used.

## License

Code is released under the MIT License. Datasets keep their own licenses; several are **non-commercial**, so check each one before reuse.

## Author

**Md Tamim Haque** — [tamimportfolio.com](https://tamimportfolio.com) · [LinkedIn](https://linkedin.com/in/tamimhaque) · [GitHub](https://github.com/TamimHq)
