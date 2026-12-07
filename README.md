# KnitSense

**On-device knitted fabric defect detection for smartphones, trained only on defect-free fabric.**

KnitSense is a fabric quality-control assistant for knitted (greige) fabric. You point a phone camera at the fabric and get a defect heatmap with a pass/fail verdict, fully offline, with no server needed.

> Status: 🚧 Phase 1 — data preparation ([notebook](notebooks/01_data_prep.ipynb))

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
| Mobile | MobileNetV3 / EfficientNet-Lite backbone → ONNX → TFLite INT8 |
| App | Flutter, on-device inference, heatmap overlay, local inspection history |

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
- [ ] Phase 1 — Data preparation
- [ ] Phase 2 — Baseline models
- [ ] Phase 3 — Own phone-captured knit dataset
- [ ] Phase 4 — Mobile-ready model (quantization + on-phone benchmarks)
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
