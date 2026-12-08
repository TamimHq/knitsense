# Roadmap

## Phase 0 — Setup
- [x] Repository structure
- [ ] Colab environment with Google Drive storage
- [ ] Install anomalib and verify GPU
- [ ] Read PaDiM and EfficientAD papers

## Phase 1 — Data preparation
- [x] Download MVTec AD (carpet) and AITEX (AITEX via Kaggle mirror)
- [x] AITEX → 256×256 MVTec-format tiling code, split by strip, tested (`src/knitsense/data/aitex.py`)
- [x] Run conversion on the real AITEX data (247 strips; background-tile filter added after first run)
- [ ] Download BDFD9 and ISL-Knit as knit test sets (moved to Phase 3, manual Mendeley download)
- [x] Document sources, licenses and splits in `data/README.md`

## Phase 2 — Baseline models
- [x] Benchmark code + notebook (`src/knitsense/benchmark.py`, `02_baselines.ipynb`)
- [x] Train PaDiM, EfficientAD-S, PatchCore on carpet and AITEX
- [x] Report image AUROC, pixel AUROC, AUPRO, GPU/CPU latency, size (`results/baselines.md`)
- [ ] Save heatmap examples (aitex_all) to `results/`

## Phase 3 — Own phone-captured knit dataset
- [ ] Capture protocol (phone stand, fixed distance, even light)
- [ ] ~200–300 defect-free single jersey images
- [ ] ~50–100 images with handmade defects, labelled
- [ ] Cross-dataset tests: public → own, own → own, own → BDFD9

## Phase 4 — Mobile-ready model
- [x] PaDiM-Lite: exportable PaDiM with mobile backbones + shared covariance (`src/knitsense/padim_lite.py`)
- [x] Sweep backbone × channels × covariance on carpet + fabrics 01–04 (`results/mobile_model.md`)
- [x] Hybrid covariance run: 0.770 at 4.9 MB (compact option); per-position stays default
- [x] ONNX export with fp16 / int8 variants (`src/knitsense/export.py`); ONNX Runtime runs on Android/iOS and from Flutter
- [x] Few-shot curve: 5 good tiles ≈ original PaDiM with all tiles
- [x] ONNX export check: fp32 exact, 24 ms/tile (4 CPU threads); int8 rejected
- [ ] On-phone benchmark: latency, memory (Phase 5, in the app)
- [x] Choose final model: mnv3-d50-perpos (default), mnv3-d100-hybrid (compact)
- [ ] Calibrate the PASS/FAIL threshold

## Phase 5 — Flutter app
- [ ] Capture / gallery screen
- [ ] Result screen: heatmap overlay, score, PASS/FAIL
- [ ] Inspection history (local storage)
- [ ] Settings: fabric profile, sensitivity
- [ ] On-device tiling and heatmap stitching, fully offline

## Phase 6 — Release & write-up
- [ ] README with demo GIF, architecture diagram, results tables
- [ ] APK on GitHub Releases
- [ ] Portfolio page and LinkedIn post

## Stretch
- [ ] "Teach a new fabric": fit PaDiM statistics on-device from ~20 good samples
- [ ] Technical report / arXiv preprint
