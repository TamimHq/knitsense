# Notebooks

Run these in Google Colab, in order.

| Notebook | Phase | Purpose |
|---|---|---|
| [`01_data_prep.ipynb`](01_data_prep.ipynb) | 1 | Download MVTec carpet and AITEX, tile AITEX, check loading with anomalib |
| [`02_baselines.ipynb`](02_baselines.ipynb) | 2 | Train PaDiM, PatchCore, EfficientAD-S on carpet + AITEX; AUROC/AUPRO, speed, size, heatmaps (L4 GPU) |
| `03_own_data.ipynb` | 3 | Cross-dataset evaluation on phone-captured knit fabric |
| [`04_mobile_model.ipynb`](04_mobile_model.ipynb) | 4 | PaDiM-Lite sweep (backbone × channels × shared/per-position covariance), few-shot curve, ONNX export (fp32/fp16/int8) |
