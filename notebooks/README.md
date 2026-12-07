# Notebooks

Run these in Google Colab, in order.

| Notebook | Phase | Purpose |
|---|---|---|
| [`01_data_prep.ipynb`](01_data_prep.ipynb) | 1 | Download MVTec carpet and AITEX, tile AITEX, check loading with anomalib |
| [`02_baselines.ipynb`](02_baselines.ipynb) | 2 | Train PaDiM, PatchCore, EfficientAD-S on carpet + AITEX; AUROC/AUPRO, speed, size, heatmaps (L4 GPU) |
| `03_own_data.ipynb` | 3 | Cross-dataset evaluation on phone-captured knit fabric |
| `04_export.ipynb` | 4 | Lightweight backbone, TFLite export, INT8 quantization |
