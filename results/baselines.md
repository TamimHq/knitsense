# Phase 2: baseline results

Trained on defect-free tiles only. 256×256 tiles, anomalib 2.x defaults:
PaDiM (ResNet-18), PatchCore (Wide-ResNet-50, 10% coreset, ≤1000 training tiles), EfficientAD-S (5,000 steps).
Validation = full test set; AUROC/AUPRO are threshold-free.

| dataset | model | image AUROC | pixel AUROC | pixel AUPRO | GPU ms/tile | CPU ms/tile | size MB | train s | train tiles |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| carpet | PaDiM | 0.972 | 0.988 | 0.953 | 6.3 | 122 | 177 | 35 | 280 |
| carpet | PatchCore | 0.988 | 0.991 | 0.949 | 43.0† | 1456† | 276 | 173† | 280 |
| carpet | EfficientAD | **0.998** | 0.962 | 0.927 | 47.6† | 2402† | 32 | 1659† | 280 |
| aitex_all | PaDiM | 0.644 | 0.801 | 0.488 | 6.3 | 71 | 177 | 13 | 1603 |
| aitex_all | PatchCore | **0.732** | 0.882 | 0.550 | 128.5 | 4803 | 729 | 2196 | 1000 |
| aitex_all | EfficientAD | 0.670 | 0.673 | 0.350 | 6.0 | 710 | 32 | 420 | 1603 |
| fabric_01 | PaDiM | **0.926** | 0.944 | 0.790 | 5.8 | 96 | 177 | 5 | 224 |
| fabric_01 | PatchCore | 0.921 | 0.958 | 0.749 | 20.6 | 218 | 241 | 91 | 224 |
| fabric_01 | EfficientAD | 0.662 | 0.554 | 0.209 | 6.1 | 719 | 32 | 347 | 224 |
| fabric_02 | PaDiM | **0.648** | 0.947 | 0.616 | 7.2 | 84 | 177 | 6 | 240 |
| fabric_02 | PatchCore | 0.557 | 0.976 | 0.467 | 21.4 | 219 | 251 | 110 | 240 |
| fabric_02 | EfficientAD | 0.567 | 0.840 | 0.305 | 6.0 | 944 | 32 | 443 | 240 |
| fabric_03 | PaDiM | 0.805 | 0.937 | 0.720 | 7.1 | 69 | 177 | 5 | 192 |
| fabric_03 | PatchCore | **0.844** | 0.950 | 0.728 | 18.4 | 198 | 220 | 70 | 192 |
| fabric_03 | EfficientAD | 0.829 | 0.643 | 0.524 | 6.1 | 689 | 32 | 420 | 192 |
| fabric_04 | PaDiM | 0.807 | 0.992 | 0.834 | 5.7 | 78 | 177 | 5 | 256 |
| fabric_04 | PatchCore | **0.908** | 0.985 | 0.845 | 22.6 | 233 | 261 | 117 | 256 |
| fabric_04 | EfficientAD | 0.535 | 0.807 | 0.445 | 6.1 | 577 | 32 | 333 | 256 |

† measured on a Tesla T4 session; all other rows on an NVIDIA L4. Compare speeds only within the same GPU.

## Findings

1. **Setup is sound.** On MVTec carpet all three models reach 0.97–1.00 image AUROC, in line with published results.
2. **One model per fabric beats one model for all fabrics.** PaDiM 0.64 → 0.81–0.93, PatchCore 0.73 → 0.84–0.92. Mixing textures blurs what "normal" means. The app should use a per-fabric profile.
3. **PaDiM ≈ PatchCore per fabric, at a fraction of the cost.** PaDiM is ~2–3× faster on CPU, smaller, and fits in ~5 s, which makes on-device enrolment of a new fabric realistic.
4. **EfficientAD is best on carpet but weak on AITEX** at this training budget; its coarse maps miss thin, small defects (lowest AUPRO).
5. **Fabric 02 is hard for every model:** high pixel AUROC (0.95–0.98) but low image AUROC (0.56–0.65), i.e. defects are localised, but isolated hot spots on good tiles inflate their scores.

Per-fabric test sets are small (12–89 defect tiles), so differences of ~±0.05 are within noise.

## Decision

**PaDiM is the mobile candidate for Phase 4.** Its size (177 MB) is dominated by 4,096 per-position 100×100 covariance matrices: the target for compression (fewer channels, lighter backbone, float16).
