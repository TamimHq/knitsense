# Phase 4: a phone-sized model (PaDiM-Lite)

PaDiM rebuilt as one exportable graph (`src/knitsense/padim_lite.py`), swept over backbone × feature channels × covariance mode. Trained on defect-free tiles only; image AUROC unless noted. NVIDIA L4 for fitting, CPU latency = PyTorch, 4 threads, Colab CPU.

## Sweep (mean over AITEX fabrics 01–04)

| config | size MB | fabric profile MB | CPU ms | fit s | carpet | fabrics mean | pixel AUROC | 01 | 02 | 03 | 04 |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| effl0-d50-shared | 2.88 | 0.01 | 21.7 | 0.41 | 0.959 | 0.693 | 0.926 | 0.926 | 0.550 | 0.626 | 0.670 |
| effl0-d100-shared | 2.91 | 0.04 | 22.5 | 0.46 | 0.962 | 0.707 | 0.939 | 0.929 | 0.562 | 0.656 | 0.682 |
| mnv3-d50-shared | 3.23 | 0.01 | 22.1 | 0.40 | 0.936 | 0.705 | 0.916 | 0.928 | 0.565 | 0.615 | 0.711 |
| mnv3-d100-shared | 3.26 | 0.04 | 22.5 | 0.40 | 0.956 | 0.736 | 0.934 | 0.930 | 0.596 | 0.637 | 0.781 |
| effl0-d50-hybrid | 3.70 | 0.83 | ‡ | 0.66 | 0.972 | 0.754 | 0.946 | 0.936 | 0.587 | 0.727 | 0.765 |
| mnv3-d50-hybrid | 4.05 | 0.83 | ‡ | 0.83 | 0.966 | 0.758 | 0.931 | 0.923 | 0.594 | 0.700 | 0.815 |
| effl0-d100-hybrid | 4.55 | 1.68 | ‡ | 0.90 | 0.974 | 0.752 | 0.951 | 0.934 | 0.583 | 0.753 | 0.737 |
| **mnv3-d100-hybrid** | **4.90** | **1.68** | ‡ | 0.74 | 0.967 | **0.770** | 0.941 | 0.928 | 0.606 | 0.715 | 0.830 |
| r18-d50-shared | 11.16 | 0.01 | 26.0 | 0.40 | 0.960 | 0.688 | 0.905 | 0.826 | 0.568 | 0.643 | 0.715 |
| r18-d100-shared | 11.19 | 0.04 | 26.4 | 0.41 | 0.912 | 0.686 | 0.929 | 0.878 | 0.549 | 0.659 | 0.657 |
| r18-d50-hybrid | 11.98 | 0.83 | ‡ | 0.78 | 0.956 | 0.708 | 0.933 | 0.837 | 0.574 | 0.696 | 0.724 |
| r18-d100-hybrid | 12.83 | 1.68 | ‡ | 0.93 | 0.940 | 0.714 | 0.944 | 0.890 | 0.574 | 0.707 | 0.684 |
| effl0-d50-perpos | 44.65 | 41.8 | 47.2 | 0.61 | 0.996 | 0.810 | 0.953 | 0.931 | 0.648 | 0.824 | 0.835 |
| **mnv3-d50-perpos** | **45.00** | 41.8 | **47.7** | 0.60 | 0.984 | **0.826** | 0.947 | 0.935 | 0.664 | 0.798 | 0.908 |
| r18-d50-perpos | 52.93 | 41.8 | 51.3 | 0.58 | 0.974 | 0.780 | 0.947 | 0.885 | 0.588 | 0.820 | 0.826 |
| effl0-d100-perpos | 168.35 | 165 | 61.6 | 1.18 | 0.996 | 0.808 | 0.956 | 0.927 | 0.633 | 0.833 | 0.838 |
| mnv3-d100-perpos | 168.70 | 165 | 63.2 | 1.10 | 0.982 | 0.831 | 0.952 | 0.937 | 0.670 | 0.809 | 0.909 |
| r18-d100-perpos (original PaDiM) | 176.63 | 165 | 66.4 | 1.11 | 0.977 | 0.788 | 0.958 | 0.921 | 0.586 | 0.824 | 0.821 |

‡ Hybrid CPU times were measured in a later session with a heavily shared Colab CPU (the same session's ONNX 4-thread time was 77 ms vs 24 ms before) and are not comparable; by construction hybrid costs about the same as shared.

Rule: smallest config within 0.02 of the best mean AUROC → **mnv3-d50-perpos**.

## Few-shot: training tiles vs mean image AUROC (fabrics 01–04, 3 random draws)

| good tiles | mnv3-d50-perpos | r18-d100-perpos (original) |
|--:|--:|--:|
| 5 | 0.780 | 0.717 |
| 10 | 0.785 | 0.739 |
| 20 | 0.787 | 0.748 |
| 50 | 0.790 | 0.763 |
| 100 | 0.819 | 0.774 |
| all (~190–260) | 0.826 | 0.788 |

## Export (mnv3-d50-perpos, fabric_01 profile)

Re-measured 2026-12-14 after PR #1 (separable blur, batched MatMul) and the switch to dynamic int8. Colab T4 runtime, ONNX Runtime CPU, 1 thread (the machine has 2 CPU cores, so 4-thread numbers are oversubscribed and not shown).

| variant | size MB | image AUROC | pixel AUROC | score corr. vs PyTorch | ms/tile, 1 thread | before fixes |
|:--|--:|--:|--:|--:|--:|--:|
| PyTorch | 44.97 | 0.935 | 0.979 | 1.000 | | |
| **ONNX fp32** | 44.97 | **0.935** | 0.979 | 1.000 | **20.3** | 50.0 |
| ONNX fp16 | 43.42 | 0.936 | 0.979 | 1.000 | 22.1 | 49.2 |
| ONNX int8 (dynamic) | 42.74 | 0.851 | 0.954 | 0.919 | 52.6 | 223 (AUROC 0.50) |

> **Update 2026-12-14:** PR #1 found that the int8 collapse came from quantizing the final blur `Conv` (every map clipped at the calibration maximum, all scores tied), and made the scoring head about **3× faster** with identical outputs (separable blur, batched MatMul; per-position fp32 35 → 11 ms on one test CPU thread). Follow-up check: with the blur excluded, *static* int8 still clips defect activations inside the backbone, because calibration sees only defect-free tiles (fp32 defect score 16.2 → static int8 2.7, the same as good tiles). Static int8 is fundamentally unsuited to anomaly detection. `to_int8` now uses **dynamic** int8 (ranges measured per image), which keeps defect scores intact (16.9) at the same file size, but is still ~2.5× slower than fp32 on x86. The export table above is the re-measured result on the real model: fp32 2.5× faster with identical accuracy; dynamic int8 no longer collapses but loses 0.08 AUROC and is slower, so it is not used.

## Findings

1. **Smaller and better.** MobileNetV3 with 50 channels (45 MB) beats the original PaDiM (177 MB): 0.826 vs 0.788 mean AUROC, and runs faster on CPU (48 vs 66 ms).
2. **Few-shot works.** With only **5** good tiles the phone model matches the original PaDiM trained on all tiles (0.78 vs 0.79), and fits in under a second. This makes "teach a new fabric from a few photos" practical.
3. **ONNX fp32 export is exact** (identical scores) at **20 ms/tile on one CPU thread** after PR #1. fp16 saves almost nothing here (the covariance stays fp32 by design). int8 must be dynamic, not calibrated (see update above); even then it loses 0.08 AUROC, is 2.5× slower and only 5% smaller. Ship **fp32**.
4. **One shared covariance is not enough on AITEX.** It matches per-position on carpet and fabric 01, but drops to ~0.70 on fabrics 02–04 while pixel AUROC stays high (0.93): defects are still found, but good tiles get higher maxima.
   **Hybrid** (per-position mean + one shared covariance) recovers part of the gap: 0.736 → **0.770** (mnv3-d100, 4.9 MB, 1.7 MB per fabric profile). So position-dependent offsets from CNN padding are real, but the *covariance* also varies by position, which only the per-position model captures. On a uniform knit (fabric 01) all three modes score 0.92–0.94.
5. **Remaining false alarms are fabric edges (selvage) and bright marks**: unusual, but not labelled as defects in AITEX. Phone photos of the fabric interior should avoid most of these.

## Decision

- **Default phone model: `mnv3-d50-perpos`**: most accurate (0.826, above the original PaDiM), 45 MB, ONNX fp32.
- **Compact alternative: `mnv3-d100-hybrid`**: 10× smaller (4.9 MB, 1.7 MB per fabric profile) for about −0.06 AUROC; enough for uniform fabrics.
