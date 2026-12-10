# CrowdSense — Model Comparison & Benchmark Report

Evaluated on the **ShanghaiTech Part A official test set (182 images)**.

## Overall Performance

| Model Architecture | MAE ↓ | RMSE ↓ | MAPE (%) ↓ | Median AE ↓ | Pearson r ↑ | Status |
|---|---|---|---|---|---|---|
| **Constant-Mean Baseline** | 303.5 | 368.69 | ~70.4% | ~254.0 | 0.0000 | Heuristic Baseline |
| **MCNN (Multi-Column CNN)** | 205.83 | 302.98 | 58.28% | 139.92 | 0.5515 | Baseline Checkpoint |
| **CSRNet (VGG16 + Dilated Convs)** | **85.04** | **129.18** | **21.97%** | **61.14** | **0.9393** | **Evaluated (Active)** |

---

## Error Analysis Across Crowd Density Regimes (CSRNET)

| Density Regime | GT Headcount Range | Samples (N) | Mean GT | Mean Pred | Regime MAE | Regime RMSE | Regime MAPE |
|---|---|---|---|---|---|---|---|
| **Low Density** | 0 – 200 | 43 | 143.9 | 168.7 | 39.59 | 53.65 | 31.1% |
| **Medium Density** | 200 – 500 | 94 | 323.9 | 317.9 | 63.32 | 81.42 | 19.6% |
| **High Density** | 500 – 1,000 | 27 | 692.7 | 593.8 | 119.32 | 145.17 | 16.9% |
| **Extreme Congestion** | 1,000+ | 18 | 1290.1 | 1083.6 | 255.61 | 309.22 | 20.0% |

### Key Diagnostic Takeaways
1. **Low & Medium Regimes (0–500):** Mean GT 323.9 vs Mean Pred 317.9 in the 200–500 regime (MAE 63.32).
2. **Extreme Regimes (1,000+):** Mean GT 1290.1 vs Mean Pred 1083.6 (MAE 255.61).
