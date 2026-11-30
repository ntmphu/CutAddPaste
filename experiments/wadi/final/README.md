# WADI – Table 3 (bản cuối)

Code tác giả (generator gốc, config WADI gốc), môi trường thư viện thời paper (torch 1.10.2, numpy 1.22.1, pandas 1.1.4, scikit-learn 1.0.2, scipy 1.7.3, merlion 1.1.1), seed 0–9, chấm trên toàn bộ 10.799 window test. F1 tính bằng %, mean ± std (ddof=1); t = Welch t so với paper (10 lần chạy).

| Phương pháp | RPA F1 | Paper | t | PA F1 | Paper | t | PW F1 | Aff F1 | ROC-AUC | Collapse |
|---|---|---|---|---|---|---|---|---|---|---|
| CutAddPaste | 25.44 ± 6.26 | 26.58 ± 3.47 | -0.51 | 62.54 ± 12.98 | 65.20 ± 10.15 | -0.51 | 18.72 ± 9.30 | 71.54 ± 2.15 | 0.533 | 0/10 |
| PointAdd | 12.67 ± 6.57 | 7.18 ± 4.11 | +2.24 | 42.12 ± 13.66 | 34.04 ± 16.24 | +1.20 | 18.49 ± 6.22 | 70.70 ± 0.29 | 0.593 | 10/10 |
| TrendAdd | 14.89 ± 9.61 | 14.65 ± 5.81 | +0.07 | 71.76 ± 6.99 | 76.31 ± 5.15 | -1.66 | 33.40 ± 8.08 | 76.27 ± 3.12 | 0.649 | 0/10 |
| Cutout | 7.75 ± 8.14 | 11.87 ± 8.70 | -1.09 | 29.56 ± 16.61 | 35.59 ± 11.05 | -0.95 | 14.84 ± 4.86 | 71.32 ± 1.58 | 0.503 | 0/10 |
| Same-CutPaste | 8.80 ± 8.56 | 9.60 ± 8.10 | -0.21 | 38.67 ± 16.86 | 34.29 ± 14.39 | +0.62 | 18.05 ± 6.41 | 70.90 ± 0.84 | 0.601 | 10/10 |
| Diff-CutPaste | 22.19 ± 4.43 | 23.36 ± 5.83 | -0.51 | 61.65 ± 10.94 | 59.57 ± 5.43 | +0.54 | 19.53 ± 6.22 | 71.51 ± 1.72 | 0.570 | 0/10 |
| SameCAP | 24.27 ± 11.39 | 19.83 ± 7.61 | +1.02 | 54.36 ± 17.45 | 50.46 ± 16.40 | +0.52 | 19.01 ± 6.62 | 70.81 ± 0.48 | 0.543 | 0/10 |

- 13/14 so sánh có |t| < 2.1; ngoại lệ: RPA của PointAdd (t = +2.24). Tương quan thứ hạng RPA với paper (Spearman): 0.82.
- CutAddPaste trùng từng con số với lần chạy độc lập của nhóm SWaT trên Modal (cùng môi trường, seed 0–9).
- Collapse = train loss cuối > 0.69 (ln 2). ROC-AUC chỉ 0.50–0.65: checkpoint và ngưỡng đều được chọn bằng nhãn test.
- Chấm theo code mới nhất của tác giả (80% test bị xáo, cột `native_*`): CutAddPaste RPA 18.94, PA 19.99.
- Chi tiết: `wadi_final_results.json` (tóm tắt, môi trường, hash, 70 run kèm loss từng epoch) và `wadi_final_per_run.csv`.
- Tái lập: `experiments/wadi/WADI_Final.ipynb` trên Kaggle (GPU T4 x2, Internet bật, dataset `giovannimonco/wadi-data`).
