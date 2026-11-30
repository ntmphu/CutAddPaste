# Sổ thí nghiệm

Không điền điểm paper vào cột kết quả thực nghiệm.
RPA F1 là metric chính; PA F1 là metric phụ. Dùng đơn vị phần trăm ở bảng tổng hợp.

## Mốc tham chiếu — Table 3, CutAddPaste

| Dataset | Paper RPA F1 (%) | Paper PA F1 (%) |
| --- | --- | --- |
| AIOps | 77.41 ± 0.96 | 84.68 ± 0.67 |
| UCR | 68.22 ± 1.55 | 81.95 ± 1.25 |
| SWaT | 45.86 ± 2.64 | 92.35 ± 1.03 |
| WADI | 26.58 ± 3.47 | 65.20 ± 10.15 |

Paper báo mean/std của 10 lần chạy; đây không phải khoảng sai số chấp nhận cho nhóm.
Nguồn: https://doi.org/10.1145/3637528.3671739

## Kết quả nhóm

| Run ID | Dataset / coverage | Commit | Config / seed | RPA F1 (%) | PA F1 (%) | Artifacts | Đã xác minh bởi |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `wadi-0to9-20261201-final` | WADI, đủ 7 phương pháp Table 3 × seed 0–9 (70 run) | `dataset/wadi` (generator tác giả `e5b5f20`) | `WADI_Configs.py` gốc / seed 0–9 | 25.44 ± 6.26 (CutAddPaste) | 62.54 ± 12.98 (CutAddPaste) | `experiments/wadi/final/` | Tự kiểm tra hash 3 phiên; trùng kết quả Modal của nhóm SWaT |

### Run ID: `wadi-0to9-20261201-final`

- Người chạy / ngày: nhóm WADI, 2026-12-01 (Kaggle, 3 phiên)
- Trạng thái: completed (70/70 run)
- Dataset version, file manifest/hash: WADI.A2_19Nov2019; `WADI_14days_new.csv` sha256 `80098fee…dc356c0d`, `WADI_attackdataLABLE.csv` sha256 `7c5877b2…2d3094aa2` (trùng Kaggle `giovannimonco/wadi-data`); 127 cột cảm biến
- Split và số windows: window 32 / stride 16; validation 2.160 window (20% test, phân tầng, `random_state=seed`); test 10.799 window theo thứ tự thời gian
- Commit code: nhánh `dataset/wadi`, notebook `experiments/wadi/WADI_Final.ipynb`; mã bundle từng phiên ghi trong `wadi_final_results.json`
- Working tree: generator đúng file của tác giả (kiểm bằng sha256 lúc dựng và lúc chạy notebook); không patch V05
- Config: `conf/cut_add_paste/WADI_Configs.py` của tác giả, không override
- Seed: 0–9
- Lệnh chạy / notebook: `WADI_Final.ipynb`, `MODE = "run"`, 3 phiên (CutAddPaste; PointAdd/TrendAdd/Cutout; Same-CutPaste/Diff-CutPaste/SameCAP)
- Python, PyTorch và dependency versions: Python 3.8.20, torch 1.10.2+cu113, numpy 1.22.1, pandas 1.1.4, scikit-learn 1.0.2, scipy 1.7.3, salesforce-merlion 1.1.1 (theo `requirements.txt` của tác giả thời paper, commit `83acbf8`)
- GPU, thời gian: Tesla T4 × 2; khoảng 10 phút cho 10 run (train song song 2 GPU)
- Epoch đã chạy, checkpoint: 50 epoch; checkpoint có validation loss thấp nhất (quy tắc của tác giả)
- Normalization, window labels: `StandardScaler` fit trên train; nhãn window = có điểm tấn công trong 16 điểm đầu
- Threshold: quét z-score [-3, 3) bước 0.01, chọn ngưỡng tốt nhất theo từng metric trên nhãn test (`ad_floating` của tác giả)
- Evaluator: Merlion 1.1.1 (RPA/PA/PW) + affiliation; tính trên toàn bộ test như code tác giả trước `92fff09`
- Coverage: đầy đủ
- RPA F1 (%) / PA F1 (%): CutAddPaste 25.44 ± 6.26 / 62.54 ± 12.98; đủ 7 phương pháp trong `experiments/wadi/final/README.md`
- Sai lệch với paper và lý do: 13/14 so sánh |t| < 2.1 (ngoại lệ RPA PointAdd, t = +2.24). Code mới nhất của tác giả (80% test bị xáo) cho PA khoảng 20; môi trường thư viện mới hơn làm đổi dữ liệu sau tiền xử lý và kết quả từng seed
- Link log / scores: tóm tắt và loss từng epoch trong `experiments/wadi/final/wadi_final_results.json`; ZIP đầy đủ (scores, checkpoint) lưu ngoài Git
- Người kiểm tra, kết luận: kiểm tra hash 3 phiên đồng nhất (cùng môi trường, cùng dữ liệu tiền xử lý); dùng làm kết quả WADI chính

## Mẫu ghi từng lần chạy — sao chép phần dưới

### Run ID: `<dataset>-<seed>-<ngay>-<lan>`

- Người chạy / ngày:
- Trạng thái: pilot / running / completed / failed / partial
- Dataset version, file manifest/hash, số series và cột:
- Split và số windows train/validation/test:
- Commit code đầy đủ (`git rev-parse HEAD`):
- Working tree sạch? Nếu không, lưu patch chính xác cùng artifacts:
- Config: đường dẫn và bản snapshot thực tế; CLI overrides:
- Seed:
- Lệnh chạy / link notebook và version Kaggle:
- Python, PyTorch và dependency versions:
- GPU, thời gian, peak memory (nếu đo được):
- Epoch đã chạy, checkpoint được chọn và tiêu chí chọn:
- Normalization, window labels, score alignment:
- Threshold / UCR selection; split cung cấp nhãn cho lựa chọn:
- Evaluator commit, RPA/PA và cách aggregation:
- Coverage đầy đủ hay subset? Series lỗi/bỏ qua:
- RPA F1 (%) / PA F1 (%):
- Sai lệch với paper và lý do:
- Link log / checkpoint / scores + labels + series IDs / config:
- Người kiểm tra, ngày kiểm tra, kết luận:

Đảm bảo thành viên khác truy cập được artifacts; không công khai dữ liệu hạn chế chia sẻ.
Giữ scores để tính lại metric không cần train lại. Khi tổng hợp nhiều seed,
ghi danh sách run IDs, số seed và quy ước tính standard deviation.
