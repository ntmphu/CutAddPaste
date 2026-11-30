# WADI CutAddPaste — protocol audit và pipeline nhanh (2026-11-30)

> **Kết quả cuối (2026-12-01) nằm ở `experiments/wadi/final/`.** Các số V05 trong file này dùng generator đã patch (trend `1..r`) và môi trường torch 1.7.1 / pandas 1.5.3; chúng được giữ làm lịch sử. Bản cuối dùng generator gốc của tác giả và môi trường thời paper (torch 1.10.2, numpy 1.22.1, pandas 1.1.4), cho CutAddPaste RPA 25.44 ± 6.26, PA 62.54 ± 12.98.

> **Cập nhật vòng 2** ở cuối file (mục 5–8): V05-Fast chỉ là đối chứng. Ứng viên cải tiến và
> tiêu chí pilot được khóa trước khi chạy.

## 1. Protocol đề xuất (một phiên bản duy nhất)

Giữ nguyên protocol V05 cho cả 7 phương pháp: code GitHub, `WADI_Configs.py` (wd 5e-3, lr 3e-4,
Adam β=(0.9, 0.99), `ReduceLROnPlateau` trên train loss, 50 epochs, batch 512, FP32), checkpoint có
val loss thấp nhất, trend `1..r` chỉ cho CutAddPaste. Đánh giá trên 10.799 window theo thứ tự thời gian,
dùng oracle floating threshold trong [-3, 3). Không cấu hình riêng cho từng method.

Căn cứ (paper PDF + 140 runs đã lưu, seeds 2–11):

| Điểm audit | Paper | Code | Bằng chứng |
|---|---|---|---|
| Tập test | Table 2: Validation 2160, Testing **10799** | test 8.639 window bị xáo (`train_test_split`) | CAP PA common 59,6 so với native 21,7 (paper 65,2) → paper dùng common |
| Weight decay | §4.2: 5e-4 | 5e-3 | 5e-4: CAP RPA 24,6 (t −1,1); Same-CutPaste PA 55,3 so với 34,3 (t +3,2, xa paper hơn) |
| LR scheduler | không nhắc tới | ReduceLROnPlateau(train loss) | Mô phỏng từ log: CAP không có lần giảm LR nào trước epoch checkpoint (0/10); cả 70 runs: 11/70 → bỏ scheduler (V07) hầu như không đổi CAP |
| Trend index | Alg. 1: `{1..r}` | `arange(r)` | V05 đã patch |
| Số chiều trend | `size=e`, e=15 | `randint(1,15)` | V04 (15 chiều) cho RPA 35,1 (xa paper hơn) |
| Checkpoint | không nói | best val loss; val = 20% test có nhãn | giữ như code |

V05, đánh giá common, Welch t so với paper (n=10 mỗi bên; |t|<2,1 ≈ không phân biệt được ở mức 5%):

| Method | RPA (ours / paper) | t | PA (ours / paper) | t | ROC-AUC | Collapse |
|---|---|---|---|---|---|---|
| CutAddPaste | 26,69±7,71 / 26,58±3,47 | +0,04 | 59,60±12,29 / 65,20±10,15 | −1,11 | 0,549 | 0/10 |
| PointAdd | 8,42±4,80 / 7,18±4,11 | +0,62 | 34,38±14,45 / 34,04±16,24 | +0,05 | 0,567 | 10/10 |
| TrendAdd | 19,01±9,78 / 14,65±5,81 | +1,21 | 76,10±8,99 / 76,31±5,15 | −0,06 | 0,661 | 0/10 |
| Cutout | 5,53±5,71 / 11,87±8,70 | −1,93 | 23,63±14,19 / 35,59±11,05 | −2,10 | 0,468 | 0/10 |
| Same-CutPaste | 6,08±6,66 / 9,60±8,10 | −1,06 | 34,89±18,92 / 34,29±14,39 | +0,08 | 0,560 | 9/10 |
| Diff-CutPaste | 22,99±3,80 / 23,36±5,83 | −0,17 | 60,19±12,27 / 59,57±5,43 | +0,15 | 0,519 | 0/10 |
| SameCAP | 23,69±10,20 / 19,83±7,61 | +0,96 | 58,68±15,93 / 50,46±16,40 | +1,14 | 0,574 | 0/10 |

Phản biện các kết luận cũ:
- "V07 gần paper nhất" dựa trên bộ seed khác (seed ngẫu nhiên 10 chữ số), chênh lệch < 1 SE; artifact V07 không còn trên máy.
- PointAdd collapse 10/10 không phải sai lệch: RPA khi collapse 8,4 ≈ paper 7,2.
- Cùng config và seed, chạy lại 2 lần: 9/10 seed trùng RPA, seed 10 cho 21,1 và 43,5 (không tất định trên GPU làm đổi checkpoint) → chênh lệch vài điểm giữa các biến thể là nhiễu.
- Std CutAddPaste lớn hơn paper (7,71 so với 3,47; F-test p≈0,03); chủ yếu do seed 10 = 43,5.
- Cutout là ô lệch nhất (biên giới mức 5%); không có thay đổi toàn cục nào đã kiểm chứng giải thích được.

## 2. Tăng tốc (giữ nguyên ngữ nghĩa)

Đo từ 140 log: threshold sweep chiếm **66–67%** thời gian (9,38 h / 14,31 h cho 70 runs sensitivity).
Sweep vector hóa (`fast/sweep.py`) khớp tuyệt đối với Merlion trên 280 vector scores đã lưu
(RPA/PA/PW F1, precision, recall; sai số 0), chạy 0,69 s cho cả 280 vector. Affiliation common: 139/140
khớp tuyệt đối, ca còn lại chọn cùng ngưỡng, lệch 3e-4 điểm % (float Windows/py3.12 so với Linux/py3.8).

Cận dưới đã đo: 70 runs ≤ 4,93 h (so với 14,31 h) → **≥ 2,9×**, chỉ riêng nhờ sweep. Các tối ưu còn lại
(dữ liệu train trên GPU, bỏ test pass mỗi epoch, cache mảng .npy, checkpoint trong bộ nhớ) cần đo trên
Kaggle: `MODE="check"` in thời gian/epoch của cả hai trainer và ước lượng thời gian cho 70 runs.

Đã loại bỏ: sweep trên validation (chỉ để in log), affiliation trên split native xáo trộn (40–80 s/run,
không thuộc Table 3). Không dùng AMP, early stopping hay batch lớn hơn.

## 3. Kiểm chứng

- `test_fast_reproduction.py`: sweep so với bản port nguyên văn vòng lặp Merlion (40 ca ngẫu nhiên,
  ties, ngưỡng trên lưới, hằng số, không có anomaly, NaN), replay 140 runs đã lưu, summary/manifest/zip,
  notebook tất định + cú pháp Python 3.8 cho code chạy trong process con.
- Cổng tương đương trên Kaggle (3 epochs, dữ liệu WADI thật): trạng thái RNG CPU/CUDA, train loss từng
  epoch, trọng số cuối, checkpoint, test scores phải trùng bit; nếu không, tự chạy lại trainer gốc để tách
  lỗi của fast khỏi tính không tất định của GPU. Notebook dừng nếu không trùng bit.
- Review độc lập (đối chiếu source torch v1.7.1): DataLoader rút base seed trong `__init__` của iterator,
  `RandomSampler` gọi `randperm` ở `next()` đầu tiên; cách dùng `_sampler_iter` + `iter(test_dl)` giữ đúng
  thứ tự và số lần rút RNG. Không tìm thấy lỗi.

## 4. Chưa xác minh được

- Tương đương trùng bit và tốc độ huấn luyện trên T4 (cần chạy `MODE="check"`).
- Artifact V01–V10 (trong đó có V07) không còn; chỉ còn bảng tóm tắt trong lịch sử phiên.
- Weight decay thực sự dùng cho Table 3 (paper và code mâu thuẫn); chỉ có bằng chứng gián tiếp.

## 5. Vòng 2: chẩn đoán từ 140 runs (không train; inference CPU trên checkpoint cũ)

**Sensor shift trong test.** `2B_AIT_002_PV` (train: 9,09 ± 0,16) nhảy lên khoảng 8.100 tại điểm test 78.575
và giữ nguyên đến hết (54,5% điểm, 5.890/10.799 cửa sổ). Sau chuẩn hóa theo train, |z| ≈ 49.000.
Vùng này có ít tấn công hơn (4,2% so với 7,7%). Mặt nạ không dùng nhãn "cửa sổ có |z| vượt max của train
(180,7)" trùng khớp đúng 5.890 cửa sổ này.

**Hệ quả.** Ở vùng bị lệch, scores bão hòa float32 (CAP: 60% bằng đúng 0 hoặc 1). Mỗi run rơi vào một
trong hai chế độ: nén cả vùng về 0 (PA 52–73) hoặc không nén (PA ≈ 39,0, ROC 0,37–0,48). Val loss
40–200 bị chi phối bởi các logit bão hòa, nên epoch được chọn phân bố gần như đều trên 1..50. Đây là
nguồn chính của độ dao động giữa các seed của CAP (ví dụ seed 10: 21,1 so với 43,5).

**Cutout ROC < 0,5.** Trong từng vùng, ROC ở nửa đầu là 0,586, nhưng score trung bình ở vùng lệch là 0,222
so với 0,005 ở nửa đầu, trong khi vùng lệch ít tấn công hơn. Gộp lại thành ROC 0,468. Đây là hiệu ứng kiểu
Simpson do sensor shift, không phải do mô hình học ngược.

**PointAdd collapse.** 68,5% cặp (cửa sổ, kênh) có độ lệch chuẩn trong cửa sổ bằng 0. Công thức
`local_mean ± 3(1+u)·local_std` khi đó không thay đổi gì: 16% negatives giống hệt cửa sổ gốc, 46% lệch
< 0,1σ, nên nhãn nhiễu và loss kẹt ở ln 2. Đây là tính chất của công thức trong paper (paper RPA 7,2 ≈ 8,4),
không phải lỗi reproduction.

**Mốc ngẫu nhiên.** Scores i.i.d. ngẫu nhiên với ngưỡng oracle: RPA 10,6 ± 3,0, PA 73,0 ± 4,5. Trên 140 runs,
Spearman(RPA, ROC) = 0,24. PA không phân biệt được chất lượng, và RPA của PointAdd/Cutout/Same-CutPaste
nằm trong vùng nhiễu.

**Các giả thuyết đã bác bỏ offline (không tốn GPU):**

| Thay đổi | CAP RPA / ROC (V05: 26,7 / 0,549) | Kết luận |
|---|---|---|
| Clip test về [min, max] train từng kênh (ứng viên khóa trước) | 8,8 / 0,445 | Xóa tín hiệu tấn công (tấn công vượt miền train) |
| Cố định kênh hằng trong train | 24,6 / 0,550 | Không đáng kể |
| Logit (l₁ − l₀) thay softmax | 27,3 / 0,546 | ROC/AP không đổi; TrendAdd RPA 19 → 37,6 (ra xa paper) |
| Center từng cửa sổ (AAS không học) | — | ROC nửa đầu 0,767 → 0,493: mất tín hiệu |
| Chỉ clip kênh bị lệch | 33,7 / 0,485 | Kênh này được chọn bằng cách nhìn dữ liệu test → không dùng (cherry-pick), và ra xa paper |

Rút ra: Table 3 của paper được tạo bằng cùng code nên cũng mang artifact này. Mọi cách "sửa dữ liệu"
đều làm kết quả xa paper hơn, và không cách nào vừa an toàn vừa cải thiện.

## 6. Ứng viên duy nhất (khóa ngày 2026-11-30, trước mọi run pilot)

Huấn luyện giữ nguyên V05 (trùng bit). Test windows được chấm điểm sau mỗi epoch (chỉ inference, không đụng RNG). Khoảng 41–50 được giữ cố định và sẽ không được chỉnh theo kết quả test.
- **Primary:** median của softmax scores trên epoch 41–50. Không dùng nhãn để chọn mô hình, loại bỏ rò rỉ
  nhãn test qua val. Chọn median thay vì mean theo phản biện độc lập: median giữ số 0 trong vùng bị lệch,
  còn mean có thể làm vùng này "sống lại".
- **Control:** checkpoint có val loss thấp nhất (code gốc), tính trên **cùng** các run nên so sánh ghép cặp hoàn hảo.
- **Mô tả (không dùng để quyết định):** mean epoch 41–50, epoch 50; ROC trong và ngoài vùng lệch; tỷ lệ
  score = 0 ở vùng lệch.

Phân loại: đây là **cải tiến protocol/phương pháp** (quy tắc chọn mô hình), không phải sửa sai reproduction.
Paper không mô tả cách chọn checkpoint cho WADI. Tiêu chí v1 (đếm số runs thắng, PA < 45, cho phép G4 tăng 1,0) đã bị thay bằng v2 ở mục 7 theo yêu cầu, trước khi có bất kỳ run nào.

## 7. Tiêu chí nghiệm thu v2 (khóa trước pilot; thay thế bản v1; `fast/driver.py::acceptance`)

Δ = primary − control, ghép cặp trên **cùng** run huấn luyện. Cùng hàm được dùng cho pilot (21 runs, quyết
định GO) và cho kết quả cuối (70 runs, quyết định nghiệm thu). Phải đạt **tất cả** các điều kiện:

| Mã | Tiêu chí | Ngưỡng |
|---|---|---|
| G1 | Tương đương: trainer nhanh và trainer gốc trùng bit trong **cùng session, cùng seed** (3 epochs, RNG CPU/CUDA, loss, trọng số, checkpoint, scores); scores từng epoch nhất quán với lần chấm lại | đúng/sai |
| G2a | ROC-AUC: mean ΔROC và cận dưới 95% một phía (paired t) | mean ≥ +0,01 **và** cận dưới > 0 |
| G2b | PR-AUC: mean ΔPR-AUC | ≥ 0 |
| G2c | CutAddPaste: mean ΔRPA F1 và mean ΔROC-AUC (3 runs ở pilot; 10 runs ở bản cuối) | cả hai ≥ 0 |
| G3 | Detection collapse (ROC-AUC < 0,5): số runs | primary ≤ control |
| G4 | Độ khớp paper: D = trung bình trên 7 method × {RPA, PA} của \|mean − paper\| / std_paper | D_primary **<** D_control |

Theo dõi nhưng không dùng làm cổng (các chỉ số collapse được tách riêng):
- **Optimization collapse** (train loss cuối > 0,69): giống hệt nhau giữa hai quy tắc, vì quá trình huấn luyện giống hệt. Quy tắc mới không thể sửa được loại collapse này.
- **Score saturation:** tỷ lệ score < 1e-6 hoặc > 1 − 1e-6, tỷ lệ score = 0 trong vùng ngoài miền train, và ROC trong miền train.
- **Trùng kết quả lịch sử:** chỉ mô tả, vì CUDA không tất định giữa các session.

Độ khớp paper (G4) và chất lượng phát hiện (G2, G3) được đánh giá **riêng**. Một quy tắc có thể cải thiện
cái này mà làm xấu cái kia; GO yêu cầu cả hai.

**Tái sử dụng:** chế độ full đọc 21 runs pilot từ `/kaggle/input`, kiểm tra run key (bundle, torch, GPU, dữ liệu,
engine) và sha256 từng file theo MANIFEST, rồi chỉ train thêm 49 runs. Run không khớp sẽ bị bỏ qua và train lại.

**Giá trị bằng chứng:** pilot và các seeds 5–11 đều dùng tập test đã được phân tích để thiết kế quy tắc (mục 5–6),
nên mọi kết quả chỉ có giá trị **exploratory**. Seeds 5–11 không phải là tập kiểm định độc lập.

**Rò rỉ nhãn — phát biểu chính xác:**
- `ReduceLROnPlateau` bước theo **train loss** (`trainer.py`: `scheduler.step(train_loss)`), không dùng nhãn val/test.
- Quy tắc primary không dùng nhãn để chọn mô hình.
- Vẫn còn dùng nhãn test ở: ngưỡng oracle (như paper), quy tắc control, và việc chọn khoảng epoch 41–50 sau khi đã phân tích tập test.
- Val loss (có nhãn) vẫn được tính mỗi epoch vì cần cho control, nhưng không ảnh hưởng tới huấn luyện; việc xáo val chỉ tiêu thụ RNG.

**Runtime:** `runtime_report.json` ghi tổng giờ, giờ wall-clock của session, và trung bình mỗi run cho các bước: nạp cache,
sinh negatives, train (đã gồm chấm điểm từng epoch), chấm điểm từng epoch (đo riêng), chấm điểm cuối, sweep, I/O.
Median 41–50 tính trên scores đã lưu nên không cần inference thêm từ checkpoint.

## 7b. Tỷ lệ anomaly 1,06% (paper) và 5,8% (dữ liệu)

Hai con số không mâu thuẫn. 1,06% = 634 cửa sổ anomaly ÷ (49.034 cửa sổ train + 10.799 cửa sổ test) = 1,0596%.
Chỉ quy tắc nhãn của code (có anomaly trong 16 điểm đầu) cho đúng 1,06%; các quy tắc khác cho 1,083%, 0,994%
và 1,036%. Kiểm tra chéo SWaT: 5,96% × (29.699 + 28.118) ứng với 12,3% số cửa sổ test, phù hợp với tỷ lệ tấn công
~12% đã biết của SWaT. Như vậy paper dùng cùng phiên bản A2, cùng số cửa sổ (49.034 / 10.799) và cùng quy tắc nhãn.
Hash của dữ liệu raw trùng với dữ liệu Kaggle.

Bước nhảy của `2B_AIT_002_PV` nằm sẵn trong file raw A2, tại điểm 78.575, giữa hai cuộc tấn công (bắt đầu ở
74.900 và 85.203), không nằm trong cuộc tấn công nào. Vì vậy paper **rất có thể** cũng gặp artifact này,
nhưng không chứng minh được paper đã xử lý nó thế nào.

## 8. Phản biện độc lập vòng 2

AI Bridge mất kết nối MCP từ vòng 1 nên không sửa. Một subagent Claude độc lập đã review thiết kế. Các ý được chấp nhận:
- Đổi mean thành median.
- Gate dùng so sánh ghép cặp theo từng run.
- Bỏ tiêu chí "RPA ≥ V05 − 3" vì không bao giờ có tác dụng.
- Thêm kiểm tra cơ chế theo vùng.
- Báo cáo kết quả là biến thể protocol, không phải V05.

## 9. Kết quả pilot (21 runs, seeds 2–4, Kaggle T4): NO-GO

Tiêu chí v2 áp dụng nguyên văn, không chỉnh sau khi xem kết quả.

| Mã | Kết quả | Số liệu |
|---|---|---|
| G1 | ĐẠT | Trùng bit trong cùng session. Quy tắc gốc khớp 21/21 runs cũ |
| G2a | TRƯỢT | ΔROC trung bình −0,019, cận dưới 95% −0,058 |
| G2b | TRƯỢT | ΔPR-AUC −0,019 |
| G2c | TRƯỢT | CutAddPaste: ΔRPA +7,2 nhưng ΔROC −0,033 |
| G3 | ĐẠT | Detection collapse: 3 (đề xuất) so với 5 (gốc) |
| G4 | TRƯỢT | Độ lệch so với paper 1,19 (đề xuất) so với 0,47 (gốc) |

Cơ chế (mô tả, không dùng để chỉnh tiêu chí):
- 5/21 runs bị optimization collapse (train loss 0,693 ở cuối): PointAdd 3/3 và Same-CutPaste 2/3. Ở epoch 41–50 các run này cho score hằng số, nên ROC = 0,5 và PA = 11,1. Quy tắc gốc chọn checkpoint trước khi collapse (epoch 11–18), nên vẫn còn tín hiệu.
- Trung vị của các epoch cuối làm score bão hòa nhiều hơn: tỉ lệ score bằng 0 trong vùng sensor lệch tăng từ 0,24 lên 0,52, và saturated_fraction tăng từ 0,13 lên 0,34.
- Ngay cả khi bỏ 5 run collapse: ΔROC +0,007 (< 0,01), ΔPR-AUC −0,016, chỉ 8/16 run tăng ROC.

Runtime thật: 0,72 giờ cho 21 runs (2,06 phút/run, gồm cả 9 giây chấm điểm từng epoch). 140 runs cũ mất 6,1 phút/run, nên nhanh hơn khoảng 3 lần.

Kết luận: không chạy full với quy tắc median 41–50. Engine nhanh đã được kiểm chứng và dùng được để tái lập bằng quy tắc gốc.

## 10. Vòng 3: nguyên nhân collapse và saturation (161 runs, không train)

Script phân tích nằm trong scratchpad (hist.py, negs.py, vis.py). Chỉ dùng logs, scores và negatives sinh trên CPU. vis.py chạy forward ở random init, không có bước tối ưu nào.

**Optimization collapse không phải "mất tín hiệu sau epoch 11–18".**
- 43/161 runs có train loss kết thúc ở 0,6931 (= ln 2). Gồm PointAdd 13/13, PointAdd-wd 10/10, Same-CutPaste 11/13 và Same-CutPaste r16 9/10.
- Tất cả các run này dính ở 0,694 ngay từ epoch 2: mô hình chưa từng học. Trên train, logit của hai lớp gần như bằng nhau suốt quá trình.
- Ở epoch 1–15, score trên test vẫn trải rộng (std khoảng 0,25, bão hòa 0/1) và ROC dao động ngẫu nhiên 0,35–0,66. Val loss lên tới 11–190. Đây là đáp ứng của mạng chưa học trước giá trị ngoài miền (BatchNorm dùng running stats), không phải tín hiệu đã học.
- Sau khi LR giảm xuống 3e-5 rồi 3e-6, score dần thành hằng số (std khoảng 1e-7). Khi đó ROC = 0,5, PA = 11,1. Quy tắc val-loss chỉ chọn ngẫu nhiên một epoch còn nhiễu.
- Trong 140 runs cũ không có run nào có score hằng số tại checkpoint được chọn. Hiện tượng này chỉ xuất hiện khi lấy các epoch cuối.

**Negatives và khả năng phân biệt.**

| Phương pháp | Negatives trùng clean | max\|Δ\| < 0,1σ | L2 trung vị | Độ nhìn thấy ở encoder (init) |
|---|---|---|---|---|
| PointAdd | 16,1% | 46% | 0,14 | 0,005 |
| Same-CutPaste | 0,1% | 0,1% | 4,7 | 0,14 |
| TrendAdd (học được) | 0% | 0,9% | 7,0 | 0,21 |
| CutAddPaste | 0% | 0% | 54,9 | 1,23 |

- Độ nhìn thấy = ‖f(neg) − f(clean)‖ / độ phân tán của batch, đo ở random init, BatchNorm theo batch, dropout tắt, trung bình 5 lần lặp.
- PointAdd: nhiễu thêm vào tỷ lệ với độ lệch chuẩn cục bộ. 68,5% các cặp (cửa sổ, kênh) là phẳng, nên negative gần như trùng clean. Đây là tính chất của generator trên WADI.
- Same-CutPaste: negatives không trùng clean, nhưng đoạn dán lấy từ cùng kênh nên tín hiệu yếu, nằm dưới ngưỡng mà TrendAdd vẫn học được.

**Reproduction fidelity xung đột với cải thiện.** Các run collapse của V05 khớp paper rất sát:

| Phương pháp | V05 RPA/PA | Paper RPA/PA |
|---|---|---|
| PointAdd | 8,4 / 34,4 | 7,2 / 34,0 |
| Same-CutPaste | 6,1 / 34,9 | 9,6 / 34,3 |

Rất có thể paper cũng gặp collapse. Nếu sửa collapse thì khả năng phát hiện tốt hơn nhưng độ khớp paper giảm. Thêm nữa, sửa collapse đòi hỏi đổi generator, tức đổi chính phương pháp đang ablation. Vì vậy không chọn hướng này.

**Giá trị cực đoan.**
- Paper chuẩn hóa z-score thuần.
- 0,14% các phần tử train có \|z\| > 5 nhưng chiếm 24% tổng năng lượng Σz². 7,8% cửa sổ train có \|z\| > 10, nên batch nào cũng chứa ít nhất một cửa sổ như vậy.
- Train max là 180,7, test max là 49.424, tức gấp khoảng 270 lần.

Đánh giá các phép biến đổi:
- **Robust scaling (median/IQR):** IQR = 0 ở 54/127 kênh. Hơn nữa, mọi phép scaling affine theo kênh đều giữ nguyên tỷ lệ test max / train max (khoảng 270), nên không xử lý được shift.
- **Soft compression bị chặn (tanh):** trong fp32, tanh(z) = 1 khi \|z\| ≳ 9, nên mất thứ tự trên 35 kênh có \|z\| > 10 ở train. Về tiệm cận, nó tương đương hard clip, mà hard clip đã bị bác bỏ.
- **Signed log:** đuôi tương đương asinh (asinh z ≈ sign(z)·log 2\|z\|) nhưng độ cong không liên tục tại 0. Không phải ứng viên riêng.
- **asinh(z):** lẻ, đơn điệu chặt, song ánh (không mất thông tin), và không thêm tham số (đơn vị = 1 độ lệch chuẩn train). Train max còn 5,89, test max còn 11,5, tức shift giảm từ 270 lần còn khoảng 2 lần.
  - Cơ sở: mạng ReLU tuyến tính từng khúc, nên độ lớn logit tăng tối đa tuyến tính theo ‖x‖. Giảm biên độ đầu vào ngoài miền khoảng 4.300 lần thì giảm cận trên của saturation tương ứng.
  - Phản biện:
    1. Tín hiệu anomaly dạng biên độ lớn bị nén (z = 20 → 3,7; z = 40 → 4,4).
    2. Thân phân phối cũng bị nén (z = 2,47 → 1,64).
    3. Shift vẫn ngoài miền train, chỉ nhỏ hơn.
    4. Độ nhìn thấy ở init chỉ tăng 13–17% với PointAdd, Same-CutPaste và CAP, nên dự báo asinh **không** sửa được collapse.

**Ứng viên duy nhất:** asinh áp dụng sau z-score cho train và test, trước khi chia cửa sổ; negatives sinh trên dữ liệu đã biến đổi. Đây là cải tiến phương pháp, không phải reproduction fix. Động cơ đến từ phân tích tập test, nên kết quả chỉ có tính exploratory.

**Cập nhật (2026-11-30):** người dùng xác định mục tiêu là reimplementation trung thành với paper. asinh thay đổi bước tiền xử lý so với paper (z-score), nên không thuộc phạm vi tái lập. Ứng viên này dừng ở mức đề xuất, chưa có run nào. V05 (quy tắc gốc) vẫn là kết quả tái lập chính: 13/14 ô RPA/PA có |Welch t| < 2,1 so với Table 3. Ô duy nhất chạm ngưỡng là Cutout PA (t = −2,10).
