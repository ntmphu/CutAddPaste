# CutAddPaste theo loại anomaly

## Thiết kế

Một setup hai kênh, 25 lượt train độc lập cho năm biến thể và năm training seeds (0–4). CAP, PointAdd, TrendAdd và Diff-CutPaste được đánh giá trên sáu loại anomaly. SameCAP chỉ được đánh giá trên correlation. Smoke test chạy riêng với seed 0 và hai epoch. Bộ chính chạy tối đa 80 epoch cố định, chọn epoch có cross-entropy nhỏ nhất trên validation gồm normal và pseudo-anomaly sinh bởi biến thể tương ứng. Đây là tiêu chí validation thay thế cho dữ liệu thật có nhãn.

### Dữ liệu có thể tái tạo

Với mỗi raw series, lấy độc lập \(A \sim U[0.9,1.1]\), \(T \sim U[16,22]\), \(\phi \sim U[0,2\pi]\). Hai kênh dùng chung \(A\sin(2\pi t/T+\phi)\) và cộng noise Gaussian độc lập theo kênh và thời điểm, độ lệch chuẩn 0,045. Bộ chính gồm 20 train normal, 5 validation normal và 20 test series cho mỗi loại, mỗi chuỗi dài 4.096. Các split dùng các nhánh RNG độc lập ở cấp chuỗi. Data seed 2026 cố định cho mọi mô hình, nên độ lệch chuẩn qua seeds phản ánh biến thiên do train trên bộ dữ liệu cố định. Chuẩn hóa z-score theo kênh bằng thống kê trên train normal.

Mỗi chuỗi test có một event được lấy vị trí đều trong vùng giữa chuỗi, chừa đủ chỗ cho event. Nhãn là khoảng nửa mở `[start, end)`. Point event dài một timestamp, pattern event dài khoảng sáu chu kỳ. Dữ liệu reference giữ nguyên cả noise khi chỉnh latent. Các setup và event cụ thể có trong `config.json` và `events.json`.

| Loại | Thay đổi được áp dụng |
|---|---|
| Global point | Gán kênh 0 tại một timestamp thành giá trị có dấu ngẫu nhiên, độ lớn bằng cực đại trị tuyệt đối của chuỗi sạch cộng 0,55 A. |
| Contextual point | Gán kênh 0 thành ±0,8 A, ngược dấu với sine tại phase hiện tại và vẫn trong range của chuỗi sạch. |
| Shape | Thêm harmonic bậc ba với hệ số ±0,40 vào cả hai kênh, chia latent mới cho căn bậc hai của \(1+h^2\) để giữ RMS theo chu kỳ. Period cơ bản giữ nguyên. |
| Seasonal | Cộng dịch pha ±0,95π nhân \(\sin^2(\pi u)\) vào latent ở cả hai kênh, với \(u\) đi từ 0 đến 1 trong event. Tần số tức thời thay đổi, amplitude cố định và phase khớp lại ở cuối. |
| Trend | Cộng drift ±0,9 A nhân \(\sin^2(\pi u)\) vào cả hai kênh. |
| Correlation | Dịch pha riêng kênh 1 bằng ±π/2 ở interior. Shape và correlation đều dùng taper sin² ở 13% mỗi biên. |

Ở interior của correlation, trung bình Pearson giữa hai kênh giảm từ 0,9960 xuống −0,0035. Kênh bị chỉnh có SD 0,7126 → 0,7149 và lag-1 autocorrelation 0,9408 → 0,9412. Mọi pattern injector khớp giá trị reference ở hai đầu event. Taper vẫn làm thay đổi tần số tức thời tại vùng chuyển tiếp của correlation.

### Training và scoring

Tái sử dụng CNN/TCN, projector, cross-entropy, Adam và scheduler từ repo hiện có, đổi đầu vào thành hai kênh. Window 32, stride train 16, dropout 0,45, batch 256, learning rate 0,0001. Mỗi normal window có nhãn 0 và mỗi pseudo-anomaly có nhãn 1, với 0,6 pseudo-window trên mỗi normal window. Tạo pseudo-windows cố định trước khi train như pipeline gốc. PointAdd và TrendAdd dùng các primitive hiện có. Ba biến thể paste dùng chung phân bố patch length của CAP (tối thiểu 9), vị trí và donor từ normal window khác; donor không bị sửa trong quá trình tạo mẫu. Dùng slope có dấu ngẫu nhiên và độ lớn đều từ 0 đến 0,10 trên đơn vị z-score mỗi timestamp. CAP áp trend vào một kênh chọn ngẫu nhiên, SameCAP áp cùng trend vào cả hai, Diff-CutPaste bỏ trend. Thiết kế chung này kiểm soát khác biệt sampling giữa các hàm paste gốc. [Paper CutAddPaste](https://yangrenyu.github.io/paper/kdd2024-cap.pdf)

Score là softmax lớp anomaly của window, gán vào timestamp `start + 16` ở stride 1, với 16 điểm đầu và 15 điểm cuối mỗi series không được chấm. Cách gán này thay cho phép lặp score theo block của baseline. Với từng mô hình, lấy phân vị 99% kiểu `higher` trên clean validation, dự đoán dương khi score lớn hơn ngưỡng. RPA gọi evaluator Merlion 1.1.1 như repo và cộng các accumulator tính riêng cho từng series. RPA precision đếm event trúng đối chiếu với số điểm false positive, còn recall đếm event trúng trên tổng event. PR-AUC dùng tích phân hình thang trên continuous scores. Event recall yêu cầu ít nhất một timestamp dương trong khoảng nhãn. Báo cáo mean và sample SD qua training seeds.

## Kết quả

Hoàn thành 25/25 lượt train và 125/125 lượt đánh giá trên RTX 5090. Bảng trình bày CAP và biến thể có mean cao nhất theo từng metric. Các ô là mean ± sample SD qua 5 seeds. Bảng đầy đủ có trong [summary.csv](full/summary.csv).

| Loại | CAP RPA F1 | CAP PR-AUC | CAP event recall | RPA F1 cao nhất | PR-AUC cao nhất |
|---|---:|---:|---:|---|---|
| Global point | 0,032 ± 0,003 | 0,028 ± 0,003 | 1,00 | PointAdd 0,040 ± 0,006 | PointAdd 0,070 ± 0,022 |
| Contextual point | 0,022 ± 0,004 | 0,029 ± 0,004 | 1,00 | PointAdd 0,032 ± 0,003 | PointAdd 0,096 ± 0,028 |
| Shape | 0,041 ± 0,015 | 0,996 ± 0,004 | 1,00 | Diff-CutPaste 0,053 ± 0,018 | Diff-CutPaste 0,999 ± 0,001 |
| Seasonal | 0,039 ± 0,012 | 0,387 ± 0,042 | 1,00 | PointAdd 0,077 ± 0,016 | Diff-CutPaste 0,540 ± 0,049 |
| Trend | 0,039 ± 0,012 | 0,756 ± 0,017 | 1,00 | CAP 0,039 ± 0,012 | Diff-CutPaste 0,845 ± 0,015 |
| Correlation | 0,037 ± 0,006 | 0,939 ± 0,032 | 1,00 | PointAdd 0,054 ± 0,015 | TrendAdd 0,994 ± 0,003 |

CAP phát hiện mọi event ở cả sáu loại trong cả năm seeds. CAP có PR-AUC cao nhất của chính nó ở shape và correlation, còn hai loại point có PR-AUC thấp nhất. PointAdd dẫn đầu trên hai loại point theo cả RPA F1 và PR-AUC. Ở seasonal, PointAdd có test normal FPR 0,42% và recall 0,67 ± 0,12, còn CAP có FPR 1,36% và recall 1,00. RPA ghi nhận lợi thế của PointAdd về cảnh báo sai ở operating point này. TrendAdd có recall 0,21 ± 0,02 ở seasonal và 0,66 ± 0,14 ở trend.

**Bước Add.** So với Diff-CutPaste, CAP tăng PR-AUC trung bình ở hai loại point và correlation, giảm ở shape, seasonal và trend. Seasonal có đánh đổi rõ nhất. CAP có PR-AUC thấp hơn (0,387 so với 0,540), test normal FPR thấp hơn (1,36% so với 2,75%), và cả hai đạt recall 1,00. Chênh lệch RPA F1 trên trend giữa CAP và Diff-CutPaste khoảng 0,0004, nhỏ so với SD khoảng 0,011 của mỗi biến thể.

**Correlation.** SameCAP đạt PR-AUC 0,971 ± 0,031 và RPA F1 0,045 ± 0,011, cao hơn mean của CAP trong setup này. Cả năm biến thể dự đoán dương ở 100% timestamp tại interior sau khi bỏ vùng taper và thêm nửa window mỗi biên. Kết quả phù hợp với việc model nhận ra lệch pha duy trì trong event. Correlation là bài toán dễ với dependency gần đồng nhất của generator này, nên recall bão hòa và bằng chứng chưa đủ để khái quát về lợi ích của cùng slope hay slope chọn theo chiều.

**Giới hạn.** Clean-validation FPR đạt 0,9988% cho cả 25 mô hình. Với CAP, test normal FPR trung bình theo loại nằm trong khoảng 1,27–2,25%. Tần suất event thưa và RPA precision tính từng timestamp false positive giải thích vì sao RPA F1 vẫn thấp dù recall cao. Mỗi test point event chỉ chiếm 1/4.065 timestamp hợp lệ, trong khi pattern event dài khoảng sáu chu kỳ. So sánh PR-AUC giữa các loại cần xét chênh lệch prevalence. Score của một window có thể lan ảnh hưởng sang các điểm lân cận, đặc biệt với point event. Các kết quả sử dụng một data seed, một mức cường độ mỗi loại và một họ sine hai kênh, vì vậy chỉ hỗ trợ kết luận về benchmark synthetic này.

[Heatmap RPA F1](full/rpa_f1.png) · [Heatmap PR-AUC](full/pr_auc.png) · [Heatmap event recall](full/event_recall.png) · [Sáu ví dụ generator](full/generator_examples.png) · [Số liệu generator](full_generator_diagnostics.csv) · [Lệnh tái tạo](../../experiments/anomaly_types/README.md)
