Task: CutAddPaste — Performance by anomaly type
Bối cảnh hiện tại
- Người dùng đã clone repository CutAddPaste và chạy được baseline trên AIOps.
- Làm việc trực tiếp trên repository và môi trường hiện có. Không clone lại, không cài lại toàn bộ môi trường nếu không cần, không chạy lại baseline AIOps.
- Đọc các instruction áp dụng, kiểm tra git status và bảo toàn code, cấu hình, dữ liệu và kết quả hiện có.
- Task này chỉ bổ sung một thực nghiệm synthetic để so sánh augmentation theo loại anomaly.
Mục tiêu và phạm vi
Trả lời: model được train bằng CutAddPaste phát hiện từng loại anomaly tốt đến đâu, so với PointAdd, TrendAdd và Diff-CutPaste? Với correlation anomaly, so sánh thêm SameCAP.

Chỉ thực hiện:
1. Tạo normal data và test data có sáu loại anomaly bằng generator độc lập với augmentation training.
2. Train CAP, PointAdd, TrendAdd, Diff-CutPaste với 5 seeds.
3. Train thêm SameCAP với 5 seeds để đánh giá correlation.
4. Tính RPA F1, PR-AUC, event detection recall; xuất bảng và heatmap.
5. Viết report ngắn, có mô tả cụ thể generator tạo dữ liệu như thế nào.
Không mở rộng sang benchmark thực, baseline khác, nhiều severity, grid search, statistical significance tests hay báo cáo dài. Smoke test chỉ là bước kiểm tra pipeline; kết quả chính cần model được train đủ để so sánh có ý nghĩa.
1. Đọc code hiện có và tái sử dụng
- Tìm backbone, loss, augmentation, training loop, scoring và evaluator trong repo đang dùng.
- Tái sử dụng TCN/projector/loss và cấu hình baseline chạy được khi phù hợp; chỉ thêm phần cần cho synthetic data và các biến thể.
- Kiểm tra các biến thể đã có trước khi viết thêm. Không đổi kiến trúc riêng cho từng augmentation.
- Nếu cần đối chiếu định nghĩa: paper https://yangrenyu.github.io/paper/kdd2024-cap.pdf ; official repo https://github.com/ruiking04/CutAddPaste .
- Ghi ngắn vào report những điểm phải thay đổi so với code hiện tại.
2. Biến thể training
Tên	Cách tạo pseudo anomaly khi train
CAP	Cắt patch từ sample khác, thêm trend, dán vào sample đích
PointAdd	Chèn point outlier theo định nghĩa paper/code
TrendAdd	Thêm một đoạn trend trực tiếp vào sample, không lấy patch từ sample khác
Diff-CutPaste	Cắt patch từ sample khác rồi dán, không thêm trend
SameCAP	CAP nhưng thêm cùng trend cho các chiều


SameCAP không phải Same-CutPaste. Đối chiếu paper/code cho patch length, slope, chọn chiều và augmentation probability. Không tự thay các phép biến đổi bằng phiên bản khác mà không ghi rõ.

Giữ chung normal data, backbone, optimizer, training budget, tỷ lệ pseudo anomaly và cách scoring giữa các biến thể. Dùng thiết lập augmentation gốc khi có.
3. Generator và dữ liệu synthetic
Nguyên tắc
- Generator là code tạo chuỗi normal và đưa anomaly có nhãn vào test; không yêu cầu train một generative model.
- Dữ liệu gốc để train chỉ gồm normal. Mỗi augmentation tạo pseudo anomalies riêng trong training.
- Tạo train, validation và test độc lập ở cấp raw series, trước khi sliding window.
- Fit normalization trên normal train; áp dụng cùng transform cho validation/test. Không fit trên test hoặc chuẩn hóa riêng từng test window làm mất anomaly.
- Test injector phải là code riêng, không gọi CAP/PointAdd/TrendAdd/Diff-CutPaste training augmentation.
- Giữ các đoạn normal trong test để đánh giá cảnh báo sai; lưu point labels và vị trí event [start, end).
Normal data
- Bắt đầu từ periodic signal có noise nhỏ: x(t) = Asin(2pi*t/T + phase) + noise(t).
- Dùng ít nhất 2 channels có dependency được biết trước để đánh giá correlation.
- Ưu tiên dùng cùng một bộ normal đa biến cho cả sáu loại test để chỉ cần train một lần cho mỗi variant/seed. Các channels phải được model xử lý cùng nhau.
- Ví dụ hai channels chia sẻ latent signal, có noise riêng. Test normal dùng cùng phân bố tham số với train nhưng là realization mới.
- Không dùng dữ liệu iid trắng làm bộ normal duy nhất nếu việc cắt/dán patch vẫn tạo sample normal hoàn toàn; kiểm tra augmentation có tạo tín hiệu học phù hợp.
Sáu loại test anomaly
Loại	Generator làm gì	Điều kiện cần giữ
Global point	Đặt một timestamp vượt rõ normal envelope	Bất thường so với toàn chuỗi
Contextual point	Đặt một giá trị sai kỳ vọng tại phase/ngữ cảnh hiện tại	Giá trị vẫn trong global normal range
Shape	Đổi waveform hoặc harmonic composition của một đoạn	Cố giữ amplitude và period
Seasonal	Thay frequency trong một đoạn	Giữ amplitude, ưu tiên phase liên tục
Trend	Thêm gradual drift tăng/giảm trong một đoạn	Tránh jump lớn tại biên áp đảo drift
Correlation	Thay dependency giữa channels trong một đoạn	Mỗi channel riêng vẫn có marginal behavior hợp lý


Correlation cần thiết kế cẩn thận: không chỉ chèn spike hoặc trend lớn vào một channel rồi gọi là correlation anomaly. Có thể thay thành phần latent chia sẻ bằng một process độc lập có cùng phân bố và temporal dynamics; kiểm tra cả biên nối để tránh model chỉ phát hiện discontinuity.

Kiểm tra bằng plot và thống kê đơn giản rằng correlation đổi nhưng mean/variance và hành vi riêng của từng channel không đổi rõ rệt. Không tuyên bố cô lập hoàn hảo nếu generator còn tạo thêm tín hiệu khác.
Quy mô ban đầu
- Một mức độ bất thường vừa phải cho mỗi loại; không cần severity sweep.
- Gợi ý: 20 normal train series, 5 normal validation series; 20 test series cho mỗi loại, mỗi series có một event và phần normal đủ dài.
- Có thể bắt đầu với series length 4096 và điều chỉnh period/event duration theo window length hiện có. Pattern events phải đủ dài để quan sát pattern; point event dài 1 timestamp.
- Đây là defaults đề xuất, không phải thông số từ paper. Tự điều chỉnh cho phù hợp model/tài nguyên và ghi thông số cuối cùng.
- Kiểm tra dữ liệu trước main run; không sửa generator sau khi xem ranking để làm một phương pháp thắng.
Tài liệu generator bắt buộc
Trong report, mô tả ngắn nhưng đủ tái tạo:
- Công thức normal signal; số channels, dependency, noise và phân bố tham số.
- Kích thước và cách split dữ liệu.
- Từng loại anomaly sửa giá trị thế nào, ở channel nào, vị trí nào, độ dài và cường độ bao nhiêu.
- Generation seed, label convention và cách tránh boundary artifacts.
Lưu config và generated data hoặc seed/config đủ để tái tạo chính xác.
4. Chạy 5 seeds
- Training seeds: [0, 1, 2, 3, 4]. Seed model initialization, augmentation và dataloader.
- Sinh bộ train/validation/test một lần với data seed riêng, ví dụ 2026, và giữ cố định cho mọi variants/seeds. Như vậy 5 seeds đo biến thiên do training; ghi rõ trong report.
- Mỗi variant/seed được train một lần, rồi evaluate trên các loại test liên quan. Không train riêng cho từng loại anomaly.
- Nếu dùng chung normal đa biến như đề xuất: 4 variants x 5 seeds = 20 lượt train, thêm SameCAP x 5 = 5; tổng 25 lượt train.
- Nếu code bắt buộc tách univariate/multivariate setup, ghi lý do và số lượt thực tế; không tự tách khi không cần.
- Dùng cùng số epoch hoặc cùng early-stopping rule; chọn checkpoint bằng validation, không bằng main-test metrics.
- Chạy smoke nhỏ trước, sau đó chạy toàn bộ 5 seeds. Không dùng smoke results làm kết quả chính.
5. Evaluation
- CAP, PointAdd, TrendAdd, Diff-CutPaste: evaluate đủ 6 loại anomaly.
- SameCAP: chỉ cần evaluate correlation.
- Dùng cùng test data, valid timestamps, label alignment và scoring rule cho mọi model.
- Kiểm tra score theo window hay timestamp; ghi rõ cách mapping/gộp overlapping windows, tránh bỏ sót point event.
Metrics bắt buộc:
1. RPA F1: tái sử dụng đúng Revised Point Adjusted evaluator của paper/repo. Không thay bằng PA F1 hoặc raw F1. Kiểm tra evaluator có tự optimize threshold trên test không; tránh dùng main test để chọn threshold.
2. PR-AUC: tính từ continuous raw scores và point labels, trước point adjustment. Ghi rõ dùng trapezoidal PR-AUC; nếu lưu average precision thì đặt tên AP riêng.
3. Event detection recall: tỷ lệ ground-truth events có ít nhất một predicted-positive timestamp nằm trong event.
Chọn threshold trên validation rồi cố định cho các loại test. Default đơn giản: threshold target point FPR 1% trên clean validation cho từng model; lưu threshold và achieved validation FPR. Báo cáo test normal FPR như một kiểm tra hỗ trợ event recall, không thêm nghiên cứu threshold sweep.

Với RPA, xác minh đúng định nghĩa/cách tổng hợp khi có nhiều series; không nối hai series thành một event. Nếu evaluator chưa xác minh được, tiếp tục các metric khác và báo rõ RPA unavailable, không bịa metric thay thế.

Lưu kết quả từng seed trước khi tính mean và sample standard deviation qua 5 seeds. Không coi các timestamps là seeds độc lập.
6. Outputs cần bàn giao
Lưu code/config/results riêng cho thí nghiệm này, không ghi đè kết quả AIOps cũ. Không áp đặt cấu trúc phức tạp; có thể dùng experiments/anomaly_types/ và results/anomaly_types/.

Bàn giao:
1. Code generator và phần tích hợp các augmentation, training, evaluation.
2. Config cuối cùng, generation seed, training seeds và câu lệnh chạy lại chính xác.
3. Training logs/checkpoints và scores/labels/event metadata để tính lại metrics mà không cần train lại.
4. metrics_per_seed.csv với tối thiểu: variant, seed, anomaly_type, rpa_f1, pr_auc, event_recall, normal_fpr, threshold, status.
5. summary.csv: mean ± std cho từng variant và anomaly type, kèm số seeds hoàn thành.
6. Ba heatmaps PNG: RPA F1, PR-AUC, event recall. Rows là 6 anomaly types; columns là 5 variants. SameCAP ngoài correlation là N/A; missing/failed cũng là N/A, không điền 0.
7. Một vài plots cố định minh họa generator cho đủ 6 loại; không cần bộ hình lớn.
8. report.md ngắn, khoảng 1–2 trang, gồm generator được tạo thế nào, cấu hình chính, kết quả, nhận xét và hạn chế.
Report tập trung:
- Augmentation nào mạnh/yếu ở từng loại.
- CAP có tốt nhất ở mọi loại không.
- CAP vs Diff-CutPaste: bước Add đóng góp thế nào.
- CAP vs SameCAP trên correlation.
- Biến thiên giữa 5 seeds và kết quả nào chưa đủ bằng chứng.
Không suy ra nguyên nhân kết quả AIOps/SWaT chỉ từ synthetic data; không chạy thêm hai benchmark đó trong task này.
7. Cách thực hiện và hoàn tất
- Tự xử lý các quyết định triển khai thông thường và ghi assumptions; không dừng liên tục xin xác nhận.
- Chỉ kiểm tra cần thiết: split không rò rỉ, labels đúng, generator đúng loại, score alignment và metric cases cơ bản. Không dựng thêm test framework lớn.
- Giữ môi trường baseline đang chạy được; nếu cần dependency mới thì thay đổi tối thiểu.
- Không thuê GPU hoặc phát sinh billing mới khi chưa được người dùng cho phép.
- Nếu thiếu tài nguyên/lỗi môi trường: hoàn thành phần có thể làm, lưu trạng thái và exact resume command; ghi rõ phần chưa chạy. Không gọi task hoàn tất chỉ vì đã viết script.
- Chỉ báo hoàn tất khi đã có kết quả 5 seeds cho ma trận trên, summary, heatmaps và report ngắn; nếu có lượt thất bại phải nêu rõ số lượt/seeds còn thiếu.
Bắt đầu từ repository và baseline AIOps đang chạy được, sau đó triển khai và chạy đúng phạm vi trên.