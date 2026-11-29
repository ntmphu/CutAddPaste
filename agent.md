# Experiment: Original CAP vs Smooth CAP trên AIOps

## 1. Bối cảnh

Repository CutAddPaste đã được clone và baseline đã chạy được trên AIOps
(trong project có thể được gọi là AILops).

Nhiệm vụ là bổ sung một thực nghiệm so sánh Original CAP với Smooth CAP.
Tái sử dụng pipeline hiện có, không xây lại project từ đầu.

Trước khi sửa code:
- Đọc hướng dẫn trong repository.
- Xác định augmentation CAP, data loader, training loop, checkpoint selection
  và evaluator đang được baseline sử dụng.
- Kiểm tra cách score từ các cửa sổ được tổng hợp về chuỗi thời gian.
- Không tự suy đoán tên file, đường dẫn dữ liệu hoặc lệnh chạy.

## 2. Mục tiêu

Kiểm tra việc giảm các bước nhảy nhân tạo tại biên patch có cải thiện
khả năng phát hiện anomaly thật trên AIOps hay không.

Câu hỏi nghiên cứu:

> Does reducing artificial patch-boundary discontinuities improve
> CutAddPaste's generalization to real anomalies on AIOps?

Thực nghiệm đánh giá tác động của xử lý biên đến khả năng tổng quát hóa.
Không mặc định rằng kết quả sẽ chứng minh model học shortcut.

## 3. Phạm vi

Chỉ thực hiện:
- Dataset: AIOps/AILops hiện có trong repository.
- Hai biến thể: original_cap và smooth_cap.
- Năm training seed: 0, 1, 2, 3, 4.
- Tổng cộng 10 lượt train chính.
- Đánh giá trên cùng tập test AIOps có anomaly thật.
- Báo cáo kết quả và hình minh họa augmentation.

Không thực hiện:
- UCR.
- Boundary-aligned CAP.
- PointAdd, TrendAdd, Diff-CutPaste hoặc SameCAP.
- Bộ synthetic test riêng.
- Hyperparameter sweep hoặc thay đổi kiến trúc không cần thiết.

## 4. Hai model được train riêng biệt

| Biến thể | Dữ liệu train |
| --- | --- |
| Original CAP | Normal + pseudo-anomaly sinh bằng CAP thường |
| Smooth CAP | Normal + pseudo-anomaly sinh bằng Smooth CAP |

Không trộn hai loại pseudo-anomaly trong dữ liệu train của một model.

Với mỗi seed:
1. Khởi tạo và train model Original CAP.
2. Khởi tạo lại từ cùng trạng thái ban đầu và train model Smooth CAP.
3. Đánh giá cả hai trên cùng tập test.

Không tiếp tục fine-tune model Original để tạo model Smooth.

## 5. Định nghĩa augmentation

### 5.1. Original CAP

Giữ nguyên quy trình tạo patch của baseline:
- Chọn cửa sổ nguồn và đích.
- Chọn vị trí, độ dài patch.
- Thực hiện các phép biến đổi CAP hiện có.
- Dán trực tiếp patch đã biến đổi vào cửa sổ đích.

Không thay đổi các phép biến đổi gốc để phục vụ smoothing.

### 5.2. Smooth CAP

Smoothing là bước cuối cùng, sau khi đã tạo xong patch bằng quy trình CAP gốc.

Ký hiệu:
- X: cửa sổ đích trước augmentation.
- P: patch sau tất cả phép biến đổi CAP.
- a: vị trí bắt đầu dán.
- L: độ dài patch.
- j: chỉ số trong patch, từ 0 đến L - 1.
- c: chỉ số kênh.
- r = ceil(0.1 * L): độ dài vùng blend ở mỗi đầu.

Trọng số:

w[j] =
    0.5 * (1 - cos(pi * j / (r - 1)))
        nếu 0 <= j < r

    1
        nếu r <= j < L - r

    0.5 * (1 - cos(pi * (L - 1 - j) / (r - 1)))
        nếu L - r <= j < L

Kết quả:

X_aug[a + j, c] =
    (1 - w[j]) * X[a + j, c] + w[j] * P[j, c]

Yêu cầu:
- Blend cosine ở khoảng 10% đầu và 10% cuối.
- Giữ nguyên phần lõi còn lại.
- Dùng cùng trọng số w[j] cho mọi kênh.
- Giữ nguyên dữ liệu ngoài patch.
- Không dịch chuyển hoặc scale lại toàn bộ patch.
- Không tăng biên độ phần lõi để bù cường độ bị giảm tại biên.
- Không normalize riêng từng biến thể sau augmentation.

Ví dụ L = 100:
- j = 0..9: trọng số tăng từ 0 đến 1.
- j = 10..89: trọng số bằng 1.
- j = 90..99: trọng số giảm từ 1 về 0.

Do làm tròn, tỷ lệ lõi có thể khác nhẹ 80% nếu L không chia hết cho 10.
Ghi rõ quy tắc làm tròn trong báo cáo.

### 5.3. Patch quá ngắn

Cấu hình thực nghiệm phải bảo đảm L >= 20 để mỗi vùng blend có ít nhất
hai điểm và tránh trường hợp r - 1 bằng 0.

Áp dụng cùng phân phối độ dài hợp lệ cho cả Original và Smooth.

Nếu baseline đang cho phép L < 20:
- Bổ sung giới hạn chung cho hai biến thể.
- Ghi rõ thay đổi này so với baseline cũ.
- Train lại Original trong cùng cấu hình thực nghiệm.
- Không dùng kết quả baseline cũ làm đối chứng chính nếu cấu hình khác.

## 6. Dữ liệu và tránh leakage

Tái sử dụng dataset và cách tiền xử lý của baseline.

Yêu cầu:
- Giữ nguyên train/test split chính thức đang sử dụng.
- Tách validation từ phần train trước khi tạo sliding windows.
- Không để cửa sổ chồng lấn xuất hiện ở cả train và validation.
- Fit scaler bằng phần train; dùng cùng scaler cho validation và test.
- Giữ nguyên chính sách chọn dữ liệu normal của baseline và mô tả rõ.
- Không dùng nhãn hoặc kết quả test để điều chỉnh augmentation,
  chọn checkpoint, chọn ngưỡng hoặc hyperparameter.
- Giữ nguyên thứ tự thời gian trong quá trình đánh giá.

Không tự đổi cách xử lý missing values, window size, stride, số kênh
hoặc lựa chọn chuỗi nếu không cần thiết.

## 7. Ghép cặp điều kiện giữa hai biến thể

Với mỗi seed, giữ giống nhau:
- Dữ liệu và split.
- Khởi tạo trọng số model.
- Thứ tự batch.
- Cửa sổ nguồn và đích.
- Vị trí, độ dài patch.
- Tham số của các phép biến đổi CAP.
- Tỷ lệ normal/pseudo-anomaly.
- Kiến trúc, loss, optimizer, learning rate, batch size.
- Số epoch tối đa và quy tắc chọn checkpoint.

Nên tạo augmentation plan có thể tái lập:
- sample_id và epoch nếu augmentation thay đổi theo epoch.
- source_id, destination_id.
- vị trí bắt đầu và độ dài patch.
- các tham số ngẫu nhiên của CAP.

Hai biến thể đọc cùng plan, chỉ khác bước dán cuối cùng.

Tách RNG của augmentation khỏi RNG dùng cho model và data loader.
Chỉ đặt cùng global seed chưa đủ bảo đảm hai pipeline lấy cùng patch.

Không cần lưu toàn bộ tensor augmentation nếu metadata và seed đã đủ
để tái tạo chính xác.

## 8. Validation và chọn checkpoint

Dùng một validation set chung, cố định, cho cả hai model:

- 50% normal.
- 25% pseudo-anomaly Original CAP.
- 25% pseudo-anomaly Smooth CAP.

Các mẫu Original/Smooth được tạo theo cặp từ cùng patch và cùng
cửa sổ đích. Chỉ dùng dữ liệu thuộc validation để tạo các mẫu này.

Tạo bộ validation một lần bằng seed cố định, ví dụ 2026.
Giữ nguyên qua các epoch và dùng chung cho 5 training seed.

Lưu ý:
- Việc trộn Original/Smooth chỉ áp dụng cho validation.
- Dữ liệu train của mỗi model vẫn chỉ dùng augmentation tương ứng.

Chọn checkpoint có cross-entropy trung bình thấp nhất trên validation chung.
Train tối đa 80 epoch cho mỗi lượt chính.
Nếu baseline có cấu hình khác cần giữ để tương thích, ghi rõ cấu hình thực tế
và áp dụng giống nhau cho cả hai biến thể.

Không dùng test PR-AUC hoặc test F1 để chọn checkpoint.

## 9. Lịch chạy

### Smoke test

Chạy riêng:
- original_cap, seed 0, 2 epoch.
- smooth_cap, seed 0, 2 epoch.

Kiểm tra:
- Training và validation chạy được.
- Checkpoint được lưu và load đúng.
- Evaluator hoạt động.
- Hình augmentation đúng với tensor thực tế.
- Không có lỗi shape, NaN hoặc inf.

Kết quả smoke test không đưa vào bảng kết quả chính.

### Bộ thực nghiệm chính

Chạy:
- original_cap với seed 0, 1, 2, 3, 4.
- smooth_cap với seed 0, 1, 2, 3, 4.

Mỗi run lưu riêng:
- Cấu hình cuối cùng.
- Seed và thông tin môi trường.
- Git commit nếu có.
- Training/validation logs.
- Checkpoint được chọn và epoch tương ứng.
- Test scores và nhãn đã căn chỉnh.
- Metrics.

Hỗ trợ chạy lại run bị lỗi mà không ghi đè run đã hoàn tất.

## 10. Đánh giá

### Metric chính

Dùng PR-AUC trên anomaly score gốc của tập test.

Trước khi chạy:
- Kiểm tra hàm metric hiện tại là average precision hay diện tích
  dưới PR curve bằng quy tắc tích phân.
- Dùng cùng một implementation cho cả hai biến thể.
- Ghi rõ định nghĩa trong báo cáo; không coi hai cách tính là đồng nhất.
- Không dùng point-adjustment để sửa score trước khi tính PR-AUC chính.

Giữ nguyên cách:
- Tổng hợp score của các cửa sổ chồng lấn.
- Căn chỉnh score với timestamp và label.
- Gộp metric giữa các chuỗi.

Nếu evaluator hiện tại có nhiều cách gộp, chọn một quy tắc cố định
trước khi xem kết quả và mô tả rõ macro/micro, các chuỗi bị loại,
cùng cách xử lý chuỗi không có positive label.

### Metric phụ

Có thể giữ các metric baseline đã hỗ trợ, nhưng không bắt buộc
mở rộng evaluator chỉ để thêm metric phụ.

Nếu báo cáo precision, recall, F1 hoặc event recall:
- Ghi rõ quy tắc chọn ngưỡng.
- Dùng cùng quy tắc cho hai biến thể.
- Không tối ưu ngưỡng bằng test labels.
- Phân biệt metric thường và metric có point-adjustment.

## 11. Thống kê kết quả

Xuất bảng từng seed và bảng mean ± sample standard deviation
qua 5 seed, dùng ddof = 1.

Bảng chính:

| Method | PR-AUC mean ± std |
| --- | --- |
| Original CAP | Kết quả thực tế |
| Smooth CAP | Kết quả thực tế |

Với mỗi seed s, tính:

delta_s = PR_AUC_smooth_s - PR_AUC_original_s

Báo cáo thêm:
- Mean và std của delta_s.
- Smooth thắng ở bao nhiêu trong 5 seed.
- Paired plot nối hai kết quả cùng seed.

Phân biệt rõ độ biến thiên giữa training seed với độ biến thiên
giữa các chuỗi dữ liệu. Không xem các cửa sổ chồng lấn như các
lần lặp thí nghiệm độc lập.

Không điền số minh họa vào bảng kết quả cuối cùng.

## 12. Kiểm tra tác động của augmentation

Với các cặp augmentation giống nhau về dữ liệu và tham số, xác minh:
- Ngoài patch: Original và Smooth giống nhau.
- Trong lõi: Original và Smooth giống nhau.
- Smooth chỉ thay đổi hai vùng blend.
- Trọng số nằm trong [0, 1].
- Hai điểm đầu/cuối patch sau blend bằng giá trị chuỗi đích
  tại chính các vị trí tương ứng.
- Tensor có cùng shape và chỉ chứa giá trị hữu hạn.

Đo trên một tập mẫu cố định, không dựa vào kết quả test:

1. Boundary jump:
   - Độ chênh giữa điểm trước patch và điểm đầu patch.
   - Độ chênh giữa điểm cuối patch và điểm sau patch.
   - Dùng cùng cách tổng hợp qua kênh cho cả hai biến thể.
   - Không mặc định giá trị sau smoothing phải bằng 0:
     chuỗi đích vẫn có dao động tự nhiên.

2. Cường độ thay đổi:
   - Frobenius norm ||X_aug - X|| trên toàn patch.
   - Cùng đại lượng trên phần lõi.
   - Phần lõi phải có cùng kết quả giữa hai biến thể.

Báo cáo các thống kê này để đánh giá khả năng smoothing đã làm
pseudo-anomaly yếu đi. Không tự động rescale để cân bằng cường độ.

## 13. Visualization bắt buộc trong báo cáo

Chọn 3–5 ví dụ bằng seed cố định, độc lập với kết quả model.

Mỗi ví dụ dùng cùng:
- Cửa sổ nguồn và đích.
- Patch đã biến đổi.
- Vị trí, độ dài và tham số augmentation.

Xuất một figure gồm:
1. Toàn cửa sổ: Original CAP và chuỗi đích trước augmentation.
2. Toàn cửa sổ: Smooth CAP và cùng chuỗi đích.
3. Phóng to biên trái, chồng Original và Smooth.
4. Phóng to biên phải, chồng Original và Smooth.

Yêu cầu:
- Hai hình toàn cửa sổ dùng chung thang trục.
- Hai đường trong mỗi hình zoom dùng chung thang trục.
- Đánh dấu vị trí bắt đầu/kết thúc patch.
- Tô nhẹ hai vùng blend.
- Đánh dấu phần lõi giữ nguyên.
- Legend, màu sắc và line style nhất quán.
- Ghi seed, sample_id, vị trí patch, L và r trong caption hoặc metadata.
- Nếu có nhiều kênh, vẽ theo kênh với nhãn rõ ràng;
  không lấy trung bình kênh làm mất cấu trúc.
- Vẽ đúng dữ liệu sau augmentation, không tự làm mượt đường hiển thị.
- Xuất PNG độ phân giải tốt và SVG hoặc PDF dạng vector.

Mục đích:
- Cho thấy khác biệt ở biên.
- Xác minh phần lõi bất thường được giữ nguyên.
- Không dùng hình minh họa augmentation làm bằng chứng thay thế
  cho hiệu quả phát hiện anomaly.

## 14. Báo cáo ngắn

Tạo báo cáo Markdown bằng tiếng Việt, gồm:

1. Câu hỏi nghiên cứu và phạm vi.
2. Dataset, split, preprocessing và validation.
3. Công thức cosine blending và quy tắc làm tròn.
4. Cấu hình train và cách ghép cặp seed/augmentation.
5. Hình Original/Smooth và zoom hai biên.
6. Thống kê boundary jump và cường độ augmentation.
7. Bảng PR-AUC từng seed, mean ± std, paired differences.
8. Nhận xét, hạn chế và kết luận.

Diễn giải kết quả:

| Kết quả | Diễn giải |
| --- | --- |
| Smooth tốt hơn nhất quán | Giảm vết nối giúp tổng quát hóa tốt hơn trên AIOps; gợi ý ảnh hưởng bất lợi của biên nhân tạo |
| Smooth kém hơn | Biên có thể hữu ích, hoặc blending làm yếu tín hiệu anomaly |
| Kết quả tương đương so với biến thiên seed | Chưa thấy ảnh hưởng rõ của xử lý biên trong setup này |

Không khẳng định:
- Model chắc chắn học shortcut chỉ vì Smooth tốt hơn.
- Model chắc chắn không dùng shortcut vì kết quả tương đương.
- Kết quả AIOps đại diện cho mọi dataset hoặc mọi loại anomaly.

## 15. Deliverables

Tích hợp theo cấu trúc repository hiện có, gồm:
- Implementation smooth_cap có thể chọn bằng cấu hình hoặc CLI.
- Cấu hình chạy hai biến thể với 5 seed.
- Lệnh/script smoke test và bộ chạy chính.
- Cơ chế tái lập các cặp augmentation.
- Checkpoint, logs, scores và metrics của từng run.
- CSV kết quả từng seed và bảng tổng hợp.
- Script tạo visualization từ dữ liệu thực tế.
- Hình augmentation và paired metric plot.
- Báo cáo Markdown ngắn.
- Hướng dẫn tái lập bằng các lệnh thực sự đã kiểm tra.

Không commit raw dataset, checkpoint lớn hoặc artifacts nặng vào Git.
Lưu chúng trong thư mục output phù hợp và cấu hình ignore nếu cần.

## 16. Tiêu chí hoàn thành

- [ ] Chỉ hai biến thể Original CAP và Smooth CAP.
- [ ] Hai model train riêng, không trộn augmentation trong train.
- [ ] Cosine blend chỉ ở 10% đầu/cuối, lõi giữ nguyên.
- [ ] Điều kiện và augmentation được ghép cặp theo seed.
- [ ] Không có train/validation/test leakage.
- [ ] Smoke test của cả hai biến thể chạy được.
- [ ] Hoàn tất 10 lượt train chính hoặc ghi rõ run nào bị chặn.
- [ ] Đánh giá bằng cùng evaluator trên test AIOps.
- [ ] Có PR-AUC từng seed, mean ± std và paired differences.
- [ ] Có 3–5 ví dụ augmentation và zoom hai biên trong báo cáo.
- [ ] Có thống kê mức thay đổi biên và cường độ augmentation.
- [ ] Có hướng dẫn tái lập và các hạn chế của kết luận.

Nếu không thể chạy do thiếu dữ liệu, GPU hoặc dependency, hoàn tất
phần có thể làm và ghi rõ phần chưa chạy. Không tạo kết quả giả
hoặc báo thành công khi chưa có bằng chứng.