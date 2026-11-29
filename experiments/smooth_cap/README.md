# Original CAP và Smooth CAP trên AIOps

Thí nghiệm kiểm tra liệu giảm bước nhảy nhân tạo ở hai biên patch có cải thiện phát hiện anomaly thật trên AIOps. Mỗi lượt theo biến thể và seed train một model riêng cho mỗi KPI, như baseline.

## Dữ liệu và huấn luyện

- Dùng `IOpsCompetition` và train/test split chính thức. Theo thứ tự thời gian, lấy 80% đầu của train cho huấn luyện và 20% cuối cho validation trước khi chia cửa sổ. Dùng `MeanVarNormalize` của baseline, fit riêng trên phần train của từng KPI.
- Cửa sổ và stride đều bằng 32 ở cấu hình ban đầu, và bằng 64 ở cấu hình mở rộng. Cửa sổ có ít nhất một nhãn anomaly được gán lớp 1. Theo yêu cầu giữ cách train baseline, tập train gồm toàn bộ cửa sổ gốc với nhãn thật và thêm số pseudo-anomaly bằng 60% số cửa sổ gốc, làm tròn xuống.
- Validation lấy cửa sổ normal trong phần validation, tạo một cặp pseudo-anomaly từ cùng patch cho mỗi hai cửa sổ normal. Seed 2026 cố định. Tỷ lệ 50% normal, 25% Original, 25% Smooth. Chọn checkpoint có cross-entropy trung bình theo mẫu thấp nhất.
- Giữ kiến trúc, Adam, lịch giảm learning rate theo train loss và batch size của baseline. Smoke dùng seed 0 và 2 epoch. Lượt chính dùng seed 0–4 và 80 epoch.
- Ghép cặp khởi tạo model, shuffle và CAP bằng các RNG riêng. Pseudo-anomaly cố định qua epoch. Dùng cùng lịch sử donor của Original cho cả hai biến thể để giữ hành vi cập nhật tuần tự của CAP baseline và đảm bảo hai bên nhận đúng cùng patch sau biến đổi.

## Cosine blending

Cả hai biến thể bốc độ dài patch bằng cách chặn dưới độ dài ngẫu nhiên theo `min_patch`. Với patch dài `L` và tỷ lệ ở mỗi đầu `p`, mỗi vùng blend có `r = ceil(p × L)` điểm.

| Cấu hình | Window và stride | Độ dài patch | Tỷ lệ blend mỗi đầu |
| --- | ---: | ---: | ---: |
| Ban đầu | 32 | 20–31 | 10% |
| Mở rộng | 64 | 40–63 | 20% |

Ở đầu trái, trọng số tại chỉ số `j` là `0.5 × (1 − cos(πj / (r − 1)))`. Ở đầu phải dùng trọng số đảo thứ tự. Lõi có trọng số 1. Kết quả là `(1 − w) × X + w × P`, với `X` là đích và `P` là patch đã biến đổi. Làm tròn lên có thể làm tỷ lệ lõi nhỏ hơn mức danh nghĩa.

## Đánh giá

Dùng xác suất softmax lớp anomaly cho mỗi cửa sổ test, cùng quy tắc gán nhãn cửa sổ và cắt phần dư cuối chuỗi như baseline. Cửa sổ không chồng lấn ở cấu hình này. Lưu timestamp đầu và cuối của mỗi cửa sổ. Gộp micro các cửa sổ trên tất cả KPI, kể cả cửa sổ âm của KPI không có positive. PR-AUC là tích phân hình thang dưới đường precision–recall của điểm gốc. Không áp ngưỡng hay point-adjustment. File theo từng KPI ghi giá trị trống khi chuỗi không có cửa sổ positive.

## Tái lập

Từ thư mục gốc, dùng môi trường `.venv` với dữ liệu phase 2 của AIOps và quyền truy cập CUDA.

```sh
MPLCONFIGDIR=/tmp/cutaddpaste-mpl .venv/bin/python -u -m experiments.smooth_cap.run --config experiments/smooth_cap/smoke.json --output results/smooth_cap/smoke --device cuda
MPLCONFIGDIR=/tmp/cutaddpaste-mpl .venv/bin/python -u -m experiments.smooth_cap.run --config experiments/smooth_cap/full.json --output results/smooth_cap/full --device cuda
MPLCONFIGDIR=/tmp/cutaddpaste-mpl .venv/bin/python -m experiments.smooth_cap.results results/smooth_cap/full
```

Có thể thêm `--variant original_cap` hoặc `--variant smooth_cap`. Chạy lại cùng lệnh để bỏ qua KPI đã hoàn tất. Mỗi thư mục seed lưu cấu hình, thông tin môi trường và các thư mục KPI chứa log epoch, checkpoint, điểm test, nhãn và metrics. Thư mục output lưu CSV tổng hợp, đồ thị theo cặp và bốn ví dụ augmentation lấy bằng seed cố định từ validation của KPI đầu tiên. Hình dùng dữ liệu trực tiếp từ bước augmentation, trước khi loader chuyển sang float32. Vùng cam là vùng blend, vùng xanh là lõi. Boundary jump dùng chuẩn L2 qua các kênh và bỏ biên thiếu điểm kề. Cường độ thay đổi dùng chuẩn Frobenius.

Khoảng biến thiên qua seed phản ánh việc huấn luyện lặp lại trên cùng dữ liệu. Kết quả trên AIOps không đủ để khẳng định model học shortcut hay suy rộng sang dataset khác. Blending có thể làm giảm cường độ pseudo-anomaly toàn patch, vì vậy cần đọc PR-AUC cùng thống kê cường độ và độ nhảy biên.

### Cấu hình window 64

```sh
MPLCONFIGDIR=/tmp/cutaddpaste-mpl .venv/bin/python -u -m experiments.smooth_cap.run --config experiments/smooth_cap/smoke_w64.json --output results/smooth_cap/smoke_w64 --device cuda
MPLCONFIGDIR=/tmp/cutaddpaste-mpl .venv/bin/python -u -m experiments.smooth_cap.run --config experiments/smooth_cap/full_w64.json --output results/smooth_cap/full_w64 --device cuda
MPLCONFIGDIR=/tmp/cutaddpaste-mpl .venv/bin/python -m experiments.smooth_cap.results results/smooth_cap/full_w64 --compare results/smooth_cap/full
```

Cấu hình window 64 đặt `features_len = 10` để khớp với đầu ra CNN. Các lớp CNN và quy tắc huấn luyện vẫn theo baseline. Patch 40–63 điểm có vùng blend 8–13 điểm mỗi đầu. Đối chiếu với window 32 cho thấy ảnh hưởng của thay đổi đồng thời nhiều tham số. Window mới cũng thay đổi số cửa sổ và tỷ lệ nhãn positive trong phép đo PR-AUC.
