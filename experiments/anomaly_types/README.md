# Thí nghiệm synthetic CutAddPaste

Chạy từ root của repo bằng môi trường AIOps hiện có. Dùng process có quyền truy cập CUDA để tái chạy thiết lập RTX 5090. Đường dẫn output của lượt mới phải chưa tồn tại.

```sh
.venv/bin/python -m experiments.anomaly_types.diagnostics experiments/anomaly_types/full.json results/anomaly_types/full_generator_diagnostics.csv

.venv/bin/python -u -m experiments.anomaly_types.run --config experiments/anomaly_types/smoke.json --output results/anomaly_types/smoke --device cuda
MPLCONFIGDIR=/tmp/cap-mpl .venv/bin/python -m experiments.anomaly_types.plot results/anomaly_types/smoke --from-scores

bash -o pipefail -c '.venv/bin/python -u -m experiments.anomaly_types.run --config experiments/anomaly_types/full.json --output results/anomaly_types/full --device cuda 2>&1 | tee results/anomaly_types/full_console.log'
MPLCONFIGDIR=/tmp/cap-mpl .venv/bin/python -m experiments.anomaly_types.plot results/anomaly_types/full --from-scores
```

Tiếp tục lượt đang dở bằng cùng config và thư mục output. Các seed đã có metrics được bỏ qua. Checkpoint đã ghi hoàn chỉnh được dùng lại nếu thiếu metrics.

```sh
.venv/bin/python -u -m experiments.anomaly_types.run --config experiments/anomaly_types/full.json --output results/anomaly_types/full --device cuda --resume
```

Tính lại điểm từ checkpoint hiện có bằng chế độ evaluate-only, rồi dựng lại báo cáo dạng bảng và hình. Để kiểm tra metric trực tiếp từ raw scores mà không chạy model, dùng riêng lệnh plot với `--from-scores`.

```sh
.venv/bin/python -u -m experiments.anomaly_types.run --config experiments/anomaly_types/full.json --output results/anomaly_types/full --device cuda --evaluate-only
MPLCONFIGDIR=/tmp/cap-mpl .venv/bin/python -m experiments.anomaly_types.plot results/anomaly_types/full --from-scores
```

`dataset.npz` chứa raw series, clean references và point labels. `events.json` chứa series ID và event metadata. `dataset_manifest.json` lưu SHA-256 của bytes từng array. Mỗi thư mục biến thể/seed chứa checkpoint, loss theo epoch, threshold, thời gian, raw point scores, labels, series ID, PR curve và metrics. Scores ở timestamp không hợp lệ là NaN. `environment.json` ghi HEAD của repo cùng phiên bản runtime.
