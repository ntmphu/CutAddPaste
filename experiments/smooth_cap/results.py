"""Render the Vietnamese experiment report from completed run artifacts."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from .augmentation import VARIANTS
from .report import plot_example, summarize


def run_settings(output, seed):
    manifests = sorted(output.glob(f"*/seed_{seed}/config.json"))
    metadata = json.loads(manifests[0].read_text())
    config = metadata["baseline"]
    return config["window_size"], config["cut_rate"], metadata["settings"].get("blend_percent", 10)


def positive_fraction(output, seed):
    metrics = [json.loads(path.read_text()) for path in
               (output / "original_cap" / f"seed_{seed}").glob("kpi_*/metrics.json")]
    return (sum(row["positive_windows"] for row in metrics)
            / sum(row["test_windows"] for row in metrics))


def render(output, seeds, kpis, compare=None):
    summarize(output, seeds, kpis)
    shutil.copyfile(Path(__file__).with_name("README.md"), output / "protocol.md")
    samples = sorted(output.glob("augmentation_*.npz"))
    for path in samples:
        with np.load(path) as data:
            start, length, radius = (int(data[key]) for key in ("start", "length", "radius"))
            caption = (f"Seed {int(data['seed'])} · sample_id {int(data['sample_id'])}"
                       f" · a={start}, L={length}, r={radius}")
            plot_example(path.with_suffix(""), caption, data["reference"],
                         data["original"], data["smooth"], start, length, radius)
    figures = "\n\n".join(f"![Cặp augmentation {path.stem}]({path.with_suffix('.png').name})"
                             for path in samples)
    measurements = pd.read_csv(output / "augmentation.csv")
    diagnostics = measurements.groupby("variant")
    per_seed = pd.read_csv(output / "per_seed.csv")
    scores = per_seed.pivot(index="seed", columns="variant", values="pr_auc").reindex(columns=VARIANTS)
    paired = scores.dropna().assign(delta=lambda frame: frame.smooth_cap - frame.original_cap)
    width, patch, percent = run_settings(output, seeds[0])
    rows = [
        "# Original CAP và Smooth CAP trên AIOps",
        "",
        f"Window và stride {width} điểm, patch tối thiểu {patch} điểm, "
        f"blend {percent}% ở mỗi đầu (làm tròn lên).",
        "",
        "[Thiết kế thí nghiệm và lệnh tái lập](protocol.md).",
        "",
        "## Tác động của blending",
        "",
        f"Thống kê trung bình trên {measurements.sample_id.nunique()} cặp validation cố định. "
        "Các biên thiếu điểm kề được bỏ riêng khi tính bước nhảy.",
        "",
        "| Biến thể | Nhảy biên trái | Nhảy biên phải | Cường độ toàn patch | Cường độ lõi |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for variant, group in diagnostics:
        averages = group[["jump_left", "jump_right", "patch_norm", "core_norm"]].mean()
        rows.append("| " + variant + " | " + " | ".join(f"{x:.4f}" for x in averages) + " |")
    if len(samples):
        rows.extend(["", figures])
    rows.extend(["", "## PR-AUC trên test", "",
                 "Kết quả qua seed được báo cáo bằng mean ± độ lệch chuẩn mẫu (ddof = 1).", "",
                 "| Seed | Original CAP | Smooth CAP | Smooth − Original |",
                 "| ---: | ---: | ---: | ---: |"])
    for seed in seeds:
        if seed in paired.index:
            row = paired.loc[seed]
            rows.append(f"| {seed} | {row.original_cap:.6f} | {row.smooth_cap:.6f} | {row.delta:+.6f} |")
        else:
            values = scores.reindex([seed]).iloc[0]
            cells = " | ".join(f"{x:.6f}" if pd.notna(x) else "—" for x in values)
            rows.append(f"| {seed} | {cells} | Cặp chưa hoàn tất |")
    if len(paired) == len(seeds) and len(seeds) > 1:
        rows.extend(["", "| Biến thể | PR-AUC mean ± std |", "| --- | ---: |"])
        for variant in VARIANTS:
            rows.append(f"| {variant} | {paired[variant].mean():.6f} ± {paired[variant].std():.6f} |")
        wins = (paired.delta > 0).sum()
        rows.extend(["", f"Chênh lệch trung bình là {paired.delta.mean():+.6f} "
                     f"± {paired.delta.std():.6f}. Smooth thắng {wins}/{len(seeds)} seed.",
                     "", "![PR-AUC ghép cặp theo seed](paired.png)", "", "## Kết luận", ""])
        if wins == len(seeds):
            rows.append("Smooth tăng PR-AUC ở mọi seed. Kết quả cho thấy giảm vết nối nhân tạo "
                        "có lợi trong thiết lập AIOps này.")
        elif (paired.delta < 0).all():
            rows.append("Smooth giảm PR-AUC ở mọi seed. Biên có thể chứa tín hiệu hữu ích, "
                        "hoặc blending có thể đã làm yếu pseudo-anomaly.")
        else:
            rows.append("Mức thay đổi PR-AUC khác nhau theo seed. Cần đối chiếu độ lớn "
                        "của chênh lệch với độ biến thiên giữa các lượt huấn luyện.")
        rows.append("Kết quả giới hạn ở thiết lập AIOps này và chưa xác định cơ chế model học shortcut.")
    if compare is not None:
        previous = pd.read_csv(compare / "paired.csv").set_index("seed")
        comparison = previous[["delta"]].rename(columns={"delta": "previous_gap"}).join(
            paired[["delta"]].rename(columns={"delta": "current_gap"}), how="inner")
        comparison["gap_change"] = comparison.current_gap - comparison.previous_gap
        comparison.to_csv(output / "comparison.csv")
        old_width, old_patch, old_percent = run_settings(compare, seeds[0])
        rows.extend(["", f"## Đối chiếu với window {old_width}", "",
                     f"Cấu hình trước dùng patch tối thiểu {old_patch} và "
                     f"blend {old_percent}% ở mỗi đầu.", "",
                     "| Cấu hình | Original CAP | Smooth CAP | Smooth − Original |",
                     "| --- | ---: | ---: | ---: |"])
        for name, frame in ((f"Window {old_width}", previous), (f"Window {width}", paired)):
            rows.append(f"| {name} | {frame.original_cap.mean():.6f} | "
                        f"{frame.smooth_cap.mean():.6f} | {frame.delta.mean():+.6f} |")
        rows.extend(["", f"Chênh lệch Smooth − Original dịch {comparison.gap_change.mean():+.6f} "
                     "trung bình theo cặp seed.", "",
                     "Ba tham số thay đổi đồng thời. Tỷ lệ cửa sổ test có anomaly tăng từ "
                     f"{positive_fraction(compare, seeds[0]):.2%} lên "
                     f"{positive_fraction(output, seeds[0]):.2%} khi đổi kích thước cửa sổ. "
                     "Mỗi giá trị PR-AUC tuyệt đối phản ánh đơn vị gán nhãn của cấu hình đó."])
    if len(seeds) == 1:
        rows.extend(["", "Đây là kết quả smoke test dùng để kiểm tra pipeline."])
    (output / "report.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--kpis", type=int, default=29)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--compare", type=Path, help="Completed experiment to compare against")
    args = parser.parse_args()
    render(args.output, args.seeds, args.kpis, args.compare)


if __name__ == "__main__":
    main()
