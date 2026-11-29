"""Save paired augmentation diagnostics and aggregate completed CAP runs."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

from .augmentation import VARIANTS, blend_radius


def save_figure(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=220)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def plot_example(path, caption, reference, original, smooth, start, length, radius):
    end = start + length
    time = np.arange(len(reference))
    channels = reference.shape[1]
    fig, axes = plt.subplots(channels * 2, 2, figsize=(10, 5 * channels),
                             squeeze=False, layout="constrained")
    fig.suptitle(caption)
    for channel in range(channels):
        top, bottom = axes[channel * 2:channel * 2 + 2]
        for ax, variant, color, augmented in zip(
                top, ("Original CAP", "Smooth CAP"), ("#b84b28", "#256092"),
                (original, smooth)):
            ax.plot(time, reference[:, channel], "--", color="#626262", label="Chuỗi đích")
            ax.plot(time, augmented[:, channel], color=color, label=variant)
            ax.set_title(variant)
            ax.legend()
            ax.set_ylabel(f"Kênh {channel + 1}")
        top[1].sharey(top[0])
        for ax, title, left, right in (
                (bottom[0], "Biên trái", start - 3, start + radius + 3),
                (bottom[1], "Biên phải", end - radius - 3, end + 3)):
            view = slice(max(0, left), min(len(time), right))
            ax.plot(time[view], original[view, channel], color="#b84b28", label="Original CAP")
            ax.plot(time[view], smooth[view, channel], color="#256092", label="Smooth CAP")
            ax.set_title(title)
            ax.set_xlabel("Chỉ số trong cửa sổ")
            ax.legend()
        for ax in (*top, *bottom):
            left, right = ax.get_xlim()
            ax.axvspan(start - .5, start + radius - .5, color="#eab55d", alpha=.2)
            ax.axvspan(end - radius - .5, end - .5, color="#eab55d", alpha=.2)
            ax.axvspan(start + radius - .5, end - radius - .5, color="#6ca987", alpha=.12)
            for edge in (start - .5, end - .5):
                ax.axvline(edge, color="#555555", ls=":", lw=1)
            ax.set_xlim(left, right)
    save_figure(fig, path)


def diagnostics(output, kpi, seed, clean, original, smooth, ids, placements, *, blend_percent=10):
    if (output / "augmentation_summary.csv").exists():
        return
    end = placements[:, 2] + placements[:, 3]
    eligible = np.flatnonzero((placements[:, 2] > 0) & (end < clean.shape[1]))
    examples = set(np.random.default_rng(seed).choice(eligible, 4, replace=False))
    records = []
    for row, (sample_id, (source, source_start, start, length)) in enumerate(zip(ids, placements)):
        radius = blend_radius(length, blend_percent)
        end = start + length
        core = slice(start + radius, end - radius)
        patch = slice(start, end)
        ref, orig, sm = clean[sample_id], original[row], smooth[row]
        np.testing.assert_array_equal(orig[:start], sm[:start])
        np.testing.assert_array_equal(orig[end:], sm[end:])
        np.testing.assert_array_equal(orig[core], sm[core])
        np.testing.assert_array_equal(sm[[start, end - 1]], ref[[start, end - 1]])
        for variant, array in zip(VARIANTS, (orig, sm)):
            records.append(dict(
                variant=variant, sample_id=sample_id, source_id=source, source_start=source_start,
                paste_start=start, length=length, blend_points=radius,
                jump_left=np.linalg.norm(array[start] - array[start - 1]) if start else None,
                jump_right=np.linalg.norm(array[end - 1] - array[end]) if end < len(ref) else None,
                patch_norm=np.linalg.norm(array[patch] - ref[patch]),
                core_norm=np.linalg.norm(array[core] - ref[core])))
        if row in examples:
            caption = f"Seed {seed} · sample_id {sample_id} · a={start}, L={length}, r={radius}"
            plot_example(output / f"augmentation_{sample_id}", caption, ref, orig, sm,
                         start, length, radius)
            np.savez_compressed(output / f"augmentation_{sample_id}.npz", reference=ref,
                                original=orig, smooth=sm, kpi=kpi, seed=seed, sample_id=sample_id,
                                source_id=source, source_start=source_start, start=start,
                                length=length, radius=radius)
    frame = pd.DataFrame(records)
    frame.to_csv(output / "augmentation.csv", index=False)
    frame.groupby("variant")[["jump_left", "jump_right", "patch_norm", "core_norm"]].agg(
        ["count", "mean", "std", "median"]).to_csv(output / "augmentation_summary.csv")


def summarize(output, seeds, count):
    rows = []
    for seed in seeds:
        for variant in VARIANTS:
            root = output / variant / f"seed_{seed}"
            directories = [root / f"kpi_{i:02d}" for i in range(count)]
            if not all((path / "metrics.json").exists() for path in directories):
                continue
            labels, scores = [], []
            for path in directories:
                with np.load(path / "test_scores.npz") as data:
                    labels.append(data["labels"])
                    scores.append(data["scores"])
            precision, recall, _ = precision_recall_curve(np.concatenate(labels),
                                                          np.concatenate(scores))
            pr_auc = float(auc(recall, precision))
            (root / "metrics.json").write_text(json.dumps(dict(pr_auc=pr_auc, kpis=count)) + "\n")
            rows.append(dict(seed=seed, variant=variant, pr_auc=pr_auc))
    frame = pd.DataFrame(rows, columns=["seed", "variant", "pr_auc"])
    frame.to_csv(output / "per_seed.csv", index=False)
    frame.groupby("variant").pr_auc.agg(["mean", "std", "count"]).to_csv(output / "summary.csv")
    paired = frame.pivot(index="seed", columns="variant", values="pr_auc").reindex(columns=VARIANTS)
    paired = paired.dropna()
    if paired.empty:
        return
    paired["delta"] = paired.smooth_cap - paired.original_cap
    paired.to_csv(output / "paired.csv")
    statistics = paired.delta.agg(["mean", "std", "count"])
    statistics["smooth_wins"] = (paired.delta > 0).sum()
    statistics.to_csv(output / "paired_summary.csv", header=["delta"])
    fig, ax = plt.subplots(layout="constrained")
    for seed, row in paired.iterrows():
        ax.plot([0, 1], row[list(VARIANTS)], marker="o", label=f"Seed {seed}")
    ax.set_xticks([0, 1], ["Original CAP", "Smooth CAP"])
    ax.set_ylabel("PR-AUC micro")
    ax.legend()
    save_figure(fig, output / "paired")
