"""Aggregate seed-level metrics and produce PNG outputs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .augmentations import VARIANTS
from .generators import TYPES
from .run import METRICS, metrics

VARIANT_LABELS = ("CAP", "PointAdd", "TrendAdd", "Diff-CutPaste", "SameCAP")
TYPE_LABELS = ("Global point", "Contextual point", "Shape", "Seasonal", "Trend", "Correlation")
TITLES = ("RPA F1", "PR-AUC", "Event detection recall")


def aggregate(out, from_scores):
    cfg = json.loads((out / "config.json").read_text())
    events = json.loads((out / "events.json").read_text())
    rows = []
    for variant in VARIANTS:
        for seed in cfg["seeds"]:
            run = out / variant / str(seed)
            path = run / "metrics.csv"
            kinds = TYPES if variant != "samecap" else ("correlation",)
            if not path.exists():
                rows.extend(dict(variant=variant, seed=seed, anomaly_type=k, status="missing")
                            for k in kinds)
                continue
            records = pd.read_csv(path).to_dict("records")
            if from_scores:
                with np.load(run / "scores.npz") as raw:
                    for row in records:
                        kind = row["anomaly_type"]
                        ids = set(raw[kind + "_ids"])
                        selected = [event for event in events if event["series_id"] in ids]
                        recalculated, _ = metrics(raw[kind], raw[kind + "_labels"],
                                                  selected, row["threshold"])
                        np.testing.assert_allclose([row[m] for m in METRICS],
                                                   [recalculated[m] for m in METRICS])
            rows.extend(records)
    frame = pd.DataFrame(rows)
    for key in (*METRICS, "threshold"):
        if key not in frame:
            frame[key] = np.nan
    frame.to_csv(out / "metrics_per_seed.csv", index=False)
    summary = []
    for variant in VARIANTS:
        for kind in TYPES:
            group = frame[(frame.variant == variant) & (frame.anomaly_type == kind)]
            complete = group[group.status == "ok"]
            row = dict(variant=variant, anomaly_type=kind, n_seeds=len(complete),
                       status="not_applicable" if group.empty else
                       "ok" if len(complete) == len(cfg["seeds"]) else "missing")
            for key in (*METRICS, "validation_fpr", "interior_coverage", "positive_prevalence"):
                values = complete[key] if key in complete else pd.Series(dtype=float)
                row.update({key + "_mean": values.mean(), key + "_std": values.std(ddof=1)})
            summary.append(row)
    result = pd.DataFrame(summary)
    result.to_csv(out / "summary.csv", index=False)
    return result


def heatmaps(out, summary):
    colors = plt.get_cmap("viridis").copy()
    colors.set_bad("#e7e7e7")
    for key, title in zip(METRICS, TITLES):
        pivot = summary.pivot(index="anomaly_type", columns="variant", values=key + "_mean")
        values = pivot.reindex(index=TYPES, columns=VARIANTS).to_numpy()
        figure, ax = plt.subplots(figsize=(8.8, 4.6), constrained_layout=True)
        image = ax.imshow(values, vmin=0, vmax=1, cmap=colors, aspect="auto")
        figure.colorbar(image, ax=ax, label=title)
        ax.set_xticks(np.arange(len(VARIANTS)), VARIANT_LABELS)
        ax.set_yticks(np.arange(len(TYPES)), TYPE_LABELS)
        ax.set_title(f"{title} · mean per training seed")
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, f"{value:.3f}" if np.isfinite(value) else "N/A",
                    ha="center", va="center",
                    color="white" if np.isfinite(value) and value < 0.55 else "#15222d")
        figure.savefig(out / f"{key}.png", dpi=170)
        plt.close(figure)


def examples(out):
    # First series per type, independent of model results.
    events = {e["anomaly_type"]: e for e in json.loads((out / "events.json").read_text())
              if e["series_id"].endswith("_00")}
    figure, panels = plt.subplots(3, 2, figsize=(12, 8), constrained_layout=True)
    with np.load(out / "dataset.npz") as data:
        for ax, kind, title in zip(panels.flat, TYPES, TYPE_LABELS):
            event = events[kind]
            start, end = event["start"], event["end"]
            window = slice(start - 25, end + 25)
            channel = event["channels"][0]
            x = np.arange(window.start, window.stop)
            ax.plot(x, data[kind + "_reference"][0, window, channel],
                    color="#8a8a8a", lw=1.8, label="Clean reference")
            ax.plot(x, data[kind][0, window, channel],
                    color="#2765a8", lw=1.15, label=f"Observed ch {channel}")
            if kind == "correlation":
                ax.plot(x, data[kind][0, window, 0], color="#a05d28", lw=1.1, label="Observed ch 0")
            ax.axvspan(start - 0.5, end - 0.5, alpha=0.17, color="#f29e37")
            ax.set_title(title)
            ax.set_xlabel("Timestamp")
            ax.legend(loc="upper right", fontsize=8)
    figure.savefig(out / "generator_examples.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--from-scores", action="store_true")
    args = parser.parse_args()
    summary = aggregate(args.output, args.from_scores)
    heatmaps(args.output, summary)
    examples(args.output)


if __name__ == "__main__":
    main()
