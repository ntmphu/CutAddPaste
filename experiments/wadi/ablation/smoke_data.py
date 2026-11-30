"""Raw WADI input discovery and synthetic smoke-test CSV generator."""
import csv
import os
from pathlib import Path
import numpy as np

RAW_TRAIN = "WADI_14days_new.csv"
RAW_TEST = "WADI_attackdataLABLE.csv"
LABEL_COL = "Attack LABLE (1:No Attack, -1:Attack)"


def find_wadi_input(search_root):
    """Return directory containing both raw WADI CSV files, or None if not found."""
    if not search_root:
        return None
    root = Path(search_root)
    if (root / RAW_TRAIN).is_file() and (root / RAW_TEST).is_file():
        return root
    if root.is_dir():
        for cand in sorted(root.rglob(RAW_TRAIN)):
            if (cand.parent / RAW_TEST).is_file():
                return cand.parent
    return None


def write_smoke_wadi(out_dir, n_train_windows=40, n_test_windows=60, n_channels=127, seed=0):
    """Generate small synthetic CSVs matching raw WADI.A2_19Nov2019 formatting.

    * ``WADI_14days_new.csv``: header ``Row,Date,Time,<127 sensors>``
    * ``WADI_attackdataLABLE.csv``: 1 preamble line, then ``Row ,Date ,Time ,<127 sensors>,<LABEL_COL>``
      where 1 = normal and -1 = attack (consumed by ``wadi_preprocessing()`` and ``wadi()``).
    """
    rng = np.random.RandomState(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_train = 16 * n_train_windows + 16
    n_test = 16 * n_test_windows + 16
    sensors = ["S_%03d" % i for i in range(n_channels)]

    def _rows(n, offset):
        t = np.arange(n)[:, None]
        base = np.sin(2 * np.pi * (t + offset) / 50.0 + np.arange(n_channels)[None, :])
        return base + 0.1 * rng.randn(n, n_channels)

    train_path = out / RAW_TRAIN
    with open(train_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Row", "Date", "Time"] + sensors)
        vals = _rows(n_train, 0)
        for i in range(n_train):
            writer.writerow([i + 1, "1/1/2017", "0:00:%02d" % (i % 60)] + ["%.6f" % v for v in vals[i]])

    labels = np.ones(n_test, dtype=int)
    span = max(16, n_test // 12)
    for start in (n_test // 4, (2 * n_test) // 3):
        labels[start:start + span] = -1

    test_path = out / RAW_TEST
    with open(test_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["synthetic WADI-like fixture for offline smoke test"])
        writer.writerow(["Row ", "Date ", "Time "] + [s + " " for s in sensors] + [LABEL_COL])
        vals = _rows(n_test, 7)
        vals[labels == -1] += 3.0
        for i in range(n_test):
            writer.writerow(
                [i + 1, "9/10/2017", "0:00:%02d" % (i % 60)]
                + ["%.6f" % v for v in vals[i]]
                + [int(labels[i])]
            )

    return {RAW_TRAIN: str(train_path), RAW_TEST: str(test_path), "dir": str(out)}
