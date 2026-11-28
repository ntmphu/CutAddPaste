"""Check marginal and cross-channel behavior in test generator interiors."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .generators import generate


def describe(x):
    return np.array([
        x[:, 1].mean(), x[:, 1].std(),
        np.corrcoef(x[:-1, 1], x[1:, 1])[0, 1],
        np.corrcoef(x.T)[0, 1],
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data, events = generate(json.loads(args.config.read_text()))
    records = []
    keys = ("channel_mean", "channel_sd", "lag1_autocorrelation", "cross_correlation")
    for event in events:
        kind = event["anomaly_type"]
        idx = int(event["series_id"].rsplit("_", 1)[1])
        start, end = event["start"], event["end"]
        observed, reference = data[kind][idx], data[kind + "_reference"][idx]
        if end - start == 1:
            continue
        trim = int(np.ceil(0.13 * (end - start)))
        interior = slice(start + trim, end - trim)
        assert np.array_equal(observed[[start, end - 1]], reference[[start, end - 1]])
        tests = {"reference_interior": reference[interior], "injected_interior": observed[interior],
                 "observed_outside": observed[:start]}
        records.extend(dict(series_id=event["series_id"], anomaly_type=kind, region=region,
                            **dict(zip(keys, describe(sample)))) for region, sample in tests.items())
    frame = pd.DataFrame(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    diagnostics = frame.groupby(["anomaly_type", "region"])[list(keys)].mean()
    reference = diagnostics.loc[("correlation", "reference_interior")]
    injected = diagnostics.loc[("correlation", "injected_interior")]
    assert reference.cross_correlation > 0.95
    assert abs(injected.cross_correlation) < 0.15
    assert np.all(np.abs((reference - injected).iloc[:3]) < [0.06, 0.06, 0.03])
    print(diagnostics.round(4).to_string())


if __name__ == "__main__":
    main()
