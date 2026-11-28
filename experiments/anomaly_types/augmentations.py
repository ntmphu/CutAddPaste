"""Repository point/trend primitives and a controlled CAP paste comparison."""

import numpy as np

from dataloader.generate_negative import collective_trend_outliers, point_outliers

VARIANTS = ("cap", "pointadd", "trendadd", "diff_cutpaste", "samecap")


def negatives(windows, variant, config, seed):
    rng = np.random.default_rng(seed)
    count = int(len(windows) * config.rate)
    indices = rng.choice(len(windows), count, replace=False)
    result = windows[indices].copy()
    if variant in ("pointadd", "trendadd"):
        method = point_outliers if variant == "pointadd" else collective_trend_outliers
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            return method(result, config)
        finally:
            np.random.set_state(state)

    _, length, channels = windows.shape
    donor_choices = rng.integers(0, len(windows) - 1, count)
    for idx, (recipient, donor) in enumerate(zip(indices, donor_choices)):
        donor += donor >= recipient
        size = max(config.cut_rate, int(rng.random() * length))
        origin = int(rng.random() * (length - size))
        destination = int(rng.random() * (length - size))
        patch = windows[donor, origin:origin + size].copy()
        channel = int(rng.integers(channels))
        slope = rng.choice([-1, 1]) * rng.random() * config.trend_rate * np.arange(size)
        if variant == "cap":
            patch[:, channel] += slope
        elif variant == "samecap":
            patch += slope[:, None]
        result[idx, destination:destination + size] = patch
    assert np.all(np.any(result != windows[indices], axis=(1, 2)))
    return result
