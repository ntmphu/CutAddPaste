"""Paired CAP examples using the baseline's sequential donor pool."""
import random

import numpy as np

from dataloader.generate_negative import cut_add_paste_outlier


VARIANTS = ("original_cap", "smooth_cap")


def blend_radius(length, percent):
    return (length * percent + 99) // 100


def paired_cap(windows, count, config, seed):
    source_rng = random.Random(seed)
    original = windows.copy()
    placements = np.empty((len(windows), 4), dtype=np.int64)
    cut_add_paste_outlier(original, config, rng=np.random.RandomState(seed),
                          source_rng=source_rng, placements=placements)
    ids = np.asarray(source_rng.sample(range(count), count), dtype=np.int64)
    original = original[ids]
    placements = placements[ids]
    smooth = original.copy()
    for row, (sample_id, (_, _, start, length)) in enumerate(zip(ids, placements)):
        radius = blend_radius(length, getattr(config, "blend_percent", 10))
        ramp = 0.5 * (1 - np.cos(np.pi * np.arange(radius) / (radius - 1)))
        patch = smooth[row, start:start + length]
        destination = windows[sample_id, start:start + length]
        for region, weights in ((slice(None, radius), ramp),
                                (slice(-radius, None), ramp[::-1])):
            w = weights[:, None]
            patch[region] = (1 - w) * destination[region] + w * patch[region]
    if not np.isfinite(original).all() or not np.isfinite(smooth).all():
        raise ValueError("Nonfinite CAP augmentation")
    return original, smooth, ids, placements
