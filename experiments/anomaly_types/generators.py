"""Raw synthetic series and independent test injectors."""
import numpy as np

TYPES = ("global_point", "contextual_point", "shape", "seasonal", "trend", "correlation")


def normal(rng, length):
    period = rng.uniform(16, 22)
    amplitude = rng.uniform(0.9, 1.1)
    phase = rng.uniform(0, 2 * np.pi)
    angle = np.arange(length) * (2 * np.pi / period) + phase
    latent = amplitude * np.sin(angle)
    noise = rng.normal(0, 0.045, (length, 2))
    return latent[:, None] + noise, angle, amplitude, period, phase


def inject(reference, angle, amplitude, period, rng, kind):
    length = len(reference)
    width = 1 if kind.endswith("_point") else round(6 * period)
    start = int(rng.integers(length // 4, 3 * length // 4 - width))
    end = start + width
    sign = int(rng.choice([-1, 1]))
    observed = reference.copy()
    channels = [0] if width == 1 else [0, 1]
    params = {"channels": channels, "sign": sign}
    if kind == "global_point":
        value = sign * (np.abs(reference).max() + 0.55 * amplitude)
        observed[start, 0] = value
        assert np.abs(value) > np.abs(reference).max()
        params["value"] = float(value)
    elif kind == "contextual_point":
        phase_value = np.sin(angle[start])
        value = -np.copysign(0.8 * amplitude, phase_value)
        observed[start, 0] = value
        assert reference.min() < value < reference.max()
        assert abs(value - amplitude * phase_value) >= 0.8 * amplitude
        params["value"] = float(value)
    else:
        a = angle[start:end]
        t = np.linspace(0, 1, width)
        taper = np.sin(np.pi * np.minimum(1, np.minimum(t, 1-t) / 0.13) / 2) ** 2
        base = np.sin(a)
        if kind == "shape":
            h = 0.40 * taper
            wave = (base + sign * h * np.sin(3 * a)) / np.sqrt(1 + h**2)
            delta = amplitude * (wave - base)
            params["third_harmonic"] = sign * 0.4
        elif kind == "seasonal":
            # Opposite frequency offsets in the two halves give zero net phase at exit.
            offset = sign * 0.95 * np.pi * np.sin(np.pi * t)**2
            delta = amplitude * (np.sin(a + offset) - base)
            params["peak_phase_offset"] = sign * 0.95 * np.pi
        elif kind == "trend":
            delta = sign * 0.9 * amplitude * np.sin(np.pi * t)**2
            params["peak_drift"] = sign * 0.9 * amplitude
        else:
            delta = amplitude * (np.sin(a + sign * np.pi / 2 * taper) - base)
            channels = [1]
            params.update(channels=channels, phase_offset=sign * np.pi / 2)
        assert np.max(np.abs(delta[[0, -1]])) < 1e-10
        observed[start:end, channels] += delta[:, None]
    labels = np.zeros(length, dtype=bool)
    labels[start:end] = True
    assert np.array_equal(observed[~labels], reference[~labels])
    assert np.isfinite(observed).all()
    return observed, labels, dict(start=start, end=end, **params)


def generate(config):
    seed = config["data_seed"]
    length = config["length"]
    streams = np.random.SeedSequence(seed).spawn(2 + len(TYPES) * config["test_series"])
    train = np.stack([normal(np.random.default_rng(stream), length)[0]
                      for stream in streams[0].spawn(config["train_series"])])
    val = np.stack([normal(np.random.default_rng(stream), length)[0]
                    for stream in streams[1].spawn(config["val_series"])])
    data = dict(train=train.astype("float32"), val=val.astype("float32"))
    events = []
    for i, kind in enumerate(TYPES):
        series, refs, targets = [], [], []
        for j in range(config["test_series"]):
            raw_seed, event_seed = streams[2 + i * config["test_series"] + j].spawn(2)
            ref, angle, amplitude, period, phase = normal(np.random.default_rng(raw_seed), length)
            observed, labels, event = inject(
                ref, angle, amplitude, period, np.random.default_rng(event_seed), kind
            )
            event.update(series_id=f"{kind}_{j:02}", event_id=f"{kind}_{j:02}_0",
                         anomaly_type=kind, data_seed=seed, raw_spawn_key=raw_seed.spawn_key,
                         event_spawn_key=event_seed.spawn_key,
                         amplitude=amplitude, period=period, phase=phase)
            events.append(event)
            series.append(observed)
            refs.append(ref)
            targets.append(labels)
        data[kind] = np.array(series, dtype="float32")
        data[kind + "_reference"] = np.array(refs, dtype="float32")
        data[kind + "_labels"] = np.array(targets)
    return data, events
