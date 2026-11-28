"""Run the synthetic CutAddPaste matrix from the repository root."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from merlion.evaluate.anomaly import ScoreType, TSADScoreAccumulator, accumulate_tsad_score
from merlion.utils import TimeSeries, UnivariateTimeSeries
from sklearn.metrics import auc, precision_recall_curve
from torch.utils.data import DataLoader, TensorDataset

from conf.cut_add_paste.IOpsCompetition_Configs import Config
from models.CutAddPaste.network.model import base_Model
from models.CutAddPaste.trainer.trainer import model_evaluate, model_train

from .augmentations import VARIANTS, negatives
from .generators import TYPES, generate

METRICS = ("rpa_f1", "pr_auc", "event_recall", "normal_fpr")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def windows(series, width, stride):
    view = np.lib.stride_tricks.sliding_window_view(series, width, axis=1)
    return np.ascontiguousarray(view[:, ::stride].swapaxes(-1, -2))


def loader(samples, labels, batch_size, generator=None):
    dataset = TensorDataset(torch.from_numpy(samples.swapaxes(1, 2).copy()),
                            torch.from_numpy(labels))
    return DataLoader(dataset, batch_size=batch_size, shuffle=generator is not None,
                      generator=generator)


def labeled_windows(normal, variant, config, seed):
    pseudo = negatives(normal, variant, config, seed)
    return np.concatenate([normal, pseudo]), np.repeat(
        [0, 1], [len(normal), len(pseudo)]
    ).astype("int64")


def train(model, config, train_windows, val_windows, seed, device, checkpoint, log):
    train_x, train_y = labeled_windows(train_windows, config.variant, config, 1000 + seed)
    val_x, val_y = labeled_windows(val_windows, config.variant, config, 3000)
    train_batches = loader(train_x, train_y, config.batch_size,
                           torch.Generator().manual_seed(2000 + seed))
    val_batches = loader(val_x, val_y, config.batch_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, betas=(config.beta1, config.beta2),
                                 weight_decay=config.weight)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min")
    best_loss = float("inf")
    start = time.perf_counter()
    history = []
    for epoch in range(1, config.num_epoch + 1):
        _, _, train_loss = model_train(model, optimizer, train_batches, config, device, epoch)
        _, _, val_loss = model_evaluate(model, val_batches, config, device, epoch)
        scheduler.step(train_loss)
        row = dict(epoch=epoch, train_loss=float(train_loss), val_loss=float(val_loss),
                   lr=optimizer.param_groups[0]["lr"])
        if not np.isfinite([row["train_loss"], row["val_loss"]]).all():
            raise ValueError(f"Nonfinite loss {row}")
        history.append(row)
        if val_loss < best_loss:
            best_loss = float(val_loss)
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    pd.DataFrame(history).to_csv(log, index=False)
    model.load_state_dict(best_state)
    example = torch.from_numpy(val_x[:2].swapaxes(1, 2).copy()).to(device)
    model.eval()
    with torch.inference_mode():
        expected = model(example).cpu()
    tmp = checkpoint.with_suffix(".tmp")
    torch.save(dict(weights=best_state, epoch=best_epoch, val_loss=best_loss,
                    seconds=time.perf_counter() - start, example=example.cpu(), logits=expected), tmp)
    tmp.replace(checkpoint)


@torch.inference_mode()
def score(model, series, width, device):
    # Window start + width//2 is the sole assigned timestamp.
    model.eval()
    result = np.full(series.shape[:2], np.nan, dtype=np.float32)
    left = width // 2
    for idx, series_windows in enumerate(windows(series, width, 1)):
        tensor = torch.from_numpy(series_windows.swapaxes(1, 2).copy())
        scores = [model(batch.to(device)).softmax(1)[:, 1].cpu().numpy()
                  for batch in tensor.split(1024)]
        result[idx, left:left + len(series_windows)] = np.concatenate(scores)
    assert np.isfinite(result[:, left:result.shape[1] - (width - left - 1)]).all()
    return result


def accumulator(labels, predictions):
    stamps = np.arange(len(labels))
    truth = TimeSeries([UnivariateTimeSeries(stamps, labels.astype(int), name="label")])
    pred = TimeSeries([UnivariateTimeSeries(stamps, predictions.astype(int), name="label")])
    return accumulate_tsad_score(truth, pred)


def check_metrics():
    truth = np.array([0, 1, 1, 0, 1, 0], dtype=bool)
    assert accumulator(truth, truth).f1(ScoreType.RevisedPointAdjusted) == 1
    assert accumulator(truth, truth & False).f1(ScoreType.RevisedPointAdjusted) == 0
    all_hit = accumulator(truth, truth | True)
    assert all_hit.num_tp_anom == 2 and all_hit.num_fp == 3
    one_hit = accumulator(truth, np.array([1, 0, 1, 0, 0, 0]))
    assert one_hit.num_tp_anom == one_hit.num_fp == one_hit.num_fn_anom == 1
    boundary = accumulator(truth[:3], truth[:3]) + accumulator(truth[2:], truth[2:])
    assert boundary.num_tp_anom == 3
    demo = np.arange(40)[None, :, None]
    view = windows(demo, 32, 1)
    assert np.array_equal(view[0, :, 16, 0], np.arange(16, 25))


def metrics(scores, labels, events, threshold):
    valid = np.isfinite(scores)
    pred = scores > threshold
    counts = TSADScoreAccumulator()
    hits = []
    for y, p, mask, event in zip(labels, pred, valid, events):
        counts += accumulator(y[mask], p[mask])
        start, end = event["start"], event["end"]
        assert mask[start:end].all()
        hits.append(p[start:end].any())
    precision, recall, pr_thresholds = precision_recall_curve(labels[valid], scores[valid])
    normal = valid & ~labels
    row = dict(rpa_f1=counts.f1(ScoreType.RevisedPointAdjusted),
               pr_auc=auc(recall, precision), event_recall=np.mean(hits),
               normal_fpr=pred[normal].mean(), threshold=threshold,
               positive_prevalence=labels[valid].mean(), n_events=len(events))
    if events[0]["anomaly_type"] == "correlation":
        # Trim both the 13% transition and a half-window of receptive context.
        interiors = []
        for p, event in zip(pred, events):
            start, end = event["start"], event["end"]
            trim = int(np.ceil(0.13 * (end - start))) + 16
            interiors.append(p[start + trim:end - trim].mean())
        row["interior_coverage"] = np.mean(interiors)
    return row, (precision, recall, pr_thresholds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    out = args.output
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable to this process. Use an environment with GPU access.")
    if args.resume or args.evaluate_only:
        environment = json.loads((out / "environment.json").read_text())
        if environment["config_hash"] != digest:
            parser.error("Config differs from existing run")
        if environment["device"] != args.device:
            parser.error("Use the original device type to preserve scores and thresholds")
    else:
        out.mkdir(parents=True, exist_ok=False)
        write_json(out / "config.json", cfg)
        write_json(out / "environment.json", dict(
            config_hash=digest, commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
            merlion=version("salesforce-merlion"), scikit_learn=version("scikit-learn"),
            matplotlib=version("matplotlib"), device=args.device,
            gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
        ))
    torch.set_num_threads(cfg["threads"])
    torch.backends.cudnn.deterministic = True
    check_metrics()
    data, events = generate(cfg)
    hashes = {key: hashlib.sha256(array.tobytes()).hexdigest() for key, array in data.items()}
    assert len({hashlib.sha256(series.tobytes()).hexdigest()
                for key in ("train", "val", *(kind + "_reference" for kind in TYPES))
                for series in data[key]}) == cfg["train_series"] + cfg["val_series"] + len(events)
    if (out / "dataset_manifest.json").exists():
        assert json.loads((out / "dataset_manifest.json").read_text()) == hashes
    else:
        np.savez_compressed(out / "dataset.npz", **data)
        write_json(out / "dataset_manifest.json", hashes)
        write_json(out / "events.json", events)

    config = Config()
    config.input_channels = config.dim = 2
    config.num_epoch = cfg["epochs"]
    config.batch_size = cfg["batch_size"]
    config.trend_rate = cfg["trend_rate"]
    width = config.window_size
    assert cfg["score_stride"] == 1
    mu = data["train"].mean(axis=(0, 1))
    sigma = data["train"].std(axis=(0, 1))
    write_json(out / "normalization.json", dict(mean=mu.tolist(), std=sigma.tolist()))
    normalized = {key: (data[key] - mu) / sigma for key in ("train", "val", *TYPES)}
    training, validation = [
        windows(normalized[key], width, cfg["train_stride"]).reshape(-1, width, config.input_channels)
        for key in ("train", "val")
    ]
    combined = []
    for variant in VARIANTS:
        config.variant = variant
        kinds = ("correlation",) if variant == "samecap" else TYPES
        for seed in cfg["seeds"]:
            run = out / variant / str(seed)
            run.mkdir(parents=True, exist_ok=True)
            results = run / "metrics.csv"
            if args.resume and results.exists():
                combined.extend(pd.read_csv(results).to_dict("records"))
                continue
            torch.manual_seed(seed)
            model = base_Model(config, args.device).to(args.device)
            checkpoint = run / "checkpoint.pt"
            if not checkpoint.exists():
                if args.evaluate_only:
                    raise FileNotFoundError(checkpoint)
                print(f"Training {variant} seed={seed}", flush=True)
                train(model, config, training, validation, seed, args.device,
                      checkpoint, run / "training.csv")
            saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
            model.load_state_dict(saved["weights"])
            model.eval()
            with torch.inference_mode():
                torch.testing.assert_close(model(saved["example"].to(args.device)).cpu(),
                                           saved["logits"], atol=2e-5, rtol=2e-5)
            start = time.perf_counter()
            clean = score(model, normalized["val"], width, args.device)
            clean_valid = clean[np.isfinite(clean)]
            threshold = float(np.quantile(clean_valid, 1 - cfg["target_fpr"], method="higher"))
            achieved = float((clean_valid > threshold).mean())
            write_json(run / "threshold.json", dict(threshold=threshold, target_fpr=cfg["target_fpr"],
                                                   validation_fpr=achieved, quantile="higher", comparison=">"))
            raw = {"clean_validation": clean}
            rows = []
            for kind in kinds:
                scores = score(model, normalized[kind], width, args.device)
                labels = data[kind + "_labels"]
                matching = [event for event in events if event["anomaly_type"] == kind]
                row, curve = metrics(scores, labels, matching, threshold)
                raw[kind] = scores
                raw[kind + "_labels"] = labels
                raw[kind + "_ids"] = np.array([e["series_id"] for e in matching])
                for suffix, values in zip(("precision", "recall", "pr_thresholds"), curve):
                    raw[kind + "_" + suffix] = values
                rows.append(dict(variant=variant, seed=seed, anomaly_type=kind, status="ok",
                                 validation_fpr=achieved, best_epoch=saved["epoch"],
                                 validation_loss=saved["val_loss"], **row))
            np.savez_compressed(run / "scores.npz", **raw)
            write_json(run / "timing.json", dict(train_seconds=saved["seconds"],
                                                scoring_seconds=time.perf_counter() - start))
            pd.DataFrame(rows).to_csv(results.with_suffix(".tmp"), index=False)
            results.with_suffix(".tmp").replace(results)
            combined.extend(rows)
            pd.DataFrame(combined).to_csv(out / "metrics_per_seed.csv", index=False)
            print(f"Finished {variant} seed={seed} epoch={saved['epoch']} "
                  f"train={saved['seconds']:.1f}s", flush=True)
    pd.DataFrame(combined).to_csv(out / "metrics_per_seed.csv", index=False)


if __name__ == "__main__":
    main()
