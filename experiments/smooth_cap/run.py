"""Train and evaluate paired Original/Smooth CAP on IOpsCompetition."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

from merlion.transform.normalize import MeanVarNormalize
from merlion.utils import TimeSeries
import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from conf.cut_add_paste.IOpsCompetition_Configs import Config
from models.CutAddPaste.network.model import base_Model
from models.CutAddPaste.trainer.trainer import model_evaluate, model_train
from ts_datasets.ts_datasets.anomaly import IOpsCompetition
from utils import subsequences

from .augmentation import VARIANTS, blend_radius, paired_cap
from .report import diagnostics, summarize


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def loader(samples, labels, config, seed=None):
    x = torch.from_numpy(np.ascontiguousarray(samples.swapaxes(1, 2), dtype=np.float32))
    y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(TensorDataset(x, y), batch_size=config.batch_size,
                      shuffle=generator is not None, generator=generator)


def prepare(series, metadata, config, validation_fraction):
    official_train = series[metadata.trainval].sort_index()
    official_test = series[~metadata.trainval].sort_index()
    split = int(len(official_train) * (1 - validation_fraction))
    training = official_train.iloc[:split]
    validation = official_train.iloc[split:]
    train_metadata = metadata[metadata.trainval].sort_index()
    test_metadata = metadata[~metadata.trainval].sort_index()
    scaler = MeanVarNormalize()
    scaler.train(TimeSeries.from_pd(training))
    result = []
    for values, labels in ((training, train_metadata.anomaly.iloc[:split]),
                           (validation, train_metadata.anomaly.iloc[split:]),
                           (official_test, test_metadata.anomaly)):
        raw = TimeSeries.from_pd(values).to_pd().to_numpy()
        x = subsequences((raw - scaler.bias) / scaler.scale,
                         config.window_size, config.time_step)
        y = subsequences(labels.to_numpy(), config.window_size, config.time_step).any(axis=1)
        if len(x) != len(y) or not np.isfinite(x).all():
            raise ValueError("KPI has nonfinite values or mismatched windows")
        result.append((x, y))
    return (*result, official_test.index.to_numpy(),
            dict(train_points=len(training), validation_points=len(validation),
                 test_points=len(official_test), validation_start=str(validation.index[0]),
                 bias=np.asarray(scaler.bias).tolist(), scale=np.asarray(scaler.scale).tolist()))


def validation_set(windows, labels, config, seed):
    clean = windows[~labels]
    count = len(clean) // 2
    if count == 0:
        raise ValueError("Validation needs two or more normal windows")
    original, smooth, ids, placements = paired_cap(clean, count, config, seed)
    samples = np.concatenate([clean[:2 * count], original, smooth])
    targets = np.repeat([0, 1], [2 * count, 2 * count])
    return loader(samples, targets, config), (clean, original, smooth, ids, placements)


@torch.inference_mode()
def validation_loss(model, batches, device):
    model.eval()
    total = torch.zeros((), device=device, dtype=torch.float64)
    for x, y in batches:
        total += F.cross_entropy(model(x.to(device)), y.to(device), reduction="sum")
    return total.item() / len(batches.dataset)


def fit(train_batches, val_batches, test_batches, config, device, seed, directory):
    torch.manual_seed(seed)
    model = base_Model(config, device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr,
                                 betas=(config.beta1, config.beta2), weight_decay=config.weight)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min")
    best = float("inf")
    history = []
    for epoch in range(1, config.num_epoch + 1):
        _, _, loss = model_train(model, optimizer, train_batches, config, device, epoch)
        loss = float(loss)
        current = validation_loss(model, val_batches, device)
        if not np.isfinite([loss, current]).all():
            raise ValueError(f"Nonfinite loss at epoch {epoch}")
        scheduler.step(loss)
        history.append(dict(epoch=epoch, train_loss=loss, validation_loss=current,
                            lr=optimizer.param_groups[0]["lr"]))
        if current < best:
            best = current
            checkpoint = dict(epoch=epoch, validation_loss=best,
                              weights={k: v.detach().cpu().clone()
                                       for k, v in model.state_dict().items()})
    pd.DataFrame(history).to_csv(directory / "training.csv", index=False)
    path = directory / "checkpoint.pt"
    torch.save(checkpoint, path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["weights"])
    labels, scores, loss = model_evaluate(model, test_batches, config, device, saved["epoch"])
    scores = np.asarray(scores)
    if not np.isfinite(scores).all() or not np.isfinite(float(loss)):
        raise ValueError("Nonfinite test scores or loss")
    return labels, scores, saved


def run_kpi(series, kpi, destination, train, validation, test, timestamps,
            split, config, settings, device, runs):
    train_x, train_y = train
    test_x, test_y = test
    validation_batches, examples = validation_set(*validation, config, settings["validation_seed"])
    test_batches = loader(test_x, test_y, config)
    starts = np.arange(len(test_x)) * config.time_step
    if series == 0:
        diagnostics(destination, kpi, settings["validation_seed"], *examples,
                    blend_percent=settings.get("blend_percent", 10))
    for seed, variants in runs.items():
        pending = [(variant, root / f"kpi_{series:02d}") for variant, root in variants.items()
                   if not (root / f"kpi_{series:02d}" / "metrics.json").exists()]
        if not pending:
            continue
        n = int(config.rate * len(train_x))
        original, smooth, _, _ = paired_cap(train_x, n, config, seed)
        for variant, directory in pending:
            print(f"KPI {series:02d} {kpi} | seed {seed} | {variant}", flush=True)
            directory.mkdir(parents=True, exist_ok=True)
            augmented = smooth if variant == "smooth_cap" else original
            samples = np.concatenate([train_x, augmented])
            targets = np.concatenate([train_y, np.ones(n, dtype=bool)])
            training_batches = loader(samples, targets, config, seed)
            labels, scores, saved = fit(training_batches, validation_batches, test_batches,
                                        config, device, seed, directory)
            if not np.array_equal(labels, test_y):
                raise ValueError("Test labels out of order")
            np.savez_compressed(directory / "test_scores.npz", labels=labels, scores=scores,
                                start=timestamps[starts],
                                end=timestamps[starts + config.window_size - 1])
            pr_auc = None
            if labels.any():
                precision, recall, _ = precision_recall_curve(labels, scores)
                pr_auc = float(auc(recall, precision))
            write_json(directory / "metrics.json",
                       dict(kpi=kpi, pr_auc=pr_auc, positive_windows=int(labels.sum()),
                            test_windows=len(labels), train_real_anomaly_windows=int(train_y.sum()),
                            train_pseudo_windows=n, truncated_test_points=int(
                                len(timestamps) - starts[-1] - config.window_size),
                            epoch=saved["epoch"], validation_loss=saved["validation_loss"], **split))
            print(f"  best epoch {saved['epoch']} | PR-AUC {pr_auc}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--variant", choices=VARIANTS, action="append")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    config = Config()
    config.num_epoch = settings["epochs"]
    config.cut_rate = settings["min_patch"]
    for name in ("window_size", "time_step", "features_len", "blend_percent"):
        if name in settings:
            setattr(config, name, settings[name])
    percent = settings.get("blend_percent", 10)
    if not isinstance(percent, int) or not 0 < percent < 50:
        parser.error("blend_percent must be an integer between 1 and 49")
    lengths = range(config.cut_rate, config.window_size)
    if not 2 <= config.cut_rate < config.window_size or any(
            not 2 <= blend_radius(length, percent) or 2 * blend_radius(length, percent) >= length
            for length in lengths):
        parser.error("min_patch and blend_percent must leave a core and at least two points per blend")
    if config.time_step != config.window_size:
        parser.error("this evaluator requires non-overlapping contiguous windows")
    dataset = IOpsCompetition()
    variants = args.variant or VARIANTS
    runs = {}
    environment = dict(git_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), python=platform.python_version(),
        torch=str(torch.__version__), numpy=np.__version__, merlion=version("salesforce-merlion"),
        sklearn=version("scikit-learn"), device=str(device),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None)
    for seed in settings["seeds"]:
        runs[seed] = {}
        for variant in variants:
            root = args.output / variant / f"seed_{seed}"
            root.mkdir(parents=True, exist_ok=True)
            manifest = root / "config.json"
            metadata = dict(settings=settings, baseline=vars(config), seed=seed,
                            variant=variant, kpis=dataset.kpi_ids, environment=environment)
            if manifest.exists():
                previous = json.loads(manifest.read_text())
                if any(previous[key] != metadata[key] for key in metadata):
                    raise ValueError(f"Run configuration differs at {manifest}")
            else:
                write_json(manifest, metadata)
            runs[seed][variant] = root
    for index, (series, metadata) in enumerate(dataset):
        if all((root / f"kpi_{index:02d}" / "metrics.json").exists()
               for roots in runs.values() for root in roots.values()):
            continue
        prepared = prepare(series, metadata, config, settings["validation_fraction"])
        run_kpi(index, dataset.kpi_ids[index], args.output, *prepared, config, settings, device, runs)
    summarize(args.output, settings["seeds"], len(dataset))


if __name__ == "__main__":
    main()
