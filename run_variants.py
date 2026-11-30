"""Run the five UCR ablations sequentially with seed 4 by default."""
import argparse
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys

VARIANTS = ("diffcutpaste", "samecutpaste", "trendadd", "cutout", "pointadd")


def install_augmentation(variant):
    from dataloader import dataset
    from dataloader import generate_negative as negative

    functions = {
        "diffcutpaste": (negative.cut_paste_outliers_other, False),
        "samecutpaste": (negative.cut_paste_outliers_same, False),
        "trendadd": (negative.collective_trend_outliers, True),
        "cutout": (negative.cut_outliers, False),
        "pointadd": (negative.point_outliers, True),
    }
    function, needs_config = functions[variant]

    def augment(train_x, configs):
        source = train_x.copy()
        return function(source, configs) if needs_config else function(source)

    dataset.cut_add_paste_outlier = augment


# With multiprocessing spawn, Python imports this file as __mp_main__.
# The inherited environment selects the same augmentation in every worker.
if os.environ.get("CUTADDPASTE_ABLATION") in VARIANTS:
    install_augmentation(os.environ["CUTADDPASTE_ABLATION"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--max_series", type=int, default=None)
    parser.add_argument("--series_workers", type=int, default=8)
    parser.add_argument("--threads_per_worker", type=int, default=1)
    parser.add_argument("--variant", choices=VARIANTS, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    options = parser.parse_args()
    if not 0 <= options.seed < 2**32:
        parser.error("seed must be between 0 and 2**32 - 1")
    if options.max_series is not None and options.max_series < 1:
        parser.error("max_series must be positive")
    if options.series_workers < 1 or options.threads_per_worker < 1:
        parser.error("worker and thread counts must be positive")
    root = Path(__file__).resolve().parent
    if options.variant is None:
        batch = root / "results" / (
            "ablations_seed{}_{}".format(
                options.seed, datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            )
        )
        batch.mkdir(parents=True, exist_ok=False)
        print("Batch output: {}".format(batch), flush=True)
        for index, variant in enumerate(VARIANTS, 1):
            command = [
                sys.executable, str(Path(__file__).resolve()),
                "--variant", variant, "--seed", str(options.seed),
                "--device", options.device,
                "--series_workers", str(options.series_workers),
                "--threads_per_worker", str(options.threads_per_worker),
                "--output_dir", str(batch / variant / ("seed_{}".format(options.seed))),
            ]
            if options.max_series is not None:
                command.extend(["--max_series", str(options.max_series)])
            print("\n[{}/{}] {} | seed {}".format(
                index, len(VARIANTS), variant, options.seed
            ), flush=True)
            subprocess.run(command, cwd=str(root), check=True)
        print("\nCompleted all five variants: {}".format(batch), flush=True)
        return

    # Import only in the child: each variant gets a fresh Python process.
    os.chdir(root)
    os.environ["CUTADDPASTE_ABLATION"] = options.variant
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(options.threads_per_worker)
    install_augmentation(options.variant)
    import cutAddPaste as experiment
    output = options.output_dir or (
        root / "results" / options.variant / ("seed_{}".format(options.seed))
    )
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    args = argparse.Namespace(
        experiment_description=options.variant,
        run_description="seed_{}".format(options.seed),
        visualization=False,
        seed=options.seed,
        seeds=None,
        selected_dataset="UCR",
        device=options.device,
        home_path=str(root),
        series_workers=options.series_workers,
        threads_per_worker=options.threads_per_worker,
        max_series=options.max_series,
    )
    print("Augmentation: {} | workers: {} | threads/worker: {} | output: {}".format(
        options.variant, options.series_workers, options.threads_per_worker, output
    ), flush=True)
    summary = experiment.run_experiment(args, output_dir=str(output))
    print("Summary: {}".format(summary), flush=True)


if __name__ == "__main__":
    main()
