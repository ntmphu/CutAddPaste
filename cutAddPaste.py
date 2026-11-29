import torch

import os
import random
import numpy as np
import pandas as pd
from datetime import datetime
import argparse
import importlib
import contextlib
import functools
import multiprocessing
import pickle
import tempfile
from dataloader import *
from models.CutAddPaste.trainer.trainer import Trainer
from models.CutAddPaste.network.model import base_Model
from models.reasonable_metric import reasonable_accumulator
from ts_datasets.ts_datasets.anomaly import NAB, IOpsCompetition, SMAP, SMD, UCR
from tqdm import tqdm
from merlion.evaluate.anomaly import TSADScoreAccumulator as ScoreAcc, ScoreType
from utils import print_object
import matplotlib.pyplot as plt


def run_series(idx, selected_dataset, dt, configs, device, SEED,
               visualization=False):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(SEED)

    time_series, meta_data = None, None
    if selected_dataset == 'SWaT':
        train_data, test_data, train_labels, test_labels = swat()
    elif selected_dataset == 'WADI':
        train_data, test_data, train_labels, test_labels = wadi()
    else:
        time_series, meta_data = dt[idx]
        train_data, test_data, train_labels, test_labels = other_datasets(time_series, meta_data)

    print('>' * 32, len(train_data))
    print('>' * 32, len(test_data))

    # Load Model
    model = base_Model(configs, device).to(device)
    print("Data loaded ...")
    train_dl, val_dl, test_dl, test_anomaly_window_num = data_generator(train_data, test_data, train_labels,
                                                                         test_labels, SEED, configs)

    model_optimizer = torch.optim.Adam(model.parameters(), lr=configs.lr, betas=(configs.beta1, configs.beta2),
                                       weight_decay=configs.weight)

    # Trainer
    test_score_origin, test_aff, test_rpa_score, test_pa_score, test_pw_score, score_reasonable, predict = Trainer(model, model_optimizer, train_dl,
                                                                                 val_dl, test_dl, device, configs, idx)

    return (test_anomaly_window_num, test_aff, test_rpa_score, test_pa_score,
            test_pw_score, score_reasonable, test_score_origin, predict,
            time_series if visualization else None,
            meta_data if visualization else None)


def run_series_logged(idx, output_dir, **kwargs):
    log_path = os.path.join(output_dir, 'series_{:03d}.log'.format(idx))
    try:
        with open(log_path, 'w', buffering=1) as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    result = run_series(idx, **kwargs)
                    with open(os.path.join(output_dir, 'series_{:03d}.pkl'.format(idx)), 'wb') as out:
                        pickle.dump(result, out, protocol=pickle.HIGHEST_PROTOCOL)
                    return result
                except Exception:
                    import traceback
                    traceback.print_exc()
                    raise
    except Exception as exc:
        raise RuntimeError('Series {} failed; see {}'.format(idx, log_path)) from exc


def initialize_worker(threads):
    torch.set_num_threads(threads)


def main():
    # Edit these values to change what happens when you press Run on this file.
    default_seeds = [0, 1, 2, 3,4, 5, 6, 7, 8, 9]
    default_series_workers = 8
    default_threads_per_worker = 1

    # Args selections
    parser = argparse.ArgumentParser()

    ######################## Model parameters ########################
    home_dir = os.getcwd()
    parser.add_argument('--experiment_description', default='Exp1', type=str,
                        help='Experiment Description')
    parser.add_argument('--run_description', default='run1', type=str,
                        help='Experiment Description')
    parser.add_argument('--visualization', default=False, type=bool,
                        help='Visualize')
    seed_options = parser.add_mutually_exclusive_group()
    seed_options.add_argument('--seed', default=None, type=int,
                        help='Run only this seed instead of the default seed batch')
    seed_options.add_argument('--seeds', nargs='+', type=int, default=None,
                        help='Run these seeds sequentially, with isolated outputs per seed')
    parser.add_argument('--selected_dataset', default='UCR', type=str,
                        help='Dataset of choice: IOpsCompetition, UCR, NAB, SWaT, WADI')
    parser.add_argument('--device', default='cuda', type=str,
                        help='cpu or cuda')
    parser.add_argument('--home_path', default=home_dir, type=str,
                        help='Project home directory')
    parser.add_argument('--series_workers', default=default_series_workers, type=int,
                        help='Number of independent UCR series trained concurrently')
    parser.add_argument('--threads_per_worker', default=default_threads_per_worker, type=int,
                        help='CPU threads per process (parallel default: 1)')
    parser.add_argument('--max_series', default=None, type=int,
                        help='Run only the first N series, useful for timing trials')
    args = parser.parse_args()
    if args.seed is None and args.seeds is None:
        args.seeds = default_seeds
    if args.series_workers < 1 or (args.threads_per_worker is not None and args.threads_per_worker < 1):
        parser.error('Worker and thread counts must be positive')
    if args.max_series is not None and args.max_series < 1:
        parser.error('--max_series must be positive')
    if args.series_workers > 1 and args.selected_dataset != 'UCR':
        parser.error('Parallel series execution currently supports UCR only')
    if args.series_workers > 1 and args.visualization:
        parser.error('Disable visualization for parallel execution')
    if args.seeds is not None:
        if len(set(args.seeds)) != len(args.seeds):
            parser.error('--seeds must not contain duplicates')
        if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
            parser.error('Seeds must be between 0 and 2**32 - 1')
        if args.visualization:
            parser.error('Disable visualization for multiple-seed execution')
        run_seeds(args)
    else:
        run_experiment(args)


def run_seeds(args):
    os.makedirs('results', exist_ok=True)
    batch_dir = os.path.abspath(tempfile.mkdtemp(
        prefix='{}_seeds_'.format(args.selected_dataset), dir='results'))
    combined = pd.DataFrame()
    combined_path = os.path.join(batch_dir, 'CutAddPaste_{}_seeds_summary.csv'.format(
        args.selected_dataset))
    print('Seed batch output: {}'.format(batch_dir), flush=True)
    for position, seed in enumerate(args.seeds, 1):
        print('Seed {} ({}/{})'.format(seed, position, len(args.seeds)), flush=True)
        seed_args = argparse.Namespace(**vars(args))
        seed_args.seed = seed
        seed_dir = os.path.join(batch_dir, 'seed_{}'.format(seed))
        os.makedirs(seed_dir)
        summary_path = run_experiment(seed_args, output_dir=seed_dir)
        frame = pd.read_csv(summary_path, index_col=0)
        combined['seed_{}'.format(seed)] = frame.iloc[:, 0]
        # Save after each completed seed so interrupted batches keep their results.
        combined.to_csv(combined_path)
    print('Combined seed summary saved to: {}'.format(combined_path), flush=True)


def run_experiment(args, output_dir=None):
    start_time = datetime.now()
    threads = args.threads_per_worker
    if threads is None and args.series_workers > 1:
        threads = 1
    if threads is not None:
        # Children inherit these limits before importing NumPy/PyTorch under spawn.
        for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
            os.environ[name] = str(threads)
        torch.set_num_threads(threads)

    # device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)
    experiment_description = args.experiment_description
    data_type = args.selected_dataset
    method = 'CutAddPaste'
    run_description = args.run_description
    selected_dataset = args.selected_dataset
    visualization = args.visualization

    config_module = importlib.import_module('conf.cut_add_paste.{}_Configs'.format(data_type))
    configs = config_module.Config()

    # ##### fix random seeds for reproducibility ########
    SEED = args.seed

    print(f'Dataset: {data_type}')
    print(f'Method:  {method}')
    print(f'Random Seed:  {SEED}')

    # Load datasets
    dt = None
    if selected_dataset == 'SWaT':
        model_num = 1
    elif selected_dataset == 'WADI':
        model_num = 1
    else:
        if selected_dataset == 'NAB':
            dt = NAB()
        elif selected_dataset == 'IOpsCompetition':
            dt = IOpsCompetition()
        elif selected_dataset == 'SMAP':
            dt = SMAP()
        elif selected_dataset == 'UCR':
            dt = UCR()
        else:
            dt = SMD()
        model_num = len(dt)
        # model_num = 1

    if args.max_series is not None:
        model_num = min(model_num, args.max_series)
    if model_num == 0:
        raise RuntimeError('No series found; check the dataset path')
    if args.series_workers > 1 and output_dir is None:
        os.makedirs('results', exist_ok=True)
        output_dir = os.path.abspath(tempfile.mkdtemp(prefix='UCR_parallel_', dir='results'))
    if output_dir is not None:
        configs.checkpoint_dir = os.path.join(output_dir, 'checkpoints')
        print('Run output: {}'.format(output_dir), flush=True)
        print('{} processes, {} CPU threads each, device {}'.format(
            min(args.series_workers, model_num), threads, device), flush=True)

    # Aggregate statistics from full dataset
    all_test_rpa_score, all_test_pa_score, all_test_pw_score = [], [], []
    all_anomaly_num, all_test_scores_reasonable = [], []
    all_test_aff_score, all_test_aff_precision, all_test_aff_recall = [], [], []
    detect_list = np.zeros(model_num)
    with contextlib.ExitStack() as stack:
        task = functools.partial(run_series, selected_dataset=selected_dataset,
                                 dt=dt, configs=configs, device=device,
                                 SEED=SEED, visualization=visualization)
        if output_dir is not None:
            task = functools.partial(run_series_logged, output_dir=output_dir,
                                     selected_dataset=selected_dataset, dt=dt,
                                     configs=configs, device=device, SEED=SEED)
        if args.series_workers > 1:
            # Never fork a process after CUDA has been initialized.
            pool = stack.enter_context(multiprocessing.get_context('spawn').Pool(
                processes=min(args.series_workers, model_num),
                initializer=initialize_worker, initargs=(threads,)))
            results = pool.imap(task, range(model_num), chunksize=1)
        else:
            results = map(task, range(model_num))
        for idx, result in enumerate(tqdm(results, total=model_num)):
            (test_anomaly_window_num, test_aff, test_rpa_score, test_pa_score,
             test_pw_score, score_reasonable, test_score_origin, predict,
             time_series, meta_data) = result
            all_anomaly_num.append(test_anomaly_window_num)
            all_test_scores_reasonable.append(score_reasonable)
            all_test_aff_precision.append(test_aff["precision"])
            all_test_aff_recall.append(test_aff["recall"])
            all_test_aff_score.append(test_aff)
            all_test_rpa_score.append(test_rpa_score)
            all_test_pa_score.append(test_pa_score)
            all_test_pw_score.append(test_pw_score)

            # visualization
            if visualization:
                print('*'*32)
                fig = plt.figure(facecolor="w", figsize=(10, 6))
                ax = fig.add_subplot(111)
                # train_data_plot = time_series[meta_data.trainval]
                # train_labels_plot = meta_data.anomaly[meta_data.trainval]
                test_data_plot = time_series[~meta_data.trainval]
                test_labels_plot = meta_data.anomaly[~meta_data.trainval]
                # plot time-series value
                t_data, y_data = test_data_plot.index, test_data_plot.values
                t = np.arange(0, len(y_data), 1)
                g = len(y_data.shape)
                if g > 1:
                    y_data = y_data[:, 0]
                ax.plot(t, y_data, linewidth=1)
                ax.set_ylabel('value', fontsize=10)

                # plot ground-truth anomaly
                t_label, y_label = test_labels_plot.index, test_labels_plot.values
                splits = np.where(y_label[1:] != y_label[:-1])[0] + 1
                splits = np.concatenate(([0], splits, [len(y_label) - 1]))
                for k in range(len(splits) - 1):
                    if y_label[splits[k]]:  # If splits[k] is anomalous
                        ax.axvspan(t[splits[k]], t[splits[k + 1]], color="#e07070", alpha=0.5)
                # plot predict anomaly score
                predict = np.tile(predict.reshape(-1, 1), configs.time_step).flatten()
                t_pred = np.arange(0, len(predict), 1)
                ax2 = ax.twinx()
                ax2.set_ylabel('anomaly', fontsize=10)
                ax2.plot(t_pred, predict, linewidth=1, color='r')
                time_series_name = test_data_plot.columns[0]
                plt.title(time_series_name + '_' + str(idx))
                plt.show()

                fig_origin = plt.figure(facecolor="w", figsize=(20, 12))
                ax_origin = fig_origin.add_subplot(111)
                test_score_origin = np.array(test_score_origin).reshape(-1, 1)
                test_score_origin = np.tile(test_score_origin, configs.time_step).flatten()
                ax_origin.plot(test_score_origin, linewidth=1)
                plt.tight_layout()
                plt.show()

                test_aff_f1 = 2 * (test_aff["precision"] * test_aff["recall"]) / (test_aff["precision"] + test_aff["recall"])
                detect_list[idx] = test_aff_f1

    # visualization
    if visualization:
        fig_all = plt.figure(facecolor="w", figsize=(20, 12))
        ax_all = fig_all.add_subplot(111)
        ax_all.plot(detect_list, linewidth=1)
        plt.show()
        np.savetxt("result/detect_list.csv", detect_list, delimiter=",")

    all_anomaly_num = np.array(all_anomaly_num)
    sum_anomaly_num = np.sum(all_anomaly_num)
    all_test_aff_precision = np.array(all_test_aff_precision)
    all_test_aff_precision = all_test_aff_precision * all_anomaly_num / sum_anomaly_num
    test_aff_precision = np.nansum(all_test_aff_precision)
    all_test_aff_recall = np.array(all_test_aff_recall)
    all_test_aff_recall = all_test_aff_recall * all_anomaly_num / sum_anomaly_num
    test_aff_recall = np.nansum(all_test_aff_recall)
    if test_aff_precision + test_aff_recall == 0:
        test_aff_f1 = 0
    else:
        test_aff_f1 = 2 * (test_aff_precision * test_aff_recall) / (test_aff_precision + test_aff_recall)

    total_test_rpa_score = sum(all_test_rpa_score, ScoreAcc())
    total_test_pa_score = sum(all_test_pa_score, ScoreAcc())
    total_test_pw_score = sum(all_test_pw_score, ScoreAcc())
    total_test_scores_reasonable = sum(all_test_scores_reasonable, reasonable_accumulator())
    ucr_accuracy = total_test_scores_reasonable.get_all_metrics()

    print('>' * 32)
    if configs.dataset == 'UCR':
        print("UCR metrics:\n",
              f"accuracy: {ucr_accuracy}\n")
    print("affiliation metrics:\n",
          f"Precision: {test_aff_precision:.5f}\n",
          f"Recall:    {test_aff_recall:.5f}\n"
          f"F1 Scores: {test_aff_f1:.5f}\n"
          "Revised-point-adjusted metrics:\n",
          f"Precision: {total_test_rpa_score.precision(ScoreType.RevisedPointAdjusted):.5f}\n",
          f"Recall:    {total_test_rpa_score.recall(ScoreType.RevisedPointAdjusted):.5f}\n"
          f"F1 score:  {total_test_rpa_score.f1(ScoreType.RevisedPointAdjusted):.5f}\n",
          "Point-adjusted metrics:\n",
          f"Precision: {total_test_pa_score.precision(ScoreType.PointAdjusted):.5f}\n",
          f"Recall:    {total_test_pa_score.recall(ScoreType.PointAdjusted):.5f}\n",
          f"F1 score:  {total_test_pa_score.f1(ScoreType.PointAdjusted):.5f}\n",
          "Point-wise metrics:\n",
          f"Precision: {total_test_pw_score.precision(ScoreType.Pointwise):.5f}\n",
          f"Recall:    {total_test_pw_score.recall(ScoreType.Pointwise):.5f}\n"
          f"F1 Scores:  {total_test_pw_score.f1(ScoreType.Pointwise):.5f}\n"
          "NAB Scores:\n",
          f"NAB Score (balanced):       {total_test_pa_score.nab_score():.5f}\n",
          f"NAB Score (high precision): {total_test_pa_score.nab_score(fp_weight=0.22):.5f}\n",
          f"NAB Score (high recall):    {total_test_pa_score.nab_score(fn_weight=2.0):.5f}\n"
          "seed:", SEED, "\n"
          "config setup:\n"
          )
    str_conf = print_object(configs)
    train_time = datetime.now()-start_time
    print(f"Training time is : {train_time}")

    path = "./results"
    if not os.path.exists(path):
        os.makedirs(path)

    summary = os.path.join(output_dir or "results", f"{method}_{selected_dataset}_summary.csv")
    if os.path.exists(summary):
        df = pd.read_csv(summary, index_col=0)
    else:
        df = pd.DataFrame()
    model_name = method + f"{df.shape[1]}"

    df.loc["Hyper-parameter", model_name] = str_conf
    df.loc["seed", model_name] = SEED
    df.loc["Train Time", model_name] = train_time
    df.loc["UCR Accuracy", model_name] = round(ucr_accuracy["accuracy"], 5)
    df.loc["Affiliation Precision", model_name] = round(test_aff_precision, 5)
    df.loc["Affiliation Recall", model_name] = round(test_aff_recall, 5)
    df.loc["Affiliation F1", model_name] = round(test_aff_f1, 5)
    df.loc["RPA Precision", model_name] = round(total_test_rpa_score.precision(ScoreType.RevisedPointAdjusted), 5)
    df.loc["RPA Recall", model_name] = round(total_test_rpa_score.recall(ScoreType.RevisedPointAdjusted), 5)
    df.loc["RPA F1", model_name] = round(total_test_rpa_score.f1(ScoreType.RevisedPointAdjusted), 5)
    df.loc["PA Precision", model_name] = round(total_test_pa_score.precision(ScoreType.PointAdjusted), 5)
    df.loc["PA Recall", model_name] = round(total_test_pa_score.recall(ScoreType.PointAdjusted), 5)
    df.loc["PA F1", model_name] = round(total_test_pa_score.f1(ScoreType.PointAdjusted), 5)
    df.loc["Point-wise Precision", model_name] = round(total_test_pw_score.precision(ScoreType.Pointwise), 5)
    df.loc["Point-wise Recall", model_name] = round(total_test_pw_score.recall(ScoreType.Pointwise), 5)
    df.loc["Point-wise F1", model_name] = round(total_test_pw_score.f1(ScoreType.Pointwise), 5)
    df.loc["NAB Score (balanced)", model_name] = round(total_test_rpa_score.nab_score(), 5)
    df.loc["NAB Score (high precision)", model_name] = round(total_test_rpa_score.nab_score(fp_weight=0.22), 5)
    df.loc["NAB Score (high recall)", model_name] = round(total_test_rpa_score.nab_score(fn_weight=2.0), 5)


    df.to_csv(summary, index=True)

    print("Summary saved to: {}".format(os.path.abspath(summary)))
    return summary


if __name__ == "__main__":
    main()