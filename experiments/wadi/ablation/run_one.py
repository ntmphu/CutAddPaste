"""Execute one WADI ablation run (study_id, seed) in a fresh Python process.

Mirrors the WADI path of ``cutAddPaste.py`` step-by-step under the locked V05
protocol and evaluates both:
* ``native``: Trainer output on the 8,639-window stratified test split.
* ``common``: Best checkpoint re-scored on all 10,799 chronological test windows.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
import time
import traceback
from pathlib import Path


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run one WADI ablation (study, seed).")
    p.add_argument("--payload", required=True, help="Payload root containing repo sources")
    p.add_argument("--data-root", required=True, help="Dir containing data/wadi/WADI_{train,test}.csv")
    p.add_argument("--study", required=True, help="Study ID (e.g. s0_cap_v05)")
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--out", required=True, help="Output directory for this (study, seed) run")
    p.add_argument("--scratch", required=True, help="Scratch cwd where Trainer writes best_network/")
    p.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    p.add_argument("--epochs", type=int, default=None, help="SMOKE ONLY: override num_epoch")
    p.add_argument("--expect-windows", default=None,
                   help="Optional 'native_test,val,common_test' counts to assert, e.g. 8639,2160,10799")
    return p.parse_args(argv)


def seed_everything(seed):
    """Exact seeding sequence from cutAddPaste.py."""
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed)


def window_labels(labels, configs, subsequences):
    """Window labeling rule matching dataloader/dataset.py:70-74."""
    import numpy as np
    win = subsequences(labels, configs.window_size, configs.time_step)
    out = np.zeros(win.shape[0])
    for i, item in enumerate(win[:]):
        out[i] = 1 if sum(item[:configs.time_step]) >= 1 else 0
    return out


def extract_metrics(aff, rpa, pa, pw):
    """Return metrics in percent (matching experiments/wadi/result.json and EXPERIMENTS.md)."""
    from merlion.evaluate.anomaly import ScoreType
    p, r = float(aff["precision"]), float(aff["recall"])
    aff_f1 = 0.0 if (p + r) == 0 or math.isnan(p + r) else 2.0 * p * r / (p + r)
    return {
        "rpa_f1": 100.0 * float(rpa.f1(ScoreType.RevisedPointAdjusted)),
        "rpa_precision": 100.0 * float(rpa.precision(ScoreType.RevisedPointAdjusted)),
        "rpa_recall": 100.0 * float(rpa.recall(ScoreType.RevisedPointAdjusted)),
        "pa_f1": 100.0 * float(pa.f1(ScoreType.PointAdjusted)),
        "pa_precision": 100.0 * float(pa.precision(ScoreType.PointAdjusted)),
        "pa_recall": 100.0 * float(pa.recall(ScoreType.PointAdjusted)),
        "pw_f1": 100.0 * float(pw.f1(ScoreType.Pointwise)),
        "pw_precision": 100.0 * float(pw.precision(ScoreType.Pointwise)),
        "pw_recall": 100.0 * float(pw.recall(ScoreType.Pointwise)),
        "aff_f1": 100.0 * aff_f1,
        "aff_precision": 100.0 * p,
        "aff_recall": 100.0 * r,
    }


def _infer_scores(model, windows, batch_size, device):
    import numpy as np
    import torch
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, windows.shape[0], batch_size):
            batch = np.ascontiguousarray(windows[start:start + batch_size].transpose((0, 2, 1)))
            logits = model(torch.from_numpy(batch).float().to(device))
            chunks.append(torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy())
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)


def _execute_run(args, payload, out, scratch, data_root, run_manifest):
    import numpy as np
    import torch
    from sklearn.model_selection import train_test_split

    from ablation import plan_d as PD
    from ablation import studies as ST
    import dataloader.dataset as ds
    import dataloader.generate_negative as gn
    from dataloader.data_preprocessing import wadi
    from models.CutAddPaste.network.model import base_Model
    from models.CutAddPaste.trainer.trainer import Trainer
    from models.anomaly_predict import ad_predict
    from utils import subsequences

    seed = int(args.seed)
    smoke = args.epochs is not None
    configs = ST.load_wadi_configs(payload, num_epoch=args.epochs, smoke=smoke, study_id=args.study)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    spec = ST.get_study_spec(args.study)
    eff_cfg = PD.effective_config_dict(configs, args.study)
    run_manifest.update({
        "paper_name": spec["paper_name"],
        "generator_function": spec["function"],
        "epochs": int(configs.num_epoch),
        "smoke": bool(smoke),
        "resolved_device": str(device),
        "torch_version": torch.__version__,
        "generate_negative_sha256": _sha256(os.path.join(payload, "dataloader", "generate_negative.py")),
        "effective_config": eff_cfg,
    })

    print("Dataset: WADI | Study: %s (%s) | Seed: %d | Epochs: %d | Device: %s"
          % (args.study, spec["paper_name"], seed, configs.num_epoch, device), flush=True)

    # Clear any stale checkpoint in scratch for this run before training.
    ckpt_dir = os.path.join(scratch, "best_network", configs.dataset)
    if os.path.isdir(ckpt_dir):
        shutil.rmtree(ckpt_dir)

    seed_everything(seed)

    # wadi() reads 'data/wadi/WADI_{train,test}.csv' relative to cwd (consumes no RNG).
    os.chdir(data_root)
    train_data, test_data, train_labels, test_labels = wadi()
    os.chdir(scratch)
    print(">" * 32, len(train_data), flush=True)
    print(">" * 32, len(test_data), flush=True)

    model = base_Model(configs, device).to(device)
    print("Data loaded ...", flush=True)

    call_log = ST.CallLog()
    with ST.patched_negative_generator(args.study, ds, gn, call_log=call_log):
        train_dl, val_dl, test_dl, _ = ds.data_generator(
            train_data, test_data, train_labels, test_labels, seed, configs
        )

    expected_calls = 1 if (configs.rate != 0 and configs.rate <= 1) else (2 if configs.rate > 1 else 0)
    if len(call_log.calls) != expected_calls:
        raise RuntimeError("generator called %d times, expected %d" % (len(call_log.calls), expected_calls))
    for call in call_log.calls:
        if call["shape"][1:] != [configs.window_size, configs.input_channels]:
            raise RuntimeError("unexpected generator input shape: %s" % (call["shape"],))

    n_train = int(len(train_dl.dataset))
    n_test = int(len(test_dl.dataset))
    n_val = int(len(val_dl.dataset))
    common_windows = subsequences(test_data, configs.window_size, configs.time_step)
    n_common = int(common_windows.shape[0])

    if args.expect_windows:
        exp = [int(x) for x in args.expect_windows.split(",")]
        if [n_test, n_val, n_common] != exp:
            raise RuntimeError("window split %s != expected %s (native_test, val, common_test)"
                               % ([n_test, n_val, n_common], exp))

    run_manifest["windows"] = {
        "train_with_negatives": n_train,
        "native_test": n_test,
        "val": n_val,
        "common_test": n_common,
    }
    run_manifest["generator_calls"] = call_log.calls

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=configs.lr,
        betas=(configs.beta1, configs.beta2),
        weight_decay=configs.weight,
    )

    test_score_origin, test_aff, test_rpa, test_pa, test_pw, _, _ = Trainer(
        model, optimizer, train_dl, val_dl, test_dl, device, configs, 0
    )
    native = extract_metrics(test_aff, test_rpa, test_pa, test_pw)
    native["windows"] = n_test

    # Common evaluation: reload best-val-loss checkpoint and score all test windows chronologically.
    ckpt_path = os.path.join(scratch, "best_network", configs.dataset, "00_best_network.pth")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    common_labels = window_labels(test_labels, configs, subsequences)
    common_scores = _infer_scores(model, common_windows, configs.batch_size, device)

    # Verify reconstructed stratified test split matches Trainer's test_score_origin.
    idx_test, _ = train_test_split(
        np.arange(n_common),
        test_size=0.2,
        shuffle=True,
        random_state=seed,
        stratify=common_labels,
    )
    native_scores = np.asarray(test_score_origin, dtype=np.float64)
    rescore_diff = float(np.max(np.abs(common_scores[idx_test] - native_scores))) if len(native_scores) else 0.0

    c_aff, c_rpa, c_pa, c_pw, _ = ad_predict(
        common_labels, common_scores, configs.threshold_determine, configs.detect_nu
    )
    common = extract_metrics(c_aff, c_rpa, c_pa, c_pw)
    common["windows"] = n_common
    common["native_rescore_max_abs_diff"] = rescore_diff

    np.save(os.path.join(out, "scores_common.npy"), common_scores)
    np.save(os.path.join(out, "labels_common.npy"), common_labels)
    np.save(os.path.join(out, "scores_native.npy"), native_scores)
    np.save(os.path.join(out, "labels_native.npy"), test_dl.dataset.y_data.numpy())
    shutil.copyfile(ckpt_path, os.path.join(out, "best_network.pth"))

    metrics = {
        "study": args.study,
        "paper_name": spec["paper_name"],
        "generator_function": spec["function"],
        "seed": seed,
        "epochs": int(configs.num_epoch),
        "smoke": bool(smoke),
        "device": str(device),
        "effective_config": eff_cfg,
        "windows": run_manifest["windows"],
        "common": common,
        "native": native,
        "native_rescore_max_abs_diff": rescore_diff,
        "units": "F1 percent",
        "threshold": "oracle per metric (floating, z-score sweep -3..3 step 0.01)",
    }
    _write_json(os.path.join(out, "metrics.json"), metrics)
    print(
        "RESULT %s seed=%d | common RPA=%.4f PA=%.4f | native RPA=%.4f PA=%.4f | rescore_diff=%.2e"
        % (args.study, seed, common["rpa_f1"], common["pa_f1"], native["rpa_f1"], native["pa_f1"], rescore_diff),
        flush=True,
    )


def main(argv=None):
    args = parse_args(argv)
    payload = os.path.abspath(args.payload)
    out = os.path.abspath(args.out)
    scratch = os.path.abspath(args.scratch)
    data_root = os.path.abspath(args.data_root)
    os.makedirs(out, exist_ok=True)
    os.makedirs(scratch, exist_ok=True)

    for p in (os.path.join(payload, "experiments", "wadi"), payload):
        if p not in sys.path:
            sys.path.insert(0, p)

    t0 = time.time()
    run_manifest = {
        "study": args.study,
        "seed": int(args.seed),
        "device": args.device,
        "status": "running",
        "started_unix": t0,
        "python": sys.version,
        "platform": platform.platform(),
    }
    failure_file = os.path.join(out, "failure.json")
    if os.path.exists(failure_file):
        os.remove(failure_file)

    try:
        _execute_run(args, payload, out, scratch, data_root, run_manifest)
        run_manifest["status"] = "done"
    except BaseException as exc:
        run_manifest["status"] = "failed"
        run_manifest["error"] = "%s: %s" % (type(exc).__name__, exc)
        run_manifest["traceback"] = traceback.format_exc()
        _write_json(failure_file, run_manifest)
        raise
    finally:
        run_manifest["elapsed_seconds"] = round(time.time() - t0, 3)
        _write_json(os.path.join(out, "run_manifest.json"), run_manifest)

    with open(os.path.join(out, "DONE"), "w", encoding="utf-8") as fh:
        fh.write("ok\n")


if __name__ == "__main__":
    main()
