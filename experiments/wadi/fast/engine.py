"""Semantics-preserving fast training/evaluation for one WADI (method, seed) run.

Identical protocol to ``ablation/run_one.py`` (the 140 archived runs); only the execution changes:

1. Training windows live on the GPU as float32 and batches are gathered with ``index_select``.
   Batch order comes from the DataLoader's own sampler iterator, so the global torch RNG is
   consumed exactly as before (DataLoader base seed + RandomSampler draw per epoch).
2. The per-epoch test-set pass is dropped. Its only output was the test scores at the best
   validation epoch; we snapshot the weights at that epoch and score the test set once at the
   end with the same loader. ``iter(test_dl)`` is still created every epoch because creating a
   DataLoader iterator draws one number from the global torch RNG.
3. Checkpoints are kept in memory and written once.
4. The 600-threshold sweep is vectorised (``fast.sweep``), exact w.r.t. Merlion.
5. The unused validation-set sweep and the native-split affiliation sweep are skipped.

Unchanged: config, seeding order, preprocessing, windowing, negative generators, model,
Adam/weight decay, ReduceLROnPlateau on the train loss, best-val-loss checkpoint rule
(ties -> later epoch, as EarlyStopping), FP32, 50 epochs, batch size 512.
"""
import os
import time

import numpy as np


ENSEMBLE_EPOCHS = 10
PRIMARY_RULE = "last%d_median" % ENSEMBLE_EPOCHS  # label-free median of softmax scores over the last 10 epochs


def seed_everything(seed):
    from ablation.run_one import seed_everything as _seed
    _seed(seed)


def _sampler_batches(loader):
    """Create a DataLoader iterator (draws the base seed) and return its batch indices."""
    it = iter(loader)
    sampler_iter = getattr(it, "_sampler_iter", None)
    if sampler_iter is None:
        raise RuntimeError("unsupported torch DataLoader: no _sampler_iter")
    return [list(b) for b in sampler_iter]


def train_wadi(model, optimizer, train_dl, val_dl, test_dl, device, configs, log=print, on_epoch_end=None):
    """Fast equivalent of ``Trainer`` for SWaT/WADI. Returns a dict with best state and history.

    ``on_epoch_end(model, epoch)`` may score data in eval mode; it must not draw random numbers.
    """
    import torch
    from models.CutAddPaste.trainer.trainer import model_evaluate, train as loss_fn

    # Trainer's EarlyStopping(patience=300) can never fire below 300 epochs; batches are 2-tuples.
    if configs.num_epoch > 300 or hasattr(configs, "augmentation"):
        raise ValueError("fast trainer only reproduces Trainer for <=300 epochs without augmentation")
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min")
    x_all = train_dl.dataset.x_data.float().contiguous().to(device)
    y_all = train_dl.dataset.y_data.long().to(device)

    best = {"indicator": None, "epoch": None, "state": None}
    history = []
    for epoch in range(1, configs.num_epoch + 1):
        t0 = time.time()
        model.train()
        losses = []
        for idx in _sampler_batches(train_dl):
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
            data = x_all.index_select(0, idx_t)
            target = y_all.index_select(0, idx_t)
            optimizer.zero_grad()
            logits = model(data)
            loss, _ = loss_fn(logits, target, configs)
            losses.append(loss.item())
            loss.backward()
            optimizer.step()
        train_loss = torch.tensor(losses).mean()
        _, _, val_loss = model_evaluate(model, val_dl, configs, device, epoch)
        iter(test_dl)                       # RNG parity with the skipped per-epoch test pass
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(train_loss)
        indicator = -val_loss.item()
        if best["indicator"] is None or not indicator < best["indicator"]:
            best.update(indicator=indicator, epoch=epoch,
                        state={k: v.detach().clone() for k, v in model.state_dict().items()})
        if on_epoch_end is not None:
            on_epoch_end(model, epoch)
        history.append({"epoch": epoch, "train_loss": float(train_loss), "val_loss": float(val_loss),
                        "lr": lr, "seconds": round(time.time() - t0, 3)})
        log("Epoch %d | train %.4f | val %.4f | lr %.1e | %.1fs"
            % (epoch, float(train_loss), float(val_loss), lr, time.time() - t0))
    del x_all, y_all
    return {"best_epoch": best["epoch"], "best_val_loss": -best["indicator"],
            "best_state": best["state"], "history": history}


def _auc_metrics(labels, scores):
    from sklearn.metrics import average_precision_score, roc_auc_score
    labels = np.asarray(labels).astype(int)
    if labels.min() == labels.max():
        return {"roc_auc": float("nan"), "pr_auc": float("nan")}
    s = np.asarray(scores, dtype=np.float64)
    return {"roc_auc": float(roc_auc_score(labels, s)), "pr_auc": float(average_precision_score(labels, s))}


def run(study, seed, data, out, device="cuda", epochs=None, expect_windows=None, payload=None, log=print):
    """Train + evaluate one run. ``data`` = (train_data, test_data, train_labels, test_labels)."""
    import torch
    from sklearn.model_selection import train_test_split

    from ablation import plan_d as PD
    from ablation import studies as ST
    from ablation.run_one import _infer_scores, extract_metrics, window_labels
    import dataloader.dataset as ds
    import dataloader.generate_negative as gn
    from models.CutAddPaste.network.model import base_Model
    from utils import subsequences
    from fast.sweep import ad_floating_fast

    timings = {}
    t_run = time.time()
    smoke = epochs is not None
    configs = ST.load_wadi_configs(payload, num_epoch=epochs, smoke=smoke, study_id=study)
    spec = ST.get_study_spec(study)
    train_data, test_data, train_labels, test_labels = data

    # --- same order as cutAddPaste.py / run_one.py: seed -> data -> model -> negatives ---
    t0 = time.time()
    seed_everything(seed)
    model = base_Model(configs, device).to(device)
    call_log = ST.CallLog()
    with ST.patched_negative_generator(study, ds, gn, call_log=call_log):
        train_dl, val_dl, test_dl, _ = ds.data_generator(
            train_data, test_data, train_labels, test_labels, seed, configs)
    timings["data_generator"] = time.time() - t0
    if len(call_log.calls) != 1:
        raise RuntimeError("negative generator called %d times" % len(call_log.calls))

    common_windows = subsequences(test_data, configs.window_size, configs.time_step)
    windows = {"train_with_negatives": len(train_dl.dataset), "native_test": len(test_dl.dataset),
               "val": len(val_dl.dataset), "common_test": int(common_windows.shape[0])}
    if expect_windows and [windows["native_test"], windows["val"], windows["common_test"]] != list(expect_windows):
        raise RuntimeError("window split %s != expected %s" % (windows, expect_windows))

    optimizer = torch.optim.Adam(model.parameters(), lr=configs.lr,
                                 betas=(configs.beta1, configs.beta2), weight_decay=configs.weight)
    epoch_scores = []
    timings["epoch_scoring"] = 0.0

    def score_epoch(m, epoch):           # eval-mode inference only: no RNG, no effect on training
        t = time.time()
        epoch_scores.append(_infer_scores(m, common_windows, configs.batch_size, device))
        timings["epoch_scoring"] += time.time() - t

    t0 = time.time()
    res = train_wadi(model, optimizer, train_dl, val_dl, test_dl, device, configs, log=log,
                     on_epoch_end=score_epoch)
    timings["train"] = time.time() - t0
    epoch_scores = np.stack(epoch_scores)
    final_train_loss = res["history"][-1]["train_loss"]

    # --- scoring with the best-val-loss weights ---
    t0 = time.time()
    model.load_state_dict(res["best_state"])
    from models.CutAddPaste.trainer.trainer import model_evaluate
    native_labels, native_scores, _ = model_evaluate(model, test_dl, configs, device, 0)
    native_scores = np.array(native_scores)
    common_labels = window_labels(test_labels, configs, subsequences)
    common_scores = _infer_scores(model, common_windows, configs.batch_size, device)
    idx_test, _ = train_test_split(np.arange(windows["common_test"]), test_size=0.2, shuffle=True,
                                   random_state=seed, stratify=common_labels)
    rescore_diff = float(np.max(np.abs(common_scores[idx_test] - native_scores)))
    timings["scoring"] = time.time() - t0

    t0 = time.time()
    common = extract_metrics(*ad_floating_fast(common_labels, common_scores)[:4])
    native = extract_metrics(*ad_floating_fast(native_labels, native_scores, with_affiliation=False)[:4])
    common.update(_auc_metrics(common_labels, common_scores), windows=windows["common_test"],
                  native_rescore_max_abs_diff=rescore_diff)
    native.update(_auc_metrics(native_labels, native_scores), windows=windows["native_test"],
                  aff_f1=None, aff_precision=None, aff_recall=None)
    # Checkpoint rules on the same training run. "val_loss" = official code (control).
    k = min(ENSEMBLE_EPOCHS, len(epoch_scores))
    rule_scores = {"val_loss": common_scores, "last_epoch": epoch_scores[-1],
                   "last%d_mean" % ENSEMBLE_EPOCHS: epoch_scores[-k:].astype(np.float64).mean(0),
                   "last%d_median" % ENSEMBLE_EPOCHS: np.median(epoch_scores[-k:].astype(np.float64), axis=0)}
    # Label-free regime split: windows containing values beyond anything seen in training.
    train_max = float(np.max(np.abs(train_data)))
    beyond = np.abs(common_windows).max(axis=(1, 2)) > train_max
    rules = {}
    for name, sc in rule_scores.items():
        rules[name] = extract_metrics(*ad_floating_fast(common_labels, sc)[:4])
        rules[name].update(_auc_metrics(common_labels, sc))
        rules[name]["beyond_train_zero_fraction"] = float(np.mean(sc[beyond] < 1e-6)) if beyond.any() else None
        rules[name]["saturated_fraction"] = float(np.mean((sc < 1e-6) | (sc > 1 - 1e-6)))
        rules[name]["detection_collapse"] = bool(rules[name]["roc_auc"] < 0.5)
        for tag, mask in (("within", ~beyond), ("beyond", beyond)):
            rules[name]["roc_auc_" + tag] = _auc_metrics(common_labels[mask], sc[mask])["roc_auc"] if mask.any() else None
    consistency = float(np.max(np.abs(epoch_scores[res["best_epoch"] - 1] - common_scores)))
    timings["threshold_sweep"] = time.time() - t0

    t0 = time.time()
    np.save(os.path.join(out, "scores_common.npy"), common_scores)
    np.save(os.path.join(out, "labels_common.npy"), common_labels)
    np.save(os.path.join(out, "epoch_scores_common.npy"), epoch_scores)
    np.save(os.path.join(out, "scores_native.npy"), native_scores.astype(np.float64))
    np.save(os.path.join(out, "labels_native.npy"), test_dl.dataset.y_data.numpy())
    torch.save(res["best_state"], os.path.join(out, "best_network.pth"))
    timings["io"] = time.time() - t0
    timings["total_in_process"] = time.time() - t_run

    return {
        "study": study, "paper_name": spec["paper_name"], "generator_function": spec["function"],
        "seed": int(seed), "epochs": int(configs.num_epoch), "smoke": bool(smoke), "device": str(device),
        "effective_config": PD.effective_config_dict(configs, study), "windows": windows,
        "common": common, "native": native, "native_rescore_max_abs_diff": rescore_diff,
        "beyond_train_range_windows": int(beyond.sum()), "rules": rules, "primary_rule": PRIMARY_RULE, "epoch_score_consistency_max_abs_diff": consistency,
        "best_epoch": res["best_epoch"], "best_val_loss": res["best_val_loss"],
        "final_train_loss": final_train_loss, "collapsed": bool(final_train_loss > 0.69),
        "optimization_collapse": bool(final_train_loss > 0.69),
        "history": res["history"], "timings_seconds": {k: round(v, 3) for k, v in timings.items()},
        "units": "F1/precision/recall in percent; ROC-AUC and PR-AUC as fractions",
        "threshold": "oracle per metric (floating, z-score sweep -3..3 step 0.01); native affiliation not computed",
    }
