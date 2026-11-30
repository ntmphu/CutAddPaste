"""Child-process entry point (runs inside the Python 3.8 / torch 1.7.1 runtime).

  cache        build the normalised WADI arrays once (unmodified ``wadi()``) as .npy
  run          one (method, seed) run with the fast engine
  equivalence  original ``Trainer`` vs fast engine on the same data for a few epochs
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback

import numpy as np

ARRAYS = ("train_data", "test_data", "train_labels", "test_labels")


def _write_json(path, obj):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)


def _sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def build_cache(data_root, cache_dir):
    from dataloader.data_preprocessing import wadi
    os.makedirs(cache_dir, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(data_root)
    try:
        arrays = dict(zip(ARRAYS, wadi()))
    finally:
        os.chdir(cwd)
    info = {}
    for name, arr in arrays.items():
        np.save(os.path.join(cache_dir, name + ".npy"), arr)
        info[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "sha256": _sha(arr)}
    _write_json(os.path.join(cache_dir, "CACHE.json"), info)
    print("cache written:", json.dumps(info))


def load_cache(cache_dir, verify=True):
    info = json.load(open(os.path.join(cache_dir, "CACHE.json"), encoding="utf-8"))
    out = []
    for name in ARRAYS:
        arr = np.load(os.path.join(cache_dir, name + ".npy"))
        if verify and _sha(arr) != info[name]["sha256"]:
            raise RuntimeError("cache corrupted: %s" % name)
        arr.setflags(write=False)   # any accidental in-place write fails loudly
        out.append(arr)
    return tuple(out), info


def _device(name):
    import torch
    return torch.device(name if (name == "cpu" or torch.cuda.is_available()) else "cpu")


def cmd_run(a):
    from fast import engine
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    manifest = {"study": a.study, "seed": a.seed, "status": "running", "started_unix": t0,
                "python": sys.version, "platform": platform.platform()}
    fail = os.path.join(a.out, "failure.json")
    if os.path.exists(fail):
        os.remove(fail)
    try:
        import torch
        data, cache_info = load_cache(a.cache)
        t_load = time.time() - t0
        exp = [int(x) for x in a.expect_windows.split(",")] if a.expect_windows else None
        m = engine.run(a.study, a.seed, data, a.out, device=_device(a.device), epochs=a.epochs,
                       expect_windows=exp, payload=a.payload, log=lambda s: print(s, flush=True))
        m["timings_seconds"]["process_start_and_cache_load"] = round(t_load, 3)
        hist = m.pop("history")
        _write_json(os.path.join(a.out, "history.json"), hist)
        _write_json(os.path.join(a.out, "metrics.json"), m)
        manifest.update(status="done", paper_name=m["paper_name"], generator_function=m["generator_function"],
                        epochs=m["epochs"], smoke=m["smoke"], windows=m["windows"], torch_version=torch.__version__,
                        cuda_device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                        effective_config=m["effective_config"], data_cache=cache_info,
                        generate_negative_sha256=hashlib.sha256(open(os.path.join(
                            a.payload, "dataloader", "generate_negative.py"), "rb").read()).hexdigest())
        c, n = m["common"], m["native"]
        print("RESULT %s seed=%d | RPA=%.2f PA=%.2f ROC=%.3f PR=%.3f | best_epoch=%d final_loss=%.4f | %.0fs"
              % (a.study, a.seed, c["rpa_f1"], c["pa_f1"], c["roc_auc"], c["pr_auc"], m["best_epoch"],
                 m["final_train_loss"], time.time() - t0), flush=True)
    except BaseException as exc:
        manifest.update(status="failed", error="%s: %s" % (type(exc).__name__, exc), traceback=traceback.format_exc())
        _write_json(fail, manifest)
        raise
    finally:
        manifest["elapsed_seconds"] = round(time.time() - t0, 3)
        _write_json(os.path.join(a.out, "run_manifest.json"), manifest)
    with open(os.path.join(a.out, "DONE"), "w") as fh:
        fh.write("ok\n")


def cmd_equivalence(a):
    """Train the same (method, seed) twice from identical state: original Trainer, then fast engine."""
    import tempfile
    import torch
    from merlion.evaluate.anomaly import TSADScoreAccumulator
    from ablation import studies as ST
    import dataloader.dataset as ds
    import dataloader.generate_negative as gn
    import models.CutAddPaste.trainer.trainer as T
    from models.CutAddPaste.network.model import base_Model
    from fast import engine

    data, _ = load_cache(a.cache)
    device = _device(a.device)
    configs = ST.load_wadi_configs(a.payload, num_epoch=a.epochs, smoke=True, study_id=a.study)

    def _cuda_rng():
        return torch.cuda.get_rng_state() if device.type == "cuda" else torch.zeros(0, dtype=torch.uint8)

    def setup():
        engine.seed_everything(a.seed)
        model = base_Model(configs, device).to(device)
        with ST.patched_negative_generator(a.study, ds, gn):
            loaders = ds.data_generator(*data, a.seed, configs)[:3]
        opt = torch.optim.Adam(model.parameters(), lr=configs.lr, betas=(configs.beta1, configs.beta2),
                               weight_decay=configs.weight)
        return model, opt, loaders

    def reference():
        """Unmodified Trainer; only its metric post-processing is stubbed (no effect on training)."""
        losses = []
        orig_train, orig_predict = T.model_train, T.ad_predict

        def rec_train(*args, **kw):
            out = orig_train(*args, **kw)
            losses.append(float(out[2]))
            return out
        T.model_train = rec_train
        T.ad_predict = lambda *args, **kw: ({"precision": 0, "recall": 0}, TSADScoreAccumulator(),
                                            TSADScoreAccumulator(), TSADScoreAccumulator(), None)
        scratch = tempfile.mkdtemp(prefix="equiv_")
        cwd = os.getcwd()
        os.chdir(scratch)
        try:
            model, opt, (tr, va, te) = setup()
            t0 = time.time()
            scores = T.Trainer(model, opt, tr, va, te, device, configs, 0)[0]
            out = {"seconds": time.time() - t0, "rng": torch.get_rng_state(), "cuda_rng": _cuda_rng(), "losses": losses,
                   "scores": np.array(scores),
                   "final": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                   "best": torch.load(os.path.join("best_network", configs.dataset, "00_best_network.pth"),
                                      map_location="cpu")}
        finally:
            os.chdir(cwd)
            T.model_train, T.ad_predict = orig_train, orig_predict
        return out

    ref = reference()
    ref_time, ref_rng, losses, ref_scores = ref["seconds"], ref["rng"], ref["losses"], ref["scores"]
    ref_final, ref_best = ref["final"], ref["best"]

    model, opt, (tr, va, te) = setup()
    t0 = time.time()
    res = engine.train_wadi(model, opt, tr, va, te, device, configs, log=lambda s: None)
    fast_time = time.time() - t0
    fast_rng = torch.get_rng_state()
    fast_cuda_rng = _cuda_rng()
    # clone: on CPU .cpu() aliases the parameters, which load_state_dict(best) below would overwrite
    fast_final = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(res["best_state"])
    fast_scores = T.model_evaluate(model, te, configs, device, 0)[1]

    def maxdiff(x, y):
        return max(float((x[k].double() - y[k].double()).abs().max()) for k in x)
    report = {
        "study": a.study, "seed": a.seed, "epochs": configs.num_epoch, "device": str(device),
        "rng_state_equal": bool(torch.equal(ref_rng, fast_rng)),
        "cuda_rng_state_equal": bool(torch.equal(ref["cuda_rng"], fast_cuda_rng)),
        "train_loss_equal": losses == [h["train_loss"] for h in res["history"]],
        "final_weights_max_abs_diff": maxdiff(ref_final, fast_final),
        "best_checkpoint_max_abs_diff": maxdiff(ref_best, {k: v.cpu() for k, v in res["best_state"].items()}),
        "test_scores_max_abs_diff": float(np.max(np.abs(ref_scores - np.array(fast_scores)))),
        "reference_seconds_per_epoch": ref_time / configs.num_epoch,
        "fast_seconds_per_epoch": fast_time / configs.num_epoch,
    }
    report["bit_identical"] = (report["rng_state_equal"] and report["cuda_rng_state_equal"] and report["train_loss_equal"]
                               and report["final_weights_max_abs_diff"] == 0.0
                               and report["best_checkpoint_max_abs_diff"] == 0.0
                               and report["test_scores_max_abs_diff"] == 0.0)
    if not report["bit_identical"]:
        # Diagnose: is the original trainer itself reproducible on this GPU?
        ref2 = reference()
        report["reference_rerun"] = {
            "rng_state_equal": bool(torch.equal(ref_rng, ref2["rng"])),
            "train_loss_equal": losses == ref2["losses"],
            "final_weights_max_abs_diff": maxdiff(ref_final, ref2["final"]),
            "test_scores_max_abs_diff": float(np.max(np.abs(ref_scores - ref2["scores"]))),
        }
    _write_json(a.out, report)
    print("EQUIVALENCE " + json.dumps(report), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("cache", "run", "equivalence"))
    p.add_argument("--payload", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--data-root")
    p.add_argument("--study")
    p.add_argument("--seed", type=int)
    p.add_argument("--out")
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int)
    p.add_argument("--expect-windows")
    a = p.parse_args(argv)
    for path in (os.path.join(a.payload, "experiments", "wadi"), a.payload):
        if path not in sys.path:
            sys.path.insert(0, path)
    if a.command == "cache":
        build_cache(a.data_root, a.cache)
    elif a.command == "run":
        cmd_run(a)
    else:
        cmd_equivalence(a)


if __name__ == "__main__":
    main()
