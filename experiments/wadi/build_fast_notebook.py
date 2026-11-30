"""Build experiments/wadi/WADI_Fast_Reproduction.ipynb deterministically.

    python -m experiments.wadi.build_fast_notebook          # write
    python -m experiments.wadi.build_fast_notebook --check  # verify the committed notebook is current
"""
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

from experiments.wadi import build_ablation_notebook as B

REPO_ROOT = B.REPO_ROOT
NOTEBOOK_REL = "experiments/wadi/WADI_Fast_Reproduction.ipynb"
FAST_GLOBS = ("experiments/wadi/fast/*.py", "experiments/wadi/fast/archived_v05.json")


def bundle_files(root=REPO_ROOT):
    files = set(B.bundle_file_list(root))
    for pattern in FAST_GLOBS:
        matches = [p for p in Path(root).glob(pattern) if p.is_file()]
        if not matches:
            raise FileNotFoundError(pattern)
        files.update(p.relative_to(root).as_posix() for p in matches)
    return sorted(files)


def encode_bundle(root=REPO_ROOT):
    root = Path(root)
    prov = B.verify_v05_generate_negative(root)
    files = bundle_files(root)
    manifest = {"files": [{"path": r, "sha256": hashlib.sha256((root / r).read_bytes()).hexdigest()} for r in files],
                "v05_generate_negative": prov}
    mbytes = (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tf:
            for rel in files:
                tf.add(str(root / rel), arcname=rel, recursive=False, filter=B._normalize)
            info = B._normalize(tarfile.TarInfo("BUNDLE_MANIFEST.json"))
            info.size = len(mbytes)
            tf.addfile(info, io.BytesIO(mbytes))
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest(), files


INTRO = """# CutAddPaste on WADI — fast reproduction of the Table 3 ablation

This notebook reproduces the WADI column of Table 3 in *CutAddPaste: Time Series Anomaly Detection by
Exploiting Abnormal Knowledge* (Wang et al., KDD 2024): CutAddPaste and its six ablation variants
(PointAdd, TrendAdd, Cutout, Same-CutPaste, Diff-CutPaste, SameCAP), 10 seeds each.

**Training.** The official code and configuration are used unchanged (Adam, lr 3e-4, weight decay
5e-3, `ReduceLROnPlateau` on the training loss, 50 epochs, batch size 512, FP32). The only source
patch is the trend index `1..r` of Algorithm 1 in CutAddPaste. Evaluation uses all 10,799 test windows
in time order (the test-set size in the paper's Table 2) and the paper's z-score threshold search
over [-3, 3), with the best threshold on the test labels, as in the paper.

**Model selection.** The official code keeps the epoch with the lowest loss on validation windows
drawn from the labelled test set. On WADI this choice is close to random: one sensor
(2B_AIT_002_PV) jumps by about 49,000 training standard deviations for the second half of the test
period, the network's outputs saturate there, and the validation loss (40-200) is dominated by those
windows. Depending on the selected epoch, the shifted half is either scored exactly 0 or not, which
explains most of the seed-to-seed variation. We therefore score the test windows after every epoch
and report, as the proposed rule, the **median score over epochs 41-50**, which uses no labels.
The official rule is computed on the same training runs as the control.

What still uses test labels: the oracle threshold (as in the paper) and the official control rule.
The learning-rate scheduler follows the training loss only. The proposed rule was designed after
analysing this test set, so all results here are exploratory, including seeds not used in the pilot.

**Speed.** Training data stay on the GPU, the redundant per-epoch test pass is dropped, the
600-threshold search is vectorised and preprocessing is cached. These changes are checked to be
bit-identical to the original trainer, in the same session and with the same seed, before any run.

**How to run** (Kaggle, GPU T4, Internet on, WADI dataset attached):
1. `MODE = "check"` (about 10 minutes): equivalence check, one epoch per method, runtime estimate.
2. `MODE = "pilot"`: 7 methods x seeds 2-4 (21 runs), then the acceptance checks fixed in advance.
   Download `wadi_fast_pilot.zip`.
3. `MODE = "full"`, only after a "go": attach the pilot archive as an input dataset; its 21 runs are
   verified and reused, and only the remaining 49 are trained. Do not rebuild the notebook between
   pilot and full, otherwise the runs no longer match and are retrained.
"""

SETTINGS = """MODE = "check"                     # "check" | "pilot" (21 runs + go/no-go) | "full" (70 runs)
SEEDS = list(range(2, 12))         # the paper reports 10 runs
METHODS = ["CutAddPaste", "PointAdd", "TrendAdd", "Cutout", "Same-CutPaste", "Diff-CutPaste", "SameCAP"]
"""

SETUP = """# Unpack the embedded code bundle and check its integrity.
import base64, hashlib, io, json, os, sys, tarfile, tempfile
from pathlib import Path

{safe_extract}

assert MODE in ("check", "pilot", "full"), MODE
WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
TMP = Path(tempfile.gettempdir())
PAYLOAD_DIR, WORK_DIR = TMP / "cap_wadi_fast_payload", TMP / "cap_wadi_fast_work"
OUTPUT_DIR = WORK_ROOT / ("wadi_fast_" + MODE)
LOG_DIR = OUTPUT_DIR / "logs"
for _d in (WORK_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

PAYLOAD_SHA256 = "{sha}"
PAYLOAD_B64 = (
{b64}
)
_raw = base64.b64decode(PAYLOAD_B64)
assert hashlib.sha256(_raw).hexdigest() == PAYLOAD_SHA256, "bundle checksum mismatch"
with tarfile.open(fileobj=io.BytesIO(_raw), mode="r:gz") as _tf:
    safe_extract(_tf, PAYLOAD_DIR)
for _f in json.loads((PAYLOAD_DIR / "BUNDLE_MANIFEST.json").read_text())["files"]:
    assert hashlib.sha256((PAYLOAD_DIR / _f["path"]).read_bytes()).hexdigest() == _f["sha256"], _f["path"]
for _p in (str(PAYLOAD_DIR / "experiments" / "wadi"), str(PAYLOAD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from ablation import orchestrate as O, runtime as RT, smoke_data as SD
from fast import driver as D
unknown = [m for m in METHODS if m not in D.METHODS]
assert not unknown, f"unknown methods: {unknown}"
print(f"Code bundle OK | mode={MODE} | {len(METHODS)} methods x {len(SEEDS)} seeds")
"""

DATA = """# Locate the raw WADI files, check them against the archived runs, set up the runtime and cache the data.
ARCHIVED = json.loads((PAYLOAD_DIR / "experiments" / "wadi" / "result.json").read_text())
raw_dir = SD.find_wadi_input("/kaggle/input") or SD.find_wadi_input(str(WORK_ROOT))
assert raw_dir is not None, "Attach a dataset containing WADI_14days_new.csv and WADI_attackdataLABLE.csv"
for name in (SD.RAW_TRAIN, SD.RAW_TEST):
    h = O.sha256_file(raw_dir / name)
    assert h == ARCHIVED["data_sha256"][name], f"{name}: sha256 {h} differs from the archived runs"
print("Raw WADI files verified:", raw_dir)

PY, ENV, RUNTIME = RT.bootstrap(mode="isolated", payload_dir=PAYLOAD_DIR,
                                venv_dir=str(WORK_DIR / "py38_venv"), need_cuda=True)
assert RUNTIME["v05_runtime"] and RUNTIME["cuda_available"], "expected Python 3.8 / torch 1.7.1+cu110 / merlion 1.1.1 on GPU"
O.write_json(OUTPUT_DIR / "runtime.json", RUNTIME)
DATA_ROOT, PREPROCESS = O.prepare_data(PY, ENV, PAYLOAD_DIR, raw_dir / SD.RAW_TRAIN, raw_dir / SD.RAW_TEST,
                                       WORK_DIR, LOG_DIR)
CACHE_DIR = str(WORK_DIR / "array_cache")
CACHE = D.build_cache(PY, ENV, str(PAYLOAD_DIR), DATA_ROOT, CACHE_DIR, str(LOG_DIR))
print("GPU:", RUNTIME["cuda_device"], "| arrays:", {k: v["shape"] for k, v in CACHE.items()})
"""

GATE = """# Equivalence check: original trainer vs fast trainer, same data and seed, 3 epochs.
GATE = D.equivalence_gate(PY, ENV, str(PAYLOAD_DIR), CACHE_DIR, str(OUTPUT_DIR / "equivalence.json"))
for k in ("rng_state_equal", "cuda_rng_state_equal", "train_loss_equal", "final_weights_max_abs_diff",
          "best_checkpoint_max_abs_diff", "test_scores_max_abs_diff"):
    print(f"  {k:30s} {GATE[k]}")
speedup = GATE["reference_seconds_per_epoch"] / GATE["fast_seconds_per_epoch"]
print(f"Epoch time: original {GATE['reference_seconds_per_epoch']:.2f}s, fast {GATE['fast_seconds_per_epoch']:.2f}s "
      f"(training loop alone {speedup:.2f}x; threshold search and caching add more per run)")
assert GATE["bit_identical"], "fast trainer is not bit-identical to the original on this GPU; do not start the full run"
print("Bit-identical: yes")
"""

RUN = """# Train and evaluate. "check": one epoch per method on seed 2; "pilot": seeds 2-4, full training.
check = MODE == "check"
seeds = {"check": [2], "pilot": [2, 3, 4], "full": SEEDS}[MODE]
KEY = {"bundle": PAYLOAD_SHA256, "torch": RUNTIME["torch"], "gpu": RUNTIME["cuda_device"],
       "data": PREPROCESS["processed"]}
ZIP_PATH = WORK_ROOT / f"{OUTPUT_DIR.name}.zip"

def checkpoint_outputs(final=False):
    D.summarize(str(OUTPUT_DIR), METHODS, seeds)
    return D.package(str(OUTPUT_DIR), str(ZIP_PATH), METHODS, seeds,
                     {"bundle_sha256": PAYLOAD_SHA256, "mode": MODE, "equivalence": GATE}, allow_partial=not final)

if MODE == "full":                 # reuse verified pilot runs attached under /kaggle/input
    imported, skipped = D.import_runs("/kaggle/input", str(OUTPUT_DIR), METHODS, seeds, KEY)
    print(f"Reused {len(imported)} earlier runs; skipped {len(skipped)} that do not match this bundle/GPU/data")

import time
T_START = time.time()
RESULTS = D.run_all(PY, ENV, str(PAYLOAD_DIR), CACHE_DIR, str(OUTPUT_DIR), str(WORK_DIR), METHODS, seeds, KEY,
                    epochs=1 if check else None, after_seed=checkpoint_outputs)
WALL_HOURS = (time.time() - T_START) / 3600
failed = [r for r in RESULTS if r["status"] != "done"]
assert not failed, failed
"""

REPORT = """# Results, integrity check and download archive.
notes = [f"GPU {RUNTIME['cuda_device']}; fast trainer bit-identical to the original: {GATE['bit_identical']}",
         "All 10,799 test windows in time order; validation windows are 20 % of the labelled test windows"]
if check:
    notes.insert(0, "CHECK MODE: one epoch per method, not research results")
if not check:
    notes.append("Exploratory: the proposed rule was designed after analysing this test set")
SUMMARY, MD = D.summarize(str(OUTPUT_DIR), METHODS, seeds, notes)
RUNTIME_REPORT = D.runtime_report(str(OUTPUT_DIR), METHODS, seeds)
RUNTIME_REPORT["wall_hours_this_session"] = WALL_HOURS
O.write_json(OUTPUT_DIR / "runtime_report.json", RUNTIME_REPORT)
if not check:
    ACCEPT = D.acceptance(str(OUTPUT_DIR), METHODS, seeds, GATE,
                          str(PAYLOAD_DIR / "experiments" / "wadi" / "fast" / "archived_v05.json"),
                          name="pilot_acceptance" if MODE == "pilot" else "final_acceptance")
problems = checkpoint_outputs(final=True)
print(MD)
assert not problems, problems
print(f"Integrity check passed. Archive: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)")
print("Runtime:", json.dumps(RUNTIME_REPORT, indent=1))

if not check:
    for name, ok in ACCEPT["checks"].items():
        print(("PASS  " if ok else "FAIL  ") + name)
    for k in ("delta_roc_auc", "delta_pr_auc", "cutaddpaste_delta", "paper_deviation", "detection_collapse",
              "optimization_collapse_both_rules", "saturated_fraction_mean", "official_rule_matches_archived_runs"):
        print(f"  {k}: {ACCEPT[k]}")
    verdict = "GO - train the remaining 49 runs" if MODE == "pilot" else "ACCEPTED - the proposed rule improves on the official rule"
    print("Decision:", verdict if ACCEPT["go"] else "NO-GO - keep the official rule as the reported result")

if check:
    import statistics
    runs_s = [json.load(open(p))["elapsed_seconds"] for p in OUTPUT_DIR.glob("runs/*/seed_*/run_manifest.json")]
    epoch_s = [h["seconds"] for p in OUTPUT_DIR.glob("runs/*/seed_*/history.json") for h in json.load(open(p))]
    per_run = statistics.mean(runs_s) + 49 * statistics.mean(epoch_s)
    for label, n in (("pilot", 21), ("full", len(METHODS) * len(SEEDS))):
        print(f"Projected {label} ({n} runs, 50 epochs): about {per_run * n / 3600:.1f} h on this GPU")
"""


def build_notebook_dict(root=REPO_ROOT):
    data, sha, _ = encode_bundle(root)
    setup = (SETUP.replace("{safe_extract}", B.safe_extract_source(root)).replace("{sha}", sha)
             .replace("{b64}", B._b64_lines(data)))
    cells = [
        B._md(INTRO, "intro"),
        B._md("## Settings", "settings-md"),
        B._code(SETTINGS, "settings"),
        B._md("## Setup", "setup-md"),
        B._code(setup, "setup"),
        B._code(DATA, "data"),
        B._md("## Verification", "gate-md"),
        B._code(GATE, "gate"),
        B._md("## Runs", "runs-md"),
        B._code(RUN, "runs"),
        B._md("## Results", "results-md"),
        B._code(REPORT, "results"),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True,
                       "dataSources": []},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    expected = B.notebook_bytes(build_notebook_dict(REPO_ROOT))
    target = REPO_ROOT / NOTEBOOK_REL
    if "--check" in argv:
        ok = target.is_file() and target.read_bytes() == expected
        print(("OK: " if ok else "STALE: ") + str(target))
        return 0 if ok else 1
    target.write_bytes(expected)
    print("Wrote:", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
