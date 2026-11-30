"""Build experiments/wadi/WADI_Final.ipynb deterministically.

Final WADI reproduction of Table 3: CutAddPaste + 6 ablation variants, seeds 0-9, with
* the authors' code as of the paper era (WADI training path identical in 83acbf8 .. e5b5f20; the bundled
  ``generate_negative.py`` must equal the authors' file, no V05 patch),
* the authors' paper-era environment (requirements.txt at 83acbf8: torch 1.10.2, numpy 1.22.1,
  pandas 1.1.4, scikit-learn 1.0.2, scipy 1.7.3, merlion 1.1.1),
* the paper-era evaluation (all 10,799 test windows in time order),
* the fast trainer (bit-identical gate), spread over all visible GPUs (Kaggle "GPU T4 x2").

    python -m experiments.wadi.build_final_notebook          # write
    python -m experiments.wadi.build_final_notebook --check  # verify the notebook is current
"""
import sys

from experiments.wadi import build_ablation_notebook as B
from experiments.wadi import build_author_cap_notebook as AU
from experiments.wadi import build_fast_notebook as F

NOTEBOOK_REL = "experiments/wadi/WADI_Final.ipynb"

INTRO = """# CutAddPaste on WADI: final Table 3 reproduction (paper-era code and environment)

CutAddPaste and its six ablation variants (PointAdd, TrendAdd, Cutout, Same-CutPaste, Diff-CutPaste,
SameCAP), **seeds 0-9**, 70 runs.

**Code.** The authors' code. On the WADI path it is identical from commit `83acbf8` (first runnable WADI
config, Oct 2024) to `e5b5f20`, except the evaluation split changed in `92fff09`. The bundled
`generate_negative.py` is checked against the authors' file (trend index `0..r-1`, no team patch).

**Environment.** The authors' `requirements.txt` of the paper era (`83acbf8`): torch 1.10.2 (cu113),
numpy 1.22.1, pandas 1.1.4, scikit-learn 1.0.2, scipy 1.7.3, salesforce-merlion 1.1.1, Python 3.8.

**Protocol.** Official `WADI_Configs.py` (window 32 / stride 16, Adam lr 3e-4, weight decay 5e-3,
50 epochs, batch 512); checkpoint with the lowest validation loss; evaluation on all 10,799 test
windows in time order (as in the authors' code before `92fff09` and Table 2 of the paper); z-score
threshold search over [-3, 3).

**Speed.** Fast trainer (verified bit-identical to the original trainer in this session before any
run). Runs are spread over every visible GPU: with Kaggle **GPU T4 x2** the 70 runs take about half the
time of one GPU.

**How to run** (Kaggle, accelerator **GPU T4 x2**, Internet on, WADI dataset attached): keep
`MODE = "run"`, run all cells, download `wadi_final.zip`. `MODE = "check"` runs one epoch on seed 0
for every method.
"""

SETTINGS = """MODE = "run"                       # "run" (70 runs) | "check" (1 epoch, seed 0, 7 methods)
SEEDS = list(range(10))
METHODS = ["CutAddPaste", "PointAdd", "TrendAdd", "Cutout", "Same-CutPaste", "Diff-CutPaste", "SameCAP"]
"""

GENERATOR_CHECK = """# The bundled generator must be the authors' file.
AUTHOR = json.loads((PAYLOAD_DIR / "BUNDLE_MANIFEST.json").read_text())["author_generate_negative"]
_gn = (PAYLOAD_DIR / "dataloader" / "generate_negative.py").read_bytes().replace(b"\\r\\n", b"\\n")
assert hashlib.sha256(_gn).hexdigest() == "%(sha)s", "generate_negative.py is not the authors' version"
assert AUTHOR["commit"] == "%(commit)s"
print("Generator: authors' code, commit", AUTHOR["commit"])
""" % {"sha": AU.AUTHOR_GENERATE_NEGATIVE_LF_SHA256, "commit": AU.AUTHOR_COMMIT}

# Arrays of the earlier runs (torch 1.7.1 / pandas 1.5.3 environment), to report whether preprocessing
# under the paper-era pandas gives the same data.
EARLIER_CACHE = {
    "train_data": "6ab048f42040a6ad0d72a103bcdeff80c0107eae364524f27747753bac1ef102",
    "test_data": "554f14659e018ae47b9b56def5e58966dabbbf2810d238b3b0ee97d03d745e90",
    "train_labels": "8e1885a9576a477404b679048632a8d227d9628db5b3240630e9fc1f6b05726b",
    "test_labels": "f248b3006883d969b037555b542df4e132fefe4f3effdcc5b07a00c124a762df",
}

DATA_EXTRA = """
SAME_ARRAYS_AS_EARLIER_RUNS = {k: CACHE[k]["sha256"] == v for k, v in %r.items()}
print("Preprocessed arrays identical to the earlier (torch 1.7.1 / pandas 1.5.3) runs:", SAME_ARRAYS_AS_EARLIER_RUNS)
""" % (EARLIER_CACHE,)

RUN = """# Train and evaluate, one worker thread per GPU (each run is its own process pinned to one GPU).
import subprocess, threading, time
check = MODE == "check"
seeds = [SEEDS[0]] if check else SEEDS
KEY = {"bundle": PAYLOAD_SHA256, "torch": RUNTIME["torch"], "gpu": RUNTIME["cuda_device"],
       "data": PREPROCESS["processed"], "generator": "author-" + AUTHOR["commit"], "env": "paper-era"}
ZIP_PATH = WORK_ROOT / f"{OUTPUT_DIR.name}.zip"

N_GPU = len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines()
             if l.startswith("GPU ")]) or 1
# Seeds interleaved across GPUs; every (method, seed) run is independent and deterministic per process.
shards = [seeds[g::N_GPU] for g in range(N_GPU)]
shards = [s for s in shards if s]
print(f"{N_GPU} GPU(s): seed shards {shards}")
RESULTS, errors = [], []

def worker(gpu, shard):
    env = dict(ENV, CUDA_VISIBLE_DEVICES=str(gpu))
    try:
        RESULTS.extend(D.run_all(PY, env, str(PAYLOAD_DIR), CACHE_DIR, str(OUTPUT_DIR), str(WORK_DIR),
                                 METHODS, shard, KEY, epochs=1 if check else None))
    except Exception as exc:          # surfaced after join
        errors.append((gpu, repr(exc)))

T_START = time.time()
threads = [threading.Thread(target=worker, args=(g, s)) for g, s in enumerate(shards)]
for t in threads:
    t.start()
for t in threads:
    t.join()
WALL_HOURS = (time.time() - T_START) / 3600
assert not errors, errors
failed = [r for r in RESULTS if r["status"] != "done"]
assert not failed and len(RESULTS) == len(METHODS) * len(seeds), (failed, len(RESULTS))
print(f"All {len(RESULTS)} runs done in {WALL_HOURS:.2f} h")
"""

REPORT = """# Summary vs the paper (RPA, PA, point-wise, affiliation F1) and archive.
import csv, math, statistics
notes = [f"GPU {RUNTIME['cuda_device']} x{N_GPU}; fast trainer bit-identical to the original: {GATE['bit_identical']}",
         f"Paper-era environment: torch {RUNTIME['torch']}, merlion {RUNTIME['salesforce-merlion']}",
         f"Generator: authors' dataloader/generate_negative.py (commit {AUTHOR['commit']})",
         f"Preprocessed arrays identical to earlier runs: {all(SAME_ARRAYS_AS_EARLIER_RUNS.values())}",
         "Official checkpoint rule (lowest validation loss); all 10,799 test windows in time order"]
if check:
    notes.insert(0, "CHECK MODE: one epoch on seed 0, not research results")
D.summarize(str(OUTPUT_DIR), METHODS, seeds, notes, rules=[D.CONTROL_RULE])
RUNTIME_REPORT = D.runtime_report(str(OUTPUT_DIR), METHODS, seeds)
RUNTIME_REPORT.update(wall_hours_this_session=WALL_HOURS, gpus=N_GPU)
O.write_json(OUTPUT_DIR / "runtime_report.json", RUNTIME_REPORT)

def ms(v):
    return (statistics.mean(v), statistics.stdev(v)) if len(v) > 1 else (v[0], float("nan"))

rows = []
for method in METHODS:
    study = D.METHODS[method]
    for s in seeds:
        m = json.load(open(O.run_dir_for(str(OUTPUT_DIR), study, s) + "/metrics.json"))
        c = m["common"]
        rows.append({"method": method, "seed": s, "best_epoch": m["best_epoch"], "rpa_f1": c["rpa_f1"],
                     "pa_f1": c["pa_f1"], "pw_f1": c["pw_f1"], "aff_f1": c["aff_f1"], "roc_auc": c["roc_auc"],
                     "native_rpa_f1": m["native"]["rpa_f1"], "native_pa_f1": m["native"]["pa_f1"],
                     "final_train_loss": m["final_train_loss"]})
with open(OUTPUT_DIR / "final_per_run.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

lines = [f"# WADI Table 3, paper-era code and environment, seeds {seeds}", "",
         "F1 in %, mean ± std (ddof=1). Paper: RPA/PA from Table 3 (10 runs).", "",
         "| Method | RPA F1 | Paper | t | PA F1 | Paper | t | PW F1 | Aff F1 | ROC-AUC |", "|---|---|---|---|---|---|---|---|---|---|"]
for method in METHODS:
    r = [x for x in rows if x["method"] == method]
    p = D.PAPER_TABLE3_WADI[method]
    def welch(v, pm, ps):
        m, s = ms(v)
        return (m - pm) / math.sqrt(s ** 2 / len(v) + ps ** 2 / 10) if len(v) > 1 else float("nan")
    rpa, pa = [x["rpa_f1"] for x in r], [x["pa_f1"] for x in r]
    lines.append("| %s | %.2f ± %.2f | %.2f ± %.2f | %+.2f | %.2f ± %.2f | %.2f ± %.2f | %+.2f | %.2f | %.2f | %.3f |" % (
        method, *ms(rpa), p[0], p[1], welch(rpa, p[0], p[1]), *ms(pa), p[2], p[3], welch(pa, p[2], p[3]),
        ms([x["pw_f1"] for x in r])[0], ms([x["aff_f1"] for x in r if x["aff_f1"] is not None] or [float("nan")])[0],
        ms([x["roc_auc"] for x in r])[0]))
lines += [""] + ["- " + n for n in notes]
FINAL_MD = "\\n".join(lines) + "\\n"
(OUTPUT_DIR / "final_summary.md").write_text(FINAL_MD, encoding="utf-8")

problems = D.package(str(OUTPUT_DIR), str(ZIP_PATH), METHODS, seeds,
                     {"bundle_sha256": PAYLOAD_SHA256, "mode": MODE, "equivalence": GATE, "generator": AUTHOR,
                      "environment": "paper-era", "preprocessed_same_as_earlier": SAME_ARRAYS_AS_EARLIER_RUNS})
print(FINAL_MD)
assert not problems, problems
print(f"Integrity check passed. Archive: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)")
print("Runtime:", json.dumps(RUNTIME_REPORT, indent=1))
"""


def build_notebook_dict(root=F.REPO_ROOT):
    data, sha, _ = AU.encode_bundle(root)
    setup = (F.SETUP.replace('assert MODE in ("check", "pilot", "full"), MODE', 'assert MODE in ("check", "run"), MODE')
             .replace('OUTPUT_DIR = WORK_ROOT / ("wadi_fast_" + MODE)',
                      'OUTPUT_DIR = WORK_ROOT / ("wadi_final" if MODE == "run" else "wadi_final_check")')
             .replace("{safe_extract}", B.safe_extract_source(root)).replace("{sha}", sha)
             .replace("{b64}", B._b64_lines(data)))
    assert 'assert MODE in ("check", "run")' in setup and "wadi_final" in setup
    old_boot = ('PY, ENV, RUNTIME = RT.bootstrap(mode="isolated", payload_dir=PAYLOAD_DIR,\n'
                '                                venv_dir=str(WORK_DIR / "py38_venv"), need_cuda=True)\n'
                'assert RUNTIME["v05_runtime"] and RUNTIME["cuda_available"], '
                '"expected Python 3.8 / torch 1.7.1+cu110 / merlion 1.1.1 on GPU"')
    new_boot = ('PY, ENV, RUNTIME = RT.bootstrap(mode="isolated", payload_dir=PAYLOAD_DIR,\n'
                '                                venv_dir=str(WORK_DIR / "py38_paper_venv"), need_cuda=True,\n'
                '                                packages=RT.PAPER_PACKAGES)\n'
                'assert RUNTIME["paper_runtime"] and RUNTIME["cuda_available"], '
                '"expected Python 3.8 / torch " + RT.PAPER_TORCH + " / merlion 1.1.1 on GPU"')
    assert F.DATA.count(old_boot) == 1
    data_cell = F.DATA.replace(old_boot, new_boot) + DATA_EXTRA
    cells = [
        B._md(INTRO, "intro"),
        B._md("## Settings", "settings-md"),
        B._code(SETTINGS, "settings"),
        B._md("## Setup", "setup-md"),
        B._code(setup, "setup"),
        B._code(GENERATOR_CHECK, "generator"),
        B._code(data_cell, "data"),
        B._md("## Verification", "gate-md"),
        B._code(F.GATE, "gate"),
        B._md("## Runs", "runs-md"),
        B._code(RUN, "runs"),
        B._md("## Results", "results-md"),
        B._code(REPORT, "results"),
    ]
    meta = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True,
                   "dataSources": []},
    }
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    expected = B.notebook_bytes(build_notebook_dict(F.REPO_ROOT))
    target = F.REPO_ROOT / NOTEBOOK_REL
    if "--check" in argv:
        ok = target.is_file() and target.read_bytes() == expected
        print(("OK: " if ok else "STALE: ") + str(target))
        return 0 if ok else 1
    target.write_bytes(expected)
    print("Wrote:", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
