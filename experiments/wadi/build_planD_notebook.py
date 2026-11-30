"""Build experiments/wadi/WADI_Sensitivity_Analysis.ipynb deterministically.

Reuses the deterministic payload bundler and path-safe tar extraction helpers
from ``build_ablation_notebook.py``. Partitions the 70-run WADI sensitivity
experiment (7 configurations x seeds 2..11) into 2 balanced Kaggle T4 sessions
of 35 runs each, ordered seed-first:
  - SESSION = 1 -> seeds [2, 3, 4, 5, 6]  (35 runs)
  - SESSION = 2 -> seeds [7, 8, 9, 10, 11] (35 runs)
"""
import sys
from pathlib import Path

from experiments.wadi import build_ablation_notebook as B

NOTEBOOK_REL = "experiments/wadi/WADI_Sensitivity_Analysis.ipynb"
PLAND_NOTEBOOK_REL = NOTEBOOK_REL  # compatibility alias for test/script imports

INTRO_MD = """# WADI Sensitivity Analysis — CutAddPaste

This notebook evaluates single-factor sensitivity perturbations of the CutAddPaste anomaly
detection pipeline on the **WADI.A2_19Nov2019** benchmark under the locked reference setup
(`Python 3.8.20`, `torch==1.7.1+cu110`, `salesforce-merlion==1.1.1`, **GPU Tesla T4**, seeds `2..11`).

### Experimental Configurations
Each configuration isolates a single modeling or data-augmentation factor relative to its
corresponding baseline (50 training epochs, window size 32, step 16, 127 sensor channels):

| Method | Paired Baseline | Factor Varied | Purpose |
|---|---|---|---|
| `CAP_WeightDecay` | CutAddPaste | `weight_decay = 5e-4` (vs `5e-3`) | Assess regularization effect reported in paper Sec. 4.2 vs reference config |
| `PointAdd_WeightDecay` | PointAdd | `weight_decay = 5e-4` (vs `5e-3`) | Test whether lower weight decay prevents training loss collapse |
| `SameCutPaste_WeightDecay` | Same-CutPaste | `weight_decay = 5e-4` (vs `5e-3`) | Test whether lower weight decay prevents training loss collapse |
| `CAP_Copy` | CutAddPaste | Explicit `.copy()` on sliced source window | Isolate effect of removing in-place source mutation during trend injection |
| `SameCAP_Copy` | SameCAP | Explicit `.copy()` on sliced source window | Isolate effect of removing in-place source mutation over all 127 channels |
| `SameCutPaste_Radius16` | Same-CutPaste | Minimum patch length `16` (vs `5`) | Evaluate sensitivity to enforcing the `cut_rate=16` radius floor |
| `DiffCutPaste_Radius16` | Diff-CutPaste | Minimum patch length `16` (vs `5`) | Evaluate radius floor effect on cross-window cut-paste |

### Evaluation Protocol & Methodological Notes
- **Thresholding**: `common` (10,799 chronological test windows) and `native` (8,639 stratified test windows) RPA/PA F1 follow the paper's `ad_predict(..., threshold_determine='floating')` post-hoc z-score sweep over `[-3, 3)` in steps of `0.01`. Threshold-free `ROC-AUC` and `PR-AUC` should be computed offline from the saved score arrays.
- **Outcome Hierarchy**: `Common RPA F1` is the primary endpoint (Holm-Bonferroni adjusted across the 7 paired comparisons). Optimization collapse (`TrainLoss_ep50 >= 0.68`), detection collapse (`Common RPA F1 < 5.0%`), and composite collapse are analyzed separately as key secondary endpoints.
- **Cross-Method Contrast Caveat**: Comparing `CAP_Copy` directly against `DiffCutPaste_Radius16` reflects multiple code differences beyond trend addition (upper radius bound `31` vs `29`, NumPy vs Python RNG stream for positions, and chained sampling of previously augmented windows) and should be interpreted as an exploratory composite contrast only.
- **Session Execution & Checkpointing**: Runs execute seed-by-seed (`7` methods per seed). After each completed seed and on exit, all completed artifacts, summary tables, `MANIFEST.json`, and a downloadable ZIP archive are atomically saved.

### Quick Start
1. Run with `MODE = "smoke"` to verify the isolated runtime, GPU availability, and all 7 methods (1 epoch, synthetic fixture).
2. Set `MODE = "full"` and `SESSION = 1` (seeds `2..6`, 35 runs), then download the Session 1 ZIP archive.
3. Open a clean session with `MODE = "full"` and `SESSION = 2` (seeds `7..11`, 35 runs), then download the Session 2 ZIP archive.
"""

CONFIG_MD = """## 1. Configuration"""

CONFIG_CELL = """# Experiment configuration (edit MODE and SESSION only)
MODE = "smoke"          # "smoke" (1 epoch, synthetic check) | "full" (50 epochs, WADI)
SESSION = 1             # 1: seeds 2-6 (35 runs) | 2: seeds 7-11 (35 runs)
DATA_DIR = "/kaggle/input"
RESUME = True
"""

ENV_MD = """## 2. Environment Setup"""

ENV_TEMPLATE = """import base64, hashlib, importlib.util, io, json, sys, tempfile, tarfile
from pathlib import Path

assert MODE in ("smoke", "full"), f"Invalid MODE: {MODE!r}"
assert SESSION in (1, 2), f"Invalid SESSION: {SESSION!r}"

SMOKE = (MODE == "smoke")
SEEDS_RUN = [2] if SMOKE else ([2, 3, 4, 5, 6] if SESSION == 1 else [7, 8, 9, 10, 11])
EPOCHS_OVERRIDE = 1 if SMOKE else None
DEVICE = "cpu" if SMOKE else "cuda"
EXPECT_WINDOWS = None if SMOKE else "8639,2160,10799"
VERIFY_DATA_SHA = True
REQUIRE_V05_PREFLIGHT = True
REQUIRE_T4_GPU = True

WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
OUTPUT_DIR = WORK_ROOT / ("wadi_sensitivity_smoke" if SMOKE else f"wadi_sensitivity_s{SESSION}")
WORK_DIR = Path(tempfile.gettempdir()) / "cap_wadi_sensitivity_work"
PAYLOAD_DIR = Path(tempfile.gettempdir()) / "cap_wadi_sensitivity_payload"
LOG_DIR = OUTPUT_DIR / "logs"

{safe_extract}

PAYLOAD_SHA256 = "{sha}"
PAYLOAD_B64 = (
{b64}
)

_payload_bytes = base64.b64decode(PAYLOAD_B64)
assert hashlib.sha256(_payload_bytes).hexdigest() == PAYLOAD_SHA256, "Embedded bundle SHA-256 mismatch"
with tarfile.open(fileobj=io.BytesIO(_payload_bytes), mode="r:gz") as _tf:
    _extracted = safe_extract(_tf, PAYLOAD_DIR)

_bundle_manifest = json.loads((PAYLOAD_DIR / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
for _entry in _bundle_manifest["files"]:
    _actual = hashlib.sha256((PAYLOAD_DIR / _entry["path"]).read_bytes()).hexdigest()
    assert _actual == _entry["sha256"], f"Corrupted extracted file: {_entry['path']}"

_abl_parent = str(PAYLOAD_DIR / "experiments" / "wadi")
for _p in (_abl_parent, str(PAYLOAD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
for _m in [k for k in sys.modules if k == "ablation" or k.startswith("ablation.")]:
    del sys.modules[_m]

from ablation import orchestrate as O, runtime as RT, smoke_data as SD, studies as ST

STUDY_IDS = ST.resolve_studies("sensitivity")

def _kernel_deps_ready():
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "merlion", "sklearn", "pandas", "numpy"))

RUNTIME_MODE = ("kernel" if _kernel_deps_ready() else "isolated") if SMOKE else "isolated"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

PY, CHILD_ENV, RUNTIME_INFO = RT.bootstrap(
    mode=RUNTIME_MODE,
    payload_dir=PAYLOAD_DIR,
    venv_dir=str(WORK_DIR / "py38_v05_venv"),
    need_cuda=(DEVICE == "cuda"),
    install_kernel_merlion=False,
)
_PREFLIGHT = {
    "mode": RUNTIME_INFO.get("mode"),
    "python": (RUNTIME_INFO.get("python") or "").split()[0],
    "torch": RUNTIME_INFO.get("torch"),
    "salesforce_merlion": RUNTIME_INFO.get("salesforce-merlion"),
    "v05_runtime": bool(RUNTIME_INFO.get("v05_runtime")),
    "cuda_available": bool(RUNTIME_INFO.get("cuda_available")),
    "cuda_device": RUNTIME_INFO.get("cuda_device"),
}
_PREFLIGHT["t4_gpu"] = "T4" in (_PREFLIGHT["cuda_device"] or "")
_PREFLIGHT["ready_for_full"] = (
    _PREFLIGHT["mode"] == "isolated"
    and _PREFLIGHT["v05_runtime"]
    and _PREFLIGHT["cuda_available"]
    and (_PREFLIGHT["t4_gpu"] or not REQUIRE_T4_GPU)
)
RUNTIME_INFO["preflight"] = _PREFLIGHT
O.write_json(OUTPUT_DIR / "runtime.json", RUNTIME_INFO)

print(
    f"Mode={MODE} | Session={SESSION} | Methods={len(STUDY_IDS)} | Seeds={SEEDS_RUN} "
    f"| Total runs={len(STUDY_IDS) * len(SEEDS_RUN)} | Output={OUTPUT_DIR}"
)
print(
    f"Runtime={_PREFLIGHT['mode']} (Python {_PREFLIGHT['python']}, torch={_PREFLIGHT['torch']}, "
    f"merlion={_PREFLIGHT['salesforce_merlion']}) | GPU={_PREFLIGHT['cuda_device'] or 'CPU'} "
    f"| Full ready={_PREFLIGHT['ready_for_full']}"
)

if SMOKE:
    if not _PREFLIGHT["ready_for_full"]:
        print("Note: CUDA Tesla T4 + Internet access are required before switching MODE = 'full'.")
else:
    if REQUIRE_V05_PREFLIGHT:
        assert _PREFLIGHT["mode"] == "isolated" and _PREFLIGHT["v05_runtime"], (
            f"Isolated reference runtime mismatch: {_PREFLIGHT}"
        )
    assert _PREFLIGHT["cuda_available"], f"CUDA GPU required for full runs: {_PREFLIGHT}"
    if REQUIRE_T4_GPU:
        assert _PREFLIGHT["t4_gpu"], (
            f"Expected Tesla T4 GPU for reference comparability, got {_PREFLIGHT['cuda_device']!r}."
        )
"""

DATA_MD = """## 3. Data Preparation"""

DATA_CELL = """REFERENCE_JSON = PAYLOAD_DIR / "experiments" / "wadi" / "result.json"
V05_REF = json.loads(REFERENCE_JSON.read_text(encoding="utf-8"))

if SMOKE:
    _smoke = SD.write_smoke_wadi(WORK_DIR / "smoke_raw_wadi")
    NORMAL_CSV, ATTACK_CSV = Path(_smoke[SD.RAW_TRAIN]), Path(_smoke[SD.RAW_TEST])
    DATA_CHECK = {"synthetic": True}
    print("Generated synthetic WADI smoke fixture.")
else:
    _raw_dir = SD.find_wadi_input(DATA_DIR) or SD.find_wadi_input("/kaggle/input")
    assert _raw_dir is not None, (
        f"Could not locate {SD.RAW_TRAIN} and {SD.RAW_TEST} under {DATA_DIR} or /kaggle/input."
    )
    NORMAL_CSV = _raw_dir / SD.RAW_TRAIN
    ATTACK_CSV = _raw_dir / SD.RAW_TEST
    DATA_CHECK = {}
    for _name, _path in ((SD.RAW_TRAIN, NORMAL_CSV), (SD.RAW_TEST, ATTACK_CSV)):
        _h = O.sha256_file(_path)
        _ok = (_h == V05_REF["data_sha256"][_name])
        DATA_CHECK[_name] = {"path": str(_path), "sha256": _h, "matches_v05": _ok}
        print(f"Verified {_name}: SHA-256 matches reference = {_ok}")
    if VERIFY_DATA_SHA:
        assert all(v["matches_v05"] for v in DATA_CHECK.values()), (
            "WADI CSV SHA-256 differs from reference result.json."
        )

DATA_ROOT, PRE_STAMP = O.prepare_data(
    PY, CHILD_ENV, PAYLOAD_DIR, NORMAL_CSV, ATTACK_CSV, WORK_DIR, LOG_DIR
)
print("Preprocessed WADI dataset ready.")
"""

RUN_MD = """## 4. Experiments"""

RUN_CELL = """RUN_KEY_EXTRA = {
    "experiment": "wadi_sensitivity",
    "session": SESSION,
    "order": "seed_first",
    "payload_sha256": PAYLOAD_SHA256,
    "runtime_mode": RUNTIME_INFO["mode"],
    "gpu_name": RUNTIME_INFO.get("cuda_device"),
    "torch": RUNTIME_INFO["torch"],
    "processed_data": PRE_STAMP["processed"],
}
NOTES = [
    f"Session {SESSION} (seeds={SEEDS_RUN}, seed-first execution); stored separately from historical 70-run baseline.",
    "common = best validation-loss checkpoint on all 10,799 chronological test windows; native = Trainer output on 8,639 stratified test windows.",
    "Oracle threshold evaluation: ad_predict(..., 'floating') sweeps test z-score in [-3, 3) step 0.01; supplement offline with threshold-free ROC-AUC and PR-AUC.",
    "Primary outcome: Common RPA F1 (Holm-Bonferroni across 7 baseline comparisons); optimization, detection, and composite collapse rates tested separately.",
    "CAP_Copy vs DiffCutPaste_Radius16 is an exploratory composite contrast (differs in trend addition, radius ceiling [16,31] vs [16,29], position RNG stream, and trend-chained donors).",
    f"Runtime: {RUNTIME_INFO['mode']} (v05_runtime={RUNTIME_INFO['v05_runtime']}, gpu={RUNTIME_INFO.get('cuda_device') or 'CPU'})",
]
if SMOKE:
    NOTES.insert(0, "Smoke test output on synthetic data (1 epoch, CPU) — not research results.")

ZIP_PATH = WORK_ROOT / (OUTPUT_DIR.name + "_results.zip")

def _checkpoint_session_artifacts(tag="checkpoint"):
    summary = O.summarize(
        OUTPUT_DIR, STUDY_IDS, SEEDS_RUN,
        reference_json=str(REFERENCE_JSON),
        notes=NOTES,
        title="# WADI Sensitivity Analysis Summary",
        use_display_name=True,
    )
    O.write_json(OUTPUT_DIR / "notebook_settings.json", {
        "EXPERIMENT": "wadi_sensitivity",
        "SESSION": SESSION,
        "MODE": MODE,
        "ORDER": "seed_first",
        "STUDIES": STUDY_IDS,
        "SEEDS": SEEDS_RUN,
        "DEVICE": DEVICE,
        "EPOCHS_OVERRIDE": EPOCHS_OVERRIDE,
        "RUNTIME_MODE": RUNTIME_MODE,
        "PAYLOAD_SHA256": PAYLOAD_SHA256,
        "DATA_CHECK": DATA_CHECK,
        "PREPROCESS": PRE_STAMP,
        "PREFLIGHT": RUNTIME_INFO.get("preflight"),
    })
    O.write_manifest(OUTPUT_DIR, extra={
        "experiment": "wadi_sensitivity",
        "session": SESSION,
        "order": "seed_first",
        "payload_sha256": PAYLOAD_SHA256,
        "mode": MODE,
        "studies": STUDY_IDS,
        "seeds": SEEDS_RUN,
        "status": summary["status"],
    })
    zipped = O.make_zip(OUTPUT_DIR, ZIP_PATH)
    n_done = sum(len(v["seeds_completed"]) for v in summary["aggregate"].values())
    n_total = len(STUDY_IDS) * len(SEEDS_RUN)
    print(f"[{tag}] Saved {ZIP_PATH.name} ({n_done}/{n_total} runs, {len(zipped)} files, status={summary['status']})", flush=True)
    return summary, zipped

def _on_step_done(step, total, item, all_results):
    if step % len(STUDY_IDS) == 0:
        _checkpoint_session_artifacts(tag=f"seed-ckpt {step}/{total}")

RESULTS = []
try:
    RESULTS = O.run_all(
        PY, CHILD_ENV, PAYLOAD_DIR, DATA_ROOT, WORK_DIR, OUTPUT_DIR,
        STUDY_IDS, SEEDS_RUN,
        device=DEVICE,
        epochs=EPOCHS_OVERRIDE,
        expect_windows=EXPECT_WINDOWS,
        resume=RESUME,
        run_key_extra=RUN_KEY_EXTRA,
        order="seed_first",
        on_step_done=_on_step_done,
        concise=True,
    )
finally:
    SUMMARY, _zipped = _checkpoint_session_artifacts(tag="finally")

_n_done = sum(1 for r in RESULTS if r["status"] == "done")
_failed = [(r["study"], r["seed"]) for r in RESULTS if r["status"] != "done"]
print(f"Session {SESSION} completed: {_n_done}/{len(RESULTS)} | Failed: {len(_failed)}")
"""

RESULTS_MD = """## 5. Results"""

SUMMARY_CELL = """SUMMARY, _zipped = _checkpoint_session_artifacts(tag="final")
print((OUTPUT_DIR / "results_summary.md").read_text(encoding="utf-8"))

_partial_problems = O.verify_manifest(OUTPUT_DIR, STUDY_IDS, SEEDS_RUN, allow_partial=True)
assert not _partial_problems, f"Artifact/hash corruption detected: {_partial_problems}"

MANIFEST_PROBLEMS = O.verify_manifest(OUTPUT_DIR, STUDY_IDS, SEEDS_RUN, allow_partial=False)
print(f"Archive saved: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.2f} MB, {len(_zipped)} files)")

assert not MANIFEST_PROBLEMS, f"Manifest incomplete or invalid: {MANIFEST_PROBLEMS}"
assert all(r["status"] == "done" for r in RESULTS), f"Some runs failed: {_failed}"
if SMOKE:
    assert SUMMARY["status"] == "complete" and len(STUDY_IDS) == 7
    print("Smoke test passed (7/7 methods completed). Set MODE = 'full' for production runs.")
else:
    print(f"Session {SESSION} completed and verified (status={SUMMARY['status']}).")
"""


def build_notebook_dict(root=B.REPO_ROOT):
    data, sha, _ = B._encode_embedded_bundle(root)
    env_code = (
        ENV_TEMPLATE
        .replace("{safe_extract}", B.safe_extract_source(root))
        .replace("{sha}", sha)
        .replace("{b64}", B._b64_lines(data))
    )
    cells = [
        B._md(INTRO_MD, "wadi-sens-00"),
        B._md(CONFIG_MD, "wadi-sens-01-h"),
        B._code(CONFIG_CELL, "wadi-sens-01"),
        B._md(ENV_MD, "wadi-sens-02-h"),
        B._code(env_code, "wadi-sens-02"),
        B._md(DATA_MD, "wadi-sens-03-h"),
        B._code(DATA_CELL, "wadi-sens-03"),
        B._md(RUN_MD, "wadi-sens-04-h"),
        B._code(RUN_CELL, "wadi-sens-04"),
        B._md(RESULTS_MD, "wadi-sens-05-h"),
        B._code(SUMMARY_CELL, "wadi-sens-05"),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {
                "accelerator": "nvidiaTeslaT4",
                "isGpuEnabled": True,
                "isInternetEnabled": True,
                "dataSources": [],
            },
            "wadi_ablation": {"protocol": "CutAddPaste-WADI-Sensitivity", "payload_sha256": sha},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


build_pland_notebook_dict = build_notebook_dict


def write_pland_notebook(root=B.REPO_ROOT, path=None):
    target = Path(path) if path else Path(root) / NOTEBOOK_REL
    target.write_bytes(B.notebook_bytes(build_notebook_dict(root)))
    return target


write_notebook = write_pland_notebook


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    expected = B.notebook_bytes(build_notebook_dict(B.REPO_ROOT))
    target = B.REPO_ROOT / NOTEBOOK_REL
    if "--check" in argv:
        if not target.is_file() or target.read_bytes() != expected:
            print("STALE:", target)
            return 1
        print("OK:", target)
        return 0
    target.write_bytes(expected)
    print("Wrote:", target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
