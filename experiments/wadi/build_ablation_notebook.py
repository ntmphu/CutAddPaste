"""Build experiments/wadi/WADI_ablation_kaggle.ipynb deterministically.

Packs the required CutAddPaste repository sources, ``experiments/wadi/result.json``,
and the ``experiments/wadi/ablation/`` runner package into a normalized,
deterministic ``.tar.gz`` bundle embedded as base64 inside the notebook.

Usage:
    python -m experiments.wadi.build_ablation_notebook
    python -m experiments.wadi.build_ablation_notebook --check
    python -m unittest experiments.wadi.regen_notebook
"""
import base64
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_REL = "experiments/wadi/WADI_ablation_kaggle.ipynb"
ABLATION_DIR_REL = "experiments/wadi/ablation"

BUNDLE_GLOBS = (
    "dataloader/__init__.py",
    "dataloader/augmentations.py",
    "dataloader/data_preprocessing.py",
    "dataloader/dataset.py",
    "dataloader/generate_negative.py",
    "models/__init__.py",
    "models/anomaly_predict.py",
    "models/reasonable_metric.py",
    "models/CutAddPaste/__init__.py",
    "models/CutAddPaste/network/__init__.py",
    "models/CutAddPaste/network/model.py",
    "models/CutAddPaste/trainer/__init__.py",
    "models/CutAddPaste/trainer/early_stopping.py",
    "models/CutAddPaste/trainer/trainer.py",
    "utils/__init__.py",
    "utils/ad_utils.py",
    "utils/utils.py",
    "affiliation/*.py",
    "conf/cut_add_paste/WADI_Configs.py",
    "ts_datasets/__init__.py",
    "ts_datasets/ts_datasets/__init__.py",
    "ts_datasets/ts_datasets/base.py",
    "ts_datasets/ts_datasets/anomaly/*.py",
    "experiments/wadi/result.json",
    ABLATION_DIR_REL + "/__init__.py",
    ABLATION_DIR_REL + "/plan_d.py",
    ABLATION_DIR_REL + "/studies.py",
    ABLATION_DIR_REL + "/runtime.py",
    ABLATION_DIR_REL + "/run_one.py",
    ABLATION_DIR_REL + "/orchestrate.py",
    ABLATION_DIR_REL + "/smoke_data.py",
    ABLATION_DIR_REL + "/safe_extract.py",
)


def bundle_file_list(root=REPO_ROOT):
    root = Path(root)
    rels = set()
    for pattern in BUNDLE_GLOBS:
        matches = [p for p in root.glob(pattern) if p.is_file()]
        if not matches:
            raise FileNotFoundError("bundle pattern matched nothing: %s" % pattern)
        rels.update(p.relative_to(root).as_posix() for p in matches)
    return sorted(rels)


def _normalize(tarinfo):
    tarinfo.mtime = 0
    tarinfo.uid = 0
    tarinfo.gid = 0
    tarinfo.uname = ""
    tarinfo.gname = ""
    if tarinfo.isfile():
        tarinfo.mode = 0o644
    elif tarinfo.isdir():
        tarinfo.mode = 0o755
    return tarinfo


def verify_v05_generate_negative(root=REPO_ROOT):
    """Ensure ``dataloader/generate_negative.py`` matches V05 provenance in ``result.json``."""
    root = Path(root)
    ref = json.loads((root / "experiments" / "wadi" / "result.json").read_text(encoding="utf-8"))
    expected = ref["patched_file_sha256"]
    raw = (root / "dataloader" / "generate_negative.py").read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    crlf_sha = hashlib.sha256(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
    lf_sha = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if expected not in (raw_sha, crlf_sha):
        raise AssertionError(
            "dataloader/generate_negative.py does not match V05 patched_file_sha256 %s "
            "(got raw=%s, crlf=%s)" % (expected, raw_sha, crlf_sha)
        )
    return {"raw_sha256": raw_sha, "lf_sha256": lf_sha, "expected_v05_sha256": expected}


V05_SKIP_REASON = ("dataloader/generate_negative.py is the authors' file, not the V05 patch; check out "
                   "6743e6b -- dataloader/generate_negative.py to run the V05 notebook checks")


def is_v05_generator(root=REPO_ROOT):
    """True when the checked-out generator is the V05 patch (needed only by the V05-era notebooks)."""
    try:
        verify_v05_generate_negative(root)
        return True
    except AssertionError:
        return False


def _encode_embedded_bundle(root=REPO_ROOT):
    """Return ``(tar_gz_bytes, sha256_hex, files)`` deterministically."""
    root = Path(root)
    prov = verify_v05_generate_negative(root)
    files = bundle_file_list(root)
    manifest_files = []
    for rel in files:
        data = (root / rel).read_bytes()
        manifest_files.append({"path": rel, "sha256": hashlib.sha256(data).hexdigest()})
    manifest_obj = {
        "files": manifest_files,
        "v05_generate_negative": prov,
    }
    manifest_bytes = (json.dumps(manifest_obj, indent=1, sort_keys=True) + "\n").encode("utf-8")

    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, filename="") as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tf:
            for rel in files:
                tf.add(str(root / rel), arcname=rel, recursive=False, filter=_normalize)
            info = _normalize(tarfile.TarInfo("BUNDLE_MANIFEST.json"))
            info.size = len(manifest_bytes)
            tf.addfile(info, io.BytesIO(manifest_bytes))
    data = buf.getvalue()
    return data, hashlib.sha256(data).hexdigest(), files


def _lines(text):
    text = text.replace("\r\n", "\n")
    lines = text.split("\n")
    out = [ln + "\n" for ln in lines[:-1]]
    if lines[-1]:
        out.append(lines[-1])
    return out


def _md(text, cid):
    return {"cell_type": "markdown", "id": cid, "metadata": {}, "source": _lines(text)}


def _code(text, cid):
    return {
        "cell_type": "code",
        "id": cid,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


INTRO_MD = """# WADI Ablation Study — CutAddPaste V05 Protocol

Self-contained Kaggle notebook for running the 7-study ablation on **WADI.A2_19Nov2019**
(CutAddPaste, KDD 2024 §4.4 / Table 3) under the locked **V05 protocol**
(`conf/cut_add_paste/WADI_Configs.py` at `6743e6b`).

**Only the negative-sample generator changes between studies.** Model architecture,
windowing, train/val/test split, seeding, 50 epochs, Adam hyperparameters, oracle
threshold sweep (`threshold_determine='floating'`), and evaluation metrics are shared.

| # | Study ID | Paper Name (§4.4, Table 3) | Function in `dataloader/generate_negative.py` |
|---|---|---|---|
| 0 | `s0_cap_v05` | CutAddPaste (V05) | `cut_add_paste_outlier(train_x, configs)` — WADI 1-based trend `1..radius`, per-channel slope, `dim=15`, `cut_rate=16` |
| 1 | `s1_pointadd` | PointAdd | `point_outliers(train_x, configs)` |
| 2 | `s2_trendadd` | TrendAdd | `collective_trend_outliers(train_x, configs)` — **0-based** trend (no V05 1-based patch) |
| 3 | `s3_cutout` | Cutout | `cut_outliers(train_x)` |
| 4 | `s4_same_cutpaste` | Same-CutPaste | `cut_paste_outliers_same(train_x)` |
| 5 | `s5_diff_cutpaste` | Diff-CutPaste | `cut_paste_outliers_other(train_x)` |
| 6 | `s6_samecap` | SameCAP | `cut_paste_outliers_same_trend(train_x, configs)` — single slope tiled over all 127 channels |

`collective_seasonal_outliers` is excluded (not a Table 3 variant; writes channel 0 only).

### Locked V05 Protocol & Notes
- **Config**: `input_channels=127`, `window_size=32`, `time_step=16`, `kernel_size=4`, `final_out_channels=32`,
  `features_len=6`, `dropout=0.45`, `num_epoch=50`, `batch_size=512`, `lr=3e-4`, `betas=(0.9, 0.99)`,
  `weight_decay=5e-3`, `trend_rate=0.1`, `rate=1`, `dim=15`, `cut_rate=16`, `detect_nu=0.001`,
  `threshold_determine='floating'`. Seeds `2..11`.
- **Split**: `10,799` total test windows -> `8,639` native test / `2,160` validation (80/20 stratified random split).
- **Metrics**:
  - `common`: best val-loss checkpoint re-scored on all `10,799` chronological test windows (`ad_predict(..., 'floating')`).
  - `native`: `Trainer` output on the `8,639` stratified test windows.
  - Per-run `native_rescore_max_abs_diff` verifies checkpoint inference matches `Trainer` scores.
- **In-place view behavior**: `s0_cap_v05` and `s6_samecap` mutate `cut_data` (a view of `train_origin[cut_random]`)
  in place as in the original repository code (reproduced, not altered; positives in `train_x` are separate).
- **Kaggle Setup**:
  1. Settings: **Accelerator = GPU T4**, **Internet = On** (needed to install the isolated Python 3.8.20 + `torch==1.7.1+cu110` + `salesforce-merlion==1.1.1` V05 runtime via `uv`).
  2. Add Input: Kaggle dataset containing `WADI_14days_new.csv` and `WADI_attackdataLABLE.csv`.
  3. Click **Run All**. Use `STUDIES` / `SEEDS` to split the 70 runs across sessions if desired (`RESUME = True` skips completed runs).
  4. Set `MODE = "smoke"` for a quick synthetic-data check (1 epoch, seed 2, CPU). On Kaggle (where `merlion`
     is not preinstalled in the kernel), keep `RUNTIME = "isolated"` and **Internet = On** so the smoke test
     also validates the Python 3.8.20 V05 runtime.
"""

CONFIG_CELL = """# ---- 1. Configuration ----------------------------------------------------
import os
import tempfile
from pathlib import Path

MODE = "full"                           # "full" (V05 protocol) | "smoke" (synthetic fixture, 1 epoch, CPU)
STUDIES = "all"                         # "all" or subset e.g. ["s0_cap_v05", "s1_pointadd"] or [0, 1]
SEEDS = list(range(2, 12))              # V05 seeds 2..11
WADI_INPUT_DIR = "/kaggle/input"        # searched recursively for WADI_14days_new.csv & WADI_attackdataLABLE.csv

WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
OUTPUT_DIR = WORK_ROOT / ("wadi_ablation_smoke" if MODE == "smoke" else "wadi_ablation")
WORK_DIR = Path(tempfile.gettempdir()) / "cap_wadi_ablation_work"
PAYLOAD_DIR = Path(tempfile.gettempdir()) / "cap_wadi_ablation_payload"

RUNTIME = "isolated"                    # "isolated" (Python 3.8.20 + torch 1.7.1+cu110 + merlion 1.1.1) | "kernel"
RESUME = True                           # skip runs with matching run_key.json and DONE marker
VERIFY_DATA_SHA = True                  # verify raw CSV sha256 matches experiments/wadi/result.json

SMOKE_SEEDS = [2]
SMOKE_EPOCHS = 1
"""

EXTRACT_TEMPLATE = """# ---- 2. Extract and verify embedded payload ------------------------------
import base64, hashlib, importlib.util, io, json, sys, tarfile

{safe_extract}

PAYLOAD_SHA256 = "{sha}"
PAYLOAD_B64 = (
{b64}
)

_payload_bytes = base64.b64decode(PAYLOAD_B64)
assert hashlib.sha256(_payload_bytes).hexdigest() == PAYLOAD_SHA256, "payload sha256 mismatch"
with tarfile.open(fileobj=io.BytesIO(_payload_bytes), mode="r:gz") as _tf:
    _extracted = safe_extract(_tf, PAYLOAD_DIR)

_bundle_manifest = json.loads((PAYLOAD_DIR / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
for _entry in _bundle_manifest["files"]:
    _actual = hashlib.sha256((PAYLOAD_DIR / _entry["path"]).read_bytes()).hexdigest()
    assert _actual == _entry["sha256"], f"corrupted extracted file: {_entry['path']}"

_abl_parent = str(PAYLOAD_DIR / "experiments" / "wadi")
for _p in (_abl_parent, str(PAYLOAD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
for _m in [k for k in sys.modules if k == "ablation" or k.startswith("ablation.")]:
    del sys.modules[_m]

from ablation import orchestrate as O, runtime as RT, smoke_data as SD, studies as ST

def _kernel_deps_ready():
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "merlion", "sklearn", "pandas", "numpy"))

assert MODE in ("full", "smoke"), f"Invalid MODE: {MODE!r}"
SMOKE = (MODE == "smoke")
STUDY_IDS = ST.resolve_studies(STUDIES)
if SMOKE:
    SEEDS_RUN = list(SMOKE_SEEDS)
    DEVICE = "cpu"
    EPOCHS_OVERRIDE = SMOKE_EPOCHS
    EXPECT_WINDOWS = None
    RUNTIME_MODE = "kernel" if (RUNTIME == "kernel" or _kernel_deps_ready()) else "isolated"
else:
    SEEDS_RUN = [int(s) for s in SEEDS]
    DEVICE = "cuda"
    EPOCHS_OVERRIDE = None
    EXPECT_WINDOWS = "8639,2160,10799"
    RUNTIME_MODE = RUNTIME

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR = OUTPUT_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

print(f"Payload OK ({len(_extracted)} entries) -> {PAYLOAD_DIR}")
print(f"Mode={MODE} | Studies={STUDY_IDS} | Seeds={SEEDS_RUN} | Runtime={RUNTIME_MODE} | Runs={len(STUDY_IDS)*len(SEEDS_RUN)}")
"""

DATA_CELL = """# ---- 3. Locate and verify WADI raw CSVs ----------------------------------
REFERENCE_JSON = PAYLOAD_DIR / "experiments" / "wadi" / "result.json"
V05_REF = json.loads(REFERENCE_JSON.read_text(encoding="utf-8"))

if SMOKE:
    _smoke = SD.write_smoke_wadi(WORK_DIR / "smoke_raw_wadi")
    NORMAL_CSV, ATTACK_CSV = Path(_smoke[SD.RAW_TRAIN]), Path(_smoke[SD.RAW_TEST])
    DATA_CHECK = {"synthetic": True}
    print("Generated synthetic smoke WADI CSVs in", _smoke["dir"])
else:
    _raw_dir = SD.find_wadi_input(WADI_INPUT_DIR) or SD.find_wadi_input("/kaggle/input")
    assert _raw_dir is not None, (
        f"Could not find {SD.RAW_TRAIN} + {SD.RAW_TEST} under {WADI_INPUT_DIR} or /kaggle/input. "
        "Attach the WADI dataset to this Kaggle notebook."
    )
    NORMAL_CSV = _raw_dir / SD.RAW_TRAIN
    ATTACK_CSV = _raw_dir / SD.RAW_TEST
    DATA_CHECK = {}
    for _name, _path in ((SD.RAW_TRAIN, NORMAL_CSV), (SD.RAW_TEST, ATTACK_CSV)):
        _h = O.sha256_file(_path)
        _ok = (_h == V05_REF["data_sha256"][_name])
        DATA_CHECK[_name] = {"path": str(_path), "sha256": _h, "matches_v05": _ok}
        print(f"{_name}: {_path} | sha256={_h} | matches V05: {_ok}")
    if VERIFY_DATA_SHA:
        assert all(v["matches_v05"] for v in DATA_CHECK.values()), (
            "WADI CSV sha256 differs from V05 result.json (set VERIFY_DATA_SHA=False to override)"
        )
"""

RUNTIME_CELL = """# ---- 4. Bootstrap training runtime ---------------------------------------
PY, CHILD_ENV, RUNTIME_INFO = RT.bootstrap(
    mode=RUNTIME_MODE,
    payload_dir=PAYLOAD_DIR,
    venv_dir=str(WORK_DIR / "py38_v05_venv"),
    need_cuda=(DEVICE == "cuda"),
    install_kernel_merlion=False,
)
O.write_json(OUTPUT_DIR / "runtime.json", RUNTIME_INFO)
if not SMOKE and not RUNTIME_INFO.get("v05_runtime"):
    print("WARNING: training runtime differs from V05 (Python 3.8.20 / torch 1.7.1+cu110 / merlion 1.1.1)")
"""

RUN_CELL = """# ---- 5. Preprocess once and run studies sequentially ---------------------
DATA_ROOT, PRE_STAMP = O.prepare_data(
    PY, CHILD_ENV, PAYLOAD_DIR, NORMAL_CSV, ATTACK_CSV, WORK_DIR, LOG_DIR
)
RUN_KEY_EXTRA = {
    "payload_sha256": PAYLOAD_SHA256,
    "runtime_mode": RUNTIME_INFO["mode"],
    "torch": RUNTIME_INFO["torch"],
    "processed_data": PRE_STAMP["processed"],
}
RESULTS = O.run_all(
    PY, CHILD_ENV, PAYLOAD_DIR, DATA_ROOT, WORK_DIR, OUTPUT_DIR,
    STUDY_IDS, SEEDS_RUN,
    device=DEVICE,
    epochs=EPOCHS_OVERRIDE,
    expect_windows=EXPECT_WINDOWS,
    resume=RESUME,
    run_key_extra=RUN_KEY_EXTRA,
)
_n_done = sum(1 for r in RESULTS if r["status"] == "done")
_failed = [(r["study"], r["seed"]) for r in RESULTS if r["status"] != "done"]
print(f"Completed: {_n_done}/{len(RESULTS)} | Failed: {_failed}")
"""

SUMMARY_CELL = """# ---- 6. Aggregate summary, verify manifest, package ZIP ------------------
NOTES = [
    "common = best val-loss checkpoint on all 10,799 chronological test windows; native = Trainer output on 8,639 stratified test windows",
    "only the negative generator differs between studies; config, seed, split, model, and evaluator follow locked V05",
    "s0_cap_v05 and s6_samecap reproduce in-place cut_data view mutation of train_origin as in repo source",
    "s2_trendadd keeps 0-based trend index; V05 1-based trend index applies only to cut_add_paste_outlier",
    f"training runtime: {RUNTIME_INFO['mode']} (v05_runtime={RUNTIME_INFO['v05_runtime']})",
]
if SMOKE:
    NOTES.insert(0, f"SMOKE TEST OUTPUT (synthetic data, {SMOKE_EPOCHS} epoch, CPU) — not real research results")

SUMMARY = O.summarize(OUTPUT_DIR, STUDY_IDS, SEEDS_RUN, reference_json=str(REFERENCE_JSON), notes=NOTES)
print((OUTPUT_DIR / "results_summary.md").read_text(encoding="utf-8"))

if SUMMARY["baseline_vs_v05"] and not SMOKE:
    print("s0_cap_v05 vs V05 result.json (per-seed diff, F1 %):")
    for _c in SUMMARY["baseline_vs_v05"]:
        print(
            f"  seed {_c['seed']:2d} | common rpa {_c['common_rpa_f1_diff']:+.3f} pa {_c['common_pa_f1_diff']:+.3f} "
            f"| native rpa {_c['native_rpa_f1_diff']:+.3f} pa {_c['native_pa_f1_diff']:+.3f}"
        )

O.write_json(OUTPUT_DIR / "notebook_settings.json", {
    "MODE": MODE,
    "STUDIES": STUDY_IDS,
    "SEEDS": SEEDS_RUN,
    "DEVICE": DEVICE,
    "EPOCHS_OVERRIDE": EPOCHS_OVERRIDE,
    "RUNTIME_MODE": RUNTIME_MODE,
    "PAYLOAD_SHA256": PAYLOAD_SHA256,
    "DATA_CHECK": DATA_CHECK,
    "PREPROCESS": PRE_STAMP,
})
O.write_manifest(OUTPUT_DIR, extra={
    "payload_sha256": PAYLOAD_SHA256,
    "mode": MODE,
    "studies": STUDY_IDS,
    "seeds": SEEDS_RUN,
    "status": SUMMARY["status"],
})
MANIFEST_PROBLEMS = O.verify_manifest(OUTPUT_DIR, STUDY_IDS, SEEDS_RUN)
ZIP_PATH = WORK_ROOT / (OUTPUT_DIR.name + "_results.zip")
_zipped = O.make_zip(OUTPUT_DIR, ZIP_PATH)
print(f"ZIP saved: {ZIP_PATH} ({len(_zipped)} files, {ZIP_PATH.stat().st_size / 1e6:.2f} MB)")

assert not MANIFEST_PROBLEMS, f"Manifest verification failed: {MANIFEST_PROBLEMS}"
assert all(r["status"] == "done" for r in RESULTS), f"Some runs failed: {_failed}"
print("ALL CHECKS PASSED | status:", SUMMARY["status"])
"""


def _b64_lines(data, width=100):
    text = base64.b64encode(data).decode("ascii")
    return "\n".join('    "%s"' % text[i:i + width] for i in range(0, len(text), width))


def safe_extract_source(root=REPO_ROOT):
    return (Path(root) / ABLATION_DIR_REL / "safe_extract.py").read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n")


def build_notebook_dict(root=REPO_ROOT):
    data, sha, _ = _encode_embedded_bundle(root)
    extract = (
        EXTRACT_TEMPLATE
        .replace("{safe_extract}", safe_extract_source(root))
        .replace("{sha}", sha)
        .replace("{b64}", _b64_lines(data))
    )
    cells = [
        _md(INTRO_MD, "wadi-ablation-00"),
        _code(CONFIG_CELL, "wadi-ablation-01"),
        _code(extract, "wadi-ablation-02"),
        _code(DATA_CELL, "wadi-ablation-03"),
        _code(RUNTIME_CELL, "wadi-ablation-04"),
        _code(RUN_CELL, "wadi-ablation-05"),
        _code(SUMMARY_CELL, "wadi-ablation-06"),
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
            "wadi_ablation": {"protocol": "V05", "payload_sha256": sha},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def notebook_bytes(nb):
    return (json.dumps(nb, indent=1, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def write_notebook(root=REPO_ROOT, path=None):
    target = Path(path) if path else Path(root) / NOTEBOOK_REL
    target.write_bytes(notebook_bytes(build_notebook_dict(root)))
    return target


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    expected = notebook_bytes(build_notebook_dict(REPO_ROOT))
    target = REPO_ROOT / NOTEBOOK_REL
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
