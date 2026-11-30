"""Build experiments/wadi/WADI_CAP_Author_Seeds.ipynb deterministically.

CutAddPaste only (no ablation variants) on WADI, seeds 0-9, with the authors' code unchanged:
``dataloader/generate_negative.py`` must equal the version in the authors' last commit e5b5f20
(trend index 0..r-1, no V05 patch). Same fast trainer, equivalence gate, data checks and evaluation as
WADI_Fast_Reproduction.ipynb.

    python -m experiments.wadi.build_author_cap_notebook          # write
    python -m experiments.wadi.build_author_cap_notebook --check  # verify the notebook is current
"""
import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

from experiments.wadi import build_ablation_notebook as B
from experiments.wadi import build_fast_notebook as F

NOTEBOOK_REL = "experiments/wadi/WADI_CAP_Author_Seeds.ipynb"
AUTHOR_COMMIT = "e5b5f20"
# sha256 of dataloader/generate_negative.py at e5b5f20 with LF line endings (git blob content).
AUTHOR_GENERATE_NEGATIVE_LF_SHA256 = "347ac2d939c817fee7121eb0f0a6eefa508cf03f78fe9e820cd217a6e94749ae"


def verify_author_generate_negative(root=F.REPO_ROOT):
    raw = (Path(root) / "dataloader" / "generate_negative.py").read_bytes()
    lf_sha = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if lf_sha != AUTHOR_GENERATE_NEGATIVE_LF_SHA256:
        raise AssertionError("dataloader/generate_negative.py is not the authors' version (%s): lf sha256 %s != %s"
                             % (AUTHOR_COMMIT, lf_sha, AUTHOR_GENERATE_NEGATIVE_LF_SHA256))
    return {"commit": AUTHOR_COMMIT, "raw_sha256": hashlib.sha256(raw).hexdigest(), "lf_sha256": lf_sha}


def encode_bundle(root=F.REPO_ROOT):
    root = Path(root)
    prov = verify_author_generate_negative(root)
    files = F.bundle_files(root)
    manifest = {"files": [{"path": r, "sha256": hashlib.sha256((root / r).read_bytes()).hexdigest()} for r in files],
                "author_generate_negative": prov}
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


INTRO = """# CutAddPaste on WADI: authors' code, seeds 0-9 (no ablation)

This notebook trains **CutAddPaste only** on WADI with **seeds 0-9** using the authors' code unchanged:
`dataloader/generate_negative.py` is the version from the authors' last commit `e5b5f20`
(trend index `0..r-1`). The team's V05 patch (`1..r`, commit `6743e6b`) is **not** applied.

**Protocol.** Official `conf/cut_add_paste/WADI_Configs.py` (Adam β=(0.9, 0.99), lr 3e-4, weight decay
5e-3, `ReduceLROnPlateau` on the training loss, 50 epochs, batch size 512, dropout 0.45, window 32 /
stride 16, ρ=0.1, ζ=16, v=1, e=15); checkpoint with the lowest validation loss; all 10,799 test windows
in time order; z-score threshold search over [-3, 3).

**Checks.** The setup cell refuses to run unless the bundled generator is the authors' file (sha256).
A 3-epoch gate confirms the fast trainer is bit-identical to the original trainer in this session.

**How to run** (Kaggle, GPU T4, Internet on, WADI dataset attached): keep `MODE = "run"` and run all
cells (about 2 minutes per seed). Download `wadi_cap_author.zip`. `MODE = "check"` runs one epoch on
seed 0 only, as a quick test.
"""

SETTINGS = """MODE = "run"                       # "run" (10 seeds x 50 epochs) | "check" (1 epoch, seed 0)
SEEDS = list(range(10))            # 0-9
METHODS = ["CutAddPaste"]          # no ablation variants
"""

RUN = """# Confirm the bundled generator is the authors' version, then train and evaluate.
AUTHOR = json.loads((PAYLOAD_DIR / "BUNDLE_MANIFEST.json").read_text())["author_generate_negative"]
_gn = (PAYLOAD_DIR / "dataloader" / "generate_negative.py").read_bytes().replace(b"\\r\\n", b"\\n")
assert hashlib.sha256(_gn).hexdigest() == "%(sha)s", "generate_negative.py is not the authors' version"
assert AUTHOR["commit"] == "%(commit)s"
print("Generator: authors' code, commit", AUTHOR["commit"])

check = MODE == "check"
seeds = [SEEDS[0]] if check else SEEDS
KEY = {"bundle": PAYLOAD_SHA256, "torch": RUNTIME["torch"], "gpu": RUNTIME["cuda_device"],
       "data": PREPROCESS["processed"], "generator": "author-" + AUTHOR["commit"]}
ZIP_PATH = WORK_ROOT / f"{OUTPUT_DIR.name}.zip"

def checkpoint_outputs(final=False):
    D.summarize(str(OUTPUT_DIR), METHODS, seeds, rules=[D.CONTROL_RULE])
    return D.package(str(OUTPUT_DIR), str(ZIP_PATH), METHODS, seeds,
                     {"bundle_sha256": PAYLOAD_SHA256, "mode": MODE, "equivalence": GATE,
                      "generator": AUTHOR}, allow_partial=not final)

import time
T_START = time.time()
RESULTS = D.run_all(PY, ENV, str(PAYLOAD_DIR), CACHE_DIR, str(OUTPUT_DIR), str(WORK_DIR), METHODS, seeds, KEY,
                    epochs=1 if check else None, after_seed=checkpoint_outputs)
WALL_HOURS = (time.time() - T_START) / 3600
failed = [r for r in RESULTS if r["status"] != "done"]
assert not failed, failed
""" % {"sha": AUTHOR_GENERATE_NEGATIVE_LF_SHA256, "commit": AUTHOR_COMMIT}

REPORT = """# Summary vs the paper, plus a same-seed comparison with the archived V05 runs (seeds 2-9).
import csv, math, statistics
notes = [f"GPU {RUNTIME['cuda_device']}; fast trainer bit-identical to the original: {GATE['bit_identical']}",
         f"Generator: authors' dataloader/generate_negative.py (commit {AUTHOR['commit']}), trend index 0..r-1",
         "Official checkpoint rule (lowest validation loss); all 10,799 test windows in time order"]
if check:
    notes.insert(0, "CHECK MODE: one epoch on seed 0, not research results")
D.summarize(str(OUTPUT_DIR), METHODS, seeds, notes, rules=[D.CONTROL_RULE])
RUNTIME_REPORT = D.runtime_report(str(OUTPUT_DIR), METHODS, seeds)
RUNTIME_REPORT["wall_hours_this_session"] = WALL_HOURS
O.write_json(OUTPUT_DIR / "runtime_report.json", RUNTIME_REPORT)

study = D.METHODS["CutAddPaste"]
archived = json.loads((PAYLOAD_DIR / "experiments" / "wadi" / "fast" / "archived_v05.json").read_text())["runs"][study]
rows = []
for s in seeds:
    m = json.load(open(O.run_dir_for(str(OUTPUT_DIR), study, s) + "/metrics.json"))
    c = D.rule_metrics(m, D.CONTROL_RULE)
    v = archived.get(str(s))
    rows.append({"seed": s, "rpa_f1": c["rpa_f1"], "pa_f1": c["pa_f1"], "roc_auc": c["roc_auc"],
                 "v05_rpa_f1": v["rpa_f1"] if v else None, "v05_pa_f1": v["pa_f1"] if v else None})
with open(OUTPUT_DIR / "author_vs_v05.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

p = D.PAPER_TABLE3_WADI["CutAddPaste"]
def ms(v):
    return (statistics.mean(v), statistics.stdev(v)) if len(v) > 1 else (v[0], float("nan"))
def welch(a, b_mean, b_sd, b_n=10):
    m, s = ms(a)
    return (m - b_mean) / math.sqrt(s ** 2 / len(a) + b_sd ** 2 / b_n) if len(a) > 1 else float("nan")
rpa, pa = [r["rpa_f1"] for r in rows], [r["pa_f1"] for r in rows]
lines = [f"# WADI CutAddPaste, authors' code ({AUTHOR['commit']}), seeds {seeds}", "",
         "| Seed | RPA F1 | PA F1 | ROC-AUC | V05 RPA | V05 PA |", "|---|---|---|---|---|---|"]
fmt = lambda x: "-" if x is None else "%.2f" % x
lines += ["| %d | %.2f | %.2f | %.3f | %s | %s |" % (r["seed"], r["rpa_f1"], r["pa_f1"], r["roc_auc"],
          fmt(r["v05_rpa_f1"]), fmt(r["v05_pa_f1"])) for r in rows]
lines += ["", "| | RPA F1 | PA F1 |", "|---|---|---|",
          "| Ours (mean ± std) | %.2f ± %.2f | %.2f ± %.2f |" % (*ms(rpa), *ms(pa)),
          "| Paper Table 3 | %.2f ± %.2f | %.2f ± %.2f |" % p,
          "| Welch t vs paper | %+.2f | %+.2f |" % (welch(rpa, p[0], p[1]), welch(pa, p[2], p[3]))]
lines += [""] + ["- " + n for n in notes]
REPORT_MD = "\\n".join(lines) + "\\n"
(OUTPUT_DIR / "author_summary.md").write_text(REPORT_MD, encoding="utf-8")

problems = D.package(str(OUTPUT_DIR), str(ZIP_PATH), METHODS, seeds,
                     {"bundle_sha256": PAYLOAD_SHA256, "mode": MODE, "equivalence": GATE, "generator": AUTHOR})
print(REPORT_MD)
assert not problems, problems
print(f"Integrity check passed. Archive: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)")
"""


def build_notebook_dict(root=F.REPO_ROOT):
    data, sha, _ = encode_bundle(root)
    setup = (F.SETUP.replace('assert MODE in ("check", "pilot", "full"), MODE', 'assert MODE in ("check", "run"), MODE')
             .replace('OUTPUT_DIR = WORK_ROOT / ("wadi_fast_" + MODE)',
                      'OUTPUT_DIR = WORK_ROOT / ("wadi_cap_author" if MODE == "run" else "wadi_cap_author_check")')
             .replace("{safe_extract}", B.safe_extract_source(root)).replace("{sha}", sha)
             .replace("{b64}", B._b64_lines(data)))
    assert 'assert MODE in ("check", "run")' in setup and "wadi_cap_author" in setup
    cells = [
        B._md(INTRO, "intro"),
        B._md("## Settings", "settings-md"),
        B._code(SETTINGS, "settings"),
        B._md("## Setup", "setup-md"),
        B._code(setup, "setup"),
        B._code(F.DATA, "data"),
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
