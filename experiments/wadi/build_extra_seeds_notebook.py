"""Build experiments/wadi/WADI_Extra_Seeds.ipynb deterministically.

Ten additional seeds (0, 1, 12-19) with the unchanged official pipeline (fast trainer, bit-identical to the
original), pooled with the ten archived seeds (2-11). Same code bundle as WADI_Fast_Reproduction.ipynb.

    python -m experiments.wadi.build_extra_seeds_notebook          # write
    python -m experiments.wadi.build_extra_seeds_notebook --check  # verify the notebook is current
"""
import sys

from experiments.wadi import build_ablation_notebook as B
from experiments.wadi import build_fast_notebook as F

NOTEBOOK_REL = "experiments/wadi/WADI_Extra_Seeds.ipynb"

INTRO = """# CutAddPaste on WADI: Table 3 ablation with 10 additional seeds

This notebook trains CutAddPaste and its six ablation variants (PointAdd, TrendAdd, Cutout,
Same-CutPaste, Diff-CutPaste, SameCAP) on WADI with **seeds 0, 1 and 12-19**. It then pools them with
the ten archived runs (seeds 2-11) for 20 runs per method.

**Protocol.** Identical to the archived runs:
- the official code and configuration (Adam, lr 3e-4, weight decay 5e-3, `ReduceLROnPlateau` on the
  training loss, 50 epochs, batch size 512, FP32);
- the checkpoint with the lowest validation loss;
- all 10,799 test windows in time order;
- the paper's z-score threshold search over [-3, 3).

The only source patch is the trend index `1..r` of Algorithm 1, as in the archived runs.

**Speed.** Training data stay on the GPU, the redundant per-epoch test pass is dropped, the
threshold search is vectorised and preprocessing is cached. Before any run, a 3-epoch check confirms
that the fast trainer is bit-identical to the original one in this session (weights, losses, RNG state
and test scores).

**How to run** (Kaggle, GPU T4, Internet on, WADI dataset attached): set `NEW_SEEDS`, keep
`MODE = "run"` and run all cells (about 15 minutes per seed for 7 methods). Download
`wadi_extra_seeds.zip`. `MODE = "check"` runs one epoch per method only, as a quick test.
Seeds that are already archived (2-11) are compared with the archived runs and counted once.
"""

SETTINGS = """MODE = "run"                       # "run" (~2 min per run) | "check" (1 epoch per method)
NEW_SEEDS = [0, 1] + list(range(5, 20))   # 5-11 re-run archived seeds (reproducibility); 0, 1, 12-19 are new
ARCHIVED_SEEDS = list(range(2, 12))
METHODS = ["CutAddPaste", "PointAdd", "TrendAdd", "Cutout", "Same-CutPaste", "Diff-CutPaste", "SameCAP"]
"""

RUN = """# Train and evaluate the new seeds.
check = MODE == "check"
seeds = [NEW_SEEDS[0]] if check else NEW_SEEDS
KEY = {"bundle": PAYLOAD_SHA256, "torch": RUNTIME["torch"], "gpu": RUNTIME["cuda_device"],
       "data": PREPROCESS["processed"]}
ZIP_PATH = WORK_ROOT / f"{OUTPUT_DIR.name}.zip"

def checkpoint_outputs(final=False):
    D.summarize(str(OUTPUT_DIR), METHODS, seeds, rules=[D.CONTROL_RULE])
    return D.package(str(OUTPUT_DIR), str(ZIP_PATH), METHODS, seeds,
                     {"bundle_sha256": PAYLOAD_SHA256, "mode": MODE, "equivalence": GATE}, allow_partial=not final)

import time
T_START = time.time()
RESULTS = D.run_all(PY, ENV, str(PAYLOAD_DIR), CACHE_DIR, str(OUTPUT_DIR), str(WORK_DIR), METHODS, seeds, KEY,
                    epochs=1 if check else None, after_seed=checkpoint_outputs)
WALL_HOURS = (time.time() - T_START) / 3600
failed = [r for r in RESULTS if r["status"] != "done"]
assert not failed, failed
"""

REPORT = """# Pool the new seeds with the archived seeds 2-11 and compare with the paper.
import csv, math, statistics
notes = [f"GPU {RUNTIME['cuda_device']}; fast trainer bit-identical to the original: {GATE['bit_identical']}",
         "Official checkpoint rule (lowest validation loss); all 10,799 test windows in time order"]
if check:
    notes.insert(0, "CHECK MODE: one epoch per method, not research results")
D.summarize(str(OUTPUT_DIR), METHODS, seeds, notes, rules=[D.CONTROL_RULE])
RUNTIME_REPORT = D.runtime_report(str(OUTPUT_DIR), METHODS, seeds)
RUNTIME_REPORT["wall_hours_this_session"] = WALL_HOURS
O.write_json(OUTPUT_DIR / "runtime_report.json", RUNTIME_REPORT)

archived = json.loads((PAYLOAD_DIR / "experiments" / "wadi" / "fast" / "archived_v05.json").read_text())["runs"]

def ms(v):
    return (statistics.mean(v), statistics.stdev(v)) if len(v) > 1 else (v[0], float("nan"))

def welch(a, b_mean, b_sd, b_n):
    m, s = ms(a)
    return (m - b_mean) / math.sqrt(s ** 2 / len(a) + b_sd ** 2 / b_n) if len(a) > 1 else float("nan")

rows, per_run, rerun_checks = [], [], []
for method in METHODS:
    study = D.METHODS[method]
    new = {}
    for s in seeds:
        m = json.load(open(O.run_dir_for(str(OUTPUT_DIR), study, s) + "/metrics.json"))
        c = D.rule_metrics(m, D.CONTROL_RULE)
        new[s] = (c["rpa_f1"], c["pa_f1"], c["roc_auc"])
    old_all = {int(s): (r["rpa_f1"], r["pa_f1"], r["roc_auc"]) for s, r in archived[study].items()
               if int(s) in ARCHIVED_SEEDS}
    for s in sorted(set(new) & set(old_all)):   # re-run archived seed: check it reproduces, count it once
        same = all(abs(a - b) < 1e-6 for a, b in zip(new[s], old_all[s]))
        rerun_checks.append({"method": method, "seed": s, "matches_archived": same,
                             "new": new[s], "archived": old_all[s]})
    old = {s: v for s, v in old_all.items() if s not in new}
    for src, d in (("new", new), ("archived", old)):
        for s, v in sorted(d.items()):
            per_run.append({"method": method, "seed": s, "source": src, "rpa_f1": v[0], "pa_f1": v[1], "roc_auc": v[2]})
    pooled = list(new.values()) + list(old.values())
    p = D.PAPER_TABLE3_WADI[method]
    row = {"method": method, "runs": len(pooled)}
    for i, k in enumerate(("rpa_f1", "pa_f1", "roc_auc")):
        row[k + "_mean"], row[k + "_std"] = ms([v[i] for v in pooled])
        row[k + "_new_mean"] = ms([v[i] for v in new.values()])[0]
        row[k + "_archived_mean"] = ms([v[i] for v in old.values()])[0]
    row["t_rpa"] = welch([v[0] for v in pooled], p[0], p[1], 10)
    row["t_pa"] = welch([v[1] for v in pooled], p[2], p[3], 10)
    # new vs archived seeds (consistency of the two halves)
    for i, k in ((0, "rpa"), (1, "pa")):
        a, b = [v[i] for v in new.values()], [v[i] for v in old.values()]
        row["t_new_vs_archived_" + k] = welch(a, *ms(b), len(b)) if len(a) > 1 and len(b) > 1 else float("nan")
    row.update(paper_rpa=p[0], paper_rpa_std=p[1], paper_pa=p[2], paper_pa_std=p[3])
    rows.append(row)

for name, data in (("pooled_per_run.csv", per_run), ("pooled_summary.csv", rows)):
    with open(OUTPUT_DIR / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
        w.writeheader()
        w.writerows(data)
lines = [f"# WADI Table 3: trained seeds {seeds} pooled with archived seeds {ARCHIVED_SEEDS}", "",
         "RPA/PA F1 in %, mean ± std (ddof=1); t = Welch t vs the paper (10 runs); |t| < 2.1 ≈ not distinguishable at 5 %.",
         "New/Archived = means of the two halves; t(new-arch) checks that the halves agree.", "",
         "| Method | Runs | RPA F1 | Paper | t | New / Archived | PA F1 | Paper | t | New / Archived | ROC-AUC | t(new-arch) RPA, PA |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    lines.append("| %s | %d | %.2f ± %.2f | %.2f ± %.2f | %+.2f | %.2f / %.2f | %.2f ± %.2f | %.2f ± %.2f | %+.2f | %.2f / %.2f | %.3f | %+.2f, %+.2f |" % (
        r["method"], r["runs"], r["rpa_f1_mean"], r["rpa_f1_std"], r["paper_rpa"], r["paper_rpa_std"], r["t_rpa"],
        r["rpa_f1_new_mean"], r["rpa_f1_archived_mean"], r["pa_f1_mean"], r["pa_f1_std"], r["paper_pa"],
        r["paper_pa_std"], r["t_pa"], r["pa_f1_new_mean"], r["pa_f1_archived_mean"], r["roc_auc_mean"],
        r["t_new_vs_archived_rpa"], r["t_new_vs_archived_pa"]))
if rerun_checks:
    n_ok = sum(c["matches_archived"] for c in rerun_checks)
    notes.append(f"Re-run archived seeds reproduce the archived RPA/PA/ROC exactly: {n_ok}/{len(rerun_checks)} "
                 "(each counted once in the pooled table)")
    lines += ["", "## Re-run of archived seeds", "", "| Method | Seed | Same as archived | RPA new / archived | PA new / archived |",
              "|---|---|---|---|---|"]
    lines += ["| %s | %d | %s | %.2f / %.2f | %.2f / %.2f |" % (c["method"], c["seed"], "yes" if c["matches_archived"] else "NO",
              c["new"][0], c["archived"][0], c["new"][1], c["archived"][1]) for c in rerun_checks]
lines += [""] + ["- " + n for n in notes]
POOLED_MD = "\\n".join(lines) + "\\n"
(OUTPUT_DIR / "pooled_summary.md").write_text(POOLED_MD, encoding="utf-8")
O.write_json(OUTPUT_DIR / "pooled_summary.json", {"rows": rows, "runs": per_run, "notes": notes,
                                                  "rerun_checks": rerun_checks})

problems = D.package(str(OUTPUT_DIR), str(ZIP_PATH), METHODS, seeds,
                     {"bundle_sha256": PAYLOAD_SHA256, "mode": MODE, "equivalence": GATE})
print(POOLED_MD)
assert not problems, problems
print(f"Integrity check passed. Archive: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)")
print("Runtime:", json.dumps(RUNTIME_REPORT, indent=1))
"""


def build_notebook_dict(root=F.REPO_ROOT):
    data, sha, _ = F.encode_bundle(root)
    setup = (F.SETUP.replace('assert MODE in ("check", "pilot", "full"), MODE', 'assert MODE in ("check", "run"), MODE')
             .replace('OUTPUT_DIR = WORK_ROOT / ("wadi_fast_" + MODE)',
                      'OUTPUT_DIR = WORK_ROOT / ("wadi_extra_seeds" if MODE == "run" else "wadi_extra_seeds_check")')
             .replace('{len(SEEDS)} seeds', '{len(NEW_SEEDS)} new seeds')
             .replace("{safe_extract}", B.safe_extract_source(root)).replace("{sha}", sha)
             .replace("{b64}", B._b64_lines(data)))
    assert 'assert MODE in ("check", "run")' in setup and "wadi_extra_seeds" in setup and "new seeds" in setup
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
