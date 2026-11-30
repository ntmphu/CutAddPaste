"""Sequential driver for WADI ablation: preprocess once -> fresh subprocess per run -> aggregate -> manifest -> ZIP.

Uses Python standard library only so it runs directly inside any notebook kernel
while training runs inside the isolated Python 3.8.20 V05 runtime.
"""
import csv
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from ablation import studies

METRICS = ("rpa_f1", "pa_f1", "pw_f1", "aff_f1")
SCOPES = ("common", "native")
MANIFEST_NAME = "MANIFEST.json"
REQUIRED_RUN_ARTIFACTS = (
    "metrics.json",
    "run_manifest.json",
    "run_key.json",
    "train.log",
    "scores_common.npy",
    "labels_common.npy",
    "scores_native.npy",
    "labels_native.npy",
    "best_network.pth",
    "DONE",
)


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    path = str(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _link_or_copy(src, dst):
    src_abs = os.path.abspath(str(src))
    dst = str(dst)
    if os.path.lexists(dst):
        try:
            if os.path.realpath(dst) == os.path.realpath(src_abs):
                return
        except OSError:
            pass
        os.unlink(dst)
    try:
        os.symlink(src_abs, dst)
    except (OSError, NotImplementedError):
        shutil.copyfile(src_abs, dst)


def run_logged(cmd, cwd, env, log_path, mode="w", on_line=None):
    """Run ``cmd`` and stream combined stdout/stderr to ``log_path`` (and stdout or ``on_line``)."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, mode, encoding="utf-8") as log_fh:
        log_fh.write("$ %s\n" % " ".join(str(c) for c in cmd))
        log_fh.flush()
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
        )
        for line in proc.stdout:
            log_fh.write(line)
            if on_line is not None:
                on_line(line)
            else:
                sys.stdout.write(line)
        rc = proc.wait()
        log_fh.write("[exit code %d]\n" % rc)
    if rc != 0:
        raise RuntimeError("command failed (exit %d), see %s" % (rc, log_path))


class _EpochProgressPrinter(object):
    """Format multi-line trainer epoch logs into compact single-line progress updates."""

    _EPOCH_RE = re.compile(r"^Epoch\s*:\s*(\d+)\s*$")
    _TRAIN_RE = re.compile(r"^Train Loss\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
    _VALID_RE = re.compile(r"^Valid Loss\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
    _TEST_RE = re.compile(r"^Test Loss\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")

    def __init__(self, step, total, label, seed, total_epochs, t0):
        self.step = step
        self.total = total
        self.label = label
        self.seed = seed
        self.total_epochs = total_epochs
        self.t0 = t0
        self.cur_epoch = None
        self.train_loss = None
        self.val_loss = None

    def __call__(self, line):
        text = line.strip()
        if not text:
            return
        m = self._EPOCH_RE.match(text)
        if m:
            self.cur_epoch = int(m.group(1))
            self.train_loss = None
            self.val_loss = None
            return
        if self.cur_epoch is None:
            return
        m = self._TRAIN_RE.match(text)
        if m:
            self.train_loss = float(m.group(1))
            return
        m = self._VALID_RE.match(text)
        if m:
            self.val_loss = float(m.group(1))
            return
        m = self._TEST_RE.match(text)
        if m:
            test_loss = float(m.group(1))
            elapsed = time.monotonic() - self.t0
            print(
                "  [%d/%d] %s | seed=%d | epoch %02d/%02d | train=%.4f val=%.4f test=%.4f | %.1fs"
                % (
                    self.step,
                    self.total,
                    self.label,
                    self.seed,
                    self.cur_epoch,
                    self.total_epochs,
                    self.train_loss if self.train_loss is not None else float("nan"),
                    self.val_loss if self.val_loss is not None else float("nan"),
                    test_loss,
                    elapsed,
                ),
                flush=True,
            )
            self.cur_epoch = None


def prepare_data(py, env, payload, normal_csv, attack_csv, work_dir, log_dir):
    """Run unmodified ``wadi_preprocessing()`` once and cache by raw CSV SHA-256."""
    work_dir = os.path.abspath(str(work_dir))
    wadi_dir = os.path.join(work_dir, "data", "wadi")
    pre_cwd = os.path.join(work_dir, "pre")
    os.makedirs(wadi_dir, exist_ok=True)
    os.makedirs(pre_cwd, exist_ok=True)

    _link_or_copy(normal_csv, os.path.join(wadi_dir, "WADI_14days_new.csv"))
    _link_or_copy(attack_csv, os.path.join(wadi_dir, "WADI_attackdataLABLE.csv"))

    raw_hashes = {
        "WADI_14days_new.csv": sha256_file(normal_csv),
        "WADI_attackdataLABLE.csv": sha256_file(attack_csv),
    }
    stamp_path = os.path.join(wadi_dir, "PREPROCESS_STAMP.json")
    processed_paths = [os.path.join(wadi_dir, name) for name in ("WADI_train.csv", "WADI_test.csv")]
    if all(os.path.isfile(p) for p in processed_paths) and os.path.isfile(stamp_path):
        prev = read_json(stamp_path)
        if prev.get("raw") == raw_hashes:
            print("Reusing cached preprocessed WADI CSVs in", wadi_dir, flush=True)
            return work_dir, prev

    code = (
        "import sys; sys.path.insert(0, %r); "
        "from dataloader.data_preprocessing import wadi_preprocessing; wadi_preprocessing()"
        % str(payload)
    )
    run_logged([py, "-c", code], pre_cwd, env, os.path.join(log_dir, "preprocessing.log"))
    stamp = {
        "raw": raw_hashes,
        "processed": {
            "WADI_train.csv": sha256_file(processed_paths[0]),
            "WADI_test.csv": sha256_file(processed_paths[1]),
        },
    }
    write_json(stamp_path, stamp)
    return work_dir, stamp


def run_dir_for(output_dir, study_id, seed):
    return os.path.join(str(output_dir), "runs", study_id, "seed_%02d" % int(seed))


def run_all(py, env, payload, data_root, work_dir, output_dir, study_ids, seeds,
            device="cuda", epochs=None, expect_windows=None, resume=True, run_key_extra=None,
            order="seed_first", on_step_done=None, concise=False):
    """Run all ``(study_id, seed)`` pairs sequentially in isolated subprocesses.

    When ``order="seed_first"`` (default), executes all ``study_ids`` for each seed
    before advancing to the next seed so partial/interrupted sessions stay balanced.
    """
    if order not in ("seed_first", "study_first"):
        raise ValueError("order must be 'seed_first' or 'study_first', got %r" % (order,))
    runner = os.path.join(str(payload), "experiments", "wadi", "ablation", "run_one.py")
    results = []
    if order == "seed_first":
        schedule = [(study_id, seed) for seed in seeds for study_id in study_ids]
    else:
        schedule = [(study_id, seed) for study_id in study_ids for seed in seeds]
    total = len(schedule)
    total_epochs = int(epochs) if epochs is not None else int(studies.LOCKED_V05["num_epoch"])

    for step, (study_id, seed) in enumerate(schedule, start=1):
        spec = studies.get_study_spec(study_id)
        label = spec.get("display_name") or study_id if concise else study_id
        rd = run_dir_for(output_dir, study_id, seed)
        os.makedirs(rd, exist_ok=True)
        key = {
            "study": study_id,
            "seed": int(seed),
            "device": device,
            "epochs_override": epochs,
            "expect_windows": expect_windows,
            "study_overrides": dict(spec.get("overrides", {})),
            "copy_cut_data": bool(spec.get("copy_cut_data", False)),
            "min_radius": spec.get("min_radius"),
        }
        if run_key_extra:
            key.update(run_key_extra)
        key_path = os.path.join(rd, "run_key.json")
        done_path = os.path.join(rd, "DONE")

        if (
            resume
            and os.path.isfile(done_path)
            and os.path.isfile(key_path)
            and os.path.isfile(os.path.join(rd, "metrics.json"))
            and read_json(key_path) == key
        ):
            if concise:
                print("[%d/%d] %s | seed=%d | skipped (already completed)" % (step, total, label, seed), flush=True)
            else:
                print("[%d/%d] [skip] %s seed %d (already DONE)" % (step, total, study_id, seed), flush=True)
            item = {"study": study_id, "seed": int(seed), "status": "done", "resumed": True}
            results.append(item)
            if on_step_done is not None:
                on_step_done(step, total, item, results)
            continue

        if os.path.isfile(done_path):
            os.remove(done_path)
        write_json(key_path, key)

        scratch = os.path.join(str(work_dir), "scratch", study_id, "seed_%02d" % int(seed))
        os.makedirs(scratch, exist_ok=True)

        cmd = [
            py, runner,
            "--payload", str(payload),
            "--data-root", str(data_root),
            "--study", study_id,
            "--seed", str(seed),
            "--out", rd,
            "--scratch", scratch,
            "--device", device,
        ]
        if epochs is not None:
            cmd += ["--epochs", str(int(epochs))]
        if expect_windows:
            cmd += ["--expect-windows", str(expect_windows)]

        run_t0 = time.monotonic()
        if concise:
            print("[%d/%d] %s | seed=%d | starting (%d epochs, %s)" % (step, total, label, seed, total_epochs, device), flush=True)
        else:
            print("[%d/%d] [run] %s seed %d" % (step, total, study_id, seed), flush=True)
        try:
            printer = _EpochProgressPrinter(step, total, label, int(seed), total_epochs, run_t0) if concise else None
            if printer is not None:
                run_logged(cmd, scratch, env, os.path.join(rd, "train.log"), on_line=printer)
            else:
                run_logged(cmd, scratch, env, os.path.join(rd, "train.log"))
            elapsed = time.monotonic() - run_t0
            if concise:
                m_path = os.path.join(rd, "metrics.json")
                if os.path.isfile(m_path):
                    m = read_json(m_path)
                    print(
                        "[%d/%d] %s | seed=%d | done (%.1fs) | common RPA=%.2f PA=%.2f | native RPA=%.2f PA=%.2f"
                        % (step, total, label, seed, elapsed, m["common"]["rpa_f1"], m["common"]["pa_f1"],
                           m["native"]["rpa_f1"], m["native"]["pa_f1"]),
                        flush=True,
                    )
                else:
                    print("[%d/%d] %s | seed=%d | done (%.1fs)" % (step, total, label, seed, elapsed), flush=True)
            item = {"study": study_id, "seed": int(seed), "status": "done", "resumed": False}
        except Exception as exc:
            print("[%d/%d] [FAILED] %s seed %d: %s" % (step, total, label, seed, exc), flush=True)
            item = {
                "study": study_id,
                "seed": int(seed),
                "status": "failed",
                "error": str(exc),
            }
        results.append(item)
        if on_step_done is not None:
            on_step_done(step, total, item, results)

    return results


def _mean_std(vals):
    if not vals:
        return {"n": 0, "mean": float("nan"), "std_ddof0": float("nan"), "std_ddof1": float("nan")}
    mean = sum(vals) / float(len(vals))
    if len(vals) == 1:
        return {"n": 1, "mean": mean, "std_ddof0": 0.0, "std_ddof1": float("nan")}
    sd0 = statistics.pstdev(vals)
    sd1 = statistics.stdev(vals)
    return {"n": len(vals), "mean": mean, "std_ddof0": sd0, "std_ddof1": sd1}


def _fmt(val, digits=2):
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "nan"
    return ("%." + str(digits) + "f") % val


def summarize(output_dir, study_ids, seeds_requested, reference_json=None, notes=None,
              title=None, use_display_name=False):
    """Aggregate completed runs into CSV/Markdown/JSON tables and V05 baseline comparison."""
    output_dir = str(output_dir)
    per_run = []
    for study_id in study_ids:
        spec = studies.get_study_spec(study_id)
        display_name = spec.get("display_name") or spec["paper_name"]
        for seed in seeds_requested:
            rd = run_dir_for(output_dir, study_id, seed)
            done = os.path.isfile(os.path.join(rd, "DONE"))
            mpath = os.path.join(rd, "metrics.json")
            if done and os.path.isfile(mpath):
                m = read_json(mpath)
                row = {
                    "study": study_id,
                    "display_name": display_name,
                    "paper_name": m["paper_name"],
                    "seed": int(seed),
                    "status": "done",
                    "epochs": m["epochs"],
                    "smoke": m["smoke"],
                    "common_windows": m["windows"]["common_test"],
                    "native_windows": m["windows"]["native_test"],
                    "native_rescore_max_abs_diff": m["native_rescore_max_abs_diff"],
                }
                for scope in SCOPES:
                    for metric in METRICS:
                        row["%s_%s" % (scope, metric)] = m[scope][metric]
                per_run.append(row)
            else:
                per_run.append({
                    "study": study_id,
                    "display_name": display_name,
                    "paper_name": spec["paper_name"],
                    "seed": int(seed),
                    "status": "failed" if os.path.isfile(os.path.join(rd, "failure.json")) else "missing",
                })

    per_run_fields = [
        "study", "display_name", "paper_name", "seed", "status", "epochs", "smoke",
        "common_windows", "native_windows",
        "common_rpa_f1", "common_pa_f1", "common_pw_f1", "common_aff_f1",
        "native_rpa_f1", "native_pa_f1", "native_pw_f1", "native_aff_f1",
        "native_rescore_max_abs_diff",
    ]
    with open(os.path.join(output_dir, "results_per_run.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=per_run_fields)
        w.writeheader()
        for row in per_run:
            w.writerow({k: row.get(k, "") for k in per_run_fields})

    agg = {}
    summary_rows = []
    for study_id in study_ids:
        done_rows = [r for r in per_run if r["study"] == study_id and r["status"] == "done"]
        spec = studies.get_study_spec(study_id)
        display_name = spec.get("display_name") or spec["paper_name"]
        stats_dict = {}
        flat = {
            "study": study_id,
            "index": spec["index"],
            "display_name": display_name,
            "paper_name": spec["paper_name"],
            "function": spec["function"],
            "seeds_completed": len(done_rows),
            "seeds": " ".join(str(r["seed"]) for r in done_rows),
        }
        for scope in SCOPES:
            for metric in METRICS:
                key = "%s_%s" % (scope, metric)
                st = _mean_std([float(r[key]) for r in done_rows])
                stats_dict[key] = st
                flat[key + "_mean"] = st["mean"]
                flat[key + "_std_ddof0"] = st["std_ddof0"]
                flat[key + "_std_ddof1"] = st["std_ddof1"]
        agg[study_id] = {
            "index": spec["index"],
            "display_name": display_name,
            "paper_name": spec["paper_name"],
            "function": spec["function"],
            "seeds_completed": [int(r["seed"]) for r in done_rows],
            "metrics": stats_dict,
        }
        summary_rows.append(flat)

    if summary_rows:
        with open(os.path.join(output_dir, "results_summary.csv"), "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            for r in summary_rows:
                w.writerow({k: ("%.4f" % v if isinstance(v, float) else v) for k, v in r.items()})

    # Baseline vs V05 result.json comparison
    comparison = None
    ref_summary = None
    if reference_json and os.path.isfile(reference_json):
        ref = read_json(reference_json)
        ref_summary = {
            "v05_common_rpa_f1": ref["aggregate"]["common"]["rpa_f1"],
            "v05_common_pa_f1": ref["aggregate"]["common"]["pa_f1"],
            "v05_native_rpa_f1": ref["aggregate"]["native"]["rpa_f1"],
            "v05_native_pa_f1": ref["aggregate"]["native"]["pa_f1"],
            "paper_table3": ref.get("paper_reference"),
        }
        if "s0_cap_v05" in study_ids:
            ref_by_seed = {int(r["seed"]): r for r in ref.get("per_seed", [])}
            comparison = []
            for r in per_run:
                if r["study"] == "s0_cap_v05" and r["status"] == "done" and r["seed"] in ref_by_seed:
                    rr = ref_by_seed[r["seed"]]
                    comp_row = {"seed": r["seed"]}
                    for scope in SCOPES:
                        for mname in ("rpa_f1", "pa_f1"):
                            comp_row["%s_%s_this" % (scope, mname)] = r["%s_%s" % (scope, mname)]
                            comp_row["%s_%s_v05" % (scope, mname)] = rr[scope][mname]
                            comp_row["%s_%s_diff" % (scope, mname)] = r["%s_%s" % (scope, mname)] - rr[scope][mname]
                    comparison.append(comp_row)
            if comparison:
                with open(os.path.join(output_dir, "baseline_vs_v05.csv"), "w", newline="", encoding="utf-8") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(comparison[0].keys()))
                    w.writeheader()
                    for c in comparison:
                        w.writerow(c)

    md_title = title or ("# WADI Sensitivity Analysis Summary" if use_display_name else "# WADI Ablation Study Summary (V05 Protocol)")
    md = [
        md_title,
        "",
        "Units: F1 in percent (`mean ± std`, ddof=1) over completed seeds.",
        "- **common**: best validation-loss checkpoint scored on all 10,799 chronological test windows (`ad_predict(..., 'floating')` oracle threshold).",
        "- **native**: `Trainer` output on the 8,639-window stratified test split.",
        "",
    ]
    if use_display_name:
        md += [
            "| Method | n | Common RPA F1 | Common PA F1 | Native RPA F1 | Native PA F1 |",
            "|---|---|---|---|---|---|",
        ]
    else:
        md += [
            "| # | Study | Paper Name | n | common RPA F1 | common PA F1 | native RPA F1 | native PA F1 |",
            "|---|---|---|---|---|---|---|---|",
        ]
    for r in summary_rows:
        cells = []
        for scope in SCOPES:
            for mname in ("rpa_f1", "pa_f1"):
                key = "%s_%s" % (scope, mname)
                cells.append("%s ± %s" % (_fmt(r[key + "_mean"]), _fmt(r[key + "_std_ddof1"])))
        if use_display_name:
            md.append("| `%s` | %d | %s |" % (r["display_name"], r["seeds_completed"], " | ".join(cells)))
        else:
            md.append("| %d | `%s` | %s | %d | %s |" % (
                r["index"], r["study"], r["paper_name"], r["seeds_completed"], " | ".join(cells)
            ))

    if ref_summary:
        md += [
            "",
            "## Baseline Reference",
            "- CutAddPaste baseline (`result.json`, 10 seeds): common RPA F1 = %.2f ± %.2f, PA F1 = %.2f ± %.2f | native RPA F1 = %.2f ± %.2f, PA F1 = %.2f ± %.2f"
            % (
                ref_summary["v05_common_rpa_f1"]["mean"], ref_summary["v05_common_rpa_f1"]["std_ddof1"],
                ref_summary["v05_common_pa_f1"]["mean"], ref_summary["v05_common_pa_f1"]["std_ddof1"],
                ref_summary["v05_native_rpa_f1"]["mean"], ref_summary["v05_native_rpa_f1"]["std_ddof1"],
                ref_summary["v05_native_pa_f1"]["mean"], ref_summary["v05_native_pa_f1"]["std_ddof1"],
            ),
        ]
        if ref_summary["paper_table3"]:
            pt = ref_summary["paper_table3"]
            md.append("- Paper Table 3 (WADI): RPA F1 = %.2f ± %.2f, PA F1 = %.2f ± %.2f"
                      % (pt["rpa_f1"]["mean"], pt["rpa_f1"]["std"], pt["pa_f1"]["mean"], pt["pa_f1"]["std"]))

    if notes:
        md += ["", "## Notes"] + ["- " + n for n in notes]

    with open(os.path.join(output_dir, "results_summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    complete = all(len(agg[s]["seeds_completed"]) == len(seeds_requested) for s in study_ids)
    summary = {
        "status": "complete" if complete else "partial",
        "studies": list(study_ids),
        "seeds_requested": [int(s) for s in seeds_requested],
        "aggregate": agg,
        "per_run": per_run,
        "baseline_vs_v05": comparison,
        "reference": ref_summary,
        "notes": list(notes or []),
        "units": "F1 percent",
    }
    write_json(os.path.join(output_dir, "summary.json"), summary)
    return summary


def write_manifest(output_dir, extra=None):
    output_dir = str(output_dir)
    files = {}
    for root, _, names in os.walk(output_dir):
        for name in sorted(names):
            path = os.path.join(root, name)
            rel = os.path.relpath(path, output_dir).replace(os.sep, "/")
            if rel == MANIFEST_NAME or rel.endswith(".tmp"):
                continue
            files[rel] = {"sha256": sha256_file(path), "bytes": os.path.getsize(path)}
    all_specs = list(studies.STUDY_SPECS.items()) + list(studies.plan_d.PLAN_D_SPECS.items())
    manifest = {
        "task": "WADI-ablation",
        "protocol": dict(studies.LOCKED_V05),
        "studies": {k: v["function"] for k, v in all_specs},
        "files": files,
    }
    if extra:
        manifest.update(extra)
    write_json(os.path.join(output_dir, MANIFEST_NAME), manifest)
    return manifest


def verify_manifest(output_dir, study_ids=None, seeds=None, allow_partial=False):
    """Return a list of problems (empty list means all hashes and runs are valid)."""
    output_dir = str(output_dir)
    mp = os.path.join(output_dir, MANIFEST_NAME)
    if not os.path.isfile(mp):
        return ["MANIFEST.json missing"]
    manifest = read_json(mp)
    problems = []
    listed = set(manifest["files"].keys())

    for rel, info in manifest["files"].items():
        path = os.path.join(output_dir, rel)
        if not os.path.isfile(path):
            problems.append("missing file: %s" % rel)
        elif sha256_file(path) != info["sha256"]:
            problems.append("sha256 mismatch: %s" % rel)

    for root, _, names in os.walk(output_dir):
        for name in names:
            path = os.path.join(root, name)
            rel = os.path.relpath(path, output_dir).replace(os.sep, "/")
            if rel != MANIFEST_NAME and not rel.endswith(".tmp") and rel not in listed:
                problems.append("unlisted file: %s" % rel)

    for required in ("summary.json", "results_summary.csv", "results_summary.md", "results_per_run.csv"):
        if required not in listed:
            problems.append("missing summary file in manifest: %s" % required)

    for study_id in study_ids or []:
        for seed in seeds or []:
            prefix = "runs/%s/seed_%02d/" % (study_id, int(seed))
            if (prefix + "DONE") in listed:
                for art in REQUIRED_RUN_ARTIFACTS:
                    if (prefix + art) not in listed:
                        problems.append("missing run artifact: %s%s" % (prefix, art))
                m = read_json(os.path.join(output_dir, prefix + "metrics.json"))
                rm = read_json(os.path.join(output_dir, prefix + "run_manifest.json"))
                if m.get("study") != study_id or int(m.get("seed", -1)) != int(seed):
                    problems.append("identity mismatch in %smetrics.json" % prefix)
                if rm.get("status") != "done":
                    problems.append("run_manifest status != done in %s" % prefix)
                expected_fn = studies.get_study_spec(study_id)["function"]
                if rm.get("generator_function") != expected_fn:
                    problems.append("generator mismatch in %s: %s != %s"
                                    % (prefix, rm.get("generator_function"), expected_fn))
            elif (prefix + "failure.json") not in listed and not allow_partial:
                problems.append("run %s seed %d has neither DONE nor failure.json" % (study_id, int(seed)))

    return problems


def make_zip(output_dir, zip_path):
    """Package ``output_dir`` atomically into ``zip_path`` (must be outside ``output_dir``)."""
    out_resolved = Path(output_dir).resolve()
    zip_resolved = Path(zip_path).resolve()
    if out_resolved == zip_resolved or out_resolved in zip_resolved.parents:
        raise ValueError("zip_path must be outside output_dir")
    zip_resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_resolved.with_name(zip_resolved.name + ".tmp")
    names = []
    with zipfile.ZipFile(str(tmp_zip), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(p for p in out_resolved.rglob("*") if p.is_file()):
            if path.name.endswith(".tmp"):
                continue
            arc = (Path(out_resolved.name) / path.relative_to(out_resolved)).as_posix()
            zf.write(str(path), arcname=arc)
            names.append(arc)
    os.replace(str(tmp_zip), str(zip_resolved))
    return names
