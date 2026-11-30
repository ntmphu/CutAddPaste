"""Notebook-side driver: data cache, equivalence gate, resumable run loop, summary and packaging."""
import csv
import json
import math
import os
import time
from collections import OrderedDict

from ablation import orchestrate as O

ENGINE_VERSION = "fast-2"
METHODS = OrderedDict([                     # Table 3 name -> generator study in ablation/studies.py
    ("CutAddPaste", "s0_cap_v05"),
    ("PointAdd", "s1_pointadd"),
    ("TrendAdd", "s2_trendadd"),
    ("Cutout", "s3_cutout"),
    ("Same-CutPaste", "s4_same_cutpaste"),
    ("Diff-CutPaste", "s5_diff_cutpaste"),
    ("SameCAP", "s6_samecap"),
])
PAPER_TABLE3_WADI = {                       # mean, std over 10 runs (RPA F1, PA F1), KDD'24 Table 3
    "CutAddPaste": (26.58, 3.47, 65.20, 10.15), "PointAdd": (7.18, 4.11, 34.04, 16.24),
    "TrendAdd": (14.65, 5.81, 76.31, 5.15), "Cutout": (11.87, 8.70, 35.59, 11.05),
    "Same-CutPaste": (9.60, 8.10, 34.29, 14.39), "Diff-CutPaste": (23.36, 5.83, 59.57, 5.43),
    "SameCAP": (19.83, 7.61, 50.46, 16.40),
}
EXPECT_WINDOWS = "8639,2160,10799"


def run_cmd(py, payload, *args):
    return [py, os.path.join(payload, "experiments", "wadi", "fast", "run_fast.py")] + [str(x) for x in args] \
        + ["--payload", payload]


def build_cache(py, env, payload, data_root, cache_dir, log_dir):
    stamp = os.path.join(cache_dir, "CACHE.json")
    if os.path.isfile(stamp):
        print("Reusing array cache", cache_dir)
        return O.read_json(stamp)
    O.run_logged(run_cmd(py, payload, "cache", "--cache", cache_dir, "--data-root", data_root),
                 data_root, env, os.path.join(log_dir, "cache.log"))
    return O.read_json(stamp)


def equivalence_gate(py, env, payload, cache_dir, out_path, method="CutAddPaste", seed=2, epochs=3, device="cuda"):
    O.run_logged(run_cmd(py, payload, "equivalence", "--cache", cache_dir, "--study", METHODS[method],
                         "--seed", seed, "--epochs", epochs, "--device", device, "--out", out_path),
                 os.path.dirname(out_path), env, out_path.replace(".json", ".log"))
    return O.read_json(out_path)


def run_all(py, env, payload, cache_dir, output_dir, work_dir, methods, seeds, key_extra,
            device="cuda", epochs=None, resume=True, after_seed=None):
    schedule = [(m, s) for s in seeds for m in methods]
    results, t_start, fresh_times = [], time.time(), []
    for step, (method, seed) in enumerate(schedule, 1):
        study = METHODS[method]
        rd = O.run_dir_for(output_dir, study, seed)
        os.makedirs(rd, exist_ok=True)
        key = dict(key_extra, study=study, seed=int(seed), epochs_override=epochs, engine=ENGINE_VERSION)
        kp, dp = os.path.join(rd, "run_key.json"), os.path.join(rd, "DONE")
        if resume and os.path.isfile(dp) and os.path.isfile(kp) and O.read_json(kp) == key:
            print("[%d/%d] %s seed %d: already done" % (step, len(schedule), method, seed))
            results.append({"method": method, "seed": seed, "status": "done"})
        else:
            if os.path.isfile(dp):
                os.remove(dp)
            O.write_json(kp, key)
            args = ["run", "--cache", cache_dir, "--study", study, "--seed", seed, "--out", rd, "--device", device]
            args += ["--epochs", epochs] if epochs else ["--expect-windows", EXPECT_WINDOWS]
            t0 = time.time()
            last = []
            try:
                O.run_logged(run_cmd(py, payload, *args), work_dir, env, os.path.join(rd, "train.log"),
                             on_line=lambda ln: last.append(ln) if ln.startswith("RESULT") else None)
                status = "done"
            except Exception as exc:
                status = "failed: %s" % exc
            fresh_times.append(time.time() - t0)
            remaining = len(schedule) - step
            eta = remaining * sum(fresh_times) / len(fresh_times) / 3600
            print("[%d/%d] %s seed %d: %s | %.0fs | ETA %.1fh | %s" % (
                step, len(schedule), method, seed, status, fresh_times[-1], eta, last[-1].strip() if last else ""))
            results.append({"method": method, "seed": seed, "status": status})
        if after_seed and (step == len(schedule) or schedule[step][1] != seed):
            after_seed()
    print("Loop finished in %.2fh" % ((time.time() - t_start) / 3600))
    return results


def _ms(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan"), 0
    mean = sum(vals) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1)) if n > 1 else float("nan")
    return mean, sd, n


def _welch_t(mean, sd, n, p_mean, p_sd, p_n=10):
    if n < 2 or math.isnan(sd):
        return float("nan")
    return (mean - p_mean) / math.sqrt(sd ** 2 / n + p_sd ** 2 / p_n)


PRIMARY_RULE, CONTROL_RULE = "last10_median", "val_loss"
RULE_LABELS = OrderedDict([
    (PRIMARY_RULE, "Proposed: median score over epochs 41-50 (no labels used for model selection)"),
    (CONTROL_RULE, "Official code: checkpoint with the lowest loss on the labelled validation windows"),
    ("last10_mean", "Secondary (descriptive): mean score over epochs 41-50"),
    ("last_epoch", "Secondary (descriptive): epoch 50"),
])


def rule_metrics(m, rule):
    if rule in m.get("rules", {}):
        return m["rules"][rule]
    if rule == CONTROL_RULE:
        return m["common"]
    return None


def _load_runs(output_dir, methods, seeds):
    runs = []
    for method in methods:
        for seed in seeds:
            rd = O.run_dir_for(output_dir, METHODS[method], seed)
            if os.path.isfile(os.path.join(rd, "DONE")):
                m = O.read_json(os.path.join(rd, "metrics.json"))
                m["_seconds"] = O.read_json(os.path.join(rd, "run_manifest.json"))["elapsed_seconds"]
                runs.append((method, seed, m))
    return runs


def summarize(output_dir, methods, seeds, notes=(), rules=None):
    runs = _load_runs(output_dir, methods, seeds)
    rules = [r for r in (rules or RULE_LABELS) if any(rule_metrics(m, r) for _, _, m in runs)] or [CONTROL_RULE]
    per_run, rows = [], []
    for method, seed, m in runs:
        for rule in rules:
            c = rule_metrics(m, rule)
            if c is None:
                continue
            per_run.append(OrderedDict([
                ("rule", rule), ("method", method), ("seed", seed), ("rpa_f1", c["rpa_f1"]), ("pa_f1", c["pa_f1"]),
                ("pw_f1", c["pw_f1"]), ("aff_f1", c["aff_f1"]), ("roc_auc", c["roc_auc"]), ("pr_auc", c["pr_auc"]),
                ("roc_auc_within", c.get("roc_auc_within")), ("roc_auc_beyond", c.get("roc_auc_beyond")),
                ("beyond_train_zero_fraction", c.get("beyond_train_zero_fraction")),
                ("best_epoch", m["best_epoch"]), ("final_train_loss", m["final_train_loss"]),
                ("collapsed", m["collapsed"]), ("epochs", m["epochs"]), ("seconds", m["_seconds"]),
            ]))
    for rule in rules:
        for method in methods:
            done = [r for r in per_run if r["method"] == method and r["rule"] == rule]
            row = OrderedDict([("rule", rule), ("method", method), ("runs", len(done))])
            for k in ("rpa_f1", "pa_f1", "roc_auc", "pr_auc", "aff_f1"):
                mean, sd, _ = _ms([r[k] for r in done])
                row[k + "_mean"], row[k + "_std"] = mean, sd
            row["collapsed"] = sum(1 for r in done if r["collapsed"])
            row["mean_seconds"] = _ms([r["seconds"] for r in done])[0]
            p = PAPER_TABLE3_WADI[method]
            row.update(paper_rpa=p[0], paper_rpa_std=p[1], paper_pa=p[2], paper_pa_std=p[3],
                       t_rpa=_welch_t(row["rpa_f1_mean"], row["rpa_f1_std"], len(done), p[0], p[1]),
                       t_pa=_welch_t(row["pa_f1_mean"], row["pa_f1_std"], len(done), p[2], p[3]))
            rows.append(row)

    for name, data in (("results_per_run.csv", per_run), ("results_summary.csv", rows)):
        with open(os.path.join(output_dir, name), "w", newline="", encoding="utf-8") as fh:
            if data:
                w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
                w.writeheader()
                w.writerows(data)
    lines = ["# WADI — Table 3 ablation reproduction", "",
             "RPA/PA F1 in %, mean ± std (ddof=1) over seeds; paper = KDD'24 Table 3 (10 runs).",
             "t = Welch t of our mean vs the paper mean (|t| < 2.1 ≈ not distinguishable at 5 %).",
             "All rules are evaluated on the same training runs."]
    for rule in rules:
        lines += ["", "## " + RULE_LABELS.get(rule, rule), "",
                  "| Method | Runs | RPA F1 | Paper | t | PA F1 | Paper | t | ROC-AUC | PR-AUC | Collapsed |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in (x for x in rows if x["rule"] == rule):
            lines.append("| %s | %d | %.2f ± %.2f | %.2f ± %.2f | %+.2f | %.2f ± %.2f | %.2f ± %.2f | %+.2f | %.3f | %.3f | %d |" % (
                r["method"], r["runs"], r["rpa_f1_mean"], r["rpa_f1_std"], r["paper_rpa"], r["paper_rpa_std"],
                r["t_rpa"], r["pa_f1_mean"], r["pa_f1_std"], r["paper_pa"], r["paper_pa_std"], r["t_pa"],
                r["roc_auc_mean"], r["pr_auc_mean"], r["collapsed"]))
    lines += [""] + ["- " + n for n in notes]
    md = "\n".join(lines) + "\n"
    with open(os.path.join(output_dir, "results_summary.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    summary = {"rules": rules, "methods": rows, "runs": per_run, "notes": list(notes)}
    O.write_json(os.path.join(output_dir, "summary.json"), summary)
    return summary, md


MIN_MEAN_DELTA_ROC = 0.01                  # smallest paired ROC-AUC gain considered meaningful


def _paired(deltas):
    """Mean, sd and one-sided 95 % lower bound (paired t) of a list of differences."""
    n = len(deltas)
    mean, sd, _ = _ms(deltas)
    if n < 2 or math.isnan(sd):
        return mean, sd, float("nan")
    from scipy.stats import t
    return mean, sd, mean - t.ppf(0.95, n - 1) * sd / math.sqrt(n)


def paper_deviation(per_method):
    """Mean over methods and {RPA, PA} of |our mean - paper mean| / paper std (Table 3, WADI)."""
    terms = []
    for meth, (rpa, pa) in per_method.items():
        p = PAPER_TABLE3_WADI[meth]
        terms += [abs(rpa - p[0]) / p[1], abs(pa - p[2]) / p[3]]
    return sum(terms) / len(terms) if terms else float("nan")


def acceptance(output_dir, methods, seeds, equivalence, archived_path, name="acceptance"):
    """Locked acceptance criteria (FAST_REPRODUCTION_REPORT.md, section 7). Used for the pilot and the final run."""
    archived = O.read_json(archived_path)["runs"]
    runs = [(meth, seed, rule_metrics(m, PRIMARY_RULE), rule_metrics(m, CONTROL_RULE), m)
            for meth, seed, m in _load_runs(output_dir, methods, seeds)]
    n = len(runs)
    d_roc = [p["roc_auc"] - c["roc_auc"] for _, _, p, c, _ in runs]
    d_ap = [p["pr_auc"] - c["pr_auc"] for _, _, p, c, _ in runs]
    cap = [(p, c) for meth, _, p, c, _ in runs if meth == "CutAddPaste"]
    roc_mean, roc_sd, roc_lb = _paired(d_roc)
    ap_mean, ap_sd, ap_lb = _paired(d_ap)
    cap_d_rpa = _ms([p["rpa_f1"] - c["rpa_f1"] for p, c in cap])[0]
    cap_d_roc = _ms([p["roc_auc"] - c["roc_auc"] for p, c in cap])[0]
    cap_d_ap = _ms([p["pr_auc"] - c["pr_auc"] for p, c in cap])[0]

    def table(i):
        out = OrderedDict()
        for meth in methods:
            sel = [r[i] for r in runs if r[0] == meth]
            if sel:
                out[meth] = (_ms([x["rpa_f1"] for x in sel])[0], _ms([x["pa_f1"] for x in sel])[0])
        return out
    dev_p, dev_c = paper_deviation(table(2)), paper_deviation(table(3))
    det_p = sum(1 for r in runs if r[2]["roc_auc"] < 0.5)
    det_c = sum(1 for r in runs if r[3]["roc_auc"] < 0.5)
    consistent = n > 0 and all(r[4]["epoch_score_consistency_max_abs_diff"] == 0.0 for r in runs)
    reproduced = sum(1 for meth, seed, _, c, _ in runs
                     if abs(c["rpa_f1"] - archived[METHODS[meth]][str(seed)]["rpa_f1"]) < 1e-6
                     and abs(c["pa_f1"] - archived[METHODS[meth]][str(seed)]["pa_f1"]) < 1e-6)

    def mean_of(i, key):
        return _ms([r[i].get(key) for r in runs])[0]
    checks = OrderedDict([
        ("G1 equivalence: fast and original trainers bit-identical in this session; per-epoch scores consistent",
         bool(equivalence.get("bit_identical")) and consistent),
        ("G2a ROC-AUC: mean paired gain >= %.2f and one-sided 95%% lower bound > 0" % MIN_MEAN_DELTA_ROC,
         roc_mean >= MIN_MEAN_DELTA_ROC and roc_lb > 0),
        ("G2b PR-AUC: mean paired change >= 0", ap_mean >= 0),
        ("G2c CutAddPaste: mean paired change in RPA F1 >= 0 and in ROC-AUC >= 0", cap_d_rpa >= 0 and cap_d_roc >= 0),
        ("G3 detection collapse (ROC-AUC < 0.5): no more runs than the official rule", det_p <= det_c),
        ("G4 paper fidelity: normalised |RPA, PA - Table 3| deviation decreases", dev_p < dev_c),
    ])
    report = OrderedDict([
        ("name", name), ("runs", n), ("seeds", list(seeds)),
        ("delta_roc_auc", {"mean": roc_mean, "sd": roc_sd, "lower95": roc_lb}),
        ("delta_pr_auc", {"mean": ap_mean, "sd": ap_sd, "lower95": ap_lb}),
        ("cutaddpaste_delta", {"rpa_f1": cap_d_rpa, "roc_auc": cap_d_roc, "pr_auc": cap_d_ap, "runs": len(cap)}),
        ("paper_deviation", {"proposed": dev_p, "official": dev_c}),
        ("detection_collapse", {"proposed": det_p, "official": det_c}),
        ("optimization_collapse_both_rules", sum(1 for r in runs if r[4]["final_train_loss"] > 0.69)),
        ("saturated_fraction_mean", {"proposed": mean_of(2, "saturated_fraction"),
                                     "official": mean_of(3, "saturated_fraction")}),
        ("beyond_train_zero_fraction_mean", {"proposed": mean_of(2, "beyond_train_zero_fraction"),
                                             "official": mean_of(3, "beyond_train_zero_fraction")}),
        ("roc_auc_within_train_range_mean", {"proposed": mean_of(2, "roc_auc_within"),
                                             "official": mean_of(3, "roc_auc_within")}),
        ("official_rule_matches_archived_runs", "%d/%d (descriptive; CUDA is not deterministic across sessions)"
         % (reproduced, n)),
        ("checks", checks), ("go", all(checks.values())),
    ])
    O.write_json(os.path.join(output_dir, name + ".json"), report)
    return report


def import_runs(search_root, output_dir, methods, seeds, key_extra):
    """Copy completed runs from an attached earlier output (e.g. the pilot) when their run key matches exactly.

    Each imported file is checked against the source MANIFEST.json; mismatching or incomplete runs are skipped.
    """
    import shutil
    imported, skipped = [], []
    for manifest_path in sorted(glob_files(search_root, "MANIFEST.json")):
        src = os.path.dirname(manifest_path)
        files = O.read_json(manifest_path).get("files", {})
        for method in methods:
            for seed in seeds:
                rel = os.path.relpath(O.run_dir_for(src, METHODS[method], seed), src).replace(os.sep, "/")
                src_rd, dst_rd = os.path.join(src, rel), O.run_dir_for(output_dir, METHODS[method], seed)
                if not os.path.isfile(os.path.join(src_rd, "DONE")) or os.path.isfile(os.path.join(dst_rd, "DONE")):
                    continue
                key = dict(key_extra, study=METHODS[method], seed=int(seed), epochs_override=None, engine=ENGINE_VERSION)
                ok = os.path.isfile(os.path.join(src_rd, "run_key.json")) and O.read_json(
                    os.path.join(src_rd, "run_key.json")) == key
                names = [f for f in files if f.startswith(rel + "/")]
                ok = ok and names and all(O.sha256_file(os.path.join(src, f)) == files[f]["sha256"] for f in names)
                if not ok:
                    skipped.append((method, seed, src))
                    continue
                if os.path.isdir(dst_rd):
                    shutil.rmtree(dst_rd)
                shutil.copytree(src_rd, dst_rd)
                imported.append((method, seed))
    return imported, skipped


def glob_files(root, name):
    out = []
    for dirpath, _, names in os.walk(root):
        if name in names:
            out.append(os.path.join(dirpath, name))
    return out


def runtime_report(output_dir, methods, seeds):
    runs = _load_runs(output_dir, methods, seeds)
    t = [O.read_json(os.path.join(O.run_dir_for(output_dir, METHODS[m], s), "metrics.json"))["timings_seconds"]
         for m, s, _ in runs]
    keys = ("process_start_and_cache_load", "data_generator", "train", "epoch_scoring", "scoring",
            "threshold_sweep", "io")
    return OrderedDict([("runs", len(runs)), ("total_hours", sum(m["_seconds"] for *_, m in runs) / 3600),
                        ("mean_seconds_per_run", _ms([m["_seconds"] for *_, m in runs])[0])]
                       + [("mean_" + k, _ms([x.get(k) for x in t])[0]) for k in keys])


def package(output_dir, zip_path, methods, seeds, extra, allow_partial=False):
    O.write_manifest(output_dir, extra=extra)
    problems = O.verify_manifest(output_dir, [METHODS[m] for m in methods], seeds, allow_partial=allow_partial)
    O.make_zip(output_dir, zip_path)
    return problems
