"""Offline tests for the fast WADI pipeline (no model training, no GPU).

    python -m unittest experiments.wadi.test_fast_reproduction -v

Set WADI_ARCHIVED_RUNS to a directory holding the extracted archives of the 140 Kaggle runs
(``runs/<study>/seed_XX/{metrics.json,scores_*.npy,labels_*.npy}``) to replay the threshold
search against the stored Merlion results.
"""
import ast
import base64
import glob
import io
import json
import os
import re
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "experiments" / "wadi"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast import sweep as F  # noqa: E402


def merlion_counts(target, predict):
    """Literal port of merlion 1.1.1 ``accumulate_tsad_score`` (no early/delay buffers) on an integer index."""
    ys = np.asarray(target).astype(bool)
    yp = np.asarray(predict).astype(bool)
    ts = np.arange(len(ys))
    i_split = np.where(ys[1:] != ys[:-1])[0] + 1
    t = ts[0]
    is_anom = ys[0]
    c = dict(tp_anom=0, fn_anom=0, tp_pw=0, fn_pw=0, tp_adj=0, fn_adj=0, fp=0)
    for i in [*i_split, -1]:
        t_next = ts[i] + int(i == -1)
        j0 = np.searchsorted(ts, t, "left")
        jf = max(np.searchsorted(ts, t_next, "left"), j0 + 1)
        w = yp[j0:jf]
        if is_anom:
            c["tp_pw"] += int(w.sum())
            c["fn_pw"] += int((~w).sum())
            if not w.any():
                c["fn_anom"] += 1
                c["fn_adj"] += len(w)
            else:
                c["tp_anom"] += 1
                c["tp_adj"] += len(w)
        else:
            c["fp"] += int(w.sum())
        t = t_next
        is_anom = not is_anom
    return c


def f1(tp, fp, fn):
    p = 0.0 if tp + fp == 0 else tp / (tp + fp)
    r = 0.0 if tp + fn == 0 else tp / (tp + fn)
    return 0.0 if p == 0 or r == 0 else 2 * p * r / (p + r)


def reference_best(target, scores):
    """The original ad_floating selection loop, scored with ``merlion_counts``."""
    z = F.z_score(np.array(scores))
    fs = {"rpa": [], "pa": [], "pw": []}
    for nu in np.arange(-3, 3, 0.01):
        c = merlion_counts(target, np.int64(z > nu))
        fs["rpa"].append(f1(c["tp_anom"], c["fp"], c["fn_anom"]))
        fs["pa"].append(f1(c["tp_adj"], c["fp"], c["fn_adj"]))
        fs["pw"].append(f1(c["tp_pw"], c["fp"], c["fn_pw"]))
    return {k: (int(np.nanargmax(v)), v[int(np.nanargmax(v))]) for k, v in fs.items()}


def fast_best(target, scores):
    tab, idx = F.best_indices(target, scores, with_affiliation=False)
    out = {}
    for k in ("rpa", "pa", "pw"):
        tp, fn = tab[k]
        out[k] = (idx[k], float(F._f1(tp, tab["num_fp"], fn)[2][idx[k]]))
    return out


def make_labels(rng, n, k, edge=False):
    y = np.zeros(n)
    for _ in range(k):
        s = rng.randint(0, n - 5)
        y[s:s + rng.randint(1, 40)] = 1
    if edge:
        y[:3] = 1
        y[-2:] = 1
    return y


class TestSweepEquivalence(unittest.TestCase):
    def test_random_cases_match_reference_loop(self):
        rng = np.random.RandomState(0)
        for case in range(40):
            n = rng.randint(50, 600)
            y = make_labels(rng, n, rng.randint(1, 6), edge=case % 3 == 0)
            s = rng.rand(n).astype(np.float32)
            if case % 4 == 1:
                s = np.round(s * 7).astype(np.float32) / 7      # heavy ties
            if case % 5 == 2:
                s = s.astype(np.float64)
            s[y == 1] += np.float32(rng.rand() * 0.5)
            self.assertEqual(fast_best(y, s), reference_best(y, s), "case %d" % case)

    def test_scores_on_threshold_grid(self):
        # z-scores falling exactly on/near grid points exercise the float32 comparison rule
        rng = np.random.RandomState(1)
        n = 400
        y = make_labels(rng, n, 4)
        z = np.round(rng.uniform(-3, 3, n), 2).astype(np.float32)
        self.assertEqual(fast_best(y, z), reference_best(y, z))

    def test_constant_and_no_anomaly(self):
        y = np.zeros(100)
        y[40:50] = 1
        s = np.full(100, 0.3, dtype=np.float32)
        self.assertEqual(fast_best(y, s), reference_best(y, s))
        y0 = np.zeros(100)
        s0 = np.random.RandomState(2).rand(100).astype(np.float32)
        self.assertEqual(fast_best(y0, s0), reference_best(y0, s0))

    def test_nan_scores_fall_back(self):
        s = np.array([np.nan, 0.1, 0.2], dtype=np.float32)
        self.assertIsNone(F.count_tables(np.array([0, 1, 0]), s))


@unittest.skipUnless(os.environ.get("WADI_ARCHIVED_RUNS"), "set WADI_ARCHIVED_RUNS to replay archived runs")
class TestArchivedRuns(unittest.TestCase):
    def test_replay_stored_merlion_metrics(self):
        dirs = [os.path.dirname(p) for p in glob.glob(os.path.join(os.environ["WADI_ARCHIVED_RUNS"],
                                                                     "**", "DONE"), recursive=True)]
        self.assertGreater(len(dirs), 0)
        for d in dirs:
            m = json.load(open(os.path.join(d, "metrics.json")))
            for split in ("common", "native"):
                s = np.load(os.path.join(d, "scores_%s.npy" % split)).astype(np.float32)
                y = np.load(os.path.join(d, "labels_%s.npy" % split))
                tab, idx = F.best_indices(y, s, with_affiliation=False)
                for k in ("rpa", "pa", "pw"):
                    tp, fn = tab[k]
                    p, r, f = F._f1(tp, tab["num_fp"], fn)
                    self.assertEqual(100 * f[idx[k]], m[split][k + "_f1"], (d, split, k))
                    self.assertEqual(100 * p[idx[k]], m[split][k + "_precision"], (d, split, k))


class TestDriverSummary(unittest.TestCase):
    def test_summary_and_manifest_roundtrip(self):
        from fast import driver as D
        with tempfile.TemporaryDirectory() as out:
            methods, seeds = ["CutAddPaste", "Cutout"], [2, 3]
            for mi, m in enumerate(methods):
                for s in seeds:
                    rd = os.path.join(out, "runs", D.METHODS[m], "seed_%02d" % s)
                    os.makedirs(rd)
                    common = {"rpa_f1": 20.0 + s + mi, "pa_f1": 60.0 - s, "pw_f1": 1.0, "aff_f1": 70.0,
                              "roc_auc": 0.6, "pr_auc": 0.2}
                    json.dump({"study": D.METHODS[m], "seed": s, "common": common,
                               "native": {"rpa_f1": 1.0, "pa_f1": 2.0}, "best_epoch": 5,
                               "final_train_loss": 0.6931 if mi else 0.01, "collapsed": bool(mi), "epochs": 50},
                              open(os.path.join(rd, "metrics.json"), "w"))
                    json.dump({"status": "done", "elapsed_seconds": 100.0,
                               "generator_function": __import__("ablation.studies", fromlist=["x"])
                               .get_study_spec(D.METHODS[m])["function"]},
                              open(os.path.join(rd, "run_manifest.json"), "w"))
                    for name in ("run_key.json", "train.log", "scores_common.npy", "labels_common.npy",
                                 "scores_native.npy", "labels_native.npy", "best_network.pth", "DONE"):
                        open(os.path.join(rd, name), "w").write("x")
            summary, md = D.summarize(out, methods, seeds)
            row = summary["methods"][0]
            self.assertAlmostEqual(row["rpa_f1_mean"], 22.5)
            self.assertAlmostEqual(row["rpa_f1_std"], np.std([22, 23], ddof=1))
            self.assertEqual(summary["methods"][1]["collapsed"], 2)
            self.assertIn("| CutAddPaste | 2 |", md)
            zip_path = os.path.join(tempfile.gettempdir(), "fast_summary_test.zip")
            self.assertEqual(D.package(out, zip_path, methods, seeds, {"t": 1}), [])
            os.remove(zip_path)


class TestAcceptance(unittest.TestCase):
    ARCHIVED = REPO_ROOT / "experiments" / "wadi" / "fast" / "archived_v05.json"

    def _write(self, out, better, key=None):
        from fast import driver as D
        from ablation import studies as ST
        archived = json.load(open(self.ARCHIVED))
        rng = np.random.RandomState(0)
        for m in D.METHODS:
            paper = D.PAPER_TABLE3_WADI[m]
            for s in (2, 3, 4):
                rd = os.path.join(out, "runs", D.METHODS[m], "seed_%02d" % s)
                os.makedirs(rd)
                ref = archived["runs"][D.METHODS[m]][str(s)]
                ctrl = {"rpa_f1": ref["rpa_f1"], "pa_f1": ref["pa_f1"], "pw_f1": 0, "aff_f1": 0,
                        "roc_auc": 0.55, "pr_auc": 0.10, "saturated_fraction": 0.3}
                gain = 0.02 + 0.005 * rng.rand()
                if better:   # closer to paper and better ranking
                    prim = dict(ctrl, rpa_f1=max(paper[0], ctrl["rpa_f1"]) if m == "CutAddPaste" else paper[0],
                                pa_f1=paper[2], roc_auc=0.55 + gain, pr_auc=0.11)
                else:
                    prim = dict(ctrl, roc_auc=0.55 - gain, pr_auc=0.09)
                json.dump({"study": D.METHODS[m], "seed": s, "common": ctrl, "native": {},
                           "rules": {"val_loss": ctrl, "last10_median": prim},
                           "epoch_score_consistency_max_abs_diff": 0.0, "best_epoch": 5,
                           "final_train_loss": 0.01, "collapsed": False, "epochs": 50,
                           "timings_seconds": {"train": 100.0, "epoch_scoring": 5.0}},
                          open(os.path.join(rd, "metrics.json"), "w"))
                json.dump({"status": "done", "elapsed_seconds": 120.0,
                           "generator_function": ST.get_study_spec(D.METHODS[m])["function"]},
                          open(os.path.join(rd, "run_manifest.json"), "w"))
                if key is not None:
                    json.dump(dict(key, study=D.METHODS[m], seed=s, epochs_override=None, engine=D.ENGINE_VERSION),
                              open(os.path.join(rd, "run_key.json"), "w"))
                open(os.path.join(rd, "DONE"), "w").write("ok")

    def test_go_and_no_go(self):
        from fast import driver as D
        for better, eq, go in ((True, True, True), (False, True, False), (True, False, False)):
            with tempfile.TemporaryDirectory() as out:
                self._write(out, better)
                rep = D.acceptance(out, list(D.METHODS), [2, 3, 4], {"bit_identical": eq}, str(self.ARCHIVED))
                self.assertEqual(rep["runs"], 21)
                self.assertEqual(rep["go"], go, rep["checks"])
                self.assertTrue(rep["official_rule_matches_archived_runs"].startswith("21/21"))
                if better:
                    self.assertLess(rep["paper_deviation"]["proposed"], rep["paper_deviation"]["official"])
                    self.assertGreater(rep["delta_roc_auc"]["lower95"], 0)
                summary, md = D.summarize(out, list(D.METHODS), [2, 3, 4])
                self.assertEqual(summary["rules"], ["last10_median", "val_loss"])
                self.assertIn("median score over epochs 41-50", md)
                self.assertAlmostEqual(D.runtime_report(out, list(D.METHODS), [2, 3, 4])["total_hours"],
                                       21 * 120 / 3600)

    def test_reuse_pilot_runs_only_when_verified(self):
        from fast import driver as D
        from ablation import orchestrate as O
        key = {"bundle": "abc", "torch": "1.7.1+cu110", "gpu": "Tesla T4", "data": {"x": "y"}}
        with tempfile.TemporaryDirectory() as root:
            pilot = os.path.join(root, "input", "wadi_fast_pilot")
            self._write(pilot, True, key=key)
            O.write_manifest(pilot)
            tampered = os.path.join(pilot, "runs", "s3_cutout", "seed_03", "metrics.json")
            open(tampered, "a").write(" ")
            full = os.path.join(root, "full")
            imported, skipped = D.import_runs(os.path.join(root, "input"), full, list(D.METHODS), range(2, 12), key)
            self.assertEqual(len(imported), 20)
            self.assertEqual([(m, s) for m, s, _ in skipped], [("Cutout", 3)])
            other = dict(key, gpu="Tesla P100-PCIE-16GB")
            again, skipped2 = D.import_runs(os.path.join(root, "input"), os.path.join(root, "f2"),
                                            list(D.METHODS), range(2, 12), other)
            self.assertEqual(again, [])
            self.assertEqual(len(skipped2), 21)

    def test_archived_reference_matches_summary(self):
        ref = json.load(open(REPO_ROOT / "experiments" / "wadi" / "fast" / "archived_v05.json"))["runs"]
        cap = [ref["s0_cap_v05"][str(s)]["rpa_f1"] for s in range(2, 12)]
        self.assertAlmostEqual(float(np.mean(cap)), 26.69, places=2)   # ablation_summary.json, CutAddPaste RPA


class TestNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.wadi import build_ablation_notebook as B
        if not B.is_v05_generator():
            raise unittest.SkipTest(B.V05_SKIP_REASON)
        from experiments.wadi import build_fast_notebook as NB
        cls.NB = NB
        cls.nb = NB.build_notebook_dict()

    def test_deterministic_and_current(self):
        a = self.NB.B.notebook_bytes(self.nb)
        b = self.NB.B.notebook_bytes(self.NB.build_notebook_dict())
        self.assertEqual(a, b)
        target = REPO_ROOT / self.NB.NOTEBOOK_REL
        if target.is_file():
            self.assertEqual(target.read_bytes(), a, "notebook is stale; rebuild it")

    def test_cells_parse_and_names_are_clean(self):
        internal = re.compile(r"Plan ?D|\bW0\d\b|\bC0\d\b|\bR0\d\b|\bV0\d\b|s\d_[a-z]|d\d_[a-z]|sensitivity", re.I)
        for cell in self.nb["cells"]:
            src = "".join(cell["source"])
            if cell["cell_type"] == "code":
                ast.parse(src)
            visible = src if cell["cell_type"] == "markdown" else re.sub(r'PAYLOAD_B64 = \((.|\n)*?\n\)', "", src)
            self.assertIsNone(internal.search(visible), visible[:200])
        settings = "".join(self.nb["cells"][2]["source"])
        self.assertEqual(sorted(re.findall(r"^(\w+) =", settings, re.M)), ["METHODS", "MODE", "SEEDS"])

    def test_bundle_extracts_with_fast_package(self):
        src = "".join(self.nb["cells"][4]["source"])
        sha = re.search(r'PAYLOAD_SHA256 = "([0-9a-f]+)"', src).group(1)
        b64 = "".join(re.findall(r'^    "([A-Za-z0-9+/=]+)"$', src, re.M))
        raw = base64.b64decode(b64)
        import hashlib
        self.assertEqual(hashlib.sha256(raw).hexdigest(), sha)
        names = tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz").getnames()
        for need in ("experiments/wadi/fast/engine.py", "experiments/wadi/fast/run_fast.py",
                     "experiments/wadi/fast/sweep.py", "experiments/wadi/fast/driver.py",
                     "experiments/wadi/ablation/run_one.py", "dataloader/generate_negative.py",
                     "experiments/wadi/result.json"):
            self.assertIn(need, names)

    def test_child_code_is_python38_compatible(self):
        for path in (REPO_ROOT / "experiments" / "wadi" / "fast").glob("*.py"):
            ast.parse(path.read_text(encoding="utf-8"), feature_version=(3, 8))


if __name__ == "__main__":
    unittest.main()
