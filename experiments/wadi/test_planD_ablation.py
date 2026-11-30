"""Offline unit, synthetic RNG/mutation, resume, merge, and notebook tests for Plan D.

Runs completely offline with zero model training and without modifying
``conf/cut_add_paste/WADI_Configs.py`` or ``dataloader/generate_negative.py``.
"""
import ast
import base64
import copy
import hashlib
import importlib.util
import io
import json
import random
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
WADI_EXP_DIR = REPO_ROOT / "experiments" / "wadi"
for _p in (str(WADI_EXP_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ablation import orchestrate as O, plan_d as PD, studies as ST
from experiments.wadi import build_ablation_notebook as B, build_planD_notebook as PB


def _load_generate_negative():
    path = REPO_ROOT / "dataloader" / "generate_negative.py"
    spec = importlib.util.spec_from_file_location("cutaddpaste_generate_negative", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GN = _load_generate_negative()


def _state_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(_state_equal(x, y) for x, y in zip(a, b))
    return a == b


class TestPlanDRegistryAndInvariants(unittest.TestCase):
    def test_plan_d_registry_and_manifest_70_runs(self):
        self.assertEqual(len(PD.PLAN_D_IDS), 7)
        self.assertEqual(
            PD.PLAN_D_IDS,
            [
                "d1_cap_wd5e4",
                "d2_pointadd_wd5e4",
                "d3_samecp_wd5e4",
                "d4_cap_copy",
                "d5_samecap_copy",
                "d6_samecp_r16",
                "d7_diffcp_r16",
            ],
        )
        self.assertEqual(ST.resolve_studies("plan_d"), PD.PLAN_D_IDS)
        self.assertEqual(PD.SESSION_SEEDS[1], [2, 3, 4, 5, 6])
        self.assertEqual(PD.SESSION_SEEDS[2], [7, 8, 9, 10, 11])

        # Verify single-factor isolation: each study changes at most one factor
        for sid in PD.PLAN_D_IDS:
            spec = ST.get_study_spec(sid)
            changed = (
                int(bool(spec.get("overrides")))
                + int(bool(spec.get("copy_cut_data")))
                + int(spec.get("factor") == "min_radius")
            )
            self.assertEqual(changed, 1, f"{sid} should isolate exactly 1 factor")

        manifest_path = WADI_EXP_DIR / "planD_manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["budget"]["max_full_runs"], 70)
        self.assertEqual(manifest["budget"]["planned_full_runs"], 70)
        self.assertTrue(manifest["budget"]["execution_order"].startswith("seed_first"))
        self.assertEqual(len(manifest["runs"]), 70)
        s1 = [r for r in manifest["runs"] if r["session"] == 1]
        s2 = [r for r in manifest["runs"] if r["session"] == 2]
        self.assertEqual(len(s1), 35)
        self.assertEqual(len(s2), 35)
        # Strict seed-first ordering: all 7 studies per seed
        expected_seed_first = [(sid, s) for s in range(2, 12) for sid in PD.PLAN_D_IDS]
        self.assertEqual([(r["study_id"], r["seed"]) for r in manifest["runs"]], expected_seed_first)

        # Statistical analysis plan invariants (Items 1-4)
        inv = manifest["locked_v05_invariants"]
        self.assertIn("floating", inv["oracle_threshold_evaluation"])
        self.assertIn("test labels", inv["oracle_threshold_evaluation"])

        sap = manifest["statistical_analysis_plan"]
        self.assertEqual(sap["primary_outcome"]["metric"], "common_rpa_f1")
        self.assertIn("Holm-Bonferroni", sap["primary_outcome"]["multiplicity_adjustment"])
        self.assertIn("7", sap["primary_outcome"]["multiplicity_adjustment"])

        ksec = sap["key_secondary_outcome"]
        self.assertEqual(ksec["metric_group"], "collapse_rates")
        self.assertEqual(
            set(ksec["separate_collapse_definitions"].keys()),
            {"optimization_collapse", "detection_collapse", "composite_collapse"},
        )
        self.assertIn("Separate Holm-Bonferroni", ksec["multiplicity_adjustment"])

        c01_r03 = sap["c01_vs_r03_component_contrast"]
        self.assertIs(c01_r03["is_pure_add_trend_only"], False)
        self.assertGreaterEqual(len(c01_r03["verified_code_differences_beyond_add_trend"]), 3)

    @unittest.skipUnless(B.is_v05_generator(), B.V05_SKIP_REASON)
    def test_v05_generate_negative_and_configs_untouched(self):
        v05_ref = json.loads((WADI_EXP_DIR / "result.json").read_text(encoding="utf-8"))
        gn_path = REPO_ROOT / "dataloader" / "generate_negative.py"
        gn_sha = hashlib.sha256(gn_path.read_bytes()).hexdigest()
        self.assertEqual(gn_sha, v05_ref["patched_file_sha256"])

        cfg_default = ST.load_wadi_configs(REPO_ROOT)
        self.assertAlmostEqual(float(cfg_default.weight), 5e-3)
        self.assertEqual(int(cfg_default.cut_rate), 16)
        self.assertEqual(int(cfg_default.dim), 15)
        self.assertEqual(int(cfg_default.num_epoch), 50)

    def test_config_overrides_and_whitelist(self):
        wd_studies = {"d1_cap_wd5e4", "d2_pointadd_wd5e4", "d3_samecp_wd5e4"}
        for sid in PD.PLAN_D_IDS:
            cfg = ST.load_wadi_configs(REPO_ROOT, study_id=sid)
            expected_wd = 5e-4 if sid in wd_studies else 5e-3
            self.assertAlmostEqual(float(cfg.weight), expected_wd, msg=sid)

        bad_spec = copy.deepcopy(PD.PLAN_D_SPECS["d1_cap_wd5e4"])
        bad_spec["overrides"] = {"lr": 1e-2}
        orig = PD.PLAN_D_SPECS["d1_cap_wd5e4"]
        try:
            PD.PLAN_D_SPECS["d1_cap_wd5e4"] = bad_spec
            with self.assertRaises(ValueError):
                PD.apply_study_overrides(SimpleNamespace(weight=5e-3, lr=3e-4), "d1_cap_wd5e4")
        finally:
            PD.PLAN_D_SPECS["d1_cap_wd5e4"] = orig


class TestPlanDSyntheticRNGAndMutation(unittest.TestCase):
    def _make_cfg(self):
        return SimpleNamespace(dataset="WADI", cut_rate=16, dim=15, trend_rate=0.1, input_channels=127)

    def test_c01_and_c02_preserve_rng_and_prevent_donor_mutation(self):
        cfg = self._make_cfg()
        rng = np.random.default_rng(123)
        base = rng.normal(size=(120, 32, 127)).astype(np.float64)

        for orig_fn, copy_fn in (
            (GN.cut_add_paste_outlier, PD.cut_add_paste_outlier_copy),
            (GN.cut_paste_outliers_same_trend, PD.cut_paste_outliers_same_trend_copy),
        ):
            random.seed(2)
            np.random.seed(2)
            _ = orig_fn(base.copy(), cfg)
            py_orig, np_orig = random.getstate(), np.random.get_state()

            random.seed(2)
            np.random.seed(2)
            _ = copy_fn(base.copy(), cfg)
            py_copy, np_copy = random.getstate(), np.random.get_state()

            self.assertEqual(py_orig, py_copy)
            self.assertTrue(_state_equal(np_orig, np_copy))

        # On a zero array, row 0 uses donor rows j>0. Only target row 0 (<=14 ch in C01) should ever mutate donor rows=0.
        zeros_orig = np.zeros((200, 32, 127), dtype=np.float64)
        zeros_copy = np.zeros((200, 32, 127), dtype=np.float64)

        random.seed(7)
        np.random.seed(7)
        GN.cut_add_paste_outlier(zeros_orig, cfg)
        random.seed(7)
        np.random.seed(7)
        PD.cut_add_paste_outlier_copy(zeros_copy, cfg)

        # Verify future-row (donor) non-mutation directly using a lightweight array wrapper
        # that checks remaining unvisited rows [i:] before each iteration i begins.
        class _ZeroFutureSpy:
            def __init__(self, arr):
                self.arr = arr
                self.shape = arr.shape
                self.future_nonzero_hits = 0

            def __len__(self):
                return len(self.arr)

            def __getitem__(self, item):
                return self.arr[item]

            def __setitem__(self, item, value):
                self.arr[item] = value

            def __iter__(self):
                for idx in range(len(self.arr)):
                    if np.any(self.arr[idx:] != 0):
                        self.future_nonzero_hits += 1
                    yield self.arr[idx]

        for orig_fn, copy_fn in (
            (GN.cut_add_paste_outlier, PD.cut_add_paste_outlier_copy),
            (GN.cut_paste_outliers_same_trend, PD.cut_paste_outliers_same_trend_copy),
        ):
            spy_orig = _ZeroFutureSpy(np.zeros((100, 32, 127), dtype=np.float64))
            spy_copy = _ZeroFutureSpy(np.zeros((100, 32, 127), dtype=np.float64))

            random.seed(7)
            np.random.seed(7)
            orig_fn(spy_orig, cfg)
            random.seed(7)
            np.random.seed(7)
            copy_fn(spy_copy, cfg)

            self.assertGreater(spy_orig.future_nonzero_hits, 0)
            self.assertEqual(spy_copy.future_nonzero_hits, 0)

    def test_r02_and_r03_preserve_rng_and_enforce_min_radius_16(self):
        cfg = self._make_cfg()
        base = np.random.default_rng(99).normal(size=(80, 32, 127)).astype(np.float64)

        # R02 vs s4: NumPy RNG state matches exactly (random.sample rejection rate differs with clamped range)
        np.random.seed(5)
        random.seed(5)
        _ = GN.cut_paste_outliers_same(base.copy())
        np_s4 = np.random.get_state()

        np.random.seed(5)
        random.seed(5)
        _ = PD.cut_paste_outliers_same_r16(base.copy(), cfg)
        np_r02 = np.random.get_state()
        self.assertTrue(_state_equal(np_s4, np_r02))

        # R03 vs s5: Both Python and NumPy RNG states match identically
        np.random.seed(5)
        random.seed(5)
        _ = GN.cut_paste_outliers_other(base.copy())
        py_s5, np_s5 = random.getstate(), np.random.get_state()

        np.random.seed(5)
        random.seed(5)
        _ = PD.cut_paste_outliers_other_r16(base.copy(), cfg)
        py_r03, np_r03 = random.getstate(), np.random.get_state()
        self.assertEqual(py_s5, py_r03)
        self.assertTrue(_state_equal(np_s5, np_r03))

        # Direct exact min_radius >= 16 check on R02 (distinct columns per timestep in 1 row)
        arr_r02 = np.broadcast_to(np.arange(32, dtype=np.float64)[None, :, None], (30, 32, 1)).copy()
        random.seed(2)
        np.random.seed(2)
        out_r02 = PD.cut_paste_outliers_same_r16(arr_r02.copy(), cfg)
        for row_idx in range(30):
            diff_pos = np.where(out_r02[row_idx, :, 0] != arr_r02[row_idx, :, 0])[0]
            self.assertGreaterEqual(len(diff_pos), 16)

        # R03 min_radius >= 16 check: unique constant sentinel per donor row, count >= 16 timesteps matching donor value
        arr_r03 = np.zeros((40, 32, 2), dtype=np.float64)
        for row_idx in range(40):
            arr_r03[row_idx, :, :] = float(row_idx + 1)
        random.seed(2)
        np.random.seed(2)
        out_r03 = PD.cut_paste_outliers_other_r16(arr_r03.copy(), cfg)
        for row_idx in range(40):
            foreign = out_r03[row_idx, :, 0] != float(row_idx + 1)
            if np.any(foreign):
                self.assertGreaterEqual(int(foreign.sum()), 16)

    def test_c01_vs_r03_radius_ceiling_diff_is_non_zero(self):
        cfg = self._make_cfg()
        # C01 radius = max(16, int(rand*32)) -> max width 31; R03 = max(16, int(rand*30)) -> max width 29
        n_rows = 400
        arr_c01 = np.zeros((n_rows, 32, 1), dtype=np.float64)
        random.seed(11)
        np.random.seed(11)
        out_c01 = PD.cut_add_paste_outlier_copy(arr_c01, cfg)
        c01_widths = [int(np.sum(out_c01[i, :, 0] != 0.0)) for i in range(n_rows) if np.any(out_c01[i, :, 0] != 0.0)]

        # Inspect row 0 across 400 independent (2, 32, 1) draws so donor row 1 is never pre-contaminated
        r03_widths = []
        for s in range(400):
            arr_r03 = np.array([np.zeros((32, 1)), np.ones((32, 1))], dtype=np.float64)
            random.seed(1000 + s)
            np.random.seed(1000 + s)
            out_r03 = PD.cut_paste_outliers_other_r16(arr_r03, cfg)
            w = int(np.sum(out_r03[0, :, 0] == 1.0))
            if w > 0:
                r03_widths.append(w)

        self.assertGreater(len(c01_widths), 0)
        self.assertGreater(len(r03_widths), 100)
        self.assertGreaterEqual(min(c01_widths), 16)
        self.assertGreaterEqual(min(r03_widths), 16)
        self.assertEqual(max(c01_widths), 31)
        self.assertEqual(max(r03_widths), 29)


class TestPlanDResumeAndSessionMerge(unittest.TestCase):
    def _make_fake_run(self, runs_root, study_id, seed, payload_sha="deadbeef", processed="proc1"):
        rdir = runs_root / study_id / f"seed_{seed:02d}"
        rdir.mkdir(parents=True, exist_ok=True)
        cfg = ST.load_wadi_configs(REPO_ROOT, study_id=study_id)
        eff = PD.effective_config_dict(cfg, study_id)
        spec = ST.get_study_spec(study_id)
        run_key = {
            "study": study_id,
            "seed": seed,
            "epochs": 50,
            "expect_windows": "8639,2160,10799",
            "study_spec": {
                "function": spec["function"],
                "takes_configs": spec["takes_configs"],
                "copy_cut_data": spec.get("copy_cut_data", False),
                "min_radius": spec.get("min_radius"),
                "overrides": spec.get("overrides", {}),
            },
            "effective_config": eff,
            "plan": "plan_d",
            "payload_sha256": payload_sha,
            "processed_data": processed,
        }
        O.write_json(rdir / "run_key.json", run_key)
        metrics = {
            "study": study_id,
            "seed": seed,
            "epochs": 50,
            "smoke": False,
            "paper_name": spec["paper_name"],
            "function": spec["function"],
            "effective_config": eff,
            "best_val_epoch": 10,
            "best_val_loss": 0.12,
            "elapsed_sec": 1.0,
            "windows": {"common_test": 10799, "native_test": 8639},
            "native_rescore_max_abs_diff": 0.0,
            "common": {"rpa_f1": 25.0, "pa_f1": 60.0, "pw_f1": 28.0, "aff_f1": 55.0},
            "native": {"rpa_f1": 26.0, "pa_f1": 61.0, "pw_f1": 29.0, "aff_f1": 56.0},
        }
        O.write_json(rdir / "metrics.json", metrics)
        O.write_json(rdir / "run_manifest.json", {
            "study": study_id,
            "seed": seed,
            "status": "done",
            "generator_function": spec["function"],
            "effective_config": eff,
        })
        (rdir / "train.log").write_text("epoch 1\n", encoding="utf-8")
        (rdir / "best_network.pth").write_bytes(b"ckpt")
        np.save(str(rdir / "scores_common.npy"), np.zeros(4, dtype=np.float32))
        np.save(str(rdir / "labels_common.npy"), np.zeros(4, dtype=np.int64))
        np.save(str(rdir / "scores_native.npy"), np.zeros(4, dtype=np.float32))
        np.save(str(rdir / "labels_native.npy"), np.zeros(4, dtype=np.int64))
        (rdir / "DONE").write_text("ok\n", encoding="utf-8")
        return rdir

    def test_run_all_resume_skips_matching_and_invalidates_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "out"
            work_dir = tmp_path / "work"
            data_root = tmp_path / "data"
            data_root.mkdir()

            study_id = "d1_cap_wd5e4"
            seed = 2
            spec = ST.get_study_spec(study_id)
            run_key_extra = {
                "plan": "plan_d",
                "payload_sha256": "abc123",
            }
            # Pre-seed an exact matching run_key + DONE + metrics
            rdir = Path(O.run_dir_for(out_dir, study_id, seed))
            rdir.mkdir(parents=True, exist_ok=True)
            expected_key = {
                "study": study_id,
                "seed": seed,
                "device": "cuda",
                "epochs_override": None,
                "expect_windows": None,
                "study_overrides": dict(spec.get("overrides", {})),
                "copy_cut_data": bool(spec.get("copy_cut_data", False)),
                "min_radius": spec.get("min_radius"),
                **run_key_extra,
            }
            O.write_json(rdir / "run_key.json", expected_key)
            O.write_json(rdir / "metrics.json", {"study": study_id, "seed": seed, "common": {}, "native": {}})
            (rdir / "DONE").write_text("ok\n", encoding="utf-8")

            calls = []
            orig_run_logged = O.run_logged
            try:
                def fake_run_logged(cmd, scratch, env, log_path):
                    calls.append(cmd)
                    od = Path(cmd[cmd.index("--out") + 1])
                    od.mkdir(parents=True, exist_ok=True)
                    O.write_json(od / "metrics.json", {"study": study_id, "seed": seed})
                    (od / "DONE").write_text("ok\n", encoding="utf-8")
                    Path(log_path).write_text("mocked\n", encoding="utf-8")

                O.run_logged = fake_run_logged
                # 1. Exact key -> resumed without calling subprocess
                res1 = O.run_all(
                    "python", {}, WADI_EXP_DIR, data_root, work_dir, out_dir,
                    [study_id], [seed], resume=True, run_key_extra=run_key_extra,
                )
                self.assertEqual(len(calls), 0)
                self.assertEqual(res1[0]["status"], "done")
                self.assertTrue(res1[0]["resumed"])

                # 2. Mismatched payload_sha256 -> invalidates DONE and re-runs
                bad_extra = dict(run_key_extra, payload_sha256="changed_sha")
                res2 = O.run_all(
                    "python", {}, WADI_EXP_DIR, data_root, work_dir, out_dir,
                    [study_id], [seed], resume=True, run_key_extra=bad_extra,
                )
                self.assertEqual(len(calls), 1)
                self.assertEqual(res2[0]["status"], "done")
                self.assertFalse(res2[0]["resumed"])
            finally:
                O.run_logged = orig_run_logged

    def test_merge_session_outputs_full_70_and_error_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            s1_dir = tmp_path / "s1"
            s2_dir = tmp_path / "s2"
            for sdir, sess, seeds in ((s1_dir, 1, PD.SESSION_SEEDS[1]), (s2_dir, 2, PD.SESSION_SEEDS[2])):
                sdir.mkdir()
                O.write_json(sdir / "runtime.json", {"cuda_device": "Tesla T4", "v05_runtime": True})
                O.write_json(sdir / "notebook_settings.json", {
                    "PLAN": "plan_d", "SESSION": sess, "PAYLOAD_SHA256": "deadbeef",
                    "PREPROCESS": {"processed": "proc1"},
                })
                for sid in PD.PLAN_D_IDS:
                    for seed in seeds:
                        self._make_fake_run(sdir / "runs", sid, seed)

            merged = tmp_path / "merged"
            info = PD.merge_session_outputs([s1_dir, s2_dir], merged)
            self.assertEqual(info["merged_runs"], 70)

            summary = O.summarize(merged, PD.PLAN_D_IDS, list(range(2, 12)))
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(len(summary["studies"]), 7)
            O.write_manifest(merged, extra={"plan": "plan_d"})
            problems = O.verify_manifest(merged, PD.PLAN_D_IDS, list(range(2, 12)))
            self.assertEqual(problems, [])

            # Mismatched payload_sha256 rejected
            O.write_json(s2_dir / "notebook_settings.json", {
                "PLAN": "plan_d", "SESSION": 2, "PAYLOAD_SHA256": "other_sha",
                "PREPROCESS": {"processed": "proc1"},
            })
            with self.assertRaises(ValueError):
                PD.merge_session_outputs([s1_dir, s2_dir], tmp_path / "merged_bad_sha")

            # Restore settings, test duplicate run rejection
            O.write_json(s2_dir / "notebook_settings.json", {
                "PLAN": "plan_d", "SESSION": 2, "PAYLOAD_SHA256": "deadbeef",
                "PREPROCESS": {"processed": "proc1"},
            })
            self._make_fake_run(s2_dir / "runs", PD.PLAN_D_IDS[0], 2)
            with self.assertRaises(ValueError):
                PD.merge_session_outputs([s1_dir, s2_dir], tmp_path / "merged_dup")

    def test_seed_first_order_and_partial_session_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_root = tmp_path / "data"
            data_root.mkdir()
            (data_root / "train.npy").write_bytes(b"tr")
            (data_root / "val.npy").write_bytes(b"va")
            (data_root / "test.npy").write_bytes(b"te")
            work_dir = tmp_path / "work"
            out_dir = tmp_path / "out"
            work_dir.mkdir()
            out_dir.mkdir()

            seeds = [2, 3, 4]
            run_key_extra = {"payload_sha256": "deadbeef", "processed_data": "proc1"}
            executed_order = []
            step_events = []
            orig_run_logged = O.run_logged

            def fake_run_logged(cmd, scratch, env, log_path):
                study = cmd[cmd.index("--study") + 1]
                seed = int(cmd[cmd.index("--seed") + 1])
                od = Path(cmd[cmd.index("--out") + 1])
                executed_order.append((study, seed))
                if seed == 4:
                    raise RuntimeError("simulated_interrupt")
                spec = ST.get_study_spec(study)
                O.write_json(od / "metrics.json", {
                    "study": study,
                    "seed": seed,
                    "epochs": 50,
                    "smoke": False,
                    "paper_name": spec["paper_name"],
                    "function": spec["function"],
                    "best_val_epoch": 10,
                    "best_val_loss": 0.12,
                    "windows": {"common_test": 10799, "native_test": 8639},
                    "native_rescore_max_abs_diff": 0.0,
                    "common": {"rpa_f1": 20.0, "pa_f1": 60.0, "pw_f1": 25.0, "aff_f1": 55.0},
                    "native": {"rpa_f1": 21.0, "pa_f1": 61.0, "pw_f1": 26.0, "aff_f1": 56.0},
                })
                O.write_json(od / "run_manifest.json", {
                    "study": study,
                    "seed": seed,
                    "status": "done",
                    "generator_function": spec["function"],
                })
                (od / "scores_common.npy").write_bytes(b"sc")
                (od / "labels_common.npy").write_bytes(b"lc")
                (od / "scores_native.npy").write_bytes(b"sn")
                (od / "labels_native.npy").write_bytes(b"ln")
                (od / "best_network.pth").write_bytes(b"ckpt")
                (od / "DONE").write_text("ok\n", encoding="utf-8")
                Path(log_path).write_text("ok\n", encoding="utf-8")

            O.run_logged = fake_run_logged
            try:
                res = O.run_all(
                    "python", {}, WADI_EXP_DIR, data_root, work_dir, out_dir,
                    PD.PLAN_D_IDS, seeds, resume=True, run_key_extra=run_key_extra,
                    order="seed_first",
                    on_step_done=lambda step, total, item, all_res: step_events.append((step, total, item["study"], item["seed"], item["status"])),
                )
            finally:
                O.run_logged = orig_run_logged

            expected_order = [(sid, s) for s in (2, 3, 4) for sid in PD.PLAN_D_IDS]
            self.assertEqual(executed_order, expected_order)
            self.assertEqual(len(step_events), 21)
            self.assertEqual(sum(1 for r in res if r["status"] == "done"), 14)
            self.assertEqual(sum(1 for r in res if r["status"] == "failed"), 7)

            summary = O.summarize(out_dir, PD.PLAN_D_IDS, seeds)
            self.assertEqual(summary["status"], "partial")
            O.write_manifest(out_dir, extra={"status": summary["status"]})
            self.assertEqual(O.verify_manifest(out_dir, PD.PLAN_D_IDS, seeds, allow_partial=True), [])
            full_problems = O.verify_manifest(out_dir, PD.PLAN_D_IDS, seeds, allow_partial=False)
            self.assertTrue(any("neither DONE nor failure.json" in p for p in full_problems))

            zip_path = tmp_path / "partial_results.zip"
            zipped = O.make_zip(out_dir, zip_path)
            self.assertFalse(Path(str(zip_path) + ".tmp").exists())
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertEqual(len(zipped), len(names))
                for s in (2, 3):
                    for sid in PD.PLAN_D_IDS:
                        self.assertIn(f"out/runs/{sid}/seed_{s:02d}/metrics.json", names)


class TestPlanDNotebookIntegrity(unittest.TestCase):
    @unittest.skipUnless(B.is_v05_generator(), B.V05_SKIP_REASON)
    def test_notebook_determinism_ast_metadata_and_payload_roundtrip(self):
        nb_path = REPO_ROOT / PB.NOTEBOOK_REL
        self.assertTrue(nb_path.is_file())
        raw = nb_path.read_bytes()
        expected = B.notebook_bytes(PB.build_notebook_dict(REPO_ROOT))
        self.assertEqual(raw, expected)

        nb = json.loads(raw.decode("utf-8"))
        self.assertEqual(nb["metadata"]["kaggle"]["accelerator"], "nvidiaTeslaT4")
        self.assertTrue(nb["metadata"]["kaggle"]["isGpuEnabled"])
        self.assertEqual(nb["metadata"]["wadi_ablation"]["protocol"], "CutAddPaste-WADI-Sensitivity")

        self.assertEqual(len(nb["cells"]), 11)
        md_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"]
        code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(md_cells), 6)
        self.assertEqual(len(code_cells), 5)
        for idx, src in enumerate(code_cells):
            ast.parse(src, filename=f"sensitivity_cell_{idx}")

        # Cell 0 exposes only minimal user configuration (MODE, SESSION, DATA_DIR, RESUME; no STUDIES)
        cfg_ns = {}
        exec(compile(code_cells[0], "sensitivity_cell_0", "exec"), cfg_ns)
        cfg_keys = {k for k in cfg_ns if k != "__builtins__"}
        self.assertEqual(cfg_keys, {"MODE", "SESSION", "DATA_DIR", "RESUME"})
        self.assertEqual(cfg_ns["MODE"], "smoke")
        self.assertEqual(cfg_ns["SESSION"], 1)
        self.assertEqual(cfg_ns["DATA_DIR"], "/kaggle/input")
        self.assertTrue(cfg_ns["RESUME"])

        # Internal protocol & SESSION 1/2 resolution in Setup cell header
        setup_head = code_cells[1].split('"""Safe extraction', 1)[0]
        ns_smoke = dict(cfg_ns)
        exec(compile(setup_head, "sensitivity_setup_smoke", "exec"), ns_smoke)
        self.assertTrue(ns_smoke["SMOKE"])
        self.assertEqual(ns_smoke["SEEDS_RUN"], [2])
        self.assertEqual(ns_smoke["EPOCHS_OVERRIDE"], 1)
        self.assertEqual(ns_smoke["DEVICE"], "cpu")
        self.assertTrue(str(ns_smoke["OUTPUT_DIR"]).endswith("wadi_sensitivity_smoke"))
        self.assertTrue(ns_smoke["REQUIRE_V05_PREFLIGHT"])
        self.assertTrue(ns_smoke["REQUIRE_T4_GPU"])

        ns_s1 = {"MODE": "full", "SESSION": 1, "DATA_DIR": "/kaggle/input", "RESUME": True}
        exec(compile(setup_head, "sensitivity_setup_s1", "exec"), ns_s1)
        self.assertFalse(ns_s1["SMOKE"])
        self.assertEqual(ns_s1["SEEDS_RUN"], [2, 3, 4, 5, 6])
        self.assertIsNone(ns_s1["EPOCHS_OVERRIDE"])
        self.assertEqual(ns_s1["DEVICE"], "cuda")
        self.assertEqual(ns_s1["EXPECT_WINDOWS"], "8639,2160,10799")
        self.assertTrue(str(ns_s1["OUTPUT_DIR"]).endswith("wadi_sensitivity_s1"))

        ns_s2 = {"MODE": "full", "SESSION": 2, "DATA_DIR": "/kaggle/input", "RESUME": True}
        exec(compile(setup_head, "sensitivity_setup_s2", "exec"), ns_s2)
        self.assertEqual(ns_s2["SEEDS_RUN"], [7, 8, 9, 10, 11])
        self.assertTrue(str(ns_s2["OUTPUT_DIR"]).endswith("wadi_sensitivity_s2"))

        # Registry resolution via sensitivity alias & meaningful display names
        self.assertEqual(ST.resolve_studies("sensitivity"), PD.PLAN_D_IDS)
        self.assertEqual(
            ST.resolve_studies(["CAP_WeightDecay", "SameCutPaste_Radius16"]),
            ["d1_cap_wd5e4", "d6_samecp_r16"],
        )

        # Verify preflight/T4, seed_first, concise logging, display names, finally checkpoint, and partial/full checks
        self.assertIn("_PREFLIGHT", code_cells[1])
        self.assertIn("T4", code_cells[1])
        self.assertIn('ST.resolve_studies("sensitivity")', code_cells[1])
        self.assertIn('order="seed_first"', code_cells[3])
        self.assertIn("concise=True", code_cells[3])
        self.assertIn("use_display_name=True", code_cells[3])
        self.assertIn("finally:", code_cells[3])
        self.assertIn("_checkpoint_session_artifacts", code_cells[3])
        self.assertIn("allow_partial=True", code_cells[4])
        self.assertIn("allow_partial=False", code_cells[4])

        # Verify no internal codenames or AI review history appear in visible notebook cells
        non_payload_cell1 = code_cells[1].split('PAYLOAD_SHA256 = "', 1)[0] + code_cells[1].split('")\n\n', 1)[1]
        visible_text = "\n".join(md_cells + [code_cells[0], non_payload_cell1, code_cells[2], code_cells[3], code_cells[4]])
        for banned in ("Plan D", "W01", "W02", "W03", "C01", "C02", "R02", "R03", "Claude", "Codex", "d1_cap_wd5e4"):
            self.assertNotIn(banned, visible_text)

        # Verify embedded payload sha256 and plan_d.py presence inside tar.gz
        cell1 = code_cells[1]
        marker_sha = 'PAYLOAD_SHA256 = "'
        i0 = cell1.index(marker_sha) + len(marker_sha)
        embedded_sha = cell1[i0:cell1.index('"', i0)]
        self.assertEqual(embedded_sha, nb["metadata"]["wadi_ablation"]["payload_sha256"])

        data, computed_sha, _ = B._encode_embedded_bundle(REPO_ROOT)
        self.assertEqual(embedded_sha, computed_sha)
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            names = set(tf.getnames())
            self.assertIn("experiments/wadi/ablation/plan_d.py", names)
            self.assertIn("experiments/wadi/ablation/studies.py", names)
            self.assertIn("conf/cut_add_paste/WADI_Configs.py", names)
            self.assertIn("dataloader/generate_negative.py", names)

    def test_concise_logging_and_display_name_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_root = tmp_path / "data"
            data_root.mkdir()
            (data_root / "train.pt").write_bytes(b"tr")
            (data_root / "val.pt").write_bytes(b"va")
            (data_root / "test.pt").write_bytes(b"te")
            out_dir = tmp_path / "out"
            work_dir = tmp_path / "work"

            orig_run_logged = O.run_logged

            def fake_run_logged(cmd, scratch, env, log_path, mode="w", on_line=None):
                study = cmd[cmd.index("--study") + 1]
                seed = int(cmd[cmd.index("--seed") + 1])
                od = Path(cmd[cmd.index("--out") + 1])
                od.mkdir(parents=True, exist_ok=True)
                lines = [
                    "Epoch : 1",
                    "Train Loss     : 0.5123 | Train Accuracy : 0.7500",
                    "Valid Loss     : 0.4987 | Valid Accuracy : 0.7800",
                    "Test Loss      : 0.5001 | Test Accuracy  : 0.7700",
                ]
                if on_line is not None:
                    for ln in lines:
                        on_line(ln)
                Path(log_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
                spec = ST.get_study_spec(study)
                O.write_json(od / "metrics.json", {
                    "study": study,
                    "seed": seed,
                    "epochs": 1,
                    "smoke": False,
                    "paper_name": spec["paper_name"],
                    "function": spec["function"],
                    "best_val_epoch": 1,
                    "best_val_loss": 0.4987,
                    "windows": {"common_test": 10799, "native_test": 8639},
                    "native_rescore_max_abs_diff": 0.0,
                    "common": {"rpa_f1": 25.0, "pa_f1": 60.0, "pw_f1": 25.0, "aff_f1": 55.0},
                    "native": {"rpa_f1": 20.0, "pa_f1": 22.0, "pw_f1": 21.0, "aff_f1": 50.0},
                })
                O.write_json(od / "run_manifest.json", {
                    "study": study,
                    "seed": seed,
                    "status": "done",
                    "generator_function": spec["function"],
                })
                (od / "scores_common.npy").write_bytes(b"sc")
                (od / "labels_common.npy").write_bytes(b"lc")
                (od / "scores_native.npy").write_bytes(b"sn")
                (od / "labels_native.npy").write_bytes(b"ln")
                (od / "best_network.pth").write_bytes(b"ckpt")
                (od / "DONE").write_text("ok\n", encoding="utf-8")
                return 0

            stdout_buf = io.StringIO()
            orig_stdout = sys.stdout
            try:
                O.run_logged = fake_run_logged
                sys.stdout = stdout_buf
                res = O.run_all(
                    sys.executable,
                    {},
                    WADI_EXP_DIR,
                    data_root,
                    work_dir,
                    out_dir,
                    ["d1_cap_wd5e4"],
                    [2],
                    device="cpu",
                    epochs=1,
                    resume=True,
                    order="seed_first",
                    concise=True,
                )
            finally:
                sys.stdout = orig_stdout
                O.run_logged = orig_run_logged

            self.assertEqual(len(res), 1)
            self.assertEqual(res[0]["status"], "done")
            printed = stdout_buf.getvalue()
            self.assertIn("CAP_WeightDecay", printed)
            self.assertIn("epoch 01/01 | train=0.5123 val=0.4987 test=0.5001", printed)
            self.assertIn("common RPA=25.00 PA=60.00 | native RPA=20.00 PA=22.00", printed)

            summary = O.summarize(
                out_dir,
                ["d1_cap_wd5e4"],
                [2],
                title="# WADI Sensitivity Analysis Summary",
                use_display_name=True,
            )
            self.assertIn("d1_cap_wd5e4", summary["aggregate"])
            self.assertEqual(summary["aggregate"]["d1_cap_wd5e4"]["display_name"], "CAP_WeightDecay")
            md = (out_dir / "results_summary.md").read_text(encoding="utf-8")
            self.assertIn("# WADI Sensitivity Analysis Summary", md)
            self.assertIn("`CAP_WeightDecay`", md)
            self.assertNotIn("`d1_cap_wd5e4`", md)
            O.write_manifest(out_dir, extra={"status": summary["status"]})
            self.assertEqual(O.verify_manifest(out_dir, ["d1_cap_wd5e4"], [2]), [])


if __name__ == "__main__":
    unittest.main()
