"""Comprehensive verification suite for the WADI ablation study and Kaggle notebook."""
import ast
import base64
import copy
import csv
import importlib.util
import io
import json
import os
import random
import shutil
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

WADI_DIR = Path(__file__).resolve().parent
REPO_ROOT = WADI_DIR.parents[1]
if str(WADI_DIR) not in sys.path:
    sys.path.insert(0, str(WADI_DIR))

import build_ablation_notebook as B  # noqa: E402
from ablation import orchestrate as O  # noqa: E402
from ablation import runtime as RT  # noqa: E402
from ablation import safe_extract as SE  # noqa: E402
from ablation import smoke_data as SD  # noqa: E402
from ablation import studies as ST  # noqa: E402


def _missing(*mods):
    return [m for m in mods if importlib.util.find_spec(m) is None]


MISSING_PIPELINE_DEPS = _missing("torch", "merlion", "sklearn", "pandas")
SKIP_REASON = "requires full training stack; missing: %s" % ", ".join(MISSING_PIPELINE_DEPS)


def _load_generate_negative():
    path = REPO_ROOT / "dataloader" / "generate_negative.py"
    spec = importlib.util.spec_from_file_location("_gn_under_test", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _v05_configs():
    return types.SimpleNamespace(**dict(ST.LOCKED_V05))


def _seed(s):
    random.seed(s)
    np.random.seed(s)


def _tar_with(member_name, kind="file", payload=b"evil"):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tf:
        ok = tarfile.TarInfo("ok/fine.txt")
        ok.size = 2
        tf.addfile(ok, io.BytesIO(b"ok"))
        info = tarfile.TarInfo(member_name)
        if kind == "file":
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
        elif kind == "symlink":
            info.type = tarfile.SYMTYPE
            info.linkname = "../../etc/passwd"
            tf.addfile(info)
        elif kind == "hardlink":
            info.type = tarfile.LNKTYPE
            info.linkname = "ok/fine.txt"
            tf.addfile(info)
        elif kind == "fifo":
            info.type = tarfile.FIFOTYPE
            tf.addfile(info)
    buf.seek(0)
    return buf


class StudyRegistryAndProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gn = _load_generate_negative()

    def test_seven_studies_and_excluded_seasonal(self):
        expected = [
            ("s0_cap_v05", "cut_add_paste_outlier"),
            ("s1_pointadd", "point_outliers"),
            ("s2_trendadd", "collective_trend_outliers"),
            ("s3_cutout", "cut_outliers"),
            ("s4_same_cutpaste", "cut_paste_outliers_same"),
            ("s5_diff_cutpaste", "cut_paste_outliers_other"),
            ("s6_samecap", "cut_paste_outliers_same_trend"),
        ]
        self.assertEqual([(k, ST.STUDY_SPECS[k]["function"]) for k in ST.STUDY_IDS], expected)
        self.assertEqual([ST.STUDY_SPECS[k]["index"] for k in ST.STUDY_IDS], list(range(7)))
        self.assertNotIn("collective_seasonal_outliers", [v["function"] for v in ST.STUDY_SPECS.values()])
        self.assertIn("collective_seasonal_outliers", ST.EXCLUDED_FUNCTIONS)

    def test_resolve_studies(self):
        self.assertEqual(ST.resolve_studies("all"), ST.STUDY_IDS)
        self.assertEqual(ST.resolve_studies("s0_cap_v05, s3_cutout"), ["s0_cap_v05", "s3_cutout"])
        self.assertEqual(ST.resolve_studies([0, "6", 0]), ["s0_cap_v05", "s6_samecap"])
        with self.assertRaises(KeyError):
            ST.resolve_studies(["unknown"])

    @unittest.skipUnless(B.is_v05_generator(), B.V05_SKIP_REASON)
    def test_locked_v05_matches_config_and_result_json(self):
        configs = ST.load_wadi_configs(REPO_ROOT)
        ST.check_protocol(configs)
        self.assertEqual(ST.V05_SEEDS, list(range(2, 12)))
        self.assertEqual(ST.EXPECTED_WINDOWS_WADI, {"native_test": 8639, "val": 2160, "common_test": 10799})
        B.verify_v05_generate_negative(REPO_ROOT)
        with self.assertRaises(ValueError):
            ST.load_wadi_configs(REPO_ROOT, num_epoch=1, smoke=False)
        smoke_cfg = ST.load_wadi_configs(REPO_ROOT, num_epoch=1, smoke=True)
        self.assertEqual(smoke_cfg.num_epoch, 1)

    def test_generator_is_inplace_and_rng_identical(self):
        configs = _v05_configs()
        base = np.random.RandomState(42).randn(10, 32, 127)
        for study_id in ST.STUDY_IDS:
            with self.subTest(study=study_id):
                spec = ST.STUDY_SPECS[study_id]
                call_log = ST.CallLog()
                gen = ST.make_generator(self.gn, study_id, call_log=call_log)
                self.assertIs(gen.source_function, getattr(self.gn, spec["function"]))

                x1 = base.copy()
                _seed(7)
                out1 = gen(x1, configs)
                state1 = (random.getstate(), np.random.get_state()[1].copy())

                x2 = base.copy()
                _seed(7)
                direct = getattr(self.gn, spec["function"])
                out2 = direct(x2, configs) if spec["takes_configs"] else direct(x2)
                state2 = (random.getstate(), np.random.get_state()[1].copy())

                self.assertIs(out1, x1)
                self.assertEqual(out1.shape, (10, 32, 127))
                self.assertEqual(call_log.calls, [{"function": spec["function"], "shape": [10, 32, 127]}])
                np.testing.assert_array_equal(out1, out2)
                self.assertEqual(state1[0], state2[0])
                np.testing.assert_array_equal(state1[1], state2[1])
                self.assertFalse(np.array_equal(out1, base))

    @unittest.skipIf(B.is_v05_generator(), "V05 generator checked out; this test checks the authors' file")
    def test_author_cap_zero_based_trend_like_trendadd(self):
        # Author code (e5b5f20): trend index 0..radius-1 on every dataset (the V05 1..radius patch is reverted).
        configs = _v05_configs()
        T, C = 32, 127
        _seed(3)
        radius = max(configs.cut_rate, int(np.random.rand() * T))
        int(random.uniform(0, 1))
        int(np.random.rand() * (T - radius))
        dim_size = np.random.randint(1, configs.dim)
        selected = np.random.choice(np.arange(C), size=dim_size, replace=False)
        expected = {}
        for item in selected:
            factor = np.random.rand() * configs.trend_rate
            expected[item] = np.random.choice([-1, 1]) * factor * np.arange(radius)
        to_pos = int(np.random.rand() * (T - radius))

        _seed(3)
        out = ST.make_generator(self.gn, "s0_cap_v05")(np.zeros((1, T, C)), configs)
        for item, slope in expected.items():
            np.testing.assert_allclose(out[0, to_pos:to_pos + radius, item], slope)
        self.assertEqual(out[0, to_pos, selected[0]], 0.0)

        other_cfg = copy.copy(configs)
        other_cfg.dataset = "SWaT"
        _seed(3)
        out_swat = self.gn.cut_add_paste_outlier(np.zeros((1, T, C)), other_cfg)
        np.testing.assert_array_equal(out_swat, out)

        # TrendAdd remains 0-based
        _seed(5)
        dim_size = np.random.randint(1, configs.dim)
        sel = np.random.choice(np.arange(C), size=dim_size, replace=False)
        radius = max(int(T / 6), int(np.random.rand() * T))
        factor = np.random.rand() * configs.trend_rate
        pos = int(np.random.rand() * (T - radius))
        slope = np.random.choice([-1, 1]) * factor * np.arange(radius)
        _seed(5)
        tr = ST.make_generator(self.gn, "s2_trendadd")(np.zeros((1, T, C)), configs)
        np.testing.assert_allclose(tr[0, pos:pos + radius, sel[0]], slope)
        self.assertEqual(tr[0, pos, sel[0]], 0.0)

    def test_samecap_tiles_single_slope_to_all_channels(self):
        configs = _v05_configs()
        _seed(11)
        out = ST.make_generator(self.gn, "s6_samecap")(np.zeros((1, 32, 127)), configs)
        np.testing.assert_allclose(out[0], np.repeat(out[0][:, :1], 127, axis=1))
        self.assertTrue(np.any(out != 0))

    def test_cutout_zeroes_segment_all_channels(self):
        configs = _v05_configs()
        x = np.ones((2, 32, 127))
        _seed(4)
        out = ST.make_generator(self.gn, "s3_cutout")(x, configs)
        self.assertTrue(np.any(out == 0.0))
        for i in range(2):
            zero_rows = np.all(out[i] == 0.0, axis=1)
            self.assertGreaterEqual(int(np.sum(zero_rows)), 5)

    def test_patch_context_restores_original(self):
        fake_ds = types.SimpleNamespace(cut_add_paste_outlier=self.gn.cut_add_paste_outlier)
        with ST.patched_negative_generator("s3_cutout", fake_ds, self.gn) as patched:
            self.assertIs(patched.source_function, self.gn.cut_outliers)
        self.assertIs(fake_ds.cut_add_paste_outlier, self.gn.cut_add_paste_outlier)


class SmokeDataAndRuntimeTest(unittest.TestCase):
    def test_smoke_fixture_layout_and_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested = Path(tmp) / "nested" / "wadi"
            SD.write_smoke_wadi(nested, n_train_windows=3, n_test_windows=4)
            self.assertEqual(SD.find_wadi_input(tmp), nested)
            with open(nested / SD.RAW_TEST, newline="", encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
            self.assertEqual(rows[1][0], "Row ")
            self.assertEqual(rows[1][-1], SD.LABEL_COL)
            self.assertEqual(len(rows[1]), 3 + 127 + 1)
            self.assertEqual({r[-1] for r in rows[2:]}, {"1", "-1"})

    def test_runtime_constants(self):
        self.assertEqual(RT.V05_PYTHON, "3.8.20")
        self.assertIn("torch==1.7.1+cu110", RT.V05_PACKAGES)
        self.assertIn("salesforce-merlion==1.1.1", RT.V05_PACKAGES)
        self.assertTrue(any(p.startswith("requests") for p in RT.V05_PACKAGES))
        self.assertTrue(any("<1.24" in p for p in RT.V05_PACKAGES if p.startswith("numpy")))

    def test_kernel_mode_fails_with_actionable_error_when_merlion_missing(self):
        if not MISSING_PIPELINE_DEPS:
            self.skipTest("all pipeline deps present")
        with self.assertRaises(RuntimeError) as ctx:
            RT.bootstrap(mode="kernel", payload_dir=REPO_ROOT, need_cuda=False)
        self.assertIn("RUNTIME='isolated'", str(ctx.exception))

    def test_probe_runtime_surfaces_failure_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError) as ctx:
                RT.probe_runtime(sys.executable, tmp, need_cuda=False)
            self.assertIn("Runtime probe failed", str(ctx.exception))

    def test_offline_isolated_fails_fast_with_kaggle_internet_hint(self):
        orig_find = RT._find_existing_py38
        orig_conn = RT._can_connect
        RT._find_existing_py38 = lambda uv, uv_env: None
        RT._can_connect = lambda host, port=443, timeout=4.0: False
        try:
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(RuntimeError) as ctx:
                    RT._ensure_py38_venv(Path(tmp) / "venv", ["uv"], None, os.environ)
                self.assertIn("Internet", str(ctx.exception))
        finally:
            RT._find_existing_py38 = orig_find
            RT._can_connect = orig_conn


class OrchestrationAndManifestTest(unittest.TestCase):
    def test_summarize_baseline_comparison_manifest_and_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            ref_path = REPO_ROOT / "experiments" / "wadi" / "result.json"
            ref = json.loads(ref_path.read_text(encoding="utf-8"))
            s0_seed2 = next(r for r in ref["per_seed"] if r["seed"] == 2)

            for study_id in ("s0_cap_v05", "s3_cutout"):
                rd = Path(O.run_dir_for(out, study_id, 2))
                rd.mkdir(parents=True)
                O.write_json(rd / "run_key.json", {"study": study_id, "seed": 2})
                O.write_json(rd / "run_manifest.json", {
                    "study": study_id, "seed": 2, "status": "done",
                    "generator_function": ST.STUDY_SPECS[study_id]["function"],
                })
                (rd / "train.log").write_text("ok\n", encoding="utf-8")
                (rd / "best_network.pth").write_bytes(b"ckpt")
                np.save(rd / "scores_common.npy", np.zeros(4))
                np.save(rd / "labels_common.npy", np.zeros(4))
                np.save(rd / "scores_native.npy", np.zeros(3))
                np.save(rd / "labels_native.npy", np.zeros(3))
                (rd / "DONE").write_text("ok\n", encoding="utf-8")
                rpa = s0_seed2["common"]["rpa_f1"] if study_id == "s0_cap_v05" else 15.0
                pa = s0_seed2["common"]["pa_f1"] if study_id == "s0_cap_v05" else 40.0
                O.write_json(rd / "metrics.json", {
                    "study": study_id,
                    "paper_name": ST.STUDY_SPECS[study_id]["paper_name"],
                    "seed": 2, "epochs": 50, "smoke": False,
                    "windows": {"common_test": 10799, "native_test": 8639, "val": 2160},
                    "common": {"rpa_f1": rpa, "pa_f1": pa, "pw_f1": 10.0, "aff_f1": 50.0},
                    "native": {"rpa_f1": s0_seed2["native"]["rpa_f1"], "pa_f1": s0_seed2["native"]["pa_f1"],
                               "pw_f1": 8.0, "aff_f1": 45.0},
                    "native_rescore_max_abs_diff": 0.0,
                })

            summary = O.summarize(out, ["s0_cap_v05", "s3_cutout"], [2], reference_json=str(ref_path))
            self.assertEqual(summary["status"], "complete")
            self.assertTrue((out / "baseline_vs_v05.csv").is_file())
            self.assertAlmostEqual(summary["baseline_vs_v05"][0]["common_rpa_f1_diff"], 0.0, places=6)

            O.write_manifest(out)
            self.assertEqual(O.verify_manifest(out, ["s0_cap_v05", "s3_cutout"], [2]), [])

            with self.assertRaises(ValueError):
                O.make_zip(out, out / "inside.zip")
            zip_path = Path(tmp) / "results.zip"
            names = O.make_zip(out, zip_path)
            self.assertTrue(zip_path.is_file())
            self.assertTrue(any(n.endswith("baseline_vs_v05.csv") for n in names))


@unittest.skipUnless(B.is_v05_generator(), B.V05_SKIP_REASON)
class NotebookAndSafeExtractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nb = B.build_notebook_dict(REPO_ROOT)

    def test_deterministic_bundle(self):
        a = B._encode_embedded_bundle(REPO_ROOT)
        b = B._encode_embedded_bundle(REPO_ROOT)
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])
        self.assertEqual(B.notebook_bytes(self.nb), B.notebook_bytes(B.build_notebook_dict(REPO_ROOT)))

    def test_on_disk_notebook_matches_builder_and_compiles(self):
        nb_path = REPO_ROOT / B.NOTEBOOK_REL
        self.assertTrue(nb_path.is_file(), "Notebook missing; run build_ablation_notebook.py")
        self.assertEqual(nb_path.read_bytes(), B.notebook_bytes(self.nb))
        cells = self.nb["cells"]
        self.assertEqual([c["cell_type"] for c in cells], ["markdown"] + ["code"] * 6)
        for i, cell in enumerate(cells):
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename="cell_%d" % i)
        self.assertEqual(self.nb["metadata"]["kaggle"]["accelerator"], "nvidiaTeslaT4")
        extract_src = "".join(cells[2]["source"])
        self.assertIn(B.safe_extract_source(REPO_ROOT), extract_src)
        self.assertIn("safe_extract(_tf, PAYLOAD_DIR)", extract_src)

    def test_embedded_payload_roundtrip(self):
        extract = "".join(self.nb["cells"][2]["source"])
        sha = extract.split('PAYLOAD_SHA256 = "')[1].split('"')[0]
        b64_block = extract.split("PAYLOAD_B64 = (\n")[1].split("\n)\n")[0]
        raw = base64.b64decode("".join(line.strip().strip('"') for line in b64_block.splitlines()))
        self.assertEqual(sha, B._encode_embedded_bundle(REPO_ROOT)[1])
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
                SE.safe_extract(tf, tmp)
            for rel in B.bundle_file_list(REPO_ROOT):
                self.assertEqual((Path(tmp) / rel).read_bytes(), (REPO_ROOT / rel).read_bytes(), rel)

    def test_safe_extract_rejects_traversal_and_links(self):
        for manual in (False, True):
            for name, kind in (("../evil", "file"), ("/evil", "file"), ("C:/evil", "file"),
                               ("sym", "symlink"), ("hard", "hardlink"), ("fifo", "fifo")):
                with self.subTest(manual=manual, name=name, kind=kind), tempfile.TemporaryDirectory() as tmp:
                    dest = os.path.join(tmp, "dest")
                    with tarfile.open(fileobj=_tar_with(name, kind), mode="r") as tf:
                        with self.assertRaises(SE.UnsafeMemberError):
                            SE.safe_extract(tf, dest, force_manual=manual)
                    self.assertFalse(os.path.exists(os.path.join(dest, "ok", "fine.txt")))


@unittest.skipIf(MISSING_PIPELINE_DEPS, SKIP_REASON)
class PipelineSmokeTest(unittest.TestCase):
    def test_end_to_end_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            smoke_raw = SD.write_smoke_wadi(tmp_path / "raw")
            work_dir = tmp_path / "work"
            out_dir = tmp_path / "out"
            log_dir = out_dir / "logs"
            py, env, info = RT.bootstrap(mode="kernel", payload_dir=REPO_ROOT, need_cuda=False)
            self.assertEqual(info["mode"], "kernel")
            data_root, _ = O.prepare_data(
                py, env, REPO_ROOT, smoke_raw[SD.RAW_TRAIN], smoke_raw[SD.RAW_TEST], work_dir, log_dir
            )
            results = O.run_all(
                py, env, REPO_ROOT, data_root, work_dir, out_dir,
                ST.STUDY_IDS, [2], device="cpu", epochs=1, resume=True,
            )
            self.assertEqual(len(results), 7)
            self.assertTrue(all(r["status"] == "done" for r in results))
            summary = O.summarize(out_dir, ST.STUDY_IDS, [2])
            self.assertEqual(summary["status"], "complete")
            O.write_manifest(out_dir)
            self.assertEqual(O.verify_manifest(out_dir, ST.STUDY_IDS, [2]), [])


if __name__ == "__main__":
    unittest.main()
