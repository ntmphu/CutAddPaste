"""Plan D (70-run single-factor causal audit) registry, wrappers, and merge helpers.

Keeps ``WADI_Configs.py`` and ``dataloader/generate_negative.py`` untouched so
V05 SHA-256 provenance and the original 7-study ``STUDY_SPECS`` remain intact.
Each Plan D study varies ONE isolated factor relative to its paired V05 baseline
over seeds 2..11 (35 runs in Session 1 [2..6], 35 runs in Session 2 [7..11]):

  W01 (d1_cap_wd5e4)    : CutAddPaste   + weight_decay=5e-4  (vs s0_cap_v05)
  W02 (d2_pointadd_wd5e4): PointAdd     + weight_decay=5e-4  (vs s1_pointadd)
  W03 (d3_samecp_wd5e4) : Same-CutPaste + weight_decay=5e-4  (vs s4_same_cutpaste)
  C01 (d4_cap_copy)     : CutAddPaste   + copy-only          (vs s0_cap_v05)
  C02 (d5_samecap_copy) : SameCAP       + copy-only          (vs s6_samecap)
  R02 (d6_samecp_r16)   : Same-CutPaste + min_radius=16      (vs s4_same_cutpaste)
  R03 (d7_diffcp_r16)   : Diff-CutPaste + min_radius=16      (vs s5_diff_cutpaste; also enables C01 vs R03 Add-trend contrast)
"""
from collections import OrderedDict
import random
import shutil
import os
from pathlib import Path
import numpy as np

ALLOWED_OVERRIDE_KEYS = frozenset({"weight", "kernel_size", "num_epoch", "trend_rate", "dim", "cut_rate"})

PLAN_D_SPECS = OrderedDict([
    ("d1_cap_wd5e4", {
        "index": 0,
        "code": "W01",
        "display_name": "CAP_WeightDecay",
        "paper_name": "CutAddPaste (wd=5e-4)",
        "base_study": "s0_cap_v05",
        "function": "cut_add_paste_outlier",
        "wrapper": None,
        "takes_configs": True,
        "overrides": {"weight": 5e-4},
        "copy_cut_data": False,
        "min_radius": 16,
        "factor": "weight_decay",
        "note": "W01: Locked V05 CutAddPaste with weight_decay=5e-4 (paper §4.2 text).",
    }),
    ("d2_pointadd_wd5e4", {
        "index": 1,
        "code": "W02",
        "display_name": "PointAdd_WeightDecay",
        "paper_name": "PointAdd (wd=5e-4)",
        "base_study": "s1_pointadd",
        "function": "point_outliers",
        "wrapper": None,
        "takes_configs": True,
        "overrides": {"weight": 5e-4},
        "copy_cut_data": False,
        "min_radius": None,
        "factor": "weight_decay",
        "note": "W02: PointAdd with weight_decay=5e-4 (tests rescue from ln(2) train-loss collapse).",
    }),
    ("d3_samecp_wd5e4", {
        "index": 2,
        "code": "W03",
        "display_name": "SameCutPaste_WeightDecay",
        "paper_name": "Same-CutPaste (wd=5e-4)",
        "base_study": "s4_same_cutpaste",
        "function": "cut_paste_outliers_same",
        "wrapper": None,
        "takes_configs": False,
        "overrides": {"weight": 5e-4},
        "copy_cut_data": False,
        "min_radius": 5,
        "factor": "weight_decay",
        "note": "W03: Same-CutPaste with weight_decay=5e-4 (tests rescue from ln(2) train-loss collapse).",
    }),
    ("d4_cap_copy", {
        "index": 3,
        "code": "C01",
        "display_name": "CAP_Copy",
        "paper_name": "CutAddPaste (copy-only)",
        "base_study": "s0_cap_v05",
        "function": "cut_add_paste_outlier_copy",
        "wrapper": "cut_add_paste_outlier_copy",
        "takes_configs": True,
        "overrides": {},
        "copy_cut_data": True,
        "min_radius": 16,
        "factor": "copy_cut_data",
        "note": "C01: CutAddPaste with cut_data.copy() isolating in-place donor view mutation.",
    }),
    ("d5_samecap_copy", {
        "index": 4,
        "code": "C02",
        "display_name": "SameCAP_Copy",
        "paper_name": "SameCAP (copy-only)",
        "base_study": "s6_samecap",
        "function": "cut_paste_outliers_same_trend_copy",
        "wrapper": "cut_paste_outliers_same_trend_copy",
        "takes_configs": True,
        "overrides": {},
        "copy_cut_data": True,
        "min_radius": 10,
        "factor": "copy_cut_data",
        "note": "C02: SameCAP with cut_data.copy() isolating 127-ch donor view mutation.",
    }),
    ("d6_samecp_r16", {
        "index": 5,
        "code": "R02",
        "display_name": "SameCutPaste_Radius16",
        "paper_name": "Same-CutPaste (r>=16)",
        "base_study": "s4_same_cutpaste",
        "function": "cut_paste_outliers_same_r16",
        "wrapper": "cut_paste_outliers_same_r16",
        "takes_configs": True,
        "overrides": {},
        "copy_cut_data": False,
        "min_radius": 16,
        "factor": "min_radius",
        "note": "R02: Same-CutPaste with min_radius=configs.cut_rate (16) instead of T/6 (5).",
    }),
    ("d7_diffcp_r16", {
        "index": 6,
        "code": "R03",
        "display_name": "DiffCutPaste_Radius16",
        "paper_name": "Diff-CutPaste (r>=16)",
        "base_study": "s5_diff_cutpaste",
        "function": "cut_paste_outliers_other_r16",
        "wrapper": "cut_paste_outliers_other_r16",
        "takes_configs": True,
        "overrides": {},
        "copy_cut_data": False,
        "min_radius": 16,
        "factor": "min_radius",
        "note": "R03: Diff-CutPaste with min_radius=configs.cut_rate (16); also pairs with C01 for clean Add-trend contrast.",
    }),
    # Not part of Plan D ("extra": excluded from PLAN_D_IDS / the "plan_d" selector).
    ("x1_cap_swat_config", {
        "index": 7,
        "code": "X01",
        "extra": True,
        "display_name": "CAP_SWaTConfig",
        "paper_name": "CutAddPaste (SWaT config values)",
        "base_study": "s0_cap_v05",
        "function": "cut_add_paste_outlier",
        "wrapper": None,
        "takes_configs": True,
        # Values that differ between the authors' SWaT_Configs.py and WADI_Configs.py (input_channels excluded).
        "overrides": {"kernel_size": 8, "num_epoch": 100, "trend_rate": 0.01, "dim": 5, "cut_rate": 10},
        "copy_cut_data": False,
        "min_radius": 10,
        "factor": "dataset_config",
        "note": "X01: WADI trained with the authors' SWaT hyperparameters (kernel 8, 100 epochs, rho 0.01, e 5, zeta 10).",
    }),
])

PLAN_D_IDS = [sid for sid, spec in PLAN_D_SPECS.items() if not spec.get("extra")]
SENSITIVITY_DISPLAY_NAMES = OrderedDict((sid, PLAN_D_SPECS[sid]["display_name"]) for sid in PLAN_D_IDS)
DISPLAY_NAME_TO_ID = {spec["display_name"]: sid for sid, spec in PLAN_D_SPECS.items()}
SESSION_SEEDS = {
    1: [2, 3, 4, 5, 6],
    2: [7, 8, 9, 10, 11],
}


def cut_add_paste_outlier_copy(train_x, configs):
    """Exact V05 cut_add_paste_outlier except ``cut_data`` is copied before ``+= slope``."""
    one_based_trend = getattr(configs, "dataset", None) == "WADI"
    for i, x_i in enumerate(train_x):
        radius = max(int(configs.cut_rate), int(np.random.rand() * train_x.shape[1]))
        cut_random = int(random.uniform(0, train_x.shape[0]))
        cut_data = train_x[cut_random, :, :].copy()
        from_position = int(np.random.rand() * (train_x.shape[1] - radius))
        cut_data = cut_data[from_position:from_position + radius, :]
        trend_index = np.arange(1, radius + 1) if one_based_trend else np.arange(radius)
        if cut_data.shape[1] > 1:
            elements = np.arange(0, cut_data.shape[1])
            if configs.dim > 1:
                dim_size = np.random.randint(1, configs.dim)
            else:
                dim_size = 1
            selected_elements = np.random.choice(elements, size=dim_size, replace=False)
            for item in selected_elements:
                factor = np.random.rand() * configs.trend_rate
                slope = np.random.choice([-1, 1]) * factor * trend_index
                cut_data[:, item] += slope
        else:
            factor = np.random.rand() * configs.trend_rate
            slope = np.random.choice([-1, 1]) * factor * trend_index
            cut_data[:, 0] += slope
        to_position = int(np.random.rand() * (train_x.shape[1] - radius))
        train_x[i, to_position:to_position + radius, :] = cut_data[:, :]
    return train_x


def cut_paste_outliers_same_trend_copy(train_x, configs):
    """Exact SameCAP except ``cut_data`` is copied before ``+= slope``."""
    for i, x_i in enumerate(train_x):
        radius = max(int(train_x.shape[1] / 3), int(np.random.rand() * train_x.shape[1]))
        cut_random = int(random.uniform(0, train_x.shape[0]))
        cut_data = train_x[cut_random, :, :].copy()
        from_position = int(np.random.rand() * (train_x.shape[1] - radius))
        cut_data = cut_data[from_position:from_position + radius, :]
        factor = np.random.rand() * configs.trend_rate
        slope = np.random.choice([-1, 1]) * factor * np.arange(radius)
        slope = slope.reshape(-1, 1)
        slope = np.tile(slope, configs.input_channels)
        cut_data[:, :] += slope
        to_position = int(np.random.rand() * (train_x.shape[1] - radius))
        train_x[i, to_position:to_position + radius, :] = cut_data[:, :]
    return train_x


def cut_paste_outliers_same_r16(train_x, configs):
    """Exact Same-CutPaste except minimum radius uses ``configs.cut_rate`` (16)."""
    for i, x_i in enumerate(train_x):
        radius = max(int(configs.cut_rate), int(np.random.rand() * (train_x.shape[1] - 2)))
        cut_data = x_i
        position = random.sample(range(0, train_x.shape[1] - radius + 1), 2)
        from_position = position[0]
        to_position = position[1]
        cut_data = cut_data[from_position:from_position + radius, :]
        train_x[i, to_position:to_position + radius, :] = cut_data[:, :]
    return train_x


def cut_paste_outliers_other_r16(train_x, configs):
    """Exact Diff-CutPaste except minimum radius uses ``configs.cut_rate`` (16)."""
    for i, x_i in enumerate(train_x):
        radius = max(int(configs.cut_rate), int(np.random.rand() * (train_x.shape[1] - 2)))
        cut_random = int(random.uniform(0, train_x.shape[0]))
        cut_data = train_x[cut_random, :, :]
        from_position = int(random.uniform(0, train_x.shape[1] - radius))
        to_position = int(random.uniform(0, train_x.shape[1] - radius))
        train_x[i, to_position:to_position + radius, :] = cut_data[from_position:from_position + radius, :]
    return train_x


WRAPPERS = {
    "cut_add_paste_outlier_copy": cut_add_paste_outlier_copy,
    "cut_paste_outliers_same_trend_copy": cut_paste_outliers_same_trend_copy,
    "cut_paste_outliers_same_r16": cut_paste_outliers_same_r16,
    "cut_paste_outliers_other_r16": cut_paste_outliers_other_r16,
}


def apply_study_overrides(configs, study_id):
    """Apply whitelisted per-study config overrides AFTER ``check_protocol(configs)``."""
    spec = PLAN_D_SPECS.get(study_id)
    if not spec:
        return {}
    applied = {}
    for k, v in spec.get("overrides", {}).items():
        if k not in ALLOWED_OVERRIDE_KEYS:
            raise ValueError("Override key %r is not in whitelist %r" % (k, sorted(ALLOWED_OVERRIDE_KEYS)))
        setattr(configs, k, v)
        applied[k] = v
    return applied


def effective_config_dict(configs, study_id):
    """Return deterministic snapshot of effective hyperparameters for ``run_key`` / ``metrics``."""
    spec = PLAN_D_SPECS.get(study_id)
    return {
        "weight_decay": float(configs.weight),
        "lr": float(configs.lr),
        "num_epoch": int(configs.num_epoch),
        "batch_size": int(configs.batch_size),
        "cut_rate": int(configs.cut_rate),
        "dim": int(configs.dim),
        "trend_rate": float(configs.trend_rate),
        "copy_cut_data": bool(spec["copy_cut_data"]) if spec else False,
        "min_radius": spec["min_radius"] if spec else None,
        "overrides": dict(spec.get("overrides", {})) if spec else {},
    }


def merge_session_outputs(session_dirs, merged_dir, study_ids=None, expected_seeds=None):
    """Safely merge ``runs/`` from Session 1 and Session 2 into ``merged_dir`` without overwriting mismatches."""
    from ablation import orchestrate as O

    study_ids = list(study_ids or PLAN_D_IDS)
    expected_seeds = [int(s) for s in (expected_seeds or list(range(2, 12)))]
    merged_dir = Path(merged_dir)
    merged_runs = merged_dir / "runs"
    merged_runs.mkdir(parents=True, exist_ok=True)

    seen = {}
    ref_meta = None
    for sdir in session_dirs:
        sdir = Path(sdir)
        rt = O.read_json(sdir / "runtime.json")
        nb = O.read_json(sdir / "notebook_settings.json") if (sdir / "notebook_settings.json").is_file() else {}
        meta = {
            "payload_sha256": nb.get("PAYLOAD_SHA256"),
            "processed": (nb.get("PREPROCESS") or {}).get("processed"),
            "cuda_device": rt.get("cuda_device"),
            "v05_runtime": rt.get("v05_runtime"),
        }
        if ref_meta is None:
            ref_meta = meta
        else:
            for k in ("payload_sha256", "processed", "cuda_device", "v05_runtime"):
                if meta[k] != ref_meta[k]:
                    raise ValueError("Session mismatch on %s: %r != %r" % (k, meta[k], ref_meta[k]))

        runs_root = sdir / "runs"
        if not runs_root.is_dir():
            continue
        for study_path in sorted(p for p in runs_root.iterdir() if p.is_dir()):
            sid = study_path.name
            for seed_path in sorted(p for p in study_path.iterdir() if p.is_dir()):
                if not (seed_path / "DONE").is_file():
                    continue
                key = (sid, seed_path.name)
                if key in seen:
                    raise ValueError("Duplicate DONE run across sessions for %r" % (key,))
                dst = merged_runs / sid / seed_path.name
                shutil.copytree(str(seed_path), str(dst))
                seen[key] = str(sdir)

        if not (merged_dir / "runtime.json").is_file() and (sdir / "runtime.json").is_file():
            shutil.copy2(str(sdir / "runtime.json"), str(merged_dir / "runtime.json"))

    missing = [(sid, s) for sid in study_ids for s in expected_seeds if (sid, "seed_%02d" % s) not in seen]
    if missing:
        raise RuntimeError("Merged Plan D output incomplete; missing %d runs: %r" % (len(missing), missing[:10]))
    return {"merged_runs": len(seen), "meta": ref_meta}
