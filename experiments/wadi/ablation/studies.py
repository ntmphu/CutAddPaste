"""Study registry and locked V05 protocol definitions for WADI ablation.

Each study runs the unmodified CutAddPaste pipeline and swaps ONLY the negative
sample generator called by ``dataloader.dataset.data_generator``. All functions
come unmodified from ``dataloader/generate_negative.py``.

Excluded: ``collective_seasonal_outliers`` (synthetic sine wave on channel 0
only; not part of the Table 3 ablation variants).
"""
import contextlib
import importlib
import sys
from collections import OrderedDict
from pathlib import Path

from ablation import plan_d

# Locked V05 protocol from conf/cut_add_paste/WADI_Configs.py (commit 6743e6b).
LOCKED_V05 = OrderedDict([
    ("dataset", "WADI"),
    ("input_channels", 127),
    ("kernel_size", 4),
    ("stride", 1),
    ("final_out_channels", 32),
    ("project", 2),
    ("dropout", 0.45),
    ("features_len", 6),
    ("window_size", 32),
    ("time_step", 16),
    ("num_epoch", 50),
    ("beta1", 0.9),
    ("beta2", 0.99),
    ("lr", 3e-4),
    ("weight", 5e-3),
    ("drop_last", False),
    ("batch_size", 512),
    ("trend_rate", 0.1),
    ("rate", 1),
    ("dim", 15),
    ("cut_rate", 16),
    ("detect_nu", 0.001),
    ("threshold_determine", "floating"),
])

V05_SEEDS = list(range(2, 12))
EXPECTED_WINDOWS_WADI = {"native_test": 8639, "val": 2160, "common_test": 10799}

# study_id -> metadata dict
STUDY_SPECS = OrderedDict([
    ("s0_cap_v05", {
        "index": 0,
        "paper_name": "CutAddPaste",
        "function": "cut_add_paste_outlier",
        "takes_configs": True,
        "note": "Generator as in dataloader/generate_negative.py: author code (e5b5f20) uses trend index 0..radius-1; "
                "the V05 runs (6743e6b) used 1..radius. Per-channel factor/sign, dim_size=randint(1,15), "
                "radius=max(16, int(rand*32))",
    }),
    ("s1_pointadd", {
        "index": 1,
        "paper_name": "PointAdd",
        "function": "point_outliers",
        "takes_configs": True,
        "note": "Point spikes on randint(1, dim) channels",
    }),
    ("s2_trendadd", {
        "index": 2,
        "paper_name": "TrendAdd",
        "function": "collective_trend_outliers",
        "takes_configs": True,
        "note": "0-based trend (np.arange); V05 1-based trend patch is NOT applied",
    }),
    ("s3_cutout", {
        "index": 3,
        "paper_name": "Cutout",
        "function": "cut_outliers",
        "takes_configs": False,
        "note": "Zero out random segment across all 127 channels",
    }),
    ("s4_same_cutpaste", {
        "index": 4,
        "paper_name": "Same-CutPaste",
        "function": "cut_paste_outliers_same",
        "takes_configs": False,
        "note": "Cut and paste segment within the same window",
    }),
    ("s5_diff_cutpaste", {
        "index": 5,
        "paper_name": "Diff-CutPaste",
        "function": "cut_paste_outliers_other",
        "takes_configs": False,
        "note": "Cut segment from another random window and paste without trend",
    }),
    ("s6_samecap", {
        "index": 6,
        "paper_name": "SameCAP",
        "function": "cut_paste_outliers_same_trend",
        "takes_configs": True,
        "note": "Single slope tiled across all 127 channels, radius floor T/3",
    }),
])

STUDY_IDS = list(STUDY_SPECS.keys())
EXCLUDED_FUNCTIONS = {
    "collective_seasonal_outliers": "Not a Table 3 ablation variant; writes synthetic sine on channel 0 only.",
}


class CallLog(object):
    """Records negative generator invocations without touching RNG or data."""

    def __init__(self):
        self.calls = []


def get_study_spec(study_id):
    """Return metadata dict for either an original V05 study or a Plan D study."""
    if study_id in STUDY_SPECS:
        return STUDY_SPECS[study_id]
    if study_id in plan_d.PLAN_D_SPECS:
        return plan_d.PLAN_D_SPECS[study_id]
    valid = ", ".join(STUDY_IDS + plan_d.PLAN_D_IDS)
    raise KeyError("unknown study %r; valid: %s" % (study_id, valid))


def resolve_studies(spec):
    """Resolve 'all', 'plan_d', 'sensitivity', comma-separated IDs/names, list, or indices."""
    if spec is None or spec == "all":
        return list(STUDY_IDS)
    if spec in ("plan_d", "sensitivity"):
        return list(plan_d.PLAN_D_IDS)
    if isinstance(spec, str):
        items = [s.strip() for s in spec.split(",") if s.strip()]
    else:
        items = list(spec)
    resolved = []
    for item in items:
        if isinstance(item, int) or (isinstance(item, str) and item.isdigit()):
            idx = int(item)
            if idx < 0 or idx >= len(STUDY_IDS):
                raise IndexError("study index out of range: %d" % idx)
            item = STUDY_IDS[idx]
        else:
            item = plan_d.DISPLAY_NAME_TO_ID.get(item, item)
        if item not in STUDY_SPECS and item not in plan_d.PLAN_D_SPECS:
            valid = ", ".join(STUDY_IDS + plan_d.PLAN_D_IDS)
            raise KeyError("unknown study %r; valid: %s" % (item, valid))
        if item not in resolved:
            resolved.append(item)
    if not resolved:
        raise ValueError("no studies selected")
    return resolved


def make_generator(gn_module, study_id, call_log=None):
    """Return ``gen(train_x, configs)`` forwarding directly to the study's generator.

    No copy, no extra RNG calls; in-place mutations behave identically to the repo source
    (except explicit ``copy_cut_data`` wrappers in Plan D).
    """
    spec = get_study_spec(study_id)
    wrapper_name = spec.get("wrapper")
    fn = plan_d.WRAPPERS[wrapper_name] if wrapper_name else getattr(gn_module, spec["function"])
    takes_configs = spec["takes_configs"]

    def gen(train_x, configs):
        if call_log is not None:
            call_log.calls.append({"function": spec["function"], "shape": list(train_x.shape)})
        if takes_configs:
            return fn(train_x, configs)
        return fn(train_x)

    gen.__name__ = "study_%s__%s" % (study_id, spec["function"])
    gen.study_id = study_id
    gen.source_function = fn
    return gen


@contextlib.contextmanager
def patched_negative_generator(study_id, dataset_module, gn_module, call_log=None):
    """Temporarily rebind ``dataset_module.cut_add_paste_outlier`` to the study generator."""
    original = dataset_module.cut_add_paste_outlier
    dataset_module.cut_add_paste_outlier = make_generator(gn_module, study_id, call_log=call_log)
    try:
        yield dataset_module.cut_add_paste_outlier
    finally:
        dataset_module.cut_add_paste_outlier = original


def check_protocol(configs):
    """Assert that ``configs`` matches the locked V05 WADI protocol."""
    deviations = {
        k: (getattr(configs, k, None), v)
        for k, v in LOCKED_V05.items()
        if getattr(configs, k, None) != v
    }
    if deviations:
        raise AssertionError("WADI_Configs deviates from locked V05 protocol: %r" % deviations)


def load_wadi_configs(repo_root, num_epoch=None, smoke=False, study_id=None):
    """Load ``conf.cut_add_paste.WADI_Configs.Config``, verify V05, then apply Plan D overrides."""
    root = str(Path(repo_root).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    mod = importlib.import_module("conf.cut_add_paste.WADI_Configs")
    configs = mod.Config()
    check_protocol(configs)
    if study_id is not None:
        plan_d.apply_study_overrides(configs, study_id)
    if num_epoch is not None and int(num_epoch) != configs.num_epoch:
        if not smoke:
            raise ValueError("num_epoch override is only permitted when smoke=True (V05 locks 50)")
        configs.num_epoch = int(num_epoch)
    return configs
