"""Vectorised replacement for ``models.anomaly_predict.ad_floating``.

The original sweeps 600 z-score thresholds (``np.arange(-3, 3, 0.01)``) and, for every
threshold, builds a Merlion ``TimeSeries`` and runs ``accumulate_tsad_score`` plus the
affiliation metric. That loop took 185-790 s per run on Kaggle (40-75 % of the run).

Without early/delay buffers, Merlion's scoring reduces to counts over ground-truth segments:

* PW : tp = predicted anomaly points, fn = missed anomaly points
* PA : tp/fn = summed lengths of detected / missed anomaly segments
* RPA: tp/fn = number of detected / missed anomaly segments
* all three share ``num_fp`` = predicted points inside normal segments

so every threshold is answered with ``searchsorted`` on sorted scores. Predictions are nested
in the threshold, so two thresholds give the same prediction iff they flag the same number
of points; the affiliation metric is evaluated once per distinct prediction.

Exactness:
* the comparison ``z > nu`` is done in ``np.result_type(z, nu)``, the dtype NumPy itself uses
  (float32 on NumPy 1.x value-based casting, float64 under NEP 50);
* argmax ties resolve to the first index, as ``np.nanargmax`` on the original lists;
* the returned accumulators are real Merlion objects recomputed at the chosen thresholds.
"""
import numpy as np

NU_LIST = np.arange(-3, 3, 0.01)


def z_score(scores):
    """Identical to ``models.anomaly_predict.z_score``."""
    mean = np.mean(scores)
    std = np.std(scores)
    if std != 0:
        scores = (scores - mean) / std
    return scores


def _segments(target):
    ys = np.asarray(target).astype(bool)
    i_split = np.where(ys[1:] != ys[:-1])[0] + 1
    bounds = np.concatenate(([0], i_split, [len(ys)])).astype(np.int64)
    starts, ends = bounds[:-1], bounds[1:]
    is_anom = ys[starts]
    return ys, starts[is_anom], ends[is_anom]


def _f1(tp, fp, fn):
    tp = tp.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tp + fp == 0, 0.0, tp / (tp + fp))
        r = np.where(tp + fn == 0, 0.0, tp / (tp + fn))
        f = np.where((p == 0) | (r == 0), 0.0, 2 * p * r / (p + r))
    return p, r, f


def count_tables(target, scores, nu_list=NU_LIST):
    """Per-threshold confusion counts for PW / PA / RPA, plus helpers for the caller."""
    z = z_score(np.array(scores))
    ct = np.result_type(z, nu_list[0])
    zc = z.astype(ct)
    thr = nu_list.astype(ct)
    if not np.all(np.isfinite(zc)):
        return None
    ys, a_start, a_end = _segments(target)
    normal = np.sort(zc[~ys])
    anom = np.sort(zc[ys])
    allz = np.sort(zc)
    n_gt = len(allz) - np.searchsorted(allz, thr, side="right")      # points with z > thr
    num_fp = len(normal) - np.searchsorted(normal, thr, side="right")
    tp_pw = len(anom) - np.searchsorted(anom, thr, side="right")
    fn_pw = len(anom) - tp_pw
    seg_max = np.array([zc[s:e].max() for s, e in zip(a_start, a_end)], dtype=ct)
    seg_len = (a_end - a_start).astype(np.int64)
    detected = seg_max[None, :] > thr[:, None]                           # (T, n_seg)
    tp_anom = detected.sum(1)
    fn_anom = len(seg_max) - tp_anom
    tp_adj = (detected * seg_len[None, :]).sum(1)
    fn_adj = seg_len.sum() - tp_adj
    return {
        "z": z, "thr": thr, "n_gt": n_gt, "num_fp": num_fp,
        "pw": (tp_pw, fn_pw), "pa": (tp_adj, fn_adj), "rpa": (tp_anom, fn_anom),
    }


def _merlion_score(target, predict):
    import pandas as pd
    from merlion.evaluate.anomaly import accumulate_tsad_score
    from merlion.utils import TimeSeries
    return accumulate_tsad_score(ground_truth=TimeSeries.from_pd(pd.DataFrame(target)),
                                 predict=TimeSeries.from_pd(pd.DataFrame(predict)))


def _affiliation(target, predict, events_gt, if_aff):
    from affiliation.generics import convert_vector_to_events
    from affiliation.metrics import pr_from_events
    if if_aff == 0:
        return {"precision": 0, "recall": 0}, 0
    dic = pr_from_events(convert_vector_to_events(predict), events_gt, (0, len(predict)))
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = 2 * (dic["precision"] * dic["recall"]) / (dic["precision"] + dic["recall"])
    return dic, f1


def best_indices(target, scores, with_affiliation=True):
    """Return (tables, {metric: argmax index}) reproducing ad_floating's threshold choice."""
    tab = count_tables(target, scores)
    if tab is None:
        return None, None
    out = {}
    for name in ("rpa", "pa", "pw"):
        tp, fn = tab[name]
        out[name] = int(np.nanargmax(_f1(tp, tab["num_fp"], fn)[2]))
    if with_affiliation:
        from affiliation.generics import convert_vector_to_events
        target = np.asarray(target)
        events_gt = convert_vector_to_events(target)
        if_aff = np.count_nonzero(target)
        cache, aff_f1, aff_dic = {}, [], []
        for k, thr in enumerate(tab["thr"]):
            key = int(tab["n_gt"][k])
            if key not in cache:
                predict = np.int64(tab["z"] > NU_LIST[k])
                cache[key] = _affiliation(target, predict, events_gt, if_aff)
            dic, f1 = cache[key]
            aff_dic.append(dic)
            aff_f1.append(f1)
        out["aff"] = int(np.nanargmax(np.nan_to_num(aff_f1)))
        out["_aff_dic"] = aff_dic
    return tab, out


def ad_floating_fast(target, scores, with_affiliation=True):
    """Drop-in for ``ad_floating(target, scores, if_aff)``: same return tuple.

    Falls back to the original loop when scores contain NaN/inf.
    """
    tab, idx = best_indices(target, scores, with_affiliation)
    if tab is None:
        from models.anomaly_predict import ad_floating
        return ad_floating(target, scores, np.count_nonzero(target))
    z = tab["z"]
    scores_at = {}

    def acc(k):
        if k not in scores_at:
            scores_at[k] = _merlion_score(target, np.int64(z > NU_LIST[k]))
        return scores_at[k]

    aff = idx["_aff_dic"][idx["aff"]] if with_affiliation else {"precision": float("nan"),
                                                                  "recall": float("nan")}
    predict = np.int64(z > NU_LIST[idx["rpa"]])
    return aff, acc(idx["rpa"]), acc(idx["pa"]), acc(idx["pw"]), predict
