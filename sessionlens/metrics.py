from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from .data import EKMAN, to_distress, to_group


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, distress_pred: np.ndarray | None = None) -> dict:
    """Fine (28-label), Ekman (7-group) and binary distress metrics."""
    yt_e, yp_e = to_group(y_true, EKMAN), to_group(y_pred, EKMAN)
    dt = to_distress(y_true)
    dp = to_distress(y_pred) if distress_pred is None else distress_pred
    r = lambda x: round(float(x), 4)
    return {
        "macro_f1_28": r(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1_28": r(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1_ekman": r(f1_score(yt_e, yp_e, average="macro", zero_division=0)),
        "distress_f1": r(f1_score(dt, dp, zero_division=0)),
        "distress_precision": r(precision_score(dt, dp, zero_division=0)),
        "distress_recall": r(recall_score(dt, dp, zero_division=0)),
    }


def per_label_f1(y_true, y_pred, labels) -> dict:
    f = f1_score(y_true, y_pred, average=None, zero_division=0)
    return {lab: round(float(v), 4) for lab, v in zip(labels, f)}


# ---------------------------------------------------------------- weighted metrics for bootstrap
# A bootstrap resample is a vector of counts w (how often each example was drawn), so every
# metric below is a weighted count, and 1,000 resamples cost 1,000 small matrix products.
def macro_f1_w(w: np.ndarray, y: np.ndarray, p: np.ndarray) -> float:
    y, p = y.astype(bool), p.astype(bool)
    tp, fp, fn = w @ (y & p), w @ (~y & p), w @ (y & ~p)
    d = 2 * tp + fp + fn
    return float(np.mean(np.divide(2 * tp, d, out=np.zeros_like(d, dtype=float), where=d > 0)))


def fbeta_w(w: np.ndarray, y: np.ndarray, p: np.ndarray, beta: float = 1.0) -> float:
    y, p = y.astype(bool), p.astype(bool)
    tp, fp, fn = w @ (y & p), w @ (~y & p), w @ (y & ~p)
    b2 = beta * beta
    d = (1 + b2) * tp + b2 * fn + fp
    return float((1 + b2) * tp / d) if d > 0 else 0.0


def paired_bootstrap(stat, new_args: tuple, old_args: tuple, n: int, b: int = 1000, seed: int = 0) -> dict:
    """Resample examples with replacement; same resample for both systems (paired).
    Returns the mean difference new - old, a 95% interval, and how often new was better."""
    rng = np.random.default_rng(seed)
    d = np.empty(b)
    for i in range(b):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        d[i] = stat(w, *new_args) - stat(w, *old_args)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"delta": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "p_better": round(float((d > 0).mean()), 3)}
