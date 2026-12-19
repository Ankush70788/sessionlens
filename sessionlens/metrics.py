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
