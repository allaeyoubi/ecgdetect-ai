"""Competition metrics: Track A macro AUROC, Track B macro F1 with per-class thresholds."""
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

GRID = np.round(np.arange(0.02, 0.99, 0.01), 2)


def macro_auroc(y, p):
    per = [roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1])]
    return float(np.mean(per)), per


def tune_thresholds(y, p):
    """Per-class threshold that maximises F1 (chosen on fold 9 only)."""
    return np.array([max(GRID, key=lambda t: f1_score(y[:, k], p[:, k] >= t, zero_division=0))
                     for k in range(y.shape[1])])


def macro_f1(y, p, thr):
    per = [f1_score(y[:, k], p[:, k] >= thr[k], zero_division=0) for k in range(y.shape[1])]
    return float(np.mean(per)), per
