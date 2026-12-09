"""Anomaly-detection metrics.

Score-based (no threshold): AUPRC (average precision, primary), AUROC, Recall@K.
Thresholded: threshold chosen on validation to maximise Macro-F1, then applied
to test for Macro-F1, anomaly-class recall and precision.
"""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def recall_at_k(y: np.ndarray, s: np.ndarray, k: int | None = None) -> float:
    """Share of true anomalies among the top-k scores; k defaults to #anomalies."""
    k = int(y.sum()) if k is None else k
    if k == 0:
        return float("nan")
    top = np.argsort(-s, kind="stable")[:k]
    return float(y[top].sum() / y.sum())


def fast_ap(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision without tie-grouping (scores are continuous). Used in bootstraps."""
    order = np.argsort(-s, kind="stable")
    y = y[order]
    npos = y.sum()
    if npos == 0:
        return float("nan")
    tp = np.cumsum(y)
    prec = tp / np.arange(1, len(y) + 1)
    return float((prec * y).sum() / npos)


def best_threshold(y: np.ndarray, s: np.ndarray, n_candidates: int = 501) -> float:
    cands = np.unique(np.quantile(s, np.linspace(0, 1, n_candidates)))
    best_t, best_f = 0.5, -1.0
    for t in cands:
        f = f1_score(y, (s >= t).astype(int), average="macro", zero_division=0)
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def score_metrics(y: np.ndarray, s: np.ndarray) -> dict:
    both = len(np.unique(y)) == 2
    return {
        "auprc": float(average_precision_score(y, s)) if both else float("nan"),
        "auroc": float(roc_auc_score(y, s)) if both else float("nan"),
        "rec_at_k": recall_at_k(y, s),
    }


def threshold_metrics(y: np.ndarray, s: np.ndarray, t: float) -> dict:
    pred = (s >= t).astype(int)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
    }


def evaluate(scores: np.ndarray, y: np.ndarray, split: dict) -> dict:
    """scores, y: full-graph numpy arrays; split: dict of index tensors."""
    vi, ti = split["val"].numpy(), split["test"].numpy()
    t = best_threshold(y[vi], scores[vi])
    out = {"threshold": t}
    for part, idx in (("val", vi), ("test", ti)):
        m = {**score_metrics(y[idx], scores[idx]), **threshold_metrics(y[idx], scores[idx], t)}
        out.update({f"{part}_{k}": v for k, v in m.items()})
    return out
