"""Classification and reliability metrics from per-image probabilities."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score, confusion_matrix)


def ece(probs, y, n_bins=15):
    probs, y = np.asarray(probs), np.asarray(y)
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def reliability_curve(probs, y, n_bins=15):
    probs, y = np.asarray(probs), np.asarray(y)
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        rows.append({"bin_lo": lo, "bin_hi": hi, "n": int(m.sum()),
                     "confidence": float(conf[m].mean()) if m.any() else np.nan,
                     "accuracy": float(correct[m].mean()) if m.any() else np.nan})
    return rows


def brier(probs, y):
    probs, y = np.asarray(probs), np.asarray(y)
    onehot = np.eye(probs.shape[1])[y]
    return float(((probs - onehot) ** 2).sum(1).mean())


def nll(probs, y, eps=1e-12):
    probs, y = np.asarray(probs), np.asarray(y)
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], eps, 1)).mean())


def all_metrics(probs, y):
    probs, y = np.asarray(probs, dtype=np.float64), np.asarray(y)
    pred = probs.argmax(1)
    k = probs.shape[1]
    cm = confusion_matrix(y, pred, labels=list(range(k)))
    out = {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_precision": precision_score(y, pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y, pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "ece": ece(probs, y), "brier": brier(probs, y), "nll": nll(probs, y),
        "mean_max_prob": float(probs.max(1).mean()),
        "n": int(len(y)), "n_errors": int((pred != y).sum()),
    }
    try:
        out["auroc_ovr_macro"] = roc_auc_score(y, probs, multi_class="ovr", average="macro")
    except ValueError:
        out["auroc_ovr_macro"] = float("nan")
    for c in range(k):
        tp = cm[c, c]
        fn = cm[c].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        out[f"sens_{c}"] = tp / (tp + fn) if tp + fn else float("nan")
        out[f"spec_{c}"] = tn / (tn + fp) if tn + fp else float("nan")
    return {k_: float(v) for k_, v in out.items()}
