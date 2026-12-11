"""Unified Kaggle Plant Pathology 2021 (FGVC8) multi-label evaluation metrics."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

DEFAULT_CLASS_NAMES: List[str] = [
    "complex",
    "frog_eye_leaf_spot",
    "healthy",
    "powdery_mildew",
    "rust",
    "scab",
]


def binarize_predictions(
    y_prob: np.ndarray,
    thresholds: Optional[Sequence[float]] = None,
    ensure_non_empty: bool = True,
) -> np.ndarray:
    """Convert probability/score matrix (N, C) to binary multi-label predictions."""
    y_prob = np.asarray(y_prob, dtype=np.float64)
    n_samples, n_classes = y_prob.shape
    if thresholds is None:
        thresh = np.full(n_classes, 0.5, dtype=np.float64)
    else:
        thresh = np.asarray(thresholds, dtype=np.float64)
        if thresh.ndim == 0:
            thresh = np.full(n_classes, float(thresh), dtype=np.float64)

    y_pred = (y_prob >= thresh[None, :]).astype(np.int32)
    if ensure_non_empty:
        empty_rows = y_pred.sum(axis=1) == 0
        if np.any(empty_rows):
            best_cls = np.argmax(y_prob[empty_rows], axis=1)
            y_pred[empty_rows, best_cls] = 1
    return y_pred


def tune_thresholds_oof(
    y_true: np.ndarray,
    y_oof_prob: np.ndarray,
    grid: Optional[Iterable[float]] = None,
) -> np.ndarray:
    """Tune per-class probability thresholds strictly on training out-of-fold predictions."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_oof_prob = np.asarray(y_oof_prob, dtype=np.float64)
    n_classes = y_true.shape[1]
    candidates = np.linspace(0.15, 0.85, 29) if grid is None else np.asarray(list(grid))

    best_thresholds = np.full(n_classes, 0.5, dtype=np.float64)
    for c in range(n_classes):
        best_f1 = -1.0
        best_t = 0.5
        for t in candidates:
            preds = (y_oof_prob[:, c] >= t).astype(np.int32)
            score = f1_score(y_true[:, c], preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        best_thresholds[c] = best_t
    return best_thresholds


def evaluate_multilabel(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    thresholds: Optional[Sequence[float]] = None,
    y_pred_override: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Compute Kaggle Mean F1 (samples & micro), Macro F1, ROC-AUC, and per-class scores."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (
        np.asarray(y_pred_override, dtype=np.int32)
        if y_pred_override is not None
        else binarize_predictions(y_prob, thresholds=thresholds, ensure_non_empty=True)
    )

    mean_f1_samples = float(f1_score(y_true, y_pred, average="samples", zero_division=0))
    micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    exact_match = float(accuracy_score(y_true, y_pred))

    per_class_f1_arr = f1_score(y_true, y_pred, average=None, zero_division=0)
    per_class_f1 = {
        name: float(per_class_f1_arr[i]) for i, name in enumerate(class_names)
    }

    per_class_auc: Dict[str, Optional[float]] = {}
    valid_aucs: List[float] = []
    for i, name in enumerate(class_names):
        if len(np.unique(y_true[:, i])) == 2:
            auc = float(roc_auc_score(y_true[:, i], y_prob[:, i]))
            per_class_auc[name] = auc
            valid_aucs.append(auc)
        else:
            per_class_auc[name] = None

    mean_roc_auc = float(np.mean(valid_aucs)) if valid_aucs else 0.0

    return {
        "mean_f1_samples": round(mean_f1_samples, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "mean_roc_auc": round(mean_roc_auc, 4),
        "exact_match": round(exact_match, 4),
        "per_class_f1": {k: round(v, 4) for k, v in per_class_f1.items()},
        "per_class_auc": {
            k: (round(v, 4) if v is not None else None)
            for k, v in per_class_auc.items()
        },
        "avg_pred_labels_per_image": round(float(y_pred.sum(axis=1).mean()), 3),
        "avg_true_labels_per_image": round(float(y_true.sum(axis=1).mean()), 3),
    }
